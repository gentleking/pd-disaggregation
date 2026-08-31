# SPDX-License-Identifier: Apache-2.0
# 自定义 HCCL PD 分离 KV Connector（Ascend / vLLM V1）
#
# 用法 (kv-transfer-config):
#   {"kv_connector": "HcclPDConnector",
#    "kv_role": "kv_producer" | "kv_consumer",
#    "kv_ip": "<本机或0.0.0.0>",
#    "kv_port": "<producer 的 zmq 端口, e.g. 14579>",
#    "kv_connector_extra_config": {
#        "peer_host": "<对端 host>",
#        "peer_port": "<producer 的 zmq 端口>"}}
# 注意: producer(kv_producer) 先启动并 bind; consumer(kv_consumer) 后启动并 connect。
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.common import MLACommonMetadata
from vllm.v1.core.sched.output import SchedulerOutput

from pd_hccl_connector.hccl_pd_engine import HcclPDEngine

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

logger = init_logger(__name__)
logger.setLevel("INFO")  # 非 vllm 模块默认被 root(WARNING) 过滤


@dataclass
class ReqMeta:
    request_id: str
    block_ids: list[int]
    num_tokens: int


@dataclass
class HcclPDConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)

    def add_request(self, request_id, block_ids, num_tokens):
        self.requests.append(
            ReqMeta(request_id=request_id, block_ids=block_ids,
                    num_tokens=num_tokens))


class HcclPDConnector(KVConnectorBase_V1):

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        self._block_size = vllm_config.cache_config.block_size
        self._requests_need_load: dict[str, Any] = {}
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer
        self.chunked_prefill: dict[str, Any] = {}

        self._rank = get_world_group().rank \
            if role == KVConnectorRole.WORKER else 0
        self._local_rank = get_world_group().local_rank \
            if role == KVConnectorRole.WORKER else 0

        self.engine = HcclPDEngine(
            local_rank=self._local_rank,
            config=self.config,
            hostname=self.config.kv_ip,
            port_offset=self._rank,
        ) if role == KVConnectorRole.WORKER else None

    # ==============================
    # Worker-side: load KV (consumer)
    # ==============================
    def start_load_kv(self, forward_context: "ForwardContext",
                      **kwargs: Any) -> None:
        if self.is_producer:
            return
        assert self.engine is not None
        print("[PD-PRINT] consumer start_load_kv ENTER", flush=True)
        logger.info("[PD-DEBUG] consumer start_load_kv called")

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        def inject_kv_into_layer(layer, kv_cache, block_ids, request_id):
            # Ascend: layer / kv_cache 均为 [k, v] (每元素 [num_blocks, bs, nh, hd])
            if isinstance(layer, (list, tuple)):
                for i in range(2):
                    if len(block_ids) >= kv_cache[i].shape[0]:
                        layer[i][block_ids[:kv_cache[i].shape[0]], ...] = \
                            kv_cache[i]
                    else:
                        layer[i][block_ids, ...] = kv_cache[i]
                return
            if (isinstance(attn_metadata, MLACommonMetadata)
                    or layer.shape[1] == 2):
                num_block = kv_cache.shape[0]
                if len(block_ids) == num_block:
                    layer[block_ids, ...] = kv_cache
                else:
                    layer[block_ids[:num_block], ...] = kv_cache
                    logger.warning(
                        "kv_cache mismatch block_ids:%d num_block:%d req:%s",
                        len(block_ids), num_block, request_id)
            elif layer.shape[0] == 2:
                num_block = kv_cache.shape[1]
                if len(block_ids) == num_block:
                    layer[:, block_ids, ...] = kv_cache
                else:
                    layer[:, block_ids[:num_block], ...] = kv_cache
                    logger.warning(
                        "kv_cache mismatch block_ids:%d num_block:%d req:%s",
                        len(block_ids), num_block, request_id)
            else:
                logger.warning("Unsupported KV layout for layer %s",
                               layer.shape)

        metadata = self._get_connector_metadata()
        assert isinstance(metadata, HcclPDConnectorMetadata)

        for request in metadata.requests:
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]
                kv_cache = getattr(layer, 'kv_cache', None)
                if kv_cache is None:
                    continue
                layer = kv_cache[forward_context.virtual_engine]
                if isinstance(layer, (list, tuple)):
                    kvs = [self.engine.recv_tensor(
                        request.request_id, f"{layer_name}:{i}")
                        for i in range(len(layer))]
                    inject_kv_into_layer(layer, kvs, request.block_ids,
                                         request.request_id)
                else:
                    tensor = self.engine.recv_tensor(request.request_id,
                                                     layer_name)
                    inject_kv_into_layer(layer, tensor, request.block_ids,
                                         request.request_id)
            logger.info("[PD-TRANSFER] consumer loaded req=%s blocks=%d "
                        "layers=%d", request.request_id, len(request.block_ids),
                        len(forward_context.no_compile_layers))

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    # ==============================
    # Worker-side: save KV (producer)
    # ==============================
    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: "AttentionMetadata",
                      **kwargs: Any) -> None:
        if not self.is_producer:
            return
        assert self.engine is not None
        print("[PD-PRINT] producer save_kv_layer ENTER layer=" + layer_name,
              flush=True)
        logger.info("[PD-DEBUG] producer save_kv_layer called layer=%s",
                    layer_name)

        def extract_kv_from_layer(layer, block_ids):
            # Ascend: layer 为 [k, v] 列表, 每元素 [num_blocks, bs, nh, hd]
            if isinstance(layer, (list, tuple)):
                return [t[block_ids, ...] for t in layer]
            if (isinstance(attn_metadata, MLACommonMetadata)
                    or layer.shape[1] == 2):
                return layer[block_ids, ...]
            if layer.shape[0] == 2:
                return layer[:, block_ids, ...]
            return None

        connector_metadata = self._get_connector_metadata()
        assert isinstance(connector_metadata, HcclPDConnectorMetadata)
        print("[PD-PRINT] producer save_kv_layer reqs=" +
              str(len(connector_metadata.requests)), flush=True)
        for request in connector_metadata.requests:
            kv_cache = extract_kv_from_layer(kv_layer, request.block_ids)
            if kv_cache is None:
                logger.warning("Unsupported KV layout, skip %s",
                               request.request_id)
                continue
            if isinstance(kv_cache, (list, tuple)):
                for i, t in enumerate(kv_cache):
                    self.engine.send_tensor(request.request_id,
                                            f"{layer_name}:{i}", t)
            else:
                self.engine.send_tensor(request.request_id, layer_name,
                                        kv_cache)
            logger.info("[PD-TRANSFER] producer sent %s req=%s blocks=%d "
                        "layers=%d", layer_name, request.request_id,
                        len(request.block_ids),
                        len(connector_metadata.requests))

    def wait_for_save(self):
        if self.is_producer and self.engine is not None:
            self.engine.wait_for_sent()

    def get_finished(
            self, finished_req_ids: set[str],
            **kwargs: Any) -> tuple[Optional[set[str]], Optional[set[str]]]:
        assert self.engine is not None
        return self.engine.get_finished(finished_req_ids, None)

    # ==============================
    # Scheduler-side
    # ==============================
    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        if self.is_producer:
            return 0, False
        print("[PD-PRINT] consumer get_num_new_matched_tokens", flush=True)
        num_external_tokens = (len(request.prompt_token_ids) - 1 -
                               num_computed_tokens)
        if num_external_tokens < 0:
            num_external_tokens = 0
        if num_external_tokens > 0:
            logger.info("[PD-DEBUG] consumer matched %d external tokens req=%s",
                        num_external_tokens, request.request_id)
        return num_external_tokens, False

    def update_state_after_alloc(self, request: "Request",
                                 blocks: "KVCacheBlocks",
                                 num_external_tokens: int):
        if not self.is_producer and num_external_tokens > 0:
            self._requests_need_load[request.request_id] = (
                request, blocks.get_block_ids()[0])

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = HcclPDConnectorMetadata()
        print("[PD-PRINT] build_connector_meta is_producer=" +
              str(self.is_producer) + " n_new=" +
              str(len(scheduler_output.scheduled_new_reqs)) + " n_cached=" +
              str(len(scheduler_output.scheduled_cached_reqs.req_ids)),
              flush=True)

        for new_req in scheduler_output.scheduled_new_reqs:
            if self.is_producer:
                num_scheduled_tokens = (
                    scheduler_output.num_scheduled_tokens)[new_req.req_id]
                num_tokens = (num_scheduled_tokens +
                              new_req.num_computed_tokens)
                if num_tokens < len(new_req.prompt_token_ids):
                    self.chunked_prefill[new_req.req_id] = (
                        new_req.block_ids[0], new_req.prompt_token_ids)
                    continue
                meta.add_request(request_id=new_req.req_id,
                                 block_ids=list(new_req.block_ids[0]),
                                 num_tokens=len(new_req.prompt_token_ids))
                continue
            if new_req.req_id in self._requests_need_load:
                meta.add_request(request_id=new_req.req_id,
                                 block_ids=list(new_req.block_ids[0]),
                                 num_tokens=len(new_req.prompt_token_ids))
                self._requests_need_load.pop(new_req.req_id)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            new_block_ids = cached_reqs.new_block_ids[i]
            resumed_from_preemption = cached_reqs.resumed_from_preemption[i]
            if self.is_producer:
                num_scheduled_tokens = (
                    scheduler_output.num_scheduled_tokens)[req_id]
                num_tokens = num_scheduled_tokens + num_computed_tokens
                if req_id not in self.chunked_prefill:
                    continue
                block_ids = list(new_block_ids[0])
                if not resumed_from_preemption:
                    block_ids = (list(self.chunked_prefill[req_id][0]) +
                                 block_ids)
                prompt_token_ids = self.chunked_prefill[req_id][1]
                if num_tokens < len(prompt_token_ids):
                    self.chunked_prefill[req_id] = (block_ids,
                                                    prompt_token_ids)
                    continue
                meta.add_request(request_id=req_id, block_ids=block_ids,
                                 num_tokens=len(prompt_token_ids))
                self.chunked_prefill.pop(req_id, None)
                continue
            if not resumed_from_preemption:
                break
            if req_id in self._requests_need_load:
                request, _ = self._requests_need_load.pop(req_id)
                block_ids = list(new_block_ids[0])
                meta.add_request(request_id=req_id, block_ids=block_ids,
                                 num_tokens=0)

        self._requests_need_load.clear()
        logger.info("[PD-DEBUG] build_connector_meta is_producer=%s "
                    "n_reqs=%d role_need_load=%d", self.is_producer,
                    len(meta.requests), len(self._requests_need_load))
        return meta

    def request_finished(self, request: "Request",
                         block_ids: list[int],
                         ) -> tuple[bool, Optional[dict[str, Any]]]:
        self.chunked_prefill.pop(request.request_id, None)
        return False, None

    @staticmethod
    def check_tensors_except_dim(tensor1, tensor2, dim):
        shape1 = tensor1.size()
        shape2 = tensor2.size()
        if len(shape1) != len(shape2) or not all(
                s1 == s2 for i, (s1, s2) in enumerate(zip(shape1, shape2))
                if i != dim):
            raise NotImplementedError(
                "Only symmetric TP supported by HcclPDConnector")
