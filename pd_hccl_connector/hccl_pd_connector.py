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
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadata)
from vllm.v1.core.sched.output import SchedulerOutput

from pd_hccl_connector.hccl_pd_engine import HcclPDEngine
from pd_hccl_connector.host_kv_cache import (
    compute_block_hashes, get_shared_cache)
from pd_hccl_connector.kv_transform import (
    BlockCryptoMeta, KVTransform, compute_block_seeds)
from pd_hccl_connector.perf_metrics import record_perf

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
    # producer: 该请求完整 prompt 的 block 链式 hash，用于写入/读取 host cache
    block_hashes: list[str] = field(default_factory=list)
    block_seeds: list[str] = field(default_factory=list)

@dataclass
class CacheLoadMeta:
    request_id: str
    block_ids: list[int]
    block_hashes: list[str]

@dataclass
class HcclPDConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)
    # producer: 本次 forward 前需要从 host cache H2D 注入的 prefix
    cache_loads: list[CacheLoadMeta] = field(default_factory=list)

    def add_request(self, request_id, block_ids, num_tokens,
                    block_hashes=None, block_seeds=None):
        self.requests.append(
            ReqMeta(request_id=request_id, block_ids=block_ids,
                    num_tokens=num_tokens,
                    block_hashes=block_hashes or [],
                    block_seeds=block_seeds or []))

    def add_cache_load(self, request_id, block_ids, block_hashes):
        self.cache_loads.append(
            CacheLoadMeta(request_id=request_id, block_ids=block_ids,
                          block_hashes=block_hashes))

class HcclPDConnector(KVConnectorBase_V1):

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole,
                 kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role,
                         kv_cache_config=kv_cache_config)
        self._block_size = vllm_config.cache_config.block_size
        self._requests_need_load: dict[str, Any] = {}
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer
        self.chunked_prefill: dict[str, Any] = {}

        crypto_mode = str(self.config.get_from_extra_config(
            "crypto_mode", "none"))
        crypto_key = self.config.get_from_extra_config("crypto_key", None)
        if crypto_key is not None:
            crypto_key = str(crypto_key)
        crypto_key_id = self.config.get_from_extra_config(
            "crypto_key_id", None)
        if crypto_key_id is not None:
            crypto_key_id = str(crypto_key_id)
        self._transform = KVTransform(
            crypto_mode, crypto_key, key_id=crypto_key_id)
        if self._transform.enabled:
            logger.info("[PD-CRYPTO] enabled mode=%s key_id=%s",
                        self._transform.mode, self._transform.key_id)

        # producer 侧 CPU DRAM 前缀缓存（Phase 1，仅减少 prefill 重算）
        self._host_cache = None
        self._producer_matched: dict[str, list[str]] = {}
        self._producer_dest: dict[str, list[int]] = {}
        if self.is_producer and bool(
                self.config.get_from_extra_config("enable_host_cache", False)):
            cache_bytes = int(self.config.get_from_extra_config(
                "host_cache_bytes", 100 * (1024 ** 3)))
            # scheduler/worker connector 在同一 EngineCore 进程，用同一 key 共享
            cache_key = f"pd-host-cache-{self.config.kv_port}"
            self._host_cache = get_shared_cache(cache_key, cache_bytes)
            logger.info("[PD-HOSTCACHE] enabled bytes=%d key=%s",
                        cache_bytes, cache_key)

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

    def register_kv_caches(self, kv_caches) -> None:
        # worker 侧拿到层名后告知 cache，用于判断一个 block 是否“所有层都齐”
        if self._host_cache is not None:
            self._host_cache.configure_layers(list(kv_caches.keys()))
            logger.info("[PD-HOSTCACHE] configured %d layers",
                        len(kv_caches))

    def _encode_request_tensor(self, tensor: torch.Tensor,
                               seeds: list[str], layer_name: str,
                               kv_index: int, request_id: str = ""):
        return self._transform.encode_blocks_with_meta(
            tensor, seeds, layer_name, kv_index, request_id=request_id)

    def _decode_request_tensor(self, tensor: torch.Tensor,
                               seeds: list[str], layer_name: str,
                               kv_index: int,
                               out_dtype: torch.dtype,
                               metas=None,
                               request_id: str = "") -> torch.Tensor:
        return self._transform.decode_blocks_with_meta(
            tensor, seeds, layer_name, kv_index, out_dtype, metas,
            request_id=request_id)

    @staticmethod
    def _wire_meta(metas):
        if metas is None:
            return None
        return [m.to_dict() for m in metas]

    def _parse_wire_meta(self, crypto):
        if crypto is None:
            return None
        if not isinstance(crypto, (list, tuple)):
            raise ValueError("crypto metadata must be a list of block dicts")
        metas = [BlockCryptoMeta.from_dict(item) for item in crypto]
        if self._transform.mode == "aes_gcm":
            for meta in metas:
                self._transform._validate_gcm_meta(meta)
        return metas

    # ==============================
    # Worker-side: load KV
    # ==============================
    def start_load_kv(self, forward_context: "ForwardContext",
                      **kwargs: Any) -> None:
        if self.is_producer:
            if self._host_cache is not None:
                self._load_prefix_from_host_cache(forward_context)
            return
        assert self.engine is not None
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
                # vLLM 0.19.x: attn layer's kv_cache is already the per-layer
                # KV buffer (Ascend: [k, v] list), no virtual_engine index.
                layer = kv_cache
                if isinstance(layer, (list, tuple)):
                    kvs = []
                    for i in range(len(layer)):
                        t, crypto = self.engine.recv_tensor_with_meta(
                            request.request_id, f"{layer_name}:{i}")
                        metas = self._parse_wire_meta(crypto)
                        t = self._decode_request_tensor(
                            t, request.block_seeds, layer_name, i,
                            layer[i].dtype, metas, request.request_id)
                        kvs.append(t)
                    inject_kv_into_layer(layer, kvs, request.block_ids,
                                         request.request_id)
                else:
                    tensor, crypto = self.engine.recv_tensor_with_meta(
                        request.request_id, layer_name)
                    metas = self._parse_wire_meta(crypto)
                    tensor = self._decode_request_tensor(
                        tensor, request.block_seeds, layer_name, 0,
                        layer.dtype, metas, request.request_id)
                    inject_kv_into_layer(layer, tensor, request.block_ids,
                                         request.request_id)
            logger.info("[PD-TRANSFER] consumer loaded req=%s blocks=%d "
                        "layers=%d", request.request_id, len(request.block_ids),
                        len(forward_context.no_compile_layers))

    def _load_prefix_from_host_cache(self, forward_context) -> None:
        """producer: 把命中的 prefix block 从 host cache H2D 注入 KV buffer。"""
        if not self.has_connector_metadata():
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, HcclPDConnectorMetadata):
            return
        if not metadata.cache_loads:
            return
        if forward_context.attn_metadata is None:
            return

        self._host_cache.configure_layers(
            list(forward_context.no_compile_layers.keys()))

        for load in metadata.cache_loads:
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]
                kv_cache = getattr(layer, "kv_cache", None)
                if kv_cache is None or not isinstance(kv_cache, (list, tuple)):
                    continue
                for i in range(len(kv_cache)):
                    dst = kv_cache[i]
                    for j, (block_hash, block_id) in enumerate(zip(
                            load.block_hashes, load.block_ids)):
                        t0 = time.perf_counter()
                        item = self._host_cache.get_layer_with_meta(
                            block_hash, layer_name)
                        if item is None:
                            continue
                        k_cpu, v_cpu, cache_meta = item
                        src = k_cpu if i == 0 else v_cpu
                        meta_dict = None
                        if isinstance(cache_meta, dict):
                            meta_dict = cache_meta.get("k" if i == 0 else "v")
                        if self._transform.mode == "aes_gcm":
                            meta = (BlockCryptoMeta.from_dict(meta_dict)
                                    if meta_dict is not None else None)
                            plain = self._transform.decode_with_meta(
                                src, block_hash, layer_name, i, dst.dtype,
                                meta=meta, block_index=j,
                                request_id=load.request_id)
                            dst[block_id] = plain.to(dst.device)
                        else:
                            encoded = src.to(dst.device)
                            if self._transform.enabled:
                                plain = self._transform.decode_with_meta(
                                    encoded, block_hash, layer_name, i,
                                    dst.dtype, meta=None, block_index=j,
                                    request_id=load.request_id)
                            else:
                                plain = encoded
                            dst[block_id] = plain
                        load_bytes = src.numel() * src.element_size()
                        record_perf(
                            "hostcache_load", load_bytes,
                            time.perf_counter() - t0,
                            mode=self._transform.mode,
                            request_id=load.request_id, layer=layer_name,
                            kv_index=i, block_index=j,
                            block_hash=block_hash)
            logger.info("[PD-HOSTCACHE] loaded prefix req=%s blocks=%d",
                        load.request_id, len(load.block_ids))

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
        for request in connector_metadata.requests:
            kv_cache = extract_kv_from_layer(kv_layer, request.block_ids)
            if kv_cache is None:
                logger.warning("Unsupported KV layout, skip %s",
                               request.request_id)
                continue
            send_pairs = None
            if isinstance(kv_cache, (list, tuple)):
                send_pairs = [
                    self._encode_request_tensor(
                        t, request.block_seeds, layer_name, i,
                        request.request_id)
                    for i, t in enumerate(kv_cache)
                ]
                for i, (t, metas) in enumerate(send_pairs):
                    self.engine.send_tensor(
                        request.request_id, f"{layer_name}:{i}", t,
                        crypto_meta=self._wire_meta(metas))
            else:
                send_tensor, send_metas = self._encode_request_tensor(
                    kv_cache, request.block_seeds, layer_name, 0,
                    request.request_id)
                self.engine.send_tensor(
                    request.request_id, layer_name, send_tensor,
                    crypto_meta=self._wire_meta(send_metas))

            # 写入 host cache：完整 prompt block 的 KV（D2H）
            if (self._host_cache is not None and request.block_hashes
                    and send_pairs is not None and len(send_pairs) >= 2):
                n = min(len(request.block_hashes), len(request.block_ids),
                        send_pairs[0][0].shape[0])
                for j in range(n):
                    k_meta = (send_pairs[0][1][j].to_dict()
                              if send_pairs[0][1] is not None else None)
                    v_meta = (send_pairs[1][1][j].to_dict()
                              if send_pairs[1][1] is not None else None)
                    cache_meta = (
                        {"k": k_meta, "v": v_meta}
                        if (k_meta is not None or v_meta is not None)
                        else None)
                    k_tensor = send_pairs[0][0][j]
                    v_tensor = send_pairs[1][0][j]
                    t0 = time.perf_counter()
                    self._host_cache.put_layer(
                        request.block_hashes[j], layer_name,
                        k_tensor, v_tensor, crypto_meta=cache_meta)
                    put_dt = time.perf_counter() - t0
                    put_bytes = (k_tensor.numel() * k_tensor.element_size()
                                 + v_tensor.numel() * v_tensor.element_size())
                    record_perf(
                        "hostcache_put", put_bytes, put_dt,
                        mode=self._transform.mode,
                        request_id=request.request_id, layer=layer_name,
                        block_index=j,
                        block_hash=request.block_hashes[j])
                logger.info("[PD-HOSTCACHE] stored %s req=%s blocks=%d",
                            layer_name, request.request_id, n)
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
            if self._host_cache is None:
                return 0, False
            prompt = request.prompt_token_ids or []
            block_size = self._block_size
            hashes = compute_block_hashes(prompt, block_size)
            if not hashes:
                return 0, False
            n = self._host_cache.count_prefix_hits(hashes)
            # 至少留 1 个 block 参与计算，避免 scheduler 的 num_new_tokens==0
            max_blocks = (len(prompt) - 1) // block_size
            n = min(n, max_blocks)
            if n <= 0:
                return 0, False
            self._producer_matched[request.request_id] = hashes[:n]
            logger.info("[PD-HOSTCACHE] hit req=%s blocks=%d tokens=%d",
                        request.request_id, n, n * block_size)
            return n * block_size, False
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
        if self.is_producer:
            if (num_external_tokens > 0
                    and request.request_id in self._producer_matched):
                self._producer_dest[request.request_id] = list(
                    blocks.get_block_ids()[0])
            return
        if num_external_tokens > 0:
            self._requests_need_load[request.request_id] = (
                request, blocks.get_block_ids()[0])

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = HcclPDConnectorMetadata()

        for new_req in scheduler_output.scheduled_new_reqs:
            if self.is_producer:
                rid = new_req.req_id
                # 首个调度步：登记需要从 host cache 注入的 prefix
                hit_hashes = self._producer_matched.pop(rid, None)
                if hit_hashes is not None:
                    dest = self._producer_dest.pop(rid, None)
                    if dest:
                        meta.add_cache_load(rid, dest[:len(hit_hashes)],
                                            hit_hashes)
                num_scheduled_tokens = (
                    scheduler_output.num_scheduled_tokens)[new_req.req_id]
                num_tokens = (num_scheduled_tokens +
                              new_req.num_computed_tokens)
                prompt = new_req.prompt_token_ids or []
                if num_tokens < len(prompt):
                    self.chunked_prefill[new_req.req_id] = (
                        new_req.block_ids[0], new_req.prompt_token_ids)
                    continue
                bh = (compute_block_hashes(prompt, self._block_size)
                      if self._host_cache is not None else [])
                bseeds = (compute_block_seeds(prompt, self._block_size)
                          if self._transform.enabled else [])
                meta.add_request(request_id=new_req.req_id,
                                 block_ids=list(new_req.block_ids[0]),
                                 num_tokens=len(prompt),
                                 block_hashes=bh,
                                 block_seeds=bseeds)
                continue
            if new_req.req_id in self._requests_need_load:
                prompt = new_req.prompt_token_ids or []
                bseeds = (compute_block_seeds(prompt, self._block_size)
                          if self._transform.enabled else [])
                meta.add_request(request_id=new_req.req_id,
                                 block_ids=list(new_req.block_ids[0]),
                                 num_tokens=len(prompt),
                                 block_seeds=bseeds)
                self._requests_need_load.pop(new_req.req_id)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            new_block_ids = cached_reqs.new_block_ids[i]
            resumed_from_preemption = req_id in cached_reqs.resumed_req_ids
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
                bh = (compute_block_hashes(prompt_token_ids, self._block_size)
                      if self._host_cache is not None else [])
                bseeds = (compute_block_seeds(prompt_token_ids,
                                              self._block_size)
                          if self._transform.enabled else [])
                meta.add_request(request_id=req_id, block_ids=block_ids,
                                 num_tokens=len(prompt_token_ids),
                                 block_hashes=bh,
                                 block_seeds=bseeds)
                self.chunked_prefill.pop(req_id, None)
                continue
            if not resumed_from_preemption:
                break
            if req_id in self._requests_need_load:
                request, _ = self._requests_need_load.pop(req_id)
                block_ids = list(new_block_ids[0])
                prompt = request.prompt_token_ids or []
                bseeds = (compute_block_seeds(prompt, self._block_size)
                          if self._transform.enabled else [])
                meta.add_request(request_id=req_id, block_ids=block_ids,
                                 num_tokens=0, block_seeds=bseeds)

        self._requests_need_load.clear()
        logger.info("[PD-DEBUG] build_connector_meta is_producer=%s "
                    "n_reqs=%d role_need_load=%d", self.is_producer,
                    len(meta.requests), len(self._requests_need_load))
        return meta

    def request_finished(self, request: "Request",
                         block_ids: list[int],
                         ) -> tuple[bool, Optional[dict[str, Any]]]:
        self.chunked_prefill.pop(request.request_id, None)
        self._producer_matched.pop(request.request_id, None)
        self._producer_dest.pop(request.request_id, None)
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
