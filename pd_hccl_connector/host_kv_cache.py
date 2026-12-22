# SPDX-License-Identifier: Apache-2.0
"""CPU DRAM 前缀 KV 缓存（block 粒度，LRU）。

用于 producer(prefill) 侧：重复前缀的 KV 直接从主机内存 H2D 注入，跳过重算。

注意：vLLM V1 在 TP=1 + multiprocessing 下，scheduler-side 与 worker-side
connector 位于同一 EngineCore 进程，因此用模块级单例（按 cache_key 区分实例）
即可让调度器看到 worker 写入的缓存。跨进程部署时需改为显式 IPC。
"""
import hashlib
import threading
from collections import OrderedDict
from typing import Optional

import torch


def compute_block_hashes(token_ids, block_size: int) -> list[str]:
    """计算从位置 0 开始的链式 block hash。

    链式 hash 保证只有“整段前缀完全一致”的 block 才会命中，同时也保证 RoPE
    的绝对位置一致（缓存只用于从头开始的前缀）。
    """
    hashes: list[str] = []
    prev = b""
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        block = token_ids[start:start + block_size]
        h = hashlib.sha256(prev)
        h.update(repr(list(block)).encode())
        digest = h.digest()
        hashes.append(digest.hex())
        prev = digest
    return hashes


def _meta_nbytes(meta) -> int:
    if meta is None:
        return 0
    if isinstance(meta, (bytes, bytearray)):
        return len(meta)
    if isinstance(meta, str):
        return len(meta.encode("utf-8"))
    if isinstance(meta, dict):
        return sum(_meta_nbytes(k) + _meta_nbytes(v)
                   for k, v in meta.items())
    if isinstance(meta, (list, tuple)):
        return sum(_meta_nbytes(x) for x in meta)
    return 0


def _entry_nbytes(entry) -> int:
    k, v = entry[0], entry[1]
    meta = entry[2] if len(entry) > 2 else None
    return (k.numel() * k.element_size() + v.numel() * v.element_size()
            + _meta_nbytes(meta))


class HostKVCache:
    """按 block_hash 存单 block 的 KV（每层 k/v 一个 CPU tensor + 可选密文元数据）。"""

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._blocks: "OrderedDict[str, dict[str, tuple]]" = OrderedDict()
        self._block_bytes: dict[str, int] = {}
        self._total_bytes = 0
        self._layer_names: Optional[set[str]] = None
        self.hits = 0
        self.misses = 0

    def configure_layers(self, layer_names) -> None:
        with self._lock:
            self._layer_names = set(layer_names)

    def contains_block(self, block_hash: str) -> bool:
        with self._lock:
            entry = self._blocks.get(block_hash)
            if entry is None or self._layer_names is None:
                return False
            return self._layer_names.issubset(entry.keys())

    def count_prefix_hits(self, hashes: list[str]) -> int:
        """返回从 0 开始连续命中的 block 数。"""
        n = 0
        for h in hashes:
            if self.contains_block(h):
                n += 1
            else:
                break
        return n

    def get_layer(self, block_hash: str,
                  layer_name: str) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        with self._lock:
            entry = self._blocks.get(block_hash)
            if entry is None or layer_name not in entry:
                return None
            self._blocks.move_to_end(block_hash)
            item = entry[layer_name]
            return item[0], item[1]

    def get_layer_with_meta(self, block_hash: str,
                            layer_name: str) -> Optional[tuple]:
        with self._lock:
            entry = self._blocks.get(block_hash)
            if entry is None or layer_name not in entry:
                return None
            self._blocks.move_to_end(block_hash)
            item = entry[layer_name]
            meta = item[2] if len(item) > 2 else None
            return item[0], item[1], meta

    def put_layer(self, block_hash: str, layer_name: str,
                  k: torch.Tensor, v: torch.Tensor,
                  crypto_meta=None) -> None:
        k = k.detach().to("cpu").contiguous()
        v = v.detach().to("cpu").contiguous()
        if isinstance(k, torch.Tensor) and k.device.type != "cpu":
            k = k.cpu()
        if isinstance(v, torch.Tensor) and v.device.type != "cpu":
            v = v.cpu()
        nbytes = (k.numel() * k.element_size()
                  + v.numel() * v.element_size()
                  + _meta_nbytes(crypto_meta))
        with self._lock:
            entry = self._blocks.get(block_hash)
            if entry is None:
                entry = {}
                self._blocks[block_hash] = entry
                self._block_bytes[block_hash] = 0
            old = entry.get(layer_name)
            if old is not None:
                old_bytes = _entry_nbytes(old)
                self._total_bytes -= old_bytes
                self._block_bytes[block_hash] -= old_bytes
            entry[layer_name] = (k, v, crypto_meta)
            self._total_bytes += nbytes
            self._block_bytes[block_hash] += nbytes
            self._blocks.move_to_end(block_hash)
            self._evict_locked()

    def _evict_locked(self) -> None:
        while self._total_bytes > self.max_bytes and self._blocks:
            _, entry = self._blocks.popitem(last=False)
            evicted_bytes = sum(_entry_nbytes(item)
                                for item in entry.values())
            self._total_bytes -= evicted_bytes

    def stats(self) -> dict:
        with self._lock:
            return {
                "blocks": len(self._blocks),
                "layers_configured": (len(self._layer_names)
                                      if self._layer_names else 0),
                "total_bytes": self._total_bytes,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }

    def clear(self) -> None:
        with self._lock:
            self._blocks.clear()
            self._block_bytes.clear()
            self._total_bytes = 0


_CACHES: dict[str, HostKVCache] = {}
_CACHES_LOCK = threading.Lock()


def get_shared_cache(cache_key: str, max_bytes: int) -> HostKVCache:
    with _CACHES_LOCK:
        cache = _CACHES.get(cache_key)
        if cache is None:
            cache = HostKVCache(max_bytes)
            _CACHES[cache_key] = cache
        return cache
