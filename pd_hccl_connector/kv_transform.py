import hashlib
import hmac
import importlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass

import torch

from pd_hccl_connector.perf_metrics import record_perf


VALID_MODES = ("none", "xor", "orthogonal", "aes_ctr", "aes_gcm")
AES_CTR_OP_DIR_DEFAULT = "/workspace/kvcache-dev/aes_ctr_decrypt_op"
GCM_ALG = "AES-128-GCM"
GCM_NONCE_BYTES = 12
GCM_OP_MODULE_DEFAULT = "cpu_aes_gcm_operator"


@dataclass(frozen=True)
class BlockCryptoMeta:
    mode: str
    alg: str
    key_id: str
    nonce: bytes
    tag: bytes

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "alg": self.alg,
            "key_id": self.key_id,
            "nonce": self.nonce,
            "tag": self.tag,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BlockCryptoMeta":
        if not isinstance(data, dict):
            raise ValueError("crypto metadata must be a dict")
        nonce = data.get("nonce", b"")
        tag = data.get("tag", b"")
        if not isinstance(nonce, (bytes, bytearray)):
            raise ValueError("crypto metadata nonce must be bytes")
        if not isinstance(tag, (bytes, bytearray)):
            raise ValueError("crypto metadata tag must be bytes")
        return cls(
            mode=str(data.get("mode", "")),
            alg=str(data.get("alg", "")),
            key_id=str(data.get("key_id", "")),
            nonce=bytes(nonce),
            tag=bytes(tag),
        )


def compute_block_seeds(token_ids, block_size: int) -> list[str]:
    seeds: list[str] = []
    prev = b""
    for start in range(0, len(token_ids), block_size):
        block = token_ids[start:start + block_size]
        h = hashlib.sha256(prev)
        h.update(repr(list(block)).encode())
        digest = h.digest()
        seeds.append(digest.hex())
        prev = digest
    return seeds


def seed_at(seeds: list[str], index: int) -> str:
    if index < len(seeds):
        return seeds[index]
    if not seeds:
        h = hashlib.sha256(b"pd-empty-seed")
        for _ in range(index + 1):
            h = hashlib.sha256(h.digest())
        return h.hexdigest()
    h = hashlib.sha256(seeds[-1].encode())
    for _ in range(index - len(seeds) + 1):
        h = hashlib.sha256(h.digest())
    return h.hexdigest()


def _int_dtype_for(tensor: torch.Tensor) -> torch.dtype:
    size = tensor.element_size()
    if size == 1:
        return torch.int8
    if size == 2:
        return torch.int16
    if size == 4:
        return torch.int32
    raise ValueError(f"Unsupported tensor element size for XOR: {size}")


class KVTransform:
    def __init__(self, mode: str = "none", key_hex: str | None = None,
                 key_id: str | None = None):
        mode = (mode or "none").strip().lower()
        if mode not in VALID_MODES:
            raise ValueError(
                f"Unsupported crypto_mode={mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        self.enabled = mode != "none"
        self.master_key = b""
        if self.enabled:
            raw = key_hex
            if raw is None or raw == "":
                raw = os.environ.get("KV_CRYPTO_KEY", "")
            raw = (raw or "").strip()
            if not raw:
                raise ValueError(
                    f"crypto_mode={mode} requires KV_CRYPTO_KEY or "
                    "kv_connector_extra_config.crypto_key (hex string)")
            try:
                self.master_key = bytes.fromhex(raw)
            except ValueError as exc:
                raise ValueError(
                    "crypto key must be a hexadecimal string") from exc
            if len(self.master_key) < 16:
                raise ValueError(
                    f"crypto key must be at least 16 bytes, got "
                    f"{len(self.master_key)}")
        if self.enabled:
            if key_id is None or str(key_id).strip() == "":
                key_id = hmac.new(
                    self.master_key, b"pd-crypto-key-id",
                    hashlib.sha256).hexdigest()[:16]
            self.key_id = str(key_id).strip()
        else:
            self.key_id = ""
        self._lock = threading.Lock()
        self._xor_masks: dict = {}
        self._orth_mats: dict = {}
        self._aes_keys: dict = {}
        self._aes_op = None
        self._gcm_op = None

    def _derive(self, label: str, msg: str) -> bytes:
        payload = f"{self.mode}|{label}|{msg}".encode()
        return hmac.new(self.master_key, payload, hashlib.sha256).digest()

    def _get_xor_mask(self, tensor: torch.Tensor, layer_name: str,
                      kv_index: int) -> torch.Tensor:
        key = (layer_name, kv_index, tuple(tensor.shape),
               tensor.dtype, str(tensor.device))
        with self._lock:
            mask = self._xor_masks.get(key)
            if mask is not None:
                return mask
        digest = self._derive("xor-mask", f"{layer_name}|{kv_index}")
        g = torch.Generator().manual_seed(
            int.from_bytes(digest[:8], "little"))
        nbytes = tensor.numel() * tensor.element_size()
        raw = torch.randint(0, 256, (nbytes,), dtype=torch.uint8,
                            generator=g)
        int_dt = _int_dtype_for(tensor)
        mask = raw.view(int_dt).view(tensor.shape).to(tensor.device)
        with self._lock:
            self._xor_masks[key] = mask
        return mask

    def _xor_tweak(self, seed: str, layer_name: str, kv_index: int,
                   element_size: int) -> int:
        digest = self._derive("xor-tweak", f"{seed}|{layer_name}|{kv_index}")
        bits = element_size * 8
        raw = int.from_bytes(digest[:element_size], "little")
        raw &= (1 << bits) - 1
        if raw >= (1 << (bits - 1)):
            raw -= (1 << bits)
        return raw

    def _xor_block(self, tensor: torch.Tensor, seed: str, layer_name: str,
                   kv_index: int) -> torch.Tensor:
        mask = self._get_xor_mask(tensor, layer_name, kv_index)
        int_dt = _int_dtype_for(tensor)
        if seed:
            tweak = self._xor_tweak(seed, layer_name, kv_index,
                                    tensor.element_size())
            if tweak:
                mask = mask ^ tweak
        flat = tensor.contiguous().view(int_dt).reshape(-1)
        out = flat ^ mask.reshape(-1)
        return out.view(tensor.dtype).view(tensor.shape)

    def _get_orth_matrix(self, layer_name: str, kv_index: int,
                         head_dim: int, device: torch.device) -> torch.Tensor:
        key = (layer_name, kv_index, head_dim, str(device))
        with self._lock:
            q = self._orth_mats.get(key)
            if q is not None:
                return q
        digest = self._derive("orth", f"{layer_name}|{kv_index}|{head_dim}")
        g = torch.Generator().manual_seed(
            int.from_bytes(digest[:8], "little"))
        a = torch.randn(head_dim, head_dim, dtype=torch.float32, generator=g)
        q_cpu, _ = torch.linalg.qr(a)
        q = q_cpu.contiguous().to(device=device, dtype=torch.float32)
        with self._lock:
            self._orth_mats[key] = q
        return q

    def _orth_encode(self, tensor: torch.Tensor, layer_name: str,
                     kv_index: int) -> torch.Tensor:
        head_dim = tensor.shape[-1]
        q = self._get_orth_matrix(layer_name, kv_index, head_dim,
                                  tensor.device)
        x = tensor.reshape(-1, head_dim).to(torch.float32)
        y = x @ q.T
        return y.reshape(tensor.shape).contiguous()

    def _orth_decode(self, tensor: torch.Tensor, layer_name: str,
                     kv_index: int, out_dtype: torch.dtype) -> torch.Tensor:
        head_dim = tensor.shape[-1]
        q = self._get_orth_matrix(layer_name, kv_index, head_dim,
                                  tensor.device)
        y = tensor.reshape(-1, head_dim).to(torch.float32)
        x = y @ q
        return x.reshape(tensor.shape).to(out_dtype).contiguous()

    def _load_aes_op(self):
        with self._lock:
            if self._aes_op is not None:
                return self._aes_op
        op_dir = os.environ.get("AES_CTR_OP_DIR", AES_CTR_OP_DIR_DEFAULT)
        parent = os.path.dirname(op_dir)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            import aes_ctr_decrypt_op as op
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load AES-CTR extension from {op_dir}: {exc}"
            ) from exc
        with self._lock:
            self._aes_op = op
        return op

    def _aes_key_bytes(self, seed: str, layer_name: str,
                       kv_index: int) -> bytes:
        digest = self._derive("aes_ctr", f"{seed}|{layer_name}|{kv_index}")
        return digest[:16]

    def _store_aes_keys(self, items) -> None:
        with self._lock:
            if len(self._aes_keys) + len(items) > 8192:
                self._aes_keys.clear()
            for hex_key, key in items:
                self._aes_keys[hex_key] = key

    def _get_aes_key(self, seed: str, layer_name: str,
                     kv_index: int) -> torch.Tensor:
        kb = self._aes_key_bytes(seed, layer_name, kv_index)
        hex_key = kb.hex()
        with self._lock:
            key = self._aes_keys.get(hex_key)
            if key is not None:
                return key
        key = torch.tensor(list(kb), dtype=torch.uint8, device="npu")
        self._store_aes_keys([(hex_key, key)])
        return key

    def _get_aes_keys_batch(self, seeds: list[str], layer_name: str,
                            kv_index: int, nblocks: int) -> list[torch.Tensor]:
        keys: list[torch.Tensor | None] = [None] * nblocks
        missing_hex: list[str] = []
        missing_bytes: list[list[int]] = []
        missing_pos: list[int] = []
        key_bytes_by_pos = []
        for j in range(nblocks):
            kb = self._aes_key_bytes(seed_at(seeds, j), layer_name, kv_index)
            hex_key = kb.hex()
            key_bytes_by_pos.append((hex_key, kb))
            with self._lock:
                key = self._aes_keys.get(hex_key)
            keys[j] = key
            if key is None:
                missing_hex.append(hex_key)
                missing_bytes.append(list(kb))
                missing_pos.append(j)
        if missing_pos:
            new_tensors = torch.tensor(
                missing_bytes, dtype=torch.uint8, device="npu")
            to_store = []
            for idx, j in enumerate(missing_pos):
                key = new_tensors[idx]
                keys[j] = key
                to_store.append((missing_hex[idx], key))
            self._store_aes_keys(to_store)
        return keys

    def _load_gcm_op(self):
        with self._lock:
            if self._gcm_op is not None:
                return self._gcm_op
        module_name = os.environ.get(
            "AES_GCM_OP_MODULE", GCM_OP_MODULE_DEFAULT)
        try:
            op = importlib.import_module(module_name)
            if not (hasattr(op, "encrypt") and hasattr(op, "decrypt")):
                raise TypeError(
                    f"{module_name} must expose encrypt() and decrypt()")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load AES-GCM operator {module_name}: {exc}"
            ) from exc
        with self._lock:
            self._gcm_op = op
        return op

    def _gcm_key_bytes(self, seed: str, layer_name: str,
                       kv_index: int) -> bytes:
        digest = self._derive(
            "aes_gcm_key", f"{seed}|{layer_name}|{kv_index}")
        return digest[:16]

    def _gcm_aad(self, seed: str, layer_name: str, kv_index: int,
                 block_index: int) -> bytes:
        payload = {
            "version": 1,
            "mode": self.mode,
            "alg": GCM_ALG,
            "key_id": self.key_id,
            "seed": seed,
            "layer": layer_name,
            "kv": int(kv_index),
            "block_index": int(block_index),
        }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _validate_gcm_meta(self, meta) -> BlockCryptoMeta:
        if meta is None:
            raise ValueError("aes_gcm mode requires per-block crypto metadata")
        if isinstance(meta, dict):
            meta = BlockCryptoMeta.from_dict(meta)
        if not isinstance(meta, BlockCryptoMeta):
            raise ValueError("invalid AES-GCM crypto metadata")
        if meta.mode != self.mode or meta.alg != GCM_ALG:
            raise ValueError(
                f"AES-GCM meta mismatch: mode={meta.mode} alg={meta.alg}")
        if meta.key_id != self.key_id:
            raise ValueError(
                f"AES-GCM key_id mismatch: meta={meta.key_id} "
                f"current={self.key_id}")
        return meta

    def _aes_gcm_encode_block(self, tensor: torch.Tensor, seed: str,
                              layer_name: str, kv_index: int,
                              block_index: int
                              ) -> tuple[torch.Tensor, BlockCryptoMeta]:
        op = self._load_gcm_op()
        key = self._gcm_key_bytes(seed, layer_name, kv_index)
        nonce = os.urandom(GCM_NONCE_BYTES)
        aad = self._gcm_aad(seed, layer_name, kv_index, block_index)
        cpu_in = tensor.detach().to("cpu").contiguous()
        cpu_ct, tag = op.encrypt(cpu_in, key, nonce, aad)
        if not isinstance(cpu_ct, torch.Tensor):
            raise TypeError("AES-GCM operator encrypt must return a tensor")
        if not isinstance(tag, (bytes, bytearray)):
            tag = bytes(tag)
        meta = BlockCryptoMeta(
            mode=self.mode, alg=GCM_ALG, key_id=self.key_id,
            nonce=bytes(nonce), tag=bytes(tag))
        return cpu_ct.to(device=tensor.device), meta

    def _aes_gcm_decode_block(self, tensor: torch.Tensor, seed: str,
                              layer_name: str, kv_index: int,
                              out_dtype: torch.dtype,
                              meta: BlockCryptoMeta,
                              block_index: int) -> torch.Tensor:
        op = self._load_gcm_op()
        key = self._gcm_key_bytes(seed, layer_name, kv_index)
        aad = self._gcm_aad(seed, layer_name, kv_index, block_index)
        cpu_in = tensor.detach().to("cpu").contiguous()
        cpu_plain = op.decrypt(
            cpu_in, key, meta.nonce, aad, meta.tag)
        if not isinstance(cpu_plain, torch.Tensor):
            raise TypeError("AES-GCM operator decrypt must return a tensor")
        return cpu_plain.to(device=tensor.device, dtype=out_dtype)

    def _aes_gcm_blocks(self, tensor: torch.Tensor, seeds: list[str],
                        layer_name: str, kv_index: int
                        ) -> tuple[torch.Tensor, list[BlockCryptoMeta]]:
        nblocks = tensor.shape[0]
        if nblocks == 0:
            return tensor, []
        op = self._load_gcm_op()
        cts = []
        metas = []
        for j in range(nblocks):
            seed = seed_at(seeds, j)
            key = self._gcm_key_bytes(seed, layer_name, kv_index)
            nonce = os.urandom(GCM_NONCE_BYTES)
            aad = self._gcm_aad(seed, layer_name, kv_index, j)
            cpu_in = tensor[j].detach().to("cpu").contiguous()
            cpu_ct, tag = op.encrypt(cpu_in, key, nonce, aad)
            if not isinstance(cpu_ct, torch.Tensor):
                raise TypeError(
                    "AES-GCM operator encrypt must return a tensor")
            if not isinstance(tag, (bytes, bytearray)):
                tag = bytes(tag)
            cts.append(cpu_ct)
            metas.append(BlockCryptoMeta(
                mode=self.mode, alg=GCM_ALG, key_id=self.key_id,
                nonce=bytes(nonce), tag=bytes(tag)))
        out = torch.stack(cts, dim=0).to(
            device=tensor.device, dtype=tensor.dtype).contiguous()
        return out, metas

    def _aes_gcm_decode_blocks(self, tensor: torch.Tensor,
                               seeds: list[str], layer_name: str,
                               kv_index: int, out_dtype: torch.dtype,
                               metas) -> torch.Tensor:
        nblocks = tensor.shape[0]
        if nblocks == 0:
            return tensor
        if metas is None or len(metas) != nblocks:
            raise ValueError(
                f"aes_gcm expects {nblocks} block metadata entries, "
                f"got {None if metas is None else len(metas)}")
        op = self._load_gcm_op()
        plains = []
        for j in range(nblocks):
            meta = self._validate_gcm_meta(metas[j])
            seed = seed_at(seeds, j)
            key = self._gcm_key_bytes(seed, layer_name, kv_index)
            aad = self._gcm_aad(seed, layer_name, kv_index, j)
            cpu_in = tensor[j].detach().to("cpu").contiguous()
            cpu_plain = op.decrypt(cpu_in, key, meta.nonce, aad, meta.tag)
            if not isinstance(cpu_plain, torch.Tensor):
                raise TypeError(
                    "AES-GCM operator decrypt must return a tensor")
            plains.append(cpu_plain)
        return torch.stack(plains, dim=0).to(
            device=tensor.device, dtype=out_dtype).contiguous()

    def encode_with_meta(self, tensor: torch.Tensor, seed: str,
                         layer_name: str, kv_index: int,
                         block_index: int = 0,
                         request_id: str = ""
                         ) -> tuple[torch.Tensor, BlockCryptoMeta | None]:
        if not self.enabled:
            return tensor, None
        t0 = time.perf_counter()
        if self.mode == "aes_gcm":
            out, meta = self._aes_gcm_encode_block(
                tensor, seed, layer_name, kv_index, block_index)
        else:
            out, meta = self.encode(
                tensor, seed, layer_name, kv_index), None
        dt = time.perf_counter() - t0
        in_bytes = tensor.numel() * tensor.element_size()
        out_bytes = out.numel() * out.element_size()
        record_perf(
            "transform_encode", out_bytes, dt, mode=self.mode,
            request_id=request_id, layer=layer_name, kv_index=kv_index,
            nblocks=1, input_bytes=in_bytes, output_bytes=out_bytes)
        return out, meta

    def decode_with_meta(self, tensor: torch.Tensor, seed: str,
                         layer_name: str, kv_index: int,
                         out_dtype: torch.dtype | None = None,
                         meta=None,
                         block_index: int = 0,
                         request_id: str = "") -> torch.Tensor:
        if not self.enabled:
            return tensor
        t0 = time.perf_counter()
        if self.mode == "aes_gcm":
            meta = self._validate_gcm_meta(meta)
            if out_dtype is None:
                out_dtype = tensor.dtype
            out = self._aes_gcm_decode_block(
                tensor, seed, layer_name, kv_index, out_dtype, meta,
                block_index)
        else:
            out = self.decode(tensor, seed, layer_name, kv_index,
                              out_dtype=out_dtype)
        dt = time.perf_counter() - t0
        in_bytes = tensor.numel() * tensor.element_size()
        out_bytes = out.numel() * out.element_size()
        record_perf(
            "transform_decode", in_bytes, dt, mode=self.mode,
            request_id=request_id, layer=layer_name, kv_index=kv_index,
            nblocks=1, input_bytes=in_bytes, output_bytes=out_bytes)
        return out

    def encode_blocks_with_meta(self, tensor: torch.Tensor,
                                seeds: list[str], layer_name: str,
                                kv_index: int, request_id: str = ""
                                ) -> tuple[torch.Tensor, list | None]:
        if not self.enabled or tensor.shape[0] == 0:
            return tensor, ([] if self.mode == "aes_gcm" else None)
        t0 = time.perf_counter()
        if self.mode == "aes_gcm":
            out, metas = self._aes_gcm_blocks(
                tensor, seeds, layer_name, kv_index)
        else:
            out, metas = self.encode_blocks(
                tensor, seeds, layer_name, kv_index), None
        dt = time.perf_counter() - t0
        in_bytes = tensor.numel() * tensor.element_size()
        out_bytes = out.numel() * out.element_size()
        record_perf(
            "transform_encode", out_bytes, dt, mode=self.mode,
            request_id=request_id, layer=layer_name, kv_index=kv_index,
            nblocks=tensor.shape[0], input_bytes=in_bytes,
            output_bytes=out_bytes)
        return out, metas

    def decode_blocks_with_meta(self, tensor: torch.Tensor,
                                seeds: list[str], layer_name: str,
                                kv_index: int, out_dtype: torch.dtype,
                                metas, request_id: str = ""
                                ) -> torch.Tensor:
        if not self.enabled or tensor.shape[0] == 0:
            return tensor
        t0 = time.perf_counter()
        if self.mode == "aes_gcm":
            out = self._aes_gcm_decode_blocks(
                tensor, seeds, layer_name, kv_index, out_dtype, metas)
        else:
            out = self.decode_blocks(
                tensor, seeds, layer_name, kv_index, out_dtype)
        dt = time.perf_counter() - t0
        in_bytes = tensor.numel() * tensor.element_size()
        out_bytes = out.numel() * out.element_size()
        record_perf(
            "transform_decode", in_bytes, dt, mode=self.mode,
            request_id=request_id, layer=layer_name, kv_index=kv_index,
            nblocks=tensor.shape[0], input_bytes=in_bytes,
            output_bytes=out_bytes)
        return out

    def _check_aes_size(self, tensor: torch.Tensor) -> None:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes % 2 != 0 or nbytes < 256:
            raise ValueError(
                f"AES-CTR input must have even size >=256 bytes, got {nbytes}")

    def _aes_transform_with_key(self, tensor: torch.Tensor,
                                key: torch.Tensor) -> torch.Tensor:
        self._check_aes_size(tensor)
        op = self._load_aes_op()
        src = tensor.contiguous()
        out = torch.empty_like(src)
        in_u8 = src.view(torch.uint8)
        out_u8 = out.view(torch.uint8)
        ws_size = op.npu_aes_ctr_workspace_size(in_u8, key, out_u8)
        ws = torch.empty(ws_size, dtype=torch.uint8, device=src.device)
        op.npu_aes_ctr_decrypt_out_async(in_u8, key, out_u8, ws)
        torch.npu.synchronize()
        return out

    def _aes_transform(self, tensor: torch.Tensor, seed: str,
                       layer_name: str, kv_index: int) -> torch.Tensor:
        key = self._get_aes_key(seed, layer_name, kv_index)
        return self._aes_transform_with_key(tensor, key)

    def _aes_blocks(self, tensor: torch.Tensor, seeds: list[str],
                    layer_name: str, kv_index: int) -> torch.Tensor:
        nblocks = tensor.shape[0]
        if nblocks == 0:
            return tensor
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self._check_aes_size(tensor[0])
        keys = self._get_aes_keys_batch(seeds, layer_name, kv_index, nblocks)
        op = self._load_aes_op()
        out = torch.empty_like(tensor)
        first_in = tensor[0].view(torch.uint8)
        first_out = out[0].view(torch.uint8)
        ws_size = op.npu_aes_ctr_workspace_size(first_in, keys[0], first_out)
        ws = torch.empty(ws_size, dtype=torch.uint8, device=tensor.device)
        for j in range(nblocks):
            op.npu_aes_ctr_decrypt_out_async(
                tensor[j].view(torch.uint8), keys[j],
                out[j].view(torch.uint8), ws)
        torch.npu.synchronize()
        return out

    def encode(self, tensor: torch.Tensor, seed: str, layer_name: str,
               kv_index: int) -> torch.Tensor:
        if not self.enabled:
            return tensor
        if self.mode == "aes_gcm":
            raise ValueError("aes_gcm mode requires encode_with_meta API")
        if self.mode == "xor":
            return self._xor_block(tensor, seed, layer_name, kv_index)
        if self.mode == "orthogonal":
            return self._orth_encode(tensor, layer_name, kv_index)
        return self._aes_transform(tensor, seed, layer_name, kv_index)

    def decode(self, tensor: torch.Tensor, seed: str, layer_name: str,
               kv_index: int,
               out_dtype: torch.dtype | None = None) -> torch.Tensor:
        if not self.enabled:
            return tensor
        if self.mode == "aes_gcm":
            raise ValueError("aes_gcm mode requires decode_with_meta API")
        if self.mode == "xor":
            return self._xor_block(tensor, seed, layer_name, kv_index)
        if self.mode == "orthogonal":
            if out_dtype is None:
                out_dtype = tensor.dtype
            return self._orth_decode(tensor, layer_name, kv_index, out_dtype)
        return self._aes_transform(tensor, seed, layer_name, kv_index)

    def _xor_blocks(self, tensor: torch.Tensor, seeds: list[str],
                    layer_name: str, kv_index: int) -> torch.Tensor:
        mask = self._get_xor_mask(tensor[0], layer_name, kv_index)
        int_dt = _int_dtype_for(tensor)
        nblocks = tensor.shape[0]
        tweaks = [
            self._xor_tweak(seed_at(seeds, j), layer_name, kv_index,
                            tensor.element_size())
            for j in range(nblocks)
        ]
        mask_shape = (nblocks,) + (1,) * (tensor.ndim - 1)
        tweak_t = torch.tensor(tweaks, dtype=int_dt,
                               device=tensor.device).view(mask_shape)
        full_mask = mask.unsqueeze(0) ^ tweak_t
        out = tensor.contiguous().view(int_dt) ^ full_mask
        return out.view(tensor.dtype).view(tensor.shape)

    def encode_blocks(self, tensor: torch.Tensor, seeds: list[str],
                      layer_name: str, kv_index: int) -> torch.Tensor:
        if not self.enabled or tensor.shape[0] == 0:
            return tensor
        if self.mode == "aes_gcm":
            raise ValueError("aes_gcm mode requires encode_blocks_with_meta API")
        if self.mode == "orthogonal":
            return self._orth_encode(tensor, layer_name, kv_index)
        if self.mode == "xor":
            return self._xor_blocks(tensor, seeds, layer_name, kv_index)
        return self._aes_blocks(tensor, seeds, layer_name, kv_index)

    def decode_blocks(self, tensor: torch.Tensor, seeds: list[str],
                      layer_name: str, kv_index: int,
                      out_dtype: torch.dtype) -> torch.Tensor:
        if not self.enabled or tensor.shape[0] == 0:
            return tensor
        if self.mode == "aes_gcm":
            raise ValueError("aes_gcm mode requires decode_blocks_with_meta API")
        if self.mode == "orthogonal":
            return self._orth_decode(tensor, layer_name, kv_index, out_dtype)
        if self.mode == "xor":
            return self._xor_blocks(tensor, seeds, layer_name, kv_index)
        return self._aes_blocks(tensor, seeds, layer_name, kv_index)
