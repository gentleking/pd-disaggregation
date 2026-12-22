import hashlib
import hmac
import os
import sys
import threading

import torch


VALID_MODES = ("none", "xor", "orthogonal", "aes_ctr")
AES_CTR_OP_DIR_DEFAULT = "/workspace/kvcache-dev/aes_ctr_decrypt_op"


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
    def __init__(self, mode: str = "none", key_hex: str | None = None):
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
        self._lock = threading.Lock()
        self._xor_masks: dict = {}
        self._orth_mats: dict = {}
        self._aes_keys: dict = {}
        self._aes_op = None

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
        if self.mode == "orthogonal":
            return self._orth_decode(tensor, layer_name, kv_index, out_dtype)
        if self.mode == "xor":
            return self._xor_blocks(tensor, seeds, layer_name, kv_index)
        return self._aes_blocks(tensor, seeds, layer_name, kv_index)
