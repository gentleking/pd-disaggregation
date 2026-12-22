from typing import Sequence

import numpy as np
import torch
from Crypto.Cipher import AES


VALID_KEY_LENGTHS = (16, 24, 32)
NONCE_BYTES = 12
TAG_BYTES = 16


class AesGcmError(ValueError):
    pass


class AesGcmAuthenticationError(AesGcmError):
    pass


def _as_bytes(value, name: str) -> bytes:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise AesGcmError(f"{name} tensor must be on CPU")
        arr = value.detach().contiguous().view(torch.uint8).reshape(-1)
        return arr.numpy().tobytes()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"{name} must be bytes-like or CPU uint8 tensor")


def _validate_key(key: bytes) -> None:
    if len(key) not in VALID_KEY_LENGTHS:
        raise AesGcmError(
            f"AES-GCM key must be 16/24/32 bytes, got {len(key)}")


def _validate_nonce(nonce: bytes) -> None:
    if len(nonce) != NONCE_BYTES:
        raise AesGcmError(
            f"AES-GCM nonce must be {NONCE_BYTES} bytes, got {len(nonce)}")


def _validate_tag(tag: bytes) -> None:
    if len(tag) != TAG_BYTES:
        raise AesGcmError(
            f"AES-GCM tag must be {TAG_BYTES} bytes, got {len(tag)}")


def _check_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device.type != "cpu":
        raise AesGcmError(f"{name} must be a CPU tensor")
    return tensor.detach().contiguous()


def _tensor_to_bytes(tensor: torch.Tensor, name: str) -> bytes:
    t = _check_tensor(tensor, name)
    return t.view(torch.uint8).reshape(-1).numpy().tobytes()


def _bytes_to_tensor(data: bytes, dtype: torch.dtype,
                     shape) -> torch.Tensor:
    arr = np.frombuffer(data, dtype=np.uint8).copy()
    t = torch.from_numpy(arr)
    elem_size = torch.empty((), dtype=dtype).element_size()
    expected = int(np.prod(tuple(shape))) if len(shape) > 0 else 1
    if t.numel() != expected * elem_size:
        raise AesGcmError(
            f"decoded byte length mismatch: got {t.numel()}, "
            f"expected {expected * elem_size}")
    return t.view(dtype).reshape(tuple(shape))


def encrypt(plaintext: torch.Tensor, key, nonce, aad) -> tuple[torch.Tensor, bytes]:
    key_b = _as_bytes(key, "key")
    nonce_b = _as_bytes(nonce, "nonce")
    aad_b = _as_bytes(aad, "aad")
    _validate_key(key_b)
    _validate_nonce(nonce_b)
    plain_b = _tensor_to_bytes(plaintext, "plaintext")
    cipher = AES.new(key_b, AES.MODE_GCM, nonce=nonce_b, mac_len=TAG_BYTES)
    cipher.update(aad_b)
    ciphertext_b, tag_b = cipher.encrypt_and_digest(plain_b)
    ciphertext = _bytes_to_tensor(
        ciphertext_b, plaintext.dtype, plaintext.shape)
    return ciphertext, tag_b


def decrypt(ciphertext: torch.Tensor, key, nonce, aad,
            tag) -> torch.Tensor:
    key_b = _as_bytes(key, "key")
    nonce_b = _as_bytes(nonce, "nonce")
    aad_b = _as_bytes(aad, "aad")
    tag_b = _as_bytes(tag, "tag")
    _validate_key(key_b)
    _validate_nonce(nonce_b)
    _validate_tag(tag_b)
    cipher_b = _tensor_to_bytes(ciphertext, "ciphertext")
    cipher = AES.new(key_b, AES.MODE_GCM, nonce=nonce_b, mac_len=TAG_BYTES)
    cipher.update(aad_b)
    try:
        plain_b = cipher.decrypt_and_verify(cipher_b, tag_b)
    except ValueError as exc:
        raise AesGcmAuthenticationError(
            "AES-GCM authentication failed") from exc
    return _bytes_to_tensor(plain_b, ciphertext.dtype, ciphertext.shape)


def encrypt_blocks(plaintexts: Sequence[torch.Tensor], keys: Sequence,
                   nonces: Sequence, aads: Sequence
                   ) -> tuple[list[torch.Tensor], list[bytes]]:
    if not (len(plaintexts) == len(keys) == len(nonces) == len(aads)):
        raise AesGcmError("encrypt_blocks: sequence lengths must match")
    ciphertexts = []
    tags = []
    for i in range(len(plaintexts)):
        ct, tag = encrypt(plaintexts[i], keys[i], nonces[i], aads[i])
        ciphertexts.append(ct)
        tags.append(tag)
    return ciphertexts, tags


def decrypt_blocks(ciphertexts: Sequence[torch.Tensor], keys: Sequence,
                   nonces: Sequence, aads: Sequence,
                   tags: Sequence) -> list[torch.Tensor]:
    if not (len(ciphertexts) == len(keys) == len(nonces)
            == len(aads) == len(tags)):
        raise AesGcmError("decrypt_blocks: sequence lengths must match")
    plaintexts = []
    for i in range(len(ciphertexts)):
        plaintexts.append(
            decrypt(ciphertexts[i], keys[i], nonces[i], aads[i], tags[i]))
    return plaintexts
