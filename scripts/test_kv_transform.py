import argparse
import json
import os
import sys
import time

import torch

from cpu_aes_gcm_operator import (
    AesGcmAuthenticationError,
    decrypt_blocks as gcm_decrypt_blocks,
    decrypt as gcm_decrypt,
    encrypt_blocks as gcm_encrypt_blocks,
    encrypt as gcm_encrypt,
)
from pd_hccl_connector.host_kv_cache import HostKVCache, compute_block_hashes
from pd_hccl_connector.kv_transform import (
    BlockCryptoMeta, KVTransform, compute_block_seeds)

TEST_KEY = (
    "00112233445566778899aabbccddeeff"
    "00112233445566778899aabbccddeeff"
)
LAYER = "model.layers.0.self_attn.attn"


def check_seeds():
    for n, expected_full in ((660, 5), (640, 5), (128, 1), (64, 0)):
        tokens = list(range(n))
        seeds = compute_block_seeds(tokens, 128)
        full = compute_block_hashes(tokens, 128)
        assert len(full) == expected_full
        assert seeds[:len(full)] == full
        assert len(seeds) == (n + 127) // 128
    return {
        "ok": True,
        "660_full_hashes": 5,
        "660_total_seeds": 6,
        "prefix_consistent": True,
    }


def check_aes_operator_golden():
    try:
        from Crypto.Cipher import AES
    except Exception as exc:
        return {"ok": False, "skipped": True, "error": str(exc)}
    op_dir = os.environ.get("AES_CTR_OP_DIR",
                            "/workspace/kvcache-dev/aes_ctr_decrypt_op")
    parent = os.path.dirname(op_dir)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from aes_ctr_decrypt_op import npu_aes_ctr_decrypt
    g = torch.Generator().manual_seed(7)
    plain_cpu = torch.randint(0, 256, (128, 4, 256), dtype=torch.uint8,
                              generator=g)
    key_cpu = torch.randint(0, 256, (16,), dtype=torch.uint8, generator=g)
    iv = bytes(16)
    cipher = AES.new(key_cpu.numpy().tobytes(), AES.MODE_CTR,
                     initial_value=iv, nonce=b"")
    expected = torch.frombuffer(
        bytearray(cipher.encrypt(plain_cpu.numpy().tobytes())),
        dtype=torch.uint8).reshape(plain_cpu.shape)
    out_cpu = npu_aes_ctr_decrypt(
        plain_cpu.npu(), key_cpu.npu()).cpu()
    ok = torch.equal(out_cpu, expected)
    return {
        "ok": bool(ok),
        "shape": list(plain_cpu.shape),
        "bytes": int(plain_cpu.numel()),
        "matches_pycryptodome": bool(ok),
    }


def check_cpu_gcm_operator():
    key = bytes(16)
    nonce = bytes(12)
    plain = torch.zeros(16, dtype=torch.uint8)
    ct, tag = gcm_encrypt(plain, key, nonce, b"")
    ct_hex = ct.numpy().tobytes().hex()
    tag_hex = tag.hex()
    nist_ok = (
        ct_hex == "0388dace60b6a392f328c2b971b2fe78"
        and tag_hex == "ab6e47d42cec13bdf53a67b21257bddf"
        and torch.equal(gcm_decrypt(ct, key, nonce, b"", tag), plain)
    )

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    g = torch.Generator().manual_seed(19)
    block = torch.randn(128, 4, 128, dtype=torch.bfloat16)
    key2 = bytes(range(16))
    nonce2 = bytes(range(12))
    aad2 = b"pd-kv-gcm-unit-aad"
    ct2, tag2 = gcm_encrypt(block, key2, nonce2, aad2)
    block_bytes = block.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    expected_combined = AESGCM(key2).encrypt(nonce2, block_bytes, aad2)
    expected_ct = expected_combined[:-16]
    expected_tag = expected_combined[-16:]
    got_ct = ct2.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    crypto_ok = (got_ct == expected_ct and tag2 == expected_tag
                 and torch.equal(
                     gcm_decrypt(ct2, key2, nonce2, aad2, tag2), block))

    tampered_tag = bytes([tag2[0] ^ 0xFF]) + tag2[1:]
    tamper_checks = {}
    for name, args in (
        ("bad_tag", (ct2, key2, nonce2, aad2, tampered_tag)),
        ("bad_nonce", (ct2, key2, bytes([nonce2[0] ^ 1]) + nonce2[1:],
                       aad2, tag2)),
        ("bad_aad", (ct2, key2, nonce2, aad2 + b"x", tag2)),
        ("bad_cipher", (torch.zeros_like(ct2), key2, nonce2, aad2, tag2)),
        ("bad_key", (ct2, bytes([key2[0] ^ 1]) + key2[1:], nonce2, aad2,
                     tag2)),
    ):
        try:
            gcm_decrypt(*args)
            tamper_checks[name] = False
        except AesGcmAuthenticationError:
            tamper_checks[name] = True
    batch_ct, batch_tags = gcm_encrypt_blocks(
        [block, torch.zeros_like(block)], [key2, key2], [nonce2, nonce2],
        [aad2, aad2])
    batch_dec = gcm_decrypt_blocks(
        batch_ct, [key2, key2], [nonce2, nonce2], [aad2, aad2], batch_tags)
    batch_ok = (len(batch_ct) == 2 and len(batch_tags) == 2
                and len(batch_dec) == 2
                and torch.equal(batch_dec[0], block))
    ok = bool(nist_ok and crypto_ok and all(tamper_checks.values())
              and batch_ok)
    return {
        "ok": ok,
        "nist_vector_ok": bool(nist_ok),
        "cryptography_golden_ok": bool(crypto_ok),
        "ciphertext_hex": ct_hex,
        "tag_hex": tag_hex,
        "tamper_checks": tamper_checks,
        "batch_ok": bool(batch_ok),
        "dtype_preserved": str(ct2.dtype),
    }


def check_mode(mode, key, blocks, shape, dtype):
    transform = KVTransform(mode, key)
    peer = KVTransform(mode, key)
    torch.manual_seed(11)
    flat = torch.randn((blocks,) + shape, dtype=dtype, device="npu")
    seeds = compute_block_seeds(list(range(blocks * 128)), 128)
    assert len(seeds) == blocks

    t0 = time.perf_counter()
    encoded, metas = transform.encode_blocks_with_meta(
        flat, seeds, LAYER, 0)
    t1 = time.perf_counter()
    decoded = peer.decode_blocks_with_meta(
        encoded, seeds, LAYER, 0, dtype, metas)
    t2 = time.perf_counter()
    exact = torch.equal(flat.cpu(), decoded.cpu())
    maxerr = float((flat.float() - decoded.float()).abs().max().cpu())
    changed = not torch.equal(
        flat.cpu().float(), encoded.cpu().float())
    block_ok = True
    block_maxerr = 0.0
    for j in range(blocks):
        block = flat[j]
        seed = seeds[j]
        enc_block, meta = transform.encode_with_meta(
            block, seed, LAYER, 1, block_index=j)
        dec_block = peer.decode_with_meta(
            enc_block, seed, LAYER, 1, dtype, meta=meta, block_index=j)
        diff = float((block.float() - dec_block.float()).abs().max().cpu())
        block_maxerr = max(block_maxerr, diff)
        if mode in ("xor", "aes_ctr", "aes_gcm"):
            block_ok = block_ok and torch.equal(block.cpu(), dec_block.cpu())
        else:
            block_ok = block_ok and diff < 1e-4

    cache = HostKVCache(64 * 1024 * 1024)
    cache.configure_layers([LAYER])
    cache_key = "cachetest"
    enc_block, meta0 = transform.encode_with_meta(
        flat[0], cache_key, LAYER, 0, block_index=0)
    cache_meta = ({"k": meta0.to_dict(), "v": meta0.to_dict()}
                  if meta0 is not None else None)
    cache.put_layer(cache_key, LAYER, enc_block, enc_block,
                    crypto_meta=cache_meta)
    cached_k, _, cached_meta = cache.get_layer_with_meta(
        cache_key, LAYER)
    cache_changed = not torch.equal(
        flat[0].cpu().float(), cached_k.float())
    if mode == "aes_gcm":
        rec_meta = BlockCryptoMeta.from_dict(cached_meta["k"])
        rec_block = peer.decode_with_meta(
            cached_k, cache_key, LAYER, 0, dtype, meta=rec_meta,
            block_index=0)
    else:
        rec_block = peer.decode_with_meta(
            cached_k.npu(), cache_key, LAYER, 0, dtype, meta=None,
            block_index=0)
    if mode in ("xor", "aes_ctr", "aes_gcm"):
        cache_ok = torch.equal(flat[0].cpu(), rec_block.cpu())
    else:
        cache_ok = float(
            (flat[0].float() - rec_block.float()).abs().max().cpu()) < 1e-4

    tamper_rejected = None
    wrong_key_rejected = None
    if mode == "aes_gcm":
        tampered = list(metas)
        bad = metas[0]
        tampered[0] = BlockCryptoMeta(
            mode=bad.mode, alg=bad.alg, key_id=bad.key_id,
            nonce=bad.nonce, tag=bytes([bad.tag[0] ^ 0xFF]) + bad.tag[1:])
        try:
            peer.decode_blocks_with_meta(
                encoded, seeds, LAYER, 0, dtype, tampered)
            tamper_rejected = False
        except AesGcmAuthenticationError:
            tamper_rejected = True
        wrong_peer = KVTransform(mode, "11" * 32)
        try:
            wrong_peer.decode_blocks_with_meta(
                encoded, seeds, LAYER, 0, dtype, metas)
            wrong_key_rejected = False
        except (AesGcmAuthenticationError, ValueError):
            wrong_key_rejected = True

    exact_ok = (exact if mode in ("xor", "aes_ctr", "aes_gcm")
                else maxerr < 1e-4)
    result = {
        "mode": mode,
        "blocks": blocks,
        "shape": list(shape),
        "dtype": str(dtype),
        "encoded_dtype": str(encoded.dtype),
        "has_meta": metas is not None,
        "encode_s": round(t1 - t0, 4),
        "decode_s": round(t2 - t1, 4),
        "exact": bool(exact),
        "max_abs_err": maxerr,
        "changed_from_plain": bool(changed),
        "block_roundtrip_ok": bool(block_ok),
        "block_max_abs_err": block_maxerr,
        "host_cache_ciphertext_changed": bool(cache_changed),
        "host_cache_roundtrip_ok": bool(cache_ok),
        "tamper_rejected": tamper_rejected,
        "wrong_key_rejected": wrong_key_rejected,
    }
    result["ok"] = bool(
        exact_ok and changed and block_ok and cache_changed and cache_ok
        and (tamper_rejected is not False)
        and (wrong_key_rejected is not False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("KV_CRYPTO_KEY", TEST_KEY))
    ap.add_argument("--output", required=True)
    ap.add_argument("--layers", type=int, default=1)
    args = ap.parse_args()
    dtype = torch.bfloat16
    shape = (128, 4, 128)
    blocks = 6
    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "shape": list(shape),
        "dtype": str(dtype),
        "blocks": blocks,
        "seeds": check_seeds(),
        "aes_operator_golden": check_aes_operator_golden(),
        "cpu_gcm_operator": check_cpu_gcm_operator(),
        "modes": [],
    }
    all_ok = (result["seeds"]["ok"]
              and result["aes_operator_golden"]["ok"]
              and result["cpu_gcm_operator"]["ok"])
    for mode in ("xor", "orthogonal", "aes_ctr", "aes_gcm"):
        r = check_mode(mode, args.key, blocks, shape, dtype)
        result["modes"].append(r)
        all_ok = all_ok and r["ok"]
        print(json.dumps(r, ensure_ascii=False))
    result["all_ok"] = bool(all_ok)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({"all_ok": result["all_ok"]}))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
