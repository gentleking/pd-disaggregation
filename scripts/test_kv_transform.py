import argparse
import json
import os
import time

import torch

from pd_hccl_connector.host_kv_cache import HostKVCache, compute_block_hashes
from pd_hccl_connector.kv_transform import (
    KVTransform, compute_block_seeds)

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
    import sys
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


def check_mode(mode, key, blocks, shape, dtype):
    transform = KVTransform(mode, key)
    peer = KVTransform(mode, key)
    torch.manual_seed(11)
    flat = torch.randn((blocks,) + shape, dtype=dtype, device="npu")
    seeds = compute_block_seeds(list(range(blocks * 128)), 128)
    assert len(seeds) == blocks

    t0 = time.perf_counter()
    encoded = transform.encode_blocks(flat, seeds, LAYER, 0)
    t1 = time.perf_counter()
    decoded = peer.decode_blocks(encoded, seeds, LAYER, 0, dtype)
    t2 = time.perf_counter()
    if mode in ("xor", "aes_ctr"):
        exact = torch.equal(flat.cpu(), decoded.cpu())
        maxerr = float((flat.float() - decoded.float()).abs().max().cpu())
    else:
        exact = torch.equal(flat.cpu(), decoded.cpu())
        maxerr = float((flat.float() - decoded.float()).abs().max().cpu())
    changed = not torch.equal(
        flat.cpu().float(), encoded.cpu().float())
    block_ok = True
    block_maxerr = 0.0
    for j in range(blocks):
        block = flat[j]
        seed = seeds[j]
        enc_block = transform.encode(block, seed, LAYER, 1)
        dec_block = peer.decode(enc_block, seed, LAYER, 1, dtype)
        diff = float((block.float() - dec_block.float()).abs().max().cpu())
        block_maxerr = max(block_maxerr, diff)
        if mode in ("xor", "aes_ctr"):
            block_ok = block_ok and torch.equal(block.cpu(), dec_block.cpu())
        else:
            block_ok = block_ok and diff < 1e-4

    cache = HostKVCache(64 * 1024 * 1024)
    cache.configure_layers([LAYER])
    cache_key = "cachetest"
    enc_block = transform.encode(flat[0], cache_key, LAYER, 0)
    cache.put_layer(cache_key, LAYER, enc_block, enc_block)
    cached_k, _ = cache.get_layer(cache_key, LAYER)
    cache_changed = not torch.equal(
        flat[0].cpu().float(), cached_k.float())
    rec_block = peer.decode(cache.get_layer(cache_key, LAYER)[0].npu(),
                            cache_key, LAYER, 0, dtype)
    if mode in ("xor", "aes_ctr"):
        cache_ok = torch.equal(flat[0].cpu(), rec_block.cpu())
    else:
        cache_ok = float(
            (flat[0].float() - rec_block.float()).abs().max().cpu()) < 1e-4

    exact_ok = exact if mode in ("xor", "aes_ctr") else maxerr < 1e-4
    result = {
        "mode": mode,
        "blocks": blocks,
        "shape": list(shape),
        "dtype": str(dtype),
        "encoded_dtype": str(encoded.dtype),
        "encode_s": round(t1 - t0, 4),
        "decode_s": round(t2 - t1, 4),
        "exact": bool(exact),
        "max_abs_err": maxerr,
        "changed_from_plain": bool(changed),
        "block_roundtrip_ok": bool(block_ok),
        "block_max_abs_err": block_maxerr,
        "host_cache_ciphertext_changed": bool(cache_changed),
        "host_cache_roundtrip_ok": bool(cache_ok),
    }
    result["ok"] = bool(
        exact_ok and changed and block_ok and cache_changed and cache_ok)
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
        "modes": [],
    }
    all_ok = result["seeds"]["ok"] and result["aes_operator_golden"]["ok"]
    for mode in ("xor", "orthogonal", "aes_ctr"):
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
