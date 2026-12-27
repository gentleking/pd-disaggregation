import argparse
import json
import os
import statistics
import time

import torch

from pd_hccl_connector.kv_transform import KVTransform, compute_block_seeds

TEST_KEY = (
    "00112233445566778899aabbccddeeff"
    "00112233445566778899aabbccddeeff"
)


def bench_mode(mode, key, layers, block_counts, shape, dtype, repeats):
    out = []
    for blocks in block_counts:
        transform = KVTransform(mode, key)
        torch.manual_seed(123)
        names = [f"model.layers.{l}.self_attn.attn" for l in range(layers)]
        data = {}
        for name in names:
            for kv in (0, 1):
                data[(name, kv)] = torch.randn(
                    (blocks,) + shape, dtype=dtype, device="npu")
        tokens = list(range(blocks * 128))
        seeds = compute_block_seeds(tokens, 128)

        warm_enc, warm_metas = transform.encode_blocks_with_meta(
            data[(names[0], 0)], seeds, names[0], 0)
        transform.decode_blocks_with_meta(
            warm_enc, seeds, names[0], 0, dtype, warm_metas)
        torch.npu.synchronize()

        enc_times, dec_times = [], []
        maxerr = 0.0
        exact = True
        encoded_dtype = None
        encoded_bytes = 0
        for _ in range(repeats):
            te = td = 0.0
            for name in names:
                for kv in (0, 1):
                    orig = data[(name, kv)]
                    torch.npu.synchronize()
                    t0 = time.perf_counter()
                    enc, metas = transform.encode_blocks_with_meta(
                        orig, seeds, name, kv)
                    torch.npu.synchronize()
                    t1 = time.perf_counter()
                    dec = transform.decode_blocks_with_meta(
                        enc, seeds, name, kv, dtype, metas)
                    torch.npu.synchronize()
                    t2 = time.perf_counter()
                    te += t1 - t0
                    td += t2 - t1
                    encoded_dtype = str(enc.dtype)
                    encoded_bytes = enc.numel() * enc.element_size()
                    if name == names[-1] and kv == 1:
                        err = float(
                            (orig.float() - dec.float()).abs().max().cpu())
                        maxerr = max(maxerr, err)
                        exact = exact and torch.equal(orig.cpu(), dec.cpu())
            enc_times.append(te)
            dec_times.append(td)
        enc_med = statistics.median(enc_times)
        dec_med = statistics.median(dec_times)
        input_bytes = (layers * 2 * blocks * shape[0] * shape[1] * shape[2]
                       * torch.tensor([], dtype=dtype).element_size())
        total_encoded_bytes = (layers * 2 * encoded_bytes)
        result = {
            "mode": mode,
            "layers": layers,
            "blocks_per_request": blocks,
            "tokens": blocks * 128,
            "shape": list(shape),
            "dtype": str(dtype),
            "encoded_dtype": encoded_dtype,
            "encode_median_s": round(enc_med, 4),
            "decode_median_s": round(dec_med, 4),
            "encode_mean_s": round(statistics.mean(enc_times), 4),
            "decode_mean_s": round(statistics.mean(dec_times), 4),
            "encode_rounds_s": [round(x, 4) for x in enc_times],
            "decode_rounds_s": [round(x, 4) for x in dec_times],
            "plaintext_bytes": int(input_bytes),
            "encoded_bytes": int(total_encoded_bytes),
            "encode_throughput_mib_s": round(
                input_bytes / (1024 * 1024) / enc_med, 2),
            "decode_throughput_mib_s": round(
                input_bytes / (1024 * 1024) / dec_med, 2),
            "encode_plaintext_mib_s": round(
                input_bytes / (1024 * 1024) / enc_med, 2),
            "decode_plaintext_mib_s": round(
                input_bytes / (1024 * 1024) / dec_med, 2),
            "encode_encoded_mib_s": round(
                total_encoded_bytes / (1024 * 1024) / enc_med, 2),
            "decode_encoded_mib_s": round(
                total_encoded_bytes / (1024 * 1024) / dec_med, 2),
            "exact_roundtrip": bool(exact),
            "max_abs_err": maxerr,
        }
        out.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        del data
        torch.npu.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("KV_CRYPTO_KEY", TEST_KEY))
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--blocks", nargs="+", type=int, default=[6, 16])
    ap.add_argument("--modes", nargs="+",
                    default=["xor", "orthogonal", "aes_ctr", "aes_gcm"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    dtype = torch.bfloat16
    shape = (128, 4, 128)
    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "layers": args.layers,
        "shape": list(shape),
        "dtype": str(dtype),
        "repeats": args.repeats,
        "results": [],
    }
    for mode in args.modes:
        result["results"].extend(
            bench_mode(mode, args.key, args.layers, args.blocks, shape,
                       dtype, args.repeats))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
