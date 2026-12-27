import argparse
import glob
import json
import math
import os
import statistics
import time
from collections import defaultdict

MODE_ORDER = ["baseline", "xor", "orthogonal", "aes_ctr", "aes_gcm"]
REPEAT_MODES = ["none", "baseline", "xor", "orthogonal", "aes_ctr", "aes_gcm"]
LAYERS = 28
KV_TENSORS = 2
BLOCK_SIZE = 128
NUM_KV_HEADS = 4
HEAD_DIM = 128
MIB = 1024 * 1024
ENCODED_ELEM_SIZE = {
    "baseline": 2,
    "none": 2,
    "xor": 2,
    "orthogonal": 4,
    "aes_ctr": 2,
    "aes_gcm": 2,
}


def encoded_elem_size(mode: str) -> int:
    return ENCODED_ELEM_SIZE.get(mode, 2)


def kv_payload_bytes(mode: str, nblocks: int) -> int:
    return (LAYERS * KV_TENSORS * nblocks * BLOCK_SIZE * NUM_KV_HEADS
            * HEAD_DIM * encoded_elem_size(mode))


def aes_gcm_meta_bytes(mode: str, nblocks: int) -> int:
    if mode != "aes_gcm":
        return 0
    return LAYERS * KV_TENSORS * nblocks * (12 + 16)


def load_repeated(root: str) -> dict:
    out = {}
    for mode in REPEAT_MODES:
        path = os.path.join(root, mode, "repeated_cold_warm.json")
        if not os.path.exists(path):
            continue
        data = json.load(open(path))
        rows = data.get("requests", [])
        summary = data.get("summary", {})
        mode_metrics = {
            "raw_file": os.path.relpath(path, root),
            "summary": summary,
        }
        for kind in ("cold", "warm"):
            kind_rows = [r for r in rows if r.get("kind") == kind]
            if not kind_rows:
                continue
            ttfts = [r["ttft_s"] for r in kind_rows]
            totals = [r["total_s"] for r in kind_rows]
            prompt_tokens = [r.get("prompt_tokens", 0) for r in kind_rows]
            comp_tokens = [r.get("completion_tokens", 0) for r in kind_rows]
            overall_tok_s = []
            gen_tok_s = []
            kv_bytes = []
            cache_bytes = []
            eff_ttft = []
            eff_total = []
            for r in kind_rows:
                comp = r.get("completion_tokens")
                if comp is None:
                    comp = 0
                overall = r.get("overall_tok_s")
                if overall is None:
                    overall = comp / max(r["total_s"], 1e-9)
                gen = r.get("generation_tok_s")
                if gen is None:
                    gen = comp / max(r["total_s"] - r["ttft_s"], 1e-9)
                overall_tok_s.append(overall)
                gen_tok_s.append(gen)
                pt = r.get("prompt_tokens", 0)
                nblocks = int(math.ceil(pt / BLOCK_SIZE)) if pt else 0
                full_blocks = pt // BLOCK_SIZE if pt else 0
                payload = kv_payload_bytes(mode, nblocks)
                cache_payload = kv_payload_bytes(mode, full_blocks)
                kv_bytes.append(payload)
                cache_bytes.append(cache_payload)
                eff_ttft.append(
                    payload / r["ttft_s"] / MIB if r["ttft_s"] > 0 else 0)
                eff_total.append(
                    payload / r["total_s"] / MIB if r["total_s"] > 0 else 0)
            mode_metrics[kind] = {
                "ttft_median_s": round(statistics.median(ttfts), 4),
                "total_median_s": round(statistics.median(totals), 4),
                "ttft_mean_s": round(statistics.mean(ttfts), 4),
                "total_mean_s": round(statistics.mean(totals), 4),
                "overall_tok_s_median": round(
                    statistics.median(overall_tok_s), 4),
                "generation_tok_s_median": round(
                    statistics.median(gen_tok_s), 4),
                "completion_tokens_median": statistics.median(comp_tokens),
                "prompt_tokens_median": statistics.median(prompt_tokens),
                "kv_payload_bytes_median": round(
                    statistics.median(kv_bytes), 2),
                "kv_payload_mib_median": round(
                    statistics.median(kv_bytes) / MIB, 4),
                "kv_cache_bytes_median": round(
                    statistics.median(cache_bytes), 2),
                "kv_meta_bytes_median": round(statistics.median(
                    [aes_gcm_meta_bytes(mode, int(math.ceil(p / BLOCK_SIZE)))
                     for p in prompt_tokens] or [0]), 2),
                "effective_kv_mib_s_ttft_median": round(
                    statistics.median(eff_ttft), 2),
                "effective_kv_mib_s_total_median": round(
                    statistics.median(eff_total), 2),
                "runs": [
                    {
                        "variant": r.get("variant"),
                        "ttft_s": r["ttft_s"],
                        "total_s": r["total_s"],
                        "completion_tokens": r.get("completion_tokens"),
                        "overall_tok_s": round(overall, 4),
                        "generation_tok_s": round(gen, 4),
                        "kv_payload_bytes": payload,
                        "effective_kv_mib_s_ttft": round(
                            payload / r["ttft_s"] / MIB, 2),
                        "effective_kv_mib_s_total": round(
                            payload / r["total_s"] / MIB, 2),
                    }
                    for r, overall, gen, payload in zip(
                        kind_rows, overall_tok_s, gen_tok_s, kv_bytes)
                ],
            }
        out[mode] = mode_metrics
    return out


def load_bench_serve(root: str) -> dict:
    out = {}
    for inlen in (128, 2048):
        out[str(inlen)] = {}
        blocks = int(math.ceil(inlen / BLOCK_SIZE))
        for mode in MODE_ORDER:
            files = sorted(glob.glob(
                os.path.join(root, mode, f"bench_in{inlen}_run*", "*.json")))
            if not files:
                continue
            runs = []
            for path in files:
                d = json.load(open(path))
                payload = kv_payload_bytes(mode, blocks)
                meta = aes_gcm_meta_bytes(mode, blocks)
                ttft_s = d["mean_ttft_ms"] / 1000.0
                total_duration = max(d.get("duration", 0.0), 1e-9)
                num_prompts = d.get("num_prompts", 8)
                item = {
                    "file": os.path.relpath(path, root),
                    "completed": d.get("completed"),
                    "failed": d.get("failed"),
                    "num_prompts": num_prompts,
                    "duration_s": d.get("duration"),
                    "request_throughput": round(d["request_throughput"], 4),
                    "output_throughput": round(d["output_throughput"], 4),
                    "total_token_throughput": round(
                        d.get("total_token_throughput", 0.0), 4),
                    "mean_ttft_ms": round(d["mean_ttft_ms"], 3),
                    "median_ttft_ms": round(d.get("median_ttft_ms", 0.0), 3),
                    "p99_ttft_ms": round(d.get("p99_ttft_ms", 0.0), 3),
                    "mean_tpot_ms": round(d["mean_tpot_ms"], 3),
                    "median_tpot_ms": round(d.get("median_tpot_ms", 0.0), 3),
                    "mean_itl_ms": round(d.get("mean_itl_ms", 0.0), 3),
                    "p99_tpot_ms": round(d.get("p99_tpot_ms", 0.0), 3),
                    "kv_payload_bytes": payload,
                    "kv_meta_bytes": meta,
                    "kv_payload_mib": round(payload / MIB, 4),
                    "effective_kv_mib_s_ttft": round(
                        payload / ttft_s / MIB if ttft_s > 0 else 0, 2),
                    "aggregate_kv_mib_s_bench": round(
                        payload * num_prompts / total_duration / MIB, 2),
                    "aggregate_kv_bytes_s_bench": round(
                        payload * num_prompts / total_duration, 1),
                }
                runs.append(item)
            keys = [
                "request_throughput", "output_throughput",
                "total_token_throughput", "mean_ttft_ms", "median_ttft_ms",
                "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms",
                "mean_itl_ms", "p99_tpot_ms", "effective_kv_mib_s_ttft",
                "aggregate_kv_mib_s_bench", "aggregate_kv_bytes_s_bench",
            ]
            med = {k: round(statistics.median(r[k] for r in runs), 4)
                   for k in keys}
            out[str(inlen)][mode] = {
                "blocks": blocks,
                "kv_payload_bytes": kv_payload_bytes(mode, blocks),
                "kv_payload_mib": round(
                    kv_payload_bytes(mode, blocks) / MIB, 4),
                "kv_meta_bytes": aes_gcm_meta_bytes(mode, blocks),
                "median_of_3_runs": med,
                "all_runs": runs,
            }
    return out


def load_micro(root: str) -> dict:
    files = [
        os.path.join(root, "micro", "microbench.json"),
        os.path.join(root, "micro", "microbench_aes_gcm.json"),
    ]
    out = {"768tok_6blk": {}, "2048tok_16blk": {}}
    for path in files:
        if not os.path.exists(path):
            continue
        data = json.load(open(path))
        for r in data.get("results", []):
            key = f"{r['tokens']}tok_{r['blocks_per_request']}blk"
            if key not in out:
                out[key] = {}
            encoded_bytes = r.get("encoded_bytes")
            if encoded_bytes is None:
                elem = 4 if r.get("encoded_dtype") == "torch.float32" else 2
                encoded_bytes = int(
                    r["plaintext_bytes"] * elem / 2)
            item = dict(r)
            item["encoded_bytes"] = int(encoded_bytes)
            plain = r.get("plaintext_bytes", 0)
            if "encode_plaintext_mib_s" not in item:
                item["encode_plaintext_mib_s"] = round(
                    plain / MIB / r["encode_median_s"], 2)
            if "decode_plaintext_mib_s" not in item:
                item["decode_plaintext_mib_s"] = round(
                    plain / MIB / r["decode_median_s"], 2)
            if "encode_encoded_mib_s" not in item:
                item["encode_encoded_mib_s"] = round(
                    encoded_bytes / MIB / r["encode_median_s"], 2)
            if "decode_encoded_mib_s" not in item:
                item["decode_encoded_mib_s"] = round(
                    encoded_bytes / MIB / r["decode_median_s"], 2)
            out[key][r["mode"]] = item
    return out


def aggregate_perf_logs(perf_dir: str) -> dict:
    raw_records = []
    req_blocks: dict[str, int] = {}
    for mode in MODE_ORDER:
        path = os.path.join(perf_dir, f"{mode}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                rec["_mode"] = mode
                shape = rec.get("shape")
                nblocks = rec.get("nblocks")
                if nblocks is None and shape and len(shape) >= 1:
                    if shape[0] == 0:
                        nblocks = None
                    elif len(shape) == 4 and shape[1] == BLOCK_SIZE:
                        nblocks = shape[0]
                if nblocks is not None and rec.get("request_id"):
                    req_blocks[rec["request_id"]] = max(
                        req_blocks.get(rec["request_id"], 0), int(nblocks))
                raw_records.append(rec)
    for rec in raw_records:
        rid = rec.get("request_id")
        if rec.get("nblocks") is None and rid in req_blocks:
            rec["nblocks"] = req_blocks[rid]
    buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {
        "count": 0, "total_bytes": 0, "total_duration_s": 0.0})))
    for rec in raw_records:
        mode = rec["_mode"]
        nblocks = rec.get("nblocks")
        if nblocks == 1:
            scenario = "short_128"
        elif nblocks == 16:
            scenario = "long_2048"
        elif nblocks == 6:
            scenario = "prefix_660"
        else:
            scenario = f"blocks_{nblocks}"
        op = rec.get("op", "unknown")
        b = buckets[mode][scenario][op]
        b["count"] += 1
        b["total_bytes"] += int(rec.get("bytes", 0))
        b["total_duration_s"] += float(rec.get("duration_s", 0.0))
    out = {}
    for mode, scenarios in buckets.items():
        out[mode] = {}
        for scenario, ops in scenarios.items():
            out[mode][scenario] = {}
            for op, agg in ops.items():
                dur = agg["total_duration_s"]
                out[mode][scenario][op] = {
                    "count": agg["count"],
                    "total_bytes": agg["total_bytes"],
                    "total_mib": round(agg["total_bytes"] / MIB, 4),
                    "total_duration_s": round(dur, 4),
                    "throughput_mib_s": round(
                        agg["total_bytes"] / MIB / dur if dur > 0 else 0, 2),
                    "throughput_bytes_s": round(
                        agg["total_bytes"] / dur if dur > 0 else 0, 1),
                }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="benchmarks/kv_crypto")
    ap.add_argument("--perf-dir", default="logs/perf")
    ap.add_argument("--output", default="benchmarks/kv_crypto/metrics.json")
    ap.add_argument("--stage-output",
                    default="benchmarks/kv_crypto/stage_metrics.json")
    args = ap.parse_args()
    root = args.root
    metrics = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_geometry": {
            "layers": LAYERS,
            "kv_tensors": KV_TENSORS,
            "block_size": BLOCK_SIZE,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "encoded_elem_size_by_mode": ENCODED_ELEM_SIZE,
        },
        "modes": MODE_ORDER,
        "micro": load_micro(root),
        "repeated": load_repeated(root),
        "bench": load_bench_serve(root),
        "stage": {},
    }
    stage = aggregate_perf_logs(args.perf_dir)
    metrics["stage"] = stage
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(args.stage_output, "w", encoding="utf-8") as f:
        json.dump(stage, f, ensure_ascii=False, indent=2)
    print(f"saved {args.output}")
    print(f"saved {args.stage_output}")
    print("stage modes:", sorted(stage.keys()))
    for mode, scenarios in stage.items():
        print(mode, {s: sorted(ops.keys()) for s, ops in scenarios.items()})


if __name__ == "__main__":
    main()
