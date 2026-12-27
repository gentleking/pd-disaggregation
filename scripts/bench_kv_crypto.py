import argparse
import asyncio
import json
import statistics
import time

LOREM = (
    "The field of artificial intelligence has witnessed remarkable progress in recent years, "
    "driven by advances in deep learning, large-scale computing, and the availability of vast "
    "datasets. Modern AI systems can understand natural language, recognize images, generate "
    "creative content, and even assist in scientific discovery. These capabilities have led to "
    "widespread adoption across industries, from healthcare and education to finance and "
    "entertainment. However, significant challenges remain, including ensuring safety, fairness, "
    "and alignment with human values. Researchers continue to explore new architectures and "
    "training methods to push the boundaries of what AI can achieve. The future of this "
    "technology will depend on our ability to harness its potential while mitigating its risks."
)


def make_prompt(tok, n_tokens, variant):
    prefix = f"Variant {variant}. "
    prefix_ids = tok(prefix, add_special_tokens=False).input_ids
    base_ids = tok(LOREM, add_special_tokens=False).input_ids
    ids = prefix_ids[:]
    while len(ids) < n_tokens:
        ids.extend(base_ids)
    ids = ids[:n_tokens]
    for delta in range(0, 8):
        for cand in (n_tokens + delta, n_tokens - delta):
            if cand <= len(prefix_ids) + 1:
                continue
            cur = ids[:cand]
            text = tok.decode(cur, skip_special_tokens=True)
            ids2 = tok(text, add_special_tokens=False).input_ids
            if len(ids2) == cand:
                return text, cand
    text = tok.decode(ids, skip_special_tokens=True)
    ids2 = tok(text, add_special_tokens=False).input_ids
    return text, len(ids2)


async def stream_completion(session, url, payload, timeout, tokenizer=None):
    t0 = time.perf_counter()
    first = None
    chunks = []
    chunk_count = 0
    usage = None
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status}: {body[:500]}")
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if not data or data == "[DONE]":
                continue
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                text = choices[0].get("text") or ""
                if text:
                    if first is None:
                        first = time.perf_counter() - t0
                    chunks.append(text)
                    chunk_count += 1
    total = time.perf_counter() - t0
    if first is None:
        first = total
    output = "".join(chunks)
    completion_tokens = None
    if usage and usage.get("completion_tokens") is not None:
        completion_tokens = int(usage["completion_tokens"])
    elif tokenizer is not None:
        completion_tokens = len(
            tokenizer.encode(output, add_special_tokens=False))
    else:
        completion_tokens = chunk_count
    gen_time = max(total - first, 1e-9)
    return {
        "ttft_s": round(first, 4),
        "total_s": round(total, 4),
        "output": output,
        "usage": usage,
        "completion_tokens": int(completion_tokens),
        "chunk_count": chunk_count,
        "overall_tok_s": round(completion_tokens / total, 4),
        "generation_tok_s": round(completion_tokens / gen_time, 4),
    }


async def run(args):
    import aiohttp
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    url = args.base_url.rstrip("/") + args.endpoint
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    prompts = []
    for i in range(args.variants):
        variant = chr(ord("A") + i)
        text, n = make_prompt(tok, args.prompt_tokens, variant)
        prompts.append({"variant": variant, "prompt": text, "tokens": n})

    result = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": args.base_url,
        "model": args.model,
        "prompt_tokens_target": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "variants": args.variants,
        "warmup": None,
        "requests": [],
        "summary": {},
    }

    async with aiohttp.ClientSession(timeout=timeout) as session:
        if args.warmup:
            payload = {
                "model": args.model,
                "prompt": "The capital of France is",
                "max_tokens": 8,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            result["warmup"] = await stream_completion(
                session, url, payload, args.timeout, tok)

        for p in prompts:
            for kind in ("cold", "warm"):
                payload = {
                    "model": args.model,
                    "prompt": p["prompt"],
                    "max_tokens": args.max_tokens,
                    "temperature": 0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                r = await stream_completion(
                    session, url, payload, args.timeout, tok)
                r.update({
                    "variant": p["variant"],
                    "kind": kind,
                    "prompt_tokens": p["tokens"],
                    "prompt": p["prompt"],
                    "prompt_tok_s": round(p["tokens"] / max(r["ttft_s"], 1e-9), 4),
                })
                result["requests"].append(r)
                print(
                    f"[{args.label}] variant={p['variant']} {kind} "
                    f"ttft={r['ttft_s']:.3f}s total={r['total_s']:.3f}s "
                    f"comp_tok={r['completion_tokens']} "
                    f"tok/s={r['overall_tok_s']:.2f} "
                    f"usage={r['usage']}",
                    flush=True,
                )

    for kind in ("cold", "warm"):
        rows = [r for r in result["requests"] if r["kind"] == kind]
        if rows:
            result["summary"][kind] = {
                "ttft_median_s": round(statistics.median(r["ttft_s"] for r in rows), 4),
                "total_median_s": round(statistics.median(r["total_s"] for r in rows), 4),
                "ttft_mean_s": round(statistics.mean(r["ttft_s"] for r in rows), 4),
                "total_mean_s": round(statistics.mean(r["total_s"] for r in rows), 4),
                "completion_tokens_median": statistics.median(
                    r["completion_tokens"] for r in rows),
                "overall_tok_s_median": round(statistics.median(
                    r["overall_tok_s"] for r in rows), 4),
                "generation_tok_s_median": round(statistics.median(
                    r["generation_tok_s"] for r in rows), 4),
                "prompt_tok_s_median": round(statistics.median(
                    r["prompt_tok_s"] for r in rows), 4),
            }
    cold_outputs = [r["output"] for r in result["requests"] if r["kind"] == "cold"]
    warm_outputs = [r["output"] for r in result["requests"] if r["kind"] == "warm"]
    result["summary"]["cold_warm_all_match"] = cold_outputs == warm_outputs
    with open(args.output, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9100")
    ap.add_argument("--endpoint", default="/v1/completions")
    ap.add_argument("--model", default="/root/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--tokenizer", default="/root/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--prompt-tokens", type=int, default=660)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--label", default="run")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
