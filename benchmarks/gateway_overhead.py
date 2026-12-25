"""How much latency does the gateway add?

Sends the same requests (a) straight to a backend and (b) through InferRoute
in front of that backend, at several concurrency levels, and reports
p50/p95/p99 for both and the difference.

Use the stub backend (benchmarks/stub_backend.py, fixed latency) to isolate
the gateway's own cost, or a real vLLM server to see it next to real model
latency.

    # terminal 1: python -m benchmarks.stub_backend --port 9100 --latency-ms 50
    # terminal 2: INFERROUTE_VLLM_BASE_URL=http://127.0.0.1:9100/v1 \
    #             uvicorn app.main:app --port 8070
    # terminal 3:
    python -m benchmarks.gateway_overhead \
        --backend-url http://127.0.0.1:9100/v1 --gateway-url http://127.0.0.1:8070/v1 \
        --concurrency 1 8 32 --requests 400

Report the gateway's configuration with the numbers (cache, rate limiting,
quota, tracing, Postgres on or off): each feature adds its own cost.
Writes benchmarks/results/gateway_overhead.json
"""
import argparse
import asyncio
import json
import pathlib
import statistics
import time

import httpx

HERE = pathlib.Path(__file__).parent


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def run(base_url: str, model: str, n: int, concurrency: int, api_key: str) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(concurrency)
    latencies, errors = [], 0

    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=60,
                                 limits=httpx.Limits(max_connections=concurrency * 2)) as client:
        async def one(i):
            nonlocal errors
            payload = {"model": model, "max_tokens": 8,
                       "messages": [{"role": "user", "content": f"benchmark request {i}"}]}
            async with sem:
                start = time.perf_counter()
                try:
                    r = await client.post("/chat/completions", json=payload)
                    r.raise_for_status()
                    latencies.append((time.perf_counter() - start) * 1000)
                except Exception:
                    errors += 1

        await asyncio.gather(*(one(i) for i in range(min(20, n))))  # warm-up
        latencies.clear()
        errors = 0
        start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n)))
        wall = time.perf_counter() - start

    return {
        "requests": n, "errors": errors, "throughput_rps": round(len(latencies) / wall, 1),
        "p50_ms": round(percentile(latencies, 0.50), 2),
        "p95_ms": round(percentile(latencies, 0.95), 2),
        "p99_ms": round(percentile(latencies, 0.99), 2),
        "mean_ms": round(statistics.fmean(latencies), 2) if latencies else None,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend-url", required=True)
    ap.add_argument("--gateway-url", required=True)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--api-key", default="bench-key")
    ap.add_argument("--label", default="", help="describe the gateway config (cache/ratelimit/postgres/...)")
    args = ap.parse_args()

    rows = []
    for c in args.concurrency:
        direct = await run(args.backend_url, args.model, args.requests, c, "")
        via = await run(args.gateway_url, args.model, args.requests, c, args.api_key)
        rows.append({
            "concurrency": c, "direct": direct, "via_gateway": via,
            "added_p50_ms": round(via["p50_ms"] - direct["p50_ms"], 2),
            "added_p99_ms": round(via["p99_ms"] - direct["p99_ms"], 2),
        })
        print(f"c={c:>3}  direct p50={direct['p50_ms']}ms p99={direct['p99_ms']}ms | "
              f"gateway p50={via['p50_ms']}ms p99={via['p99_ms']}ms | "
              f"added p50={rows[-1]['added_p50_ms']}ms p99={rows[-1]['added_p99_ms']}ms "
              f"(errors {direct['errors']}/{via['errors']})")

    out = HERE / "results" / "gateway_overhead.json"
    out.write_text(json.dumps({"label": args.label, "backend_url": args.backend_url, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
