"""Does prefix-aware routing raise the KV-cache hit rate and cut time to first token?

Workload: agent traffic. G agent "groups", each with its own long system
prompt (rules + a tool list, a few thousand tokens), each request = that
prefix + a short unique user turn. Requests from the same group share the
whole prefix, so the replica that served the group before can reuse its KV
cache for it (vLLM automatic prefix caching) instead of recomputing it.

Compares three replica policies from app/routing/replicas.py, using the
real ReplicaPool code: round_robin, least_outstanding, prefix_aware.

Two modes:

--simulate (no GPU)
    Simulated replicas: each one is a FIFO server with an LRU cache of KV
    blocks of fixed capacity; prefill time is proportional to the prompt
    tokens NOT found in the cache. This checks that the policies behave as
    intended. Its numbers are a model, NOT a measurement, and are written
    to results/prefix_routing_simulated.json labelled SIMULATED.

--urls URL [URL ...] (real vLLM replicas, started with prefix caching on)
    Streams real requests, measures time to first token, and reads each
    replica's /metrics before and after to compute the prefix-cache hit rate
    (any counter whose name contains "prefix_cache_hits" / "prefix_cache_queries",
    because vLLM has renamed these across versions). Each policy gets fresh
    prefixes (a random salt at the start), so an earlier policy's cache
    cannot help a later one. Writes results/prefix_routing.json.

    python -m benchmarks.prefix_routing --urls http://gpu0:8000/v1 http://gpu1:8000/v1 \
        --model Qwen/Qwen2.5-0.5B-Instruct --groups 16 --requests 800 --concurrency 16
"""
import argparse
import asyncio
import heapq
import json
import pathlib
import random
import re
import statistics
import time
import uuid
from collections import OrderedDict

import httpx

from app.gateway.models import InferRouteMessage, InferRouteRequest
from app.routing.replicas import POLICIES, Replica, ReplicaPool

HERE = pathlib.Path(__file__).parent
WORDS = ("order refund customer invoice shipping policy escalate verify account balance tool "
         "result step plan answer cite source never always must should check confirm deny "
         "approve record update lookup search filter amount currency region priority ticket").split()


def percentile(values, q):
    s = sorted(values)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def system_prompt(group: int, approx_tokens: int, salt: str = "") -> str:
    """A deterministic agent system prompt: rules + a JSON tool list. ~1.3 tokens per word."""
    rng = random.Random(group)
    tools = [{"name": f"tool_{group}_{i}", "description": " ".join(rng.choices(WORDS, k=25)),
              "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}
             for i in range(15)]
    tools_json = json.dumps(tools)
    rule_words = max(0, int(approx_tokens / 1.3) - len(tools_json) // 4)
    rules = " ".join(rng.choices(WORDS, k=rule_words))
    return f"{salt}You are agent #{group}. Rules: {rules}\nTools: {tools_json}"


def zipf_groups(n_groups: int, n: int, s: float, rng: random.Random) -> list[int]:
    weights = [1 / (k + 1) ** s for k in range(n_groups)]
    return rng.choices(range(n_groups), weights=weights, k=n)


# --- simulation ---------------------------------------------------------------

def simulate(policy: str, seed: int, replicas: int = 4, groups: int = 16, requests: int = 4000,
             prefix_tokens: int = 2500, user_tokens: int = 150, block: int = 16,
             cache_tokens: int = 15000, prefill_ms_per_token: float = 0.08,
             decode_ms: float = 200.0, rate_rps: float = 8.0, zipf_s: float = 0.8,
             eps: float = 0.25) -> dict:
    rng = random.Random(seed)
    reps = [Replica(f"r{i}", adapter=None) for i in range(replicas)]
    pool = ReplicaPool(replicas=reps, policy=policy, bounded_load_eps=eps)
    caches = [OrderedDict() for _ in range(replicas)]
    cap_blocks = cache_tokens // block
    free_at = [0.0] * replicas
    done_heap: list[tuple[float, int]] = []
    prompts = {g: f"group {g} " + "x" * 3000 for g in range(groups)}  # prefix key per group

    t, ttft, cached_tok, total_tok = 0.0, [], 0, 0
    served = [0] * replicas
    for i, g in enumerate(zipf_groups(groups, requests, zipf_s, rng)):
        t += rng.expovariate(rate_rps) * 1000  # ms
        while done_heap and done_heap[0][0] <= t:
            _, ri = heapq.heappop(done_heap)
            reps[ri].in_flight -= 1
        req = InferRouteRequest(model="m", messages=[
            InferRouteMessage(role="system", content=prompts[g]),
            InferRouteMessage(role="user", content=f"turn {i}")])
        ri = int(pool.pick(req).replica_id[1:])

        # Leading-block match against this replica's LRU cache, then insert/touch.
        blocks = [("sys", g, b) for b in range(prefix_tokens // block)] + \
                 [("usr", i, b) for b in range(user_tokens // block)]
        cache, hit = caches[ri], 0
        for b in blocks:
            if b in cache:
                hit += 1
            else:
                break
        for b in blocks:
            cache[b] = True
            cache.move_to_end(b)
        while len(cache) > cap_blocks:
            cache.popitem(last=False)

        prompt_tok = len(blocks) * block
        uncached = prompt_tok - hit * block
        start = max(t, free_at[ri])
        prefill = uncached * prefill_ms_per_token
        free_at[ri] = start + prefill + decode_ms
        heapq.heappush(done_heap, (free_at[ri], ri))
        reps[ri].in_flight += 1
        served[ri] += 1
        ttft.append(start - t + prefill)
        cached_tok += hit * block
        total_tok += prompt_tok

    return {"hit_rate": cached_tok / total_tok, "ttft_p50_ms": percentile(ttft, 0.5),
            "ttft_p95_ms": percentile(ttft, 0.95), "ttft_p99_ms": percentile(ttft, 0.99),
            "max_share": max(served) / requests}


def run_simulation(seeds=(1, 2, 3)) -> dict:
    params = dict(replicas=4, groups=16, requests=4000, prefix_tokens=2500, user_tokens=150,
                  cache_tokens=15000, prefill_ms_per_token=0.08, decode_ms=200.0, rate_rps=8.0, zipf_s=0.8)
    results = {}
    for policy in POLICIES:
        runs = [simulate(policy, seed) for seed in seeds]
        results[policy] = {k: round(statistics.fmean(r[k] for r in runs), 3) for k in runs[0]}
    # The load bound trades cache hits against tail latency: a looser bound keeps
    # more requests on their prefix's replica (more hits) but lets queues grow.
    sweep = {}
    for eps in (0.1, 0.25, 0.5, 1.0, 3.0):
        runs = [simulate("prefix_aware", seed, eps=eps) for seed in seeds]
        sweep[str(eps)] = {k: round(statistics.fmean(r[k] for r in runs), 3) for k in runs[0]}
    return {"SIMULATED": True, "prefix_aware_eps_sweep": sweep,
            "note": "Model, not a measurement: FIFO replicas, LRU block cache, prefill cost "
                    "proportional to uncached tokens. Real numbers need vLLM replicas (--urls).",
            "params": params, "seeds": list(seeds), "results": results}


# --- real vLLM replicas -------------------------------------------------------------

METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9.eE+-]+)")


async def prefix_counters(client: httpx.AsyncClient, base_url: str) -> tuple[float, float]:
    root = base_url.rstrip("/").removesuffix("/v1")
    text = (await client.get(f"{root}/metrics")).text
    hits = queries = 0.0
    for line in text.splitlines():
        m = METRIC_LINE.match(line)
        if not m or m.group(1).endswith("_created"):
            continue
        name, value = m.group(1), float(m.group(3))
        if "prefix_cache_hits" in name:
            hits += value
        elif "prefix_cache_queries" in name:
            queries += value
    return hits, queries


async def run_real(urls, model, policy, groups, n, concurrency, prefix_tokens, max_tokens, zipf_s, seed):
    salt = f"[run {uuid.uuid4().hex[:8]}] "
    prompts = {g: system_prompt(g, prefix_tokens, salt) for g in range(groups)}
    reps = [Replica(u, adapter=None) for u in urls]
    pool = ReplicaPool(replicas=reps, policy=policy)
    rng = random.Random(seed)
    order = zipf_groups(groups, n, zipf_s, rng)
    sem = asyncio.Semaphore(concurrency)
    ttft, errors = [], 0

    async with httpx.AsyncClient(timeout=300) as client:
        before = [await prefix_counters(client, u) for u in urls]

        async def one(i, g):
            nonlocal errors
            messages = [{"role": "system", "content": prompts[g]},
                        {"role": "user", "content": f"Request {i}: summarise your rules in one line."}]
            req = InferRouteRequest(model=model, messages=[InferRouteMessage(**m) for m in messages])
            async with sem:
                replica = pool.pick(req)
                replica.in_flight += 1
                start = time.perf_counter()
                try:
                    async with client.stream("POST", f"{replica.replica_id.rstrip('/')}/chat/completions", json={
                        "model": model, "messages": messages, "max_tokens": max_tokens,
                        "temperature": 0, "stream": True}) as r:
                        r.raise_for_status()
                        async for line in r.aiter_lines():
                            if line.startswith("data: ") and '"content"' in line:
                                ttft.append((time.perf_counter() - start) * 1000)
                                break
                        async for _ in r.aiter_lines():
                            pass
                    replica.served += 1
                except Exception:
                    errors += 1
                finally:
                    replica.in_flight -= 1

        t0 = time.perf_counter()
        await asyncio.gather(*(one(i, g) for i, g in enumerate(order)))
        wall = time.perf_counter() - t0
        after = [await prefix_counters(client, u) for u in urls]

    hits = sum(a[0] - b[0] for a, b in zip(after, before))
    queries = sum(a[1] - b[1] for a, b in zip(after, before))
    return {"hit_rate": round(hits / queries, 4) if queries else None,
            "ttft_p50_ms": round(percentile(ttft, 0.5), 1), "ttft_p95_ms": round(percentile(ttft, 0.95), 1),
            "throughput_rps": round((n - errors) / wall, 2), "errors": errors,
            "served_per_replica": {r.replica_id: r.served for r in reps}}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--urls", nargs="+")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--requests", type=int, default=800)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--prefix-tokens", type=int, default=2500)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--zipf", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    args = ap.parse_args()

    if args.simulate:
        result = run_simulation()
        out = HERE / "results" / "prefix_routing_simulated.json"
    elif args.urls:
        result = {"SIMULATED": False, "urls": args.urls, "model": args.model,
                  "params": {k: getattr(args, k) for k in ("groups", "requests", "concurrency",
                                                           "prefix_tokens", "max_tokens", "zipf", "seed")},
                  "results": {}}
        for policy in args.policies:
            result["results"][policy] = await run_real(
                args.urls, args.model, policy, args.groups, args.requests, args.concurrency,
                args.prefix_tokens, args.max_tokens, args.zipf, args.seed)
            print(policy, result["results"][policy])
        out = HERE / "results" / "prefix_routing.json"
    else:
        ap.error("pass --simulate or --urls")

    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["results"], indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
