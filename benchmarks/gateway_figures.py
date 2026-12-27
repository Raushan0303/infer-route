"""What one gateway process adds to a call, and how many it can take: the figures in README and OPERATIONS.md.

    make figures TEST_ENV=<file naming the test services>

One command: it starts a provider that costs nothing (benchmarks/slow_provider.py)
and one gateway as production runs it, with the per-tenant limits, a USD cap
and the exact cache on, on a real Redis and Postgres, and measures

- added latency: the same calls to the provider directly and through the
  gateway, 1, 8 and 32 at a time, in turns;
- an exact cache hit through the whole gateway;
- calls in flight: replies that take 3 s, more and more of them at once;
- calls a second: replies that take 1 s, arriving faster and faster until
  one process no longer keeps up, twice in a row (sustained()).

Everything runs on one machine, so run it on a quiet one: the load average
before and after is in the result, with the machine, the date and the commit.
It takes about four minutes. Writes benchmarks/results/gateway_figures.json
"""
import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import redis.asyncio as aioredis

from benchmarks import load
from benchmarks.gateway_overhead import percentile
from benchmarks.slow_provider import SlowProvider
from tests.postgres_server import create_database, drop_database
from tests.redis_server import delete_money_keys
from tests.smoke import gateways as harness
from tests.smoke.gateways import ADMIN_TOKEN, GatewayProcess, gateways, smoke_redis_url

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "benchmarks" / "results" / "gateway_figures.json"

PROVIDER_LATENCY_MS = 50.0
AT_A_TIME = {1: 100, 8: 400, 32: 1200}  # callers: calls a round
IN_FLIGHT, HELD_S = (50, 100, 200, 400), 3.0
RATES, REPLY_S = (50, 100, 150, 200, 250, 300, 350, 400), 1.0
STEP_S = 10.0  # how long calls arrive in each step of the two curves
KEEPS_UP_BELOW_MS = 100.0
CACHES = {"INFERROUTE_CACHE_ENABLED": "true", "INFERROUTE_CACHE_TTL_SECONDS": "3600"}
# A cap of every kind, so that each is checked, and none that a run could reach.
PLAN = {"requests_per_minute": 10**6, "max_in_flight": 480, "daily_tokens": 10**9, "monthly_tokens": 10**9,
        "monthly_usd": 10_000.0}


def spread(seconds: list[float]) -> dict[str, float]:
    return {"p50_ms": round(percentile(seconds, 0.50) * 1000, 2), "p95_ms": round(percentile(seconds, 0.95) * 1000, 2)}


def sustained(step: dict) -> bool:
    """One process keeps up: every call was answered, and 95 in 100 waited less than KEEPS_UP_BELOW_MS for it."""
    return set(step["answers"]) == {"200"} and step["added_p95_ms"] < KEEPS_UP_BELOW_MS


class Figures:

    def __init__(self, gateway: GatewayProcess, shared: Path, direct: load.Caller, through: load.Caller) -> None:
        self._gateway, self._shared, self._direct, self._through = gateway, shared, direct, through
        self._steps = 0  # in the prompts of a step: one that is measured again must not be answered from the cache

    def _cpu(self) -> float:
        return load.cpu_seconds(self._gateway.process.pid, self._shared)

    async def added_latency(self, rounds: int) -> list[dict]:
        rows = []
        for callers, calls in AT_A_TIME.items():
            measured = [await self._round(callers, calls, number) for number in range(rounds)]
            rows.append({"at_a_time": callers, "calls_a_round": calls, "rounds": measured, **{
                figure: round(statistics.median(one[figure] for one in measured), 2)
                for figure in ("added_p50_ms", "added_p95_ms", "calls_a_second")}})
            print(f"{callers} at a time: +{rows[-1]['added_p50_ms']} ms p50, +{rows[-1]['added_p95_ms']} ms p95",
                  flush=True)
        return rows

    async def _round(self, callers: int, calls: int, number: int) -> dict:
        prompts = [f"round {number} at {callers}: {i}" for i in range(calls)]
        started = asyncio.get_running_loop().time()
        direct = await load.at_once(self._direct, prompts, callers)
        between = asyncio.get_running_loop().time()
        through = await load.at_once(self._through, prompts, callers)
        took_s = asyncio.get_running_loop().time() - between
        assert load.outcomes(direct) == load.outcomes(through) == {"200": calls}, load.outcomes(through)
        alone, with_gateway = spread([a.seconds for a in direct]), spread([a.seconds for a in through])
        return {"direct": alone, "through_gateway": with_gateway,
                "added_p50_ms": round(with_gateway["p50_ms"] - alone["p50_ms"], 2),
                "added_p95_ms": round(with_gateway["p95_ms"] - alone["p95_ms"], 2),
                "calls_a_second": round(calls / took_s, 1), "direct_calls_a_second": round(calls / (between - started), 1)}

    async def exact_hit(self, calls: int = 300) -> dict:
        await self._through.ask("the same question")
        answers = await load.at_once(self._through, ["the same question"] * calls, 1)
        assert load.outcomes(answers) == {"200": calls}
        hit = spread([a.seconds for a in answers])
        assert hit["p50_ms"] < PROVIDER_LATENCY_MS, "not answered from the cache"
        print(f"exact hit: {hit['p50_ms']} ms p50, {hit['p95_ms']} ms p95", flush=True)
        return {"calls": calls, **hit}

    async def step(self, a_second: float, reply_s: float) -> dict:
        """Calls that arrive for STEP_S, each answered after `reply_s`: what they waited beyond it, and cost."""
        calls, self._steps = int(a_second * STEP_S), self._steps + 1
        before = self._cpu()
        answers = await load.arriving(
            lambda i: self._through.ask(f"wait {reply_s} step {self._steps} call {i}"), a_second, calls)
        added = spread([a.seconds - reply_s for a in answers])
        row = {"calls_a_second": round(a_second, 1), "reply_s": reply_s, "in_flight": round(a_second * reply_s),
               "calls": calls, "answers": load.outcomes(answers), "added_p50_ms": added["p50_ms"],
               "added_p95_ms": added["p95_ms"], "cpu_ms_per_call": round((self._cpu() - before) * 1000 / calls, 2)}
        print(f"{row['calls_a_second']} calls a second, {row['in_flight']} in flight: +{row['added_p95_ms']} ms p95, "
              f"{row['cpu_ms_per_call']} ms of CPU a call, {row['answers']}", flush=True)
        await asyncio.sleep(2)
        return row

    async def in_flight_curve(self) -> list[dict]:
        return [await self.step(count / HELD_S, HELD_S) for count in IN_FLIGHT]

    async def calls_a_second(self) -> dict:
        steps: list[dict] = []
        for a_second in RATES:
            for _ in range(2):  # a step that fails is measured once more: a hiccup of the machine looks the same
                steps.append(await self.step(a_second, REPLY_S))
                if sustained(steps[-1]):
                    break
            else:
                break
        kept_up = [step["calls_a_second"] for step in steps if sustained(step)]
        return {"keeps_up_means": f"every call answered, and p95 of the added wait under {KEEPS_UP_BELOW_MS:g} ms",
                "one_process_keeps_up_with": max(kept_up, default=0), "steps": steps}


def _git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _processor() -> str:
    if platform.system() == "Darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    named = [line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name")]
    return named[0] if named else platform.processor()


def where_and_when() -> dict:
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain")),
        "machine": {"processor": _processor(), "cpus": os.cpu_count(), "architecture": platform.machine(),
                    "system": platform.platform(), "python": platform.python_version()}}


SETUP = {
    "gateway": "one process, app.serve, keys mode, Postgres key store",
    "on": ["rate limit", "in-flight limit", "token quota", "USD budget", "exact cache", "usage rows and outbox"],
    "off": ["semantic cache (its default)", "tracing export", "RAG", "MCP"],
    "stub_provider_ms": PROVIDER_LATENCY_MS,
    "note": "provider, gateway, stores and callers share the machine",
}


@contextmanager
def _one_gateway(home: Path, provider: SlowProvider, dsn: str) -> Iterator[tuple[GatewayProcess, str]]:
    """The gateway, and a key of a tenant with PLAN."""
    with gateways(home, 1, entry=[load.ENTRY], dsn=dsn, redis_url=smoke_redis_url(), provider_url=provider.url,
                  LOAD_TEST_DIR=str(home), **CACHES) as (gateway,):
        status, reply, _ = harness.call(gateway, "PUT", "/v1/admin/tenants/figures", key=ADMIN_TOKEN,
                                        body={"limits": PLAN})
        assert status == 200, reply
        status, reply, _ = harness.call(gateway, "POST", "/v1/admin/keys", key=ADMIN_TOKEN,
                                        body={"tenant": "figures", "name": "figures"})
        assert status == 201, status  # never the reply: it may hold a key
        yield gateway, reply["key"]


async def _clear_redis() -> None:
    client = aioredis.from_url(smoke_redis_url(), decode_responses=True)
    try:
        await delete_money_keys(client)
    finally:
        await client.aclose()


async def _measure(gateway: GatewayProcess, key: str, provider: SlowProvider, shared: Path, rounds: int) -> dict:
    async with load.Caller(provider.url) as direct, load.Caller(gateway.url("/v1"), key) as through:
        for caller in (direct, through):  # imports, connections, caches
            await load.at_once(caller, [f"warm {i}" for i in range(200)], 32)
        figures = Figures(gateway, shared, direct, through)
        return {"added_latency": await figures.added_latency(rounds), "exact_hit": await figures.exact_hit(),
                "calls_in_flight": await figures.in_flight_curve(), "calls_a_second": await figures.calls_a_second()}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--rounds", type=int, default=3, help="of the added latency; the median is reported")
    parser.add_argument("--out", type=Path, default=RESULT)
    options = parser.parse_args()
    for variable in ("INFERROUTE_TEST_REDIS_URL", "INFERROUTE_TEST_POSTGRES_DSN"):
        if not os.environ.get(variable):
            parser.error(f"{variable} is not set: name a throwaway server, or use make figures TEST_ENV=<file>")
    postgres = os.environ["INFERROUTE_TEST_POSTGRES_DSN"]
    told: dict = {**where_and_when(), "load_average_before": round(os.getloadavg()[0], 1)}
    if told["load_average_before"] > (os.cpu_count() or 1) / 4:
        print(f"The machine is busy (load {told['load_average_before']}): these figures will not be worth keeping")
    asyncio.run(_clear_redis())
    dsn = asyncio.run(create_database(postgres))
    try:
        with tempfile.TemporaryDirectory(prefix="inferroute-figures-") as home, \
                SlowProvider(PROVIDER_LATENCY_MS) as provider, _one_gateway(Path(home), provider, dsn) as (gateway, key):
            measured = asyncio.run(_measure(gateway, key, provider, Path(home), options.rounds))
    finally:
        asyncio.run(drop_database(postgres, dsn))
        asyncio.run(_clear_redis())
    told["load_average_after"] = round(os.getloadavg()[0], 1)
    options.out.write_text(json.dumps({**told, "setup": SETUP, **measured}, indent=2) + "\n")
    print(f"wrote {options.out}")


if __name__ == "__main__":
    main()
