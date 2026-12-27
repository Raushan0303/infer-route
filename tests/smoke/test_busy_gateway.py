"""One real gateway process with hundreds of calls in flight, and a quiet tenant beside them (QUAL-N2).

The load follows the machine: how many calls a second it can do is measured first, and the calls then arrive
at a share of that. A slow machine gets fewer calls, each held longer, so the number in flight is the same.
What passes is a comparison too: calls that are held against calls that are answered at once, arriving at the
same rate, both in units of a reference task run beside them (benchmarks/cpu_per_call.py). Other work on the
machine can only make an attempt worse, so one good one of ATTEMPTS is enough: with a fault, none is good.

Nightly, or with `make test-load`. Needs INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_POSTGRES_DSN.
"""
import asyncio
import re
import time
import urllib.request
import uuid
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
import redis.asyncio as aioredis

from benchmarks import cpu_per_call, load
from benchmarks.slow_provider import SlowProvider
from tests.redis_server import delete_money_keys
from tests.smoke import gateways as harness
from tests.smoke.gateways import ADMIN_TOKEN, GatewayProcess, gateways, smoke_redis_url

pytestmark = [pytest.mark.nightly, pytest.mark.timeout(900)]

STUCK_S = 180  # nothing here takes this long unless it never will
# As in production: a miss and a write of the exact cache are part of every call.
CACHES = {"INFERROUTE_CACHE_ENABLED": "true", "INFERROUTE_CACHE_TTL_SECONDS": "60"}
ROOMY = {"requests_per_minute": 10**6, "daily_tokens": 10**9, "monthly_tokens": 10**9, "monthly_usd": 1000.0}

IN_FLIGHT = 400
OF_WHAT_IT_CAN = 0.4  # the calls that arrive a second, of those it answers when 8 callers ask one after the other
ARRIVE_FOR = 3  # times as long as one call is held: a third to fill up, the rest with IN_FLIGHT there
FILLER = 300  # calls a measurement with few in flight makes
ATTEMPTS = 3
# Held calls cost 1.0 to 1.3 times those answered at once here, and 2.3 to 3.2 times with one pool of httpx's.
DEARER_AT_MOST = 1.5
# Room for the calls a slow moment piles up: this test is about what IN_FLIGHT calls cost, not about a limit.
NO_CEILING = {"INFERROUTE_GATEWAY_MAX_IN_FLIGHT": "2000", "INFERROUTE_RETRY_BUDGET_MAX_CONCURRENT": "2000"}


async def _clear(url: str) -> None:
    client = aioredis.from_url(url, decode_responses=True)
    try:
        await delete_money_keys(client)
    finally:
        await client.aclose()


@pytest.fixture
def busy(request, tmp_path, fresh_dsn):
    """A gateway with the caches on, the provider it calls, and the folder it shares with the test."""
    redis_url = smoke_redis_url()
    shared = tmp_path / "shared"
    shared.mkdir()
    asyncio.run(_clear(redis_url))
    try:
        with SlowProvider() as provider, gateways(
                tmp_path, 1, entry=[load.ENTRY], dsn=fresh_dsn, redis_url=redis_url, provider_url=provider.url,
                LOAD_TEST_DIR=str(shared), **CACHES, **getattr(request, "param", {})) as (gateway,):
            yield gateway, provider, shared
    finally:
        asyncio.run(_clear(redis_url))


def tenant(gateway: GatewayProcess, name: str, **limits) -> load.Caller:
    """A caller with a key of its own, on a plan with these limits (none: the default plan)."""
    if limits:
        status, reply, _ = harness.call(gateway, "PUT", f"/v1/admin/tenants/{name}", key=ADMIN_TOKEN,
                                        body={"limits": limits})
        assert status == 200, reply
    status, reply, _ = harness.call(gateway, "POST", "/v1/admin/keys", key=ADMIN_TOKEN,
                                    body={"tenant": name, "name": "load"})
    assert status == 201, status  # never the reply: it may hold a key
    return load.Caller(gateway.url("/v1"), reply["key"])


def metric(gateway: GatewayProcess, series: str) -> float:
    request = urllib.request.Request(gateway.url("/metrics"), headers={"authorization": f"Bearer {ADMIN_TOKEN}"})
    with urllib.request.urlopen(request, timeout=STUCK_S) as reply:
        found = re.search(rf"^{re.escape(series)} (\S+)$", reply.read().decode(), re.MULTILINE)
    assert found, f"no {series} in /metrics"
    return float(found.group(1))


async def until(happened: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + STUCK_S
    while not await asyncio.to_thread(happened):
        assert time.monotonic() < deadline, f"never happened: {what}"
        await asyncio.sleep(0.05)


def assert_redis_breaker_never_opened(gateway: GatewayProcess) -> None:
    assert "breaker open, commands fail at once" not in gateway.output()
    assert metric(gateway, 'inferroute_redis_breaker_open{client="ledger"}') == 0


# --- Hundreds in flight, and more arriving ------------------------------------------------------------


class Meter:
    """CPU per call of whatever is run through it, in reference units and in ms."""

    def __init__(self, gateway: GatewayProcess, shared: Path, reference: cpu_per_call.Reference) -> None:
        self._read = lambda: load.cpu_seconds(gateway.process.pid, shared)
        self._reference = reference

    async def __call__(self, calls: int, work) -> tuple[float, float, list[load.Answer]]:
        await asyncio.to_thread(self._reference.ms)  # from here on: the same seconds as the work
        before = await asyncio.to_thread(self._read)
        answers = await work
        used_ms = (await asyncio.to_thread(self._read) - before) * 1000 / calls
        return used_ms / await asyncio.to_thread(self._reference.ms), used_ms, answers


@pytest.mark.parametrize("busy", [NO_CEILING], indirect=True, ids=[""])
def test_a_quiet_tenant_is_served_beside_400_calls_in_flight(busy):
    """PERF-N1: at about 100 calls a second the event loop fell behind, and the Redis breaker shut everyone out."""
    gateway, _, shared = busy
    with cpu_per_call.Reference() as reference:
        told = asyncio.run(_beside_400(gateway, shared, Meter(gateway, shared, reference)))
    warnings.warn(told, stacklevel=1)  # pytest prints a passing test's warnings, not what it printed


async def _beside_400(gateway: GatewayProcess, shared: Path, metered: Meter) -> str:
    async with tenant(gateway, "steady", max_in_flight=1900, **ROOMY) as steady, tenant(gateway, "quiet") as quiet:
        await load.at_once(steady, [f"warm {i}" for i in range(100)], 8)  # imports, connects and fills caches
        attempts: list[str] = []
        good = False
        while not good and len(attempts) < ATTEMPTS:
            good, told = await _attempt(gateway, metered, steady, quiet, f"attempt {len(attempts)}")
            attempts.append(told)
            assert_redis_breaker_never_opened(gateway)  # in no attempt: a busy machine is no reason
        assert good, "\n".join(attempts)

        # And when the loop does fall behind, whatever for: Redis is well, and nobody is shut out after it.
        (shared / "late-connects").touch()
        await load.at_once(steady, [f"together {i}" for i in range(120)], 120)
        assert_redis_breaker_never_opened(gateway)
        assert "event loop was" in gateway.output(), "no connection to Redis was late: this showed nothing"
        assert (await checked(quiet, "after a late loop")).status == 200
        return "\n".join(attempts)


async def _attempt(gateway: GatewayProcess, metered: Meter, steady: load.Caller, quiet: load.Caller,
                   name: str) -> tuple[bool, str]:
    """IN_FLIGHT calls held at once, with others arriving and leaving: whether all went well, and what happened."""
    started = time.perf_counter()
    await load.at_once(steady, [f"{name} speed {i}" for i in range(FILLER)], 8)
    a_second = OF_WHAT_IT_CAN * FILLER / (time.perf_counter() - started)
    held_s, calls = IN_FLIGHT / a_second, IN_FLIGHT * ARRIVE_FOR
    most, asked = 0.0, []

    async def answered_at_once(when: str) -> float:
        units, _, _ = await metered(FILLER, load.arriving(
            lambda i: steady.ask(f"{name} {when} {i}"), a_second, FILLER))
        return units

    async def watch() -> None:
        nonlocal most
        while True:
            asked.append(await quiet.ask(f"{name} quiet {len(asked)}"))
            most = max(most, await asyncio.to_thread(metric, gateway, "inferroute_gateway_calls_in_flight"))
            await asyncio.sleep(1)

    few = [await answered_at_once("before")]
    watching = asyncio.create_task(watch())
    units, ms, answers = await metered(calls, load.arriving(
        lambda i: steady.ask(f"wait {held_s} {name} call {i}"), a_second, calls))
    watching.cancel()
    few.append(await answered_at_once("after"))

    dearer, slowest = units / min(few), max(answer.seconds for answer in asked)
    told = (f"{a_second:.0f} calls a second held {held_s:.1f} s, {most:.0f} in flight: a call cost {ms:.2f} ms of CPU, "
            f"{dearer:.2f} times one that is answered at once; {load.outcomes(answers)}; the quiet tenant waited "
            f"{slowest:.2f} s at most, {load.outcomes(asked)}")
    good = (load.outcomes(answers) == {"200": calls} and load.outcomes(asked) == {"200": len(asked)}
            and most > 0.8 * IN_FLIGHT  # else this measured something easier
            and dearer < DEARER_AT_MOST
            and slowest < held_s)  # behind the queue of a loop that has fallen behind, it waits longer
    return good, told


async def checked(caller: load.Caller, prompt: str) -> load.Answer:
    """The answer once the limits could be checked: on a machine that is busy enough Redis does not answer in time."""
    deadline = time.monotonic() + STUCK_S
    while True:
        answer = await caller.ask(prompt)
        if answer.code not in ("limits_unavailable", "ConnectError") or time.monotonic() > deadline:
            return answer
        await asyncio.sleep(1)  # its Retry-After


# --- A plan that would fill the process -----------------------------------------------------------------


def test_large_plans_leave_a_quiet_tenant_its_place(busy):
    """PERF-N2: one plan of 12,000 requests a minute held all 512 places, and a quiet tenant got only 503s."""
    asyncio.run(_beside_large_plans(*busy[:2]))


async def _beside_large_plans(gateway: GatewayProcess, provider: SlowProvider) -> None:
    ceiling, share, kept = 512, 256, 32  # the defaults (app/resilience/in_flight.py)

    async def fill(calls_of: list[load.Caller], calls: int, get_in: int) -> list[asyncio.Task[load.Answer]]:
        """`calls` slow calls, by turns: `get_in` of them reach the provider, and the others are refused."""
        asked = [asyncio.create_task(checked(calls_of[i % len(calls_of)], f"hold {uuid.uuid4()}")) for i in range(calls)]
        await until(lambda: provider.held() + sum(call.done() for call in asked) == calls, "every call placed")
        refused = load.outcomes([call.result() for call in asked if call.done()])
        assert (provider.held(), sum(refused.values())) == (get_in, calls - get_in), refused
        return asked

    async def empty(asked: list[asyncio.Task[load.Answer]]) -> None:
        provider.release()
        await asyncio.gather(*asked, return_exceptions=True)
        await until(lambda: metric(gateway, "inferroute_gateway_calls_in_flight") == 0, "every place given back")

    async def quiet_is_served() -> None:
        for i in range(4):
            assert (await checked(quiet, f"quiet {i}")).status == 200

    rate = {**ROOMY, "requests_per_minute": 12_000}
    async with tenant(gateway, "large", **rate) as large, tenant(gateway, "quiet") as quiet, \
            tenant(gateway, "asks-1", **ROOMY, max_in_flight=ceiling) as asks_1, \
            tenant(gateway, "asks-2", **ROOMY, max_in_flight=ceiling) as asks_2:
        asked = await fill([large], ceiling + 28, share)
        await quiet_is_served()
        await empty(asked)

        asked = await fill([asks_1, asks_2], ceiling + 28, ceiling - kept)
        await quiet_is_served()
        for call in asked:  # and every caller hangs up at once
            call.cancel()
        await asyncio.gather(*asked, return_exceptions=True)
        await empty(asked)

        await empty(await fill([large], share + 10, share))  # no place was lost
