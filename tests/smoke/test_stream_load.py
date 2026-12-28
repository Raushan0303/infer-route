"""One real gateway process with live streams on it, on the OpenAI path and on Claude's (QUAL-R3-NO-STREAM-LOAD).

No load test had a stream in it: three layers that handed every chunk over between two tasks cost as much as the
rest of the gateway did, and nothing said so (PERF-R3-STREAMS). What fails here is a reply that did not come whole,
or a chunk that costs half as much CPU again as the recorded figure (benchmarks/cpu_per_call.py). No clock is read
to pass: a chunk may be as late as a busy machine makes it.

Nightly, or with `make test-load`. Needs INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_POSTGRES_DSN.
"""
import asyncio
import os
import warnings
from collections import Counter

import pytest
import uvloop

from benchmarks import cpu_per_call, load
from benchmarks.slow_provider import CLAUDE_MODEL, MODEL, SlowProvider
from tests.smoke import gateways as harness
from tests.smoke.gateways import ADMIN_TOKEN, GatewayProcess, chat, gateways, smoke_redis_url
from tests.smoke.test_busy_gateway import CACHES, ROOMY, _clear

pytestmark = [pytest.mark.nightly, pytest.mark.timeout(900)]

MODELS = {"openai": MODEL, "claude": CLAUDE_MODEL}
# At this many a process has room, so nearly every chunk is read, and written, alone: what is measured is a chunk.
LIVE, PIECES, GAP_MS, ROUNDS = 40, 200, 20, 6
CROWD = 300


@pytest.fixture
def streaming(tmp_path, fresh_dsn):
    """A gateway whose provider and whose Claude are benchmarks/slow_provider.py, a tenant's key, and their folder."""
    redis_url = smoke_redis_url()
    asyncio.run(_clear(redis_url))
    try:
        with SlowProvider() as provider, gateways(
                tmp_path, 1, entry=[load.ENTRY], dsn=fresh_dsn, redis_url=redis_url, provider_url=provider.url,
                LOAD_TEST_DIR=str(tmp_path), LOAD_TEST_CLAUDE_URL=provider.url,
                INFERROUTE_ANTHROPIC_API_KEY="sk-ant-smoke", **CACHES) as (gateway,):
            yield gateway, _key(gateway, "writer", max_in_flight=400, **ROOMY), tmp_path
    finally:
        asyncio.run(_clear(redis_url))


def _key(gateway: GatewayProcess, tenant: str, **limits) -> str:
    status, reply, _ = harness.call(gateway, "PUT", f"/v1/admin/tenants/{tenant}", key=ADMIN_TOKEN,
                                    body={"limits": limits})
    assert status == 200, reply
    status, reply, _ = harness.call(gateway, "POST", "/v1/admin/keys", key=ADMIN_TOKEN,
                                    body={"tenant": tenant, "name": "load"})
    assert status == 201, status  # never the reply: it may hold a key
    return reply["key"]


async def _together(gateway: GatewayProcess, key: str, path: str, streams: int, number: str) -> None:
    """`streams` replies written at once: each must come whole, in order and with its end."""
    async def one(index: int) -> load.Written:
        await asyncio.sleep(index * GAP_MS / 1000 / streams)  # so that no two pieces are due at the same moment
        return await load.write(gateway.port, key, MODELS[path], pieces=PIECES, gap_ms=GAP_MS, stream=True,
                                number=f"{number} {index}")

    written = await asyncio.gather(*(one(index) for index in range(streams)))
    assert Counter((reply.status, reply.whole) for reply in written) == {(200, True): streams}


@pytest.mark.parametrize("path", MODELS)
def test_a_chunk_costs_about_the_cpu_it_did_when_the_figure_was_recorded(streaming, path):
    gateway, key, shared = streaming
    uvloop.run(_together(gateway, key, path, LIVE, "warm"))  # imports, connects and fills caches
    rounds = []
    with cpu_per_call.Reference() as reference:
        for number in range(ROUNDS):
            reference.ms()  # from here on: the same seconds as the round
            before = load.cpu_seconds(gateway.process.pid, shared)
            uvloop.run(_together(gateway, key, path, LIVE, f"round {number}"))
            used_s = load.cpu_seconds(gateway.process.pid, shared) - before
            rounds.append((used_s * 1000 / (LIVE * PIECES), reference.ms()))
    units, cpu_ms, of = cpu_per_call.in_reference_units(rounds), min(ms for ms, _ in rounds), f"{path}_chunk"
    if os.environ.get("LOAD_TEST_RECORD") == "1":
        cpu_per_call.record(units, cpu_ms, of=of)
        return
    as_cheap, told = cpu_per_call.judged(units, cpu_ms, of=of)
    warnings.warn(told, stacklevel=1)  # pytest prints a passing test's warnings, not what it printed
    assert as_cheap, f"{told}: find what got dearer, or record the new figure if it is meant"


@pytest.mark.parametrize("path", MODELS)
def test_a_crowd_of_streams_all_come_whole_and_a_quiet_tenant_is_served_beside_them(streaming, path):
    gateway, key, _ = streaming
    quiet = _key(gateway, "quiet")

    async def beside() -> list[int]:
        crowd = asyncio.create_task(_together(gateway, key, path, CROWD, "crowd"))
        statuses = []
        while not crowd.done():
            statuses.append((await asyncio.to_thread(chat, gateway, quiet, messages=[
                {"role": "user", "content": f"quiet {len(statuses)} {load.RUN}"}]))[0])
            await asyncio.sleep(0.5)
        await crowd
        return statuses

    statuses = uvloop.run(beside())
    assert statuses and set(statuses) == {200}, Counter(statuses)
