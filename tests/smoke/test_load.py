"""Two real gateway processes under load: a full pool, a disk that stops, and what a call costs in CPU.

None of it reads a clock to pass. The provider holds calls until the test lets them go, the disk stops
until the test starts it again, and a call's CPU is compared with a reference task run beside it
(benchmarks/cpu_per_call.py). The timeouts here only end a run that is stuck: a busy machine makes these
tests slower, not red.

Nightly (INFERROUTE_TEST_NIGHTLY=1, `make test-nightly`), or alone with `make test-load`. Needs
INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_POSTGRES_DSN.
"""
import asyncio
import http.server
import json
import os
import platform
import signal
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
import redis.asyncio as aioredis

from benchmarks import cpu_per_call
from tests.redis_server import delete_money_keys
from tests.smoke import gateways as harness
from tests.smoke.gateways import ADMIN_TOKEN, MODEL, GatewayProcess, gateways, smoke_redis_url

pytestmark = [pytest.mark.nightly, pytest.mark.timeout(900)]  # past STUCK_S, so that a stuck test says on what

INSTRUMENTED = str(Path(__file__).with_name("instrumented_gateway.py"))
STUCK_S = 180  # nothing here takes this long unless it never will
BUSY_TENANTS, CALLS_EACH = 4, 30  # a default plan's calls in flight: together more than 100, the pool that starved
RUN = uuid.uuid4().hex  # in every prompt: the tenants are the same each run, and so is the Redis their replies are in
# The exact cache is on, as in production: the CPU a call costs includes its keys, a miss and a write.
CACHES = {"INFERROUTE_CACHE_ENABLED": "true", "INFERROUTE_CACHE_TTL_SECONDS": "60"}
UNLIMITED = {"requests_per_minute": 10**6, "max_in_flight": 400, "daily_tokens": 10**9, "monthly_tokens": 10**9}


class HoldingProvider(harness._Provider):
    """The smoke provider, which keeps a call whose prompt starts with "hold" until `released` is set."""

    calls: list[dict]
    lock: threading.Lock
    released: threading.Event
    protocol_version = "HTTP/1.1"  # connections are kept, as a real provider's are

    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        body = self.rfile.read(int(self.headers["content-length"]))
        held = json.loads(body)["messages"][-1]["content"].startswith("hold")
        if held:
            with self.lock:
                self.calls.append({"held": True})
            self.released.wait(STUCK_S)
        self.answer(body)

    def answer(self, body: bytes) -> None:
        reply = json.dumps({
            "id": "chatcmpl-load", "object": "chat.completion", "created": 1, "model": json.loads(body)["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 20, "total_tokens": 25}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 512  # every held call connects at once; the default backlog of 5 would drop some
    daemon_threads = True


@contextmanager
def holding_provider():
    handler = type("Provider", (HoldingProvider,), {"calls": [], "lock": threading.Lock(),
                                                    "released": threading.Event()})
    server = _Server(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, name="load-provider", daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", handler
    finally:
        handler.released.set()
        server.shutdown()
        server.server_close()


def send(gateway: GatewayProcess, method: str, path: str, key: str | None = None, body: dict | None = None):
    """(status, reply) of one request; (0, why) when nothing answered."""
    request = urllib.request.Request(gateway.url(path), method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"content-type": "application/json"})
    if key:
        request.add_header("authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=STUCK_S) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read() or b"{}")
    except OSError as e:
        return 0, repr(e)


def ask(gateway: GatewayProcess, key: str, text: str):
    return send(gateway, "POST", "/v1/chat/completions", key, {
        "model": MODEL, "max_tokens": 50, "messages": [{"role": "user", "content": f"{text} ({RUN})"}]})


def tenant_key(gateway: GatewayProcess, tenant: str, **limits) -> str:
    if limits:
        status, reply = send(gateway, "PUT", f"/v1/admin/tenants/{tenant}", ADMIN_TOKEN, {"limits": limits})
        assert status == 200, reply
    status, reply = send(gateway, "POST", "/v1/admin/keys", ADMIN_TOKEN, {"tenant": tenant, "name": "load"})
    assert status == 201, status  # never the reply: it may hold a key
    return reply["key"]


def wait_until(happened) -> bool:
    """Whether happened() came true before the run counts as stuck."""
    deadline = time.monotonic() + STUCK_S
    while not happened():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


async def _clear(url: str) -> None:
    client = aioredis.from_url(url, decode_responses=True)
    try:
        await delete_money_keys(client)
    finally:
        await client.aclose()


@pytest.fixture
def world(tmp_path, fresh_dsn):
    """Two instrumented gateways on one Redis and one Postgres, the provider they call, and the folder they share."""
    redis_url = smoke_redis_url()
    shared = tmp_path / "shared"
    shared.mkdir()
    asyncio.run(_clear(redis_url))
    try:
        with holding_provider() as (url, provider), \
                gateways(tmp_path, 2, entry=[INSTRUMENTED], dsn=fresh_dsn, redis_url=redis_url, provider_url=url,
                         LOAD_TEST_DIR=str(shared), **CACHES) as pair:
            try:
                yield pair, provider, shared
            finally:
                (shared / "hold-disk").unlink(missing_ok=True)  # or the gateways could not stop
                provider.released.set()
    finally:
        asyncio.run(_clear(redis_url))


# --- A pool filled by several tenants -------------------------------------------------------------


def test_tenants_at_their_limit_do_not_keep_another_tenant_from_the_provider(world):
    """PERF-02b: four ordinary tenants filled a provider's 100 connections, and every other tenant got 503."""
    (gateway, _), provider, _ = world
    busy = [tenant_key(gateway, f"busy-{i}") for i in range(BUSY_TENANTS)]
    quiet = tenant_key(gateway, "quiet")
    expected = BUSY_TENANTS * CALLS_EACH
    with ThreadPoolExecutor(expected) as pool:
        held: list[Future] = [pool.submit(ask, gateway, key, f"hold {i}") for key in busy for i in range(CALLS_EACH)]
        try:
            assert wait_until(lambda: len(provider.calls) == expected or any(f.done() for f in held))
            assert [f.result() for f in held if f.done()] == [], "a call inside its tenant's limit was refused"
            # All of theirs are at the provider, and stay there: whether this is answered is not a race.
            for i in range(3):
                status, reply = ask(gateway, quiet, f"quiet {i}")
                assert status == 200, reply
            assert not any(f.done() for f in held)
        finally:
            provider.released.set()
        assert {f.result()[0] for f in held} == {200}


# --- A disk that stops ------------------------------------------------------------------------------


def test_a_stopped_disk_holds_only_the_calls_that_wait_for_it(world):
    """PERF-NEW-FSYNC: a sync on the event loop stopped every request and stream of the process."""
    (gateway, other), _, shared = world
    key = tenant_key(gateway, "writer", **UNLIMITED)
    assert ask(gateway, key, "warm up")[0] == 200
    syncs = shared / f"syncs-{gateway.process.pid}"
    before = len(syncs.read_text().splitlines())
    calls = 16
    with ThreadPoolExecutor(calls + 1) as pool:
        (shared / "hold-disk").touch()
        waiting = [pool.submit(ask, gateway, key, f"call {i}") for i in range(calls)]
        try:
            assert wait_until(lambda: len(syncs.read_text().splitlines()) > before), "no call reached the disk"
            live = pool.submit(send, gateway, "GET", "/v1/health/live")
            assert wait_until(live.done) and live.result()[0] == 200, "the event loop waits for the disk"
            assert not any(f.done() for f in waiting)  # no call is made before its line is on the disk
            assert send(other, "GET", "/v1/health/live")[0] == 200
        finally:
            (shared / "hold-disk").unlink()
        assert {f.result()[0] for f in waiting} == {200}
    # Each call writes two lines, one before the provider and one after. The calls that waited together
    # share a sync, so there are fewer syncs than lines however slow the machine is.
    assert len(syncs.read_text().splitlines()) - before < 2 * calls


# --- CPU per call -------------------------------------------------------------------------------------


def _cpu_seconds(shared: Path, pair: list[GatewayProcess]) -> float:
    """The CPU both processes have used so far, each asked by a signal."""
    total = 0.0
    for gateway in pair:
        report = shared / f"cpu-{gateway.process.pid}"
        report.unlink(missing_ok=True)
        os.kill(gateway.process.pid, signal.SIGUSR1)
        assert wait_until(report.exists), "the gateway did not report its CPU time"
        total += float(report.read_text())
    return total


ROUNDS, CALLS_A_ROUND = 8, 100


def _round_cpu_ms(world, key: str, number: int, pool: ThreadPoolExecutor) -> float:
    """The CPU one call of this round took, both gateways' work included."""
    pair, _, shared = world
    before = _cpu_seconds(shared, pair)
    asked = [pool.submit(ask, pair[i % 2], key, f"round {number} call {i}") for i in range(CALLS_A_ROUND)]
    statuses = {call.result()[0] for call in asked}
    used = _cpu_seconds(shared, pair) - before
    assert statuses == {200}
    return used * 1000 / CALLS_A_ROUND


def test_a_call_costs_about_the_cpu_it_did_when_the_figure_was_recorded(world):
    """PERF-15: nothing noticed a change that doubled what a call costs. LOAD_TEST_RECORD=1 records instead."""
    key = tenant_key(world[0][0], "steady", **UNLIMITED, monthly_usd=1000.0)
    rounds = []
    with ThreadPoolExecutor(8) as pool, cpu_per_call.Reference() as reference:
        _round_cpu_ms(world, key, 0, pool)  # imports, connects and fills caches
        for number in range(1, ROUNDS + 1):
            reference.ms()  # from here on: the same seconds as the round
            call_ms = _round_cpu_ms(world, key, number, pool)
            rounds.append((call_ms, reference.ms()))
    units, cpu_ms = cpu_per_call.in_reference_units(rounds), min(call_ms for call_ms, _ in rounds)
    if os.environ.get("LOAD_TEST_RECORD") == "1":
        cpu_per_call.record(units, cpu_ms)
        return
    measured = f"a call costs {units:.4f} reference units of CPU ({cpu_ms:.2f} ms)"
    print(f"\n{measured}")
    figure = cpu_per_call.recorded()
    assert figure is not None, (  # red, not skipped: nothing was compared
        f"{measured} on {platform.machine()}, which has no figure in {cpu_per_call.RESULT}: "
        "record one with LOAD_TEST_RECORD=1, and commit it")
    assert not cpu_per_call.too_dear(units, figure), (
        f"{measured}, against {figure:.4f} recorded in {cpu_per_call.RESULT}: "
        "find what got dearer, or record the new figure if it is meant")
