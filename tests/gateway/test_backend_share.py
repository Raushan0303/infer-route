"""What calls wait for never holds all the gateway's places, however much of it hangs (SHARE-N3, SHARE-N6).

A hung chat provider had a share of the places. Two of them had the whole
gateway between them, and so did one hung tool server, or a hung embeddings
API: tenants of a healthy provider got 503 gateway_overloaded. One rule now
holds for them all: at most three times as many places as are free.
"""
import asyncio
import itertools
import random

import httpx
import pytest
from mcp import Client

from app.auth.keys import Limits
from app.core.config import settings
from app.main import app
from app.mcp.gateway import MCPGateway
from app.mcp.registry import MCPRegistry
from app.rag.embeddings import RAGEmbeddingService
from app.gateway.embeddings import ObservedEmbeddings
from app.gateway.streaming import finishing_streams_done
from app.resilience.in_flight import InFlight, newcomer_places
from tests.gateway.app_harness import SONNET, FakeAdapter, reply, until
from tests.gateway.test_fair_share import app_in_flight
from tests.gateway.test_provider_share import GPT, Hangs, _refusals_counted, _refused
from tests.gateway.test_vectors_held import SlowEmbeddings
from tests.mcp.test_fair_tools import Tool

OTHER = ("other-model", ("other-*",))
PLACES = 160  # the last 10 for quiet tenants


def _fill(counts: InFlight, backends: list[str], ceiling: int) -> list[int]:
    """Calls to each of `backends` in turn, none of which ends, until all are refused: how many each holds."""
    waiting = set(backends)
    while waiting:
        for backend in sorted(waiting):
            if counts.backend_full(backend, ceiling, alone=False):
                waiting.discard(backend)
            else:
                counts.enter_backend(backend)
                assert 0 < counts._at_backend.total() <= ceiling
    return [counts._at_backend[backend] for backend in backends]


@pytest.mark.parametrize("hung, each, healthy", [(1, 360, 120), (2, 206, 68), (3, 144, 48), (4, 111, 36)])
def test_however_many_backends_hang_a_healthy_one_gets_places(hung, each, healthy):
    """The table in app/resilience/in_flight.py, for a tenant that has calls in flight: one that answers has all that
    are left."""
    counts = InFlight()
    ceiling = 512 - newcomer_places(512)
    assert all(abs(held - each) <= 1 for held in _fill(counts, [f"hung-{n}" for n in range(hung)], ceiling))
    while counts._at_backend.total() < ceiling:
        assert not counts.backend_full("healthy", ceiling, alone=False)
        counts.enter_backend("healthy")
        counts.backend_answered("healthy")
    assert abs(counts._at_backend["healthy"] - healthy) <= 3
    assert not counts.backend_full("healthy", 512, alone=False)  # and the places kept for quiet tenants, on top


def test_a_share_of_one_is_no_limit_and_half_is_as_many_as_are_free(monkeypatch):
    monkeypatch.setattr(settings, "provider_in_flight_share", 0.5)
    assert _fill(InFlight(), ["a"], 100) == [50]
    monkeypatch.setattr(settings, "provider_in_flight_share", 1)
    counts = InFlight()
    for _ in range(1000):
        assert not counts.backend_full("a", 100, alone=False)
        counts.enter_backend("a")


def test_the_only_backend_has_every_place_until_another_has_a_call():
    counts = InFlight()
    leaves = [counts.enter_backend("a") for _ in range(99)]
    assert not counts.backend_full("a", 100, alone=True)
    leave = counts.enter_backend("b")
    assert counts.backend_full("a", 100, alone=True)
    leave()
    assert not counts.backend_full("a", 100, alone=True)
    for leave in leaves:
        leave()
    assert not counts._at_backend  # nothing is kept of a backend without calls


@pytest.fixture
def gateway(harness, monkeypatch):
    """Two providers, a tool and the embeddings API that hang, beside a healthy provider."""
    monkeypatch.setattr(settings, "gateway_max_in_flight", PLACES)
    harness.keys_mode()
    harness.sonnet_hangs, harness.other_hangs = Hangs(), Hangs()
    harness.providers(anthropic=(*SONNET, harness.sonnet_hangs), other=(*OTHER, harness.other_hangs),
                      openai=(*GPT, FakeAdapter(reply())))
    tools = MCPRegistry()
    tools.register("search", "r1", "mcp://a")
    harness.tool, harness.embeddings = Tool(), SlowEmbeddings()
    harness.set_state(mcp_registry=tools, mcp_gateway=MCPGateway(tools, lambda *_: Client(harness.tool.server)),
                      rag_embedding=ObservedEmbeddings(RAGEmbeddingService(
                          api_key="k", transport=httpx.MockTransport(harness.embeddings))))
    return harness


async def _key(gateway, tenant: str) -> str:
    await gateway.keys.set_tenant_limits(tenant, Limits(mcp_tools=("search",), max_in_flight=20))
    return await gateway.issue(tenant)


CALLS = {
    "sonnet": (lambda g, key: g.chat(key, model=SONNET[0]), lambda g: g.sonnet_hangs.calls),
    "other": (lambda g, key: g.chat(key, model=OTHER[0]), lambda g: g.other_hangs.calls),
    "tool": (lambda g, key: g.request("POST", "/v1/mcp/tools/search/invoke", key=key, json={"do": "hang"}),
             lambda g: g.tool.runs),
    "embeddings": (lambda g, key: g.request("POST", "/v1/embeddings", key=key, json={"input": "a"}),
                   lambda g: g.embeddings.calls),
}


async def _fill_with(gateway, kinds: list[str]) -> dict[str, list[asyncio.Task]]:
    """160 calls to each of `kinds`, twenty a tenant, once each is with its backend or refused."""
    tasks: dict[str, list[asyncio.Task]] = {kind: [] for kind in kinds}
    keys = {kind: [await _key(gateway, f"{kind}-{n}") for n in range(8)] for kind in kinds}
    for n in range(PLACES):
        for kind in kinds:
            call, arrived = CALLS[kind]
            tasks[kind].append(asyncio.create_task(call(gateway, keys[kind][n % 8])))
        await until(lambda sent=n + 1: all(CALLS[kind][1](gateway) + sum(t.done() for t in tasks[kind]) == sent
                                           for kind in kinds))
    return tasks


def _let_go(gateway) -> None:
    for hung in (gateway.sonnet_hangs.answer, gateway.other_hangs.answer, gateway.tool.release,
                 gateway.embeddings.answer):
        hung.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("kinds", [["tool"], ["embeddings"], ["sonnet", "other"], ["sonnet", "tool", "embeddings"]],
                         ids="+".join)
async def test_a_healthy_providers_tenants_are_served_whatever_else_hangs(gateway, kinds):
    before = _refusals_counted()
    tasks = await _fill_with(gateway, kinds)
    ceiling = PLACES - newcomer_places(PLACES)
    may_hold = 3 * ceiling / (1 + 3 * len(kinds))
    arrived = {kind: CALLS[kind][1](gateway) for kind in kinds}
    assert all(may_hold - 1 <= held <= may_hold + 8 for held in arrived.values()), arrived
    refused = sum(sum(t.done() for t in tasks[kind]) for kind in kinds)
    assert _refusals_counted() - before == refused == PLACES * len(kinds) - sum(arrived.values())
    for kind in kinds:
        assert set(_refused(tasks[kind])) == {(503, "gateway_overloaded", "1")}
        assert {t.result().headers["x-inferroute-billed"] for t in tasks[kind] if t.done()} == {"no"}

    quiet = [await gateway.issue(f"quiet-{n}") for n in range(3)]
    wave = await asyncio.gather(*(gateway.chat(key, model=GPT[0]) for key in quiet for _ in range(4)))
    assert [r.status_code for r in wave] == [200] * 12
    _let_go(gateway)
    for kind in kinds:
        assert [r.status_code for r in await asyncio.gather(*tasks[kind])].count(200) == arrived[kind]
    assert app_in_flight().total == 0 and not app_in_flight()._at_backend


@pytest.mark.asyncio
async def test_a_refused_tool_call_did_not_run_and_a_refused_embedding_cost_nothing(gateway):
    tasks = await _fill_with(gateway, ["tool", "embeddings"])
    [first, *_] = [t.result() for t in tasks["tool"] if t.done()]
    assert "did not run" in first.json()["error"]["message"]
    assert "x-should-retry" not in first.headers  # unlike one that may have run, a client may repeat it by itself
    assert gateway.usage_rows == []
    _let_go(gateway)
    await asyncio.gather(*tasks["tool"], *tasks["embeddings"])
    assert len(gateway.usage_rows) == gateway.embeddings.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(4))
async def test_every_place_at_a_backend_comes_back_however_its_call_ends(gateway, seed):
    """Calls of every kind, plain and streamed, cancelled at any moment or not."""
    rng = random.Random(seed)
    keys = [await _key(gateway, f"t{n}") for n in range(4)]
    tasks = []
    for _ in range(80):
        kind = rng.choice([*CALLS, "healthy", "stream"])
        key = rng.choice(keys)
        call = (gateway.chat(key, model=rng.choice([GPT[0], SONNET[0]]), stream=True) if kind == "stream"
                else gateway.chat(key, model=GPT[0]) if kind == "healthy" else CALLS[kind][0](gateway, key))
        tasks.append(asyncio.create_task(call))
        for _ in range(rng.randrange(30)):
            await asyncio.sleep(0)
        if rng.random() < 0.4:
            rng.choice(tasks).cancel()
    _let_go(gateway)
    await asyncio.gather(*tasks, return_exceptions=True)
    await until(lambda: app_in_flight().total == 0)
    assert not app_in_flight()._at_backend


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [True, False], ids=["finished-for-the-bill", "cut-off"])
async def test_a_stream_cancelled_at_any_step_gives_its_place_back_and_is_billed(harness, monkeypatch, finish):
    """The test above failed once in 700 orders: a cancel between the provider's first event and the response dropped
    the stream. Its place at the provider was never free again, and nobody paid for it (QUAL-R6-BACKEND-SHARE).

    Cancelled as a server cancels at the very end of a stop, where the gateway still writes the reply: one that is no
    stream yet says that the call may be billed, once the provider has it.
    """
    monkeypatch.setattr(settings, "finish_after_client_leaves", finish)
    harness.keys_mode()
    adapter = harness.sonnet()
    key = await harness.issue("acme")
    assert (await harness.chat(key)).status_code == 200  # the app is up, its middlewares built
    tried, told = {False: 0, True: 0}, 0
    # Counted from its start, and from when the provider has it: with a real Redis no count of turns says when that is.
    for from_when_it_was_sent in (False, True):
        for turns in itertools.count():
            rows, sent = len(harness.usage_rows), len(adapter.requests)
            call = asyncio.create_task(harness.chat(key, stream=True))
            while from_when_it_was_sent and len(adapter.requests) == sent and not call.done():  # noqa: ASYNC110 - a list, with no event to wait on
                await asyncio.sleep(0)
            for _ in range(turns):
                await asyncio.sleep(0)
            if call.done() or (not from_when_it_was_sent and len(adapter.requests) > sent):
                assert (await call).status_code == 200
                await finishing_streams_done(timeout_s=5)
                break
            monkeypatch.setattr(app.state.open_calls, "ended", True)
            call.cancel()
            [answer] = await asyncio.gather(call, return_exceptions=True)
            monkeypatch.setattr(app.state.open_calls, "ended", False)
            if len(adapter.requests) > sent and getattr(answer, "status_code", 0) == 504:
                assert answer.headers["x-inferroute-billed"] != "no", turns
                told += 1
            await finishing_streams_done(timeout_s=5)
            assert app_in_flight().total == 0 and not app_in_flight()._at_backend, turns
            assert adapter.open_streams == 0, turns
            assert len(harness.usage_rows) - rows == len(adapter.requests) - sent, turns
            tried[from_when_it_was_sent] += 1
    assert told and min(tried.values()) > 3  # both sides of the moment it is sent were tried
