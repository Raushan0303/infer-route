"""A backend that answers is held to a share of all the places; one that looks hung, to a share of what the others leave.

The second rule stood alone (SHARE-N3): at most three times as many calls as
places are free. It needs no one to say who hangs, and so it refused calls to
healthy backends too: of two providers with 230 calls each, one in six got a
503 while 52 places stood empty. The clock of these tests is moved by hand.
"""
import asyncio
import heapq
import itertools
from collections import Counter
from collections.abc import Callable

import httpx
import pytest
from mcp import Client

from app.adapters.errors import ProviderError, ProviderUnreachable
from app.core.config import settings
from app.gateway.embeddings import ObservedEmbeddings
from app.mcp.connection import HTTPFailure
from app.rag.embeddings import RAGEmbeddingService
from app.resilience.in_flight import SILENT_FOR_S, InFlight, newcomer_places
from tests.gateway.app_harness import SONNET, FakeAdapter, reply, stream_events, until
from tests.gateway.test_backend_share import _fill
from tests.gateway.test_fair_share import app_in_flight
from tests.gateway.test_provider_share import GPT, Hangs
from tests.gateway.test_vectors_held import SlowEmbeddings
from tests.mcp.test_fair_tools import OK, Dropping, Tool, gateway_of

CEILING = 512 - newcomer_places(512)
HANGS = None


class Simulated:
    """Backends, and callers who each send their next call when the last is answered, or 1 s after a refusal."""

    def __init__(self, **takes: float | None):
        self.now = 0.0
        self.takes = takes  # how long each backend takes to answer; it can change, and HANGS is never
        self.counts = InFlight(clock=lambda: self.now)
        self.refused: Counter[str] = Counter()  # calls the rule held back
        self.no_place: Counter[str] = Counter()  # calls that found every place taken
        self.most = 0
        self._events: list[tuple[float, int, Callable[[], None]]] = []
        self._order = itertools.count()

    def at(self, when: float, do: Callable[[], None]) -> None:
        heapq.heappush(self._events, (when, next(self._order), do))

    def run(self, until_s: float) -> None:
        while self._events and self._events[0][0] <= until_s:
            self.now, _, do = heapq.heappop(self._events)
            do()
        self.now = until_s

    def held(self, backend: str) -> int:
        return self.counts._at_backend[backend]

    def call(self, backend: str, then: Callable[[], None] = lambda: None, *, alone: bool = False) -> None:
        full = self.counts._at_backend.total() >= CEILING
        if full or self.counts.backend_full(backend, CEILING, alone=alone):
            (self.no_place if full else self.refused)[backend] += 1
            self.at(self.now + 1, then)
            return
        leave, takes = self.counts.enter_backend(backend), self.takes[backend]
        self.most = max(self.most, self.counts._at_backend.total())

        def answer() -> None:
            if self.takes[backend] is HANGS:  # it began to, with this call out
                return
            self.counts.backend_answered(backend)
            leave()
            then()

        if takes is not HANGS:
            self.at(self.now + takes, answer)

    def callers(self, backend: str, count: int, *, since: float = 0.0, over_s: float = 1.0, alone: bool = False) -> None:
        def send() -> None:
            self.call(backend, send, alone=alone)

        for n in range(count):
            self.at(since + n * over_s / count, send)

    def arrivals(self, backend: str, per_s: int, *, since: float, until_s: float) -> None:
        """Calls that come whether or not the ones before were answered."""
        for n in range(int((until_s - since) * per_s)):
            self.at(since + n / per_s, lambda: self.call(backend))


HEALTHY = {
    "one provider": dict(a=440),
    "one provider, and one caller of the embeddings": dict(a=440, embeddings=1),
    "two providers": dict(a=230, b=230),
    "a large one and a small one": dict(a=340, b=100),
    "a provider and the embeddings": dict(a=350, embeddings=60),
    "three": dict(a=140, b=140, embeddings=140),
}


@pytest.mark.parametrize("load", HEALTHY.values(), ids=HEALTHY)
@pytest.mark.parametrize("takes", [0.3, 2, 30])
def test_healthy_backends_are_refused_nothing_once_they_have_answered(load, takes):
    """From nothing at all, only the calls before a backend's first answer can be: it could as well be hung."""
    run = Simulated(**dict.fromkeys(load, takes))
    for backend, count in load.items():
        run.callers(backend, count, alone=backend == "a" and "b" not in load)
    run.run(takes + 1)
    cold = run.refused.total()
    assert cold == 0 if len(load) in (1, 3) else cold < 100 * (takes + 1)
    run.run(takes + 1 + 5 * max(takes, 1))
    assert run.refused.total() == cold and not run.no_place


@pytest.mark.parametrize("load", HEALTHY.values(), ids=HEALTHY)
def test_load_that_grows_on_backends_that_answer_is_refused_nothing_at_all(load):
    run = Simulated(**dict.fromkeys(load, 2))
    for backend, count in load.items():
        few = min(count, 20)
        run.callers(backend, few, over_s=2, alone=backend == "a" and "b" not in load)
        if count > few:
            run.callers(backend, count - few, since=4, over_s=3, alone=backend == "a" and "b" not in load)
    run.run(30)
    assert not run.refused and not run.no_place


def test_a_burst_whose_first_replies_take_ten_seconds():
    alone = Simulated(a=10, b=1)
    alone.callers("a", 340)
    alone.callers("b", 20)
    alone.run(60)
    assert not alone.refused and not alone.no_place  # one slow provider has its three quarters all along

    after_an_answer = Simulated(a=10, b=10)  # two, which answered something as the burst came
    for backend in "ab":
        after_an_answer.callers(backend, 20, over_s=10)
        after_an_answer.callers(backend, 210, since=20.1, over_s=0.8)
    after_an_answer.run(60)
    assert not after_an_answer.refused

    cold = Simulated(a=10, b=10)
    cold.callers("a", 230)
    cold.callers("b", 230)
    cold.run(9.9)
    assert (cold.held("a"), cold.held("b")) == (206, 206) and cold.refused  # as two hung ones: nobody can tell yet
    cold.run(11)
    refused = cold.refused.total()
    cold.run(60)
    assert cold.refused.total() == refused and cold.held("a") == cold.held("b") == 230


def test_a_backend_that_hangs_half_its_calls_keeps_to_its_share():
    run = Simulated(half=0.5, healthy=2)
    run.callers("healthy", 100)
    run.arrivals("half", 25, since=2, until_s=60)

    def hangs() -> None:  # its caller sends no more
        if not run.counts.backend_full("half", CEILING, alone=False):
            run.counts.enter_backend("half")
    for n in range(25 * 58):
        run.at(2 + n / 25, hangs)
    run.run(60)
    assert 340 < run.held("half") <= 0.75 * CEILING
    assert not run.refused["healthy"] and not run.no_place


def test_backends_that_hang_one_after_the_other_leave_places():
    run = Simulated(a=1, b=1, c=1, healthy=1)
    for backend in "abc":
        run.arrivals(backend, 30, since=0, until_s=100)
    run.callers("healthy", 10)
    held = []
    for backend, when in (("a", 10), ("b", 40), ("c", 70)):
        run.at(when, lambda backend=backend: run.takes.update({backend: HANGS}))
        run.run(when + 29)
        held.append(run.held(backend))
    assert held[0] > 300 and 60 < held[1] < 130 and 20 < held[2] < 70
    assert not run.no_place and not run.refused["healthy"]


def test_two_that_stop_answering_together_do_not_take_every_place():
    """In the first seconds neither looks hung. Both answered a moment ago, and each may have 360 until then."""
    run = Simulated(a=1, b=1, healthy=1)
    for backend in "ab":
        run.arrivals(backend, 100, since=0, until_s=60)
    run.callers("healthy", 20)
    run.at(10, lambda: run.takes.update(a=HANGS, b=HANGS))
    run.run(10 + SILENT_FOR_S)
    assert run.held("a") + run.held("b") <= 2 * (100 + 100 * SILENT_FOR_S)  # what was out, and what came since
    run.run(60)
    assert not run.no_place and not run.refused["healthy"]
    assert 190 <= run.held("a") <= 206 and 190 <= run.held("b") <= 206


def test_a_backend_that_answers_again_has_its_share_again():
    counts = InFlight(clock=lambda: 1000.0)
    assert _fill(counts, ["a", "b"], CEILING) == [206, 206]
    assert counts.backend_full("a", CEILING, alone=False)
    counts.backend_answered("a")
    assert not counts.backend_full("a", CEILING, alone=False) and counts.backend_full("b", CEILING, alone=False)
    for _ in range(360 - 206):
        assert not counts.backend_full("a", CEILING, alone=False)
        counts.enter_backend("a")
        counts.backend_answered("a")
    assert counts.backend_full("a", CEILING, alone=False)


def test_slow_streams_are_no_hang():
    """300 replies that take minutes: each part of one is an answer, and calls that ended long ago say nothing."""
    counts = InFlight(clock=lambda: now)
    now = 0.0
    for _ in range(300):
        counts.enter_backend("a")
        counts.backend_answered("a")
    now = 60.0  # nothing for a minute, and nothing new
    assert not counts.looks_hung("a", CEILING)
    for _ in range(100):
        counts.enter_backend("b")
    assert counts.looks_hung("b", CEILING) and not counts.backend_full("b", CEILING, alone=False)
    assert counts.backend_full("b", CEILING - 50, alone=False)  # of what a's calls leave: it never said a word
    now = 61.0
    for _ in range(29):
        counts.enter_backend("a")
    assert not counts.looks_hung("a", CEILING)
    counts.enter_backend("a")
    assert counts.looks_hung("a", CEILING)
    counts.backend_answered("a")  # the next part of one of the 300
    assert not counts.looks_hung("a", CEILING)


def test_a_slow_tool_with_a_few_calls_takes_nothing_from_the_others():
    run = Simulated(a=1, tool=HANGS)
    for _ in range(29):
        run.call("tool")
    run.callers("a", 20)
    run.callers("a", 335, since=4, over_s=3)
    run.run(20)
    assert not run.refused and run.held("a") == 355  # by three times what is free, 338


@pytest.mark.parametrize("slow", [28, 32, 100])
def test_a_burst_of_slow_calls_to_an_idle_backend_takes_nothing_from_a_busy_one(slow):
    """At its 30th call the tool looked hung, as it had never answered, and a lone provider with 420 calls out had
    337 places from then on, not all of them. On a gateway 1,202 of 1,735 chat calls were refused so."""
    lone = Simulated(chat=2, tool=15)
    lone.callers("chat", CEILING - slow, over_s=10, alone=True)
    for _ in range(slow):
        lone.at(20, lambda: lone.call("tool"))
    lone.run(60)
    assert not lone.refused["chat"] and not lone.no_place and lone.held("chat") == CEILING - slow


def test_batches_of_long_calls_take_nothing_from_another_provider():
    """230 callers of one, and every 90 s a batch of 200 calls of 45 s to the other: one in twenty was refused."""
    run = Simulated(busy=2, batches=45)
    run.callers("busy", 230, over_s=10)
    for start in (30, 120, 210):
        for n in range(200):
            run.at(start + n / 100, lambda: run.call("batches"))
    run.run(300)
    assert not run.refused["busy"] and not run.no_place


def test_when_a_backend_looks_hung_to_the_call_and_to_the_moment():
    counts = InFlight(clock=lambda: now)
    now = 100.0
    counts.enter_backend("a")
    counts.backend_answered("a")
    for _ in range(29):
        counts.enter_backend("a")
    now += 1000
    assert not counts.looks_hung("a", 480) and counts.looks_hung("a", 464)
    counts.enter_backend("a")
    assert counts.looks_hung("a", 480)
    counts.backend_answered("a")
    for _ in range(100):
        counts.enter_backend("a")
    now += SILENT_FOR_S - 0.01
    assert not counts.looks_hung("a", 480)
    now += 0.01
    assert counts.looks_hung("a", 480)


def test_nothing_is_kept_of_a_backend_without_calls():
    """And it starts anew: an answer of long ago, or one that comes when its call has left, exempts nobody."""
    counts = InFlight()
    leave = counts.enter_backend("a")
    counts.backend_answered("a")
    leave()
    counts.backend_answered("a")
    assert not counts._at_backend and not counts._since_answer and not counts._answered_at
    for _ in range(30):
        counts.enter_backend("a")
    assert counts.looks_hung("a", CEILING)


# What is an answer, by the gateway itself.

@pytest.fixture
def gateway(harness, monkeypatch):
    harness.keys_mode()
    monkeypatch.setattr(settings, "gateway_max_in_flight", 160)
    return harness


async def _answers_heard(monkeypatch, harness) -> list[str]:
    await harness.request("GET", "/health")  # the app's layers are made by its first request
    heard: list[str] = []
    monkeypatch.setattr(app_in_flight(), "backend_answered", heard.append)
    return heard


@pytest.mark.asyncio
async def test_two_healthy_providers_are_refused_nothing_when_neither_leaves_much_free(gateway):
    """70 calls out at each of 150 places: by three times what is free, each got 64."""
    slow = {"anthropic": Hangs(), "openai": Hangs()}
    gateway.providers(anthropic=(*SONNET, slow["anthropic"]), openai=(*GPT, slow["openai"]))
    keys = [await gateway.issue(f"t{n}") for n in range(7)]
    tasks = [asyncio.create_task(gateway.chat(keys[0], model=model)) for model in (SONNET[0], GPT[0])]
    await until(lambda: all(adapter.calls == 1 for adapter in slow.values()))
    app_in_flight()._clock = lambda: 1000.0
    for backend in ("chat:anthropic", "chat:openai"):
        app_in_flight().backend_answered(backend)
    try:
        for n in range(1, 70):
            tasks += [asyncio.create_task(gateway.chat(keys[n % 7], model=model)) for model in (SONNET[0], GPT[0])]
        await until(lambda: sum(a.calls for a in slow.values()) + sum(t.done() for t in tasks) == 140)
        assert [adapter.calls for adapter in slow.values()] == [70, 70]
    finally:
        app_in_flight()._clock = InFlight()._clock
        for adapter in slow.values():
            adapter.answer.set()
    assert {r.status_code for r in await asyncio.gather(*tasks)} == {200}


OWN_ERROR = ProviderError.from_status("anthropic", 500, "boom")
UNUSABLE = ProviderError.unusable_reply("anthropic", "broke the schema", code="unusable_reply")
SILENT = {
    "never reached": ProviderUnreachable("anthropic"),
    "read timeout": ProviderError.no_answer("anthropic", "timed out", model="m"),
    "dropped": ProviderError.unavailable("anthropic", "the connection dropped"),
    "held back": ProviderError.pool_full("anthropic"),
    "cannot take it": ProviderError.unsupported("anthropic", "no such field"),
    "a fault of ours": RuntimeError("a bug"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ends, answers", [
    (reply(), 1), (OWN_ERROR, 1), (UNUSABLE, 1), *((error, 0) for error in SILENT.values()),
], ids=["a reply", "its own error", "an unusable reply", *SILENT])
async def test_what_counts_as_a_chat_providers_answer(gateway, monkeypatch, ends, answers, stream):
    gateway.providers(anthropic=(*SONNET, FakeAdapter(ends)))
    key = await gateway.issue("acme")
    heard = await _answers_heard(monkeypatch, gateway)
    await gateway.chat(key, stream=stream)
    parts = len(stream_events(ends)) if stream and ends is not OWN_ERROR and answers and ends is not UNUSABLE else answers
    assert heard == ["chat:anthropic"] * parts


@pytest.mark.asyncio
@pytest.mark.parametrize("breaks_with, more", [(OWN_ERROR, 1), (SILENT["dropped"], 0)])
async def test_each_part_of_a_stream_is_an_answer_and_so_is_the_error_that_ends_it(gateway, monkeypatch, breaks_with, more):
    start, *parts = stream_events(reply("two parts"))[:3]
    gateway.providers(anthropic=(*SONNET, FakeAdapter([start, *parts, breaks_with])))
    key = await gateway.issue("acme")
    heard = await _answers_heard(monkeypatch, gateway)
    await gateway.chat(key, stream=True)
    assert len(heard) == 1 + len(parts) + more


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("end", ["the caller hangs up", "the deadline passes"])
async def test_a_call_that_is_given_up_is_no_answer(gateway, monkeypatch, end, stream):
    hangs = Hangs()
    gateway.providers(anthropic=(*SONNET, hangs))
    key = await gateway.issue("acme")
    heard = await _answers_heard(monkeypatch, gateway)
    if end == "the deadline passes":
        monkeypatch.setattr(settings, "request_deadline_s", 0.05)
        await gateway.chat(key, stream=stream)
    else:
        call = asyncio.create_task(gateway.chat(key, stream=stream))
        await until(lambda: hangs.calls == 1)
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
    await until(lambda: not app_in_flight()._at_backend)
    assert hangs.calls == 1 and heard == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, answers", [
    (httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5]}], "usage": {"prompt_tokens": 1}}), 1),
    (httpx.Response(500, json={"error": {"message": "boom"}}), 1),
    (httpx.Response(200, json={"data": [], "usage": {"prompt_tokens": 1}}), 1),  # nothing to use in it
    (httpx.ReadTimeout("slow"), 0), (httpx.ConnectError("down"), 0),
], ids=["vectors", "its own error", "an unusable reply", "read timeout", "never reached"])
async def test_what_counts_as_the_embeddings_apis_answer(gateway, monkeypatch, answer, answers):
    def serve(_request):
        if isinstance(answer, Exception):
            raise answer
        return answer
    gateway.set_state(rag_embedding=ObservedEmbeddings(RAGEmbeddingService(
        api_key="k", transport=httpx.MockTransport(serve))))
    key = await gateway.issue("acme")
    heard = await _answers_heard(monkeypatch, gateway)
    await gateway.request("POST", "/v1/embeddings", key=key, json={"input": "a"})
    assert heard == ["embeddings"] * answers


@pytest.mark.asyncio
async def test_an_embeddings_call_that_is_given_up_is_no_answer(gateway, monkeypatch):
    slow = SlowEmbeddings()
    gateway.set_state(rag_embedding=ObservedEmbeddings(RAGEmbeddingService(
        api_key="k", transport=httpx.MockTransport(slow))))
    key = await gateway.issue("acme")
    heard = await _answers_heard(monkeypatch, gateway)
    call = asyncio.create_task(gateway.request("POST", "/v1/embeddings", key=key, json={"input": "a"}))
    await until(lambda: slow.calls == 1)
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    assert heard == []


@pytest.mark.asyncio
@pytest.mark.parametrize("do, answers", [("ok", 1), ("refuse", 1), ("drop", 0), ("503", 1), ("unreachable", 0)])
async def test_what_counts_as_a_tool_servers_answer(monkeypatch, do, answers):
    heard: list[str] = []
    monkeypatch.setattr("app.mcp.gateway.backend_answered", heard.append)
    failures = {"503": HTTPFailure(503, of_the_arguments=False), "unreachable": ConnectionError("refused")}
    client = Dropping if do == "drop" else Client
    tools = gateway_of(r1=lambda: failures.get(do) or client(Tool().server))
    try:
        await tools.invoke("search", {"do": "ok" if do == "drop" else do})
    except Exception:  # how it ends for the caller is another test's
        assert do != "ok"
    assert heard == ["tool:r1"] * answers


@pytest.mark.asyncio
async def test_a_replica_that_is_found_full_keeps_its_trial(monkeypatch):
    """Its trial was over with no call made, and the next came after twice the wait."""
    now, full, down = 1000.0, [], [ConnectionError("refused")]
    monkeypatch.setattr("app.mcp.registry.time", type("Clock", (), {"monotonic": staticmethod(lambda: now)}))
    monkeypatch.setattr("app.mcp.gateway.backend_full", lambda backend: backend in full)
    back, other = Tool(), Tool()
    tools = gateway_of(r1=lambda: down.pop() if down else Client(back.server), r2=lambda: Client(other.server))
    assert await tools.invoke("search", {}) == OK  # r1 failed, and has to wait
    r1 = tools._registry._replicas["search"]["r1"]
    now += settings.mcp_circuit_breaker_cooldown
    full.append("tool:r1")
    for _ in range(5):
        assert await tools.invoke("search", {}) == OK
    assert back.runs == 0 and r1.trial_wait_s == settings.mcp_circuit_breaker_cooldown
    full.clear()
    assert await tools.invoke("search", {}) == OK
    assert back.runs == 1 and r1.healthy


@pytest.mark.asyncio
async def test_a_replica_that_stays_full_does_not_keep_another_from_its_trial(monkeypatch):
    """Due at once for the next call, and first of its tool, it was found full again each time; the other, repaired
    long ago, was never tried."""
    now, down = 1000.0, {"r1", "r2"}
    monkeypatch.setattr("app.mcp.registry.time", type("Clock", (), {"monotonic": staticmethod(lambda: now)}))
    monkeypatch.setattr("app.mcp.gateway.backend_full", lambda backend: backend == "tool:r1" and "r1" not in down)
    servers = {name: Tool() for name in ("r1", "r2", "r3")}
    tools = gateway_of(**{name: lambda name=name: ConnectionError("refused") if name in down
                          else Client(servers[name].server) for name in servers})
    assert await tools.invoke("search", {}) == OK
    down.clear()  # both are repaired, and the server of the first is full of another tool's calls
    for _ in range(3):  # however far apart the calls are
        now += 60
        assert await tools.invoke("search", {}) == OK
    replicas = tools._registry._replicas["search"]
    assert replicas["r2"].healthy and servers["r2"].runs and not replicas["r1"].healthy
