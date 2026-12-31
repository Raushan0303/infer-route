"""An embedding call is a provider attempt like a chat call's: booked when it gets no answer, and observed.

Two gaps. A call that timed out told its caller it may be billed and then
gave both holds back and wrote no row, so the bill of record had a hole and
a capped tenant could time out for free. And no embedding call reached the
attempt observer, so an embeddings endpoint that failed every call moved no
metric, wrote no line and left the access line without a provider.

Every test drives the real app and the real embeddings client, as
app/main.py wires them (ObservedEmbeddings), over a fake OpenAI.
"""
import asyncio

import httpx
import pytest

from app.adapters.errors import ProviderError
from app.auth.keys import Limits
from app.budget.ledger import to_nanos
from app.core.config import settings
from app.gateway import routes, usage_writer
from app.gateway.embeddings import ObservedEmbeddings, answered_embeddings
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.usage_outbox import UsageOutbox
from app.main import app
from app.rag.embeddings import EmbeddingCall, RAGEmbeddingService
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import DocumentIdTaken, VectorStore
from tests.gateway.app_harness import reply
from tests.gateway.test_budget_routes import Retrieval, month_ledger
from tests.gateway.test_call_deadline import CHAT, _call_and_leave
from tests.gateway.test_embedding_metering import _NoPostgres
from tests.gateway.test_see_failures import Counts, _access, _attempts, exported, log_lines  # noqa: F401 - fixtures

MODEL, USD_PER_TOKEN = "text-embedding-3-small", 0.02 / 1e6
TEXT = "where is it"  # 11 bytes: a bound of 11 tokens, at the budget's one byte a token
BOUND_TOKENS = len(TEXT)
ROUTES = {
    "/v1/embeddings": {"input": TEXT},
    "/v1/rag/query": {"query": TEXT},
    "/v1/rag/upsert": {"documents": [{"id": "d1", "content": TEXT}]},
}


def _answers(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"object": "list", "model": MODEL, "usage": {"prompt_tokens": 3},
                                     "data": [{"object": "embedding", "index": 0, "embedding": [0.1] * 8}]})


def _times_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def _fails(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": {"message": "overloaded", "type": "server_error"}})


def _embeddings_from(harness, server, store: VectorStore | None = None, *, base_url: str | None = None) -> None:
    """The app's embeddings, answered by `server`, or, with `base_url`, by the real server there."""
    client = ObservedEmbeddings(RAGEmbeddingService(base_url=base_url or "https://api.openai.test/v1", api_key="k",
                                                    transport=None if base_url else httpx.MockTransport(server)))
    store = store or VectorStore(database=_NoPostgres())
    harness.set_state(rag_embedding=client, rag_service=RAGService(store, HybridRetriever(store, client), redis=None))


async def _capped_key(harness) -> str:
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0, daily_tokens=1000))
    return await harness.issue("acme")


# ----------------------------------------------------------------------
# A call that got no answer is booked
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
async def test_an_embedding_call_that_timed_out_is_charged_its_bound_and_leaves_a_row(harness, path):
    _embeddings_from(harness, _times_out)
    quota = harness.quotas()
    key = await _capped_key(harness)
    r = await harness.request("POST", path, key=key, json=ROUTES[path])
    assert (r.status_code, r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == (504, "maybe", "false")
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["provider"], row["model"]) == ("attempt:unanswered", "openai", MODEL)
    assert (row["input_tokens"], row["cost_usd"], row["cost_status"]) == (0, None, "unknown")
    assert row["request_id"] == r.headers["x-request-id"]
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)
    assert (await quota.used(tenant_id_for_name("acme")))[0] == BOUND_TOKENS


@pytest.mark.asyncio
async def test_a_chats_retrieval_that_timed_out_is_booked_and_the_chat_stays_billed_no(harness):
    adapter = harness.sonnet(reply())
    _embeddings_from(harness, _times_out)
    key = await _capped_key(harness)
    r = await harness.chat(key, namespace="kb", max_tokens=5, messages=[{"role": "user", "content": TEXT}])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "no")  # no model call was made
    assert adapter.requests == []
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)


# ----------------------------------------------------------------------
# A call whose answer cannot be used is booked at what it cost
# ----------------------------------------------------------------------

class _Client:
    """An embeddings client that answers, and counts how often it was closed."""

    model, closed = MODEL, 0

    async def embed_with_usage(self, texts, **options):
        return [[0.1]] * len(texts), 3

    async def close(self):
        self.closed += 1


@pytest.mark.asyncio
async def test_a_search_is_told_of_the_embeddings_answered_inside_it_only():
    client = ObservedEmbeddings(_Client())
    await client.embed_with_usage(["before"])
    with answered_embeddings() as answered:
        await client.embed_with_usage(["inside"])
    await client.embed_with_usage(["after"])
    assert answered == [EmbeddingCall(3)]


@pytest.mark.asyncio
async def test_closing_the_observed_client_closes_the_one_that_has_the_connections():
    client = _Client()
    await ObservedEmbeddings(client).close()
    assert client.closed == 1


class _AnswersUnusably:
    """The embeddings client, when the provider ran the call and its answer is no use (app/rag/embeddings.py)."""

    model = MODEL

    def __init__(self, usage: InferRouteUsage):
        self._usage = usage

    async def embed_with_usage(self, texts, **options):
        raise ProviderError.unusable_reply("openai", "its reply held no usable vector", code="unusable_reply",
                                           billed=InferRouteResponse(model=MODEL, usage=self._usage, provider="openai"))


def _unusable_embeddings(harness, usage: InferRouteUsage) -> None:
    client, store = ObservedEmbeddings(_AnswersUnusably(usage)), VectorStore(database=_NoPostgres())
    harness.set_state(rag_embedding=client, rag_service=RAGService(store, HybridRetriever(store, client), redis=None))


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("usage, tokens, cost_status, counted, charged", [
    (InferRouteUsage(input_tokens=3, output_tokens=0), 3, "priced", 3, to_nanos(3 * USD_PER_TOKEN)),
    (InferRouteUsage.not_reported(), 0, "unknown", BOUND_TOKENS, to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True)),
], ids=["it said what it billed", "it did not"])
async def test_an_embedding_answer_nobody_can_use_is_billed_yes_and_leaves_a_row(
        harness, path, usage, tokens, cost_status, counted, charged):
    _unusable_embeddings(harness, usage)
    quota = harness.quotas()
    r = await harness.request("POST", path, key=await _capped_key(harness), json=ROUTES[path])
    assert (r.status_code, r.json()["error"]["code"]) == (502, "unusable_reply")
    assert (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("yes", "false")
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["model"]) == ("attempt:unusable", MODEL)
    assert (row["input_tokens"], row["cost_status"]) == (tokens, cost_status)
    assert await month_ledger(harness) == (charged, 0)
    assert (await quota.used(tenant_id_for_name("acme")))[0] == counted


@pytest.mark.asyncio
async def test_a_chats_retrieval_with_an_unusable_answer_is_booked_and_the_chat_stays_billed_no(harness):
    adapter = harness.sonnet(reply())
    _unusable_embeddings(harness, InferRouteUsage(input_tokens=3, output_tokens=0))
    key = await _capped_key(harness)
    r = await harness.chat(key, namespace="kb", max_tokens=5, messages=[{"role": "user", "content": TEXT}])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "no")  # no model call was made
    assert adapter.requests == []
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unusable"]
    assert await month_ledger(harness) == (to_nanos(3 * USD_PER_TOKEN), 0)


class _StoreDown(VectorStore):
    """The search fails, or hangs, after the query was embedded."""

    def __init__(self, hangs: bool = False):
        super().__init__(database=_NoPostgres())
        self._hangs = hangs
        self.searching = asyncio.Event()

    async def query_dense(self, *args, **kwargs):
        self.searching.set()
        if self._hangs:
            await asyncio.Event().wait()
        raise RuntimeError("the store is down")


@pytest.mark.asyncio
async def test_a_query_whose_store_failed_after_its_embedding_was_billed_pays_for_it(harness):
    """It said "no", gave the hold back and left no row, though the provider had answered and billed."""
    _embeddings_from(harness, _answers, _StoreDown())
    quota = harness.quotas()
    key = await _capped_key(harness)
    r = await harness.request("POST", "/v1/rag/query", key=key, json=ROUTES["/v1/rag/query"])
    assert (r.status_code, r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == (500, "yes", "false")
    await _assert_the_embedding_is_booked(harness, quota)


@pytest.mark.asyncio
async def test_an_upsert_whose_store_failed_says_its_embeddings_were_billed(harness, monkeypatch):
    _embeddings_from(harness, _answers)

    async def is_down(*args, **limit):
        raise DocumentIdTaken("d1")

    monkeypatch.setattr(app.state.rag_service, "upsert", is_down)
    harness.open_mode()
    r = await harness.request("POST", "/v1/rag/upsert", json=ROUTES["/v1/rag/upsert"])
    assert (r.status_code, r.json()["error"]["code"], r.headers["x-inferroute-billed"]) == (
        503, "rag_store_migrating", "yes")
    assert [row["routing_decision"] for row in harness.usage_rows] == ["rag:upsert"]


@pytest.mark.asyncio
async def test_a_chat_whose_retrieval_failed_after_its_embedding_was_billed_pays_for_it(harness):
    adapter = harness.sonnet(reply())
    _embeddings_from(harness, _answers, _StoreDown())
    quota = harness.quotas()
    key = await _capped_key(harness)
    r = await harness.chat(key, namespace="kb", max_tokens=5, messages=[{"role": "user", "content": TEXT}])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (500, "no")  # no model call was made
    assert adapter.requests == []
    await _assert_the_embedding_is_booked(harness, quota)


async def _assert_the_embedding_is_booked(harness, quota) -> None:
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["input_tokens"], row["cost_status"]) == ("rag:query", 3, "priced")
    assert await month_ledger(harness) == (to_nanos(3 * USD_PER_TOKEN), 0)
    assert (await quota.used(tenant_id_for_name("acme")))[0] == 3


@pytest.mark.asyncio
async def test_a_chat_cut_off_in_the_store_after_its_embedding_was_billed_pays_for_it(harness):
    """Its deadline, a client that left, a shutdown: all of them cancel the call."""
    harness.sonnet(reply())
    store = _StoreDown(hangs=True)
    _embeddings_from(harness, _answers, store)
    key = await _capped_key(harness)
    call = asyncio.create_task(harness.chat(key, namespace="kb", max_tokens=5,
                                            messages=[{"role": "user", "content": TEXT}]))
    await store.searching.wait()
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
async def test_a_chats_deadline_covers_its_retrieval(harness, stream):
    """A streamed chat retrieved before its deadline began, and waited as long as the store hung."""
    adapter = harness.sonnet(reply())
    _embeddings_from(harness, _answers, _StoreDown(hangs=True))
    key = await _capped_key(harness)
    async with asyncio.timeout(20):  # far past the deadline: reached only when nothing bounds the store
        r = await harness.chat(key, namespace="kb", max_tokens=5, stream=stream, headers={"X-Request-Timeout": "0.3"},
                               messages=[{"role": "user", "content": TEXT}])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (504, "no")
    assert r.json()["error"]["code"] == "request_deadline_exceeded"
    assert "only the search of its namespace (one embedding) was billed" in r.json()["error"]["message"]
    assert adapter.requests == []
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
async def test_a_client_that_leaves_during_the_retrieval_cancels_its_chat(harness, stream):
    adapter = harness.sonnet(reply())
    store = _StoreDown(hangs=True)
    _embeddings_from(harness, _answers, store)
    key = await _capped_key(harness)
    leave = asyncio.Event()
    call = asyncio.create_task(_call_and_leave(key, CHAT | {"namespace": "kb", "stream": stream}, leave))
    await store.searching.wait()
    leave.set()
    sent = await call
    assert sent[0]["status"] == 499 and adapter.requests == []
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]  # the embedding's


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
async def test_an_embedding_call_its_provider_refused_is_free(harness, path):
    _embeddings_from(harness, _fails)
    quota = harness.quotas()
    key = await _capped_key(harness)
    r = await harness.request("POST", path, key=key, json=ROUTES[path])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "no")
    assert harness.usage_rows == [] and await month_ledger(harness) == (0, 0)
    assert (await quota.used(tenant_id_for_name("acme")))[0] == 0


@pytest.mark.asyncio
async def test_an_upsert_cut_off_by_its_deadline_while_embedding_says_maybe_and_is_booked(harness, monkeypatch):
    async def never(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(settings, "tenant_write_deadline_s", 1.0)  # time to reach the embedding, on a busy machine too
    _embeddings_from(harness, never)
    key = await _capped_key(harness)
    r = await harness.request("POST", "/v1/rag/upsert", key=key, json=ROUTES["/v1/rag/upsert"])
    assert (r.status_code, r.json()["error"]["code"]) == (504, "write_deadline_exceeded")
    assert (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("maybe", "false")
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [_times_out, _fails, _answers],
                         ids=["unanswered", "refused", "answered"])
async def test_an_embedding_calls_attempt_line_ends_with_the_call(harness, monkeypatch, tmp_path, server):
    """Its row, or nothing to bill: either way a crash after it must not bill it once more."""
    outbox = UsageOutbox(tmp_path / "outbox.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    seen: list[str] = []
    monkeypatch.setattr(routes, "_log_usage", _ends_its_attempt(outbox, seen))
    _embeddings_from(harness, server)
    harness.open_mode()
    await harness.request("POST", "/v1/embeddings", json={"input": TEXT})
    assert not outbox.attempts._open
    assert len(seen) == (0 if server is _fails else 1)


@pytest.mark.asyncio
async def test_a_query_its_cache_answered_leaves_no_line_and_holds_no_tokens(harness, monkeypatch, tmp_path):
    """No call was made: a line left open would be billed after a crash, and a hold kept until it ran out."""
    outbox = UsageOutbox(tmp_path / "outbox.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    key = await _capped_key(harness)
    quota = harness.quotas()
    harness.set_state(rag_service=Retrieval(10))
    r = await harness.request("POST", "/v1/rag/query", key=key, json=ROUTES["/v1/rag/query"])
    assert r.status_code == 200 and harness.usage_rows == []
    assert not outbox.attempts._open
    assert await quota.used(tenant_id_for_name("acme")) == (0, 0)


def _ends_its_attempt(outbox: UsageOutbox, seen: list):
    async def log_usage(*args, row_id=None, **fields) -> None:
        assert outbox.attempts.is_open(row_id)  # the row carries the attempt line's id
        seen.append(row_id)
        outbox.attempts.end(row_id)

    return log_usage


# ----------------------------------------------------------------------
# Every call is observed
# ----------------------------------------------------------------------

def _outcome(outcome: str) -> tuple[str, dict]:
    return ("inferroute_provider_attempts_total", {"provider": "openai", "model_family": MODEL, "outcome": outcome})


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("server,outcome", [(_answers, "success"), (_fails, "provider_error"),
                                            (_times_out, "unanswered")])
async def test_an_embedding_call_is_counted_and_logged_and_names_its_provider(harness, log_lines, path,  # noqa: F811
                                                                              server, outcome):
    _embeddings_from(harness, server)
    harness.open_mode()
    counts = Counts(_outcome(outcome), ("inferroute_provider_attempt_duration_seconds_count",
                                        {"provider": "openai", "outcome": outcome}))
    r = await harness.request("POST", path, json=ROUTES[path])
    assert counts.moved() == [1.0, 1.0]
    lines = log_lines()
    access = _access(lines)
    assert (access["provider"], access["model"], access["status"]) == ("openai", MODEL, r.status_code)
    if outcome == "success":
        assert _attempts(lines) == []
        assert (access["cost_usd"], access["cost_status"]) == (pytest.approx(3 * USD_PER_TOKEN), "priced")
    else:
        [line] = _attempts(lines)
        assert (line["provider"], line["model"], line["outcome"]) == ("openai", MODEL, outcome)
        assert access.get("cost_usd") is None
        assert access.get("cost_status") == ("unknown" if outcome == "unanswered" else None)


@pytest.mark.asyncio
async def test_an_embedding_call_has_its_own_span_with_what_it_used(harness, exported):  # noqa: F811
    _embeddings_from(harness, _answers)
    harness.open_mode()
    await harness.request("POST", "/v1/embeddings", json=ROUTES["/v1/embeddings"])
    [call] = [span for span in exported.get_finished_spans() if span.attributes.get("gen_ai.request.model") == MODEL
              and span.kind.name == "CLIENT"]
    assert (call.name, call.attributes["gen_ai.operation.name"]) == (f"embeddings {MODEL}", "embeddings")
    assert call.attributes["gen_ai.provider.name"] == "openai"
    used = {kind: call.attributes[f"gen_ai.usage.{kind}_tokens"] for kind in ("input", "output")}
    assert used == {"input": 3, "output": 0}
    [request] = [span for span in exported.get_finished_spans() if span.kind.name == "SERVER"]
    assert call.parent.span_id == request.context.span_id


@pytest.mark.asyncio
async def test_a_chat_after_its_retrieval_still_names_the_model_that_answered(harness, log_lines):  # noqa: F811
    harness.sonnet(reply())
    _embeddings_from(harness, _answers)
    harness.open_mode()
    await harness.chat(namespace="kb", messages=[{"role": "user", "content": TEXT}])
    access = _access(log_lines())
    assert (access["provider"], access["model"]) == ("anthropic", "claude-sonnet-5-5")


@pytest.mark.asyncio
async def test_a_failed_chats_access_line_adds_up_its_retrieval_and_its_billed_attempt(harness, log_lines):  # noqa: F811
    def without_usage(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"object": "embedding", "index": 0, "embedding": [0.1] * 8}]})

    unusable = ProviderError.unusable_reply("anthropic", "broke the schema", code="schema_validation_failed",
                                            billed=reply())
    harness.sonnet(unusable)
    _embeddings_from(harness, without_usage)
    harness.open_mode()
    r = await harness.chat(namespace="kb", messages=[{"role": "user", "content": TEXT}])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "yes")
    access = _access(log_lines())
    assert access["cost_usd"] == pytest.approx(sum(row["cost_usd"] for row in harness.usage_rows))
    assert access["cost_status"] == "estimated"  # the retrieval's part is a bound: the sum is no exact price
