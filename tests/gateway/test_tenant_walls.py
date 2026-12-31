"""Tenant walls on stores that really keep data: what tenant A stores, tenant B never gets.

Each wall is written as tenant A and read as tenant B, on a store that keeps
what it is given: fakeredis always, and a real Redis as well when
INFERROUTE_TEST_REDIS_URL names one (that case is skipped otherwise). A
scripted mock that answers "miss" whatever the key, as the two tests these
replace did, passes even when every tenant shares one key. Each wall also has
its control, the same read as tenant A, which is served: so B's miss means the
wall held, not that the store was empty.

GET /v1/usage and the feedback stats are checked through the app on a real
Postgres holding two tenants' rows (INFERROUTE_TEST_POSTGRES_DSN,
tests/postgres_server.py).
"""
import asyncio
import os
import uuid

import asyncpg
import fakeredis
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.cache.semantic_cache import SemanticCache
from app.evals import feedback
from app.evals.feedback import FeedbackStore
from app.gateway import usage, usage_writer
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.usage_row import UsageRow
from app.rag.embeddings import EmbeddingCall
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import Document, VectorStore
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.postgres_server import migrated
from tests.rag.fake_postgres import NoRagTable

REAL_REDIS_URL = "INFERROUTE_TEST_REDIS_URL"


@pytest_asyncio.fixture(params=["fakeredis", "real-redis"])
async def redis(request):
    """A Redis that keeps what it is given: fakeredis, or the real server INFERROUTE_TEST_REDIS_URL names."""
    if request.param == "fakeredis":
        client = fakeredis.FakeAsyncRedis(decode_responses=True)
    else:
        url = os.environ.get(REAL_REDIS_URL)
        if not url:
            pytest.skip(f"{REAL_REDIS_URL} is not set: no Redis server to test against")
        client = aioredis.from_url(url, decode_responses=True)
        try:
            await client.ping()
        except Exception:
            await client.aclose()
            pytest.skip(f"the Redis that {REAL_REDIS_URL} names is not reachable")
    yield client
    await client.aclose()


@pytest_asyncio.fixture
async def run(redis):
    """A name unique to this test, in its tenants and prompts; its keys are deleted afterwards.

    Every key the stores write names its tenant, so a real Redis shared with
    other runs is left as it was found.
    """
    run = uuid.uuid4().hex[:12]
    yield run
    async for key in redis.scan_iter(match=f"*{run}*"):
        await redis.delete(key)


def _tenants(run: str) -> tuple[str, str]:
    return f"t_a_{run}", f"t_b_{run}"


def _request(run: str) -> InferRouteRequest:
    # The run in the prompt: no two runs share a cache key, even one that leaves the tenant out.
    return InferRouteRequest(model="m", messages=[InferRouteMessage(role="user",
                                                                    content=f"What is our refund policy? {run}")])


def _reply(text: str) -> InferRouteResponse:
    return InferRouteResponse(content=text, model="m", provider="p",
                              usage=InferRouteUsage(input_tokens=1, output_tokens=1))


class SameTextSameVector:
    """A deterministic embedder: equal texts embed equally, so a lookup by the same prompt is a hit."""

    async def embed(self, text: str) -> list[float]:
        return [float(ord(c)) for c in text[:16].ljust(16)]

    async def embed_with_usage(self, texts: list[str]) -> tuple[list[list[float]], int]:
        return [await self.embed(text) for text in texts], len(texts)


# --- The exact cache --------------------------------------------------------


@pytest.mark.asyncio
async def test_the_exact_cache_never_serves_one_tenants_answer_to_another(redis, run):
    tenant_a, tenant_b = _tenants(run)
    cache = ExactMatchCache(redis)
    await cache.set(tenant_a, _request(run), _reply("tenant A's private answer"))

    assert await cache.get(tenant_b, _request(run)) is None
    assert (await cache.get(tenant_a, _request(run))).content == "tenant A's private answer"


# --- The semantic cache -----------------------------------------------------


@pytest.mark.asyncio
async def test_the_semantic_cache_never_serves_one_tenants_answer_to_another(redis, run):
    tenant_a, tenant_b = _tenants(run)
    cache = SemanticCache(redis, SameTextSameVector())
    await cache.set(tenant_a, _request(run), _reply("tenant A's private answer"))

    assert await cache.get(tenant_b, _request(run)) is None
    hit = await cache.get(tenant_a, _request(run))
    assert hit is not None and hit.content == "tenant A's private answer"


# --- The coalescer, through the cache pipeline ------------------------------


class JoinCountingCoalescer(RequestCoalescer):
    """A RequestCoalescer that counts the callers that have reached it."""

    def __init__(self):
        super().__init__()
        self.joined = 0
        self.both_joined = asyncio.Event()

    async def join(self, key, factory, then=None, **rules):
        self.joined += 1
        if self.joined >= 2:
            self.both_joined.set()
        return await super().join(key, factory, then=then, **rules)


class HeldUpstream:
    """A routing service whose calls all wait until release(), so two requests are in flight together."""

    def __init__(self):
        self.calls = 0
        self._release = asyncio.Event()

    async def route(self, request, **kwargs) -> InferRouteResponse:
        self.calls += 1
        answer = f"answer {self.calls}"
        await self._release.wait()
        return _reply(answer)

    def release(self) -> None:
        self._release.set()


async def _two_in_flight(redis, first_tenant: str, second_tenant: str, request: InferRouteRequest):
    """Both requests through one pipeline at once; (upstream calls made, the two cache statuses)."""
    coalescer, upstream = JoinCountingCoalescer(), HeldUpstream()
    pipeline = CachePipeline(ExactMatchCache(redis), None, coalescer, upstream)
    first = asyncio.create_task(pipeline.process(first_tenant, request))
    second = asyncio.create_task(pipeline.process(second_tenant, request))
    async with asyncio.timeout(10):
        # Both have missed the cache and reached the coalescer: each has
        # either called upstream or is waiting on the other's call.
        await coalescer.both_joined.wait()
    upstream.release()
    (_, first_status), (_, second_status) = await asyncio.gather(first, second)
    return upstream.calls, {first_status, second_status}


@pytest.mark.asyncio
async def test_two_tenants_asking_the_same_thing_at_once_each_get_their_own_call(redis, run):
    tenant_a, tenant_b = _tenants(run)
    calls, statuses = await _two_in_flight(redis, tenant_a, tenant_b, _request(run))
    assert calls == 2, "tenant B rode on tenant A's in-flight call"
    assert statuses == {"upstream"}


@pytest.mark.asyncio
async def test_one_tenant_asking_the_same_thing_twice_at_once_shares_one_call(redis, run):
    """The control: the setup above does coalesce, when the two requests are one tenant's."""
    tenant_a, _ = _tenants(run)
    calls, statuses = await _two_in_flight(redis, tenant_a, tenant_a, _request(run))
    assert calls == 1
    assert statuses == {"upstream", "coalesced"}


# --- The RAG query cache ----------------------------------------------------


@pytest.mark.asyncio
async def test_rag_results_cached_for_one_tenant_are_never_served_to_another(redis, run):
    tenant_a, tenant_b = _tenants(run)
    embedder = SameTextSameVector()
    store = VectorStore(NoRagTable())
    await store.upsert(tenant_a, "faq", [Document(id="a1", content="refunds take five days",
                                                  embedding=await embedder.embed("refunds take five days"))])
    service = RAGService(store, HybridRetriever(store, embedder), redis=redis)
    question = f"refunds {run}"

    first = await service.query_with_usage(tenant_a, "faq", question)
    assert [d["doc_id"] for d in first.documents] == ["a1"] and first.embedding_call == EmbeddingCall(1)
    # The control: tenant A's second query is served by the cache (no embedding call).
    again = await service.query_with_usage(tenant_a, "faq", question)
    assert [d["doc_id"] for d in again.documents] == ["a1"] and again.embedding_call is None

    other = await service.query_with_usage(tenant_b, "faq", question)
    assert other.documents == []  # tenant B holds no documents
    assert other.embedding_call is not None  # a retrieval of its own, not tenant A's cached result


# --- GET /v1/usage and the feedback stats on a real Postgres ----------------


@pytest_asyncio.fixture
async def two_tenant_db(fresh_dsn, monkeypatch):
    db = await migrated(fresh_dsn)
    for module in (usage_writer, usage, feedback):
        monkeypatch.setattr(module, "db", db)
    yield db
    await db.close()


@pytest.mark.asyncio
async def test_usage_totals_never_include_another_tenants_rows(harness, two_tenant_db):
    harness.keys_mode()
    acme, globex = await harness.issue("acme"), await harness.issue("globex")
    await usage_writer._insert_usage(UsageRow(tenant_id=tenant_id_for_name("acme"), provider="openai",
                                        model="gpt-4o-mini", input_tokens=10, output_tokens=1, cost_usd=0.25))
    await usage_writer._insert_usage(UsageRow(tenant_id=tenant_id_for_name("globex"), provider="openai",
                                        model="gpt-4o-mini", input_tokens=99, output_tokens=9, cost_usd=7.00))

    async def totals(key: str, query: str = "") -> dict:
        r = await harness.request("GET", f"/v1/usage{query}", key=key)
        assert r.status_code == 200, r.text
        assert r.json()["usage_store"] == "ok"
        return r.json()["totals"]

    assert (await totals(acme))["requests"] == 1
    assert (await totals(acme))["cost_usd"] == pytest.approx(0.25)
    assert (await totals(globex))["input_tokens"] == 99
    assert (await totals(ADMIN_TOKEN, "?tenant=acme"))["cost_usd"] == pytest.approx(0.25)
    r = await harness.request("GET", "/v1/usage?tenant=acme", key=globex)
    assert r.status_code == 403 and r.json()["error"]["code"] == "other_tenant"


@pytest.mark.asyncio
async def test_feedback_stats_count_only_the_callers_own_feedback(harness, two_tenant_db):
    harness.set_state(feedback_store=FeedbackStore())  # writes to two_tenant_db
    harness.keys_mode()
    acme, globex = await harness.issue("acme"), await harness.issue("globex")
    for key, thumbs in ((acme, "down"), (acme, "down"), (globex, "up")):
        r = await harness.request("POST", "/v1/feedback", key=key, json={"trace_id": "t1", "thumbs": thumbs})
        assert r.status_code == 200, r.text
    # A store with nothing in memory: the counts below come from Postgres.
    harness.set_state(feedback_store=FeedbackStore())

    async def stats(key: str, query: str = "") -> dict:
        r = await harness.request("GET", f"/v1/feedback/stats{query}", key=key)
        assert r.status_code == 200, r.text
        return r.json()

    assert (await stats(acme))["thumbs_down"] == 2 and (await stats(acme))["total"] == 2
    assert (await stats(globex)) == {"total": 1, "thumbs_up": 1, "thumbs_down": 0, "up_rate": 1.0}
    assert (await stats(ADMIN_TOKEN))["total"] == 3  # the operator sees every tenant's
    assert (await stats(ADMIN_TOKEN, "?tenant=globex"))["total"] == 1


# feedback as the release before this one created it: no tenant column.
EARLIER_FEEDBACK = """
CREATE TABLE feedback (
    id SERIAL PRIMARY KEY,
    trace_id VARCHAR(64) NOT NULL,
    thumbs VARCHAR(10) NOT NULL,
    comment TEXT DEFAULT '',
    model VARCHAR(128) DEFAULT '',
    provider VARCHAR(64) DEFAULT '',
    variant VARCHAR(10) DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
INSERT INTO feedback (trace_id, thumbs) VALUES ('t-old', 'down');
"""


@pytest.mark.asyncio
async def test_feedback_from_before_tenants_were_kept_counts_for_no_tenant_but_the_admin(fresh_dsn, monkeypatch):
    conn = await asyncpg.connect(fresh_dsn)
    try:
        await conn.execute(EARLIER_FEEDBACK)
    finally:
        await conn.close()
    db = await migrated(fresh_dsn)
    monkeypatch.setattr(feedback, "db", db)
    try:
        store = FeedbackStore()
        await store.record(trace_id="t-new", thumbs="up", tenant_id=tenant_id_for_name("acme"))
        assert (await store.get_stats(tenant_id=tenant_id_for_name("acme")))["total"] == 1
        assert (await store.get_stats())["total"] == 2
    finally:
        await db.close()
