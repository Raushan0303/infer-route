"""Deleting a tenant (SEC-G11): its keys, plan, documents, routing configs, feedback and caches go at once.

Through the real app over the JSON key store, with Postgres as a recording
fake (the rows it is asked to delete) and Redis as fakeredis. The same
deletion on a real Postgres, with both key stores, is in
tests/auth/test_postgres_store_server.py.
"""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass

import fakeredis
import pytest
import pytest_asyncio

from app.auth.audit import Actor
from app.auth.authenticator import Authenticator
from app.auth.keys import Limits

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.cache.semantic_cache import SemanticCache
from app.core.config import settings
from app.core.constants import CACHE_KEY_PREFIX_EXACT, CACHE_KEY_PREFIX_SEMANTIC, RAG_KEY_PREFIX
from app.evals.feedback import FeedbackStore
from app.gateway.tenancy import tenant_id_for_name
from app.gateway import tenant_deletion
from app.gateway.tenant_deletion import COMMIT_MARGIN_S, delete_tenant
from app.main import app
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from app.routing.config_registry import CACHE_PREFIX as CONFIG_CACHE_PREFIX
from app.routing.config_registry import ConfigRegistry
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.gateway.test_route_access import FakeEmbedder

ACME, GLOBEX = tenant_id_for_name("acme"), tenant_id_for_name("globex")


class RecordingDatabase:
    """Postgres as the deletion sees it: every table exists; each DELETE is recorded with whether a
    transaction was open, and removes `rows_per_table` rows. `usage_rows`: usage_log has rows for the tenant."""

    def __init__(self, fail: Exception | None = None, *, rows_per_table: int = 2, usage_rows: bool = True):
        self.deletes: list[tuple[str, tuple, bool]] = []
        self.fail = fail
        self.rows_per_table = rows_per_table
        self.usage_rows = usage_rows
        self._in_transaction = False

    async def get_pool(self):
        if self.fail:
            raise self.fail
        return self

    @asynccontextmanager
    async def acquire(self, **_):
        yield self

    @asynccontextmanager
    async def transaction(self):
        self._in_transaction = True
        try:
            yield
        finally:
            self._in_transaction = False

    async def fetchval(self, sql, *args):
        if "FROM usage_log" in sql:
            return self.usage_rows
        return True  # to_regclass: the table exists

    async def execute(self, sql, *args):
        self.deletes.append((sql, args, self._in_transaction))
        return f"DELETE {self.rows_per_table}"


def cache_keys(tenant_id: str) -> list[str]:
    return [f"{CACHE_KEY_PREFIX_EXACT}:{tenant_id}:h1", f"{CACHE_KEY_PREFIX_SEMANTIC}:{tenant_id}:_default:p:e1",
            f"{CACHE_KEY_PREFIX_SEMANTIC}:index:{tenant_id}:_default:p", f"{RAG_KEY_PREFIX}:{tenant_id}:q1",
            f"{CONFIG_CACHE_PREFIX}:{tenant_id}:cfg"]


@dataclass
class Stores:
    redis: fakeredis.FakeAsyncRedis
    database: RecordingDatabase
    keys: dict[str, str]  # tenant -> its key


@pytest_asyncio.fixture
async def stores(harness):
    """Keys mode with every store a tenant's data lives in, two tenants holding data in each."""
    harness.sonnet()
    harness.keys_mode()
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    store, embedder = VectorStore(), FakeEmbedder()
    database = RecordingDatabase()
    harness.set_state(
        db=database, feedback_store=FeedbackStore(), rag_embedding=embedder, config_registry=ConfigRegistry(redis),
        rag_service=RAGService(store, HybridRetriever(store, embedder), redis),
        cache_pipeline=CachePipeline(ExactMatchCache(redis), SemanticCache(redis, embedder), RequestCoalescer(),
                                     routing_service=app.state.routing_service))
    keys = {}
    for tenant, tenant_id in (("acme", ACME), ("globex", GLOBEX)):
        keys[tenant] = await harness.issue(tenant)
        await harness.keys.set_tenant_limits(tenant, Limits(monthly_usd=10.0))
        upsert = await harness.request("POST", "/v1/rag/upsert", key=keys[tenant], json={
            "namespace": "faq", "documents": [{"id": "faq-1", "content": f"{tenant} refund policy"}]})
        assert upsert.status_code == 200, upsert.text
        feedback = await harness.request("POST", "/v1/feedback", key=keys[tenant],
                                         json={"trace_id": "t", "thumbs": "down"})
        assert feedback.status_code == 200
        for key in cache_keys(tenant_id):
            await redis.set(key, "x")
    yield Stores(redis, database, keys)
    await redis.aclose()


async def rag_text(harness, key: str) -> str:
    r = await harness.request("POST", "/v1/rag/query", key=key, json={"namespace": "faq", "query": "refund policy"})
    assert r.status_code == 200, r.text
    return r.text


@pytest.mark.asyncio
async def test_deleting_a_tenant_removes_its_keys_plan_documents_feedback_and_caches(harness, stores):
    redis, database, keys = stores.redis, stores.database, stores.keys
    r = await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)
    assert r.status_code == 200, r.text
    summary = r.json()
    assert (summary["keys"], summary["plan"], summary["cache_keys"]) == (1, True, len(cache_keys(ACME)))
    assert summary["memory"] == {"rag_documents": 1, "feedback": 1}

    assert (await harness.chat(keys["acme"])).status_code == 401  # its key is gone at once
    assert await harness.keys.tenant_policy("acme") is None
    assert [k for k in cache_keys(ACME) if await redis.exists(k)] == []
    # Postgres was asked to delete the tenant's documents, configs and feedback, in one transaction,
    # and never its usage rows (the billing record).
    tables = {sql.split()[2]: (args, in_tx) for sql, args, in_tx in database.deletes}
    assert tables == {name: ((ACME,), True) for name in ("tenant_storage", "rag_documents", "routing_configs",
                                                         "feedback")}
    # Nothing of it is left in this process.
    assert (await app.state.rag_service.query_with_usage(ACME, "faq", "refund policy")).documents == []
    assert [e for e in app.state.feedback_store.get_entries() if e.tenant_id == ACME] == []

    # The other tenant keeps everything.
    assert "globex refund policy" in await rag_text(harness, keys["globex"])
    assert all([await redis.exists(k) for k in cache_keys(GLOBEX)])
    assert (await harness.keys.tenant_policy("globex")) is not None

    audit = (await harness.request("GET", "/v1/admin/audit?tenant=acme", key=ADMIN_TOKEN)).json()["entries"]
    deletion = next(e for e in audit if e["action"] == "tenant.delete")
    assert deletion["actor"] == "admin" and deletion["detail"]["keys"] == 1 and deletion["detail"]["feedback"] == 2


@pytest.mark.asyncio
async def test_a_deleted_tenants_name_is_never_reused(harness, stores):
    # The tenant id comes from the name, and usage_log rows and spend counters outlive the tenant: a tenant
    # re-created under the name read the deleted one's usage history and inherited its month's spend.
    token = await harness.request("POST", "/v1/admin/provisioning-tokens", key=ADMIN_TOKEN, json={
        "name": "distribution-os", "tenant_prefix": "acme", "scopes": ["tenants:create", "keys:create"]})
    assert token.status_code == 201, token.text
    assert (await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)).status_code == 200
    for caller in (token.json()["key"], ADMIN_TOKEN):
        for method, path, body in (("POST", "/v1/admin/tenants", {"tenant": "acme"}),
                                   ("POST", "/v1/admin/keys", {"tenant": "acme", "name": "again"})):
            r = await harness.request(method, path, key=caller, json=body)
            assert (r.status_code, r.json()["error"]["code"]) == (409, "tenant_deleted"), r.text
    plan = await harness.request("PUT", "/v1/admin/tenants/acme", key=ADMIN_TOKEN, json={"limits": {}})
    assert (plan.status_code, plan.json()["error"]["code"]) == (409, "tenant_deleted")
    assert await harness.keys.keys("acme") == [] and await harness.keys.tenant_policy("acme") is None
    # Deleting it again still works (to remove what an instance with a cached key wrote meanwhile),
    # and other names, even ones that start with it, are untouched.
    assert (await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)).status_code == 200
    created = await harness.request("POST", "/v1/admin/tenants", key=token.json()["key"], json={"tenant": "acme-2"})
    assert created.status_code == 201, created.text


@pytest.mark.asyncio
async def test_what_another_instance_writes_from_a_cached_key_goes_with_the_repeated_delete(harness, stores):
    # Each instance caches key lookups for key_cache_ttl_s, and a DELETE forgets them only where it runs. An
    # instance that still has acme's key cached serves an upsert after the deletion; the reply says when to
    # send the DELETE again, and that second DELETE removes what was written.
    other_instance = Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN, cache_ttl_s=30.0)
    harness.set_state(auth=other_instance)
    assert (await harness.chat(stores.keys["acme"])).status_code == 200  # its lookup is cached there now
    deleted = await delete_tenant(app.state, harness.keys, Authenticator(mode="keys", registry=harness.keys),
                                  "acme", Actor("admin"))
    assert deleted.to_dict()["repeat_after_s"] == (
        settings.key_cache_ttl_s + settings.tenant_write_deadline_s + COMMIT_MARGIN_S) == 125.0
    late = await harness.request("POST", "/v1/rag/upsert", key=stores.keys["acme"], json={
        "namespace": "faq", "documents": [{"id": "late", "content": "written after the delete"}]})
    assert late.status_code == 200
    assert (await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)).json()["memory"] == {
        "rag_documents": 1, "feedback": 0}
    assert (await app.state.rag_service.query_with_usage(ACME, "faq", "written after")).documents == []


class HangingEmbedder(FakeEmbedder):
    """An embedding call that never returns by itself: only the write's deadline ends it."""

    async def embed_with_usage(self, texts, **options):
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_the_repeat_comes_after_every_write_admitted_before_the_cached_lookup_expired(harness, stores,
                                                                                           monkeypatch):
    # An upsert another instance let in from its cache just before the entry expired must have ended by the
    # time the reply's repeat_after_s says to DELETE again. Summing per-operation timeouts did not make that
    # so (each read, each statement, the body had its own); the write's deadline does, so this holds even for
    # an embedding call that never returns. Times shrunk to tenths of a second.
    monkeypatch.setattr(settings, "key_cache_ttl_s", 0.6)
    monkeypatch.setattr(settings, "tenant_write_deadline_s", 0.4)
    monkeypatch.setattr(tenant_deletion, "COMMIT_MARGIN_S", 0.3)
    loop = asyncio.get_running_loop()
    other_instance = Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                   cache_ttl_s=settings.key_cache_ttl_s)
    harness.set_state(auth=other_instance, rag_embedding=HangingEmbedder())
    cached_at = loop.time()  # the entry's age counts from before its lookup
    assert (await harness.chat(stores.keys["acme"])).status_code == 200
    deleting = Authenticator(mode="keys", registry=harness.keys)
    deleted = await delete_tenant(app.state, harness.keys, deleting, "acme", Actor("admin"))
    replied_at = loop.time()
    assert deleted.repeat_after_s == pytest.approx(1.3)

    await asyncio.sleep(cached_at + settings.key_cache_ttl_s - 0.25 - loop.time())
    late = asyncio.create_task(harness.request("POST", "/v1/rag/upsert", key=stores.keys["acme"], json={
        "namespace": "faq", "documents": [{"id": "late", "content": "admitted from the cache"}]}))
    await asyncio.sleep(replied_at + deleted.repeat_after_s - loop.time())

    assert late.done(), "a write the cached key let in was still running when the repeat was due"
    assert late.result().status_code == 504  # let in (not a 401), then ended by its deadline
    again = await delete_tenant(app.state, harness.keys, deleting, "acme", Actor("admin"))
    assert again.memory["rag_documents"] == 0
    assert (await app.state.rag_service.query_with_usage(ACME, "faq", "admitted")).documents == []


@pytest.mark.asyncio
async def test_a_name_that_never_held_anything_is_not_retired_by_a_delete(harness, stores):
    # A typo, or a DELETE sent before the workspace's tenant was made: nothing to inherit, so the name stays
    # free (a retirement cannot be undone). The DELETE is still a 200, and audited.
    harness.set_state(db=RecordingDatabase(rows_per_table=0, usage_rows=False))
    r = await harness.request("DELETE", "/v1/admin/tenants/acme-typo", key=ADMIN_TOKEN)
    assert r.status_code == 200 and (r.json()["keys"], r.json()["plan"], r.json()["retired"]) == (0, False, False)
    created = await harness.request("POST", "/v1/admin/tenants", key=ADMIN_TOKEN, json={"tenant": "acme-typo"})
    assert created.status_code == 201, created.text
    audit = (await harness.request("GET", "/v1/admin/audit?tenant=acme-typo", key=ADMIN_TOKEN)).json()["entries"]
    assert next(e for e in audit if e["action"] == "tenant.delete")["detail"]["retired"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("left", ["usage_rows", "documents"])
async def test_a_name_that_left_only_rows_behind_is_retired(harness, stores, left):
    # No key and no plan, but a billing record (usage_log) or documents: a new owner of the name would inherit
    # them, so it is retired like any deleted tenant's.
    harness.set_state(db=RecordingDatabase(rows_per_table=int(left == "documents"), usage_rows=left == "usage_rows"))
    r = await harness.request("DELETE", "/v1/admin/tenants/initech", key=ADMIN_TOKEN)
    assert r.status_code == 200 and r.json()["retired"] is True, r.text
    created = await harness.request("POST", "/v1/admin/tenants", key=ADMIN_TOKEN, json={"tenant": "initech"})
    assert (created.status_code, created.json()["error"]["code"]) == (409, "tenant_deleted")


@pytest.mark.asyncio
async def test_deleting_a_tenant_twice_is_a_200_with_nothing_left(harness, stores):
    assert (await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)).status_code == 200
    harness.set_state(db=RecordingDatabase(rows_per_table=0, usage_rows=False))  # this time it finds nothing
    again = await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)
    assert again.status_code == 200 and (again.json()["keys"], again.json()["plan"]) == (0, False)
    assert again.json()["retired"] is True  # still retired, though this DELETE found nothing


@pytest.mark.asyncio
async def test_with_postgres_away_nothing_is_deleted(harness, stores):
    harness.set_state(db=RecordingDatabase(fail=ConnectionRefusedError("no route")))
    r = await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)
    assert r.status_code == 503 and r.json()["error"]["code"] == "tenant_data_unavailable"
    assert (await harness.chat(stores.keys["acme"])).status_code == 200
    assert await harness.keys.tenant_policy("acme") is not None
    assert "acme refund policy" in await rag_text(harness, stores.keys["acme"])


@pytest.mark.asyncio
async def test_a_cache_purge_that_fails_is_a_503_and_the_retry_finishes_it(harness, stores, monkeypatch):
    redis = stores.redis
    real_scan = redis.scan_iter

    def broken_scan(*args, **kwargs):
        raise ConnectionError("Redis went away")

    monkeypatch.setattr(redis, "scan_iter", broken_scan)
    r = await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)
    assert r.status_code == 503 and r.json()["error"]["code"] == "cache_purge_failed"
    assert (await harness.chat(stores.keys["acme"])).status_code == 401  # the keys went first
    monkeypatch.setattr(redis, "scan_iter", real_scan)
    retry = await harness.request("DELETE", "/v1/admin/tenants/acme", key=ADMIN_TOKEN)
    assert retry.status_code == 200 and [k for k in cache_keys(ACME) if await redis.exists(k)] == []


@pytest.mark.asyncio
async def test_only_the_admin_token_deletes_a_tenant(harness, stores):
    r = await harness.request("DELETE", "/v1/admin/tenants/acme", key=stores.keys["globex"])
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_required"
    bad = await harness.request("DELETE", "/v1/admin/tenants/Not%20A%20Name", key=ADMIN_TOKEN)
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_value"
