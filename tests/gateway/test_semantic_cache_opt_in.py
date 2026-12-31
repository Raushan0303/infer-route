"""The semantic cache is off until a tenant's plan turns it on (PERF-04, SEC-N3)."""
import io
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from app.admin import cli
from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, PostgresKeyStore
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.cache.semantic_cache import SemanticCache
from app.main import app
from tests.gateway.app_harness import ADMIN_TOKEN, reply
from tests.postgres_server import migrated


class EveryQuestionAlike:
    def __init__(self):
        self.texts = []

    async def embed(self, text):
        self.texts.append(text)
        return [1.0, 0.0]


@pytest_asyncio.fixture
async def embeddings(harness):
    embeddings = EveryQuestionAlike()
    harness.sonnet(reply("one"), reply("two"), reply("three"))
    harness.set_state(cache_pipeline=CachePipeline(
        ExactMatchCache(harness.redis), SemanticCache(harness.redis, embeddings), RequestCoalescer(),
        app.state.routing_service))
    return embeddings


async def ask(harness, key: str, text: str) -> str:
    r = await harness.chat(key, messages=[{"role": "user", "content": text}])
    assert r.status_code == 200, r.text
    await app.state.cache_pipeline.drain()
    return r.json()["x_routing"]["cache_status"]


async def set_plan(harness, tenant: str, **limits):
    return await harness.request("PUT", f"/v1/admin/tenants/{tenant}", key=ADMIN_TOKEN, json={"limits": limits})


@pytest.mark.asyncio
async def test_only_a_tenant_whose_plan_turns_it_on_gets_similar_answers(harness, embeddings):
    harness.keys_mode()
    acme, globex = await harness.issue("acme"), await harness.issue("globex")
    r = await set_plan(harness, "acme", semantic_cache=True)
    assert r.status_code == 200 and r.json()["limits"] == {"semantic_cache": True}

    assert [await ask(harness, globex, text) for text in ("hi", "hello")] == ["upstream", "upstream"]
    assert embeddings.texts == []  # its prompts are not even embedded
    assert [await ask(harness, acme, text) for text in ("hi", "hello")] == ["upstream", "semantic"]

    await set_plan(harness, "acme", semantic_cache=False)
    assert await ask(harness, acme, "hey") == "upstream"


@pytest.mark.asyncio
async def test_a_key_cannot_turn_it_on_and_a_plan_takes_only_true_or_false(harness, embeddings):
    harness.keys_mode()
    r = await harness.request("POST", "/v1/admin/keys", key=ADMIN_TOKEN,
                              json={"tenant": "acme", "name": "k", "limits": {"semantic_cache": True}})
    assert r.status_code == 400 and "plan" in r.json()["error"]["message"]
    for bad in ("yes", 1, []):
        assert (await set_plan(harness, "acme", semantic_cache=bad)).status_code == 400, bad


@pytest.mark.asyncio
async def test_the_key_file_keeps_it_beside_the_limits_an_older_version_reads(tmp_path):
    path = tmp_path / "keys.json"
    await KeyRegistry(JsonFileKeyStore(path)).set_tenant_limits("acme", Limits(monthly_usd=5.0, semantic_cache=True))
    stored = json.loads(path.read_text())["tenants"][0]
    assert (stored["limits"], stored["semantic_cache"]) == ({"monthly_usd": 5.0}, True)
    policy = await KeyRegistry(JsonFileKeyStore(path)).tenant_policy("acme")
    assert policy.limits == Limits(monthly_usd=5.0, semantic_cache=True)


@pytest.mark.asyncio
async def test_postgres_keeps_it_in_a_column_of_its_own(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        for limits in (Limits(monthly_usd=5.0, semantic_cache=True), Limits(semantic_cache=False), Limits()):
            await registry.set_tenant_limits("acme", limits)
            assert (await registry.tenant_policy("acme")).limits == limits
            pool = await db.get_pool()
            async with pool.acquire() as conn:
                row = await conn.fetchrow("SELECT limits, semantic_cache FROM tenant_limits")
            assert "semantic_cache" not in row["limits"] and row["semantic_cache"] is limits.semantic_cache
    finally:
        await db.close()


def test_the_admin_command_sets_it_on_a_plan_and_a_plan_set_without_it_has_it_off(tmp_path):
    settings = SimpleNamespace(admin_token=ADMIN_TOKEN, key_store="json", key_cache_ttl_s=30.0,
                               key_rotation_grace_s=60.0)
    registry = KeyRegistry(JsonFileKeyStore(tmp_path / "keys.json"))

    def limits_after(*argv) -> dict | None:
        """The limits the command printed; None when it was refused as a usage error."""
        out = io.StringIO()
        code = cli.main(["--admin-token-stdin", *argv], stdin=io.StringIO(f"{ADMIN_TOKEN}\n"), stdout=out,
                        stderr=io.StringIO(), settings=settings, registry=registry)
        return json.loads(out.getvalue())["limits"] if code == 0 else None

    assert limits_after("tenants", "set", "acme", "--monthly-usd", "50", "--semantic-cache") == {
        "monthly_usd": 50.0, "semantic_cache": True}
    assert limits_after("tenants", "set", "acme", "--monthly-usd", "60") == {"monthly_usd": 60.0}
    new_key = ("keys", "create", "--tenant", "acme", "--name", "k", "--rpm", "5")
    assert limits_after(*new_key) == {"requests_per_minute": 5}
    assert limits_after(*new_key, "--semantic-cache") is None  # a key has no such flag
