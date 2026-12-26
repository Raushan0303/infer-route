"""Tenant routing configs against a real Postgres: what one instance writes, another reads (RR-6).

Two ConfigRegistry instances stand for two gateway processes sharing one
Postgres and one Redis. At 720cead the second kept its copy of a config
until restart, after the first had changed or deleted it.

Skipped unless INFERROUTE_TEST_POSTGRES_PLAIN_DSN names a throwaway server
(tests/postgres_server.py says how to start one).
"""
import fakeredis
import pytest

from app.routing import config_registry as registry_module
from app.routing.config_registry import ConfigLookupFailed, ConfigRegistry, RoutingConfig, RoutingTarget
from tests.postgres_server import migrated


def _config(model: str) -> RoutingConfig:
    return RoutingConfig(config_id="cfg", tenant_id="t_acme", name="agents",
                         targets=[RoutingTarget("anthropic", model, tier="cheap", weight=2.0)],
                         fallback_targets=[RoutingTarget("openai", "gpt-4o-mini")], retry_attempts=2)


@pytest.mark.asyncio
async def test_a_change_or_delete_on_one_instance_is_seen_by_the_other(plain_dsn, monkeypatch):
    db = await migrated(plain_dsn)
    monkeypatch.setattr(registry_module, "db", db)
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    writer, reader = ConfigRegistry(redis_client=redis), ConfigRegistry(redis_client=redis)
    try:
        assert await writer.create(_config("claude-haiku-5-5"))
        read = await reader.get("t_acme", "cfg")
        assert read == _config("claude-haiku-5-5")  # every field survives the round trip

        assert await writer.create(_config("claude-sonnet-5-5"))
        assert (await reader.get("t_acme", "cfg")).targets[0].model == "claude-sonnet-5-5"

        assert await writer.delete("t_acme", "cfg")
        assert await reader.get("t_acme", "cfg") is None  # at 720cead: its own copy, until restart
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_lookup_with_postgres_gone_fails_loudly(plain_dsn, monkeypatch):
    db = await migrated(plain_dsn)
    monkeypatch.setattr(registry_module, "db", db)
    registry = ConfigRegistry(redis_client=fakeredis.FakeAsyncRedis(decode_responses=True))
    await db.close()
    with pytest.raises(ConfigLookupFailed):
        await registry.get("t_acme", "cfg")  # at 720cead: None, so the request was routed by default
