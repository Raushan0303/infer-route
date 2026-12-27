"""The app as app/main.py starts it rides out a Postgres outage (RUN-P1).

The parts have suites of their own (tests/auth/test_registry_outage.py,
tests/gateway/test_health_ready.py). This holds what joins them at the start:
without it every instance turned unready at Postgres's first missed answer,
and no other test said so.
"""
import time

import pytest
from fastapi.testclient import TestClient

from app.auth import setup
from app.auth.keys import hash_api_key
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, KeyStoreError, PostgresKeyStore
from app.core.config import settings
from app.gateway import readiness
from app.main import app


class Postgres:
    """Whether it answers: asked by the key store below and by the readiness checks."""

    def __init__(self):
        self.up = True

    def answer(self) -> None:
        if not self.up:
            raise KeyStoreError("connection refused")


class KeysInPostgres(PostgresKeyStore):
    """The Postgres key store to the app, with its rows in a file and an outage at hand."""

    def __init__(self, postgres: Postgres, rows: JsonFileKeyStore):
        super().__init__(None)
        self._postgres = postgres
        self._rows = rows

    async def find_by_hash(self, key_hash):
        self._postgres.answer()
        return await self._rows.find_by_hash(key_hash)

    async def get_tenant(self, tenant):
        self._postgres.answer()
        return await self._rows.get_tenant(tenant)

    async def key_hashes(self, limit):
        self._postgres.answer()
        return await self._rows.key_hashes(limit)


@pytest.fixture
def postgres(monkeypatch, tmp_path):
    postgres = Postgres()
    postgres.rows = JsonFileKeyStore(tmp_path / "keys.json")

    async def check(self):
        postgres.answer()

    monkeypatch.setattr(setup, "build_key_store", lambda *_: KeysInPostgres(postgres, postgres.rows))
    monkeypatch.setattr(readiness.PostgresCheck, "__call__", check)
    for name, value in {
        "auth_mode": "keys", "key_store": "postgres", "tenant_id_secret": "a-secret-of-this-test-0123456789",
        "usage_outbox_path": str(tmp_path / "outbox.jsonl"), "usage_outbox_min_free_bytes": 0,
        "quota_enabled": False, "rate_limit_enabled": False,  # readiness would ask Redis for them
        "health_check_interval_s": 3600.0,
    }.items():
        monkeypatch.setattr(settings, name, value)
    return postgres


def _until(condition) -> None:
    for _ in range(3000):  # 30 s at most; a passing run takes a few milliseconds
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("never happened")


def test_the_running_app_stays_ready_and_serves_a_known_key_without_postgres(postgres):
    with TestClient(app, base_url="http://127.0.0.1") as client:
        key, _ = client.portal.call(KeyRegistry(postgres.rows).issue, "acme", "prod")
        unseen, _ = client.portal.call(KeyRegistry(postgres.rows).issue, "acme", "spare")
        app.state.readiness._reuse_s = 0.0

        def asked_with(api_key: str) -> int:
            return client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"}).status_code

        def ready() -> int:
            return client.get("/v1/health/ready").status_code

        assert (ready(), asked_with(key)) == (200, 200)
        postgres.up = False
        clock = app.state.auth._clock
        app.state.auth._clock = lambda: clock() + settings.key_cache_ttl_s + 1  # its cached lookup is no longer fresh
        assert (ready(), asked_with(key)) == (200, 200)
        assert asked_with(unseen) == 503
        app.state.readiness._ride_out._clock = lambda: time.monotonic() + settings.key_cache_stale_s
        assert ready() == 503  # its keys stop working by then


def test_the_running_app_knows_from_the_start_which_keys_exist(postgres):
    with TestClient(app, base_url="http://127.0.0.1") as client:
        key, _ = client.portal.call(KeyRegistry(postgres.rows).issue, "acme", "prod")
    with TestClient(app, base_url="http://127.0.0.1"):  # an instance started after the key was issued
        _until(lambda: hash_api_key(key) in app.state.auth._known_keys)
