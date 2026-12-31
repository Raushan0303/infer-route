"""What the lifespan does at start with the state that outlives a process (OP-04, OP-07, X-RAG-EMBED-MODEL)."""
import asyncio
import io
import json
import logging

import pytest

from app import main, migrate
from app.core.config import settings
from app.core.database import Database, SchemaBehind, schema_status
from app.gateway import usage_writer


@pytest.mark.asyncio
async def test_a_schema_behind_with_migrations_off_stops_the_start(monkeypatch):
    # Any other Postgres failure at start runs on without it; this one must not serve.
    async def behind(*args, **kwargs):
        raise SchemaBehind("Postgres lacks migrations this build needs")

    monkeypatch.setattr(main.db, "init", behind)
    with pytest.raises(SchemaBehind):
        async with main.lifespan(main.app):
            pass


@pytest.mark.asyncio
async def test_a_postgres_that_cannot_be_asked_is_not_current():
    database = Database(reconnect_backoff_s=60)  # the suite's Postgres: a closed port
    status = await schema_status(database, timeout_s=5)
    await database.close()
    assert status.current is False and status.error is not None


@pytest.mark.asyncio
async def test_a_load_from_postgres_is_tried_again_until_it_succeeds(caplog):
    caplog.set_level(logging.INFO, logger="inferroute")
    answers = [ConnectionError("Postgres is away"), 3]

    async def load() -> int:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    await asyncio.wait_for(main._load_from_postgres("MCP registrations", load, retry_s=0.01), timeout=2)
    assert answers == []
    assert "MCP registrations not loaded from Postgres yet" in caplog.text
    assert "MCP registrations: 3 loaded from Postgres" in caplog.text


@pytest.mark.asyncio
async def test_a_load_that_keeps_failing_waits_longer_each_time(monkeypatch):
    # A load that timed out on a large table ran its whole-table sort again every 30 s, for ever.
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    async def load() -> int:
        if len(waits) < 7:
            raise TimeoutError()
        return 0

    monkeypatch.setattr(main.asyncio, "sleep", sleep)
    await main._load_from_postgres("RAG documents for keyword search", load, retry_s=30)
    assert waits == [30, 60, 120, 240, 480, 600, 600]


@pytest.mark.asyncio
async def test_the_start_loads_the_mcp_registrations_and_the_keyword_index_from_postgres(monkeypatch):
    # Both lived in this process's memory only: a restart forgot every MCP
    # registration, and keyword search found nothing Postgres held (OP-04).
    loaded = []

    async def load(self) -> int:
        loaded.append(type(self).__name__)
        return 0

    monkeypatch.setattr(main.MCPRegistry, "load", load)
    monkeypatch.setattr(main.VectorStore, "warm", load)
    monkeypatch.setattr(main.settings, "mcp_enabled", True)  # off by default (package 18)
    async with main.lifespan(main.app):
        for _ in range(200):
            if len(loaded) == 2:
                break
            await asyncio.sleep(0.01)
    assert sorted(loaded) == ["MCPRegistry", "VectorStore"]


@pytest.mark.asyncio
async def test_the_start_looks_for_keys_left_in_the_json_key_file(monkeypatch):
    # An earlier image's keys stay in its key file; the Postgres store never reads it (app/auth/setup.py).
    asked = []

    async def look(registry) -> int:
        asked.append(registry)
        return 0

    monkeypatch.setattr(main, "warn_of_keys_only_in_the_key_file", look)
    async with main.lifespan(main.app):
        for _ in range(200):
            if asked:
                break
            await asyncio.sleep(0.01)
        assert asked == [main.app.state.key_registry]


class StoreWithOtherModels:
    def __init__(self, others: dict[str, int]):
        self._others = others

    async def other_embedding_models(self) -> dict[str, int]:
        return self._others


@pytest.mark.asyncio
async def test_vectors_of_another_embedding_model_stop_the_start(monkeypatch):
    # Changing the model hid every stored document from dense search, in silence.
    monkeypatch.setattr(settings, "rag_other_embedding_models", "refuse")
    with pytest.raises(main.OtherEmbeddingModels, match="1200 by text-embedding-ada-002"):
        await main._refuse_other_embedding_models(StoreWithOtherModels({"text-embedding-ada-002": 1200}))
    await main._refuse_other_embedding_models(StoreWithOtherModels({}))  # none: the start goes on


@pytest.mark.asyncio
async def test_the_operator_may_start_with_another_model_s_vectors_hidden(monkeypatch, caplog):
    monkeypatch.setattr(settings, "rag_other_embedding_models", "hide")
    caplog.set_level(logging.WARNING, logger="inferroute")
    await main._refuse_other_embedding_models(StoreWithOtherModels({"text-embedding-ada-002": 1200}))
    assert "left out of dense search" in caplog.text


@pytest.mark.asyncio
async def test_the_start_says_where_usage_rows_wait_and_how_many(monkeypatch, tmp_path, caplog):
    outbox = usage_writer.usage_outbox_at(str(tmp_path / "usage_outbox.jsonl"))
    outbox.append({"v": 2, "row": {}, "created_at": "2026-12-26T08:00:00+00:00"})
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    caplog.set_level(logging.INFO, logger="inferroute")
    async with main.lifespan(main.app):
        pass
    assert f"Usage outbox {outbox.path}: 1 rows waiting for Postgres" in caplog.text


def test_the_one_off_job_refuses_a_misspelt_setting_before_it_connects(monkeypatch):
    # A misspelt INFERROUTE_POSTGRES_DSN would otherwise migrate the default database.
    monkeypatch.setenv("INFERROUTE_POSTGRES_DNS", "postgresql://db.internal/inferroute")
    out = io.StringIO()
    assert migrate.main([], out=out) == 1
    assert "INFERROUTE_POSTGRES_DNS" in json.loads(out.getvalue())["failed"]


def test_the_one_off_job_takes_only_check(capsys):
    assert migrate.main(["--force"]) == 2
    assert "usage: python -m app.migrate [--check]" in capsys.readouterr().err
