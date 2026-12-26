"""The previous release runs on this release's schema (OP-07: expand, then contract).

A rolling deploy runs both releases on one database: this one migrates, and
the previous one's instances keep serving until they are replaced. CI's
previous-release job checks out that release and runs this file by name
(its name keeps it out of the main run, where it would only skip):

    INFERROUTE_TEST_PREVIOUS_RELEASE=<its tree> INFERROUTE_TEST_POSTGRES_DSN=... \\
        python -m pytest tests/core/check_previous_release.py

It migrates a fresh database with this release, has the previous release
start on it, bill a usage row, issue a key and store a RAG document
(tests/previous_release_driver.py), then reads each back with this release.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import asyncpg
import pytest

from app.core.database import schema_is_current
from app.rag.store import VectorStore
from tests.postgres_server import migrated

DRIVER = Path(__file__).resolve().parents[1] / "previous_release_driver.py"
DIM = 1536


@pytest.fixture
def previous_release() -> Path:
    tree = os.environ.get("INFERROUTE_TEST_PREVIOUS_RELEASE")
    if not tree:
        pytest.skip("INFERROUTE_TEST_PREVIOUS_RELEASE is not set: no previous release's tree to run")
    path = Path(tree).resolve()
    assert (path / "app" / "main.py").is_file(), f"{path} is not a release's tree"
    return path


def _run_previous_release(tree: Path, dsn: str) -> dict:
    env = {**os.environ, "PYTHONPATH": str(tree), "INFERROUTE_POSTGRES_DSN": dsn, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, str(DRIVER)], cwd=tree, env=env, capture_output=True, text=True,
                          timeout=120)
    lines = done.stdout.strip().splitlines()
    assert done.returncode == 0 and lines, f"the previous release failed: {lines[-1:] or done.stderr[-2000:]}"
    return json.loads(lines[-1])


@pytest.mark.asyncio
async def test_the_previous_release_runs_on_this_release_s_schema(previous_release, fresh_dsn):
    await (await migrated(fresh_dsn)).close()  # this release migrates first

    said = _run_previous_release(previous_release, fresh_dsn)
    # Its startup migration found nothing to add, and changed nothing this release needs.
    assert said["migration"] == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    assert said["usage_row_added"] is True and said["key_issued"]
    assert said["rag_persisted"] is True and said["rag_found"] == ["doc-previous"]

    db = await migrated(fresh_dsn)  # and this release starts on it again
    try:
        assert await schema_is_current(db)
        assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
        conn = await asyncpg.connect(fresh_dsn)
        try:
            row = await conn.fetchrow("SELECT purpose, part, billing_period FROM usage_log "
                                      "WHERE request_id = 'req_previous'")
            assert (row["purpose"], row["part"]) == ("tenant", 0) and row["billing_period"] is not None
            assert await conn.fetchval("SELECT count(*) FROM api_keys WHERE tenant = 'previous'") == 1
            # Its RAG row has no model of its own: the column's default, the configured model, stands in.
            assert await conn.fetchval("SELECT embedding_model FROM rag_documents WHERE id = 'doc-previous'") == \
                VectorStore(db)._embedding_model
        finally:
            await conn.close()
        axis = [1.0] + [0.0] * (DIM - 1)
        found = await VectorStore(db).query_dense("t_previous", "kb", axis, top_k=3)
        assert [doc_id for doc_id, _ in found] == ["doc-previous"]
    finally:
        await db.close()
