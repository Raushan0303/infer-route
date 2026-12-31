"""Run by tests/core/check_previous_release.py with the PREVIOUS release's `app` first on PYTHONPATH.

It does what an instance of that release does during a rolling deploy, on a
database this release has migrated: it starts (its own startup migration
runs on the new schema), bills a usage row, issues a key, and stores and
finds a RAG document. It prints one JSON object: each step's outcome. It
uses the functions every release so far has had; when one is renamed, the
release that renames it updates this driver.

    PYTHONPATH=<previous release> python tests/previous_release_driver.py   (INFERROUTE_POSTGRES_DSN set)
"""
import asyncio
import json
import os
import sys
import traceback

DIM = 1536


async def _steps() -> dict:
    from app.auth.registry import KeyRegistry
    from app.auth.store import PostgresKeyStore
    from app.core.database import Database
    from app.gateway import routes
    from app.gateway.usage_row import UsageRow
    from app.rag.store import Document, VectorStore

    outcome: dict = {}
    db = Database()
    await db.init(dsn=os.environ["INFERROUTE_POSTGRES_DSN"], min_size=1, max_size=2)
    await db.wait_for_background()
    outcome["migration"] = dict(db.migration)
    routes.db = db
    try:
        outcome["usage_row_added"] = await routes._insert_usage(
            UsageRow("t_previous", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003,
                     request_id="req_previous"))
        _, record = await KeyRegistry(PostgresKeyStore(db)).issue("previous", "rolling-deploy")
        outcome["key_issued"] = record.key_id
        axis = [1.0] + [0.0] * (DIM - 1)
        stored = await VectorStore(db).upsert("t_previous", "kb", [Document(id="doc-previous",
                                                                            content="kept by the previous release",
                                                                            embedding=axis)])
        outcome["rag_persisted"] = stored.persisted
        found = await VectorStore(db).query_dense("t_previous", "kb", axis, top_k=3)
        outcome["rag_found"] = [doc_id for doc_id, _ in found]
    finally:
        await db.close()
    return outcome


def main() -> int:
    try:
        print(json.dumps(asyncio.run(_steps())))
    except Exception:
        print(json.dumps({"failed": traceback.format_exc(limit=8)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
