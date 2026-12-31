"""A tenant's data outside the key registry, deleted when the tenant is: its rows, and its cache keys.

Kept apart from the key stores so both use the same statements: the Postgres
key store runs them in the transaction that deletes the tenant's keys, and
with the JSON key store the deletion runs them in a transaction of their own
before the key file changes (app/gateway/tenant_deletion.py).

usage_log is not here on purpose: it is the billing record, kept for
usage_retention_days and then purged with every other tenant's old rows
(app/gateway/usage_retention.py).
"""

# table -> its tenant column. rag_documents exists only where pgvector does. tenant_storage first, the order a write
# takes (app/core/tenant_storage.py): the deletion then waits for one under way, and deletes what it stored too.
TENANT_TABLES = (("tenant_storage", "tenant_id"), ("rag_documents", "tenant_id"), ("routing_configs", "tenant_id"),
                 ("feedback", "tenant_id"))


async def delete_tenant_rows(conn, tenant_id: str) -> dict[str, int]:
    """Delete `tenant_id`'s rows from each table of TENANT_TABLES that exists; how many went from each."""
    deleted: dict[str, int] = {}
    for table, column in TENANT_TABLES:
        if await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", table):
            status = await conn.execute(f"DELETE FROM {table} WHERE {column} = $1", tenant_id)
            deleted[table] = row_count(status)
    return deleted


async def has_usage_rows(conn, tenant_id: str) -> bool:
    """Whether usage_log holds a row for `tenant_id`: a billing record, which outlives the tenant, so its
    name is retired when it is deleted (app/auth/store.py) even if nothing else of it is left."""
    if not await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", "usage_log"):
        return False
    return bool(await conn.fetchval("SELECT EXISTS (SELECT 1 FROM usage_log WHERE tenant_id = $1)", tenant_id))


def row_count(status) -> int:
    """asyncpg's command tag ("DELETE 3") as a number."""
    try:
        return int(str(status).rsplit(" ", 1)[-1])
    except ValueError:
        return 0


_SCAN_BATCH = 500


async def delete_keys_matching(redis, pattern: str) -> int:
    """Delete every Redis key matching `pattern`, a batch at a time; how many went.

    SCAN, never KEYS: KEYS blocks the server for as long as it walks every
    key, and the budget ledger and rate limits may share this server.
    """
    deleted = 0
    batch: list = []
    async for key in redis.scan_iter(match=pattern, count=_SCAN_BATCH):
        batch.append(key)
        if len(batch) >= _SCAN_BATCH:
            deleted += await redis.delete(*batch)
            batch = []
    if batch:
        deleted += await redis.delete(*batch)
    return deleted
