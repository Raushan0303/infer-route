"""Deleting a tenant: its keys, plan, documents, routing configs, feedback and caches, at once (SEC-G11).

What stays: its usage_log rows, the billing record, kept usage_retention_days
and then purged with every tenant's old rows (app/gateway/usage_retention.py);
its budget and quota counters, which end with their day and month; and the
audit log, which records the deletion itself.

The order makes a failure safe to retry, and DELETE is idempotent:
1. The rows in Postgres and the key registry. With the Postgres key store
   this is one transaction with the audit entry. With the JSON key store the
   rows go first, in a transaction of their own, then the key file (with its
   audit entry): a failure between the two leaves keys that still work and
   no documents, and the retry finishes. Postgres out of reach is a 503 with
   nothing changed, since "deleted" must mean the documents are gone.
2. This process's memory (the authenticator's cached lookups, RAG documents,
   feedback, routing configs). Other instances hold their own copies until
   their caches expire (key lookups: key_cache_ttl_s) or they restart. (One
   that cannot reach Postgres goes on serving the keys it knows for up to
   key_cache_stale_s, 10 minutes, but only for calls that store none of this:
   middleware.py STALE_KEY_PATHS. Restart it to end them now.) Until
   then an instance with a key cached still serves it, and what it writes
   meanwhile (RAG upserts, feedback; routing configs the admin writes) lands
   after the deletion, as can a write it admitted just before its lookup
   expired and is still running. Every such write runs under one deadline,
   tenant_write_deadline_s from the moment its key was checked
   (app/gateway/write_deadline.py): its body, its embedding call and its
   store transaction together, cancelled and rolled back past it. So the
   last of them has committed by key_cache_ttl_s + tenant_write_deadline_s
   after the deletion (+ COMMIT_MARGIN_S), and a second DELETE sent after the
   reply's repeat_after_s removes them too. No one can read them meanwhile:
   the name is retired with the deletion (app/auth/store.py TenantDeleted),
   so no new key reaches them.
3. The Redis caches. A Redis failure here is a 503 that asks for a retry; the
   keys are already gone, so nothing can be served from the caches meanwhile
   except to requests already in flight.
"""
import logging
from dataclasses import dataclass, field

from app.auth.audit import Actor
from app.auth.registry import KeyRegistry
from app.auth.tenant_data import delete_tenant_rows, has_usage_rows
from app.core.config import settings
from app.core.database import db as default_database
from app.gateway.tenancy import tenant_id_for_name

logger = logging.getLogger("inferroute")

# A write's deadline stops it from sending a COMMIT after it, but a COMMIT
# sent just before is applied by Postgres just after: milliseconds, unless
# Postgres itself stalls then. This covers that, and the event loop's own lag
# in running the deadline's cancellation.
COMMIT_MARGIN_S = 5.0


def repeat_deletion_after_s() -> float:
    """When a repeated DELETE removes every write another instance let in from a key it had cached.

    An instance lets a write in on a cached lookup for at most
    key_cache_ttl_s after the deletion (the entry's age counts from before
    its lookup began), and each write it lets in ends within
    tenant_write_deadline_s of its key check (app/gateway/write_deadline.py).
    That holds without Postgres too: an instance cut off from it serves a key
    it knew for up to key_cache_stale_s, but only for calls that write none
    of the data deleted here. Not covered: a reply a chat or a RAG query
    caches in Redis afterwards, which no key can read (the name is retired)
    and which expires with its cache's TTL.
    """
    return settings.key_cache_ttl_s + settings.tenant_write_deadline_s + COMMIT_MARGIN_S


class TenantDataUnavailable(Exception):
    """Postgres, which holds the tenant's documents, routing configs and feedback, could not be reached."""


class CachePurgeFailed(Exception):
    """The tenant's data is deleted, but its cached replies could not all be removed from Redis."""

    def __init__(self, summary: dict):
        super().__init__("cache purge failed")
        self.summary = summary


@dataclass
class DeletionSummary:
    tenant: str
    tenant_id: str
    keys: int = 0
    plan: bool = False
    rows: dict[str, int] = field(default_factory=dict)
    memory: dict[str, int] = field(default_factory=dict)
    cache_keys: int = 0
    retired: bool = False  # the name is never used again; False when the tenant left nothing behind
    # Other instances may serve a cached key for key_cache_ttl_s, and finish a
    # write they admitted then, within its deadline; a DELETE sent again after
    # this removes it.
    repeat_after_s: float = field(default_factory=repeat_deletion_after_s)

    def to_dict(self) -> dict:
        return {"tenant": self.tenant, "tenant_id": self.tenant_id, "deleted": True, "keys": self.keys,
                "plan": self.plan, "rows": self.rows, "memory": self.memory, "cache_keys": self.cache_keys,
                "retired": self.retired, "repeat_after_s": self.repeat_after_s,
                "kept": ["usage_log (the billing record, until usage_retention_days)", "audit_log"]}


async def delete_tenant(state, registry: KeyRegistry, authenticator, tenant: str, actor: Actor) -> DeletionSummary:
    """Delete `tenant`'s data everywhere this gateway keeps it. Raises TenantDataUnavailable, KeyStoreError
    (nothing changed) or CachePurgeFailed (all but caches deleted)."""
    tenant_id = tenant_id_for_name(tenant)
    rows, has_usage = ({}, False) if registry.store.deletes_tenant_rows else await _delete_rows(state, tenant_id)
    deletion = await registry.delete_tenant(tenant, tenant_id, rows=rows, left_records=has_usage, actor=actor)
    for key_hash in deletion.key_hashes:
        authenticator.forget(key_hash)
    summary = DeletionSummary(tenant, tenant_id, keys=len(deletion.key_hashes), plan=deletion.had_plan,
                              rows=rows or deletion.rows, memory=_forget_in_memory(state, tenant_id),
                              retired=deletion.retired)
    try:
        summary.cache_keys = await _purge_caches(state, tenant_id)
    except Exception as e:
        logger.error("Tenant %s deleted, but its caches could not be purged: %s: %s", tenant, type(e).__name__, e)
        raise CachePurgeFailed(summary.to_dict()) from None
    logger.info("Deleted tenant %s: %d keys, rows %s", tenant, summary.keys, summary.rows)
    return summary


async def _delete_rows(state, tenant_id: str) -> tuple[dict[str, int], bool]:
    """The rows deleted per table, and whether usage_log holds rows for the tenant (which retire its name)."""
    database = getattr(state, "db", None) or default_database
    try:
        pool = await database.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                return await delete_tenant_rows(conn, tenant_id), await has_usage_rows(conn, tenant_id)
    except Exception as e:
        raise TenantDataUnavailable(f"{type(e).__name__}: {e}") from None


def _forget_in_memory(state, tenant_id: str) -> dict[str, int]:
    forgotten = {}
    rag_service = getattr(state, "rag_service", None)
    if rag_service is not None:
        forgotten["rag_documents"] = rag_service.forget_tenant_documents(tenant_id)
    feedback_store = getattr(state, "feedback_store", None)
    if feedback_store is not None:
        forgotten["feedback"] = feedback_store.forget_tenant(tenant_id)
    return forgotten


async def _purge_caches(state, tenant_id: str) -> int:
    deleted = 0
    cache_pipeline = getattr(state, "cache_pipeline", None)
    if cache_pipeline is not None:
        deleted += await cache_pipeline.forget_tenant(tenant_id)
    rag_service = getattr(state, "rag_service", None)
    if rag_service is not None:
        deleted += await rag_service.forget_tenant_cache(tenant_id)
    config_registry = getattr(state, "config_registry", None)
    if config_registry is not None:
        deleted += await config_registry.forget_tenant(tenant_id)
    return deleted
