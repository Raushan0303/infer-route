"""python -m app.admin ledger reset: set a tenant's spend and token counters to usage_log plus running calls' holds.

The change is in Redis and its audit entry in the key store, so no
transaction covers both. The entry goes first, with what each counter had
and what it is set to: a reset that then fails has a record, and one without
a record is never made.
"""
from datetime import datetime, timezone

from app.auth.audit import Actor, AuditEntry
from app.auth.registry import KeyRegistry
from app.auth.store import (
    _INSERT_AUDIT,
    JsonFileKeyStore,
    KeyStore,
    PostgresKeyStore,
    _append_audit,
    _audit_args,
)
from app.budget.rebuild import spent_in_log, tokens_in_log
from app.budget.reset import Counter, Planned, SpendCounter, TokenCounter, plan_reset, spend_scopes
from app.gateway.tenancy import tenant_id_for_name
from app.ratelimit.quota import quota_counters


class UnknownTenantOrKey(ValueError):
    """Nothing to reset: a typed name that no key or plan has."""


async def reset(registry: KeyRegistry, redis, tenant: str, key_id: str | None, *, actor: Actor, wait_s: float,
                dry_run: bool) -> dict:
    """Reset the counters of `tenant` and of its active keys (with `key_id`, of that key alone); what was done."""
    planned = await plan_reset(await _counters(registry, redis, tenant, key_id), wait_s=wait_s)
    done = {"tenant": tenant, "tenant_id": tenant_id_for_name(tenant), "dry_run": dry_run}
    if dry_run:
        return {**done, "counters": [plan.to_dict() for plan in planned]}
    await _audit(registry.store, _entry(actor, tenant, key_id, planned))
    return {**done, "counters": [await plan.apply() for plan in planned]}


async def _counters(registry: KeyRegistry, redis, tenant: str, key_id: str | None) -> list[Counter]:
    keys = [record.key_id for record in await registry.keys(tenant) if not record.is_revoked]
    if key_id is not None and key_id not in keys:
        raise UnknownTenantOrKey(f"tenant {tenant!r} has no active key {key_id!r}")
    if not keys and await registry.tenant_policy(tenant) is None:
        raise UnknownTenantOrKey(f"no tenant {tenant!r}")
    tenant_id = tenant_id_for_name(tenant)
    wanted = [key_id] if key_id else [None, *keys]
    spend: list[Counter] = [SpendCounter(redis, scope, spent_in_log) for scope in spend_scopes(tenant_id, keys)
                            if scope.key_id in wanted]
    tokens: list[Counter] = [TokenCounter(redis, counter, tokens_in_log) for key in wanted
                             for counter in quota_counters(tenant_id, key)]
    return spend + tokens


def _entry(actor: Actor, tenant: str, key_id: str | None, planned: list[Planned]) -> AuditEntry:
    return AuditEntry(datetime.now(timezone.utc), actor.name, "ledger.reset", tenant=tenant, subject=key_id,
                      request_id=actor.request_id, detail={"counters": [plan.to_dict() for plan in planned]})


async def _audit(store: KeyStore, entry: AuditEntry) -> None:
    """Write an audit entry for a change the store itself does not make."""
    if isinstance(store, PostgresKeyStore):
        async def write(conn) -> None:
            await conn.execute(_INSERT_AUDIT, *_audit_args(entry))
        await store._transaction(write)
    elif isinstance(store, JsonFileKeyStore):
        await store._update(lambda data: _append_audit(data, entry))
    else:
        raise TypeError(f"no audit log in a {type(store).__name__}")  # never a reset without its record
