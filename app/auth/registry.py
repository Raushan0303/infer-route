"""Key registry operations, shared by the admin CLI, the admin HTTP endpoints and the authenticator.

Every change names its Actor and is stored with an audit entry (app/auth/audit.py).
"""
from dataclasses import replace
from datetime import datetime
from typing import Callable

from app.auth.audit import LOCAL, Actor, AuditEntry
from app.auth.keys import (
    KEY_SCOPES,
    PLAN_ONLY,
    PROVISIONING_SCOPES,
    KeyRecord,
    Limits,
    ProvisioningToken,
    TenantPolicy,
    check_key_name,
    check_model_patterns,
    check_scopes,
    check_tenant_name,
    check_tenant_prefix,
    hash_api_key,
    hashes_match,
    new_api_key,
    new_key_id,
    new_provisioning_token,
    new_token_id,
    parse_expiry,
    rotation_deadline,
    utc_now,
)
from app.auth.store import KeyStore, TenantDeletion


class KeyNotActive(Exception):
    """A rotation of a key that is revoked or expired: there is nothing left to hand over."""


def _time(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


class KeyRegistry:

    def __init__(self, store: KeyStore, *, clock: Callable[[], datetime] = utc_now):
        self.store = store
        self._clock = clock

    def _audit(self, actor: Actor, action: str, *, tenant: str | None = None, subject: str | None = None,
               **detail) -> AuditEntry:
        return AuditEntry(at=self._clock(), actor=actor.name, action=action, tenant=tenant, subject=subject,
                          request_id=actor.request_id, detail=detail)

    # -- tenant keys ------------------------------------------------------------

    async def issue(self, tenant: str, name: str, *, limits: Limits | None = None, allowed_models=None,
                    expires_at=None, scopes=None, actor: Actor = LOCAL) -> tuple[str, KeyRecord]:
        """A new key and its record. The caller shows the key once; nothing keeps it.

        expires_at: an ISO-8601 time (or datetime) with a zone, in the future;
        None = never. scopes: KEY_SCOPES the key may use; None = all of them.
        """
        for limit in PLAN_ONLY:
            # A key's limits may be set by a provisioning token, which must not turn a tenant's cache on, nor store more.
            if limits is not None and getattr(limits, limit) is not None:
                raise ValueError(f"{limit} is set on a tenant's plan, not on a key")
        api_key = new_api_key()
        now = self._clock()
        record = KeyRecord(
            key_id=new_key_id(),
            tenant=check_tenant_name(tenant),
            name=check_key_name(name),
            key_hash=hash_api_key(api_key),
            created_at=now,
            limits=limits or Limits(),
            allowed_models=check_model_patterns(allowed_models),
            expires_at=parse_expiry(expires_at, now),
            scopes=check_scopes(scopes, KEY_SCOPES, what="scopes") if scopes is not None else None,
        )
        await self.store.add_key(record, self._audit(
            actor, "key.issue", tenant=record.tenant, subject=record.key_id, name=record.name,
            limits=record.limits.to_dict(), allowed_models=list(record.allowed_models),
            scopes=list(record.scopes) if record.scopes is not None else None, expires_at=_time(record.expires_at)))
        return api_key, record

    async def verify(self, api_key: str) -> KeyRecord | None:
        """The record for a presented key (revoked ones included), or None for an unknown key."""
        return await self.lookup(hash_api_key(api_key))

    async def lookup(self, key_hash: str) -> KeyRecord | None:
        record = await self.store.find_by_hash(key_hash)
        # The store matched on the hash already; the constant-time compare is
        # a second check that costs nothing and keeps a careless store honest.
        if record is None or not hashes_match(record.key_hash, key_hash):
            return None
        return record

    async def known_key_hashes(self, limit: int) -> list[str]:
        """The hashes of the newest `limit` keys not revoked, newest first."""
        return await self.store.key_hashes(limit)

    async def find_key(self, key_id: str) -> KeyRecord | None:
        return await self.store.find_key(key_id)

    async def revoke(self, key_id: str, *, actor: Actor = LOCAL) -> KeyRecord | None:
        return await self.store.revoke_key(key_id, self._clock(), self._audit(actor, "key.revoke", subject=key_id))

    async def rotate(self, key_id: str, grace_s: float, *, expires_at=None,
                     actor: Actor = LOCAL) -> tuple[str, KeyRecord, KeyRecord] | None:
        """A replacement for an active key: (new key, its record, the old record now expiring).

        The old key keeps working for `grace_s` seconds (less if it was to
        expire sooner), so a client can switch without an outage. None when
        there is no such key; KeyNotActive when it is revoked or expired.
        """
        old = await self.store.find_key(key_id)
        if old is None:
            return None
        now = self._clock()
        if not old.is_active(now):
            raise KeyNotActive(key_id)
        api_key = new_api_key()
        replacement = KeyRecord(
            key_id=new_key_id(), tenant=old.tenant, name=old.name, key_hash=hash_api_key(api_key), created_at=now,
            limits=old.limits, allowed_models=old.allowed_models, expires_at=parse_expiry(expires_at, now),
            scopes=old.scopes)
        deadline = rotation_deadline(now, grace_s, old.expires_at)
        rotated = await self.store.rotate_key(key_id, replacement, deadline, now, self._audit(
            actor, "key.rotate", tenant=old.tenant, subject=key_id, new_key_id=replacement.key_id,
            old_key_expires_at=_time(deadline), expires_at=_time(replacement.expires_at)))
        if rotated is None:  # revoked or expired since it was read
            raise KeyNotActive(key_id)
        return api_key, replacement, rotated

    async def keys(self, tenant: str | None = None) -> list[KeyRecord]:
        return await self.store.list_keys(check_tenant_name(tenant) if tenant else None)

    # -- tenants ----------------------------------------------------------------

    async def set_tenant_limits(self, tenant: str, limits: Limits, *, actor: Actor = LOCAL) -> TenantPolicy:
        policy = TenantPolicy(tenant=check_tenant_name(tenant), limits=limits, updated_at=self._clock())
        await self.store.set_tenant(policy, self._audit(actor, "tenant.set_limits", tenant=policy.tenant,
                                                         limits=limits.to_dict()))
        return policy

    async def create_tenant(self, tenant: str, *, actor: Actor = LOCAL) -> TenantPolicy | None:
        """A new tenant on the gateway's default limits, or None if it exists (its plan is left as it is)."""
        policy = TenantPolicy(tenant=check_tenant_name(tenant), limits=Limits(), updated_at=self._clock())
        created = await self.store.create_tenant(policy, self._audit(actor, "tenant.create", tenant=policy.tenant))
        return policy if created else None

    async def tenant_policy(self, tenant: str) -> TenantPolicy | None:
        return await self.store.get_tenant(tenant)

    async def tenants(self) -> list[TenantPolicy]:
        return await self.store.list_tenants()

    async def delete_tenant(self, tenant: str, tenant_id: str, *, rows: dict[str, int] | None = None,
                            left_records: bool = False, actor: Actor = LOCAL) -> TenantDeletion:
        """Remove the tenant's keys and plan. `rows`: what was already deleted elsewhere, for the audit entry.
        `left_records`: the tenant left rows elsewhere (those, or usage_log rows), so its name is retired
        even if the store holds nothing for it."""
        audit = replace(self._audit(actor, "tenant.delete", tenant=check_tenant_name(tenant)), detail=dict(rows or {}))
        return await self.store.delete_tenant(tenant, tenant_id, audit,
                                              left_records=left_records or any((rows or {}).values()))

    # -- provisioning tokens ----------------------------------------------------

    async def issue_provisioning_token(self, name, tenant_prefix, scopes, *, expires_at=None,
                                       actor: Actor = LOCAL) -> tuple[str, ProvisioningToken]:
        """A new provisioning token and its record; the token is shown once. Each argument is checked here
        (a ValueError names a bad one), so a request body's values may be passed as they came."""
        token = new_provisioning_token()
        now = self._clock()
        record = ProvisioningToken(
            token_id=new_token_id(), name=check_key_name(name), token_hash=hash_api_key(token),
            tenant_prefix=check_tenant_prefix(tenant_prefix),
            scopes=check_scopes(scopes, PROVISIONING_SCOPES, what="scopes"), created_at=now,
            expires_at=parse_expiry(expires_at, now))
        await self.store.add_provisioning_token(record, self._audit(
            actor, "provisioning_token.issue", subject=record.token_id, name=record.name,
            tenant_prefix=record.tenant_prefix, scopes=list(record.scopes), expires_at=_time(record.expires_at)))
        return token, record

    async def lookup_provisioning_token(self, token_hash: str) -> ProvisioningToken | None:
        record = await self.store.find_provisioning_token(token_hash)
        if record is None or not hashes_match(record.token_hash, token_hash):
            return None
        return record

    async def provisioning_tokens(self) -> list[ProvisioningToken]:
        return await self.store.list_provisioning_tokens()

    async def revoke_provisioning_token(self, token_id: str, *, actor: Actor = LOCAL) -> ProvisioningToken | None:
        return await self.store.revoke_provisioning_token(
            token_id, self._clock(), self._audit(actor, "provisioning_token.revoke", subject=token_id))

    # -- the audit log ----------------------------------------------------------

    async def audit(self, tenant: str | None = None, limit: int = 100) -> list[AuditEntry]:
        return await self.store.list_audit(check_tenant_name(tenant) if tenant else None, limit)
