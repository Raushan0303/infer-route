"""Where key records and tenant policies live: one interface, two backends.

- JsonFileKeyStore: one JSON file, for local development and tests. The
  admin CLI and a running gateway can share it: writes are atomic (temp file
  plus rename, under a lock file) and readers pick up a changed file on their
  next lookup.
- PostgresKeyStore: the api_keys, tenant_limits, provisioning_tokens and
  audit_log tables, for production.

Both hold hashes only. Any failure to read or write is a KeyStoreError, which
the gateway turns into a 503: an unreadable registry must refuse callers, not
wave them through.

Every change is written with its AuditEntry in one transaction: one atomic
file replace for the JSON file, one Postgres transaction for Postgres. So a
change that cannot be audited is not made, and the audit log names exactly
the changes that were.

A deleted tenant's name is retired: no key, plan or tenant is made under it
again (TenantDeleted). A tenant's id is derived from its name, and its
usage_log rows and spend counters outlive it, so a new tenant under the same
name would read the old one's billing history and inherit its spend. A name
that held nothing (no key, plan, row or usage_log row: a typo, or a DELETE
sent before the tenant was made) is not retired, since there is nothing to
inherit and a retirement cannot be undone.
"""
import asyncio
import fcntl
import json
import logging
import os
import secrets
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

from app.auth.audit import AuditEntry
from app.auth.keys import KeyRecord, Limits, ProvisioningToken, TenantPolicy
from app.auth.tenant_data import delete_tenant_rows, has_usage_rows
from app.core.database import POOL_ACQUIRE_TIMEOUT_S

logger = logging.getLogger("inferroute")

_FILE_VERSION = 1


class KeyStoreError(RuntimeError):
    """The key registry could not be read or written."""


class TenantDeleted(ValueError):
    """A change under the name of a deleted tenant, which is never reused. Nothing was changed."""

    def __init__(self, tenant: str):
        super().__init__(f"the tenant {tenant!r} was deleted, and its name is not reused: choose another name")
        self.tenant = tenant


@dataclass(frozen=True)
class TenantDeletion:
    """What deleting a tenant removed from the store."""

    key_hashes: tuple[str, ...]  # for the authenticator to forget its cached lookups
    had_plan: bool
    rows: dict[str, int] = field(default_factory=dict)  # table -> rows deleted, when the store holds them
    retired: bool = False  # the name is retired (now or by an earlier deletion): never used again

    @property
    def removed_anything(self) -> bool:
        return bool(self.key_hashes or self.had_plan or any(self.rows.values()))


@dataclass(frozen=True)
class KeyFileContents:
    """Everything a JSON key file holds: what `python -m app.admin keys import-json` copies into Postgres."""

    keys: tuple[KeyRecord, ...]
    tenants: tuple[TenantPolicy, ...]
    provisioning_tokens: tuple[ProvisioningToken, ...]
    deleted_tenants: tuple[tuple[str, datetime], ...]  # (name, deleted_at)
    audit: tuple[AuditEntry, ...]


class KeyStore(Protocol):
    # True when the store deletes a tenant's documents, routing configs and
    # feedback (in Postgres) in the same transaction as its keys.
    deletes_tenant_rows: bool

    async def add_key(self, record: KeyRecord, audit: AuditEntry) -> None: ...

    async def find_by_hash(self, key_hash: str) -> KeyRecord | None: ...

    async def find_key(self, key_id: str) -> KeyRecord | None: ...

    async def list_keys(self, tenant: str | None = None) -> list[KeyRecord]: ...

    async def key_hashes(self, limit: int) -> list[str]:
        """The hashes of the newest `limit` keys not revoked, newest first."""
        ...

    async def revoke_key(self, key_id: str, revoked_at: datetime, audit: AuditEntry) -> KeyRecord | None:
        """The key, revoked (an earlier revocation time is kept), or None if no such key."""
        ...

    async def rotate_key(self, key_id: str, replacement: KeyRecord, old_expires_at: datetime, now: datetime,
                         audit: AuditEntry) -> KeyRecord | None:
        """Add `replacement` and make the old key expire at `old_expires_at` (or sooner, if it already would).

        Returns the old key as changed, or None (and changes nothing) when it
        is missing, revoked or expired at `now`.
        """
        ...

    async def get_tenant(self, tenant: str) -> TenantPolicy | None: ...

    async def set_tenant(self, policy: TenantPolicy, audit: AuditEntry) -> None: ...

    async def create_tenant(self, policy: TenantPolicy, audit: AuditEntry) -> bool:
        """Store a new tenant's policy. False, and nothing changed, if the tenant has one."""
        ...

    async def list_tenants(self) -> list[TenantPolicy]: ...

    async def delete_tenant(self, tenant: str, tenant_id: str, audit: AuditEntry, *,
                            left_records: bool = False) -> TenantDeletion:
        """Remove the tenant's keys and plan (and, with deletes_tenant_rows, its rows) with the audit entry.

        The name is retired if the tenant left anything: something removed
        here, or `left_records` (rows deleted before this call, or usage_log
        rows, as the caller found them).
        """
        ...

    async def add_provisioning_token(self, token: ProvisioningToken, audit: AuditEntry) -> None: ...

    async def find_provisioning_token(self, token_hash: str) -> ProvisioningToken | None: ...

    async def list_provisioning_tokens(self) -> list[ProvisioningToken]: ...

    async def revoke_provisioning_token(self, token_id: str, revoked_at: datetime,
                                        audit: AuditEntry) -> ProvisioningToken | None: ...

    async def list_audit(self, tenant: str | None = None, limit: int = 100) -> list[AuditEntry]:
        """The newest `limit` entries, newest first; only `tenant`'s when it is given."""
        ...


# --------------------------------------------------------------------------
# JSON file
# --------------------------------------------------------------------------


class JsonFileKeyStore:
    """The audit log is a list in the same file, written in the same atomic replace as the change it records."""

    deletes_tenant_rows = False

    def __init__(self, path: str | os.PathLike):
        self._path = Path(path)
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._signature: tuple | None = None
        self._by_hash: dict[str, KeyRecord] = {}
        self._tenants: dict[str, TenantPolicy] = {}
        self._tokens_by_hash: dict[str, ProvisioningToken] = {}
        self._audit: list[AuditEntry] = []

    async def add_key(self, record: KeyRecord, audit: AuditEntry) -> None:
        def add(data: dict) -> None:
            _refuse_deleted(data, record.tenant)
            if any(k["key_id"] == record.key_id or k["key_hash"] == record.key_hash for k in data["keys"]):
                raise KeyStoreError("a key with this id or hash already exists")
            data["keys"].append(record.to_stored())
            _append_audit(data, audit)

        await self._update(add)

    async def find_by_hash(self, key_hash: str) -> KeyRecord | None:
        self._refresh()
        return self._by_hash.get(key_hash)

    async def find_key(self, key_id: str) -> KeyRecord | None:
        self._refresh()
        return next((r for r in self._by_hash.values() if r.key_id == key_id), None)

    async def list_keys(self, tenant: str | None = None) -> list[KeyRecord]:
        self._refresh()
        records = sorted(self._by_hash.values(), key=lambda r: r.created_at)
        return [r for r in records if tenant is None or r.tenant == tenant]

    async def key_hashes(self, limit: int) -> list[str]:
        return [r.key_hash for r in reversed(await self.list_keys()) if not r.is_revoked][:limit]

    async def revoke_key(self, key_id: str, revoked_at: datetime, audit: AuditEntry) -> KeyRecord | None:
        found: list[KeyRecord] = []

        def revoke(data: dict) -> None:
            for entry in data["keys"]:
                if entry["key_id"] == key_id:
                    entry["revoked_at"] = entry.get("revoked_at") or revoked_at.isoformat()
                    found.append(KeyRecord.from_dict(entry))
                    _append_audit(data, audit.for_tenant(entry["tenant"]))

        await self._update(revoke)
        return found[0] if found else None

    async def rotate_key(self, key_id: str, replacement: KeyRecord, old_expires_at: datetime, now: datetime,
                         audit: AuditEntry) -> KeyRecord | None:
        found: list[KeyRecord] = []

        def rotate(data: dict) -> None:
            entry = next((e for e in data["keys"] if e["key_id"] == key_id), None)
            if entry is None or not KeyRecord.from_dict(entry).is_active(now):
                return
            current = _parse_iso(entry.get("expires_at"))
            entry["expires_at"] = min(old_expires_at, current).isoformat() if current else old_expires_at.isoformat()
            data["keys"].append(replacement.to_stored())
            found.append(KeyRecord.from_dict(entry))
            _append_audit(data, audit)

        await self._update(rotate)
        return found[0] if found else None

    async def get_tenant(self, tenant: str) -> TenantPolicy | None:
        self._refresh()
        return self._tenants.get(tenant)

    async def set_tenant(self, policy: TenantPolicy, audit: AuditEntry) -> None:
        def set_policy(data: dict) -> None:
            _refuse_deleted(data, policy.tenant)
            data["tenants"] = [t for t in data["tenants"] if t["tenant"] != policy.tenant]
            data["tenants"].append(policy.to_stored())
            _append_audit(data, audit)

        await self._update(set_policy)

    async def create_tenant(self, policy: TenantPolicy, audit: AuditEntry) -> bool:
        created: list[bool] = []

        def create(data: dict) -> None:
            _refuse_deleted(data, policy.tenant)
            if any(t["tenant"] == policy.tenant for t in data["tenants"]):
                return
            data["tenants"].append(policy.to_stored())
            _append_audit(data, audit)
            created.append(True)

        await self._update(create)
        return bool(created)

    async def list_tenants(self) -> list[TenantPolicy]:
        self._refresh()
        return sorted(self._tenants.values(), key=lambda p: p.tenant)

    async def delete_tenant(self, tenant: str, tenant_id: str, audit: AuditEntry, *,
                            left_records: bool = False) -> TenantDeletion:
        removed: list[TenantDeletion] = []

        def delete(data: dict) -> None:
            hashes = tuple(k["key_hash"] for k in data["keys"] if k["tenant"] == tenant)
            had_plan = any(t["tenant"] == tenant for t in data["tenants"])
            data["keys"] = [k for k in data["keys"] if k["tenant"] != tenant]
            data["tenants"] = [t for t in data["tenants"] if t["tenant"] != tenant]
            deleted = data.setdefault("deleted_tenants", [])
            retired = any(t["tenant"] == tenant for t in deleted)
            if not retired and (hashes or had_plan or left_records):
                deleted.append({"tenant": tenant, "deleted_at": audit.at.isoformat()})
                retired = True
            deletion = TenantDeletion(hashes, had_plan, retired=retired)
            _append_audit(data, _deletion_audit(audit, deletion))
            removed.append(deletion)

        await self._update(delete)
        return removed[0]

    async def add_provisioning_token(self, token: ProvisioningToken, audit: AuditEntry) -> None:
        def add(data: dict) -> None:
            tokens = data.setdefault("provisioning_tokens", [])
            if any(t["token_id"] == token.token_id or t["token_hash"] == token.token_hash for t in tokens):
                raise KeyStoreError("a provisioning token with this id or hash already exists")
            tokens.append(token.to_dict(include_hash=True))
            _append_audit(data, audit)

        await self._update(add)

    async def find_provisioning_token(self, token_hash: str) -> ProvisioningToken | None:
        self._refresh()
        return self._tokens_by_hash.get(token_hash)

    async def list_provisioning_tokens(self) -> list[ProvisioningToken]:
        self._refresh()
        return sorted(self._tokens_by_hash.values(), key=lambda t: t.created_at)

    async def revoke_provisioning_token(self, token_id: str, revoked_at: datetime,
                                        audit: AuditEntry) -> ProvisioningToken | None:
        found: list[ProvisioningToken] = []

        def revoke(data: dict) -> None:
            for entry in data.setdefault("provisioning_tokens", []):
                if entry["token_id"] == token_id:
                    entry["revoked_at"] = entry.get("revoked_at") or revoked_at.isoformat()
                    found.append(ProvisioningToken.from_dict(entry))
                    _append_audit(data, audit)

        await self._update(revoke)
        return found[0] if found else None

    async def list_audit(self, tenant: str | None = None, limit: int = 100) -> list[AuditEntry]:
        self._refresh()
        entries = [e for e in reversed(self._audit) if tenant is None or e.tenant == tenant]
        return entries[:limit]

    # -- reading ------------------------------------------------------------

    def contents(self) -> KeyFileContents:
        """Everything the file holds, read now. KeyStoreError when it cannot be read or is malformed."""
        data = self._read()
        self._apply(data, None)  # parses it; the next lookup reads the file again
        try:
            deleted = tuple((t["tenant"], datetime.fromisoformat(t["deleted_at"]))
                            for t in data.get("deleted_tenants", []))
        except (KeyError, TypeError, ValueError) as e:
            raise KeyStoreError(f"the key file is malformed: {e}") from None
        return KeyFileContents(tuple(self._by_hash.values()), tuple(self._tenants.values()),
                               tuple(self._tokens_by_hash.values()), deleted, tuple(self._audit))

    def _file_signature(self) -> tuple | None:
        try:
            stat = self._path.stat()
        except FileNotFoundError:
            return None
        except OSError as e:
            raise KeyStoreError(f"cannot read the key file: {e}") from None
        return (stat.st_ino, stat.st_mtime_ns, stat.st_size)

    def _refresh(self) -> None:
        """Reload when the file changed since the last read (another process may have written it)."""
        signature = self._file_signature()
        if signature != self._signature:
            self._apply(self._read() if signature else _empty(), signature)

    def _read(self) -> dict:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            return _empty()
        except (OSError, ValueError) as e:
            raise KeyStoreError(f"cannot read the key file: {e}") from None
        if data.get("version") != _FILE_VERSION:
            raise KeyStoreError(f"unsupported key file version {data.get('version')!r}")
        return data

    def _apply(self, data: dict, signature: tuple | None) -> None:
        try:
            records = [KeyRecord.from_dict(entry) for entry in data["keys"]]
            tenants = [TenantPolicy.from_dict(entry) for entry in data["tenants"]]
            # A file written before provisioning tokens and the audit log has neither list.
            tokens = [ProvisioningToken.from_dict(entry) for entry in data.get("provisioning_tokens", [])]
            audit = [AuditEntry.from_dict(entry) for entry in data.get("audit", [])]
        except (KeyError, TypeError, ValueError) as e:
            raise KeyStoreError(f"the key file is malformed: {e}") from None
        self._by_hash = {r.key_hash: r for r in records}
        self._tenants = {t.tenant: t for t in tenants}
        self._tokens_by_hash = {t.token_hash: t for t in tokens}
        self._audit = audit
        self._signature = signature

    # -- writing ------------------------------------------------------------

    async def _update(self, change: Callable[[dict], None]) -> None:
        # File locks block: keep them off the event loop.
        data, signature = await asyncio.to_thread(self._locked_update, change)
        self._apply(data, signature)

    def _locked_update(self, change: Callable[[dict], None]) -> tuple[dict, tuple | None]:
        """Read, change and rewrite the file while holding the lock, so two writers never lose an update."""
        try:
            self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with open(self._lock_path, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                data = self._read()
                change(data)
                self._write(data)
                return data, self._file_signature()
        except OSError as e:
            raise KeyStoreError(f"cannot write the key file: {e}") from None

    def _write(self, data: dict) -> None:
        # A reader sees the old file or the new one, never half of one.
        temp = self._path.with_name(f".{self._path.name}.{secrets.token_hex(4)}.tmp")
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w") as out:
                json.dump(data, out, indent=2, sort_keys=True)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, self._path)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise


def _empty() -> dict:
    return {"version": _FILE_VERSION, "keys": [], "tenants": [], "provisioning_tokens": [], "audit": [],
            "deleted_tenants": []}


def _refuse_deleted(data: dict, tenant: str) -> None:
    # A file written before deletions existed has no list: nothing was deleted.
    if any(t["tenant"] == tenant for t in data.get("deleted_tenants", [])):
        raise TenantDeleted(tenant)


def _append_audit(data: dict, audit: AuditEntry) -> None:
    data.setdefault("audit", []).append(audit.to_dict())


def _parse_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _deletion_audit(audit: AuditEntry, deletion: TenantDeletion) -> AuditEntry:
    """The tenant.delete entry, with what was removed: counts only, never a hash."""
    detail = {**audit.detail, "keys": len(deletion.key_hashes), "plan": deletion.had_plan, **deletion.rows,
              "retired": deletion.retired}
    return AuditEntry(audit.at, audit.actor, audit.action, audit.tenant, audit.subject, audit.request_id, detail)


# --------------------------------------------------------------------------
# Postgres
# --------------------------------------------------------------------------

_KEY_COLUMNS = ("key_id, key_hash, tenant, name, created_at, revoked_at, limits, allowed_models, expires_at, scopes, "
                "mcp_tools")
_INSERT_KEY = f"INSERT INTO api_keys ({_KEY_COLUMNS}) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $10, $11)"
# The plan's MCP grant and its semantic cache are columns of their own, beside "limits" (keys.py STORED_APART).
_TENANT_COLUMNS = "tenant, limits, updated_at, mcp_tools, semantic_cache"
_TOKEN_COLUMNS = "token_id, token_hash, name, tenant_prefix, scopes, created_at, expires_at, revoked_at"
_AUDIT_COLUMNS = "at, actor, action, tenant, subject, request_id, detail"
_INSERT_AUDIT = f"INSERT INTO audit_log ({_AUDIT_COLUMNS}) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)"


# Changes under one tenant name and its deletion take this transaction lock
# first, so each sees the other's result: a key issued while the tenant is
# being deleted is either deleted with it or refused. The two-key form has
# its own lock space, apart from the migration's and the purge's one-key locks.
_TENANT_LOCK_CLASS = 7349004


async def _lock_live_tenant(conn, tenant: str) -> None:
    """Hold `tenant`'s lock to the end of the transaction; TenantDeleted if its name is retired."""
    await conn.execute("SELECT pg_advisory_xact_lock($1, hashtext($2))", _TENANT_LOCK_CLASS, tenant)
    # A statement of its own, after the lock: under READ COMMITTED it sees a deletion committed meanwhile.
    if await conn.fetchrow("SELECT 1 FROM deleted_tenants WHERE tenant = $1", tenant):
        raise TenantDeleted(tenant)


async def _retire_if_used(conn, tenant: str, tenant_id: str, at: datetime, *, used: bool) -> bool:
    """Retire `tenant`'s name if it was used (`used`, or a usage_log row); whether it is retired now."""
    if used or await has_usage_rows(conn, tenant_id):
        await conn.execute("INSERT INTO deleted_tenants (tenant, deleted_at) VALUES ($1, $2) "
                           "ON CONFLICT (tenant) DO NOTHING", tenant, at)
        return True
    return bool(await conn.fetchrow("SELECT 1 FROM deleted_tenants WHERE tenant = $1", tenant))


def _key_args(record: KeyRecord) -> tuple:
    return (record.key_id, record.key_hash, record.tenant, record.name, record.created_at, record.revoked_at,
            json.dumps(record.limits.stored_dict()), list(record.allowed_models), record.expires_at,
            list(record.scopes) if record.scopes is not None else None, record.limits.stored_mcp_tools)


def _audit_args(audit: AuditEntry) -> tuple:
    return (audit.at, audit.actor, audit.action, audit.tenant, audit.subject, audit.request_id,
            json.dumps(audit.detail))


class PostgresKeyStore:
    """The api_keys, tenant_limits, provisioning_tokens and audit_log tables (created by app/core/database.py)."""

    deletes_tenant_rows = True

    def __init__(self, database):
        self._db = database

    async def add_key(self, record: KeyRecord, audit: AuditEntry) -> None:
        async def add(conn) -> None:
            await _lock_live_tenant(conn, record.tenant)
            await conn.execute(_INSERT_KEY, *_key_args(record))
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit))

        await self._transaction(add)

    async def find_by_hash(self, key_hash: str) -> KeyRecord | None:
        row = await self._fetchrow(f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE key_hash = $1", key_hash)
        return _key_from_row(row) if row else None

    async def find_key(self, key_id: str) -> KeyRecord | None:
        row = await self._fetchrow(f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE key_id = $1", key_id)
        return _key_from_row(row) if row else None

    async def list_keys(self, tenant: str | None = None) -> list[KeyRecord]:
        if tenant is None:
            rows = await self._fetch(f"SELECT {_KEY_COLUMNS} FROM api_keys ORDER BY created_at")
        else:
            rows = await self._fetch(
                f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE tenant = $1 ORDER BY created_at", tenant)
        return [_key_from_row(row) for row in rows]

    async def key_hashes(self, limit: int) -> list[str]:
        rows = await self._fetch(
            "SELECT key_hash FROM api_keys WHERE revoked_at IS NULL ORDER BY created_at DESC LIMIT $1", limit)
        return [row["key_hash"] for row in rows]

    async def revoke_key(self, key_id: str, revoked_at: datetime, audit: AuditEntry) -> KeyRecord | None:
        async def revoke(conn) -> KeyRecord | None:
            row = await conn.fetchrow(
                f"UPDATE api_keys SET revoked_at = COALESCE(revoked_at, $2) WHERE key_id = $1 "
                f"RETURNING {_KEY_COLUMNS}", key_id, revoked_at)
            if row is None:
                return None
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit.for_tenant(row["tenant"])))
            return _key_from_row(row)

        return await self._transaction(revoke)

    async def rotate_key(self, key_id: str, replacement: KeyRecord, old_expires_at: datetime, now: datetime,
                         audit: AuditEntry) -> KeyRecord | None:
        async def rotate(conn) -> KeyRecord | None:
            await _lock_live_tenant(conn, replacement.tenant)
            # The conditions are checked under the row's lock: a revoke that
            # lands first leaves nothing to rotate, and no replacement is made.
            row = await conn.fetchrow(
                f"UPDATE api_keys SET expires_at = LEAST(COALESCE(expires_at, $2), $2) WHERE key_id = $1 "
                f"AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > $3) RETURNING {_KEY_COLUMNS}",
                key_id, old_expires_at, now)
            if row is None:
                return None
            await conn.execute(_INSERT_KEY, *_key_args(replacement))
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit))
            return _key_from_row(row)

        return await self._transaction(rotate)

    async def get_tenant(self, tenant: str) -> TenantPolicy | None:
        row = await self._fetchrow(f"SELECT {_TENANT_COLUMNS} FROM tenant_limits WHERE tenant = $1", tenant)
        return _tenant_from_row(row) if row else None

    async def set_tenant(self, policy: TenantPolicy, audit: AuditEntry) -> None:
        async def set_policy(conn) -> None:
            await _lock_live_tenant(conn, policy.tenant)
            await conn.execute(
                f"""INSERT INTO tenant_limits ({_TENANT_COLUMNS}) VALUES ($1, $2::jsonb, $3, $4, $5)
                   ON CONFLICT (tenant) DO UPDATE SET limits = EXCLUDED.limits, updated_at = EXCLUDED.updated_at,
                   mcp_tools = EXCLUDED.mcp_tools, semantic_cache = EXCLUDED.semantic_cache""",
                policy.tenant, json.dumps(policy.limits.stored_dict()), policy.updated_at,
                policy.limits.stored_mcp_tools, policy.limits.semantic_cache,
            )
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit))

        await self._transaction(set_policy)

    async def create_tenant(self, policy: TenantPolicy, audit: AuditEntry) -> bool:
        async def create(conn) -> bool:
            await _lock_live_tenant(conn, policy.tenant)
            created = await conn.fetchrow(
                f"""INSERT INTO tenant_limits ({_TENANT_COLUMNS}) VALUES ($1, $2::jsonb, $3, $4, $5)
                   ON CONFLICT (tenant) DO NOTHING RETURNING tenant""",
                policy.tenant, json.dumps(policy.limits.stored_dict()), policy.updated_at,
                policy.limits.stored_mcp_tools, policy.limits.semantic_cache)
            if created is None:
                return False
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit))
            return True

        return await self._transaction(create)

    async def list_tenants(self) -> list[TenantPolicy]:
        rows = await self._fetch(f"SELECT {_TENANT_COLUMNS} FROM tenant_limits ORDER BY tenant")
        return [_tenant_from_row(row) for row in rows]

    async def delete_tenant(self, tenant: str, tenant_id: str, audit: AuditEntry, *,
                            left_records: bool = False) -> TenantDeletion:
        async def delete(conn) -> TenantDeletion:
            await conn.execute("SELECT pg_advisory_xact_lock($1, hashtext($2))", _TENANT_LOCK_CLASS, tenant)
            keys = await conn.fetch("DELETE FROM api_keys WHERE tenant = $1 RETURNING key_hash", tenant)
            plan = await conn.fetch("DELETE FROM tenant_limits WHERE tenant = $1 RETURNING tenant", tenant)
            rows = await delete_tenant_rows(conn, tenant_id)
            removed = TenantDeletion(tuple(row["key_hash"].strip() for row in keys), bool(plan), rows)
            retired = await _retire_if_used(conn, tenant, tenant_id, audit.at,
                                            used=removed.removed_anything or left_records)
            deletion = replace(removed, retired=retired)
            await conn.execute(_INSERT_AUDIT, *_audit_args(_deletion_audit(audit, deletion)))
            return deletion

        return await self._transaction(delete)

    async def add_provisioning_token(self, token: ProvisioningToken, audit: AuditEntry) -> None:
        async def add(conn) -> None:
            await conn.execute(
                f"INSERT INTO provisioning_tokens ({_TOKEN_COLUMNS}) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                token.token_id, token.token_hash, token.name, token.tenant_prefix, list(token.scopes),
                token.created_at, token.expires_at, token.revoked_at)
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit))

        await self._transaction(add)

    async def find_provisioning_token(self, token_hash: str) -> ProvisioningToken | None:
        row = await self._fetchrow(f"SELECT {_TOKEN_COLUMNS} FROM provisioning_tokens WHERE token_hash = $1",
                                   token_hash)
        return _token_from_row(row) if row else None

    async def list_provisioning_tokens(self) -> list[ProvisioningToken]:
        rows = await self._fetch(f"SELECT {_TOKEN_COLUMNS} FROM provisioning_tokens ORDER BY created_at")
        return [_token_from_row(row) for row in rows]

    async def revoke_provisioning_token(self, token_id: str, revoked_at: datetime,
                                        audit: AuditEntry) -> ProvisioningToken | None:
        async def revoke(conn) -> ProvisioningToken | None:
            row = await conn.fetchrow(
                f"UPDATE provisioning_tokens SET revoked_at = COALESCE(revoked_at, $2) WHERE token_id = $1 "
                f"RETURNING {_TOKEN_COLUMNS}", token_id, revoked_at)
            if row is None:
                return None
            await conn.execute(_INSERT_AUDIT, *_audit_args(audit))
            return _token_from_row(row)

        return await self._transaction(revoke)

    async def list_audit(self, tenant: str | None = None, limit: int = 100) -> list[AuditEntry]:
        rows = await self._fetch(
            f"SELECT {_AUDIT_COLUMNS} FROM audit_log WHERE ($1::text IS NULL OR tenant = $1) "
            f"ORDER BY id DESC LIMIT $2", tenant, limit)
        return [_audit_from_row(row) for row in rows]

    async def import_contents(self, contents: KeyFileContents, audit: AuditEntry) -> dict[str, int]:
        """Copy a JSON key file's records into Postgres, in one transaction: how many of each were new.

        The upgrade from the JSON store (an earlier image kept its keys in a
        file on its volume): without it every key was unknown to the Postgres
        store and every caller got a 401. A record Postgres has already (its
        key_id or hash, token, tenant, or the same audit entry) is left as it
        is, so a second run copies nothing twice. Hashes only, as stored.
        """
        async def copy(conn) -> dict[str, int]:
            counts = {
                "keys": await _insert_new(conn, _INSERT_KEY + " ON CONFLICT DO NOTHING",
                                          [_key_args(r) for r in contents.keys]),
                "tenants": await _insert_new(
                    conn, f"INSERT INTO tenant_limits ({_TENANT_COLUMNS}) VALUES ($1, $2::jsonb, $3, $4, $5) "
                          "ON CONFLICT (tenant) DO NOTHING",
                    [(p.tenant, json.dumps(p.limits.stored_dict()), p.updated_at, p.limits.stored_mcp_tools,
                      p.limits.semantic_cache)
                     for p in contents.tenants]),
                "provisioning_tokens": await _insert_new(
                    conn, f"INSERT INTO provisioning_tokens ({_TOKEN_COLUMNS}) VALUES ($1, $2, $3, $4, $5, $6, $7, "
                          f"$8) ON CONFLICT DO NOTHING",
                    [(t.token_id, t.token_hash, t.name, t.tenant_prefix, list(t.scopes), t.created_at, t.expires_at,
                      t.revoked_at) for t in contents.provisioning_tokens]),
                "deleted_tenants": await _insert_new(
                    conn, "INSERT INTO deleted_tenants (tenant, deleted_at) VALUES ($1, $2) "
                          "ON CONFLICT (tenant) DO NOTHING", list(contents.deleted_tenants)),
                "audit": await _insert_new(conn, _INSERT_AUDIT_UNLESS_THERE,
                                           [_audit_args(entry) for entry in contents.audit]),
            }
            await conn.execute(_INSERT_AUDIT, *_audit_args(replace(audit, detail={**audit.detail, **counts})))
            return counts

        return await self._transaction(copy)

    async def _transaction(self, work: Callable):
        """`work(conn)` inside one transaction: the change and its audit entry are kept together or not at all."""
        try:
            pool = await self._db.get_pool()
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
                async with conn.transaction():
                    return await work(conn)
        except TenantDeleted:  # the caller's mistake, refused with nothing changed
            raise
        except Exception as e:  # asyncpg, connection and backoff errors alike
            raise KeyStoreError(f"key registry change failed: {type(e).__name__}: {e}") from None

    async def _fetch(self, sql: str, *args) -> list:
        return await self._run("fetch", sql, *args)

    async def _fetchrow(self, sql: str, *args):
        return await self._run("fetchrow", sql, *args)

    async def _run(self, method: str, sql: str, *args):
        try:
            pool = await self._db.get_pool()
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
                return await getattr(conn, method)(sql, *args)
        except Exception as e:  # asyncpg, connection and backoff errors alike
            raise KeyStoreError(f"key registry query failed: {type(e).__name__}: {e}") from None


# An audit entry copied from a key file, unless an import copied it already.
_INSERT_AUDIT_UNLESS_THERE = f"""INSERT INTO audit_log ({_AUDIT_COLUMNS})
    SELECT $1::timestamptz, $2::varchar, $3::varchar, $4::varchar, $5::varchar, $6::varchar, $7::jsonb
    WHERE NOT EXISTS (
        SELECT 1 FROM audit_log WHERE at = $1 AND actor = $2 AND action = $3
        AND tenant IS NOT DISTINCT FROM $4 AND subject IS NOT DISTINCT FROM $5)"""


async def _insert_new(conn, sql: str, rows: list[tuple]) -> int:
    """Run the INSERT for each row: how many it added (a conflict adds none)."""
    added = 0
    for args in rows:
        status = await conn.execute(sql, *args)  # "INSERT 0 <rows>"
        added += int(status.rsplit(" ", 1)[-1])
    return added


def _json_column(value) -> dict:
    # asyncpg returns JSONB as text unless a codec is registered.
    return json.loads(value) if isinstance(value, str) else dict(value or {})


def _key_from_row(row) -> KeyRecord:
    return KeyRecord(
        key_id=row["key_id"], key_hash=row["key_hash"].strip(), tenant=row["tenant"], name=row["name"],
        created_at=row["created_at"], revoked_at=row["revoked_at"],
        limits=Limits.from_stored(_json_column(row["limits"]), row["mcp_tools"]),
        allowed_models=tuple(row["allowed_models"] or ()),
        expires_at=row["expires_at"],
        scopes=tuple(row["scopes"]) if row["scopes"] is not None else None,
    )


def _token_from_row(row) -> ProvisioningToken:
    return ProvisioningToken(
        token_id=row["token_id"], token_hash=row["token_hash"].strip(), name=row["name"],
        tenant_prefix=row["tenant_prefix"], scopes=tuple(row["scopes"]), created_at=row["created_at"],
        expires_at=row["expires_at"], revoked_at=row["revoked_at"],
    )


def _audit_from_row(row) -> AuditEntry:
    return AuditEntry(at=row["at"], actor=row["actor"], action=row["action"], tenant=row["tenant"],
                      subject=row["subject"], request_id=row["request_id"], detail=_json_column(row["detail"]))


def _tenant_from_row(row) -> TenantPolicy:
    limits = Limits.from_stored(_json_column(row["limits"]), row["mcp_tools"], row["semantic_cache"])
    return TenantPolicy(tenant=row["tenant"], limits=limits, updated_at=row["updated_at"])


def build_key_store(settings, database=None) -> KeyStore:
    if settings.key_store == "postgres":
        if database is None:
            from app.core.database import db as database
        return PostgresKeyStore(database)
    return JsonFileKeyStore(settings.key_store_path)
