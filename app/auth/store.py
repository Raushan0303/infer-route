"""Where key records and tenant policies live: one interface, two backends.

- JsonFileKeyStore: one JSON file, for local development and tests. The
  admin CLI and a running gateway can share it: writes are atomic (temp file
  plus rename, under a lock file) and readers pick up a changed file on their
  next lookup.
- PostgresKeyStore: the api_keys and tenant_limits tables, for production.

Both hold hashes only. Any failure to read or write is a KeyStoreError, which
the gateway turns into a 503: an unreadable registry must refuse callers, not
wave them through.
"""
import asyncio
import fcntl
import json
import logging
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

from app.auth.keys import KeyRecord, Limits, TenantPolicy

logger = logging.getLogger("inferroute")

_FILE_VERSION = 1


class KeyStoreError(RuntimeError):
    """The key registry could not be read or written."""


class KeyStore(Protocol):
    async def add_key(self, record: KeyRecord) -> None: ...

    async def find_by_hash(self, key_hash: str) -> KeyRecord | None: ...

    async def list_keys(self, tenant: str | None = None) -> list[KeyRecord]: ...

    async def revoke_key(self, key_id: str, revoked_at: datetime) -> KeyRecord | None:
        """The key, revoked (an earlier revocation time is kept), or None if no such key."""
        ...

    async def get_tenant(self, tenant: str) -> TenantPolicy | None: ...

    async def set_tenant(self, policy: TenantPolicy) -> None: ...

    async def list_tenants(self) -> list[TenantPolicy]: ...


# --------------------------------------------------------------------------
# JSON file
# --------------------------------------------------------------------------


class JsonFileKeyStore:

    def __init__(self, path: str | os.PathLike):
        self._path = Path(path)
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._signature: tuple | None = None
        self._by_hash: dict[str, KeyRecord] = {}
        self._tenants: dict[str, TenantPolicy] = {}

    async def add_key(self, record: KeyRecord) -> None:
        def add(data: dict) -> None:
            if any(k["key_id"] == record.key_id or k["key_hash"] == record.key_hash for k in data["keys"]):
                raise KeyStoreError("a key with this id or hash already exists")
            data["keys"].append(record.to_dict(include_hash=True))

        await self._update(add)

    async def find_by_hash(self, key_hash: str) -> KeyRecord | None:
        self._refresh()
        return self._by_hash.get(key_hash)

    async def list_keys(self, tenant: str | None = None) -> list[KeyRecord]:
        self._refresh()
        records = sorted(self._by_hash.values(), key=lambda r: r.created_at)
        return [r for r in records if tenant is None or r.tenant == tenant]

    async def revoke_key(self, key_id: str, revoked_at: datetime) -> KeyRecord | None:
        found: list[KeyRecord] = []

        def revoke(data: dict) -> None:
            for entry in data["keys"]:
                if entry["key_id"] == key_id:
                    entry["revoked_at"] = entry.get("revoked_at") or revoked_at.isoformat()
                    found.append(KeyRecord.from_dict(entry))

        await self._update(revoke)
        return found[0] if found else None

    async def get_tenant(self, tenant: str) -> TenantPolicy | None:
        self._refresh()
        return self._tenants.get(tenant)

    async def set_tenant(self, policy: TenantPolicy) -> None:
        def set_policy(data: dict) -> None:
            data["tenants"] = [t for t in data["tenants"] if t["tenant"] != policy.tenant]
            data["tenants"].append(policy.to_dict())

        await self._update(set_policy)

    async def list_tenants(self) -> list[TenantPolicy]:
        self._refresh()
        return sorted(self._tenants.values(), key=lambda p: p.tenant)

    # -- reading ------------------------------------------------------------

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
        except (KeyError, TypeError, ValueError) as e:
            raise KeyStoreError(f"the key file is malformed: {e}") from None
        self._by_hash = {r.key_hash: r for r in records}
        self._tenants = {t.tenant: t for t in tenants}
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
    return {"version": _FILE_VERSION, "keys": [], "tenants": []}


# --------------------------------------------------------------------------
# Postgres
# --------------------------------------------------------------------------

_KEY_COLUMNS = "key_id, key_hash, tenant, name, created_at, revoked_at, limits, allowed_models"


class PostgresKeyStore:
    """The api_keys and tenant_limits tables (created by app/core/database.py)."""

    def __init__(self, database):
        self._db = database

    async def add_key(self, record: KeyRecord) -> None:
        await self._execute(
            f"INSERT INTO api_keys ({_KEY_COLUMNS}) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8)",
            record.key_id, record.key_hash, record.tenant, record.name, record.created_at,
            record.revoked_at, json.dumps(record.limits.to_dict()), list(record.allowed_models),
        )

    async def find_by_hash(self, key_hash: str) -> KeyRecord | None:
        row = await self._fetchrow(f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE key_hash = $1", key_hash)
        return _key_from_row(row) if row else None

    async def list_keys(self, tenant: str | None = None) -> list[KeyRecord]:
        if tenant is None:
            rows = await self._fetch(f"SELECT {_KEY_COLUMNS} FROM api_keys ORDER BY created_at")
        else:
            rows = await self._fetch(
                f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE tenant = $1 ORDER BY created_at", tenant)
        return [_key_from_row(row) for row in rows]

    async def revoke_key(self, key_id: str, revoked_at: datetime) -> KeyRecord | None:
        row = await self._fetchrow(
            f"UPDATE api_keys SET revoked_at = COALESCE(revoked_at, $2) WHERE key_id = $1 RETURNING {_KEY_COLUMNS}",
            key_id, revoked_at,
        )
        return _key_from_row(row) if row else None

    async def get_tenant(self, tenant: str) -> TenantPolicy | None:
        row = await self._fetchrow("SELECT tenant, limits, updated_at FROM tenant_limits WHERE tenant = $1", tenant)
        return _tenant_from_row(row) if row else None

    async def set_tenant(self, policy: TenantPolicy) -> None:
        await self._execute(
            """INSERT INTO tenant_limits (tenant, limits, updated_at) VALUES ($1, $2::jsonb, $3)
               ON CONFLICT (tenant) DO UPDATE SET limits = EXCLUDED.limits, updated_at = EXCLUDED.updated_at""",
            policy.tenant, json.dumps(policy.limits.to_dict()), policy.updated_at,
        )

    async def list_tenants(self) -> list[TenantPolicy]:
        rows = await self._fetch("SELECT tenant, limits, updated_at FROM tenant_limits ORDER BY tenant")
        return [_tenant_from_row(row) for row in rows]

    async def _execute(self, sql: str, *args) -> None:
        await self._run("execute", sql, *args)

    async def _fetch(self, sql: str, *args) -> list:
        return await self._run("fetch", sql, *args)

    async def _fetchrow(self, sql: str, *args):
        return await self._run("fetchrow", sql, *args)

    async def _run(self, method: str, sql: str, *args):
        try:
            pool = await self._db.get_pool()
            async with pool.acquire() as conn:
                return await getattr(conn, method)(sql, *args)
        except Exception as e:  # asyncpg, connection and backoff errors alike
            raise KeyStoreError(f"key registry query failed: {type(e).__name__}: {e}") from None


def _json_column(value) -> dict:
    # asyncpg returns JSONB as text unless a codec is registered.
    return json.loads(value) if isinstance(value, str) else dict(value or {})


def _key_from_row(row) -> KeyRecord:
    return KeyRecord(
        key_id=row["key_id"], key_hash=row["key_hash"].strip(), tenant=row["tenant"], name=row["name"],
        created_at=row["created_at"], revoked_at=row["revoked_at"],
        limits=Limits.from_dict(_json_column(row["limits"])),
        allowed_models=tuple(row["allowed_models"] or ()),
    )


def _tenant_from_row(row) -> TenantPolicy:
    return TenantPolicy(tenant=row["tenant"], limits=Limits.from_dict(_json_column(row["limits"])),
                        updated_at=row["updated_at"])


def build_key_store(settings, database=None) -> KeyStore:
    if settings.key_store == "postgres":
        if database is None:
            from app.core.database import db as database
        return PostgresKeyStore(database)
    return JsonFileKeyStore(settings.key_store_path)
