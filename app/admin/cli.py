"""python -m app.admin: issue, list and revoke API keys, and set tenant plans.

    python -m app.admin keys create --tenant acme --name "video-studio prod" --monthly-usd 50
    python -m app.admin keys list --tenant acme
    python -m app.admin keys create --tenant acme --name ci --expires-at 2027-03-31T00:00:00+00:00 --scopes chat
    python -m app.admin keys revoke key_0123456789abcdef
    python -m app.admin keys rotate key_0123456789abcdef --grace-s 3600
    python -m app.admin keys import-json /var/lib/inferroute/keys.json
    python -m app.admin tenants set acme --monthly-usd 500 --rpm 600
    python -m app.admin tenants list
    python -m app.admin ledger reset acme --dry-run

Every command needs the admin token (INFERROUTE_ADMIN_TOKEN). It is read
from stdin with --admin-token-stdin (for scripts) or asked for at a prompt,
never taken from the command line, where `ps` and shell history would keep
it. The commands work on the key store the settings name (key_store,
key_store_path): the one the gateway reads. A new key is printed once, on
stdout; nothing stores it. Output is JSON, for people and scripts alike.
Every change is audited with the actor "cli".
"""
import argparse
import asyncio
import getpass
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TextIO

from app.auth.audit import Actor, AuditEntry
from app.auth.authenticator import admin_token_matches, token_digest
from app.auth.keys import PLAN_ONLY, Limits
from app.auth.registry import KeyNotActive, KeyRegistry
from app.auth.store import JsonFileKeyStore, KeyFileContents, KeyStoreError, PostgresKeyStore
from app.gateway.tenancy import tenant_id_for_name
from app.resilience.in_flight import large_plan_warning

# (flag, Limits field, type)
_LIMIT_FLAGS = (
    ("--rpm", "requests_per_minute", int),
    ("--daily-tokens", "daily_tokens", int),
    ("--monthly-tokens", "monthly_tokens", int),
    ("--daily-usd", "daily_usd", float),
    ("--monthly-usd", "monthly_usd", float),
    ("--max-in-flight", "max_in_flight", int),
)


CLI = Actor("cli")


class CommandFailed(Exception):
    """A command that could not be carried out; the message says why."""


def _add_limit_flags(parser: argparse.ArgumentParser) -> None:
    for flag, name, kind in _LIMIT_FLAGS:
        parser.add_argument(flag, dest=name, type=kind, metavar="N" if kind is int else "USD")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.admin",
                                     description="Manage InferRoute API keys and tenant plans.")
    parser.add_argument("--admin-token-stdin", action="store_true",
                        help="read the admin token from the first line of stdin instead of a prompt")
    groups = parser.add_subparsers(dest="group", required=True)

    keys = groups.add_parser("keys", help="API keys").add_subparsers(dest="command", required=True)
    create = keys.add_parser("create", help="issue a key; it is printed once")
    create.add_argument("--tenant", required=True)
    create.add_argument("--name", required=True, help="what the key is for, e.g. 'video-studio prod'")
    _add_limit_flags(create)
    create.add_argument("--models", help="comma-separated model names or globs the key may use (default: any)")
    create.add_argument("--expires-at", help="ISO-8601 time with a zone when the key stops working (default: never)")
    create.add_argument("--scopes", help="comma-separated: chat, embeddings, rag, mcp (default: all)")
    listing = keys.add_parser("list", help="list key records (never the keys)")
    listing.add_argument("--tenant")
    listing.add_argument("--include-revoked", action="store_true")
    revoke = keys.add_parser("revoke", help="revoke a key by its key_id")
    revoke.add_argument("key_id")
    rotate = keys.add_parser("rotate", help="issue a replacement; the old key works for the grace period")
    rotate.add_argument("key_id")
    rotate.add_argument("--grace-s", type=float, help="seconds the old key keeps working (default: the setting)")
    imports = keys.add_parser("import-json", help="copy a JSON key file's keys, plans, provisioning tokens and "
                                                  "audit log into Postgres (moving to INFERROUTE_KEY_STORE=postgres)")
    imports.add_argument("path", help="the key file, e.g. /var/lib/inferroute/keys.json on an earlier image's volume")

    tenants = groups.add_parser("tenants", help="tenant plans: limits all of a tenant's keys share")
    tenant_commands = tenants.add_subparsers(dest="command", required=True)
    plan = tenant_commands.add_parser("set", help="replace a tenant's limits (a limit not given is unset, "
                                                  "--semantic-cache and mcp_tools included)")
    plan.add_argument("tenant")
    _add_limit_flags(plan)
    plan.add_argument("--semantic-cache", action="store_true", default=None,
                      help="also answer a question with the stored answer to a similar one (default: off)")
    plan.add_argument("--rag-storage-bytes", type=int, metavar="N",
                      help="what its RAG documents may take of Postgres, and what it may write of them in an hour "
                           "(default: INFERROUTE_RAG_STORAGE_MAX_BYTES_PER_TENANT)")
    tenant_commands.add_parser("list", help="list tenant plans")

    ledgers = groups.add_parser("ledger", help="the spend and token counters the limits are checked against")
    ledger_commands = ledgers.add_subparsers(dest="command", required=True)
    reset = ledger_commands.add_parser("reset", help="set a tenant's counters, and its active keys', to what usage_log "
                                                     "has plus the holds of calls still running")
    reset.add_argument("tenant")
    reset.add_argument("--key", metavar="KEY_ID", help="only this key's counters")
    reset.add_argument("--dry-run", action="store_true", help="print what would change, and change nothing")
    reset.add_argument("--wait-s", type=float, default=5.0,
                       help="seconds a settled call's usage row may take to be written (default: 5)")
    return parser


def _limits(args: argparse.Namespace) -> Limits:
    limits = {name: getattr(args, name) for _, name, _ in _LIMIT_FLAGS}
    return Limits.from_dict(limits | {name: getattr(args, name, None) for name in PLAN_ONLY})


def _models(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def _scopes(value: str | None) -> list[str] | None:
    return None if value is None else _models(value)


def check_admin_token(configured: str, presented: str) -> None:
    if not configured:
        raise CommandFailed("INFERROUTE_ADMIN_TOKEN is not set: the admin commands are disabled")
    if not admin_token_matches(token_digest(configured), presented):
        raise CommandFailed("wrong admin token")


async def run(args: argparse.Namespace, registry: KeyRegistry, out: TextIO, err: TextIO,
              key_cache_ttl_s: float, rotation_grace_s: float = 24 * 3600) -> None:
    """Carry out one parsed command. Raises CommandFailed, ValueError or KeyStoreError."""
    command = (args.group, args.command)
    if command == ("keys", "create"):
        api_key, record = await registry.issue(args.tenant, args.name, limits=_limits(args),
                                               allowed_models=_models(args.models), expires_at=args.expires_at,
                                               scopes=_scopes(args.scopes), actor=CLI)
        _print(out, {"key": api_key, **record.to_dict(), "tenant_id": tenant_id_for_name(record.tenant)})
        err.write("Store this key now: it is not kept and cannot be shown again.\n")
    elif command == ("keys", "list"):
        records = await registry.keys(args.tenant)
        _print(out, [r.to_dict() for r in records if args.include_revoked or not r.is_revoked])
    elif command == ("keys", "rotate"):
        grace_s = rotation_grace_s if args.grace_s is None else args.grace_s
        if not 0 <= grace_s <= rotation_grace_s:
            raise CommandFailed(f"--grace-s is from 0 to {rotation_grace_s:g} seconds")
        try:
            rotated = await registry.rotate(args.key_id, grace_s, actor=CLI)
        except KeyNotActive:
            raise CommandFailed(f"key {args.key_id!r} is revoked or expired: issue a new key instead") from None
        if rotated is None:
            raise CommandFailed(f"no key {args.key_id!r}")
        api_key, record, previous = rotated
        _print(out, {"key": api_key, **record.to_dict(), "tenant_id": tenant_id_for_name(record.tenant),
                     "replaces": previous.to_dict()})
        err.write("Store this key now: it is not kept and cannot be shown again.\n")
    elif command == ("keys", "revoke"):
        record = await registry.revoke(args.key_id, actor=CLI)
        if record is None:
            raise CommandFailed(f"no key {args.key_id!r}")
        _print(out, record.to_dict())
        # Another process cannot reach the gateways' caches: they notice when
        # their cached lookup expires.
        err.write(f"Running gateways refuse this key within {key_cache_ttl_s:g}s; one that cannot reach the key store, "
                  "within its INFERROUTE_KEY_CACHE_STALE_S (10 minutes unless set): restart it to end the key now.\n")
    elif command == ("keys", "import-json"):
        _print(out, await _import_json(registry, Path(args.path)))
    elif command == ("tenants", "set"):
        policy = await registry.set_tenant_limits(args.tenant, _limits(args), actor=CLI)
        warning = large_plan_warning(policy.limits)
        _print(out, {**policy.to_dict(), "tenant_id": tenant_id_for_name(policy.tenant),
                     **({"warnings": [warning]} if warning else {})})
    elif command == ("tenants", "list"):
        _print(out, [p.to_dict() for p in await registry.tenants()])


async def _import_json(registry: KeyRegistry, path: Path) -> dict:
    """Copy the key file at `path` into the Postgres store: what was new, and what the file held."""
    if not isinstance(registry.store, PostgresKeyStore):
        raise CommandFailed("INFERROUTE_KEY_STORE is not postgres: the import copies a key file into Postgres")
    contents = await asyncio.to_thread(_read_key_file, path)
    audit = AuditEntry(datetime.now(timezone.utc), CLI.name, "keys.import", detail={"from": str(path)})
    imported = await registry.store.import_contents(contents, audit)
    held = {"keys": len(contents.keys), "tenants": len(contents.tenants),
            "provisioning_tokens": len(contents.provisioning_tokens),
            "deleted_tenants": len(contents.deleted_tenants), "audit": len(contents.audit)}
    return {"from": str(path), "imported": imported, "in_file": held}


def _read_key_file(path: Path) -> KeyFileContents:
    if not path.is_file():
        raise CommandFailed(f"no key file at {path}")
    return JsonFileKeyStore(path).contents()


def _print(out: TextIO, value) -> None:
    out.write(json.dumps(value, indent=2) + "\n")


def _read_token(args: argparse.Namespace, stdin: TextIO, prompt: Callable[[str], str]) -> str:
    return stdin.readline().strip() if args.admin_token_stdin else prompt("Admin token: ").strip()


async def _reset_ledger(args: argparse.Namespace, registry: KeyRegistry, settings, redis, out: TextIO,
                        err: TextIO) -> None:
    """Reset a tenant's counters in the Redis the gateway checks limits against (`redis`, or the settings')."""
    from app.admin.ledger import reset
    from app.core.redis_store import redis_client
    if not 0 <= args.wait_s <= 600:
        raise CommandFailed("--wait-s is from 0 to 600 seconds")
    client = redis or redis_client(settings.ledger_redis_url or settings.redis_url, name="ledger")
    try:
        done = await reset(registry, client, args.tenant, args.key, actor=CLI, wait_s=args.wait_s,
                           dry_run=args.dry_run)
    except (CommandFailed, ValueError, KeyStoreError):
        raise
    except Exception as e:  # the type alone: a connection error may quote an address with its password
        raise CommandFailed(f"Redis or usage_log could not be used ({type(e).__name__}): run it again, "
                            "a reset that stopped midway changed only some counters") from None
    finally:
        if redis is None:
            await client.aclose()
    _print(out, done)
    if args.dry_run:
        err.write("Nothing was changed (--dry-run).\n")


async def _run_with_store(args, settings, registry, out, err, redis=None) -> None:
    # A reset reads usage_log whichever store keeps the keys.
    owns_database = registry is None and (settings.key_store == "postgres" or args.group == "ledger")
    if registry is None:
        from app.auth.setup import build_key_registry
        from app.core.database import db
        registry = build_key_registry(settings, db)
    try:
        if args.group == "ledger":
            await _reset_ledger(args, registry, settings, redis, out, err)
        else:
            await run(args, registry, out, err, settings.key_cache_ttl_s, settings.key_rotation_grace_s)
    finally:
        if owns_database:
            from app.core.database import db
            await db.close()


def main(argv: list[str] | None = None, *, stdin: TextIO | None = None, stdout: TextIO | None = None,
         stderr: TextIO | None = None, settings=None, registry: KeyRegistry | None = None, redis=None,
         prompt: Callable[[str], str] = getpass.getpass) -> int:
    """Exit status: 0 done, 1 refused or failed, 2 bad usage."""
    stdin, stdout, stderr = stdin or sys.stdin, stdout or sys.stdout, stderr or sys.stderr
    if settings is None:
        from app.core.config import settings
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:  # argparse has printed the usage
        return int(e.code or 0)
    try:
        check_admin_token(settings.admin_token, _read_token(args, stdin, prompt))
        asyncio.run(_run_with_store(args, settings, registry, stdout, stderr, redis))
    except (CommandFailed, ValueError) as e:
        stderr.write(f"error: {e}\n")
        return 1
    except KeyStoreError as e:
        stderr.write(f"error: the key store failed: {e}\n")
        return 1
    return 0
