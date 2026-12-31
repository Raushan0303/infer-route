"""Moving from the JSON key store to Postgres keeps every key: `python -m app.admin keys import-json`.

An earlier image kept its keys in /var/lib/inferroute/keys.json on its volume. This image uses the Postgres
store, which never reads that file, so without an import every caller got a 401. Skipped without
INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import io
import json

import pytest

from app.admin.cli import build_parser, run
from app.auth.keys import Limits, hash_api_key
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, PostgresKeyStore, TenantDeleted
from app.gateway.tenancy import tenant_id_for_name
from tests.postgres_server import migrated


async def _a_key_file(path) -> tuple[KeyRegistry, str, str]:
    """A JSON store as an earlier image left it: two keys (one revoked), a plan, a token, a deleted tenant."""
    registry = KeyRegistry(JsonFileKeyStore(path))
    api_key, _ = await registry.issue("acme", "video-studio prod", limits=Limits(monthly_usd=50.0, mcp_tools=("search",)))
    _, revoked = await registry.issue("acme", "old")
    await registry.revoke(revoked.key_id)
    await registry.set_tenant_limits("acme", Limits(requests_per_minute=600, mcp_tools=("search", "docs.*")))
    token, _ = await registry.issue_provisioning_token("dos", "dos-", ["keys:create"])
    await registry.issue("gone", "x")
    await registry.delete_tenant("gone", tenant_id_for_name("gone"))
    return registry, api_key, token


async def _import(path, registry: KeyRegistry) -> dict:
    """The command as main() runs it (main() runs its own event loop, so it is called here inside the test's)."""
    out = io.StringIO()
    await run(build_parser().parse_args(["keys", "import-json", str(path)]), registry, out, io.StringIO(), 30.0)
    return json.loads(out.getvalue())


@pytest.mark.asyncio
async def test_the_import_copies_every_key_plan_token_and_audit_entry_once(fresh_dsn, tmp_path):
    path = tmp_path / "keys.json"
    old, api_key, token = await _a_key_file(path)
    db = await migrated(fresh_dsn)
    try:
        postgres = KeyRegistry(PostgresKeyStore(db))
        assert await postgres.verify(api_key) is None  # what a caller met after the upgrade: 401

        out = await _import(path, postgres)
        audit_in_file = len(await old.audit(limit=1000))
        assert out["imported"] == {"keys": 2, "tenants": 1, "provisioning_tokens": 1, "deleted_tenants": 1,
                                   "audit": audit_in_file}
        found = await postgres.verify(api_key)
        assert found is not None and found.tenant == "acme" and found.limits == Limits(monthly_usd=50.0, mcp_tools=("search",))
        assert [k.is_revoked for k in await postgres.keys("acme")].count(True) == 1
        assert (await postgres.tenant_policy("acme")).limits == Limits(requests_per_minute=600, mcp_tools=("search", "docs.*"))
        assert await postgres.lookup_provisioning_token(hash_api_key(token)) is not None
        with pytest.raises(TenantDeleted):  # the retired name stays retired
            await postgres.issue("gone", "again")
        assert (await postgres.audit(limit=1))[0].action == "keys.import"

        out = await _import(path, postgres)  # run twice: nothing is copied twice
        assert set(out["imported"].values()) == {0} and out["in_file"]["keys"] == 2
        assert len(await postgres.audit(limit=1000)) == audit_in_file + 2
    finally:
        await db.close()
