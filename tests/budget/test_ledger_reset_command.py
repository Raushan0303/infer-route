"""python -m app.admin ledger reset: who may run it, what it touches, and the record it leaves."""
import io
import json
from types import SimpleNamespace

import fakeredis
import pytest

from app.admin import ledger as ledger_command
from app.admin.cli import main
from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, PostgresKeyStore
from app.gateway.tenancy import tenant_id_for_name
from tests.postgres_server import migrated

ADMIN_TOKEN = "admin-token-" + "0123456789abcdef" * 2


@pytest.fixture
def redis(monkeypatch):
    async def spent_in_log(scope):
        return 2_000_000_000 if scope.key_id is None else 1_000_000_000

    async def tokens_in_log(tenant_id, key_id, since):
        return 200 if key_id is None else 100

    monkeypatch.setattr(ledger_command, "spent_in_log", spent_in_log)
    monkeypatch.setattr(ledger_command, "tokens_in_log", tokens_in_log)
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    client.server = server
    return client


@pytest.fixture
def store(tmp_path):
    return JsonFileKeyStore(tmp_path / "keys.json")


def run(store, redis, *argv, token=ADMIN_TOKEN):
    """The command as a shell runs it, on the server behind `redis`."""
    out, err = io.StringIO(), io.StringIO()
    settings = SimpleNamespace(admin_token=ADMIN_TOKEN, key_store="json", key_cache_ttl_s=30.0,
                               key_rotation_grace_s=0.0)
    server = fakeredis.FakeAsyncRedis(server=redis.server, decode_responses=True)
    code = main(["--admin-token-stdin", *argv], stdin=io.StringIO(f"{token}\n"), stdout=out, stderr=err,
                settings=settings, registry=KeyRegistry(store), redis=server)
    return code, out.getvalue(), err.getvalue()


def issue(store, redis, tenant="acme") -> str:
    code, out, err = run(store, redis, "keys", "create", "--tenant", tenant, "--name", "one")
    assert code == 0, err
    return json.loads(out)["key_id"]


def reset(store, redis, *argv, **options):
    return run(store, redis, "ledger", "reset", *argv, "--wait-s", "0", **options)


def audited(store, redis) -> list[dict]:
    return [entry for entry in json.loads(store._path.read_text())["audit"] if entry["action"] == "ledger.reset"]


def test_it_sets_the_tenants_counters_and_its_keys_and_leaves_a_record(store, redis):
    key_id = issue(store, redis)
    tenant_id = tenant_id_for_name("acme")

    code, out, err = reset(store, redis, "acme")

    assert code == 0, err
    done = json.loads(out)
    after = {counter["counter"]: counter["after"] for counter in done["counters"]}
    assert len(after) == 8  # month and day, of the tenant and of its key, in dollars and in tokens
    assert sorted(after.values()) == [1.0, 1.0, 2.0, 2.0, 100, 100, 200, 200]
    [entry] = audited(store, redis)
    assert (entry["actor"], entry["tenant"], entry["subject"]) == ("cli", "acme", None)
    assert {c["counter"] for c in entry["detail"]["counters"]} == set(after)
    assert entry["detail"]["counters"][0] == {"counter": done["counters"][0]["counter"], "before": 0.0, "usage_log": 2.0}
    month = next(name for name in after if name.startswith(f"budget:{{{tenant_id}}}:tenant:month"))
    assert redis.hget(month, "spent") == "2000000000"
    assert any(key_id in name for name in after)


def test_one_keys_counters_alone(store, redis):
    key_id, other = issue(store, redis), issue(store, redis)
    code, out, err = reset(store, redis, "acme", "--key", key_id)
    assert code == 0, err
    names = [counter["counter"] for counter in json.loads(out)["counters"]]
    assert len(names) == 4 and all(key_id in name for name in names) and other not in "".join(names)
    assert audited(store, redis)[0]["subject"] == key_id


def test_a_dry_run_changes_nothing_and_leaves_no_record(store, redis):
    issue(store, redis)
    code, out, err = reset(store, redis, "acme", "--dry-run")
    assert code == 0 and json.loads(out)["dry_run"] is True and "Nothing was changed" in err
    assert redis.keys("*") == [] and audited(store, redis) == []


def test_no_record_no_reset(store, redis, monkeypatch):
    issue(store, redis)

    async def fail(store, entry):
        raise OSError("disk full")

    monkeypatch.setattr(ledger_command, "_audit", fail)
    code, _, err = reset(store, redis, "acme")
    assert code == 1 and "OSError" in err and "disk full" not in err
    assert redis.keys("*") == []


@pytest.mark.parametrize("argv, says", [
    (["nobody"], "no tenant 'nobody'"), (["acme", "--key", "key_nope"], "no active key 'key_nope'"),
    (["acme", "--wait-s", "-1"], "--wait-s is from 0")])
def test_a_typing_mistake_is_said_and_changes_nothing(store, redis, argv, says):
    issue(store, redis)
    code, _, err = run(store, redis, "ledger", "reset", *argv)
    assert code == 1 and says in err
    assert redis.keys("*") == [] and audited(store, redis) == []


def test_it_needs_the_admin_token(store, redis):
    issue(store, redis)
    code, _, err = reset(store, redis, "acme", token="wrong")
    assert code == 1 and "wrong admin token" in err and redis.keys("*") == []


def test_redis_out_of_reach_is_said_without_its_address(store, redis):
    issue(store, redis)
    settings = SimpleNamespace(admin_token=ADMIN_TOKEN, key_store="json", redis_url="",
                               ledger_redis_url="redis://:secret-word@127.0.0.1:1/0")
    out, err = io.StringIO(), io.StringIO()
    code = main(["--admin-token-stdin", "ledger", "reset", "acme"], stdin=io.StringIO(f"{ADMIN_TOKEN}\n"),
                stdout=out, stderr=err, settings=settings, registry=KeyRegistry(store))
    assert code == 1 and "Redis or usage_log could not be used" in err.getvalue()
    assert "secret-word" not in err.getvalue() and audited(store, redis) == []


def test_a_tenant_with_a_plan_and_no_keys_can_be_reset(store, redis):
    run(store, redis, "tenants", "set", "acme", "--monthly-usd", "5")
    code, out, err = reset(store, redis, "acme")
    assert code == 0, err
    assert len(json.loads(out)["counters"]) == 4


@pytest.mark.asyncio
async def test_the_postgres_store_keeps_the_record_too(fresh_dsn, redis):
    db = await migrated(fresh_dsn)
    try:
        store = PostgresKeyStore(db)
        await KeyRegistry(store).set_tenant_limits("acme", Limits(monthly_usd=5.0))
        server = fakeredis.FakeAsyncRedis(decode_responses=True)
        await ledger_command.reset(KeyRegistry(store), server, "acme", None, actor=ledger_command.Actor("cli"),
                                   wait_s=0, dry_run=False)
        newest = (await store.list_audit("acme"))[0]
        assert (newest.action, newest.actor, len(newest.detail["counters"])) == ("ledger.reset", "cli", 4)
    finally:
        await db.close()
