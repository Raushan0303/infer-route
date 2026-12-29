"""python -m app.admin: the operator's key commands, guarded by the admin token."""
import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.admin.cli import main
from app.auth.keys import Limits, hash_api_key
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore
from app.gateway.tenancy import tenant_id_for_name

ADMIN_TOKEN = "admin-token-" + "0123456789abcdef" * 2


@pytest.fixture
def store_path(tmp_path):
    return tmp_path / "keys.json"


def settings(store_path, admin_token=ADMIN_TOKEN):
    return SimpleNamespace(admin_token=admin_token, key_store="json", key_store_path=str(store_path),
                           key_cache_ttl_s=30.0, key_rotation_grace_s=24 * 3600.0)


def run(store_path, *argv, token=ADMIN_TOKEN, admin_token=ADMIN_TOKEN):
    out, err = io.StringIO(), io.StringIO()
    code = main(["--admin-token-stdin", *argv], stdin=io.StringIO(f"{token}\n"), stdout=out, stderr=err,
                settings=settings(store_path, admin_token),
                registry=KeyRegistry(JsonFileKeyStore(store_path)))
    return code, out.getvalue(), err.getvalue()


def test_a_plan_s_document_storage_is_set_and_unset_with_the_rest_of_it(store_path):
    code, out, err = run(store_path, "tenants", "set", "acme", "--rpm", "120", "--rag-storage-bytes", "5000")
    assert code == 0, err
    assert json.loads(out)["limits"] == {"requests_per_minute": 120, "rag_storage_bytes": 5000}
    code, out, _ = run(store_path, "tenants", "set", "acme", "--rpm", "120")
    assert code == 0 and json.loads(out)["limits"] == {"requests_per_minute": 120}


def test_create_prints_the_key_once_and_stores_only_its_hash(store_path):
    code, out, err = run(store_path, "keys", "create", "--tenant", "acme", "--name", "video-studio prod",
                         "--monthly-usd", "50", "--rpm", "120", "--models", "claude-*, gpt-4o")
    assert code == 0, err
    created = json.loads(out)
    api_key = created["key"]
    assert api_key.startswith("ir_") and api_key not in err
    assert created["tenant_id"] == tenant_id_for_name("acme")
    assert created["limits"] == {"requests_per_minute": 120, "monthly_usd": 50.0}
    assert created["allowed_models"] == ["claude-*", "gpt-4o"]
    stored = store_path.read_text()
    assert api_key not in stored and hash_api_key(api_key) in stored
    assert "shown again" in err


def test_list_shows_records_never_keys_or_hashes(store_path):
    run(store_path, "keys", "create", "--tenant", "acme", "--name", "one")
    run(store_path, "keys", "create", "--tenant", "other", "--name", "two")
    code, out, _ = run(store_path, "keys", "list", "--tenant", "acme")
    listed = json.loads(out)
    assert code == 0 and [k["name"] for k in listed] == ["one"]
    assert "key_hash" not in listed[0] and "key" not in listed[0]


def test_revoke_then_list(store_path):
    _, out, _ = run(store_path, "keys", "create", "--tenant", "acme", "--name", "one")
    key_id = json.loads(out)["key_id"]
    code, out, err = run(store_path, "keys", "revoke", key_id)
    assert code == 0 and json.loads(out)["revoked_at"] and "30s" in err
    assert json.loads(run(store_path, "keys", "list")[1]) == []
    assert len(json.loads(run(store_path, "keys", "list", "--include-revoked")[1])) == 1
    code, _, err = run(store_path, "keys", "revoke", "key_nope")
    assert code == 1 and "no key" in err


def test_tenant_plans_are_set_and_listed(store_path):
    code, out, _ = run(store_path, "tenants", "set", "acme", "--monthly-usd", "500", "--daily-tokens", "100000")
    assert code == 0 and json.loads(out)["limits"] == {"daily_tokens": 100000, "monthly_usd": 500.0}
    assert [t["tenant"] for t in json.loads(run(store_path, "tenants", "list")[1])] == ["acme"]
    policy = asyncio.run(KeyRegistry(JsonFileKeyStore(store_path)).tenant_policy("acme"))
    assert policy.limits == Limits(daily_tokens=100000, monthly_usd=500.0)


@pytest.mark.parametrize("argv", [
    ("keys", "create", "--tenant", "Bad Name", "--name", "x"),
    ("keys", "create", "--tenant", "acme", "--name", "x", "--monthly-usd", "-5"),
    ("keys", "create", "--tenant", "acme", "--name", "x", "--rpm", "0"),
])
def test_invalid_input_is_refused(store_path, argv):
    code, out, err = run(store_path, *argv)
    assert code == 1 and err.startswith("error:") and out == ""
    assert not store_path.exists()


def test_a_wrong_token_is_refused(store_path):
    code, out, err = run(store_path, "keys", "list", token="guess")
    assert code == 1 and "wrong admin token" in err and out == ""


def test_without_a_configured_token_the_commands_are_disabled(store_path):
    code, _, err = run(store_path, "keys", "list", token="", admin_token="")
    assert code == 1 and "INFERROUTE_ADMIN_TOKEN is not set" in err


def test_the_token_is_asked_for_when_not_piped(store_path):
    asked = []

    def prompt(text):
        asked.append(text)
        return ADMIN_TOKEN

    out = io.StringIO()
    code = main(["keys", "list"], stdout=out, stderr=io.StringIO(), settings=settings(store_path),
                registry=KeyRegistry(JsonFileKeyStore(store_path)), prompt=prompt)
    assert code == 0 and asked == ["Admin token: "]


def test_bad_usage_is_exit_2(store_path, capsys):  # capsys: argparse prints its usage
    assert main(["keys"], stdin=io.StringIO(""), settings=settings(store_path)) == 2


def test_python_dash_m_runs_it():
    # The package entry point, end to end; no admin token is configured here.
    project = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-m", "app.admin", "--admin-token-stdin", "keys", "list"],
                            input="anything\n", capture_output=True, text=True, cwd=project,
                            env={"PATH": "", "INFERROUTE_ADMIN_TOKEN": "", "INFERROUTE_OTLP_EXPORTER_ENDPOINT": ""},
                            timeout=60)
    assert result.returncode == 1 and "INFERROUTE_ADMIN_TOKEN is not set" in result.stderr


def test_a_key_is_created_with_an_expiry_and_scopes_and_rotated(store_path):
    code, out, err = run(store_path, "keys", "create", "--tenant", "acme", "--name", "ci",
                         "--expires-at", "2099-01-01T00:00:00+00:00", "--scopes", "chat, rag")
    assert code == 0, err
    created = json.loads(out)
    assert created["expires_at"] == "2099-01-01T00:00:00+00:00" and created["scopes"] == ["chat", "rag"]
    code, out, err = run(store_path, "keys", "rotate", created["key_id"], "--grace-s", "60")
    assert code == 0, err
    rotated = json.loads(out)
    assert rotated["key"].startswith("ir_") and rotated["key"] != created["key"] and "shown again" in err
    assert rotated["replaces"]["key_id"] == created["key_id"] and rotated["scopes"] == ["chat", "rag"]
    code, _, err = run(store_path, "keys", "rotate", created["key_id"], "--grace-s", str(10 * 24 * 3600))
    assert code == 1 and "--grace-s" in err
    entries = json.loads(store_path.read_text())["audit"]
    assert [(e["actor"], e["action"]) for e in entries] == [("cli", "key.issue"), ("cli", "key.rotate")]


def test_the_import_refuses_a_store_that_is_not_postgres_and_a_missing_file(store_path, tmp_path):
    # It copies an earlier image's key file into Postgres (tests/auth/test_key_import_postgres.py).
    code, _, err = run(store_path, "keys", "import-json", str(store_path))
    assert code == 1 and "INFERROUTE_KEY_STORE is not postgres" in err
    code, _, err = run(store_path, "keys", "import-json")
    assert code == 2  # the file is named, never guessed
