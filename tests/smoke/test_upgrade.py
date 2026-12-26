"""An upgrade, and the hour of a rolling deploy when the older release still runs on the newer schema.

Today's gateway migrates a fresh database; then the previous release (INFERROUTE_UPGRADE_FROM, by default
HEAD~1, taken with `git archive`) starts against today's schema while today's still runs. Both must start,
serve the same keys, and write usage rows today's gateway reads back (C-MS12: a release that read a
column the other had not written yet). Then the previous release migrates a fresh database first and
today's upgrades it in place, keeping what the older one wrote.

Nightly (INFERROUTE_TEST_NIGHTLY=1): it needs the git history (the nightly job checks out with
fetch-depth 0), INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_POSTGRES_DSN.
"""
import asyncio
import io
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

from tests.postgres_server import create_database, drop_database, server_dsn
from tests.smoke.gateways import ADMIN_TOKEN, REPO, call, chat, gateways, smoke_redis_url, stub_provider
from tests.smoke.test_two_workers import _clear

pytestmark = pytest.mark.nightly

PREVIOUS = os.environ.get("INFERROUTE_UPGRADE_FROM", "HEAD~1")


def previous_release(into: Path) -> Path:
    """The tree of PREVIOUS, extracted from git into `into`."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed: no previous release to upgrade from")
    archive = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", PREVIOUS],
                             capture_output=True, timeout=120)
    if archive.returncode != 0:
        pytest.skip(f"no {PREVIOUS} in this checkout ({archive.stderr.decode(errors='replace').strip()}); "
                    "a shallow clone has no history")
    into.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(into, filter="data")
    if not (into / "app" / "serve.py").exists():
        pytest.skip(f"{PREVIOUS} predates app/serve.py, the entrypoint this test starts")
    return into


def _issue(gateway, tenant: str) -> str:
    status, reply, _ = call(gateway, "POST", "/v1/admin/keys", key=ADMIN_TOKEN, body={"tenant": tenant, "name": "u"})
    assert status in (200, 201), (status, reply.get("error"))
    return reply["key"]


def _requests_seen_by(gateway, tenant: str) -> int:
    status, reply, _ = call(gateway, "GET", f"/v1/usage?tenant={tenant}", key=ADMIN_TOKEN)
    assert status == 200, (status, reply.get("error"))
    return reply["totals"]["requests"]


def _requests_when_written(gateway, tenant: str, count: int) -> int:
    deadline = time.monotonic() + 10
    while (seen := _requests_seen_by(gateway, tenant)) < count and time.monotonic() < deadline:
        time.sleep(0.1)
    return seen


@pytest.fixture
def second_dsn():
    server = server_dsn("INFERROUTE_TEST_POSTGRES_DSN")
    dsn = asyncio.run(create_database(server))
    yield dsn
    asyncio.run(drop_database(server, dsn))


def test_the_previous_release_runs_beside_todays_on_todays_schema(tmp_path, fresh_dsn):
    old_tree = previous_release(tmp_path / "previous")
    redis_url = smoke_redis_url()
    asyncio.run(_clear(redis_url))
    stores = {"dsn": fresh_dsn, "redis_url": redis_url}
    with stub_provider() as (provider_url, calls):
        with gateways(tmp_path / "today", 1, provider_url=provider_url, **stores) as (today,):
            key = _issue(today, "acme")
            assert chat(today, key)[0] == 200
            with gateways(tmp_path / "old", 1, source=old_tree, provider_url=provider_url, **stores) as (old,):
                assert chat(old, key)[0] == 200  # a key today's release issued
                old_key = _issue(old, "globex")
                assert chat(today, old_key)[0] == 200  # and the other way round
                assert chat(today, key)[0] == 200
            assert _requests_when_written(today, "acme", 3) == 3  # the older release's row included
            assert _requests_when_written(today, "globex", 1) == 1
        assert len(calls) == 4
    asyncio.run(_clear(redis_url))


def test_todays_release_upgrades_a_database_the_previous_one_made(tmp_path, second_dsn):
    old_tree = previous_release(tmp_path / "previous")
    redis_url = smoke_redis_url()
    asyncio.run(_clear(redis_url))
    stores = {"dsn": second_dsn, "redis_url": redis_url}
    with stub_provider() as (provider_url, _):
        with gateways(tmp_path / "old", 1, source=old_tree, provider_url=provider_url, **stores) as (old,):
            key = _issue(old, "acme")
            assert chat(old, key)[0] == 200
        with gateways(tmp_path / "today", 1, provider_url=provider_url, **stores) as (today,):
            assert chat(today, key)[0] == 200
            assert _requests_when_written(today, "acme", 2) == 2
            status, health, _ = call(today, "GET", "/v1/health", key=ADMIN_TOKEN)
            assert status == 200 and health["db"]["migration"]["schema"] == "ok", health.get("db")
    asyncio.run(_clear(redis_url))
