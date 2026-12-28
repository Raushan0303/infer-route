"""Liveness and readiness (package 14, OP-03, RR-10).

/v1/health said "ok" while every call failed: a probe at 720cead got 200 ok
with Postgres at a closed port. Now /v1/health/live says the process
answers, and /v1/health/ready (and /v1/health, which answers as ready)
gives 503 while Postgres, the ledger Redis or the key store is down, or once
shutdown has begun. The probes here are the real ones, against closed ports
and, where the services are set, the test servers.
"""
import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, PostgresKeyStore
from app.core.config import Settings
from app.core.database import Database
from app.core.redis_store import redis_client
from app.gateway import usage_writer
from app.gateway.readiness import (
    PostgresCheck,
    PostgresRideOut,
    Readiness,
    ReadyCheck,
    UsageRowsCheck,
    postgres_ride_out,
    standard_checks,
)
from app.gateway.usage_outbox import UsageOutbox
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.postgres_server import migrated

CLOSED_POSTGRES = "postgresql://inferroute-tests@127.0.0.1:1/inferroute-tests"
CLOSED_REDIS = "redis://127.0.0.1:1/0"


async def _fine() -> None:
    return None


async def _refused() -> None:
    raise ConnectionRefusedError("connection refused")


async def _hangs() -> None:
    await asyncio.sleep(3600)


def _up(dependency: str) -> float | None:
    return REGISTRY.get_sample_value("inferroute_dependency_up", {"dependency": dependency})


class Counting:
    """A probe that counts its calls, and can be told to wait before it answers."""

    def __init__(self, delay_s: float = 0.0):
        self.calls = 0
        self.delay_s = delay_s

    async def __call__(self) -> None:
        self.calls += 1
        await asyncio.sleep(self.delay_s)


# -- the verdict -------------------------------------------------------------


@pytest.mark.asyncio
async def test_ready_only_when_every_check_answers():
    ready = await Readiness([ReadyCheck("postgres", _fine), ReadyCheck("redis", _fine)], timeout_s=1).verdict()
    assert ready.ready and ready.checks == {"postgres": "ok", "redis": "ok"}

    down = await Readiness([ReadyCheck("postgres", _fine), ReadyCheck("redis", _refused)], timeout_s=1).verdict()
    assert not down.ready
    assert down.checks == {"postgres": "ok", "redis": "down: ConnectionRefusedError"}
    assert _up("postgres") == 1 and _up("redis") == 0


@pytest.mark.asyncio
async def test_a_check_that_hangs_is_down_after_the_timeout_and_holds_no_other_back():
    readiness = Readiness([ReadyCheck("redis", _hangs), ReadyCheck("postgres", _fine)], timeout_s=0.05)
    verdict = await asyncio.wait_for(readiness.verdict(), timeout=2)
    assert verdict.checks == {"redis": "down: TimeoutError", "postgres": "ok"}


@pytest.mark.asyncio
async def test_the_watch_keeps_the_gauge_current_and_outlives_a_round_that_fails():
    away, rounds, seen = False, 0, asyncio.Queue()

    async def postgres() -> None:
        if away:
            raise ConnectionRefusedError("connection refused")

    class RideOut(PostgresRideOut):
        def postgres_answered(self) -> None:
            nonlocal rounds
            rounds += 1
            if rounds == 1:
                raise OSError("the outbox's volume is gone")  # not a check's failure: a bug, or the disk
            seen.put_nowait("up")

        async def holds(self) -> bool:
            seen.put_nowait("down")
            return False

    readiness = Readiness([ReadyCheck("postgres", postgres, on_postgres=True)], timeout_s=1, reuse_s=0,
                          ride_out=RideOut(outbox_path="x", min_free_bytes=0, limit_s=None))
    watch = asyncio.create_task(readiness.watch(every_s=0.001))
    try:
        assert await asyncio.wait_for(seen.get(), 30) == "up" and _up("postgres") == 1
        away = True
        while await asyncio.wait_for(seen.get(), 30) != "down":
            pass
        assert _up("postgres") == 0
    finally:
        watch.cancel()


@pytest.mark.asyncio
async def test_a_verdict_is_reused_so_a_flood_of_checks_reaches_each_dependency_once():
    clock = [100.0]
    probe = Counting(delay_s=0.01)
    readiness = Readiness([ReadyCheck("postgres", probe)], timeout_s=1, reuse_s=1.0, clock=lambda: clock[0])

    verdicts = await asyncio.gather(*(readiness.verdict() for _ in range(50)))
    assert probe.calls == 1 and all(v.ready for v in verdicts)
    clock[0] += 0.5
    await readiness.verdict()
    assert probe.calls == 1, "reused inside the window"
    clock[0] += 0.6
    await readiness.verdict()
    assert probe.calls == 2, "asked again once the window is over"


@pytest.mark.asyncio
async def test_the_log_says_when_a_dependency_goes_and_comes_back_not_at_every_probe(caplog):
    caplog.set_level(logging.INFO, logger="inferroute")
    outcomes = [_refused, _refused, _fine]
    readiness = Readiness([ReadyCheck("postgres", lambda: outcomes.pop(0)())], timeout_s=1, reuse_s=0)
    for _ in range(3):
        await readiness.verdict()
    messages = [r.getMessage() for r in caplog.records if r.name == "inferroute"]
    assert sum("Dependency down: postgres" in m for m in messages) == 1
    assert sum("Dependency back: postgres answers" in m for m in messages) == 1


# -- which checks the settings call for ----------------------------------------


class _Registry:
    store = JsonFileKeyStore("/nonexistent/keys.json")


@pytest.mark.parametrize("fields, names", [
    ({"auth_mode": "keys"}, ["postgres", "schema", "usage_rows", "redis", "key_store"]),
    ({"auth_mode": "open"}, ["postgres", "schema", "usage_rows", "redis"]),
    ({"auth_mode": "open", "budget_enabled": False, "quota_enabled": False, "rate_limit_enabled": False},
     ["postgres", "schema", "usage_rows"]),
    ({"auth_mode": "open", "budget_enabled": False, "quota_enabled": False},
     ["postgres", "schema", "usage_rows", "redis"]),
])
def test_the_checks_follow_the_settings(fields, names):
    checks = standard_checks(Settings(**fields), db=Database(), limits_redis=object(), key_registry=_Registry())
    assert [check.name for check in checks] == names


# -- the real probes -------------------------------------------------------------


def _checks(config: Settings, *, db, redis_url: str = CLOSED_REDIS, key_store=None) -> dict:
    class Registry:
        store = key_store or JsonFileKeyStore("/nonexistent/keys.json")
    return {check.name: check for check in standard_checks(
        config, db=db, limits_redis=redis_client(redis_url, name="ledger"), key_registry=Registry())}


async def _outcome(check: ReadyCheck) -> str:
    return (await Readiness([check], timeout_s=2).verdict()).checks[check.name]


@pytest.mark.asyncio
async def test_postgres_and_redis_at_a_closed_port_are_down():
    db = Database()
    checks = _checks(Settings(auth_mode="keys"), db=db, key_store=PostgresKeyStore(db))
    assert (await _outcome(checks["postgres"])).startswith("down: ")
    assert (await _outcome(checks["redis"])).startswith("down: ")
    assert (await _outcome(checks["key_store"])).startswith("down: ")


@pytest.mark.asyncio
async def test_a_key_file_that_cannot_be_read_is_down_and_a_readable_one_is_ok(tmp_path):
    good, bad = tmp_path / "keys.json", tmp_path / "broken.json"
    bad.write_text("{ not json")
    checks = _checks(Settings(auth_mode="keys"), db=Database(), key_store=JsonFileKeyStore(bad))
    assert await _outcome(checks["key_store"]) == "down: KeyStoreError"
    checks = _checks(Settings(auth_mode="keys"), db=Database(), key_store=JsonFileKeyStore(good))
    assert await _outcome(checks["key_store"]) == "ok"


@pytest.mark.asyncio
async def test_a_live_postgres_and_its_key_store_are_ok(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        checks = _checks(Settings(auth_mode="keys"), db=db, key_store=PostgresKeyStore(db))
        assert await _outcome(checks["postgres"]) == "ok"
        assert await _outcome(checks["key_store"]) == "ok"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_live_redis_is_ok():
    url = os.environ.get("INFERROUTE_TEST_REDIS_URL")
    if not url or url.startswith("redis://127.0.0.1:1/"):
        pytest.skip("INFERROUTE_TEST_REDIS_URL names no Redis server")
    checks = _checks(Settings(auth_mode="open"), db=Database(), redis_url=url)
    assert await _outcome(checks["redis"]) == "ok"


# -- the Postgres probe: a busy pool is not a Postgres that is down, a slow connect still opens ------


class _Conn:
    def __init__(self, answer=1):
        self.answer = answer
        self.closed = self.terminated = False

    async def fetchval(self, sql, *args):
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer

    async def close(self):
        self.closed = True

    def terminate(self):
        self.terminated = True


class _BusyPool:
    """Every connection is held by a slow query: an acquire waits out its timeout."""

    async def acquire(self, *, timeout):  # noqa: ASYNC109 - asyncpg Pool.acquire's own signature
        await asyncio.sleep(timeout)
        raise TimeoutError

    async def release(self, conn):
        raise AssertionError("nothing was acquired")


class _FreePool:
    def __init__(self):
        self.conn, self.released = _Conn(), []

    async def acquire(self, *, timeout):  # noqa: ASYNC109 - asyncpg Pool.acquire's own signature
        return self.conn

    async def release(self, conn):
        self.released.append(conn)


class _Db:
    def __init__(self, pool):
        self.pool = pool

    async def get_pool(self):
        return self.pool


@pytest.mark.asyncio
async def test_a_busy_pool_on_a_healthy_postgres_is_ready_through_a_connection_of_the_probes_own():
    own = _Conn()

    async def connect(dsn):
        assert dsn == "postgresql://probe@db/inferroute"
        return own

    check = PostgresCheck(_Db(_BusyPool()), "postgresql://probe@db/inferroute", acquire_s=0.05, connect=connect)
    assert await _outcome(ReadyCheck("postgres", check)) == "ok"
    assert own.closed, "the probe's own connection is closed after it answers"


@pytest.mark.asyncio
async def test_a_busy_pool_on_a_postgres_that_does_not_answer_is_down():
    own = _Conn(answer=ConnectionResetError("gone"))

    async def connect(dsn):
        return own

    check = PostgresCheck(_Db(_BusyPool()), "postgresql://probe@db/x", acquire_s=0.05, connect=connect)
    assert await _outcome(ReadyCheck("postgres", check)) == "down: ConnectionResetError"
    assert own.terminated


@pytest.mark.asyncio
async def test_a_free_pool_is_asked_through_a_pooled_connection_and_gets_it_back():
    pool = _FreePool()

    async def connect(dsn):
        raise AssertionError("no connection of its own while the pool has one free")

    check = PostgresCheck(_Db(pool), "postgresql://probe@db/x", acquire_s=0.05, connect=connect)
    assert await _outcome(ReadyCheck("postgres", check)) == "ok"
    assert pool.released == [pool.conn]


@pytest.mark.asyncio
async def test_a_connect_slower_than_the_probe_timeout_still_opens_the_pool(monkeypatch):
    """An unready instance gets no request that would open the pool: the probe's own connect must finish."""
    import app.core.database as database

    async def slow_create_pool(**kwargs):
        await asyncio.sleep(0.3)  # a primary that is recovering, a TLS handshake across regions
        return _FreePool()

    monkeypatch.setattr(database.asyncpg, "create_pool", slow_create_pool)
    db = Database(reconnect_backoff_s=30.0)
    readiness = Readiness([ReadyCheck("postgres", PostgresCheck(db, "postgresql://probe@db/x", acquire_s=0.05))],
                          timeout_s=0.1, reuse_s=0)
    assert (await readiness.verdict()).checks == {"postgres": "down: TimeoutError"}
    await asyncio.sleep(0.35)
    assert (await readiness.verdict()).checks == {"postgres": "ok"}, "the connect went on after the probe gave up"


@pytest.mark.asyncio
async def test_a_saturated_pool_on_the_real_postgres_stays_ready_and_the_key_store_too(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        config = Settings(auth_mode="keys", postgres_dsn=fresh_dsn, ready_check_timeout_s=1.0,
                          budget_enabled=False, quota_enabled=False, rate_limit_enabled=False)
        checks = standard_checks(config, db=db, limits_redis=None, key_registry=KeyRegistry(PostgresKeyStore(db)))
        pool = await db.get_pool()
        # Every pooled connection runs a slow query (GET /v1/usage over a year, the nightly reconcile).
        holders = [asyncio.create_task(pool.fetchval("SELECT pg_sleep(2)")) for _ in range(pool.get_max_size())]
        await asyncio.sleep(0.3)
        try:
            verdict = await Readiness(checks, timeout_s=1.0).verdict()
        finally:
            await asyncio.gather(*holders)
        assert verdict.checks == {"postgres": "ok", "schema": "ok", "usage_rows": "ok", "key_store": "ok"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_the_postgres_key_store_is_down_while_its_table_is_missing(fresh_dsn):
    db = Database()
    await db.connect(fresh_dsn, min_size=1, max_size=2)  # connected, never migrated: no api_keys table
    try:
        config = Settings(auth_mode="keys", postgres_dsn=fresh_dsn,
                          budget_enabled=False, quota_enabled=False, rate_limit_enabled=False)
        checks = {c.name: c for c in standard_checks(config, db=db, limits_redis=None,
                                                     key_registry=KeyRegistry(PostgresKeyStore(db)))}
        assert await _outcome(checks["postgres"]) == "ok"
        assert await _outcome(checks["key_store"]) == "down: UndefinedTableError"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_an_instance_whose_schema_is_behind_is_not_ready_until_the_migration_is_in(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        config = Settings(auth_mode="open", postgres_dsn=fresh_dsn,
                          budget_enabled=False, quota_enabled=False, rate_limit_enabled=False)
        schema = {c.name: c for c in standard_checks(config, db=db, limits_redis=None, key_registry=None)}["schema"]
        assert await _outcome(schema) == "ok"
        pool = await db.get_pool()
        await pool.execute("DELETE FROM schema_migrations WHERE version = 6")  # as before this release
        assert await _outcome(schema) == "down: SchemaBehind"
        await db.migrate()
        assert await _outcome(schema) == "ok"
    finally:
        await db.close()


# -- the routes --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ready_is_503_while_a_dependency_is_down_and_live_stays_200(harness):
    harness.keys_mode()
    harness.sonnet()
    harness.set_state(readiness=Readiness([ReadyCheck("postgres", _refused), ReadyCheck("redis", _fine)],
                                          timeout_s=1))
    live = await harness.request("GET", "/v1/health/live")
    ready = await harness.request("GET", "/v1/health/ready")
    health = await harness.request("GET", "/v1/health")
    assert live.status_code == 200 and live.json() == {"status": "ok", "service": "inferroute"}
    # Anyone (a load balancer has no key) sees the status, not which dependency is down.
    assert ready.status_code == health.status_code == 503
    assert ready.json() == health.json() == {"status": "not_ready", "service": "inferroute"}

    operator = await harness.request("GET", "/v1/health/ready", key=ADMIN_TOKEN)
    details = await harness.request("GET", "/v1/health", key=ADMIN_TOKEN)
    assert operator.json()["checks"] == {"postgres": "down: ConnectionRefusedError", "redis": "ok"}
    assert details.status_code == 503 and details.json()["checks"] == operator.json()["checks"]
    assert details.json()["providers"], "the operator's details are still there while not ready"


@pytest.mark.asyncio
async def test_ready_is_200_when_every_dependency_answers(harness):
    harness.keys_mode()
    harness.sonnet()
    harness.set_state(readiness=Readiness([ReadyCheck("postgres", _fine)], timeout_s=1))
    ready = await harness.request("GET", "/v1/health/ready")
    assert ready.status_code == 200 and ready.json() == {"status": "ok", "service": "inferroute"}
    assert (await harness.request("GET", "/v1/health")).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/health/live", "/v1/health/ready", "/v1/health"])
async def test_every_health_route_is_503_once_shutdown_has_begun(harness, path):
    harness.keys_mode()
    harness.sonnet()
    harness.set_state(readiness=Readiness([ReadyCheck("postgres", _fine)], timeout_s=1), shutting_down=True)
    reply = await harness.request("GET", path)
    assert reply.status_code == 503 and reply.json() == {"status": "shutting_down", "service": "inferroute"}


@pytest.mark.asyncio
async def test_ready_is_503_until_the_app_has_started(harness):
    harness.keys_mode()  # the harness leaves routing_service unset: the lifespan has not run
    assert (await harness.request("GET", "/v1/health/ready")).status_code == 503
    assert (await harness.request("GET", "/v1/health/live")).status_code == 200


def test_the_real_app_is_not_ready_while_postgres_is_away():
    """The lifespan builds the checks: here Postgres and Redis are at a closed port (tests/conftest.py)."""
    from app.main import app

    with TestClient(app, base_url="http://127.0.0.1") as client:
        live = client.get("/v1/health/live")
        ready = client.get("/v1/health/ready")
    assert live.status_code == 200
    assert ready.status_code == 503, json.dumps(ready.json())
    # Open mode's local caller is the operator: it sees which checks failed.
    assert ready.json()["checks"]["postgres"].startswith("down: ")


# -- riding out a Postgres outage (RUN-P1) -----------------------------------------


class Outage:
    """Checks whose Postgres can go away, and a readiness over them with a clock of its own."""

    def __init__(self, tmp_path, *, limit_s: float | None = 570, min_free_bytes: int = 0):
        self.now = 1_000.0
        self.state = {name: _fine for name in ("postgres", "schema", "redis", "key_store")}
        self.ride_out = PostgresRideOut(outbox_path=tmp_path / "not-made-yet" / "outbox.jsonl",
                                        min_free_bytes=min_free_bytes, limit_s=limit_s, clock=lambda: self.now)
        self.readiness = Readiness([ReadyCheck(name, lambda name=name: self.state[name](), on_postgres=name != "redis")
                                    for name in self.state], timeout_s=1, reuse_s=0, ride_out=self.ride_out)

    def postgres_goes(self) -> None:
        self.state.update(postgres=_refused, schema=_refused, key_store=_refused)

    async def ready(self) -> bool:
        return (await self.readiness.verdict()).ready


@pytest.mark.asyncio
async def test_an_instance_that_had_postgres_stays_ready_without_it_up_to_the_limit(tmp_path, caplog):
    outage = Outage(tmp_path)
    assert await outage.ready()
    outage.postgres_goes()
    for since in (0, 60, 569):
        outage.now = 1_000 + since
        verdict = await outage.readiness.verdict()
        assert verdict.ready, since
        assert verdict.checks["postgres"] == "down: ConnectionRefusedError"  # said all the same
        assert _up("postgres") == 0  # and the alert on it still fires
    assert caplog.text.count("this instance stays ready") == 1
    outage.now = 1_570
    assert not await outage.ready()
    outage.state.update({name: _fine for name in outage.state})
    assert await outage.ready()


@pytest.mark.asyncio
async def test_an_instance_that_never_had_postgres_is_not_ready_without_it(tmp_path):
    outage = Outage(tmp_path)  # it knows no key yet
    outage.postgres_goes()
    assert not await outage.ready()


@pytest.mark.asyncio
async def test_an_instance_without_room_for_usage_rows_is_not_ready_without_postgres(tmp_path):
    outage = Outage(tmp_path, min_free_bytes=2**62)
    assert await outage.ready()  # Postgres takes the rows
    outage.postgres_goes()
    assert not await outage.ready()


@pytest.mark.asyncio
async def test_another_dependency_down_is_not_ridden_out(tmp_path):
    outage = Outage(tmp_path)
    await outage.ready()
    outage.postgres_goes()
    outage.state["redis"] = _refused
    assert not await outage.ready()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["schema", "key_store"])
async def test_a_postgres_that_answers_with_a_fault_is_not_ridden_out(tmp_path, broken):
    outage = Outage(tmp_path)
    await outage.ready()
    outage.state[broken] = _refused  # a table missing, a migration not applied: waiting mends neither
    assert not await outage.ready()


@pytest.mark.asyncio
async def test_a_schema_that_was_behind_does_not_become_ready_by_losing_postgres(tmp_path):
    outage = Outage(tmp_path)
    outage.state["schema"] = _refused
    await outage.ready()
    outage.postgres_goes()
    assert not await outage.ready()


@pytest.mark.parametrize("fields, store, limit_s", [
    ({"auth_mode": "keys"}, PostgresKeyStore(None), 570),
    ({"auth_mode": "keys", "key_cache_stale_s": 0}, PostgresKeyStore(None), 0),
    ({"auth_mode": "keys"}, JsonFileKeyStore("/nonexistent/keys.json"), None),
    ({"auth_mode": "open"}, PostgresKeyStore(None), None),
])
def test_how_long_it_is_ridden_out_follows_the_keys(fields, store, limit_s):
    assert postgres_ride_out(Settings(**fields), KeyRegistry(store))._limit_s == limit_s


# -- a full disk under Postgres and the outbox (RUN-R5) ----------------------------------


NO_DISK_HAS_THIS_FREE = 2**62


@pytest.fixture
def rows(monkeypatch, tmp_path):
    """The gateway's outbox, in a folder of this test, and a Postgres that answers reads and refuses every usage row."""
    monkeypatch.setattr(usage_writer, "_outbox", UsageOutbox(tmp_path / "outbox.jsonl"))
    monkeypatch.setattr(usage_writer, "_lost_at", None)

    class FullPostgres:
        async def get_pool(self):
            raise asyncpg.DiskFullError("could not extend file: No space left on device")

    monkeypatch.setattr(usage_writer, "db", FullPostgres())
    yield usage_writer._outbox
    tmp_path.chmod(0o700)


def _waiting_since(seconds: float) -> dict:
    return {"row": {"request_id": "req_1"},
            "created_at": (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()}


async def _usage_rows(tmp_path, *, min_free_bytes: int) -> str:
    return await _outcome(ReadyCheck("usage_rows", UsageRowsCheck(tmp_path / "outbox.jsonl", min_free_bytes)))


@pytest.mark.asyncio
@pytest.mark.parametrize("waited_s, min_free_bytes, outcome", [
    (40, NO_DISK_HAS_THIS_FREE, "down: NoRoomForUsageRows"),
    (20, NO_DISK_HAS_THIS_FREE, "ok"),  # a batch, or one retry: Postgres may well take it
    (40, 0, "ok"),  # the outbox has room: it is what it is for
])
async def test_rows_that_postgres_does_not_take_and_the_disk_has_no_room_for_are_not_ready(rows, tmp_path, waited_s,
                                                                                          min_free_bytes, outcome):
    rows.append(_waiting_since(waited_s))
    assert await _usage_rows(tmp_path, min_free_bytes=min_free_bytes) == outcome
    assert _up("usage_rows") == (1 if outcome == "ok" else 0)


@pytest.mark.asyncio
async def test_a_low_disk_alone_is_ready_while_postgres_takes_the_rows(rows, tmp_path):
    assert await _usage_rows(tmp_path, min_free_bytes=NO_DISK_HAS_THIS_FREE) == "ok"


@pytest.mark.asyncio
async def test_an_outbox_that_cannot_be_written_has_no_room_however_much_is_free(rows, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root may write to any folder")
    rows.append(_waiting_since(40))
    tmp_path.chmod(0o500)
    assert await _usage_rows(tmp_path, min_free_bytes=0) == "down: NoRoomForUsageRows"


@pytest.mark.asyncio
async def test_a_row_just_lost_is_not_ready_though_none_waits_until_one_is_kept_or_a_minute_passed(rows, tmp_path,
                                                                                                 monkeypatch):
    """Both on one disk: it fills under both at once, the row is lost, and nothing is left waiting to show it."""
    def full_disk(lines):
        raise OSError(28, "No space left on device")

    async def bill() -> None:
        await usage_writer._log_usage("t_1", "p", "m", 1, 1, request_id="req_1")

    with monkeypatch.context() as full:
        full.setattr(rows, "_append_lines", full_disk)
        await bill()
        assert not rows.pending()
        assert await _usage_rows(tmp_path, min_free_bytes=NO_DISK_HAS_THIS_FREE) == "down: NoRoomForUsageRows"
        with monkeypatch.context() as later:
            later.setattr(usage_writer.time, "monotonic", lambda at=usage_writer._lost_at + 61: at)
            assert await asyncio.to_thread(usage_writer.usage_rows_stuck, 30) is False  # calls may come and try
    await bill()  # the disk takes it again
    await usage_writer._writer.stop()
    assert await _usage_rows(tmp_path, min_free_bytes=NO_DISK_HAS_THIS_FREE) == "ok"


@pytest.mark.asyncio
async def test_no_room_for_usage_rows_is_never_ridden_out(rows, tmp_path):
    """The ride-out lets an instance go on without Postgres because the outbox keeps the rows. Here it does not."""
    rows.append(_waiting_since(40))
    ride_out = PostgresRideOut(outbox_path=rows.path, min_free_bytes=0, limit_s=None)
    ride_out.postgres_answered()
    readiness = Readiness([ReadyCheck("postgres", _refused, on_postgres=True),
                           ReadyCheck("usage_rows", UsageRowsCheck(rows.path, NO_DISK_HAS_THIS_FREE))],
                          timeout_s=1, ride_out=ride_out)
    verdict = await readiness.verdict()
    assert verdict.ridden_out == {"postgres"} and not verdict.ready
