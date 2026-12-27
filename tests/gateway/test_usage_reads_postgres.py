"""One tenant's reads of /v1/usage, on a real Postgres: at most so many groups an answer, and never the whole pool (SEC-R2).

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import asyncio
from weakref import WeakValueDictionary

import pytest
import pytest_asyncio

from app.core.database import Database
from app.gateway import usage
from app.gateway.tenancy import tenant_id_for_name
from tests.postgres_server import migrated

BY_RUN = "/v1/usage?group_by=metadata.run_id"


@pytest.fixture(autouse=True)
def no_places_of_another_tests_loop(monkeypatch):
    """The app has one event loop; each test has its own, and a semaphore belongs to one."""
    monkeypatch.setattr(usage, "_places", WeakValueDictionary())
    monkeypatch.setattr(usage, "_turns", WeakValueDictionary())


@pytest_asyncio.fixture
async def pool(fresh_dsn, monkeypatch, harness):
    """A pool of 10, as the app has."""
    await (await migrated(fresh_dsn)).close()
    db = Database()
    await db.connect(fresh_dsn, 2, 10)
    monkeypatch.setattr(usage, "db", db)
    harness.keys_mode()
    yield await db.get_pool()
    await db.close()


async def _calls(pool, tenant: str, runs: int, *, without_run: int = 0) -> None:
    """One call of $0.001 for each of `runs` run ids, and some that name none."""
    async with pool.acquire() as conn:
        await conn.execute(
            """INSERT INTO usage_log (tenant_id, provider, model, input_tokens, output_tokens, cost_usd, metadata)
               SELECT $1, 'anthropic', 'm', 100, 20, 0.001,
                      CASE WHEN g <= $2 THEN jsonb_build_object('run_id', 'run-' || g) ELSE '{}'::jsonb END
               FROM generate_series(1, $2::int + $3::int) g""", tenant_id_for_name(tenant), runs, without_run)


@pytest.mark.asyncio
async def test_a_page_at_a_time_gives_every_group_once_and_the_same_totals(harness, pool):
    key = await harness.issue("acme")
    await _calls(pool, "acme", 2500, without_run=3)
    seen, path, more = [], BY_RUN, True
    while more:
        body = (await harness.request("GET", path, key=key)).json()
        assert len(body["groups"]) <= usage.MAX_GROUPS
        assert (body["totals"]["requests"], body["totals"]["input_tokens"], body["totals"]["cost_usd"]) == (
            2503, 250_300, 2.503)
        seen += [group["key"] for group in body["groups"]]
        path, more = f"{BY_RUN}&after={seen[-1]}", body["has_more"]
    assert len(seen) == 2501 and set(seen) == {f"run-{n}" for n in range(1, 2501)} | {None}
    assert seen[-1] is None  # the calls without a run id


@pytest.mark.asyncio
async def test_an_answer_of_ordinary_size_is_whole(harness, pool):
    key = await harness.issue("acme")
    await _calls(pool, "acme", usage.MAX_GROUPS)
    body = (await harness.request("GET", BY_RUN, key=key)).json()
    assert len(body["groups"]) == usage.MAX_GROUPS and body["has_more"] is False
    assert body["totals"]["requests"] == usage.MAX_GROUPS
    nothing = (await harness.request("GET", BY_RUN, key=await harness.issue("new"))).json()
    assert (nothing["groups"], nothing["has_more"], nothing["totals"]["requests"]) == ([], False, 0)


@pytest.mark.asyncio
async def test_a_read_over_many_runs_does_not_hold_the_loop(harness, pool, steps):
    key = await harness.issue("acme")
    await _calls(pool, "acme", 40_000)
    await steps.begin()
    assert (await harness.request("GET", BY_RUN, key=key)).status_code == 200
    assert await steps.longest_s() < 0.2  # 0.6 s and more with every group in the answer


@pytest.mark.asyncio
async def test_many_reads_of_one_tenant_leave_the_pool_and_the_other_tenants_reads_alone(harness, pool, monkeypatch):
    monkeypatch.setattr(usage, "POOL_ACQUIRE_TIMEOUT_S", 1.0)
    noisy, quiet = await harness.issue("noisy"), await harness.issue("quiet")
    await _calls(pool, "noisy", 5)
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("LOCK TABLE usage_log IN ACCESS EXCLUSIVE MODE")  # every read is a slow one
            reads = [asyncio.create_task(harness.request("GET", BY_RUN, key=noisy)) for _ in range(15)]
            await asyncio.sleep(0.3)
            other = asyncio.create_task(harness.request("GET", BY_RUN, key=quiet))
            async with pool.acquire(timeout=5) as spare:  # what a key lookup needs
                assert await spare.fetchval("SELECT 1") == 1
            done, _ = await asyncio.wait(reads, timeout=3)
            refused = [task.result() for task in done]
    answers = await asyncio.gather(*reads)
    assert len(refused) == 14 and all(r.status_code == 429 for r in refused)
    assert refused[0].json()["error"]["code"] == "tenant_concurrency_limit" and refused[0].headers["Retry-After"] == "1"
    assert [r.json()["totals"]["requests"] for r in answers if r.status_code == 200] == [5]
    assert (await other).json()["usage_store"] == "ok"


@pytest.mark.asyncio
async def test_reads_sent_together_are_all_answered(harness, pool):
    """A dashboard asks for its days, models and keys at once."""
    key = await harness.issue("acme")
    await _calls(pool, "acme", 5)
    answers = await asyncio.gather(*(harness.request("GET", f"/v1/usage?group_by={group}", key=key)
                                     for group in ("day", "model", "provider", "key", "metadata.run_id")))
    assert [(r.status_code, r.json()["totals"]["requests"]) for r in answers] == [(200, 5)] * 5


@pytest.mark.asyncio
async def test_a_read_that_takes_too_long_gives_its_place_back(harness, pool, monkeypatch):
    monkeypatch.setattr(usage, "READ_TIMEOUT_S", 0.3)
    key = await harness.issue("acme")
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("LOCK TABLE usage_log IN ACCESS EXCLUSIVE MODE")
        slow = await harness.request("GET", BY_RUN, key=key)
    assert slow.status_code == 200 and slow.json()["usage_store"] == "unavailable" and slow.json()["groups"] is None
    monkeypatch.setattr(usage, "READ_TIMEOUT_S", 10.0)
    assert (await harness.request("GET", BY_RUN, key=key)).json()["usage_store"] == "ok"
