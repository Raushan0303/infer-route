"""How long a call waits when usage_log does not answer, in seconds, on a loop whose time only a wait moves.

The other tests set these limits to a few milliseconds and check that a wait ends. None said how long it is, so
a limit twice as long passed every one (tests/mutation/equivalent.json called that tuning): a client then waits
20 s for its 503, and not 10.
"""
import asyncio
from datetime import datetime, timezone

import fakeredis
import pytest

from app.budget import rebuild
from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable, budget_scopes
from tests.budget.test_hung_postgres import HungPostgres
from tests.virtual_time import run_in_virtual_time


async def never(*_args, **_options):
    await asyncio.Event().wait()


class NoConnection:
    """A Postgres that never gives a connection."""

    get_pool = staticmethod(never)


def month():
    return budget_scopes("t", None, tenant_monthly_usd=10.0, tenant_daily_usd=None)[0]


def seconds_until(error: type[Exception], call) -> float:
    async def timed() -> float:
        loop = asyncio.get_running_loop()
        began = loop.time()
        with pytest.raises(error):
            await call()
        return loop.time() - began

    return run_in_virtual_time(timed())


def test_a_call_waits_ten_seconds_for_its_tenants_ledger_to_be_rebuilt():
    async def reserve():
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        await BudgetLedger(redis, spend_log=never, timeout_s=1e9).reserve([month()], 1.0)

    assert seconds_until(BudgetStoreUnavailable, reserve) == pytest.approx(10.0)


@pytest.mark.parametrize("ask", [
    lambda: rebuild.spent_in_log(month()),
    lambda: rebuild.tokens_in_log("t", None, datetime.now(timezone.utc)),
], ids=["dollars", "tokens"])
def test_a_sum_of_usage_log_on_a_requests_path_may_take_five_seconds(monkeypatch, ask):
    async def on_a_hung_postgres():
        monkeypatch.setattr(rebuild, "db", postgres := HungPostgres())
        try:
            await ask()
        finally:
            postgres.answers.set()  # the clean-up behind it ends too

    assert seconds_until(TimeoutError, on_a_hung_postgres) == pytest.approx(5.0)


def test_the_nightly_sum_of_every_tenant_may_take_five_minutes(monkeypatch):
    monkeypatch.setattr(rebuild, "db", NoConnection())

    async def reconcile():
        await rebuild.reconcile(BudgetLedger(fakeredis.FakeAsyncRedis(decode_responses=True)))

    assert seconds_until(TimeoutError, reconcile) == pytest.approx(300.0)
