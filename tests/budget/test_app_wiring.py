"""app/main.py's own wiring of the money counters: what every other test here builds for itself.

Each of these lines could be dropped from main.py with every other test still
passing, and a quota Redis lost would again start from zero in production.
"""
import asyncio

import pytest
from fastapi.testclient import TestClient

from app import main
from app.core.config import settings


@pytest.fixture
def app_state(monkeypatch):
    """The state of the app as the lifespan builds it, with a stop() that shuts it down."""
    monkeypatch.setattr(settings, "budget_enabled", True)  # off for the other suites (tests/conftest.py)
    monkeypatch.setattr(settings, "quota_enabled", True)
    monkeypatch.setattr(settings, "health_check_interval_s", 3600.0)
    client = TestClient(main.app, base_url="http://127.0.0.1")
    client.__enter__()
    state = main.app.state
    stopped = False

    def stop() -> None:
        nonlocal stopped
        if not stopped:
            stopped = True
            client.__exit__(None, None, None)

    state.stop_app, state.on_the_loop = stop, client.portal.call
    yield state
    stop()


def test_the_apps_counters_are_rebuilt_from_usage_log(app_state):
    assert app_state.quota_enforcer._token_log is main._tokens_on_record
    assert app_state.budget_ledger._spend_log is main.usage_writer.spent_on_record


def test_shutdown_closes_the_late_holds_while_redis_is_still_open(app_state, monkeypatch):
    done = []

    async def never(seconds: float) -> None:
        await asyncio.Event().wait()  # so that only the shutdown can run them

    def close(name: str):
        async def closed() -> None:
            done.append(name)
        return closed

    async def queue() -> None:
        for name, counters in (("budget hold", app_state.budget_ledger), ("quota hold", app_state.quota_enforcer)):
            counters.late_closes._sleep = never
            counters.late_closes.add(close(name))
        app_state.quota_enforcer.outage_use._sleep = never
        app_state.quota_enforcer.outage_use.add(close("outage use"))

    app_state.on_the_loop(queue)
    close_redis = app_state.limits_redis.aclose

    async def closing_redis() -> None:
        done.append("Redis")
        await close_redis()

    monkeypatch.setattr(app_state.limits_redis, "aclose", closing_redis)
    app_state.stop_app()
    assert done == ["budget hold", "quota hold", "outage use", "Redis"]
