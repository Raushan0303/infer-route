"""app/main.py's lifespan gives its Redis clients one breaker per Redis server (SK-P21-2).

The limits, the exact and semantic caches and the classifier's cache all use
INFERROUTE_REDIS_URL unless INFERROUTE_LEDGER_REDIS_URL names another Redis
for the limits. A breaker per client let a hung Redis cost a request one
timeout per client before each breaker opened (five for the first request,
then one more): tests/chaos/test_outage_table.py has the request-level row.
These run the real lifespan (on the test settings' closed Redis port) and
check what it built.
"""
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def breaker(client):
    return client.connection_pool.breaker


@pytest.fixture
def started(monkeypatch):
    monkeypatch.setattr(settings, "health_check_interval_s", 3600.0)

    def start():
        return TestClient(app, base_url="http://127.0.0.1")
    return start


def test_every_client_of_the_gateways_redis_shares_one_breaker(started, monkeypatch):
    monkeypatch.setattr(settings, "ledger_redis_url", "")
    with started():
        limits, cache = app.state.limits_redis, app.state.redis
        classifier = app.state.registry._strategy._classifier._redis
        assert breaker(limits) is breaker(cache) is breaker(classifier)
        assert breaker(limits).name == "ledger, classifier, cache"
        # Each keeps a pool of its own (PERF-06).
        assert len({id(client.connection_pool) for client in (limits, cache, classifier)}) == 3


def test_a_ledger_redis_of_its_own_has_a_breaker_of_its_own(started, monkeypatch):
    monkeypatch.setattr(settings, "ledger_redis_url", "redis://127.0.0.1:2/0")  # another closed port
    with started():
        limits, cache = app.state.limits_redis, app.state.redis
        classifier = app.state.registry._strategy._classifier._redis
        assert breaker(cache) is breaker(classifier)
        assert breaker(limits) is not breaker(cache)
        assert breaker(limits).name == "ledger"


def test_each_start_of_the_app_begins_with_every_breaker_shut(started, monkeypatch):
    monkeypatch.setattr(settings, "ledger_redis_url", "")
    with started():
        first = breaker(app.state.limits_redis)
        for _ in range(settings.redis_breaker_failures):
            first.record_failure(TimeoutError("no answer"))
        assert first.is_open
    with started():
        again = breaker(app.state.limits_redis)
        assert again is not first and not again.is_open
