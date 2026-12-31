"""The real app with its limits on a Redis that hangs: every request is answered quickly, and every cap holds.

At abdea11 each Redis step of a request waited redis-py's 5 s default on a
Redis that accepts connections and never answers, and the rate limit and
the quota then let the request through uncounted (RR-7, SEC-G2). The Redis
here is a loopback socket that never answers (tests/core/test_redis_store.py).
"""
import socket
import time

import pytest
import pytest_asyncio

from app.auth.keys import Limits
from app.budget.ledger import BudgetLedger
from app.core.config import settings
from app.core.redis_store import redis_client
from app.ratelimit.quota import QuotaEnforcer
from app.ratelimit.token_bucket import TokenBucketRateLimiter


@pytest_asyncio.fixture
async def hung_limits(harness, monkeypatch):
    """The harness's rate limiter, quota and ledger on one client of a Redis that never answers."""
    monkeypatch.setattr(settings, "redis_socket_timeout_s", 0.2)
    monkeypatch.setattr(settings, "redis_connect_timeout_s", 0.2)
    monkeypatch.setattr(settings, "redis_breaker_failures", 3)
    monkeypatch.setattr(settings, "redis_breaker_cooldown_s", 30.0)
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    client = redis_client(f"redis://127.0.0.1:{server.getsockname()[1]}/0", name="test-hung-gateway")
    harness.set_state(rate_limiter=TokenBucketRateLimiter(client), quota_enforcer=QuotaEnforcer(client),
                      budget_ledger=BudgetLedger(client))
    yield client
    await client.aclose()
    server.close()


@pytest.mark.asyncio
async def test_on_a_hung_redis_each_cap_holds_and_no_request_waits_long(harness, hung_limits):
    adapter = harness.sonnet()
    harness.keys_mode()
    await harness.keys.set_tenant_limits("rpm", Limits(requests_per_minute=2, quota_on_outage="local"))
    await harness.keys.set_tenant_limits("capped", Limits(monthly_usd=5.0, quota_on_outage="local"))
    rpm, capped, quota_only = [await harness.issue(name) for name in ("rpm", "capped", "quota-only")]

    started = time.monotonic()
    rpm_statuses = [(await harness.chat(rpm)).status_code for _ in range(4)]
    capped_reply = await harness.chat(capped)
    quota_reply = await harness.chat(quota_only)
    elapsed = time.monotonic() - started

    assert rpm_statuses == [200, 200, 429, 429]  # counted in this process
    assert capped_reply.status_code == 503 and capped_reply.json()["error"]["code"] == "limits_unavailable"
    assert int(capped_reply.headers["Retry-After"]) >= 20  # the breaker's cooldown, not a blind retry
    assert quota_reply.status_code == 503 and quota_reply.json()["error"]["code"] == "limits_unavailable"
    assert len(adapter.requests) == 2
    # Three timeouts of 0.2 s open the breaker; after that nothing waits on Redis. It was 5 s a step.
    assert elapsed < 2.0, elapsed
