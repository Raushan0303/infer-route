"""Limits from the key registry: requests per minute and token quotas, per tenant and per key."""
import pytest

from app.auth.keys import Limits
from app.core.constants import RATE_LIMIT_KEY_PREFIX
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.models import InferRouteUsage
from app.ratelimit.token_bucket import TokenBucketRateLimiter
from tests.gateway.app_harness import ADMIN_TOKEN, reply


async def statuses(harness, key, n, **fields) -> list[int]:
    return [(await harness.chat(key, **fields)).status_code for _ in range(n)]


@pytest.mark.asyncio
async def test_a_tenants_plan_sizes_its_bucket(harness):
    harness.sonnet()
    harness.keys_mode()
    harness.rate_limits()
    await harness.keys.set_tenant_limits("acme", Limits(requests_per_minute=3))
    one, two = await harness.issue("acme", "one"), await harness.issue("acme", "two")
    assert await statuses(harness, one, 2) == [200, 200]
    assert await statuses(harness, two, 2) == [200, 429]  # the keys share the tenant's 3 per minute
    other = await harness.issue("other")
    assert await statuses(harness, other, 4) == [200] * 4  # the default bucket is far larger


@pytest.mark.asyncio
async def test_a_keys_own_limit_applies_on_top_of_its_tenants(harness):
    harness.sonnet()
    harness.keys_mode()
    harness.rate_limits()
    limited = await harness.issue("acme", "batch", limits=Limits(requests_per_minute=1))
    free = await harness.issue("acme", "interactive")
    assert await statuses(harness, limited, 2) == [200, 429]
    assert await statuses(harness, free, 2) == [200, 200]


@pytest.mark.asyncio
async def test_a_429_says_when_to_retry_and_buckets_expire(harness):
    harness.sonnet()
    harness.keys_mode()
    harness.rate_limits()
    key = await harness.issue("acme", limits=Limits(requests_per_minute=1))
    await harness.chat(key)
    r = await harness.chat(key)
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"
    assert 1 <= int(r.headers["retry-after"]) <= 60
    tenant_bucket = f"{RATE_LIMIT_KEY_PREFIX}:{tenant_id_for_name('acme')}:tokens"
    assert 0 < await harness.redis.ttl(tenant_bucket)


@pytest.mark.asyncio
async def test_the_admin_is_not_rate_limited(harness):
    harness.keys_mode()
    harness.rate_limits()
    await harness.keys.set_tenant_limits("acme", Limits(requests_per_minute=1))
    for _ in range(3):
        assert (await harness.request("GET", "/v1/admin/tenants", key=ADMIN_TOKEN)).status_code == 200


@pytest.mark.asyncio
async def test_a_tenants_token_quota_comes_from_its_plan(harness):
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=600, output_tokens=100)))
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1500))
    key = await harness.issue("acme")
    # Changed on purpose (MON-11): a call must fit its bound under the quota,
    # so these calls cap their output; without it, the bound (16,384 output
    # tokens) is larger than the whole quota (see the next test but one).
    # Each is held at about 600 and settles to 700: 700, 1400, and the third does not fit.
    assert await statuses(harness, key, 3, max_tokens=100) == [200, 200, 429]
    r = await harness.chat(key, max_tokens=100)
    assert r.json()["error"]["code"] == "quota_exceeded" and "tenant" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_a_keys_token_quota_is_its_own(harness):
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=600, output_tokens=100)))
    harness.keys_mode()
    harness.quotas()
    capped = await harness.issue("acme", "capped", limits=Limits(monthly_tokens=1000))
    other = await harness.issue("acme", "other")
    assert await statuses(harness, capped, 2, max_tokens=100) == [200, 429]  # max_tokens: see the test above
    r = await harness.chat(capped, max_tokens=100)
    assert "API key" in r.json()["error"]["message"]
    assert await statuses(harness, other, 2) == [200, 200]


@pytest.mark.asyncio
async def test_concurrent_calls_cannot_all_pass_a_token_quota(harness):
    # The quota used to be read before each call and counted after it, so
    # thirty concurrent calls all saw an empty counter and all ran.
    import asyncio

    from app.budget.estimate import token_bound
    from app.core.config import settings
    from app.gateway.models import InferRouteRequest
    from tests.gateway.app_harness import FakeAdapter

    gate = asyncio.Event()

    class Slow(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            self.requests.append(request)
            await gate.wait()
            return reply(usage=InferRouteUsage(input_tokens=20, output_tokens=200))

    adapter = Slow()
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    harness.keys_mode()
    enforcer = harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    key = await harness.issue("acme")

    tasks = [asyncio.create_task(harness.chat(key, max_tokens=200)) for _ in range(30)]
    while sum(task.done() for task in tasks) + len(adapter.requests) < 30:
        await asyncio.sleep(0.01)
    gate.set()
    statuses = [r.status_code for r in await asyncio.gather(*tasks)]
    bound = token_bound(InferRouteRequest.model_validate({"model": "claude-sonnet-5-5", "max_tokens": 200,
                                                          "messages": [{"role": "user", "content": "hi"}]}),
                        app_registry(harness), bytes_per_token=settings.budget_bytes_per_token,
                        tokens_per_image=settings.budget_tokens_per_image,
                        assumed_output_tokens=settings.budget_assumed_output_tokens)
    admitted = statuses.count(200)
    # Changed on purpose (MON-11): let in only while a whole bound fits, holds
    # counted, so the calls in flight never hold more than the limit. Before,
    # a call was let in while the counter was under it, one bound over at most.
    assert admitted == 1000 // bound
    assert statuses.count(429) == 30 - admitted
    daily, _ = await enforcer.used(tenant_id_for_name("acme"))
    assert daily == admitted * 220 and admitted * bound <= 1000


@pytest.mark.asyncio
async def test_a_failed_call_gives_its_quota_hold_back(harness):
    from app.adapters.errors import ProviderError
    from tests.gateway.app_harness import FakeAdapter

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",),
                                 FakeAdapter(ProviderError.unavailable("anthropic", "down"))))
    harness.keys_mode()
    enforcer = harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    key = await harness.issue("acme")
    assert (await harness.chat(key, max_tokens=200)).status_code == 502
    assert await enforcer.used(tenant_id_for_name("acme")) == (0, 0)



class _RedisAway:
    """The rate limiter's Redis, unreachable: the limiter lets requests through."""

    def register_script(self, script):
        async def run(**_):
            raise ConnectionError("Redis is away")
        return run


@pytest.mark.asyncio
async def test_a_limiter_that_failed_open_sends_no_remaining_count(harness):
    # It does not know what is left, and "0" would tell a client to back off for nothing.
    harness.sonnet()
    harness.keys_mode()
    harness.rate_limits()
    key = await harness.issue("acme")
    assert (await harness.chat(key)).headers["X-RateLimit-Remaining"].isdigit()
    harness.set_state(rate_limiter=TokenBucketRateLimiter(_RedisAway()))
    r = await harness.chat(key)
    assert r.status_code == 200
    assert "X-RateLimit-Remaining" not in r.headers


def app_registry(harness):
    from app.main import app
    return app.state.registry.get_all()
