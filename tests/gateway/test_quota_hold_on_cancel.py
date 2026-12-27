"""A call cancelled between its two quota holds gives the first one back (SK-MONEY-5)."""
import asyncio

import pytest

from app.auth.keys import Limits
from app.gateway.tenancy import tenant_id_for_name


@pytest.mark.asyncio
async def test_a_call_cancelled_while_its_keys_quota_is_held_gives_the_tenants_back(harness, monkeypatch):
    provider = harness.sonnet()
    harness.keys_mode()
    quota = harness.quotas()
    key = await harness.issue("acme", limits=Limits(daily_tokens=500_000))
    asked_for_the_key = asyncio.Event()
    reserve = quota.reserve

    async def never_answers_for_the_key(scope, tokens, **options):
        if ":key:" in scope:
            asked_for_the_key.set()
            await asyncio.Event().wait()
        return await reserve(scope, tokens, **options)

    monkeypatch.setattr(quota, "reserve", never_answers_for_the_key)
    call = asyncio.create_task(harness.chat(key, model="claude-sonnet-5-5", max_tokens=1000))
    await asyncio.wait_for(asked_for_the_key.wait(), timeout=10)
    assert (await quota.used(tenant_id_for_name("acme")))[0] > 1000
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    assert await quota.used(tenant_id_for_name("acme")) == (0, 0)
    assert provider.requests == []
