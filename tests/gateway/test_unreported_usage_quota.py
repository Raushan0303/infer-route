"""A served answer whose provider sent no usage that can be read still uses the tenant's token quota."""
import httpx
import pytest

from tests.adapters.test_openai_stream import Upstream, _adapter
from tests.gateway.app_harness import Limits


@pytest.mark.asyncio
async def test_an_answer_with_unreadable_usage_uses_the_tokens_it_held(harness):
    body = {"choices": [{"message": {"content": "ANSWER"}, "finish_reason": "stop"}], "usage": [1]}
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(Upstream(httpx.Response(200, json=body)))))
    harness.keys_mode()
    harness.quotas()
    key = await harness.issue("acme", limits=Limits(daily_tokens=1500))
    # Each call holds over 1000 tokens: the second fits only if the first gave all of them back.
    answers = [(await harness.chat(key, model="gpt-4o", max_tokens=1000)).status_code for _ in range(2)]
    assert answers == [200, 429]
