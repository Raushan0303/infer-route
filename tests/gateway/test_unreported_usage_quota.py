"""A served answer whose provider sent no usage that can be read still uses the tenant's token quota."""
import httpx
import pytest

from tests.adapters.test_openai_stream import Upstream, _adapter, _chunk, _sse
from tests.gateway.app_harness import Limits


def answer(stream: bool, usage: object) -> httpx.Response:
    if stream:
        return _sse(_chunk({"content": "ANSWER"}), _chunk({}, "stop"), _chunk(usage=usage))
    body = {"choices": [{"message": {"content": "ANSWER"}, "finish_reason": "stop"}], "usage": usage}
    return httpx.Response(200, json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("usage, answers", [
    ([1], [200, 429]),  # nobody can read it
    (None, [200, 429]),  # a server that does not count
    ({"prompt_tokens": 20, "completion_tokens": 4}, [200, 200]),
])
async def test_an_answer_with_unreadable_usage_uses_the_tokens_it_held(harness, usage, answers, stream):
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(Upstream(answer(stream, usage)))))
    harness.keys_mode()
    harness.quotas()
    key = await harness.issue("acme", limits=Limits(daily_tokens=1900))
    # Each call holds between 1000 and 1500 tokens: the second fits only if the first gave nearly all of them back.
    got = [await harness.chat(key, model="gpt-4o", max_tokens=1000, stream=stream) for _ in range(2)]
    assert [r.status_code for r in got] == answers
    if answers[1] == 429:  # used, not still held: the caller waits for the day to end, not for a call to finish
        assert got[1].json()["error"]["held_by_calls_in_flight"] is False
