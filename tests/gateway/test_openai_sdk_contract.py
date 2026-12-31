"""The official OpenAI Python SDK reads InferRoute's streams: the client contract, checked by the client itself.

The SDK talks to the app in process (httpx2.ASGITransport); fake adapters
stand in for providers, so nothing leaves the process.
"""
import asyncio
import json

import httpx2
import openai
import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamEnd, StreamStart, TextDelta
from app.core.config import settings
from app.gateway.models import FunctionCall, InferRouteUsage, ToolCall
from app.main import app
from tests.gateway.app_harness import reply

MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def _sdk(asgi_app) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        api_key="ir-test-key", base_url="http://test/v1", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=asgi_app), base_url="http://test"),
    )


@pytest.fixture
def client(harness):
    harness.open_mode()
    return _sdk(app)


@pytest.mark.asyncio
async def test_the_sdk_reads_a_text_stream_and_its_usage(harness, client):
    harness.sonnet(reply(content="Sunny, 21 C.", usage=InferRouteUsage(input_tokens=900, output_tokens=12,
                                                                       cache_read_tokens=800)))
    stream = await client.chat.completions.create(model="claude-sonnet-5-5", messages=MESSAGES, stream=True,
                                                  stream_options={"include_usage": True})
    chunks = [chunk async for chunk in stream]
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Sunny, 21 C."
    assert [c.choices[0].finish_reason for c in chunks if c.choices][-1] == "stop"
    last = chunks[-1]
    assert (last.usage.prompt_tokens, last.usage.completion_tokens) == (900, 12)
    assert last.usage.prompt_tokens_details.cached_tokens == 800
    assert last.cost_usd > 0 and last.x_routing["model"] == "claude-sonnet-5-5"


@pytest.mark.asyncio
async def test_the_sdk_assembles_streamed_tool_calls(harness, client):
    call = ToolCall(id="toolu_9", function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}'))
    harness.sonnet(reply(content=None, tool_calls=[call], finish_reason="tool_calls"))
    async with client.chat.completions.stream(model="claude-sonnet-5-5", messages=MESSAGES, tools=TOOLS) as stream:
        final = await stream.get_final_completion()
    choice = final.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.tool_calls[0].id == "toolu_9"
    assert choice.message.tool_calls[0].function.name == "get_weather"
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {"city": "Paris"}


@pytest.mark.asyncio
async def test_the_sdk_raises_on_an_error_part_way(harness, client):
    harness.sonnet([StreamStart("msg_e", "claude-sonnet-5-5"), TextDelta("Sun"),
                    ProviderError("anthropic", FailureKind.PROVIDER, 529, "Overloaded")])
    stream = await client.chat.completions.create(model="claude-sonnet-5-5", messages=MESSAGES, stream=True)
    seen = []
    with pytest.raises(openai.APIError) as e:
        async for chunk in stream:
            seen.append(chunk)
    assert seen and "stopped part-way" in str(e.value)


@pytest.mark.asyncio
async def test_the_sdk_gets_the_http_status_of_an_error_before_the_stream(harness, client):
    harness.sonnet(ProviderError("anthropic", FailureKind.RATE_LIMITED, 429, "slow down", retry_after_s=2))
    with pytest.raises(openai.RateLimitError) as e:
        await client.chat.completions.create(model="claude-sonnet-5-5", messages=MESSAGES, stream=True)
    assert e.value.response.headers["retry-after"] == "2"


def ending_silence_after(comments: int, silence: asyncio.Event):
    """The app, with `silence` set once that many keep-alive comments went out on the wire, however long they take."""
    async def wrapped(scope, receive, send):
        sent = 0

        async def counted(message):
            nonlocal sent
            sent += message.get("body", b"").count(b": keep-alive\n\n")
            if sent >= comments:
                silence.set()
            await send(message)

        await app(scope, receive, counted)
    return wrapped


@pytest.mark.asyncio
async def test_the_sdk_skips_the_keep_alive_comments_of_a_stream_whose_model_thinks(harness, monkeypatch):
    # G2 (package 6): a silent stream gets ": keep-alive" comment lines; the SDK, like every SSE client, skips them.
    monkeypatch.setattr(settings, "stream_keepalive_s", 0.01)
    harness.open_mode()
    thinking = asyncio.Event()  # the model writes on only after three comments: the test waits for them, not a clock
    harness.sonnet([StreamStart("msg_k", "claude-sonnet-5-5"), TextDelta("Sunny"), thinking, TextDelta(", 21 C."),
                    StreamEnd(reply(content="Sunny, 21 C."))])
    stream = await _sdk(ending_silence_after(3, thinking)).chat.completions.create(
        model="claude-sonnet-5-5", messages=MESSAGES, stream=True)
    chunks = [chunk async for chunk in stream]
    assert thinking.is_set()
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Sunny, 21 C."
