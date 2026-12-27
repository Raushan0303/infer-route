"""What a request body counts for covers what its call really holds while a provider works on it (EDGE-U2).

INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT keeps an instance inside its memory only
if that is so. Measured with tracemalloc, which counts bytes, not time.
"""
import gc
import json
import tracemalloc

import httpx
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.gateway import body as body_module
from app.gateway.body import BodyHold, JsonScan
from tests.gateway.test_body_cost import calling, read_counted

IMAGE = "data:image/png;base64," + "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ" + "A" * 1_000_000
CLAUDE, GPT = "claude-sonnet-5-5", "gpt-4.1"
OPENAI_REPLY = {
    "id": "x", "object": "chat.completion", "created": 1, "model": GPT,
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
CLAUDE_REFUSAL = {"type": "error", "error": {"type": "invalid_request_error", "message": "not today"}}


def user(content: object) -> dict:
    return {"role": "user", "content": content}


def tool(index: int, properties: dict) -> dict:
    return {"type": "function", "function": {
        "name": f"f{index}", "description": "d", "parameters": {"type": "object", "properties": properties}}}


def many_tool_calls() -> dict:
    body = calling(*['{"a":1}'] * 1000)
    results = [{"role": "tool", "tool_call_id": f"c{index}", "content": "ok"} for index in range(1000)]
    return {"messages": body["messages"] + results}


SHAPES = {
    "one long text": {"messages": [user("x" * 1_000_000)]},
    "one long text with an emoji": {"messages": [user("x" * 1_000_000 + "😀")]},
    "an image": {"messages": [user([{"type": "image_url", "image_url": {"url": IMAGE}}])]},
    "many short messages": {"messages": [user(f"a{index}") for index in range(4000)]},
    "many short parts": {"messages": [user([{"type": "text", "text": f"a{index}"} for index in range(4000)])]},
    "many small tool calls": many_tool_calls(),
    "many small tools": {"messages": [user("hi")], "tools": [tool(i, {"a": {"type": "string"}}) for i in range(1000)]},
    "a tool with many properties": {
        "messages": [user("hi")], "tools": [tool(0, {f"p{i}": {"type": "string"} for i in range(10_000)})]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [CLAUDE, GPT])
@pytest.mark.parametrize("shape", SHAPES)
async def test_a_body_counts_for_at_least_what_its_call_holds(harness, monkeypatch, shape, model):
    held_at_the_call = []

    def at_the_provider() -> None:
        gc.collect()
        held_at_the_call.append(tracemalloc.get_traced_memory()[0] if tracemalloc.is_tracing() else 0)

    def claude(request: httpx2.Request) -> httpx2.Response:
        at_the_provider()
        return httpx2.Response(400, json=CLAUDE_REFUSAL)  # the request is what is measured: any answer will do

    def openai(request: httpx.Request) -> httpx.Response:
        at_the_provider()
        return httpx.Response(200, json=OPENAI_REPLY)

    harness.providers(
        anthropic=(CLAUDE, ("claude-*",), AnthropicAdapter(
            base_url="https://api.anthropic.test", api_key="k",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(claude)))),
        openai=(GPT, ("gpt-*",), adapter := OpenAIAdapter("https://api.openai.test", "k")),
    )
    adapter._client = httpx.AsyncClient(base_url="https://api.openai.test", transport=httpx.MockTransport(openai))
    harness.keys_mode()
    key = await harness.issue("plain")
    counted = []
    set_hold = BodyHold._set
    monkeypatch.setattr(BodyHold, "_set", lambda hold, announced, arrived: (
        counted.append(arrived), set_hold(hold, announced, arrived)))

    def written(body: dict) -> bytes:
        return json.dumps({"model": model, "max_tokens": 10, **body}, ensure_ascii=False).encode()

    async def chat(raw: bytes) -> None:
        await harness.request("POST", "/v1/chat/completions", key=key, content=raw,
                              headers={"content-type": "application/json"})

    await chat(written({"messages": [user("hi")]}))  # what the first call loads is not the body's
    raw = written(SHAPES[shape])  # the client's own copy, made before the measure begins
    counted.clear()
    held_at_the_call.clear()
    gc.collect()
    tracemalloc.start(1)
    try:
        before = tracemalloc.get_traced_memory()[0]
        await chat(raw)
    finally:
        tracemalloc.stop()
    [held] = held_at_the_call
    assert held - before <= 1.1 * max(counted) + 100_000


def test_token_ids_count_for_little():
    """300,000 of them, as many as one embeddings call may send, are a few tens of MiB: six such calls run together."""
    ids = JsonScan(max_values=10**9, max_depth=10)
    ids.feed(json.dumps({"input": list(range(300_000))}).encode())
    assert ids.held_bytes < 20 * 2**20


@pytest.mark.asyncio
async def test_only_an_image_sent_as_data_counts_once_more():
    async def counted_beside_its_json(url: object) -> int:
        body = {"messages": [user([{"type": "image_url", "image_url": {"url": url}}])]}
        _, scan, held = await read_counted(body)
        return held - scan.held_bytes

    assert await counted_beside_its_json(IMAGE) == len(IMAGE)
    assert await counted_beside_its_json("https://example.test/" + "a" * 5000) == 0
    assert await counted_beside_its_json(7) == 0  # the request model's to refuse


@pytest.mark.parametrize("body", [
    {}, {"messages": 1}, {"messages": [1]}, {"messages": [{"content": "data:x"}]}, {"messages": [{"content": [1]}]},
    {"messages": [{"content": [{"image_url": "data:x"}]}]}, {"messages": [{"content": [{"image_url": {}}]}]},
])
def test_a_body_without_an_image_where_one_belongs_is_passed_over(body):
    assert body_module._images_cut_out(body) == 0
