"""A provider's error is somebody else's JSON: whatever stands in it, its status decides what becomes of the call (SK3-1).

A 400 whose error type was a list raised a TypeError inside the gateway. The
caller's 400 became a 502 that "may be billed", and five of them closed the
provider for every tenant.
"""
import json

import httpx
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import ProviderError, error_field, error_words, parse_retry_after
from app.adapters.openai import OpenAIAdapter
from app.core.foreign_text import MAX_NAME_CHARS
from app.gateway.errors import from_routing_failure
from tests.adapters.anthropic_fake import FakeAnthropic
from tests.adapters.test_openai_stream import _chunk, _req, _sse
from tests.gateway.conftest import harness  # noqa: F401 - the fixture

TOO_DEEP = 1_000_000  # levels: more than json.loads, or str(), has stack for
ODD = {
    "a list": ["b"], "an object": {"a": 1}, "nested": [[{"a": [None]}]], "a number": 7, "a fraction": 1.5,
    "true": True, "null": None, "empty": "", "half a letter": "\ud83d", "a long text": "x" * 100_000,
}
FIELDS = ("type", "code", "param", "message")
STATUSES = (400, 401, 402, 403, 404, 409, 413, 422, 429, 500, 503, 529)


def openai(status: int, body: bytes) -> OpenAIAdapter:
    answer = httpx.Response(status, content=body, headers={"content-type": "application/json"})
    return OpenAIAdapter("https://api.openai.com/v1", "k", transport=httpx.MockTransport(lambda request: answer))


def claude(status: int, body: bytes) -> AnthropicAdapter:
    answer = httpx2.Response(status, content=body, headers={"content-type": "application/json"})
    return AnthropicAdapter("https://api.anthropic.com", "k", http_client=FakeAnthropic(answer).http_client())


PROVIDERS = {"openai": (openai, "gpt-4o"), "claude": (claude, "claude-sonnet-5-5")}


async def refusal(adapter, model: str, stream: bool) -> ProviderError:
    """The failure of one call: anything but a ProviderError would be raised here."""
    request = _req(model=model, stream=stream)
    with pytest.raises(ProviderError) as failed:
        if stream:
            async for _ in adapter.stream(request):
                pass
        else:
            await adapter.complete(request)
    return failed.value


def told(error: ProviderError) -> dict:
    """The reply a caller gets for it, written out as the gateway writes it."""
    body = from_routing_failure(error).body()
    written = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    assert len(written) < 3000
    return body["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_the_status_alone_decides_when_a_field_is_not_what_it_should_be(provider, status, stream):
    make, model = PROVIDERS[provider]
    plain = await refusal(make(status, b'{"error": {"message": "no"}}'), model, stream)
    for field in FIELDS:
        for name, value in ODD.items():
            error = {"message": "no", field: value}
            odd = await refusal(make(status, json.dumps({"error": error}).encode()), model, stream)
            assert (odd.kind, odd.status, odd.billable) == (plain.kind, plain.status, plain.billable), (field, name)
            told(odd)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("body", [
    b"", b"null", b"[1]", b'"no"', b'{"error": ["x"]}', b'{"error": "no"}', b'{"error": 7}', b"{", b'{"error": NaN}',
    b"[" * TOO_DEEP + b"]" * TOO_DEEP,
], ids=["empty", "null", "a list", "a text", "a list of errors", "an error in a text", "a number", "cut off", "NaN",
        "too deep"])
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_so_it_does_when_the_whole_body_is_odd(provider, body, stream):
    make, model = PROVIDERS[provider]
    error = await refusal(make(400, body), model, stream)
    assert (error.status, error.billable) == (400, False)
    told(error)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ODD.values(), ids=ODD)
@pytest.mark.parametrize("field", ["type", "code", "message"])
async def test_an_error_inside_a_stream_is_read_the_same_way(field, value):
    chunks = [_chunk({"content": "par"}), {"error": {"message": "no", field: value}}]
    adapter = OpenAIAdapter("https://api.openai.com/v1", "k",
                            transport=httpx.MockTransport(lambda request: _sse(*chunks)))
    error = await refusal(adapter, "gpt-4o", True)
    assert (error.status, error.provider_id) == (502, "openai")


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ODD.values(), ids=ODD)
async def test_so_is_claudes(value):
    event = {"type": "error", "error": {"type": value, "message": "no"}}
    answer = httpx2.Response(200, headers={"content-type": "text/event-stream"},
                             content=f"event: error\ndata: {json.dumps(event)}\n\n".encode())
    adapter = AnthropicAdapter("https://api.anthropic.com", "k", http_client=FakeAnthropic(answer).http_client())
    for stream in (False, True):
        assert (await refusal(adapter, "claude-sonnet-5-5", stream)).status == 502


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status, billed", [(400, "no"), (429, "no")])
async def test_a_callers_mistake_never_closes_the_provider_for_others(harness, status, billed, stream):  # noqa: F811
    body = json.dumps({"error": {"message": "bad", "type": ["b"]}}).encode()
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), openai(status, body)))
    for call in range(7):  # the breaker opens at five
        r = await harness.chat(model="gpt-4o", stream=stream, messages=[{"role": "user", "content": str(call)}])
        assert (r.status_code, r.headers["x-inferroute-billed"]) == (status, billed), r.text


def test_a_field_is_short_text_or_nothing():
    assert [error_field(value) for value in ("a", 429, True, 1.5, ["a"], {"a": 1}, None)] == [
        "a", "429", None, None, None, None, None]
    assert len(error_field("x" * 1000) or "") == MAX_NAME_CHARS


def test_a_message_is_text_whatever_it_was():
    assert [error_words(value) for value in ("a", None, {}, ["a"])] == ["a", "", "", "['a']"]
    nested: list = []
    for _ in range(TOO_DEEP):
        nested = [nested]
    assert error_words(nested) == ""


@pytest.mark.parametrize("value", ["soon", "1e400", "nan", "\x00", "Mon, 32 Foo 2020", "9" * 5000,
                                   "Mon, 01 Jan 2020 10:00:00 +9999999999999"])
def test_a_retry_after_that_is_none_is_left_out(value):
    assert parse_retry_after(value) is None
