"""A request Python can read and JSON cannot write is the caller's 400, and no provider's failure (SK2-1).

Python's json.loads takes NaN, 1e999, a lone surrogate and very deep nesting.
The SDK then failed to write the request. That counted as a failure of
Claude's, so five such requests from one tenant, none of which left the
gateway, opened Claude's breaker for every tenant.
"""
import json

import httpx
import pytest

from app.adapters import anthropic as anthropic_adapter
from app.adapters.errors import FailureKind, ProviderError
from app.core.config import settings
from app.gateway.errors import from_routing_failure
from app.gateway.models import MAX_OUTPUT_CAP, InferRouteRequest
from tests.adapters.anthropic_fake import FakeAnthropic, message, text
from tests.adapters.test_anthropic_adapter import _adapter as _claude
from tests.adapters.test_anthropic_adapter import _req
from tests.adapters.test_openai_stream import Upstream
from tests.adapters.test_openai_stream import _adapter as _openai
from tests.gateway.app_harness import SONNET, FakeAdapter, Limits, reply
from tests.gateway.conftest import harness  # noqa: F811, F401 - the fixture

HI = [{"role": "user", "content": "hi"}]
ARGUMENTS = "messages[1].tool_calls[0].function.arguments"
SCHEMA = {"type": "object", "properties": {"a": {"type": "number", "maximum": 7}}}


def _tool(strict: bool | None = None) -> dict:
    return {"tools": [{"type": "function", "function": {"name": "f", "strict": strict, "parameters": SCHEMA}}]}


def _format(strict: bool) -> dict:
    return {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": strict,
                                                                       "schema": SCHEMA}}}


def _replayed(arguments: str) -> dict:
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}
    return {"messages": [*HI, {"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "c1", "content": "1"}]}


def _body(model: str, fields: dict, number: str = "7") -> str:
    """The request as text, its 7 written as `number`: httpx would not write a NaN for us."""
    return json.dumps({"model": model, "messages": HI, **fields}).replace(": 7", f": {number}")


async def _send(harness, key: str, body: str) -> httpx.Response:  # noqa: F811
    return await harness.request("POST", "/v1/chat/completions", key=key, content=body,
                                 headers={"content-type": "application/json"})


UNWRITABLE_ARGUMENTS = [
    '{"a": NaN}', '{"a": -Infinity}', '{"a": 1e999}',
    '{"a": "\\ud800"}', '{"\\udfff": 1}',
    '{"a": ' + "9" * 5000 + "}",  # more digits than Python reads
    '{"a":' * 150_000 + "1" + "}" * 150_000,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("body,param", [
    *((_body(SONNET[0], _tool(), number), "tools[0].function.parameters") for number in ("NaN", "1e999")),
    *((_body(SONNET[0], _replayed(arguments)), ARGUMENTS) for arguments in UNWRITABLE_ARGUMENTS),
], ids=["tool NaN", "tool 1e999", "NaN", "-Infinity", "1e999", "surrogate", "surrogate key", "digits", "depth"])
async def test_one_tenants_unwritable_requests_leave_claude_up_for_the_others(  # noqa: F811
        harness, monkeypatch, body, param, stream):
    for limit in ("max_json_depth", "max_json_values"):  # as shipped, the edge refuses the "depth" case by its own limits
        monkeypatch.setattr(settings, limit, 10**6)
    fake = FakeAnthropic(message(text("ok")))
    harness.providers(anthropic=(*SONNET, _claude(fake)))
    harness.keys_mode()
    one, other = await harness.issue("one"), await harness.issue("other")
    if stream:
        body = body[:-1] + ', "stream": true}'
    for _ in range(6):  # one more than opens a breaker
        refused = await _send(harness, one, body)
        assert (refused.status_code, refused.headers["x-inferroute-billed"]) == (400, "no")
        assert (refused.json()["error"]["param"], refused.json()["error"]["code"]) == (param, "invalid_value")
    assert fake.requests == [] and harness.usage_rows == []
    assert (await harness.chat(other)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "gpt-4.1"])
@pytest.mark.parametrize("fields,param", [
    (_tool(strict=True), "tools[0].function.parameters"),
    (_tool(strict=False), "tools[0].function.parameters"),
    (_format(strict=True), "response_format.json_schema.schema"),
    (_format(strict=False), "response_format.json_schema.schema"),
    ({"prediction": {"a": 7}}, "prediction"),
    ({"web_search_options": {"a": 7}}, "web_search_options"),
])
async def test_a_number_json_does_not_have_is_named_whoever_would_serve_it(harness, model, fields, param):  # noqa: F811
    # An OpenAI-compatible provider used to get null for it: a schema the caller did not write.
    provider = FakeAdapter(reply(model=model))
    harness.providers(any=(model, (model,), provider))
    harness.keys_mode()
    refused = await _send(harness, await harness.issue("acme"), _body(model, fields, "NaN"))
    assert (refused.status_code, refused.json()["error"]["param"]) == (400, param)
    assert provider.requests == []


@pytest.mark.parametrize("arguments,sent", [
    ('{"a": "\\ud83d\\ude00", "b": 1e300}', {"a": "\U0001f600", "b": 1e300}),  # a pair is a character
    ("", {}),
])
def test_arguments_json_can_say_go_to_claude_as_they_are(arguments, sent):
    request = InferRouteRequest.model_validate({"model": SONNET[0], **_replayed(arguments)})
    params, _ = _claude(FakeAnthropic()).build_params(request)
    assert params["messages"][1]["content"][0]["input"] == sent


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
async def test_an_output_cap_past_any_sum_is_the_callers_400(harness, field):  # noqa: F811
    # The budget multiplies it by a price: 400 digits were an OverflowError, a 500 for a tenant with a cap.
    harness.providers(anthropic=(*SONNET, FakeAdapter(reply())))
    harness.keys_mode()
    harness.budgets()
    key = await harness.issue("acme", limits=Limits(monthly_usd=1000.0))
    refused = await harness.chat(key, **{field: int("9" * 400)})
    assert (refused.status_code, refused.json()["error"]["param"]) == (400, field)
    assert (await harness.chat(key, **{field: MAX_OUTPUT_CAP})).status_code == 402  # a number, and too dear


# --- The net under those checks: whatever else cannot be written ------


async def _failure(adapter, request: InferRouteRequest, stream: bool) -> Exception:
    with pytest.raises(Exception) as failed:
        if stream:
            [event async for event in adapter.stream(request)]
        else:
            await adapter.complete(request)
    return failed.value


def _never_sent(error: Exception) -> bool:
    return (isinstance(error, ProviderError) and error.kind == FailureKind.UNSUPPORTED
            and from_routing_failure(error).billed == "no")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("value", [float("nan"), "\ud800"])
async def test_a_body_no_one_can_write_charges_no_provider(monkeypatch, value, stream):
    fake, upstream = FakeAnthropic(), Upstream(httpx.Response(200, json={}))
    claude, openai = _claude(fake), _openai(upstream)
    params, dropped = claude.build_params(_req())
    monkeypatch.setattr(claude, "build_params", lambda request: ({**params, "metadata": {"user_id": value}}, dropped))
    monkeypatch.setattr(openai, "payload_for", lambda request: {"model": "gpt-4o", "user": value})
    assert _never_sent(await _failure(claude, _req(), stream))
    assert _never_sent(await _failure(openai, _req(model="gpt-4o"), stream))
    assert fake.requests == [] and upstream.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", [ValueError("x"), RecursionError("x")])
async def test_a_request_that_cannot_be_translated_charges_no_provider(monkeypatch, raised):
    claude = _claude(FakeAnthropic())

    def fail(request):
        raise raised

    monkeypatch.setattr(claude, "build_params", fail)
    assert _never_sent(await _failure(claude, _req(), stream=False))


@pytest.mark.asyncio
async def test_a_failure_once_the_request_went_out_is_never_told_as_unsent(monkeypatch):
    # Nothing may turn it into "billed: no": the provider has the request.
    async def after_sending(request: httpx.Request) -> httpx.Response:
        await request.extensions["trace"]("http11.send_request_headers.started", {})
        raise ValueError("a fault of our own")

    class Opening:
        async def __aenter__(self):
            anthropic_adapter._EXCHANGE.get().sent_at = 1.0
            raise ValueError("a fault of our own")

    claude, openai = _claude(FakeAnthropic()), _openai(Upstream(None))
    monkeypatch.setattr(claude._client.beta.messages, "stream", lambda **params: Opening())
    monkeypatch.setattr(openai, "_client", httpx.AsyncClient(base_url="http://t",
                                                             transport=httpx.MockTransport(after_sending)))
    for adapter, model in ((claude, SONNET[0]), (openai, "gpt-4o")):
        error = await _failure(adapter, _req(model=model), stream=False)
        assert type(error) is ValueError and from_routing_failure(error).billed != "yes"
