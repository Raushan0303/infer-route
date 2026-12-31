"""No byte goes to a provider that the hold did not count (MONEY-N1).

An assistant message's `refusal` was sent and not counted: 20 calls with
3.6 MB each in it passed a $1 cap and spent $32. A list of the fields that
are read forgets the next one the same way, so these tests go over every
field of every model a request is made of, and compare the body the real
adapters put on the wire with what measure_input() counted for it.

One byte is counted as one token at least (bytes_per_token is at most 1), and
no byte-level tokenizer makes more tokens than bytes, so counted >= sent is
what makes the hold an upper bound.
"""
import json
import random

import httpx
import pytest
from pydantic import BaseModel

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import ProviderError
from app.adapters.openai import OpenAIAdapter
from app.budget import estimate
from app.budget.estimate import measure_input
from app.gateway import models
from app.gateway.models import CLAUDE_REASONING_FORMAT, InferRouteRequest
from app.gateway.routes import _named_upstream
from tests.adapters.anthropic_fake import FakeAnthropic, message, text

BIG = "नमस्ते \"quoted\"\n\\path\t" * 1200  # needs escaping and more than a byte a character: no size but its own fits
BIG_BYTES = len(BIG.encode())
IMAGE = "https://example.com/" + "i" * 50


# --------------------------------------------------------------------------
# The bodies the adapters really send
# --------------------------------------------------------------------------

STREAM = (b'data: {"id":"c","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
          b'data: {"id":"c","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
          b'data: [DONE]\n\n')


async def openai_body(request: InferRouteRequest) -> bytes:
    """The body of the call as a stream, the larger of the two: a stream also asks for its usage."""
    sent: list[bytes] = []

    def provider(http_request: httpx.Request) -> httpx.Response:
        sent.append(http_request.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=STREAM)

    adapter = OpenAIAdapter("http://openai.test/v1", "k", openai_fields=True, default_max_tokens=16384,
                            output_cap_field="max_completion_tokens", transport=httpx.MockTransport(provider))
    try:
        async for _ in adapter.stream(request):
            pass
    finally:
        await adapter.close()
    return sent[0]


async def claude_body(request: InferRouteRequest) -> bytes:
    fake = FakeAnthropic(message(text("ok")))
    adapter = AnthropicAdapter("https://claude.test/v1", "k", http_client=fake.http_client(), cache_per_tenant=True)
    try:
        await adapter.complete(request)
    except ProviderError as error:
        if not fake.requests:
            raise
        assert error.code == "schema_validation_failed"  # "ok" is not the JSON a strict schema asked for
    finally:
        await adapter.close()
    return fake.requests[0].content


BODIES = {"openai": openai_body, "claude": claude_body}


async def sent_bytes(provider: str, request: InferRouteRequest) -> int | None:
    """The bytes of the body `provider` gets for `request`, less its image URLs; None when it refuses the request."""
    try:
        body = await BODIES[provider](_named_upstream(request, "t_0123456789abcdef"))  # as the route sends it
    except ProviderError as error:
        assert error.status == 400, error  # a field this provider cannot honour: nothing was sent
        return None
    return len(body) - body.count(IMAGE.encode()) * len(IMAGE)


def counted_bytes(request: InferRouteRequest) -> int:
    """What the hold counts for the request itself, without the allowance for the provider's own tool instructions."""
    counted = measure_input(request, bytes_per_token=1.0, tokens_per_image=0).tokens
    return counted - (estimate._TOKENS_FOR_TOOLS if request.tools else 0)


# --------------------------------------------------------------------------
# Every field of a request, with a value that fills it
# --------------------------------------------------------------------------

SCHEMA = {"type": "object", "description": BIG, "required": ["q"], "properties": {
    "q": {"type": "string", "minLength": 3, "pattern": "^\\d+'s \"x\"$"}, "n": {"type": "integer", "maximum": 9}}}
FUNCTION = {"name": "lookup", "description": BIG, "parameters": SCHEMA, "strict": True}
TOOL = {"type": "function", "function": FUNCTION}
FORCEABLE = "claude-haiku-4-5"  # a Claude model that takes a forced tool choice
MARK = {"type": "ephemeral", "ttl": "5m"}
CALL = {"id": "call_1", "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"q": BIG, "floats": [1e15, 12345678901234567.0]})}}
THOUGHT = {"type": "reasoning.text", "format": CLAUDE_REASONING_FORMAT, "text": BIG, "signature": BIG}


def turn(**fields) -> list[dict]:
    """A conversation whose assistant turn has `fields`."""
    return [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", **fields},
            {"role": "user", "content": "go on"}]


def ask(part: dict) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]


def detail(**fields) -> dict:
    return {"messages": turn(reasoning_details=[{**THOUGHT, "text": "t", "signature": "s", **fields}])}


def schema_format(**fields) -> dict:
    return {"response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "schema": SCHEMA, **fields}}}


def named(kind: type[BaseModel], **examples: dict) -> dict[tuple[str, str], dict]:
    return {(kind.__name__, field): request_fields for field, request_fields in examples.items()}


# (model, field) -> the request fields that fill it. A field missing here fails
# test_every_field_of_a_request_has_an_example, so a new one cannot be added uncounted.
EXAMPLES: dict[tuple[str, str], dict] = {
    **named(
        models.InferRouteRequest,
        messages={"messages": [{"role": "user", "content": BIG}]}, model={"model": "claude-sonnet-5-5"},
        max_tokens={"max_tokens": 9}, max_completion_tokens={"max_completion_tokens": 9},
        temperature={"temperature": 0.123456789}, top_p={"top_p": 0.123456789}, stop={"stop": [BIG]},
        seed={"seed": 2**60}, frequency_penalty={"frequency_penalty": 0.123456789},
        presence_penalty={"presence_penalty": 0.123456789}, tools={"tools": [TOOL]},
        tool_choice={"model": FORCEABLE, "tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "lookup"}}},
        parallel_tool_calls={"tools": [TOOL], "parallel_tool_calls": False}, response_format=schema_format(),
        reasoning_effort={"reasoning_effort": "low"}, user={"user": "u" * 256}, n={"n": 1},
        logprobs={"logprobs": False}, top_logprobs={}, stream={"stream": True},
        stream_options={"stream": True, "stream_options": {"include_usage": True, "include_obfuscation": True}},
        metadata={"metadata": {"campaign": "m" * 512}}, namespace={"namespace": "n" * 64},
        prompt_cache={"prompt_cache": "1h"}, store={"store": True}, service_tier={"service_tier": "default"},
        safety_identifier={"safety_identifier": "s" * 256}, prompt_cache_key={"prompt_cache_key": BIG},
        prompt_cache_retention={"prompt_cache_retention": "24h"}, verbosity={"verbosity": "high"},
        logit_bias={"logit_bias": {str(token): -100 for token in range(5000)}},
        prediction={"prediction": {"type": "content", "content": BIG}},
        web_search_options={"web_search_options": {"user_location": BIG}}, modalities={"modalities": ["text"]}),
    **named(
        models.InferRouteMessage,
        role={"messages": [{"role": "developer", "content": BIG}, *turn(), {"role": "system", "content": BIG}]},
        content={"messages": turn(content=BIG)}, name={"messages": [{"role": "user", "content": "q", "name": BIG}]},
        tool_calls={"messages": turn(tool_calls=[CALL])},
        tool_call_id={"messages": [*turn()[:1], {"role": "assistant", "content": None, "tool_calls": [CALL]},
                                   {"role": "tool", "tool_call_id": BIG, "content": BIG}]},
        refusal={"messages": turn(content=None, refusal=BIG)}, annotations={"messages": turn(annotations=[BIG])},
        audio={"messages": turn(audio=None)}, function_call={"messages": turn(function_call=None)},
        reasoning_details={"messages": turn(reasoning_details=[THOUGHT])}),
    **named(models.TextPart, type={"messages": ask({"type": "text", "text": "t"})},
            text={"messages": ask({"type": "text", "text": BIG})},
            cache_control={"messages": ask({"type": "text", "text": "t", "cache_control": MARK})}),
    **named(models.CacheControl, type={"messages": ask({"type": "text", "text": "t", "cache_control": MARK})},
            ttl={"messages": ask({"type": "text", "text": "t", "cache_control": {**MARK, "ttl": "1h"}}),
                 "prompt_cache": "1h"}),
    **named(models.ImagePart, type={"messages": ask({"type": "image_url", "image_url": {"url": IMAGE}})},
            image_url={"messages": ask({"type": "image_url", "image_url": {"url": IMAGE}})}),
    **named(models.ImageURL, url={"messages": ask({"type": "image_url", "image_url": {"url": IMAGE}})},
            detail={"messages": ask({"type": "image_url", "image_url": {"url": IMAGE, "detail": "high"}})}),
    **named(models.ToolCall, id={"messages": turn(tool_calls=[{**CALL, "id": BIG}])},
            type={"messages": turn(tool_calls=[CALL])}, function={"messages": turn(tool_calls=[CALL])}),
    **named(models.FunctionCall,
            name={"messages": turn(tool_calls=[{**CALL, "function": {"name": BIG, "arguments": "{}"}}])},
            arguments={"messages": turn(tool_calls=[CALL])}),
    **named(models.ReasoningDetail, type=detail(type="reasoning.encrypted", data=BIG), format=detail(),
            index=detail(index=0), id=detail(id=BIG), text=detail(text=BIG), signature=detail(signature=BIG),
            data=detail(type="reasoning.encrypted", data=BIG),
            summary=detail(type="reasoning.summary", summary=BIG),
            from_model=detail(type="fallback", from_model=BIG, to_model="m"),
            to_model=detail(type="fallback", from_model="m", to_model=BIG), text_offset=detail(text_offset=1),
            tool_call_offset=detail(tool_call_offset=0), question_digest=detail(question_digest=BIG)),
    **named(models.Tool, type={"tools": [TOOL]}, function={"tools": [TOOL]},
            cache_control={"tools": [{**TOOL, "cache_control": MARK}]}),
    **named(models.FunctionDefinition, name={"tools": [{"type": "function", "function": {"name": BIG}}]},
            description={"tools": [{"type": "function", "function": {"name": "f", "description": BIG}}]},
            parameters={"tools": [{"type": "function", "function": {"name": "f", "parameters": SCHEMA}}]},
            strict={"tools": [TOOL]}),
    **named(models.NamedToolChoice, type={"model": FORCEABLE, "tools": [TOOL], "tool_choice": "required"},
            function={"model": FORCEABLE, "tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
    **named(models.NamedFunction, name={
        "model": FORCEABLE, "tools": [{"type": "function", "function": {"name": BIG}}],
        "tool_choice": {"type": "function", "function": {"name": BIG}}}),
    **named(models.TextFormat, type={"response_format": {"type": "text"}}),
    **named(models.JSONObjectFormat, type={"response_format": {"type": "json_object"}}),
    **named(models.JSONSchemaFormat, type=schema_format(), json_schema=schema_format()),
    **named(models.JSONSchemaSpec, name=schema_format(name=BIG), description=schema_format(description=BIG),
            schema_=schema_format(), strict=schema_format(strict=True)),
    **named(models.StreamOptions, include_usage={"stream": True, "stream_options": {"include_usage": True}},
            include_obfuscation={"stream": True, "stream_options": {"include_obfuscation": True}}),
}


def request_models() -> dict[str, type[BaseModel]]:
    """Every model a request can hold, by name: the request itself and whatever its fields' types name."""
    found: dict[str, type[BaseModel]] = {}

    def visit(annotation: object) -> None:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if annotation.__name__ not in found:
                found[annotation.__name__] = annotation
                for field in annotation.model_fields.values():
                    visit(field.annotation)
                    for extra in field.metadata:
                        visit(extra)
            return
        for argument in getattr(annotation, "__args__", ()):
            visit(argument)

    visit(InferRouteRequest)
    return found


def chat(**fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "q"}], **fields})


def test_every_field_of_a_request_has_an_example():
    """A field added to a request must get an example here, and so a check that its bytes are counted."""
    fields = {(name, field) for name, model in request_models().items() for field in model.model_fields}
    assert fields == set(EXAMPLES)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(BODIES))
@pytest.mark.parametrize("where", sorted(EXAMPLES), ids=".".join)
async def test_no_field_sends_more_bytes_than_the_hold_counts(where, provider):
    request = chat(**EXAMPLES[where])
    sent = await sent_bytes(provider, request)
    if sent is not None:
        assert sent <= counted_bytes(request)


# --------------------------------------------------------------------------
# Any mix of them, many times over
# --------------------------------------------------------------------------

_AWKWARD = ["a", " ", "\n", "\"", "\\", "'", "{", "}", "\x01", "é", "न", "漢", "🚀", "1e15", "{x: 'y'}", "\u2028"]


def some_text(rng: random.Random, longest: int = 40) -> str:
    return "x" + "".join(rng.choice(_AWKWARD) for _ in range(rng.randint(0, longest)))


def some_schema(rng: random.Random, depth: int = 0) -> dict:
    """A JSON schema with keywords Claude cannot enforce, which its SDK moves into descriptions."""
    kind = rng.choice(["object", "object", "array", "string", "integer"]) if depth else "object"
    schema: dict = {"type": kind}
    if rng.random() < 0.4:
        schema["description"] = some_text(rng)
    if kind == "object":
        schema["properties"] = {} if depth > 2 else {
            some_text(rng, 4): some_schema(rng, depth + 1) for _ in range(rng.randint(0, 4))}
        if rng.random() < 0.5:
            schema["maxProperties"] = 9
    elif kind == "array":
        schema.update(items=some_schema(rng, depth + 1), maxItems=rng.randint(1, 99), uniqueItems=True)
    elif kind == "string":
        schema.update(pattern=some_text(rng), minLength=1, examples=[some_text(rng), {"deep": [some_text(rng)]}])
    else:
        schema.update(minimum=-1.5, multipleOf=1e15)
    return schema


def some_arguments(rng: random.Random) -> str:
    return json.dumps({some_text(rng, 5): rng.choice([some_text(rng), 1e15, 12345678901234567.0, 1e-7, None,
                                                      [1e20] * 20, {"q": some_text(rng)}])
                       for _ in range(rng.randint(0, 4))}, ensure_ascii=rng.random() < 0.5)


def some_messages(rng: random.Random) -> list[dict]:
    """A conversation both providers take, with system messages, tool turns, images and thinking anywhere."""
    messages: list[dict] = [{"role": "system", "content": some_text(rng)} for _ in range(rng.randint(0, 2))]
    messages.append({"role": "user", "content": some_text(rng)})
    for number in range(rng.randint(0, 8)):
        step = rng.choice(["ask", "answer", "tools", "system"])
        if step == "ask":
            parts = [{"type": "text", "text": some_text(rng)}, {"type": "image_url", "image_url": {"url": IMAGE}}]
            messages.append({"role": "user", "content": rng.sample(parts, rng.randint(1, 2)), "name": some_text(rng)})
        elif step == "answer":
            messages.append({"role": "assistant", "content": some_text(rng), "refusal": some_text(rng),
                             "reasoning_details": [{**THOUGHT, "text": some_text(rng), "signature": some_text(rng),
                                                    "text_offset": rng.randint(0, 20)}
                                                   for _ in range(rng.randint(0, 3))]})
        elif step == "tools":
            ids = [f"call_{number}_{index}" for index in range(rng.randint(1, 4))]
            messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "f", "arguments": some_arguments(rng)}}
                for call_id in ids]})
            messages += [{"role": "tool", "tool_call_id": call_id, "content": some_text(rng)} for call_id in ids]
        else:
            messages.append({"role": rng.choice(["system", "developer"]), "content": some_text(rng)})
    return [*messages, {"role": "user", "content": "go on"}]


def some_request(rng: random.Random) -> InferRouteRequest:
    fields: dict = {
        "tools": [{"type": "function", "function": {
            "name": f"tool_{index}", "description": some_text(rng), "strict": rng.random() < 0.5,
            "parameters": rng.choice([None, some_schema(rng)])}} for index in range(rng.randint(1, 4))],
        "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": some_schema(rng)}},
        "stop": [some_text(rng) for _ in range(rng.randint(1, 4))], "user": "u" * rng.randint(1, 64),
        "prediction": {"type": "content", "content": some_text(rng)}, "prompt_cache_key": some_text(rng),
        "service_tier": "auto", "reasoning_effort": "low", "parallel_tool_calls": False,
        "prompt_cache": rng.choice(["5m", "1h", "off"]),
    }
    chosen = rng.sample(sorted(fields), rng.randint(0, len(fields)))
    return chat(messages=some_messages(rng), **{name: fields[name] for name in chosen})


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(BODIES))
async def test_no_mix_of_fields_sends_more_bytes_than_the_hold_counts(provider):
    sent_any = 0
    for seed in range(300):
        request = some_request(random.Random(seed))
        sent = await sent_bytes(provider, request)
        if sent is not None:
            sent_any += 1
            assert sent <= counted_bytes(request), f"seed {seed}: sent {sent}, counted {counted_bytes(request)}"
    assert sent_any > 200  # the mixes are requests the provider takes, not ones it refuses unsent


# --------------------------------------------------------------------------
# What the count must not do
# --------------------------------------------------------------------------

@pytest.mark.parametrize("fields", [
    {"metadata": {"campaign": "m" * 512}}, {"user": "u" * 256}, {"safety_identifier": "s" * 256}, {"stream": True},
    {"store": True}, {"prompt_cache": "1h"}, {"namespace": "docs"},
    {"messages": turn(annotations=[BIG])},
    {"messages": turn(reasoning_details=[{**THOUGHT, "text": "t", "signature": "s", "summary": BIG}])},
], ids=lambda fields: next(iter(fields)))
def test_what_never_leaves_the_gateway_is_not_held_for(fields):
    without = {"messages": turn(reasoning_details=[{**THOUGHT, "text": "t", "signature": "s"}])
               if "reasoning_details" in str(fields) else turn()} if "messages" in fields else {}
    assert counted_bytes(chat(**fields)) == counted_bytes(chat(**without))


def test_an_images_url_is_priced_by_its_pixels_not_its_bytes():
    small, large = ({"messages": ask({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})}
                    for data in ("AA==", "A" * 400_000))
    assert counted_bytes(chat(**small)) == counted_bytes(chat(**large))
    assert measure_input(chat(**large), bytes_per_token=1, tokens_per_image=0).images == 1


@pytest.mark.parametrize("arguments", ["1.5 is not an object", "[1.5" + "[" * 100_000, "{\"n\": 1.5"])
def test_arguments_that_are_not_json_are_counted_as_text(arguments):
    """The provider that reads them refuses them (a 400); the hold must not fail first."""
    request = chat(messages=turn(tool_calls=[{**CALL, "function": {"name": "f", "arguments": arguments}}]))
    assert counted_bytes(request) >= len(arguments)
