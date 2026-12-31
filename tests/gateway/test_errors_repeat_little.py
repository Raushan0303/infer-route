"""No error repeats at length what a caller sent (EDGE-U1).

One 28 MiB body whose unknown field name was 28 MiB long came back in its own
400 three times: 84 MB, 1.16 GiB of memory, 0.5 to 1.2 s of the event loop,
and free to send. So every name in a body is bounded as the body arrives, and
every error reply cuts what it repeats, whoever wrote it.
"""
import json
import random
import tracemalloc
from itertools import pairwise

import pytest
from pydantic import ValidationError

from app.adapters.errors import ProviderError
from app.core.foreign_text import MAX_NAME_CHARS, shortened
from app.gateway.body import MAX_KEY_BYTES, JsonScan
from app.gateway.errors import MAX_MESSAGE_CHARS, GatewayError, from_routing_failure
from app.gateway.models import InferRouteRequest
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.gateway.test_strict_bodies import key  # noqa: F401  (every route's stores, and a tenant's key)

CHAT = "/v1/chat/completions"
LARGEST_ANSWER_BYTES = 2048
KEY = "k" * MAX_KEY_BYTES  # the longest name a body may hold
VALUE = "v" * 900_000  # near the smallest body limit, of 1 MiB
HI = {"role": "user", "content": "hi"}
FUNCTION = {"type": "function", "function": {"name": "f", "parameters": {}}}


def chat(**fields) -> dict:
    return {"model": "claude-sonnet-5-5", "messages": [HI], **fields}


def saying(**fields) -> dict:
    return chat(messages=[{**HI, **fields}])


def assistant(**call) -> dict:
    return chat(messages=[HI, {"role": "assistant", "tool_calls": [{"id": "c", "type": "function", **call}]}])


CHATS = {
    "an unknown field": chat(**{KEY: 1}),
    "an unknown field of a message": saying(**{KEY: 1}),
    "an unknown field of a part": saying(content=[{"type": "text", "text": "a", KEY: 1}]),
    "an unknown field of a tool": chat(tools=[{**FUNCTION, KEY: 1}]),
    "an unknown field of a call": assistant(function={"name": "f", "arguments": "{}", KEY: 1}),
    "an unknown stream option": chat(stream_options={KEY: True}),
    "a token's bias": chat(logit_bias={KEY: "x"}),
    "a metadata key": chat(metadata={KEY: "x"}),
    "a role": saying(role=VALUE),
    "a part's type": saying(content=[{"type": VALUE}]),
    "a tool's type": chat(tools=[{"type": VALUE}]),
    "a call's type": assistant(type=VALUE, function={"name": "f", "arguments": "{}"}),
    "an image's detail": saying(content=[{"type": "image_url", "image_url": {"url": "https://a.b/c", "detail": VALUE}}]),
    "a tool choice": chat(tool_choice=VALUE),
    "the tool chosen": chat(tools=[FUNCTION], tool_choice={"type": "function", "function": {"name": VALUE}}),
    "a response format": chat(response_format={"type": VALUE}),
    "a reasoning effort": chat(reasoning_effort=VALUE),
    "a service tier": chat(service_tier=VALUE),
    "a metadata value": chat(metadata={"a": VALUE}),
    "a namespace": chat(namespace=VALUE),
    "a model": chat(model=VALUE),
    "a schema's reference": chat(response_format={"type": "json_schema", "json_schema": {
        "name": "s", "schema": {"$ref": VALUE}}}),
}


async def assert_refused_briefly(harness, method: str, path: str, api_key: str, body: dict | None = None) -> dict:
    r = await harness.request(method, path, key=api_key, json=body)
    assert 400 <= r.status_code < 500, r.text[:300]
    assert len(r.content) < LARGEST_ANSWER_BYTES
    return r.json()["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CHATS)
async def test_a_chats_refusal_is_short_whatever_it_names(harness, key, case):  # noqa: F811
    error = await assert_refused_briefly(harness, "POST", CHAT, key, CHATS[case])
    assert error["code"] and error["param"]


BODIES = [
    ("/v1/embeddings", {"input": "a", KEY: 1}),
    ("/v1/embeddings", {"input": "a", "model": VALUE}),
    ("/v1/embeddings", {"input": "a", "encoding_format": VALUE}),
    ("/v1/rag/query", {"query": "a", KEY: 1}),
    ("/v1/rag/query", {"query": "a", "namespace": VALUE}),
    ("/v1/rag/upsert", {"documents": [], KEY: 1}),
    ("/v1/rag/upsert", {"documents": [{"id": "d", "content": "x", KEY: 1}]}),
    ("/v1/rag/upsert", {"documents": [{"id": VALUE, "content": "x"}]}),
    ("/v1/feedback", {"trace_id": "t", "thumbs": "up", KEY: 1}),
    ("/v1/feedback", {"trace_id": VALUE, "thumbs": "up"}),
]
ADMIN_BODIES = [
    ("POST", "/v1/admin/keys", {KEY: 1}),
    ("POST", "/v1/admin/keys", {"tenant": VALUE}),
    ("POST", "/v1/admin/keys", {f"{n}{KEY}": 1 for n in range(100)}),
    ("POST", "/v1/admin/tenants", {"tenant": "t", "limits": {KEY: 1}}),
    ("POST", "/v1/experiments/promote", {KEY: 1}),
    ("POST", "/v1/mcp/servers/register", {"replica_id": "r", "endpoint": "http://x/", KEY: 1}),
    ("POST", "/v1/routing/configs", {"tenant": "acme", "config_id": "c", "targets": [{KEY: 1}]}),
    ("GET", f"/v1/admin/tenants/{KEY}", None),
    ("POST", f"/v1/admin/keys/{KEY}/revoke", None),
    ("GET", f"/v1/usage?group_by={KEY}", None),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body", BODIES)
async def test_so_are_the_other_endpoints_refusals(harness, key, path, body):  # noqa: F811
    await assert_refused_briefly(harness, "POST", path, key, body)


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path, body", ADMIN_BODIES)
async def test_so_are_the_admin_endpoints_refusals(harness, key, method, path, body):  # noqa: F811
    harness.set_state(mcp_registry=None, mcp_gateway=object(), config_registry=object())
    await assert_refused_briefly(harness, method, path, ADMIN_TOKEN, body)


@pytest.mark.asyncio
async def test_so_is_the_404_for_a_model_named_in_the_path(harness, key):  # noqa: F811
    await assert_refused_briefly(harness, "GET", f"/v1/models/{KEY}", key)


# -- the wall every error reply passes ---------------------------------------------


def test_every_field_of_an_error_reply_is_bounded():
    long = "\U0001F600" * 1_000_000
    error = GatewayError(400, f"begins {long} ends", error_type=long, code=long, param=long).body()["error"]
    assert len(error["message"]) == MAX_MESSAGE_CHARS
    assert error["message"].startswith("begins ") and error["message"].endswith(" ends")
    assert {len(error[field]) for field in ("type", "code", "param")} == {MAX_NAME_CHARS}


def test_an_error_does_not_keep_the_long_text_it_was_given():
    assert len(str(GatewayError(400, "x" * 1_000_000))) == MAX_MESSAGE_CHARS


def test_a_providers_own_code_type_and_param_are_bounded_too():
    refused = ProviderError.from_status("groq", 400, "no", error_type="t" * 10**6, code="c" * 10**6, param="p" * 10**6)
    assert len(json.dumps(from_routing_failure(refused).body())) < LARGEST_ANSWER_BYTES


@pytest.mark.parametrize("length", [0, 1, MAX_NAME_CHARS])
def test_a_text_that_fits_is_left_as_it_is(length):
    assert shortened("x" * length) == "x" * length


def test_a_longer_one_keeps_its_beginning_and_its_end():
    cut = shortened("begins" + "x" * MAX_NAME_CHARS + "ends")
    assert len(cut) == MAX_NAME_CHARS and "[...]" in cut
    assert cut.startswith("begins") and cut.endswith("ends")
    assert shortened("0123456789" * 3, 17) == "01234567[...]6789"  # two parts of what stands before, one after


def test_a_name_in_an_error_has_at_most_the_200_characters_the_docs_say():
    refused = GatewayError(400, "no", code="c" * 1000, param="p" * 1000)
    assert [len(refused.body()["error"][field]) for field in ("code", "param")] == [200, 200]


# -- a name's length, checked on the bytes ----------------------------------------


def scanned_in(raw: bytes, cuts: list[int]) -> str | None:
    """The code of the refusal for `raw` fed in pieces cut at `cuts`, or None when it is taken."""
    scan = JsonScan(max_values=10**6, max_depth=100)
    edges = [0, *sorted(cuts), len(raw)]
    try:
        for start, end in pairwise(edges):
            scan.feed(raw[start:end])
    except GatewayError as error:
        return error.code
    return None


LONGEST = b'"' + b"k" * MAX_KEY_BYTES + b'"'
TOO_LONG = b'"' + b"k" * (MAX_KEY_BYTES + 1) + b'"'
NAMES = {
    "the longest": (b"{%s:1}" % LONGEST, None),
    "one byte more": (b"{%s:1}" % TOO_LONG, "json_key_too_long"),
    "after others": (b'{"a":"b", "c":[1, {%s:1}]}' % TOO_LONG, "json_key_too_long"),
    "before space": (b"{%s \r\n\t :1}" % TOO_LONG, "json_key_too_long"),
    "with escapes": (b'{"%s":1}' % (b'\\"\\\\' * (MAX_KEY_BYTES // 4 + 1)), "json_key_too_long"),
    "a text": (b'{"a":%s}' % TOO_LONG, None),
    "a text before a name": (b'{"a":%s, "b":1}' % TOO_LONG, None),
    "a text in a list": (b'[%s , %s, "a", {"b": 1}]' % (TOO_LONG, TOO_LONG), None),
    "a text with a colon": (b'{"a":"%s:"}' % (b"k" * MAX_KEY_BYTES), None),
}


@pytest.mark.parametrize("name", NAMES)
def test_a_name_past_the_limit_is_refused_however_the_bytes_are_cut(name):
    raw, expected = NAMES[name]
    assert scanned_in(raw, []) == expected
    for cut in [*range(1, 40), *range(len(raw) - 40, len(raw))]:
        assert scanned_in(raw, [cut]) == expected, cut
    rnd = random.Random(20261227)
    for _ in range(200):
        cuts = rnd.sample(range(1, len(raw)), 5)
        assert scanned_in(raw, cuts) == expected, cuts
    assert scanned_in(raw, list(range(1, len(raw)))) == expected


async def refused_at_a_peak_of(harness, api_key: str, body: dict) -> tuple[dict, int, int]:
    """The refusal of `body`, the body's size on the wire, and the most memory Python held meanwhile."""
    raw = json.dumps(body, ensure_ascii=False).encode()
    tracemalloc.start()
    try:
        r = await harness.request("POST", CHAT, key=api_key, content=raw, headers={"content-type": "application/json"})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert r.status_code == 400 and len(r.content) < LARGEST_ANSWER_BYTES
    return r.json()["error"], len(raw), peak


@pytest.mark.asyncio
async def test_a_huge_name_is_refused_before_the_body_is_parsed(harness, key):  # noqa: F811
    """The probe's own body, at a third of its size. Parsed, the name alone took four times its bytes."""
    error, size, peak = await refused_at_a_peak_of(harness, key, chat(**{"a " * 5_000_000 + "\U0001F600": 1}))
    assert error["code"] == "json_key_too_long"
    assert peak < 3 * size  # the pieces it came in, and no Python text of it


@pytest.mark.asyncio
async def test_a_huge_part_type_is_not_copied_to_say_it_is_wrong(harness, key):  # noqa: F811
    wide = "a " * 2_500_000 + "\U0001F600"
    _, _, not_named = await refused_at_a_peak_of(harness, key, saying(role=wide))  # its refusal repeats nothing
    error, _, named = await refused_at_a_peak_of(harness, key, saying(content=[{"type": wide}]))
    assert error["param"] == "messages[0].content[0].type"
    assert named < 1.2 * not_named


def test_a_huge_tool_choice_is_cut_where_it_is_refused():
    """Written out first and cut later, a 27 MiB name held the loop for 90 ms more."""
    with pytest.raises(ValidationError) as caught:
        InferRouteRequest.model_validate(CHATS["the tool chosen"])
    said = caught.value.errors()[0]["msg"]
    assert "which is not in tools" in said and len(said) < 2 * MAX_NAME_CHARS


@pytest.mark.asyncio
async def test_a_long_key_in_a_tool_calls_arguments_is_the_models_and_passes(harness, key):  # noqa: F811
    """Nothing repeats it, and refusing it would end every later turn of the conversation it is in."""
    arguments = json.dumps({"k" * (2 * MAX_KEY_BYTES): 1})
    body = assistant(function={"name": "f", "arguments": arguments})
    body["messages"].append({"role": "tool", "tool_call_id": "c", "content": "ok"})
    assert (await harness.request("POST", CHAT, key=key, json=body)).status_code == 200
