"""/v1/embeddings speaks OpenAI's embeddings API (G3).

It used to answer every request with the configured model, whatever the
request named, ignore `dimensions` and unknown fields, return no `usage`,
and turn an upstream 429 into a 500. Once the request's model was read, a
key's model allowlist had to govern it too. Every test drives the real app and the
real embedding client, over an httpx.MockTransport that stands in for
OpenAI: nothing leaves the process.
"""
import base64
import json
import struct
from array import array

import httpx
import httpx2
import openai
import pytest

from app.core.config import settings
from app.gateway.embeddings import _encoded, input_tokens_bound
from app.gateway.tenancy import ANONYMOUS, upstream_id_for
from app.main import app
from app.rag.embeddings import RAGEmbeddingService

VECTOR = [0.25, -0.5, 0.125]


class FakeOpenAIEmbeddings:
    """OpenAI's /embeddings: records each body, answers with `status` (and `headers`), or a vector per input."""

    def __init__(self, status: int = 200, error: dict | None = None, headers: dict | None = None,
                 prompt_tokens: int | None = 7):
        self.bodies: list[dict] = []
        self._status = status
        self._error = error or {"message": "error", "type": "invalid_request_error", "code": None}
        self._headers = headers or {}
        self._prompt_tokens = prompt_tokens

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if self._status != 200:
            return httpx.Response(self._status, headers=self._headers, json={"error": self._error})
        inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
        reply = {"object": "list", "model": body["model"],
                 "data": [{"object": "embedding", "index": i, "embedding": VECTOR} for i in range(len(inputs))]}
        if self._prompt_tokens is not None:
            reply["usage"] = {"prompt_tokens": self._prompt_tokens, "total_tokens": self._prompt_tokens}
        return httpx.Response(200, json=reply)


@pytest.fixture
def upstream(harness):
    """The gateway's embedding client, on a fake OpenAI, installed as the app's."""
    fake = FakeOpenAIEmbeddings()

    def install(new: FakeOpenAIEmbeddings | None = None) -> FakeOpenAIEmbeddings:
        nonlocal fake
        fake = new or fake
        service = RAGEmbeddingService(base_url="https://api.openai.test/v1", api_key="sk-test-embeddings",
                                      transport=httpx.MockTransport(fake))
        harness.set_state(rag_embedding=service)
        return fake

    harness.open_mode()
    install()
    return install


async def _embed(harness, **body) -> httpx.Response:
    return await harness.request("POST", "/v1/embeddings", json=body)


# ----------------------------------------------------------------------
# The model and its dimensions
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_model_the_request_names_is_the_model_that_embeds(harness, upstream):
    fake = upstream()
    r = await _embed(harness, input="hello", model="text-embedding-3-large")
    assert r.status_code == 200, r.text
    assert fake.bodies[0]["model"] == "text-embedding-3-large"
    assert r.json()["model"] == "text-embedding-3-large"
    [row] = harness.usage_rows
    assert (row["model"], row["requested_model"]) == ("text-embedding-3-large", "text-embedding-3-large")
    assert row["cost_usd"] == pytest.approx(7 * 0.13 / 1e6)  # large's rate, not small's


@pytest.mark.asyncio
async def test_a_request_without_a_model_gets_the_configured_one(harness, upstream):
    fake = upstream()
    r = await _embed(harness, input="hello")
    assert r.status_code == 200
    assert fake.bodies[0]["model"] == r.json()["model"] == "text-embedding-3-small"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["text-embedding-4-huge", "gpt-4o", "  "])
async def test_a_model_nobody_serves_is_a_404_before_any_call(harness, upstream, model):
    fake = upstream()
    r = await _embed(harness, input="hello", model=model)
    assert r.status_code == 404, r.text
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("model_not_found", "model")
    assert fake.bodies == [] and harness.usage_rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model, dimensions", [
    ("text-embedding-3-small", 256), ("text-embedding-3-small", 1), ("text-embedding-3-small", 1536),
    ("text-embedding-3-large", 3072)])
async def test_dimensions_are_forwarded_to_a_model_that_takes_them(harness, upstream, model, dimensions):
    fake = upstream()
    r = await _embed(harness, input="hello", model=model, dimensions=dimensions)
    assert r.status_code == 200, r.text
    assert fake.bodies[0]["dimensions"] == dimensions


@pytest.mark.asyncio
@pytest.mark.parametrize("model,dimensions", [
    ("text-embedding-ada-002", 256),  # a fixed size: the field is refused
    ("text-embedding-3-small", 1537),  # past the model's own size
    ("text-embedding-3-large", 3073),
    ("text-embedding-3-large", 0),
    ("text-embedding-3-large", "256"),
    ("text-embedding-3-large", True),
])
async def test_dimensions_a_model_cannot_honour_are_a_400_before_any_call(harness, upstream, model, dimensions):
    fake = upstream()
    r = await _embed(harness, input="hello", model=model, dimensions=dimensions)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "dimensions"
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_an_unknown_field_is_a_400_that_names_it(harness, upstream):
    fake = upstream()
    r = await _embed(harness, input="hello", model="text-embedding-3-small", truncate=True)
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("unsupported_parameter", "truncate")
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_the_provider_is_sent_the_tenants_upstream_id_as_user_never_the_callers(harness, upstream):
    # SEC-G12: the caller's `user` is accepted, as OpenAI's API takes it, and not sent on.
    fake = upstream()
    assert (await _embed(harness, input="hi", user="end-user-7")).status_code == 200
    assert fake.bodies[0]["user"] == upstream_id_for(ANONYMOUS)


@pytest.mark.parametrize("numbers, text", [
    ([0.3, -1.5, 2.0], "[0.3,-1.5,2]"),  # as short as OpenAI writes them, not 0.300000012
    ([0.3, 1 / 3], "[0.300000012,0.333333343]")])
def test_a_vector_is_written_with_the_digits_that_make_its_float32s_again_and_no_more(numbers, text):
    vector = array("f", numbers)
    assert _encoded(vector, "float") == text and array("f", json.loads(text)) == vector



@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["hex", 3])
async def test_an_encoding_format_other_than_float_or_base64_is_a_400(harness, upstream, value):
    r = await _embed(harness, input="hi", encoding_format=value)
    assert r.status_code == 400 and r.json()["error"]["param"] == "encoding_format"


# ----------------------------------------------------------------------
# The reply: OpenAI's shape, with usage and cost
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_reply_is_openais_list_with_usage_and_cost(harness, upstream):
    upstream()
    r = await _embed(harness, input=["a", "b"], model="text-embedding-3-small")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert body["data"] == [{"object": "embedding", "index": 0, "embedding": VECTOR},
                            {"object": "embedding", "index": 1, "embedding": VECTOR}]
    assert body["usage"] == {"prompt_tokens": 7, "total_tokens": 7}
    assert body["cost_usd"] == pytest.approx(7 * 0.02 / 1e6)
    assert body["x_routing"] == {"provider": "openai", "model": "text-embedding-3-small", "cost_status": "priced"}


@pytest.mark.asyncio
async def test_a_reply_without_usage_reports_the_bound_it_was_charged(harness, upstream):
    upstream(FakeOpenAIEmbeddings(prompt_tokens=None))
    r = await _embed(harness, input="hello")  # 5 bytes, one token per byte at most
    body = r.json()
    assert body["usage"] == {"prompt_tokens": 5, "total_tokens": 5}
    assert body["x_routing"]["cost_status"] == "estimated"
    assert body["cost_usd"] == pytest.approx(harness.usage_rows[0]["cost_usd"])


@pytest.mark.asyncio
async def test_base64_is_little_endian_float32_as_openai_sends_it(harness, upstream):
    fake = upstream()
    r = await _embed(harness, input="hello", encoding_format="base64")
    assert r.status_code == 200
    encoded = r.json()["data"][0]["embedding"]
    assert list(struct.unpack("<3f", base64.b64decode(encoded))) == VECTOR
    assert "encoding_format" not in fake.bodies[0]  # floats upstream: the gateway encodes


@pytest.fixture
def sdk(harness):
    return openai.AsyncOpenAI(
        api_key="ir-test-key", base_url="http://test/v1", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test"),
    )


@pytest.mark.asyncio
async def test_the_openai_sdk_reads_the_vectors_and_the_usage(harness, upstream, sdk):
    # The SDK asks for base64 unless told otherwise, and decodes it itself.
    upstream()
    result = await sdk.embeddings.create(model="text-embedding-3-small", input=["a", "b"], dimensions=3)
    assert [list(d.embedding) for d in result.data] == [VECTOR, VECTOR]
    assert (result.usage.prompt_tokens, result.usage.total_tokens) == (7, 7)
    assert result.model == "text-embedding-3-small"
    floats = await sdk.embeddings.create(model="text-embedding-3-small", input="a", encoding_format="float")
    assert floats.data[0].embedding == VECTOR


# ----------------------------------------------------------------------
# Token arrays: OpenAI's other two shapes of `input`
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("given, sent", [
    ([15339, 1917], [[15339, 1917]]),
    ([[15339, 1917], [0]], [[15339, 1917], [0]]),
])
async def test_token_arrays_are_embedded_one_vector_each(harness, upstream, given, sent):
    fake = upstream()
    r = await _embed(harness, input=given)
    assert r.status_code == 200, r.text
    assert fake.bodies[0]["input"] == sent
    assert [d["embedding"] for d in r.json()["data"]] == [VECTOR] * len(sent)


@pytest.mark.asyncio
async def test_token_arrays_at_the_limits_are_embedded(harness, upstream, monkeypatch):
    monkeypatch.setattr(settings, "embedding_max_inputs", 2)
    monkeypatch.setattr(settings, "embedding_max_input_bytes", 3)  # a token is at least a byte
    fake = upstream()
    r = await _embed(harness, input=[[1, 2, 3], [0]], model="text-embedding-3-small")
    assert r.status_code == 200 and fake.bodies[0]["input"] == [[1, 2, 3], [0]]


def test_a_text_is_bounded_by_its_bytes_at_the_rate_set_and_an_array_by_its_length():
    assert [input_tokens_bound("abcdeé", bytes_per_token=rate) for rate in (1, 2, 3.5)] == [7, 4, 2]
    assert input_tokens_bound([5, 6, 7], bytes_per_token=2) == 3


@pytest.mark.asyncio
async def test_a_token_array_is_charged_its_own_count_when_the_provider_gives_none(harness, upstream):
    upstream(FakeOpenAIEmbeddings(prompt_tokens=None))
    r = await _embed(harness, input=[[15339, 1917, 100000], [7]])
    assert r.json()["usage"] == {"prompt_tokens": 4, "total_tokens": 4}
    assert r.json()["x_routing"]["cost_status"] == "estimated"


@pytest.mark.asyncio
@pytest.mark.parametrize("given, param", [
    ([1, -2], "input"), ([1, True], "input"), ([1.5], "input"), ([1, "a"], "input"), ([1, [2]], "input"),
    ([[1], []], "input[1]"), ([[1], "a"], "input[1]"), ([[1], [None]], "input[1]"), ([{}], "input"),
    ([1] * 5, "input"), ([[1], [1] * 5], "input[1]"), ([[1]] * 4, "input"),
])
async def test_a_bad_token_array_is_a_400_that_names_it_before_any_call(harness, upstream, monkeypatch, given, param):
    monkeypatch.setattr(settings, "embedding_max_input_bytes", 4)
    monkeypatch.setattr(settings, "embedding_max_inputs", 3)
    fake = upstream()
    r = await _embed(harness, input=given)
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", param)
    assert fake.bodies == [] and harness.usage_rows == []


# ----------------------------------------------------------------------
# Upstream failures keep their meaning
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_an_upstream_429_is_a_429_with_its_retry_after(harness, upstream):
    upstream(FakeOpenAIEmbeddings(status=429, headers={"retry-after": "7"},
                                  error={"message": "Rate limit reached", "type": "requests", "code": None}))
    r = await _embed(harness, input="hello")
    assert r.status_code == 429, r.text
    assert r.headers["retry-after"] == "7"
    assert r.json()["error"]["type"] == "rate_limit_error"
    assert harness.usage_rows == []  # refused, so not billed


@pytest.mark.asyncio
async def test_an_upstream_400_is_the_callers_400(harness, upstream):
    upstream(FakeOpenAIEmbeddings(status=400, error={
        "message": "This model's maximum context length is 8192 tokens", "type": "invalid_request_error",
        "param": "input", "code": None}))
    r = await _embed(harness, input="hello")
    assert r.status_code == 400
    # The overflow is named by its code; the provider's own words stay in the log (SEC-G18).
    assert r.json()["error"]["message"] == "the prompt is longer than the model's context window"


@pytest.mark.asyncio
async def test_an_input_too_long_for_the_model_names_input_not_messages(harness, upstream):
    # OpenAI's embeddings 400 for an overflow sends param and code null; the
    # gateway fills in the code, and the field is `input` here (chat has no
    # `messages` on this endpoint).
    upstream(FakeOpenAIEmbeddings(status=400, error={
        "message": "This model's maximum context length is 8192 tokens, however you requested 9000 tokens "
                   "(9000 in your prompt; 0 for the completion).",
        "type": "invalid_request_error", "param": None, "code": None}))
    r = await _embed(harness, input="hello")
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("context_length_exceeded", "input"), error


@pytest.mark.asyncio
async def test_an_upstream_timeout_is_a_504_that_says_it_may_be_billed(harness):
    # Changed on purpose (package 6): it was a 502 upstream_error, which says nothing was billed. The
    # request went out and no answer came, so the API may bill it: X-InferRoute-Billed maybe.
    def server(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    harness.open_mode()
    harness.set_state(rag_embedding=RAGEmbeddingService(base_url="https://api.openai.test/v1", api_key="k",
                                                        transport=httpx.MockTransport(server)))
    r = await _embed(harness, input="hello")
    assert r.status_code == 504
    assert (r.json()["error"]["code"], r.json()["error"]["billed"]) == ("upstream_timeout_maybe_billed", "maybe")
    assert r.headers["X-InferRoute-Billed"] == "maybe"
    # Changed on purpose (lane flow): it left no row, a hole in the bill of record.
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_usd"], row["cost_status"]) == ("attempt:unanswered", None, "unknown")


@pytest.mark.asyncio
async def test_an_upstream_outage_is_a_502_and_never_names_the_key(harness, upstream):
    upstream(FakeOpenAIEmbeddings(status=500, error={"message": "boom sk-test-embeddings", "type": "server_error"}))
    r = await _embed(harness, input="hello")
    assert r.status_code == 502
    assert "sk-test-embeddings" not in r.text


@pytest.mark.asyncio
async def test_no_embedding_service_is_a_503_in_openais_shape(harness):
    harness.open_mode()
    harness.set_state(rag_embedding=None)
    r = await _embed(harness, input="hello")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "embeddings_unavailable"


# ----------------------------------------------------------------------
# A key's model allowlist
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_key_may_not_embed_with_a_model_its_allowlist_leaves_out(harness, upstream):
    fake = upstream()
    harness.keys_mode()
    key = await harness.issue("acme", allowed_models=["claude-*"])
    r = await harness.request("POST", "/v1/embeddings", key=key, json={"input": "x", "model": "text-embedding-3-large"})
    assert r.status_code == 403, r.text
    error = r.json()["error"]
    assert (error["code"], error["param"], error["type"]) == ("model_not_allowed", "model", "permission_error")
    assert fake.bodies == [] and harness.usage_rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "text-embedding-3-small"])
async def test_a_restricted_key_still_embeds_with_the_configured_model(harness, upstream, model):
    # Every key embedded with the configured model before the field was read,
    # and RAG still does: an allowlist written for chat models must not break that.
    fake = upstream()
    harness.keys_mode()
    key = await harness.issue("acme", allowed_models=["claude-*"])
    body = {"input": "x"} if model is None else {"input": "x", "model": model}
    r = await harness.request("POST", "/v1/embeddings", key=key, json=body)
    assert r.status_code == 200, r.text
    assert fake.bodies[0]["model"] == "text-embedding-3-small"


@pytest.mark.asyncio
async def test_a_key_that_lists_an_embedding_model_may_use_it(harness, upstream):
    fake = upstream()
    harness.keys_mode()
    key = await harness.issue("acme", allowed_models=["claude-*", "text-embedding-3-*"])
    r = await harness.request("POST", "/v1/embeddings", key=key, json={"input": "x", "model": "text-embedding-3-large"})
    assert r.status_code == 200, r.text
    assert fake.bodies[0]["model"] == "text-embedding-3-large"
