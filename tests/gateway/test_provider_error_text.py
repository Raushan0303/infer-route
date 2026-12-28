"""A provider's own error text never reaches the caller, who reads a fixed text (SEC-G18).

At 720cead (probe through the real app) a provider error naming an internal
host, an org id and a key reached the caller word for word on a 400, a 404,
a 503 and inside the 502 of a 500 or a 401. Redaction covered only the
OpenAI, Anthropic and Groq keys.
"""
import logging

import pytest

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StreamStart, TextDelta
from app.core.config import settings
from app.gateway.models import InferRouteUsage
from tests.gateway.app_harness import FakeAdapter

SECRET_TEXT = "model 'x' not found at http://vllm.internal:8000/v1 (org org-SECRET42, key sk-vllm-abc)"


def serve(harness, *replies):
    harness.providers(vllm=("llama", ("llama*",), FakeAdapter(*replies)))
    harness.open_mode()


@pytest.mark.asyncio
@pytest.mark.parametrize("status, answered, words", [
    (400, 400, "refused the request as invalid"),
    (404, 404, "does not know the model"),
    (422, 422, "could not process the request"),
    (500, 502, "failed (HTTP 500)"),
    (503, 503, "is unavailable"),
    (401, 502, "refused the gateway's credentials"),
])
async def test_the_providers_words_never_reach_the_caller_and_the_log_says_why(harness, caplog, status, answered,
                                                                             words):
    serve(harness, ProviderError.from_status("vllm", status, SECRET_TEXT, error_type="invalid_request_error",
                                             code="model_missing", param="model"))
    with caplog.at_level(logging.WARNING, logger="inferroute"):
        r = await harness.chat(model="llama")
    assert r.status_code == answered
    assert "vllm.internal" not in r.text and "SECRET42" not in r.text and "sk-vllm" not in r.text
    assert words in r.json()["error"]["message"]
    if answered < 500:  # the caller's error keeps what it acts on, in its own fields
        assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("model_missing", "model")
    logged = [record.getMessage() for record in caplog.records]
    assert any("model … not found" in line and "code model_missing" in line for line in logged)  # the operator can see why
    assert not any("SECRET42" in line for line in logged)  # nor do they stand in the log (test_no_request_text_in_logs.py)


@pytest.mark.asyncio
async def test_a_context_overflow_says_so_in_the_gateways_words(harness):
    serve(harness, ProviderError.from_status("vllm", 400, "This model's maximum context length is 8192 tokens "
                                                          "(see http://vllm.internal:8000)"))
    r = await harness.chat(model="llama")
    error = r.json()["error"]
    assert (r.status_code, error["code"]) == (400, "context_length_exceeded")
    assert error["message"] == "the prompt is longer than the model's context window"


@pytest.mark.asyncio
async def test_the_gateways_own_words_still_reach_the_caller(harness):
    serve(harness, ProviderError.unsupported("vllm", "Claude models need a user message", param="messages"))
    r = await harness.chat(model="llama")
    assert r.status_code == 400 and r.json()["error"]["message"] == "Claude models need a user message"


@pytest.mark.asyncio
async def test_a_stream_that_breaks_after_its_first_byte_says_no_provider_words_either(harness):
    usage = InferRouteUsage(input_tokens=1, output_tokens=0)
    serve(harness, [StreamStart("chatcmpl-1", "llama", usage=usage), TextDelta("Hel"),
                    ProviderError.from_status("vllm", 500, SECRET_TEXT)])
    r = await harness.chat(model="llama", stream=True)
    assert r.status_code == 200 and "Hel" in r.text
    assert "vllm.internal" not in r.text and "failed (HTTP 500)" in r.text


@pytest.mark.asyncio
async def test_every_secret_setting_is_redacted_from_what_the_caller_reads(harness, monkeypatch):
    # The semantic cache's embedding key was not among the three keys redacted.
    monkeypatch.setattr(settings, "cache_embedding_api_key", "sk-cache-embedding-0123456789")
    serve(harness, ProviderError.unsupported("vllm", "refused with sk-cache-embedding-0123456789", param="model"))
    r = await harness.chat(model="llama")
    assert r.status_code == 400 and "sk-cache-embedding" not in r.text and "[redacted]" in r.text
