"""An "auto" request fails over past a 4xx about the provider's own model; a pinned one does not.

The gateway chose the provider and the model for "auto", so a 400 or 404
that only that model gives is not the caller's error: another registered
provider can serve the request, and the caller should never see a 404
model_not_found for a model it did not name.
"""
import httpx
import pytest

from app.adapters.errors import ProviderError
from app.adapters.openai import OpenAIAdapter
from app.adapters.vllm import VLLMAdapter
from tests.gateway.app_harness import FakeAdapter, reply


def _not_loaded():
    return ProviderError.from_status("vllm", 404, 'model "email-classifier:latest" not found, try pulling it first')


@pytest.mark.asyncio
async def test_auto_fails_over_past_a_model_the_server_lacks(harness):
    vllm = FakeAdapter(_not_loaded())
    openai = FakeAdapter(reply(model="gpt-4o-mini", provider="openai"))
    harness.providers(vllm=("email-classifier:latest", (), vllm), openai=("gpt-4o-mini", ("gpt-*",), openai))
    harness.open_mode()
    for _ in range(3):
        r = await harness.chat(model="auto")
        assert r.status_code == 200
        assert r.json()["x_routing"]["model"] == "gpt-4o-mini"
    assert vllm.requests  # round robin put it first at least once


@pytest.mark.asyncio
async def test_a_pinned_model_gets_the_providers_404(harness):
    vllm = FakeAdapter(_not_loaded())
    harness.providers(vllm=("email-classifier:latest", ("email-*",), vllm))
    harness.open_mode()
    r = await harness.chat(model="email-classifier:latest")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_an_out_of_credit_account_fails_over_and_is_never_a_retryable_429(harness):
    def out_of_credit(request):
        return httpx.Response(429, json={"error": {"message": "You exceeded your current quota",
                                                   "type": "insufficient_quota", "code": "insufficient_quota"}})

    openai = OpenAIAdapter("https://api.openai.test/v1", "sk-test", provider_id="openai",
                           model_mapping={"auto": "gpt-4o-mini", "default": "gpt-4o-mini"},
                           transport=httpx.MockTransport(out_of_credit))
    service = harness.providers(openai=("gpt-4o-mini", ("gpt-*",), openai))
    harness.open_mode()
    r = await harness.chat(model="gpt-4o-mini")
    assert r.status_code == 502 and "Retry-After" not in r.headers
    assert service._circuit_breakers["openai"]._failure_count == 1  # charged: waiting will not fix it


def _models(*ids):
    return httpx.MockTransport(lambda request: httpx.Response(200, json={"object": "list", "data": [
        {"id": model_id, "object": "model"} for model_id in ids]}))


@pytest.mark.asyncio
@pytest.mark.parametrize("configured,listed,healthy", [
    ("email-classifier:latest", ("email-classifier:latest",), True),
    ("email-classifier", ("email-classifier:latest",), True),  # Ollama lists names with their tag
    ("email-classifier:latest", ("llama3:latest",), False),  # up, without the model "auto" sends there
    ("email-classifier:latest", (), False),
])
async def test_vllm_is_healthy_only_while_it_lists_its_model(configured, listed, healthy):
    adapter = VLLMAdapter("http://localhost:11434/v1", model_mapping={"auto": configured, "default": configured},
                          transport=_models(*listed))
    assert await adapter.health_check() is healthy
