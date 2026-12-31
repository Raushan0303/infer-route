"""GET /v1/models and GET /v1/models/{id}, through the real app: auth, allowlists, OpenAI's shapes."""
import pytest

from tests.gateway.app_harness import FakeAdapter


@pytest.fixture
def served(harness):
    harness.providers(
        anthropic=("claude-sonnet-5-5", ("claude-*",), FakeAdapter()),
        groq=("meta-llama/llama-guard-4-12b", ("llama-*", "meta-llama/*"), FakeAdapter()),
    )
    return harness


@pytest.mark.asyncio
async def test_the_model_list_is_openai_s_list_object(served):
    served.open_mode()
    response = await served.request("GET", "/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    entries = {entry["id"]: entry for entry in body["data"]}
    sonnet = entries["claude-sonnet-5-5"]
    assert (sonnet["object"], sonnet["provider"], sonnet["pricing"]["input"]) == ("model", "anthropic", 2.0)
    assert entries["llama-3.3-70b-versatile"]["provider"] == "groq"


@pytest.mark.asyncio
async def test_listing_the_models_needs_a_key(served):
    served.keys_mode()
    assert (await served.request("GET", "/v1/models")).status_code == 401


@pytest.mark.asyncio
async def test_a_key_sees_only_the_models_it_may_call(served):
    served.keys_mode()
    api_key = await served.issue("acme", allowed_models=["claude-haiku-*"])
    listed = [entry["id"] for entry in (await served.request("GET", "/v1/models", key=api_key)).json()["data"]]
    assert listed and all(model.startswith("claude-haiku-") for model in listed)
    hidden = await served.request("GET", "/v1/models/claude-sonnet-5-5", key=api_key)
    assert hidden.status_code == 404
    assert hidden.json()["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
async def test_one_model_is_its_list_entry(served):
    served.open_mode()
    listed = {entry["id"]: entry for entry in (await served.request("GET", "/v1/models")).json()["data"]}
    response = await served.request("GET", "/v1/models/claude-haiku-5-5")
    assert response.status_code == 200
    assert response.json() == listed["claude-haiku-5-5"]


@pytest.mark.asyncio
async def test_a_model_id_may_hold_a_slash(served):
    served.open_mode()
    response = await served.request("GET", "/v1/models/meta-llama/llama-guard-4-12b")
    assert response.status_code == 200
    assert response.json()["id"] == "meta-llama/llama-guard-4-12b"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["claude-made-up", "claude-sonnet-4-20250514", "nothing-serves-this"])
async def test_a_model_not_listed_is_404_model_not_found(served, model):
    served.open_mode()
    response = await served.request("GET", f"/v1/models/{model}")
    assert response.status_code == 404
    error = response.json()["error"]
    assert (error["code"], error["param"], error["type"]) == ("model_not_found", "model", "invalid_request_error")


@pytest.mark.asyncio
async def test_with_no_providers_the_list_is_empty(harness):
    harness.open_mode()
    assert (await harness.request("GET", "/v1/models")).json() == {"object": "list", "data": []}
