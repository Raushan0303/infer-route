"""Every JSON endpoint reads its body strictly (SEC-G15): an unknown field is a 400 naming it, a wrong type a 400.

At 720cead (probe, real app): `top_k: "abc"` on /v1/rag/query was a 500;
`min_sample`, `rating`, `namespce` and a document's `metdata` were ignored
with a 200; a newline in a feedback trace_id was stored and logged; a chat
`user` of a million characters was accepted.

POST /v1/routing/configs is package 20's (app/routing/config_registry.py
config_from_body), so its body is checked there, not here.
"""
import pytest
import pytest_asyncio

from app.evals.feedback import FeedbackStore
from app.experiments.ab_router import ABRouter
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.gateway.app_harness import ADMIN_TOKEN, reply
from tests.gateway.test_route_access import FakeEmbedder


@pytest_asyncio.fixture
async def key(harness):
    harness.keys_mode()
    harness.sonnet(reply())
    store = VectorStore()
    harness.set_state(rag_embedding=FakeEmbedder(), feedback_store=FeedbackStore(), ab_router=ABRouter(),
                      rag_service=RAGService(store, HybridRetriever(store, FakeEmbedder())))
    api_key = await harness.issue("acme")
    r = await harness.request("POST", "/v1/rag/upsert", key=api_key, json={"documents": [{"id": "d", "content": "x"}]})
    assert r.status_code == 200
    return api_key


def refusal(response):
    error = response.json()["error"]
    return response.status_code, error["code"], error.get("param")


TENANT_BODIES = [
    ("/v1/rag/query", {"query": "x", "topk": 3}, ("unsupported_parameter", "topk")),
    ("/v1/rag/query", {"query": "x", "top_k": "abc"}, ("invalid_value", "top_k")),
    ("/v1/rag/query", {"query": "x", "top_k": 0}, ("invalid_value", "top_k")),
    ("/v1/rag/query", {"query": "x", "top_k": 1_000_000}, ("invalid_value", "top_k")),
    ("/v1/rag/query", {"query": "x", "top_k": True}, ("invalid_value", "top_k")),
    ("/v1/rag/upsert", {"documents": [{"id": "d", "content": "x"}], "namespce": "faq"},
     ("unsupported_parameter", "namespce")),
    ("/v1/rag/upsert", {"documents": [{"id": "d", "content": "x", "metdata": {}}]},
     ("unsupported_parameter", "documents[0].metdata")),
    ("/v1/feedback", {"trace_id": "t", "thumbs": "up", "rating": 5}, ("unsupported_parameter", "rating")),
    ("/v1/feedback", {"trace_id": "t\nFORGED log line", "thumbs": "up"}, ("invalid_value", "trace_id")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body, expected", TENANT_BODIES)
async def test_a_tenant_body_with_an_unknown_field_or_a_bad_value_is_a_400_naming_it(harness, key, path, body,
                                                                                      expected):
    r = await harness.request("POST", path, key=key, json=body)
    assert refusal(r) == (400, *expected), r.text


ADMIN_BODIES = [
    ("/v1/experiments/promote", {"min_samples": "abc"}, ("invalid_value", "min_samples")),
    ("/v1/experiments/promote", {"min_sample": 5}, ("unsupported_parameter", "min_sample")),
    ("/v1/mcp/servers/register", {"replica_id": "r1", "endpoint": "http://x/", "token": "t"},
     ("unsupported_parameter", "token")),
    ("/v1/mcp/servers/register", {"replica_id": "r1", "endpoint": 7}, ("invalid_value", "endpoint")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body, expected", ADMIN_BODIES)
async def test_an_admin_body_with_an_unknown_field_or_a_bad_value_is_a_400_naming_it(harness, key, path, body,
                                                                                      expected):
    harness.set_state(mcp_registry=None, mcp_gateway=object())  # MCP on: the body is read before any call
    r = await harness.request("POST", path, key=ADMIN_TOKEN, json=body)
    assert refusal(r) == (400, *expected), r.text


@pytest.mark.asyncio
async def test_the_bodies_as_documented_are_still_taken(harness, key):
    assert (await harness.request("POST", "/v1/rag/query", key=key,
                                  json={"query": "x", "namespace": "default", "top_k": 5})).status_code == 200
    assert (await harness.request("POST", "/v1/feedback", key=key,
                                  json={"trace_id": "t1", "thumbs": "down", "comment": "line one\nline two"})
            ).status_code == 200


@pytest.mark.asyncio
async def test_a_chat_with_an_unknown_field_or_a_huge_user_is_a_400(harness, key):
    r = await harness.chat(key, temprature=0.2)
    assert refusal(r) == (400, "unsupported_parameter", "temprature")
    r = await harness.chat(key, user="u" * 1_000_000)
    assert refusal(r)[:2] == (400, "invalid_value") and refusal(r)[2] == "user"
    assert (await harness.chat(key, user="u" * 256)).status_code == 200
