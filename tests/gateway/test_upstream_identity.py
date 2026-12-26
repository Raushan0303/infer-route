"""Each call names its tenant upstream by an opaque, keyed ID (SEC-G12).

At 720cead every tenant's calls went out on the one provider account with
the caller's `user` as given, or nothing: Claude got no metadata.user_id
unless the caller sent one, and then got the caller's raw value. A provider
could act only on the whole account, so one abusive tenant could get every
tenant cut off, and a caller could send any id it liked.
"""
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import build_payload
from app.core.config import settings
from app.gateway.tenancy import tenant_id_for_name, upstream_id_for
from tests.gateway.app_harness import reply


def upstream(tenant: str) -> str:
    return upstream_id_for(tenant_id_for_name(tenant))


@pytest.mark.asyncio
async def test_a_chat_names_its_tenant_by_its_upstream_id_and_drops_the_callers_own(harness):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    r = await harness.chat(key, user="alice@example.com", safety_identifier="forged-id")
    assert r.status_code == 200, r.text
    sent = adapter.requests[0]
    assert sent.user == upstream("acme") and sent.safety_identifier is None
    # What each provider kind puts on the wire from it.
    claude = AnthropicAdapter("https://api.anthropic.test/v1", "k", model="claude-sonnet-5-5")
    assert claude.build_params(sent)[0]["metadata"] == {"user_id": upstream("acme")}
    payload = build_payload(sent, "gpt-4o", openai_fields=True)
    assert payload["user"] == upstream("acme") and "safety_identifier" not in payload
    assert "alice" not in str(payload) and "forged" not in str(payload)


@pytest.mark.asyncio
async def test_every_key_of_a_tenant_shares_one_id_and_tenants_differ(harness):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    for key in [await harness.issue("acme", "a"), await harness.issue("acme", "b"), await harness.issue("globex")]:
        assert (await harness.chat(key)).status_code == 200
    ids = [request.user for request in adapter.requests]
    assert ids[0] == ids[1] == upstream("acme") and ids[2] == upstream("globex") != ids[0]


@pytest.mark.asyncio
async def test_a_stream_names_its_tenant_too(harness):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    r = await harness.chat(key, stream=True, user="alice")
    assert r.status_code == 200 and adapter.requests[0].user == upstream("acme")


def test_the_id_is_a_keyed_hash_of_the_tenant_id_never_the_id_the_gateways_own_logs_carry(monkeypatch):
    tenant_id = tenant_id_for_name("acme")
    derived = upstream_id_for(tenant_id)
    assert derived.startswith("u_") and len(derived) == 34 and tenant_id[2:] not in derived
    assert derived == upstream_id_for(tenant_id, settings.tenant_id_secret)  # no secret of its own set
    own = "an-upstream-secret-" + "x" * 32
    monkeypatch.setattr(settings, "upstream_id_secret", own)
    assert upstream_id_for(tenant_id) == upstream_id_for(tenant_id, own) != derived


@pytest.mark.asyncio
async def test_a_rag_upserts_embedding_names_the_tenant(harness):
    from tests.gateway.test_route_access import FakeEmbedder
    from app.rag.rag_service import RAGService
    from app.rag.retriever import HybridRetriever
    from app.rag.store import VectorStore

    calls = []

    class Recording(FakeEmbedder):
        async def embed_with_usage(self, texts, **options):
            calls.append(options)
            return await super().embed_with_usage(texts, **options)

    store = VectorStore()
    harness.set_state(rag_embedding=Recording(), rag_service=RAGService(store, HybridRetriever(store, Recording())))
    harness.keys_mode()
    key = await harness.issue("acme")
    r = await harness.request("POST", "/v1/rag/upsert", key=key, json={"documents": [{"id": "d", "content": "x"}]})
    assert r.status_code == 200, r.text
    assert calls[0]["user"] == upstream("acme")

