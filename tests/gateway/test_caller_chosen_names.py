"""Names a caller chooses are checked at the door (SEC-G3).

A RAG namespace is a short name: a megabyte of it per request grew the
gateway's memory, its RAG cache keys and (as a metric label) every scrape.
A RAG document's id and metadata stay in memory beside its text, so each
is bounded too. An MCP tool nobody registered is the caller's mistake: a
404, which a client does not retry, not the 502 of an outage.
"""
import json

import pytest

from app.core.config import settings
from app.gateway import routes
from app.mcp.gateway import MCPGateway
from app.mcp.registry import MCPRegistry
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.gateway.app_harness import reply
from tests.rag.test_store import _EarlierKeyTable

BAD_NAMESPACES = ["x" * 65, "x" * 1_000_000, "has space", "-leading-dash", "new\nline", "ünïcode"]


class NoEmbeddingsExpected:
    model = "text-embedding-3-small"

    async def embed(self, texts):
        raise AssertionError("a refused request must not pay for an embedding")

    embed_batch = embed


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", BAD_NAMESPACES, ids=["65-chars", "1-mib", "space", "dash", "newline",
                                                           "non-ascii"])
async def test_a_chat_with_a_malformed_namespace_is_a_400(harness, namespace):
    harness.open_mode()
    adapter = harness.sonnet(reply())
    r = await harness.chat(namespace=namespace)
    assert r.status_code == 400
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", "namespace")
    assert adapter.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", ["docs", "workspace-42", "Acme.KB_v2", "tenant:faq", "a" * 64, ""])
async def test_a_well_formed_or_empty_namespace_is_accepted_on_chat(harness, namespace):
    harness.open_mode()
    harness.sonnet(reply())
    r = await harness.chat(namespace=namespace)
    assert r.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("path, extra", [("/v1/rag/query", {"query": "where is it"}),
                                         ("/v1/rag/upsert", {"documents": [{"id": "d1", "content": "text"}]})])
@pytest.mark.parametrize("namespace", ["x" * 65, "has space", 7, None], ids=["65-chars", "space", "number", "null"])
async def test_the_rag_routes_refuse_a_malformed_namespace_before_any_paid_call(harness, path, extra, namespace):
    harness.open_mode()
    harness.set_state(rag_embedding=NoEmbeddingsExpected())  # rag_service stays None: never reached
    r = await harness.request("POST", path, json={"namespace": namespace, **extra})
    assert r.status_code == 400
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", "namespace")
    assert harness.usage_rows == []


def _nested(levels: int) -> dict:
    """An object nested `levels` deep: {"a": {"a": ... {}}}."""
    metadata: dict = {}
    for _ in range(levels - 1):
        metadata = {"a": metadata}
    return metadata


UNBOUNDED_DOCUMENTS = {
    "129-char-id": ({"id": "x" * 129, "content": "text"}, "documents[1].id"),
    "1-mib-id": ({"id": "x" * 2**20, "content": "text"}, "documents[1].id"),
    "number-id": ({"id": 7, "content": "text"}, "documents[1].id"),
    "empty-id": ({"id": "", "content": "text"}, "documents[1].id"),
    "string-metadata": ({"id": "d2", "content": "text", "metadata": "a string"}, "documents[1].metadata"),
    "list-metadata": ({"id": "d2", "content": "text", "metadata": [1, 2]}, "documents[1].metadata"),
    "1-mib-metadata": ({"id": "d2", "content": "text", "metadata": {"blob": "m" * 2**20}}, "documents[1].metadata"),
    "40-kib-and-1-metadata": ({"id": "d2", "content": "text", "metadata": {"b": "m" * (40 * 1024 - 7)}},
                              "documents[1].metadata"),
    # 2-byte characters are counted as their UTF-8 bytes, not as characters.
    "40-kib-and-1-of-2-byte-chars": ({"id": "d2", "content": "text",
                                      "metadata": {"b": "ü" * ((40 * 1024 - 8) // 2) + "m"}},
                                     "documents[1].metadata"),
    "33-levels-metadata": ({"id": "d2", "content": "text", "metadata": _nested(33)}, "documents[1].metadata"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", UNBOUNDED_DOCUMENTS)
async def test_rag_upsert_refuses_an_unbounded_id_or_metadata_before_any_paid_call(harness, name):
    document, param = UNBOUNDED_DOCUMENTS[name]
    harness.open_mode()
    harness.set_state(rag_embedding=NoEmbeddingsExpected())  # rag_service stays None: never reached
    r = await harness.request("POST", "/v1/rag/upsert",
                              json={"documents": [{"id": "d1", "content": "fine"}, document]})
    assert r.status_code == 400
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", param)
    assert harness.usage_rows == []


@pytest.mark.asyncio
async def test_rag_upsert_takes_an_id_and_metadata_at_their_limits(harness):
    harness.open_mode()
    store = VectorStore(_EarlierKeyTable(taken=set()))
    harness.set_state(rag_embedding=None, rag_service=RAGService(store, retriever=None))
    at_the_limit = {"b": "m" * (40 * 1024 - 8)}  # {"b":"..."} is 8 bytes of compact JSON besides the value
    documents = [{"id": "x" * 128, "content": "text", "metadata": at_the_limit},
                 {"id": "d2", "content": "text", "metadata": None}, {"id": "d3", "content": "text"}]
    r = await harness.request("POST", "/v1/rag/upsert", json={"documents": documents})
    assert r.status_code == 200 and r.json()["count"] == 3
    [remembered] = store._store.values()  # one tenant's "default" namespace
    assert remembered["x" * 128].metadata == at_the_limit


# Metadata at the limits the size walk counts to. (A lone surrogate, which a
# first version took, is refused: see the poison tests below.)
METADATA_AT_THE_LIMITS = {
    "32-levels": _nested(32),
    "2-byte-chars-at-the-limit": {"b": "ü" * ((40 * 1024 - 8) // 2)},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", METADATA_AT_THE_LIMITS)
async def test_rag_upsert_takes_any_json_metadata_within_the_limits(harness, name):
    harness.open_mode()
    store = VectorStore(_EarlierKeyTable(taken=set()))
    harness.set_state(rag_embedding=None, rag_service=RAGService(store, retriever=None))
    metadata = METADATA_AT_THE_LIMITS[name]
    body = json.dumps({"documents": [{"id": "d1", "content": "text", "metadata": metadata}]})  # ASCII escapes
    r = await harness.request("POST", "/v1/rag/upsert", content=body.encode(),
                              headers={"Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["count"] == 1
    [remembered] = store._store.values()
    assert remembered["d1"].metadata == metadata


# JSON that json.loads takes and no reply can carry: FastAPI encodes a reply as
# strict UTF-8 with allow_nan=False. Stored, each made every later
# /v1/rag/query that returned the document a 500, which clients retry.
POISON_DOCUMENTS = {
    "lone-surrogate-in-a-metadata-value": ('{"id":"d1","content":"zebra stripes","metadata":{"a":"x\\ud800y"}}',
                                           "documents[0].metadata"),
    "lone-surrogate-in-a-metadata-key": ('{"id":"d1","content":"zebra stripes","metadata":{"x\\udfff":1}}',
                                         "documents[0].metadata"),
    "nan-in-metadata": ('{"id":"d1","content":"zebra stripes","metadata":{"a":NaN}}', "documents[0].metadata"),
    "infinity-in-metadata": ('{"id":"d1","content":"zebra stripes","metadata":{"a":[1,-Infinity]}}',
                             "documents[0].metadata"),
    "lone-surrogate-in-the-id": ('{"id":"d\\ud800","content":"zebra stripes"}', "documents[0].id"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", POISON_DOCUMENTS)
async def test_rag_upsert_refuses_what_no_query_reply_can_carry(harness, name):
    document, param = POISON_DOCUMENTS[name]
    harness.open_mode()
    store = VectorStore(_EarlierKeyTable(taken=set()))
    harness.set_state(rag_embedding=None, rag_service=RAGService(store, HybridRetriever(store)))
    up = await harness.request("POST", "/v1/rag/upsert", content=('{"documents":[' + document + "]}").encode(),
                               headers={"Content-Type": "application/json"})
    query = await harness.request("POST", "/v1/rag/query", json={"query": "zebra stripes"})

    assert up.status_code == 400
    assert (up.json()["error"]["code"], up.json()["error"]["param"]) == ("invalid_value", param)
    assert query.status_code == 200 and query.json()["count"] == 0


@pytest.mark.parametrize("metadata", [{"a": [0] * 100_000}, {"a": ["x" * 100] * 10_000}],
                         ids=["its-commas-pass-the-cap", "its-members-pass-the-cap"])
def test_the_metadata_size_walk_stops_at_its_cap(monkeypatch, metadata):
    """An 8 MiB body holding 4 million zeros held the event loop 4.5 s: the walk sized every member first."""
    sized = []
    dumps = json.dumps
    monkeypatch.setattr(routes.json, "dumps", lambda value, **kw: sized.append(value) or dumps(value, **kw))
    assert routes._compact_json_bytes(metadata, max_depth=32, max_bytes=40 * 1024, where="metadata") is None
    assert len(sized) < 500  # about 400 strings of 100 bytes fill 40 KiB; the zeros are never reached


def _upsert_body_with_metadata_nested(levels: int) -> bytes:
    """Built as text: json.dumps itself cannot write nesting this deep."""
    metadata = '{"a":' * levels + "1" + "}" * levels
    return ('{"documents":[{"id":"d1","content":"text","metadata":' + metadata + "}]}").encode()


def _this_python_parses(body: bytes) -> bool:
    try:
        json.loads(body)
    except RecursionError:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("levels, code, param", [(90_000, "invalid_value", "documents[0].metadata"),
                                                 (200_000, "invalid_json", None)])
async def test_rag_upsert_refuses_metadata_nested_past_what_json_dumps_can_write_with_a_400(
        harness, monkeypatch, levels, code, param):
    """90,000 levels parse but json.dumps raised RecursionError on them; 200,000 do not even parse.

    Only with the JSON limits raised that far: as shipped, both are refused before they are parsed.
    """
    monkeypatch.setattr(settings, "max_json_depth", 250_000)
    monkeypatch.setattr(settings, "max_json_values_embeddings", 500_000)
    body = _upsert_body_with_metadata_nested(levels)
    if code == "invalid_value" and not _this_python_parses(body):
        # Python 3.14's json parses 90,000 levels; 3.11's stops near 1,000 with RecursionError,
        # so there the body is refused one step sooner, as not valid JSON. Both are a 400.
        code, param = "invalid_json", None
    harness.open_mode()
    harness.set_state(rag_embedding=NoEmbeddingsExpected())  # rag_service stays None: never reached
    r = await harness.request("POST", "/v1/rag/upsert", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == (code, param)


@pytest.mark.asyncio
async def test_a_rag_body_python_cannot_parse_is_a_400_not_a_500(harness):
    """An integer past Python's 4,300-digit limit raised a plain ValueError, not a JSONDecodeError."""
    harness.open_mode()
    harness.set_state(rag_embedding=NoEmbeddingsExpected())
    r = await harness.request("POST", "/v1/rag/query", content=b'{"query": "q", "top_k": ' + b"9" * 5000 + b"}",
                              headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_json"


@pytest.mark.asyncio
async def test_an_mcp_tool_nobody_registered_is_a_404_not_a_retryable_502(harness):
    harness.keys_mode()
    key = await harness.issue("acme")
    harness.set_state(mcp_gateway=MCPGateway(MCPRegistry()))
    r = await harness.request("POST", "/v1/mcp/tools/no_such_tool/invoke", key=key, json={"payload": {}})
    assert r.status_code == 404
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("tool_not_found", "tool_name")
