"""A caller's mistake in a RAG request is a 400 invalid_value, never a 500 or a silent half-store.

- /v1/rag/query took a list as `query` (the embeddings route allows one), and
  retrieval then failed inside the gateway: "'list' object has no attribute
  'lower'", a 500, which meshloop retries.
- /v1/rag/upsert checked that each document had an id, not what it was: a
  number or null was a 200 with persisted false (Postgres refused it, so it
  lived in one instance's memory), and a list or an object was a 500.
"""
import json

import pytest

from app.core.config import settings
from app.core.database import RAG_SCHEMA_SQL
from app.gateway import routes
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.rag.test_store import _UnreachableDatabase


def _rag_service(harness) -> None:
    """RAG over memory alone (Postgres away), keyword search only: no embedding service, so no paid call."""
    harness.open_mode()
    store = VectorStore(_UnreachableDatabase())
    harness.set_state(rag_service=RAGService(store, HybridRetriever(store)), rag_embedding=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [["what", "is"], {"text": "what"}, 42], ids=["list", "object", "number"])
async def test_a_query_that_is_not_a_string_is_a_400(harness, query):
    _rag_service(harness)
    r = await harness.request("POST", "/v1/rag/query", json={"namespace": "faq", "query": query})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("invalid_value", "query")


@pytest.mark.asyncio
async def test_a_string_query_is_answered(harness):
    _rag_service(harness)
    r = await harness.request("POST", "/v1/rag/query", json={"namespace": "faq", "query": "what is it"})
    assert r.status_code == 200 and r.json()["count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("doc_id", [7, None, ["a"], {"id": "a"}, "", "x" * (routes.RAG_DOCUMENT_ID_MAX_CHARS + 1)],
                         ids=["number", "null", "list", "object", "empty", "too long"])
async def test_a_document_id_that_is_not_a_storable_string_is_a_400(harness, doc_id):
    _rag_service(harness)
    documents = [{"id": "fine", "content": "a"}, {"id": doc_id, "content": "b"}]
    r = await harness.request("POST", "/v1/rag/upsert", json={"namespace": "faq", "documents": documents})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("invalid_value", "documents[1].id")


@pytest.mark.asyncio
@pytest.mark.parametrize("documents", ["d1", {"id": "d1"}, ["d1"], [{"id": "d1", "content": "a"}, {"content": "b"}]],
                         ids=["text", "object", "list of texts", "one without an id"])
async def test_documents_that_are_not_a_list_of_documents_are_a_400(harness, documents):
    _rag_service(harness)
    assert await _refused(harness, "/v1/rag/upsert", {"documents": documents}) == "documents"


@pytest.mark.asyncio
async def test_an_id_at_the_length_limit_is_stored(harness):
    _rag_service(harness)
    documents = [{"id": "x" * routes.RAG_DOCUMENT_ID_MAX_CHARS, "content": "a"}]
    r = await harness.request("POST", "/v1/rag/upsert", json={"namespace": "faq", "documents": documents})
    assert r.status_code == 200 and r.json()["count"] == 1


def test_the_id_limit_is_the_rag_tables_column_width():
    assert f"id VARCHAR({routes.RAG_DOCUMENT_ID_MAX_CHARS}) NOT NULL" in RAG_SCHEMA_SQL


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body, param", [
    ("/v1/rag/query", '{"query":"zebra \\ud800 stripes"}', "query"),
    ("/v1/rag/upsert", '{"documents":[{"id":"d1","content":"zebra \\ud800 stripes"}]}', "documents.content[0]"),
    ("/v1/embeddings", '{"input":["fine","zebra \\udfff"]}', "input[1]"),
], ids=["query", "upsert-content", "embeddings-input"])
async def test_text_with_a_lone_surrogate_is_a_400_not_a_500(harness, path, body, param):
    # Valid JSON, but no UTF-8 text: sizing it (str.encode) raised UnicodeEncodeError, a 500.
    _rag_service(harness)
    r = await harness.request("POST", path, content=body.encode(), headers={"Content-Type": "application/json"})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("invalid_value", param)


# -- the limits: what is exactly at one is taken, and a step past it is a 400 ---------------------------------


async def _refused(harness, path: str, body: dict) -> str | None:
    """The field a 400 names, or None when the request was taken."""
    r = await harness.request("POST", path, json=body)
    if r.status_code == 200:
        return None
    error = r.json()["error"]
    assert (r.status_code, error["code"]) == (400, "invalid_value"), r.text
    return error["param"]


@pytest.mark.asyncio
async def test_as_many_texts_as_the_limit_and_as_long_are_taken(harness, monkeypatch):
    monkeypatch.setattr(settings, "embedding_max_inputs", 2)
    monkeypatch.setattr(settings, "embedding_max_input_bytes", 6)
    _rag_service(harness)

    async def refused(*texts):
        documents = [{"id": str(i), "content": text} for i, text in enumerate(texts)]
        return await _refused(harness, "/v1/rag/upsert", {"documents": documents})

    assert await refused("abcdef", "éèà") is None  # six bytes each
    assert await refused("a", "b", "c") == "documents.content"
    assert await refused("a", "éèàa") == "documents.content[1]"


METADATA = {"title": "Zebra é", "pages": [1, 22, 3.5], "draft": False, "by": None, "empty": [{}, []], "in": {"a": {"b": 1}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, room", [("_MAX_RAG_DOCUMENT_METADATA_BYTES", None),
                                         ("_MAX_RAG_DOCUMENT_METADATA_DEPTH", 3)], ids=["bytes", "depth"])
async def test_metadata_at_a_limit_is_kept(harness, monkeypatch, limit, room):
    if room is None:
        room = len(json.dumps(METADATA, ensure_ascii=False, separators=(",", ":")).encode())
    _rag_service(harness)
    body = {"documents": [{"id": "d1", "content": "a", "metadata": METADATA}]}
    monkeypatch.setattr(routes, limit, room)
    assert await _refused(harness, "/v1/rag/upsert", body) is None
    monkeypatch.setattr(routes, limit, room - 1)
    assert await _refused(harness, "/v1/rag/upsert", body) == "documents[0].metadata"


@pytest.mark.parametrize("value", [METADATA, {}, [], [[]], [1, 2], {"a": 1, "b": 2}, "", "é\n", 12, -1.5, True, None])
def test_what_json_takes_is_counted_to_the_byte(value):
    size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())
    assert routes._compact_json_bytes(value, max_depth=9, max_bytes=size) == size
    assert routes._compact_json_bytes(value, max_depth=9, max_bytes=size - 1) is None


@pytest.mark.parametrize("value", [[[[]]], {"a": {"b": {}}}, [{"a": []}]])
def test_every_object_and_array_is_a_level(value):
    assert routes._compact_json_bytes(value, max_depth=3, max_bytes=100) is not None
    assert routes._compact_json_bytes(value, max_depth=2, max_bytes=100) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "\ud800", {"\ud800": 1}, [[float("-inf")]]])
def test_what_no_reply_can_carry_is_not_kept(value):
    assert routes._compact_json_bytes(value, max_depth=9, max_bytes=1000) is None
