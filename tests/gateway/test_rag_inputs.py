"""A caller's mistake in a RAG request is a 400 invalid_value, never a 500 or a silent half-store.

- /v1/rag/query took a list as `query` (the embeddings route allows one), and
  retrieval then failed inside the gateway: "'list' object has no attribute
  'lower'", a 500, which meshloop retries.
- /v1/rag/upsert checked that each document had an id, not what it was: a
  number or null was a 200 with persisted false (Postgres refused it, so it
  lived in one instance's memory), and a list or an object was a 500.
"""
import asyncio
import json
import math
import random
import struct

import asyncpg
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
    assert routes._compact_json_bytes(value, max_depth=9, max_bytes=size, where="metadata") == size
    assert routes._compact_json_bytes(value, max_depth=9, max_bytes=size - 1, where="metadata") is None


def _some_numbers() -> list[float]:
    """Those at the edges, and as many of any size as there are bit patterns to draw (0.1 % are no number)."""
    drawn = struct.iter_unpack("d", random.Random(17).randbytes(8 * 2_000))
    return [1e308, 1e-300, 5e-324, 1.7976931348623157e308, -1.5e-300, 1e16, 1e22, 1.5e10, 1e-5, 0.0001, 0.1, 1.0, -123.5,
            *(number for (number,) in drawn if math.isfinite(number))]


@pytest.mark.parametrize("number, digits", [(1e308, 309), (-1e308, 310), (1e-300, 302), (1.5e-10, 13), (1e16, 17), (1e-5, 7),
                                            (0.1, 3), (2.0, 3)])
def test_a_number_counts_for_the_digits_postgres_gives_it_back_in(number, digits):
    """40 KB of numbers like 1e308 were let in, and were 1.7 MB in each reply and each load (SEC-R6-1)."""
    assert routes._compact_json_bytes([number], max_depth=1, max_bytes=2 + digits, where="metadata") == 2 + digits
    assert routes._compact_json_bytes([number], max_depth=1, max_bytes=1 + digits, where="metadata") is None


@pytest.mark.asyncio
async def test_postgres_writes_each_number_in_as_many_digits_as_it_was_counted_for(plain_dsn):
    numbers = _some_numbers()
    conn = await asyncpg.connect(plain_dsn)
    try:
        written = (await conn.fetchval("SELECT $1::jsonb::text", json.dumps(numbers)))[1:-1].split(", ")
    finally:
        await conn.close()
    assert [routes._number_bytes(number) for number in numbers] == [len(digits) for digits in written]
    assert [float(digits) for digits in written] == numbers


@pytest.mark.asyncio
async def test_metadata_of_long_numbers_is_refused_and_a_few_of_them_are_kept(harness):
    """An honest p-value or two is no trouble."""
    _rag_service(harness)

    async def refused(numbers: list[float]) -> str | None:
        documents = [{"id": "fine", "content": "a"}, {"id": "d1", "content": "a", "metadata": {"x": numbers}}]
        return await _refused(harness, "/v1/rag/upsert", {"documents": documents})

    assert await refused([1e308] * 5_714) == "documents[1].metadata"
    assert await refused([1e308] * 100 + [3.2e-45] * 100) is None
    assert await refused([0.123456789] * 3_000) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("sizes, turns", [([40_960] * 4, 4), ([400] * 100, 0), ([20_480, 20_480], 1), ([20_480, 20_479], 0),
                                          ([40_960, 40_959], 1)])
async def test_others_get_a_turn_after_each_40_kib_of_metadata_checked(sizes, turns):
    """A body of nothing else held the event loop for 0.6 to 1.2 s of CPU, and nobody's call moved meanwhile."""
    had = 0

    async def somebody_else():
        nonlocal had
        while True:
            await asyncio.sleep(0)
            had += 1

    other = asyncio.create_task(somebody_else())
    await asyncio.sleep(0)
    before = had
    await routes._check_rag_documents([{"id": str(i), "metadata": {"x": "a" * (size - 8)}} for i, size in enumerate(sizes)])
    other.cancel()
    assert had - before == turns


@pytest.mark.parametrize("value", [[[[]]], {"a": {"b": {}}}, [{"a": []}]])
def test_every_object_and_array_is_a_level(value):
    assert routes._compact_json_bytes(value, max_depth=3, max_bytes=100, where="metadata") is not None
    assert routes._compact_json_bytes(value, max_depth=2, max_bytes=100, where="metadata") is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), [[float("-inf")]]])
def test_what_no_reply_can_carry_is_not_kept(value):
    assert routes._compact_json_bytes(value, max_depth=9, max_bytes=1000, where="metadata") is None


# -- what Postgres cannot keep (SEC-R5-1, SEC-R5-2) -------------------------------------------------------------

FINE, NUL = {"id": "fine", "content": "a", "metadata": {"page": 1}}, "page 1\0page 2"


def _upsert_of(**document) -> tuple[str, dict]:
    return "/v1/rag/upsert", {"documents": [FINE, {"id": "d2", "content": "b", **document}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body, param, what", [
    (*_upsert_of(id=NUL), "documents[1].id", "NUL"),
    (*_upsert_of(content=NUL), "documents[1].content", "NUL"),
    (*_upsert_of(metadata={"text": NUL}), "documents[1].metadata", "NUL"),
    (*_upsert_of(metadata={NUL: 1}), "documents[1].metadata", "NUL"),
    (*_upsert_of(metadata={"pages": [1, {"text": ["fine", NUL]}]}), "documents[1].metadata", "NUL"),
    (*_upsert_of(id="\ud800"), "documents[1].id", "lone surrogate"),
    (*_upsert_of(metadata={"a": ["\ud800"]}), "documents[1].metadata", "lone surrogate"),
    ("/v1/rag/upsert", {"documents": [FINE], "namespace": "kb\0"}, "namespace", "namespace must be"),
    ("/v1/rag/delete", {"ids": ["fine", NUL]}, "ids[1]", "NUL"),
    ("/v1/rag/delete", {"ids": ["fine"], "namespace": "kb\0"}, "namespace", "namespace must be"),
    ("/v1/rag/query", {"query": NUL}, "query", "NUL"),
    ("/v1/rag/query", {"query": "a", "namespace": "kb\0"}, "namespace", "namespace must be"),
    ("/v1/feedback", {"trace_id": "t1", "thumbs": "up", "comment": NUL}, "comment", "NUL"),
    ("/v1/feedback", {"trace_id": NUL, "thumbs": "up"}, "trace_id", "control character"),
])
async def test_text_postgres_cannot_keep_is_a_400_that_names_it_before_anything_is_paid_for(harness, path, body, param, what):
    """One such text undid the whole batch after its rows were on the disk, under a 200 that did not say why."""
    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"it asked for {name}")

    harness.open_mode()
    harness.set_state(rag_service=Untouched(), rag_embedding=Untouched(), feedback_store=Untouched())
    r = await harness.request("POST", path, content=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["param"]) == (400, "invalid_value", param), r.text
    assert what in error["message"] and r.headers["x-inferroute-billed"] == "no"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/usage?group_by=metadata.a%00", "/v1/usage?group_by=model&after=a%00",
                                  "/v1/routing/configs/a%00"])
async def test_a_read_that_names_what_postgres_cannot_keep_is_a_400_and_no_outage(harness, path):
    class Untouched:
        async def get(self, *args):
            raise AssertionError("it asked Postgres")

    harness.open_mode()
    harness.set_state(config_registry=Untouched())
    r = await harness.request("GET", path)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_value"), r.text
    assert "NUL" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_a_text_that_is_only_embedded_may_hold_a_nul(harness):
    """/v1/embeddings stores nothing: what its text may be is the provider's to say."""
    class Embedder:
        model = "text-embedding-3-small"

        async def embed_with_usage(self, texts, **_):
            return [[0.5] for _ in texts], len(texts)

    harness.open_mode()
    harness.set_state(rag_embedding=Embedder())
    r = await harness.request("POST", "/v1/embeddings", json={"input": ["fine", NUL], "model": "text-embedding-3-small"})
    assert r.status_code == 200, r.text
