"""/v1/rag/upsert says where the documents went, and refuses an id the RAG table's earlier key would give away."""
import pytest

from app.rag.rag_service import RAGService
from app.rag.store import VectorStore
from tests.rag.test_store import _EarlierKeyTable, _UnreachableDatabase


def _rag(database) -> RAGService:
    return RAGService(VectorStore(database), retriever=None)


async def _upsert(harness, *ids: str):
    # No embedding service: the documents go in for keyword search alone, with no paid call.
    harness.set_state(rag_embedding=None)
    documents = [{"id": doc_id, "content": f"the text of {doc_id}"} for doc_id in ids]
    return await harness.request("POST", "/v1/rag/upsert", json={"namespace": "faq", "documents": documents})


@pytest.mark.asyncio
async def test_an_upsert_says_whether_postgres_has_the_documents(harness):
    harness.open_mode()
    harness.set_state(rag_service=_rag(_EarlierKeyTable(taken=set())))
    r = await _upsert(harness, "faq-1")
    assert r.status_code == 200
    assert r.json() == {"status": "upserted", "count": 1, "namespace": "faq", "persisted": True}

    # Postgres away: kept in this instance's memory only, gone at its restart and unseen by the others.
    harness.set_state(rag_service=_rag(_UnreachableDatabase()))
    r = await _upsert(harness, "faq-1")
    assert r.status_code == 200 and r.json()["persisted"] is False


@pytest.mark.asyncio
async def test_an_id_held_under_the_earlier_key_is_a_503_that_asks_for_a_retry(harness):
    harness.open_mode()
    harness.set_state(rag_service=_rag(_EarlierKeyTable(taken={"faq-1"})))
    r = await _upsert(harness, "b-only", "faq-1")

    # The gateway's own state, not the caller's mistake: retryable, and nothing of the batch was stored.
    assert r.status_code == 503 and r.headers["retry-after"] == "60"
    error = r.json()["error"]
    assert (error["type"], error["code"], error["param"]) == ("server_error", "rag_store_migrating", "documents")
    assert "'faq-1'" in error["message"] and "none of this request's documents were stored" in error["message"]
