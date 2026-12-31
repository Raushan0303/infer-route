import pytest
from unittest.mock import AsyncMock
from app.rag.embeddings import EmbeddingCall
from app.rag.rag_service import RAGService, RetrievedDocuments
from app.rag.store import VectorStore, Document
from app.rag.retriever import HybridRetriever


@pytest.mark.asyncio
async def test_rag_query_returns_results():
    store = VectorStore()
    docs = [
        Document(id="d1", content="machine learning", embedding=[1.0, 0.0]),
        Document(id="d2", content="deep learning", embedding=[0.8, 0.2]),
    ]
    await store.upsert("tenant_a", "ns1", docs)

    retriever = HybridRetriever(store)
    service = RAGService(store, retriever, redis=None)

    results = await service.query("tenant_a", "ns1", "machine learning")
    # Without an embedding service only BM25 runs: the document with both query terms ranks first.
    assert [(r["doc_id"], r["source"]) for r in results] == [("d1", "bm25"), ("d2", "bm25")]
    assert results[0]["score"] > results[1]["score"]


@pytest.mark.asyncio
async def test_rag_upsert():
    store = VectorStore()
    retriever = HybridRetriever(store)
    service = RAGService(store, retriever, redis=None)

    documents = [
        {"id": "d1", "content": "hello world"},
        {"id": "d2", "content": "foo bar"},
    ]
    embeddings = [[1.0, 0.0], [0.0, 1.0]]

    result = await service.upsert("tenant_a", "ns1", documents, embeddings)
    assert result.count == 2


@pytest.mark.asyncio
async def test_rag_query_with_redis_cache():
    mock_redis = AsyncMock()
    mock_redis.get.return_value = '[{"doc_id": "cached", "content": "cached", "score": 1.0, "source": "dense"}]'

    store = VectorStore()
    retriever = HybridRetriever(store)
    service = RAGService(store, retriever, redis=mock_redis)

    results = await service.query("tenant_a", "ns1", "test")
    assert len(results) == 1
    assert results[0]["doc_id"] == "cached"


class _Embeddings:
    """An embedding service that says what each call billed."""

    def __init__(self, tokens: int | None):
        self.calls: list[list[str]] = []
        self._tokens = tokens

    async def embed_with_usage(self, texts):
        self.calls.append(texts)
        return [[1.0, 0.0] for _ in texts], self._tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [7, None], ids=["reported", "not reported"])
async def test_a_query_says_what_its_embedding_call_billed(tokens):
    store = VectorStore()
    await store.upsert("tenant_a", "ns1", [Document(id="d1", content="machine learning", embedding=[1.0, 0.0])])
    embeddings = _Embeddings(tokens)
    service = RAGService(store, HybridRetriever(store, embeddings), redis=None)

    retrieved = await service.query_with_usage("tenant_a", "ns1", "machine learning")

    assert embeddings.calls == [["machine learning"]]  # one call, for the query
    assert retrieved.embedding_call == EmbeddingCall(tokens)
    assert [doc["doc_id"] for doc in retrieved.documents] == ["d1"]


@pytest.mark.asyncio
async def test_a_query_the_cache_answers_makes_no_embedding_call():
    mock_redis = AsyncMock()
    mock_redis.get.return_value = '[{"doc_id": "cached", "content": "cached", "score": 1.0, "source": "dense"}]'
    store = VectorStore()
    embeddings = _Embeddings(7)
    service = RAGService(store, HybridRetriever(store, embeddings), redis=mock_redis)

    retrieved = await service.query_with_usage("tenant_a", "ns1", "test")

    assert retrieved == RetrievedDocuments(
        [{"doc_id": "cached", "content": "cached", "score": 1.0, "source": "dense"}], embedding_call=None)
    assert embeddings.calls == []


@pytest.mark.asyncio
async def test_without_an_embedding_service_a_query_makes_no_call():
    store = VectorStore()
    retrieved = await RAGService(store, HybridRetriever(store), redis=None).query_with_usage("tenant_a", "ns1", "x")
    assert retrieved.embedding_call is None
