import json
import logging
import time
from dataclasses import dataclass
from app.core.config import settings
from app.auth.tenant_data import delete_keys_matching
from app.core.constants import RAG_KEY_PREFIX
from app.rag.embeddings import EmbeddingCall
from app.rag.store import Document, UpsertResult, VectorStore
from app.rag.retriever import HybridRetriever, RetrievalResult
from app.observability.metrics import rag_query_total, rag_query_duration

logger = logging.getLogger("inferroute")


@dataclass(frozen=True)
class RetrievedDocuments:
    """What a query found, and the paid embedding call it took to find it."""
    documents: list[dict]
    # None: no call was made. The result came from this service's cache, or
    # there is no embedding service and BM25 alone ranked the documents.
    embedding_call: EmbeddingCall | None


class RAGService:

    def __init__(self, store: VectorStore, retriever: HybridRetriever, redis=None):
        self._store = store
        self._retriever = retriever
        self._redis = redis
        self._cache_ttl = settings.rag_cache_ttl

    def forget_tenant_documents(self, tenant_id: str) -> int:
        """Drop a deleted tenant's documents from this process's memory: how many went.

        Its rows in Postgres go with the tenant's keys (app/auth/tenant_data.py).
        """
        return self._store.forget_tenant(tenant_id)

    async def forget_tenant_cache(self, tenant_id: str) -> int:
        """Delete a deleted tenant's cached query results: how many keys went."""
        return await delete_keys_matching(self._redis, f"{RAG_KEY_PREFIX}:{tenant_id}:*") if self._redis else 0

    def _cache_key(self, tenant_id: str, namespace: str, query: str) -> str:
        import hashlib
        h = hashlib.sha256(f"{tenant_id}:{namespace}:{query}".encode()).hexdigest()
        return f"{RAG_KEY_PREFIX}:{tenant_id}:{h}"

    async def query(
        self,
        tenant_id: str,
        namespace: str,
        query: str,
        top_k: int = None,
    ) -> list[dict]:
        """The documents of `namespace` that match `query` (query_with_usage, without the embedding call)."""
        return (await self.query_with_usage(tenant_id, namespace, query, top_k=top_k)).documents

    async def query_with_usage(
        self,
        tenant_id: str,
        namespace: str,
        query: str,
        top_k: int = None,
    ) -> RetrievedDocuments:
        """The documents of `namespace` that match `query`, and the paid embedding call made to find them.

        A result served from the cache made no call, so there is nothing to
        charge for it: the gateway meters each retrieval by what this says
        (app/gateway/routes.py _metered_rag_query).
        """
        start = time.monotonic()
        rag_query_total.labels(tenant_id=tenant_id).inc()

        cache_key = self._cache_key(tenant_id, namespace, query)
        if self._redis:
            try:
                cached = await self._redis.get(cache_key)
                if cached:
                    rag_query_duration.observe(time.monotonic() - start)
                    return RetrievedDocuments(json.loads(cached), embedding_call=None)
            except Exception as e:
                logger.warning("RAG cache read error: %s", e)

        query_embedding, embedding_call = await self._retriever.embed_query(query)
        results = await self._retriever.retrieve(tenant_id, namespace, query, query_embedding=query_embedding,
                                                 top_k=top_k)

        enriched = []
        for result in results:
            doc = await self._store.get_document(tenant_id, namespace, result.doc_id)
            enriched.append({
                "doc_id": result.doc_id,
                "content": doc.content if doc else "",
                "score": result.score,
                "source": result.source,
                "metadata": doc.metadata if doc else {},
            })

        if self._redis:
            try:
                await self._redis.setex(cache_key, self._cache_ttl, json.dumps(enriched))
            except Exception as e:
                logger.warning("RAG cache write error: %s", e)

        rag_query_duration.observe(time.monotonic() - start)
        return RetrievedDocuments(enriched, embedding_call)

    async def upsert(
        self,
        tenant_id: str,
        namespace: str,
        documents: list[dict],
        embeddings: list[list[float]] = None,
    ) -> UpsertResult:
        """Store the documents (VectorStore.upsert: raises DocumentIdTaken, storing none of them)."""
        docs = []
        for i, d in enumerate(documents):
            doc = Document(
                id=d["id"],
                content=d["content"],
                embedding=embeddings[i] if embeddings else [],
                namespace=namespace,
                metadata=d.get("metadata", {}),
            )
            docs.append(doc)

        return await self._store.upsert(tenant_id, namespace, docs)
