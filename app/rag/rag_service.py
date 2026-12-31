import hashlib
import json
import logging
import sys
import time
from contextlib import aclosing
from dataclasses import dataclass
from app.core.config import settings
from app.auth.tenant_data import delete_keys_matching
from app.core.constants import RAG_KEY_PREFIX
from app.rag.counted import count_held
from app.rag.degraded import watching_searches
from app.rag.embeddings import EmbeddingCall
from app.rag.store import Document, UpsertResult, VectorStore
from app.rag.retriever import HybridRetriever, RetrievalResult
from app.rag.versions import DocumentVersions
from app.observability.metrics import rag_query_total, rag_query_duration

logger = logging.getLogger("inferroute")

# A larger result is not cached. An entry is read whole before it can be counted (_count), by every search in flight at
# once, and the five longest documents are 0.4 MB, or 1.2 of control characters, for a question of 50 bytes.
MAX_CACHED_BYTES = 256 * 1024


def _count(*texts: str) -> None:
    count_held(sum(map(sys.getsizeof, texts)))


@dataclass(frozen=True)
class RetrievedDocuments:
    """What a query found, and the paid embedding call it took to find it."""
    documents: list[dict]  # each one's metadata is JSON text, for a reply to hold as it is
    # None: no call was made. The result came from this service's cache, or
    # there is no embedding service and BM25 alone ranked the documents.
    embedding_call: EmbeddingCall | None


class RAGService:

    def __init__(self, store: VectorStore, retriever: HybridRetriever, redis=None,
                 versions: DocumentVersions | None = None):
        self._store = store
        self._retriever = retriever
        self._redis = redis
        # Shared with the reply caches (app/cache/pipeline.py), which must notice an upsert too.
        self._versions = versions or (DocumentVersions(redis) if redis else None)
        if self._versions:
            self._versions.keep_apart_when(self._finds_what_others_cannot)
        self._cache_ttl = settings.rag_cache_ttl

    def forget_tenant_documents(self, tenant_id: str) -> int:
        """Drop a deleted tenant's documents from this process's memory: how many went.

        Its rows in Postgres go with the tenant's keys (app/auth/tenant_data.py).
        """
        return self._store.forget_tenant(tenant_id)

    async def forget_tenant_cache(self, tenant_id: str) -> int:
        """Delete a deleted tenant's cached query results: how many keys went."""
        return await delete_keys_matching(self._redis, f"{RAG_KEY_PREFIX}:{tenant_id}:*") if self._redis else 0

    def _finds_what_others_cannot(self, tenant_id: str, namespace: str) -> bool:
        """Whether a search here depends on documents that are in this process's memory only.

        With no embedding service every search does: the keyword index is
        this process's own, and an upsert reaches only the instance that took it.
        """
        return self._retriever.keyword_only or self._store.holds_unpersisted(tenant_id, namespace)

    async def _cache_key(self, tenant_id: str, namespace: str, query: str, top_k: int) -> str | None:
        """Where this query's result is cached, or None when it may not be.

        top_k is part of the question: a result for 1 document used to answer
        a later query for 10. The parts are JSON, not joined by ":", which a
        namespace may contain: "a:b" with "c" was the same key as "a" with "b:c".
        """
        version = await self._versions.current(tenant_id, namespace) if self._versions else None
        if version is None:
            return None
        # "text": how an entry has its metadata. The release before this one has it parsed, under another key.
        asked = json.dumps([namespace, version, top_k, query, "text"])
        return f"{RAG_KEY_PREFIX}:{tenant_id}:{hashlib.sha256(asked.encode()).hexdigest()}"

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

        top_k = top_k or settings.rag_top_k
        cache_key = await self._cache_key(tenant_id, namespace, query, top_k)
        if self._redis and cache_key:
            try:
                cached = await self._redis.get(cache_key)
                found = json.loads(cached) if cached else None
            except Exception as e:
                logger.warning("RAG cache read error: %s", e)
                found = None
            if found is not None:
                rag_query_duration.observe(time.monotonic() - start)
                for document in found:
                    _count(document["content"], document.get("metadata", ""))
                return RetrievedDocuments(found, embedding_call=None)

        query_embedding, embedding_call = await self._retriever.embed_query(query)
        with watching_searches() as search:
            enriched = await self._search(tenant_id, namespace, query, query_embedding, top_k)

        # The texts alone first: a long result was written out only to be found too long, and held the event loop for it.
        if self._redis and cache_key and not search.degraded and sum(
                len(d["content"]) + len(d["metadata"]) for d in enriched) <= MAX_CACHED_BYTES:
            try:
                entry = json.dumps(enriched, ensure_ascii=False).encode()
                if len(entry) <= MAX_CACHED_BYTES:
                    await self._redis.setex(cache_key, self._cache_ttl, entry)
            except Exception as e:
                logger.warning("RAG cache write error: %s", e)
        if not search.degraded:  # Postgres answers: it may have what it once did not take
            await self._store.recheck_unpersisted(tenant_id, namespace)

        rag_query_duration.observe(time.monotonic() - start)
        return RetrievedDocuments(enriched, embedding_call)

    async def _search(self, tenant_id: str, namespace: str, query: str, query_embedding: list[float] | None,
                      top_k: int) -> list[dict]:
        """The best documents for the query, each with its text as Postgres, or else memory, has it."""
        results = await self._retriever.retrieve(tenant_id, namespace, query, query_embedding=query_embedding,
                                                 top_k=top_k)
        if not results:
            return []
        found = {}
        async with aclosing(self._store.documents(tenant_id, namespace, [r.doc_id for r in results])) as documents:
            async for doc in documents:
                metadata = doc.metadata if isinstance(doc.metadata, str) else _json_text(doc.metadata)
                _count(doc.content, metadata)
                found[doc.id] = (doc.content, metadata)
        return [{"doc_id": result.doc_id, "content": found[result.doc_id][0], "score": result.score,
                 "source": result.source, "metadata": found[result.doc_id][1]}
                for result in results if result.doc_id in found]

    async def upsert(
        self,
        tenant_id: str,
        namespace: str,
        documents: list[dict],
        embeddings: list[list[float]] = None,
        *,
        max_stored_bytes: int | None = None,
    ) -> UpsertResult:
        """Store the documents (VectorStore.upsert: raises DocumentIdTaken, StorageFull or WrittenTooMuch, storing none).

        The caches are told after the write, however it ended (one cut off
        at its deadline may have reached Postgres), so none answers from the
        old documents.
        """
        try:
            return await self._store.upsert(tenant_id, namespace, _as_documents(namespace, documents, embeddings),
                                            max_stored_bytes=max_stored_bytes)
        finally:
            if self._versions:
                await self._versions.outdate(tenant_id, namespace)

    async def refuse_past_limit(self, tenant_id: str, namespace: str, documents: list[dict], *,
                                with_vectors: bool, max_stored_bytes: int | None = None) -> None:
        """Raise what upsert() would, now, for a tenant at its storage limit (VectorStore.refuse_past_limit)."""
        await self._store.refuse_past_limit(tenant_id, namespace, _as_documents(namespace, documents),
                                            with_vectors=with_vectors, max_stored_bytes=max_stored_bytes)

    async def delete(self, tenant_id: str, namespace: str, ids: list[str] | None = None, *,
                     max_stored_bytes: int | None = None) -> int:
        """Delete these documents of the namespace, or all of them (None): how many there were (VectorStore.delete).

        The caches are told as for an upsert, however it ended.
        """
        try:
            return await self._store.delete(tenant_id, namespace, ids, max_stored_bytes=max_stored_bytes)
        finally:
            if self._versions:
                await self._versions.outdate(tenant_id, namespace)


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _as_documents(namespace: str, documents: list[dict], embeddings: list[list[float]] | None = None) -> list[Document]:
    return [Document(id=d["id"], content=d["content"], embedding=embeddings[i] if embeddings else [],
                     namespace=namespace, metadata=d.get("metadata", {})) for i, d in enumerate(documents)]
