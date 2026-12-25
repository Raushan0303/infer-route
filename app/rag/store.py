import logging
import json
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.database import Database, db

logger = logging.getLogger("inferroute")


@dataclass
class Document:
    id: str
    content: str
    embedding: list[float] = field(default_factory=list)
    namespace: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class UpsertResult:
    count: int
    # False: Postgres could not be reached, or refused the batch (a write
    # failed, and the whole batch was rolled back), so the documents live in
    # this process's memory only: gone at the next restart, and never seen by
    # the gateway's other instances.
    persisted: bool


class DocumentIdTaken(Exception):
    """rag_documents still has its earlier key, on the id alone, and another tenant or namespace holds this id.

    Under that key the document could only replace the other one, so it is
    refused, and nothing of its upsert is stored. The background step that
    moves the key (app/core/database.py RAG_KEY_COLUMNS) ends this.
    """

    def __init__(self, doc_id: str):
        super().__init__(f"the document id {doc_id!r} is held elsewhere under the RAG table's earlier key")
        self.doc_id = doc_id


# An upsert names no key, so it works under whichever key rag_documents has:
# (tenant_id, namespace, id), or the id alone on a table made before that key,
# until the background step moves it. ON CONFLICT (tenant_id, namespace, id)
# needs a valid unique index on exactly those columns, so on such a table it
# failed every upsert until the step finished, which on a large table takes a while.
_UPDATE_DOCUMENT = """UPDATE rag_documents SET content = $4, embedding = $5::vector, metadata = $6
    WHERE id = $1 AND tenant_id = $2 AND namespace = $3"""
_INSERT_DOCUMENT = """INSERT INTO rag_documents (id, tenant_id, namespace, content, embedding, metadata)
    VALUES ($1, $2, $3, $4, $5::vector, $6)
    ON CONFLICT DO NOTHING"""


def _vector(embedding: list[float]) -> str | None:
    return f"[{','.join(str(x) for x in embedding)}]" if embedding else None


async def _write_document(conn, tenant_id: str, namespace: str, doc: Document) -> bool:
    """Insert `doc`, or replace this tenant's and namespace's document with its id.

    False when the id is held by another tenant or namespace under the old
    id-only key. Runs inside the batch's transaction. ON CONFLICT DO NOTHING
    with no target checks every unique index the table has, the new key's
    too while its build runs, so a duplicate inserts nothing under either
    key. Of two upserts of one new document at the same instant, the later
    inserts nothing and then replaces what the earlier one wrote
    (tests/rag/test_store_postgres.py has the race on a real Postgres).
    """
    args = (doc.id, tenant_id, namespace, doc.content, _vector(doc.embedding), json.dumps(doc.metadata))
    if await conn.execute(_UPDATE_DOCUMENT, *args) != "UPDATE 0":
        return True
    if await conn.execute(_INSERT_DOCUMENT, *args) != "INSERT 0 0":
        return True
    # A row with a key this one conflicts with is there: this very document, if
    # a concurrent upsert of it just went in (the UPDATE now finds it), or else
    # another tenant's or namespace's, under the old key.
    return await conn.execute(_UPDATE_DOCUMENT, *args) != "UPDATE 0"


def _in_id_order(documents: list[Document]) -> list[Document]:
    """The batch as one transaction writes it: one document per id, the last one given, in id order.

    Each write locks its row, or waits on a row another upsert has written
    and not committed yet, until the whole batch commits. Written in the
    order the client gave, two batches holding the same ids in opposite
    orders could each hold a row the other waits for: a deadlock, which
    Postgres ends by refusing one batch. In one shared order, the later
    batch waits for the earlier one to commit, then goes on. A repeated id
    would only overwrite itself, so its last version is the one written,
    as in memory (_remember).
    """
    last_by_id = {doc.id: doc for doc in documents}
    return [last_by_id[doc_id] for doc_id in sorted(last_by_id)]


class VectorStore:
    """A tenant's documents, by namespace and id: the same key in memory and in Postgres.

    Document ids are the client's own, so two tenants (or two namespaces)
    may each hold a "faq-1"; neither may read or replace the other's
    (app/core/database.py RAG_KEY_COLUMNS).
    """

    def __init__(self, database: Database | None = None):
        # "tenant:namespace" -> document id -> the document, and its BM25 entry.
        self._store: dict[str, dict[str, Document]] = {}
        self._bm25_index: dict[str, dict[str, dict]] = {}
        self._db = database or db

    def _ns_key(self, tenant_id: str, namespace: str) -> str:
        return f"{tenant_id}:{namespace}"

    async def upsert(
        self,
        tenant_id: str,
        namespace: str,
        documents: list[Document],
    ) -> UpsertResult:
        """Store `documents` in this tenant's namespace, each replacing the one with its id there.

        Postgres first, all of the batch or none of it; then this process's
        memory, which BM25 search reads. Raises DocumentIdTaken, storing
        nothing, when the table's earlier key gives a document's id to
        another tenant or namespace.
        """
        for doc in documents:
            doc.namespace = namespace
        persisted = await self._persist(tenant_id, namespace, documents)
        self._remember(tenant_id, namespace, documents)
        logger.info("Upserted %d documents into namespace '%s'", len(documents), self._ns_key(tenant_id, namespace))
        return UpsertResult(count=len(documents), persisted=persisted)

    async def _persist(self, tenant_id: str, namespace: str, documents: list[Document]) -> bool:
        """Write the batch to Postgres in one transaction. False when Postgres was not reached or refused it."""
        try:
            pool = await self._db.get_pool()
            async with pool.acquire() as conn, conn.transaction():
                for doc in _in_id_order(documents):
                    if not await _write_document(conn, tenant_id, namespace, doc):
                        raise DocumentIdTaken(doc.id)  # rolls the whole batch back
        except DocumentIdTaken:
            raise
        except Exception as e:
            logger.warning("Failed to persist RAG documents to Postgres (kept in this process's memory only): %s", e)
            return False
        return True

    def _remember(self, tenant_id: str, namespace: str, documents: list[Document]) -> None:
        ns_key = self._ns_key(tenant_id, namespace)
        store = self._store.setdefault(ns_key, {})
        bm25_index = self._bm25_index.setdefault(ns_key, {})
        for doc in documents:
            store[doc.id] = doc
            # Replaces the entry of an earlier upsert of this id: its old text
            # must not keep matching queries.
            tokens = doc.content.lower().split()
            bm25_index[doc.id] = {
                "id": doc.id,
                "tokens": set(tokens),
                "token_list": tokens,
                "content": doc.content,
            }

    async def query_dense(
        self,
        tenant_id: str,
        namespace: str,
        query_embedding: list[float],
        top_k: int = None,
    ) -> list[tuple[str, float]]:
        # Try Postgres + pgvector first
        try:
            pool = await self._db.get_pool()
            async with pool.acquire() as conn:
                embedding_str = f"[{','.join(str(x) for x in query_embedding)}]"
                rows = await conn.fetch(
                    """SELECT id, 1 - (embedding <=> $1::vector) as similarity
                    FROM rag_documents
                    WHERE tenant_id = $2 AND namespace = $3 AND embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $4""",
                    embedding_str, tenant_id, namespace, top_k or settings.rag_top_k,
                )
                if rows:
                    return [(row["id"], float(row["similarity"])) for row in rows]
        except Exception as e:
            logger.debug("pgvector query failed, falling back to in-memory: %s", e)

        # Fallback to in-memory
        ns_key = self._ns_key(tenant_id, namespace)
        if ns_key not in self._store:
            return []

        top_k = top_k or settings.rag_top_k
        scores = []

        for doc_id, doc in self._store[ns_key].items():
            if not doc.embedding:
                continue
            score = self._cosine_similarity(query_embedding, doc.embedding)
            scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    async def query_bm25(
        self,
        tenant_id: str,
        namespace: str,
        query: str,
        top_k: int = None,
    ) -> list[tuple[str, float]]:
        ns_key = self._ns_key(tenant_id, namespace)
        if ns_key not in self._bm25_index:
            return []

        top_k = top_k or settings.rag_top_k
        query_tokens = set(query.lower().split())

        entries = list(self._bm25_index[ns_key].values())
        if not entries:
            return []

        avg_doc_len = sum(len(d["token_list"]) for d in entries) / len(entries)
        k1 = 1.5
        b = 0.75

        doc_freq = {}
        for d in entries:
            for token in d["tokens"]:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        N = len(entries)
        scores = []

        for d in entries:
            score = 0.0
            doc_len = len(d["token_list"])
            for token in query_tokens:
                if token not in d["tokens"]:
                    continue
                df = doc_freq.get(token, 0)
                idf = max(0, ((N - df + 0.5) / (df + 0.5) + 1))
                tf = d["token_list"].count(token)
                score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
            if score > 0:
                scores.append((d["id"], score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    async def get_document(self, tenant_id: str, namespace: str, doc_id: str) -> Document | None:
        # Try Postgres first
        try:
            pool = await self._db.get_pool()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT id, content, namespace, metadata FROM rag_documents WHERE id = $1 AND tenant_id = $2 AND namespace = $3",
                    doc_id, tenant_id, namespace,
                )
                if row:
                    return Document(
                        id=row["id"],
                        content=row["content"],
                        namespace=row["namespace"],
                        metadata=json.loads(row["metadata"]) if row["metadata"] else {},
                    )
        except Exception as e:
            logger.debug("Postgres get_document failed, falling back to in-memory: %s", e)

        ns_key = self._ns_key(tenant_id, namespace)
        return self._store.get(ns_key, {}).get(doc_id)

    async def list_namespaces(self, tenant_id: str) -> list[str]:
        # Try Postgres first
        try:
            pool = await self._db.get_pool()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT DISTINCT namespace FROM rag_documents WHERE tenant_id = $1",
                    tenant_id,
                )
                if rows:
                    return [row["namespace"] for row in rows]
        except Exception as e:
            logger.debug("Postgres list_namespaces failed, falling back to in-memory: %s", e)

        return [
            k.split(":", 1)[1]
            for k in self._store
            if k.startswith(f"{tenant_id}:")
        ]

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
