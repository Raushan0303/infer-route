import hashlib
import logging
import json
import math
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from itertools import chain

from app.core.config import settings
from app.core.database import POOL_ACQUIRE_TIMEOUT_S, Database, UndefinedColumnError, UndefinedTableError, db
from app.observability.metrics import rag_documents_forgotten_total
from app.rag.degraded import note_degraded_search

logger = logging.getLogger("inferroute")


@dataclass
class Document:
    id: str
    content: str
    embedding: list[float] = field(default_factory=list)
    namespace: str = ""
    metadata: dict = field(default_factory=dict)
    # The model `embedding` was made with: the store's, set when it is stored.
    embedding_model: str | None = None
    persisted: bool = True  # False: Postgres did not take it, so only this process's memory has it


@dataclass(frozen=True)
class UpsertResult:
    count: int
    # False: Postgres could not be reached, or refused the batch (a write
    # failed, and the whole batch was rolled back), so the documents live in
    # this process's memory only: gone at the next restart, and never seen by
    # the gateway's other instances.
    persisted: bool


class OtherEmbeddingModels(RuntimeError):
    """rag_documents holds vectors of a model other than the configured one, and the start is refused (X-RAG-EMBED-MODEL)."""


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
# The same, with the model the vector was made with ($7), once the table has
# the column (migration 5). Until then a row stores none, and takes the
# column's default, the model configured when it is added, which is the one
# that made it.
_UPDATE_DOCUMENT_WITH_MODEL = """UPDATE rag_documents SET content = $4, embedding = $5::vector, metadata = $6,
    embedding_model = $7 WHERE id = $1 AND tenant_id = $2 AND namespace = $3"""
_INSERT_DOCUMENT_WITH_MODEL = """INSERT INTO rag_documents (id, tenant_id, namespace, content, embedding, metadata,
    embedding_model) VALUES ($1, $2, $3, $4, $5::vector, $6, $7)
    ON CONFLICT DO NOTHING"""
_HAS_MODEL_COLUMN = """SELECT EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass('rag_documents')
    AND attname = 'embedding_model' AND NOT attisdropped)"""
# Each tenant's newest documents, as many as memory keeps (the keyword index's start, warm()),
# newest first across tenants: a process-wide budget then fills with what was written last.
_NEWEST_DOCUMENTS = """SELECT tenant_id, namespace, id, content, metadata FROM (
    SELECT tenant_id, namespace, id, content, metadata, created_at,
           row_number() OVER (PARTITION BY tenant_id ORDER BY created_at DESC, id) AS newest
    FROM rag_documents) d
    WHERE newest <= $1 ORDER BY created_at DESC, id"""
# Rows read from Postgres per round trip while warm() loads: only a batch is held besides what it keeps.
_WARM_BATCH_ROWS = 200


# Which of these documents Postgres holds just as they are here (recheck_unpersisted).
_STORED_AS_GIVEN = """SELECT id FROM rag_documents JOIN unnest($3::text[], $4::text[]) AS held(held_id, digest)
    ON id = held_id WHERE tenant_id = $1 AND namespace = $2 AND md5(content) = digest"""
# How often a namespace with such documents is asked about: every search would hash them all again.
_RECHECK_EVERY_S = 30.0


def _md5(text: str) -> str:
    """As Postgres's md5() gives it. Text it could never hold (half a surrogate pair) matches nothing there."""
    return hashlib.md5(text.encode("utf-8", "surrogatepass"), usedforsecurity=False).hexdigest()


def _vector(embedding: list[float]) -> str | None:
    return f"[{','.join(str(x) for x in embedding)}]" if embedding else None


async def _write_document(conn, tenant_id: str, namespace: str, doc: Document, *, model_column: bool = False) -> bool:
    """Insert `doc`, or replace this tenant's and namespace's document with its id.

    False when the id is held by another tenant or namespace under the old
    id-only key. Runs inside the batch's transaction. ON CONFLICT DO NOTHING
    with no target checks every unique index the table has, the new key's
    too while its build runs, so a duplicate inserts nothing under either
    key. Of two upserts of one new document at the same instant, the later
    inserts nothing and then replaces what the earlier one wrote
    (tests/rag/test_store_postgres.py has the race on a real Postgres).
    """
    args: tuple = (doc.id, tenant_id, namespace, doc.content, _vector(doc.embedding), json.dumps(doc.metadata))
    update, insert = _UPDATE_DOCUMENT, _INSERT_DOCUMENT
    if model_column:
        args, update, insert = (*args, doc.embedding_model), _UPDATE_DOCUMENT_WITH_MODEL, _INSERT_DOCUMENT_WITH_MODEL
    if await conn.execute(update, *args) != "UPDATE 0":
        return True
    if await conn.execute(insert, *args) != "INSERT 0 0":
        return True
    # A row with a key this one conflicts with is there: this very document, if
    # a concurrent upsert of it just went in (the UPDATE now finds it), or else
    # another tenant's or namespace's, under the old key.
    return await conn.execute(update, *args) != "UPDATE 0"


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


# Measured with tracemalloc: what a remembered document holds besides the
# objects _memory_cost sizes one by one (its Document, its keyword-index
# entry dict, and its slots in the namespace maps and the eviction order)
# came to about 550 bytes; rounded up.
_MEMORY_BYTES_PER_DOCUMENT = 640


# How much of a query the keyword search reads: of a longer one (a chat's message may be 28 MiB) half from its beginning
# and half from its end, as the classifier does. 25 MiB of different words held the event loop for 0.9 s.
SEARCHED_CHARS = 64 * 1024


def _keyword_entry(doc: Document) -> dict:
    """The document's entry in the keyword (BM25) index: how often it holds each word, and how many words it is.

    Counted once, here: counting at query time read every document again for
    each word of the query, 21 s of the event loop for 200 documents (SEC-R1).
    """
    tokens = doc.content.lower().split()
    return {"id": doc.id, "counts": Counter(tokens), "length": len(tokens), "content": doc.content}


@dataclass
class _Room:
    """What a tenant's memory caps leave for warm() to fill."""

    documents: int
    bytes: int


def _memory_cost(doc: Document, keyword_entry: dict) -> int:
    """The bytes of this process's memory `doc` and its keyword-index entry hold, sized object by object.

    Everything a caller chooses the size of is counted: the id, the text,
    each token's own string, the embedding and the metadata. An estimate
    from the text's length alone left out the id and the metadata (40
    documents of 5-byte text with 1 MiB of metadata each held 10x the cap),
    and came out 3x low for text of many short distinct words, each its own
    string in the keyword index.
    """
    counts = keyword_entry["counts"]
    return (_MEMORY_BYTES_PER_DOCUMENT
            + sys.getsizeof(doc.id) + sys.getsizeof(doc.content)
            + sys.getsizeof(counts) + sum(map(sys.getsizeof, counts))
            + sys.getsizeof(doc.embedding) + sum(map(sys.getsizeof, doc.embedding))
            + _parsed_json_size(doc.metadata))


def _parsed_json_size(value: object) -> int:
    """The bytes a parsed JSON value holds: its containers and everything in them.

    A loop, not recursion, so deeply nested metadata cannot hit the
    recursion limit; each object is counted once.
    """
    total, seen, pending = 0, set(), [value]
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return total


class VectorStore:
    """A tenant's documents, by namespace and id: the same key in memory and in Postgres.

    Document ids are the client's own, so two tenants (or two namespaces)
    may each hold a "faq-1"; neither may read or replace the other's
    (app/core/database.py RAG_KEY_COLUMNS).

    Memory holds at most `max_documents` documents and about `max_bytes` per
    tenant; past either, the tenant's oldest leave memory (Postgres keeps
    them). Uncapped, one tenant's upserts grew the process until it was
    killed, taking every tenant down with it. Per tenant, so no tenant's
    upserts push another's documents out.
    """

    def __init__(self, database: Database | None = None, *, max_documents: int | None = None,
                 max_bytes: int | None = None, embedding_model: str | None = None):
        # "tenant:namespace" -> document id -> the document, and its BM25 entry.
        self._store: dict[str, dict[str, Document]] = {}
        self._bm25_index: dict[str, dict[str, dict]] = {}
        self._db = database or db
        # Per tenant, oldest first: ("tenant:namespace", document id) -> its memory cost.
        self._remembered: dict[str, OrderedDict[tuple[str, str], int]] = {}
        self._remembered_bytes: dict[str, int] = {}
        self._max_documents = max_documents or settings.rag_memory_max_documents_per_tenant
        self._max_bytes = max_bytes or settings.rag_memory_max_bytes_per_tenant
        # Dense search compares a query only with vectors of this model: another
        # model's, even of the same size, cannot be compared with it.
        self._embedding_model = embedding_model or settings.rag_embedding_model
        self._loading = False  # warm() has started and not finished: the keyword index is missing documents
        self._rechecked_at: dict[str, float] = {}  # "tenant:namespace" -> when recheck_unpersisted last asked
        self._model_column = False  # whether rag_documents has embedding_model yet (_has_model_column)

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
            doc.embedding_model = self._embedding_model if doc.embedding else None
        persisted = await self._persist(tenant_id, namespace, documents)
        for doc in documents:
            doc.persisted = persisted
        self._remember(tenant_id, namespace, documents)
        logger.info("Upserted %d documents into namespace '%s'", len(documents), self._ns_key(tenant_id, namespace))
        return UpsertResult(count=len(documents), persisted=persisted)

    async def warm(self, max_bytes: int | None = None) -> int:
        """Fill this process's memory, and so its keyword index, from rag_documents: how many documents it loaded.

        Keyword search reads memory only, which an upsert filled and a
        restart emptied: after a deploy it found none of the documents
        Postgres held (OP-04). The newest documents come in first, whoever
        wrote them, without their vectors (dense search asks Postgres), each
        tenant's up to its caps, and all of them together up to `max_bytes`
        (INFERROUTE_RAG_WARM_MAX_BYTES; 0 loads none). Without that budget
        every start filled memory for every tenant at once, tenants x 64 MiB:
        enough tenants and each start ran out of memory. They are read in
        batches, so only one batch is held besides what is kept. A document
        already in memory is newer (an upsert since the start) and is kept.
        Raises when Postgres cannot be asked, so the caller tries again; 0
        when it has no RAG table.
        """
        budget = settings.rag_warm_max_bytes if max_bytes is None else max_bytes
        if budget <= 0:
            return 0
        self._loading = True  # until it succeeds: a failure is tried again, and the index stays short till then
        pool = await self._db.get_pool()
        picked: dict[str, list[tuple[str, Document, dict, int]]] = {}  # tenant -> its documents, newest first
        rooms: dict[str, _Room] = {}
        total = 0
        try:
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn, conn.transaction(readonly=True):
                async for row in conn.cursor(_NEWEST_DOCUMENTS, self._max_documents, prefetch=_WARM_BATCH_ROWS):
                    tenant_id, ns_key = row["tenant_id"], self._ns_key(row["tenant_id"], row["namespace"])
                    doc = Document(id=row["id"], content=row["content"], namespace=row["namespace"],
                                   metadata=json.loads(row["metadata"]) if row["metadata"] else {})
                    entry = _keyword_entry(doc)
                    cost = _memory_cost(doc, entry)
                    if total + cost > budget:
                        break
                    room = rooms.setdefault(tenant_id, self._room_of(tenant_id))
                    if room.documents < 1 or cost > room.bytes:
                        continue  # this tenant's caps leave no room for it
                    room.documents, room.bytes, total = room.documents - 1, room.bytes - cost, total + cost
                    picked.setdefault(tenant_id, []).append((ns_key, doc, entry, cost))
        except UndefinedTableError:
            self._loading = False
            return 0
        loaded = sum(self._remember_older(tenant_id, reversed(documents)) for tenant_id, documents in picked.items())
        self._loading = False
        return loaded

    def _room_of(self, tenant_id: str) -> _Room:
        return _Room(self._max_documents - len(self._remembered.get(tenant_id, ())),
                     self._max_bytes - self._remembered_bytes.get(tenant_id, 0))

    def _remember_older(self, tenant_id: str, documents) -> int:
        """Remember `documents` (oldest first) as older than every one the tenant has in memory: how many.

        They came from Postgres, so what an upsert put in memory since is
        newer: it is kept, and a cap pushes these out before it.
        """
        order = self._remembered.setdefault(tenant_id, OrderedDict())
        added = []
        for ns_key, doc, entry, cost in documents:
            if doc.id in self._store.get(ns_key, {}):
                continue
            self._store.setdefault(ns_key, {})[doc.id] = doc
            self._bm25_index.setdefault(ns_key, {})[doc.id] = entry
            added.append(((ns_key, doc.id), cost))
        for key, cost in reversed(added):  # the newest of them first, each put in front of the others
            order[key] = cost
            order.move_to_end(key, last=False)
            self._remembered_bytes[tenant_id] = self._remembered_bytes.get(tenant_id, 0) + cost
        self._forget_oldest_past_caps(tenant_id)
        return len(added)

    async def other_embedding_models(self) -> dict[str, int]:
        """The models other than this store's that rag_documents holds vectors of, with how many each.

        Empty when there are none, or no RAG table. Raises when Postgres cannot be asked.
        """
        pool = await self._db.get_pool()
        try:
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
                rows = await conn.fetch(
                    "SELECT embedding_model, count(*) AS documents FROM rag_documents "
                    "WHERE embedding IS NOT NULL AND embedding_model IS DISTINCT FROM $1 GROUP BY embedding_model",
                    self._embedding_model)
        except (UndefinedTableError, UndefinedColumnError):
            return {}  # no RAG table, or one the migrations have not reached: nothing to compare yet
        return {row["embedding_model"] or "(unknown)": row["documents"] for row in rows}

    async def _has_model_column(self, conn) -> bool:
        """Whether rag_documents has its embedding_model column yet: asked until it has (a catalog lookup), then never again.

        A migration a busy table held off, or a start before the migrations
        reached the table, leaves it out for a while; the store works without
        it meanwhile, as the release before did.
        """
        if not self._model_column:
            self._model_column = bool(await conn.fetchval(_HAS_MODEL_COLUMN))
        return self._model_column

    async def _persist(self, tenant_id: str, namespace: str, documents: list[Document]) -> bool:
        """Write the batch to Postgres in one transaction. False when Postgres was not reached or refused it.

        One transaction, so a write cancelled part way (its request's deadline,
        app/gateway/write_deadline.py) never sends its COMMIT and leaves nothing.
        A cancellation is not caught here: it is no Postgres failure, and the
        batch must not then be kept in memory either.
        """
        try:
            pool = await self._db.get_pool()
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn, conn.transaction():
                model_column = await self._has_model_column(conn)
                for doc in _in_id_order(documents):
                    if not await _write_document(conn, tenant_id, namespace, doc, model_column=model_column):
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
            keyword_entry = bm25_index[doc.id] = _keyword_entry(doc)
            self._count_in(tenant_id, ns_key, doc.id, _memory_cost(doc, keyword_entry))
        self._forget_oldest_past_caps(tenant_id)

    def _count_in(self, tenant_id: str, ns_key: str, doc_id: str, cost: int) -> None:
        """Record the document as the tenant's newest remembered one (an upsert of its id replaces the old count)."""
        order = self._remembered.setdefault(tenant_id, OrderedDict())
        replaced = order.pop((ns_key, doc_id), 0)
        order[(ns_key, doc_id)] = cost
        self._remembered_bytes[tenant_id] = self._remembered_bytes.get(tenant_id, 0) - replaced + cost

    def _forget_oldest_past_caps(self, tenant_id: str) -> None:
        order = self._remembered.get(tenant_id)
        forgotten = 0
        while order and (len(order) > self._max_documents or self._remembered_bytes[tenant_id] > self._max_bytes):
            (ns_key, doc_id), cost = order.popitem(last=False)
            self._remembered_bytes[tenant_id] -= cost
            self._forget(ns_key, doc_id)
            forgotten += 1
        if forgotten:
            rag_documents_forgotten_total.labels(tenant_id=tenant_id).inc(forgotten)
            logger.warning("RAG memory cap: %d of tenant %s's oldest documents left this process's memory "
                           "(Postgres keeps those it has)", forgotten, tenant_id)

    def forget_tenant(self, tenant_id: str) -> int:
        """Drop every document `tenant_id` has in this process's memory (a deleted tenant): how many went."""
        prefix = self._ns_key(tenant_id, "")
        namespaces = [ns_key for ns_key in self._store if ns_key.startswith(prefix)]
        forgotten = sum(len(self._store[ns_key]) for ns_key in namespaces)
        for ns_key in set(namespaces) | {k for k in self._bm25_index if k.startswith(prefix)}:
            self._store.pop(ns_key, None)
            self._bm25_index.pop(ns_key, None)
        self._remembered.pop(tenant_id, None)
        self._remembered_bytes.pop(tenant_id, None)
        self._rechecked_at = {k: at for k, at in self._rechecked_at.items() if not k.startswith(prefix)}
        return forgotten

    def _forget(self, ns_key: str, doc_id: str) -> None:
        for documents in (self._store, self._bm25_index):
            namespace = documents.get(ns_key, {})
            namespace.pop(doc_id, None)
            if not namespace:
                documents.pop(ns_key, None)
                self._rechecked_at.pop(ns_key, None)

    def holds_unpersisted(self, tenant_id: str, namespace: str) -> bool:
        """Whether this process has a document of the namespace that no other instance can find."""
        held = self._store.get(self._ns_key(tenant_id, namespace), {})
        return any(not doc.persisted for doc in held.values())

    async def recheck_unpersisted(self, tenant_id: str, namespace: str) -> None:
        """Ask Postgres, now and then, whether it has the namespace's unpersisted documents after all (CACHE-SK11).

        The client's retry of such an upsert may reach another instance, which
        stores it. This one would keep its cache apart until it restarted.
        A document with another text there stays marked: a search here can
        still find the text only this process has.
        """
        ns_key = self._ns_key(tenant_id, namespace)
        unpersisted = [doc for doc in self._store.get(ns_key, {}).values() if not doc.persisted]
        now = time.monotonic()
        if not unpersisted or now - self._rechecked_at.get(ns_key, -math.inf) < _RECHECK_EVERY_S:
            return
        self._rechecked_at[ns_key] = now
        try:
            pool = await self._db.get_pool()
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
                rows = await conn.fetch(_STORED_AS_GIVEN, tenant_id, namespace,
                                        [doc.id for doc in unpersisted], [_md5(doc.content) for doc in unpersisted])
        except Exception as e:
            logger.debug("Could not ask Postgres about unpersisted RAG documents: %s", e)
            return
        stored = {row["id"] for row in rows}
        for doc in unpersisted:  # the ones asked about: an upsert meanwhile put its own in their place
            doc.persisted = doc.id in stored
        if len(stored) == len(unpersisted):
            self._rechecked_at.pop(ns_key, None)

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
                # Only vectors of this store's model: another's cannot be compared with
                # the query's. Without the column every row is of the model configured
                # when it comes (its default).
                of_this_model, model = ("AND embedding_model = $5", [self._embedding_model]) \
                    if await self._has_model_column(conn) else ("", [])
                rows = await conn.fetch(
                    f"""SELECT id, 1 - (embedding <=> $1::vector) as similarity
                    FROM rag_documents
                    WHERE tenant_id = $2 AND namespace = $3 AND embedding IS NOT NULL {of_this_model}
                    ORDER BY embedding <=> $1::vector
                    LIMIT $4""",
                    embedding_str, tenant_id, namespace, top_k or settings.rag_top_k, *model,
                )
                if rows:
                    return [(row["id"], float(row["similarity"])) for row in rows]
        except UndefinedTableError:
            pass  # Postgres answered: it has no RAG table, so what memory has is all there is
        except Exception as e:
            note_degraded_search()
            logger.debug("pgvector query failed, falling back to in-memory: %s", e)

        # Fallback to in-memory
        ns_key = self._ns_key(tenant_id, namespace)
        if ns_key not in self._store:
            return []

        top_k = top_k or settings.rag_top_k
        scores = []

        for doc_id, doc in self._store[ns_key].items():
            if not doc.embedding or doc.embedding_model != self._embedding_model:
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
        if self._loading:
            note_degraded_search()
        ns_key = self._ns_key(tenant_id, namespace)
        if ns_key not in self._bm25_index:
            return []

        top_k = top_k or settings.rag_top_k
        if len(query) > SEARCHED_CHARS:
            query = f"{query[:SEARCHED_CHARS // 2]} {query[-SEARCHED_CHARS // 2:]}"
        query_tokens = set(query.lower().split())

        entries = list(self._bm25_index[ns_key].values())
        if not entries:
            return []

        avg_doc_len = sum(d["length"] for d in entries) / len(entries)
        k1 = 1.5
        b = 0.75

        # The query's words each document holds. A set operation walks the smaller side, in C.
        matches = [d["counts"].keys() & query_tokens for d in entries]
        doc_freq = Counter(chain.from_iterable(matches))
        N = len(entries)
        idf = {token: max(0, ((N - df + 0.5) / (df + 0.5) + 1)) for token, df in doc_freq.items()}
        scores = []

        for d, matched in zip(entries, matches):
            score = 0.0
            length_norm = k1 * (1 - b + b * d["length"] / avg_doc_len) if matched else 0.0
            for token in matched:
                tf = d["counts"][token]
                score += idf[token] * (tf * (k1 + 1)) / (tf + length_norm)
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
        except UndefinedTableError:
            pass
        except Exception as e:
            note_degraded_search()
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
