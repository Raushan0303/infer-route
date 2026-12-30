import asyncio
import hashlib
import logging
import json
import math
import sys
import time
from array import array
from collections import Counter, OrderedDict
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, TypeGuard
from weakref import WeakValueDictionary

from app.core.config import settings
from app.core import tenant_storage
from app.core.connection_share import PoolBusy, tenant_connection
from app.core.database import POOL_ACQUIRE_TIMEOUT_S, Database, DataError, UndefinedColumnError, UndefinedTableError, db
from app.core.tenant_storage import DataRefused, StorageFull, Store, Write, WrittenTooMuch
from app.observability.metrics import rag_documents_forgotten_total
from app.rag.counted import count_held
from app.rag.degraded import note_degraded_search

logger = logging.getLogger("inferroute")


@dataclass
class Document:
    id: str
    content: str
    embedding: Sequence[float] = field(default_factory=list)
    namespace: str = ""
    # A dict as a caller gave it, or the JSON as Postgres wrote it. Nothing between Postgres and the caller has to look
    # into that, and parsed it can take 24 times its size.
    metadata: dict | str = field(default_factory=dict)
    # The model `embedding` was made with: the store's, set when it is stored.
    embedding_model: str | None = None
    persisted: bool = True  # False: Postgres did not take it, so only this process's memory has it
    taken_at: float = 0.0  # when its upsert came, by time.monotonic(): whether a deletion came after it


@dataclass(frozen=True)
class UpsertResult:
    count: int  # how many of the documents are held: with persisted False, those memory had room for
    # False: Postgres could not be reached, or a write failed in it and the
    # whole batch was rolled back, so the documents live in
    # this process's memory only: gone at the next restart, or when memory is
    # full, and never seen by the gateway's other instances.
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
# Many documents a statement: with one or two of its own for each of 2,048
# documents, an upsert held its connection for seconds (SEC-S1).
# {column} and {value} are the model the vectors were made with ($7), once the
# table has the column (migration 5). Until then a row stores no model, and
# takes the column's default, the model configured when it is added, which is
# the one that made it.
# COLLATE "C" is the order Python sorts the ids in (_in_id_order), whatever the database's own is.
_GIVEN = """unnest($3::text[], $4::text[], $5::text[], $6::text[]) AS given(id, content, embedding, metadata)"""
_INSERT_DOCUMENTS = f"""INSERT INTO rag_documents (id, tenant_id, namespace, content, embedding, metadata{{column}})
    SELECT given.id, $1, $2, given.content, given.embedding::vector, given.metadata::jsonb{{value}} FROM {_GIVEN}
    ORDER BY given.id COLLATE "C" ON CONFLICT DO NOTHING RETURNING id"""
_LOCK_DOCUMENTS = """SELECT id FROM rag_documents WHERE tenant_id = $1 AND namespace = $2 AND id = ANY($3::text[])
    ORDER BY id COLLATE "C" FOR UPDATE"""
_UPDATE_DOCUMENTS = f"""UPDATE rag_documents d SET content = given.content, embedding = given.embedding::vector,
    metadata = given.metadata::jsonb{{change}} FROM {_GIVEN}
    WHERE d.tenant_id = $1 AND d.namespace = $2 AND d.id = given.id"""
# How many documents a statement writes: a hundred with vectors are 2 MB of text, made on the event loop.
_DOCUMENTS_PER_STATEMENT = 100
# The event loop is let go this often while documents are made ready for Postgres or indexed: a full batch is 0.3 s
# of work for each, in which no other tenant's call moves.
_STEP_S = 0.005
_HAS_COLUMN = """SELECT EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass($1)
    AND attname = $2 AND NOT attisdropped)"""

# What a document takes of the disk. Its row, and its names, which are in the row and in both indexes, whose pages
# are part empty. Its vector: 6 KB, in a page of its own. A text or metadata over 2 KB is kept in pieces of that
# size, each with a head and an index entry, and the last leaves room that others seldom fill.
# tests/rag/test_storage_limit_postgres.py holds these to what a real table grows by.
_ROW_BYTES = 480
_NAMES_KEPT = 4
_VECTOR_BYTES = 8400
_PIECE_BYTES = 2000
_LAST_PIECE_BYTES = 1000
_PIECES = 1.07


def _held_sql(size: str) -> str:
    return f"{_PIECES} * ({size} + CASE WHEN {size} > {_PIECE_BYTES} THEN {_LAST_PIECE_BYTES} ELSE 0 END)"


# What a row counts for. Always worked out from the row, and never kept with it: the release before this one may replace
# it. No long value is fetched for it. As _stored_bytes says before the row is there, less what Postgres packs of its
# metadata (whose size has a byte for the length).
_DOCUMENT_BYTES = f"""({_ROW_BYTES} + {_NAMES_KEPT} * (octet_length(id) + octet_length(tenant_id)
    + octet_length(namespace)) + CASE WHEN embedding IS NULL THEN 0 ELSE {_VECTOR_BYTES} END
    + ceil({_held_sql("octet_length(content)")} + {_held_sql("COALESCE(pg_column_size(metadata) - 1, 0)")}))"""
RAG_STORE = Store("rag", "RAG documents",
                  "Delete documents it no longer needs (POST /v1/rag/delete), or ask the operator for a larger plan",
                  f"SELECT COALESCE(sum({_DOCUMENT_BYTES}), 0) FROM rag_documents WHERE tenant_id = $1")
_BYTES_OF_THESE = f"""SELECT COALESCE(sum({_DOCUMENT_BYTES}), 0) FROM rag_documents
    WHERE tenant_id = $1 AND namespace = $2 AND id = ANY($3::text[])"""
# $3 NULL: every document of the namespace. Only their number and bytes come back, and how many of $4 were there: the
# ids of a tenant's 200,000 tiny documents took 60 MiB, and 1 GiB has room for ten times as many.
_DELETE_DOCUMENTS = f"""WITH gone AS (DELETE FROM rag_documents WHERE tenant_id = $1 AND namespace = $2
    AND ($3::text[] IS NULL OR id = ANY($3::text[])) RETURNING {_DOCUMENT_BYTES} AS bytes)
    SELECT count(*) AS documents, COALESCE(sum(bytes), 0) AS bytes, (SELECT count(*) FROM rag_documents
        WHERE tenant_id = $1 AND namespace = $2 AND id = ANY($4::text[])) AS of_these FROM gone"""
# Documents are read from Postgres so many rows and so many bytes at a time: only a batch is held besides what is kept.
# By rows alone, one of 200 was 340 MiB: Postgres writes 1e308 out as 309 digits, so 40 KB of metadata came as 1.7 MB.
# A row larger than that comes by itself.
_BATCH_ROWS = 200
_BATCH_BYTES = 3 * 1024 * 1024
_SHORT_ROW_BYTES = _BATCH_BYTES // _BATCH_ROWS  # so that a batch of rows can be asked for before their sizes are known


def _sized(rows: str, short: str) -> str:
    """The documents that `rows` selects, in its order, with the `size` of each in bytes as Postgres writes it out. One
    no longer than `short` has its text and metadata with it, a longer one NULL in their place (_whole reads those).

    OFFSET 0 has Postgres write out each metadata once, and only those that `rows` leaves.
    """
    return f"""SELECT tenant_id, namespace, id, size, CASE WHEN size <= {short} THEN content END AS content,
        CASE WHEN size <= {short} THEN metadata END AS metadata
    FROM (SELECT *, octet_length(content) + COALESCE(octet_length(metadata), 0) AS size
          FROM (SELECT tenant_id, namespace, id, content, metadata::text AS metadata FROM ({rows}) d OFFSET 0) d) d"""


_THESE_DOCUMENTS = _sized("""SELECT tenant_id, namespace, id, content, metadata FROM rag_documents
    WHERE tenant_id = $1 AND namespace = $2 AND id = ANY($3::text[])""", "$4")
_LONG_DOCUMENTS = """SELECT tenant_id, namespace, id, content, metadata::text AS metadata FROM rag_documents
    JOIN unnest($1::text[], $2::text[], $3::text[]) AS long(of_tenant, in_namespace, long_id)
    ON (tenant_id, namespace, id) = (of_tenant, in_namespace, long_id)"""
# Each tenant's newest documents, as many as memory keeps (the keyword index's start, warm()),
# newest first across tenants: a process-wide budget then fills with what was written last.
_NEWEST_DOCUMENTS = _sized("""SELECT tenant_id, namespace, id, content, metadata FROM (
    SELECT tenant_id, namespace, id, content, metadata, created_at,
           row_number() OVER (PARTITION BY tenant_id ORDER BY created_at DESC, id) AS newest
    FROM rag_documents) d
    WHERE newest <= $2 ORDER BY created_at DESC, id""", "$1")
_NEWEST_OF_TENANT = _sized("""SELECT tenant_id, namespace, id, content, metadata FROM rag_documents
    WHERE tenant_id = $3 ORDER BY created_at DESC, id LIMIT $2""", "$1")


# Which of these documents Postgres holds just as they are here (recheck_unpersisted).
_STORED_AS_GIVEN = """SELECT id FROM rag_documents JOIN unnest($3::text[], $4::text[]) AS held(held_id, digest)
    ON id = held_id WHERE tenant_id = $1 AND namespace = $2 AND md5(content) = digest"""
# How often a namespace with such documents is asked about: every search would hash them all again.
_RECHECK_EVERY_S = 30.0


def _is_the_callers(error: Exception) -> TypeGuard[DataError]:
    """Whether Postgres refused what the documents hold. A plain 22000 is pgvector's, of a vector that has another
    size than the column: the embeddings model's fault, and no caller can mend it."""
    return isinstance(error, DataError) and error.sqlstate != "22000"


def _md5(text: str) -> str:
    """As Postgres's md5() gives it. Text it could never hold (half a surrogate pair) matches nothing there."""
    return hashlib.md5(text.encode("utf-8", "surrogatepass"), usedforsecurity=False).hexdigest()


def _vector(embedding: Sequence[float]) -> str | None:
    return f"[{','.join(str(x) for x in embedding)}]" if embedding else None


def _utf8(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))


def _jsonb_bytes(value: object) -> int:
    """About what Postgres makes of a parsed JSON value, before it packs any: a small number takes more than its digits."""
    total, pending = 0, [value]
    while pending:
        item = pending.pop()
        total += 4  # its place in the container
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, str):
            total += _utf8(item)
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            total += 8 + len(repr(item)) // 2
    return total


def _stored_bytes(tenant_id: str, namespace: str, doc: Document, *, with_vector: bool) -> int:
    """What `doc` counts for in its tenant's storage: what Postgres takes for it, or more where it packs the text."""
    names = _utf8(doc.id) + _utf8(tenant_id) + _utf8(namespace)
    held = sum(size + (_LAST_PIECE_BYTES if size > _PIECE_BYTES else 0)
               for size in (_utf8(doc.content), _jsonb_bytes(doc.metadata)))
    return _ROW_BYTES + _NAMES_KEPT * names + (_VECTOR_BYTES if with_vector else 0) + math.ceil(_PIECES * held)


class _Pauses:
    """Lets the event loop go when a long piece of work on it has gone on for _STEP_S."""

    def __init__(self) -> None:
        self._since = time.monotonic()

    async def point(self) -> None:
        if time.monotonic() - self._since >= _STEP_S:
            await asyncio.sleep(0)
            self._since = time.monotonic()


@dataclass(frozen=True)
class _Row:
    """A document of rag_documents, whole."""

    tenant_id: str
    namespace: str
    id: str
    content: str
    metadata: str  # JSON


def _row(row: Any) -> _Row:
    return _Row(row["tenant_id"], row["namespace"], row["id"], row["content"], row["metadata"] or "{}")


async def _whole(conn: Any, sized: AsyncIterable[Any]) -> AsyncGenerator[_Row, None]:
    """The documents of a _sized() statement's rows, in their order, no more than _BATCH_BYTES of them held at a time
    (or one that is larger). One deleted since its row was read is passed over."""
    batch: list[Any] = []
    size = 0
    async for row in sized:
        if batch and size + row["size"] > _BATCH_BYTES:
            for whole in await _with_long_ones(conn, batch):
                yield _row(whole)
            batch, size = [], 0
        batch.append(row)
        size += row["size"]
    for whole in await _with_long_ones(conn, batch):
        yield _row(whole)


async def _each(rows: list[Any]) -> AsyncGenerator[Any, None]:
    for row in rows:
        yield row


async def _with_long_ones(conn: Any, batch: list[Any]) -> list[Any]:
    """The batch's rows: those that came without their text are read now, all in one statement."""
    long = [row for row in batch if row["content"] is None]
    if not long:
        return batch
    keys = [[row[name] for row in long] for name in ("tenant_id", "namespace", "id")]
    read = {(row["tenant_id"], row["namespace"], row["id"]): row for row in await conn.fetch(_LONG_DOCUMENTS, *keys)}
    whole = (row if row["content"] is not None else read.get((row["tenant_id"], row["namespace"], row["id"]))
             for row in batch)
    return [row for row in whole if row is not None]


async def _write_documents(conn, tenant_id: str, namespace: str, documents: list[Document], *,
                           model: str | None = None,
                           sending: Callable[[list[Document], int], None] = lambda part, times: None) -> str | None:
    """Insert `documents` (_in_id_order), or replace those the tenant's namespace holds with their ids.

    Returns the first id that is held by another tenant or namespace under
    the old id-only key, or None when all are written. `model`: the one the
    vectors were made with, when the table has a column for it. `sending` hears
    of each part before it goes out, once (1): from then on its rows may be on
    the disk. And of those an INSERT turned out to have left alone (-1).
    Runs inside the batch's transaction, in two passes over the whole batch:

    1. What is new goes in. ON CONFLICT DO NOTHING with no target checks every
       unique index the table has, the new key's too while its build runs, so
       a duplicate inserts nothing under either key. A row another upsert has
       inserted and not committed is waited for.
    2. What was there (or has just been written by that other upsert) is
       locked, then replaced.

    Each pass goes in id order, and nobody in the second pass waits for a row
    of somebody in the first, whose rows it would have met in its own first
    pass. So two batches with the same ids never wait for each other: a
    deadlock, which Postgres ends by refusing one of them.
    tests/rag/test_store_postgres.py has the races on a real Postgres.
    """
    pauses = _Pauses()
    insert, update, models = _INSERT_DOCUMENTS.format(column="", value=""), _UPDATE_DOCUMENTS.format(change=""), []
    if model is not None:
        insert, models = _INSERT_DOCUMENTS.format(column=", embedding_model", value=", $7"), [model]
        update = _UPDATE_DOCUMENTS.format(change=", embedding_model = $7")
    there = []
    for start in range(0, len(documents), _DOCUMENTS_PER_STATEMENT):
        part = documents[start:start + _DOCUMENTS_PER_STATEMENT]
        columns = await _columns(part, pauses)
        sending(part, 1)
        inserted = {row["id"] for row in await conn.fetch(insert, tenant_id, namespace, *columns, *models)}
        left_alone = [doc for doc in part if doc.id not in inserted]
        sending(left_alone, -1)
        there += left_alone
    for start in range(0, len(there), _DOCUMENTS_PER_STATEMENT):
        part = there[start:start + _DOCUMENTS_PER_STATEMENT]
        own = {row["id"] for row in await conn.fetch(_LOCK_DOCUMENTS, tenant_id, namespace, [doc.id for doc in part])}
        taken = next((doc.id for doc in part if doc.id not in own), None)
        if taken is not None:
            return taken
        columns = await _columns(part, pauses)
        sending(part, 1)
        await conn.execute(update, tenant_id, namespace, *columns, *models)
    return None


async def _columns(documents: list[Document], pauses: _Pauses) -> tuple[list, list, list, list]:
    """The documents' ids, texts, vectors and metadata, as the statements' unnest() takes them."""
    vectors = []
    for doc in documents:
        vectors.append(_vector(doc.embedding))
        await pauses.point()
    return ([doc.id for doc in documents], [doc.content for doc in documents], vectors,
            [json.dumps(doc.metadata) for doc in documents])


def _in_id_order(documents: list[Document]) -> list[Document]:
    """The batch as one transaction writes it: one document per id, the last one given, in id order.

    Each write locks its row, or waits on a row another upsert has written
    and not committed yet, until the whole batch commits. Written in the
    order the client gave, two batches holding the same ids in opposite
    orders could each hold a row the other waits for. In one shared order,
    the later batch waits for the earlier one to commit, then goes on
    (_write_documents). A repeated id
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


_FEW_NOTES_BYTES = 64 * 1024
_WORDS_AT_A_TIME = 50_000  # counted in one step: some ms


class _KeywordSearch:
    """One keyword search's notes: what BM25 needs of each document of its namespace, and not the document.

    A search that has to load its tenant's documents takes its notes as they
    come by, since others' searches may push them out of memory before the
    last has come. Eight tenants of 64 MiB that searched at once each found
    what the others had left of theirs, and none was told that it was a part.
    """

    def __init__(self, ns_key: str, query: str):
        if len(query) > SEARCHED_CHARS:
            query = f"{query[:SEARCHED_CHARS // 2]} {query[-SEARCHED_CHARS // 2:]}"
        self._ns_key = ns_key
        self._words = {word: number for number, word in enumerate(set(query.lower().split()))}
        self._noted: set[str] = set()
        self.found: list[tuple[str, int, int]] = []  # each one's id, its length, and how many of the words it has
        # Those words of all of them in turn: each one's number, and how often it is there. As dicts by word, those of a
        # question of 10,900 words and 110 documents that have them all were 23 MiB, and 30 such searches 700.
        self.words = array("I")
        self.times = array("I")
        self._counted = 0

    def note(self, ns_key: str, entry: dict) -> None:
        """Take down a document's _keyword_entry, once, if it is of the namespace searched."""
        if ns_key == self._ns_key and entry["id"] not in self._noted:
            self._noted.add(entry["id"])
            counts = entry["counts"]
            words = counts.keys() & self._words.keys()  # walks the smaller side, in C
            self.found.append((entry["id"], entry["length"], len(words)))
            self.words.extend(map(self._words.__getitem__, words))
            self.times.extend(map(counts.__getitem__, words))

    def count(self) -> None:
        """Count the notes as held by the call, or raise its 429 or 503. A usual search's are too few to count."""
        held = 2 * self.words.itemsize * len(self.words)
        if held > self._counted + _FEW_NOTES_BYTES:
            count_held(held - self._counted)
            self._counted = held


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
            + sys.getsizeof(doc.embedding)  # an array: its numbers are in it (_as_remembered)
            + _parsed_json_size(doc.metadata))


def _as_remembered(doc: Document) -> None:
    """Leave `doc` the vector memory keeps of it: none once Postgres has it, else 4 bytes a number.

    Dense search asks Postgres. Kept as Python floats, the vectors were 49 KiB
    a document, and 16 tenants' ordinary documents took 2 GiB. While Postgres
    is away, what it has stored is found by its words, as after a restart.
    """
    doc.embedding = array("f", () if doc.persisted else doc.embedding)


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
    killed, taking every tenant down with it. And it holds about
    `max_total_bytes` of all tenants' together: past it, the oldest documents
    of the tenants that have gone longest without a search or an upsert
    leave. Such a tenant's next keyword search loads them back from Postgres,
    so it finds the same as before, a little later (_fill).
    """

    def __init__(self, database: Database | None = None, *, max_documents: int | None = None,
                 max_bytes: int | None = None, max_total_bytes: int | None = None,
                 embedding_model: str | None = None):
        # "tenant:namespace" -> document id -> the document, and its BM25 entry.
        self._store: dict[str, dict[str, Document]] = {}
        self._bm25_index: dict[str, dict[str, dict]] = {}
        self._db = database or db
        # Per tenant, the one that used its documents longest ago first; and of each, its oldest document
        # first: ("tenant:namespace", document id) -> its memory cost.
        self._remembered: OrderedDict[str, OrderedDict[tuple[str, str], int]] = OrderedDict()
        self._remembered_bytes: Counter[str] = Counter()
        self._total_bytes = 0  # of all tenants
        self._max_total_bytes = max_total_bytes or settings.rag_memory_max_bytes
        self._max_documents = max_documents or settings.rag_memory_max_documents_per_tenant
        # Never more than a full memory is cut back to: a tenant alone in it would push out its own, and load them
        # again, at each search.
        self._max_bytes = min(max_bytes or settings.rag_memory_max_bytes_per_tenant, self._cut_back_to)
        # The tenants whose documents are all here, up to their own caps. The others' are loaded when they search.
        self._whole: set[str] = set()
        self._filling: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()  # tenants being loaded now
        self._loads: list[set[str]] = []  # of each load under way, the tenants whose rows it must not keep (_ask_again)
        # Dense search compares a query only with vectors of this model: another
        # model's, even of the same size, cannot be compared with it.
        self._embedding_model = embedding_model or settings.rag_embedding_model
        self._rechecked_at: dict[str, float] = {}  # "tenant:namespace" -> when recheck_unpersisted last asked
        self._later_columns: set[str] = set()  # those that later migrations add and rag_documents has (_has_column)

    @property
    def _cut_back_to(self) -> int:
        """What a full memory is cut back to: a tenth of it at a time, so that not every upsert has to look for room."""
        return self._max_total_bytes * 9 // 10

    def _ns_key(self, tenant_id: str, namespace: str) -> str:
        return f"{tenant_id}:{namespace}"

    async def upsert(
        self,
        tenant_id: str,
        namespace: str,
        documents: list[Document],
        *,
        max_stored_bytes: int | None = None,
    ) -> UpsertResult:
        """Store `documents` in this tenant's namespace, each replacing the one with its id there.

        Postgres first, all of the batch or none of it; then this process's
        memory, which BM25 search reads. Raises, storing nothing:
        DocumentIdTaken when the table's earlier key gives a document's id to
        another tenant or namespace, PoolBusy when Postgres had no
        connection to spare in time, DataRefused when Postgres cannot keep
        what a document holds, and StorageFull or WrittenTooMuch when
        the tenant is at its limit: `max_stored_bytes`, or the gateway's.
        """
        now = time.monotonic()
        for doc in documents:
            doc.taken_at = now
            doc.namespace = namespace
            doc.embedding_model = self._embedding_model if doc.embedding else None
        ns_key = self._ns_key(tenant_id, namespace)
        persisted = False
        try:
            persisted = await self._persist(tenant_id, namespace, documents, self._limit(max_stored_bytes))
            for doc in documents:
                doc.persisted = persisted
                _as_remembered(doc)
            await self._remember(tenant_id, namespace, documents)
        except asyncio.CancelledError:  # the request's deadline: it may fall between the COMMIT and memory's last document
            for doc_id in {doc.id for doc in documents}:
                remembered = self._store.get(ns_key, {}).get(doc_id)
                if remembered is not None and (persisted or remembered.persisted):  # else only this process has it
                    self._forget(tenant_id, ns_key, doc_id)
            self._ask_again(tenant_id)
            raise
        held = self._store.get(ns_key, {})
        count = len(documents) if persisted else sum(doc.id in held for doc in documents)
        logger.info("Upserted %d documents into namespace '%s'", count, ns_key)
        return UpsertResult(count=count, persisted=persisted)

    async def warm(self, max_bytes: int | None = None) -> int:
        """Fill this process's memory, and so its keyword index, from rag_documents: how many documents it loaded.

        Keyword search reads memory only, which an upsert filled and a
        restart emptied: after a deploy it found none of the documents
        Postgres held (OP-04). The newest documents come in first, whoever
        wrote them, without their vectors (dense search asks Postgres), each
        tenant's up to its caps, and all of them together up to `max_bytes`
        (INFERROUTE_RAG_WARM_MAX_BYTES; 0 loads none) and to the room there is.
        A tenant that did not get all of its own in has them loaded when it
        searches (_fill). They are read in batches, so only one batch is held
        besides what is kept. Raises when Postgres cannot be asked, so the
        caller tries again; 0 when it has no RAG table.
        """
        budget = min(settings.rag_warm_max_bytes if max_bytes is None else max_bytes,
                     self._cut_back_to - self._total_bytes)
        if budget <= 0:
            return 0
        pool = await self._db.get_pool()
        async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
            loaded, tenants, all_read = await self._load(conn, budget, _NEWEST_DOCUMENTS, self._max_documents)
        if all_read:
            self._whole |= tenants
        return loaded

    async def _fill(self, tenant_id: str, search: _KeywordSearch) -> None:
        """Load the tenant's documents that are not in memory, up to its caps. Raises when Postgres cannot be asked.

        Once for all the tenant's searches that wait for it, if they are
        still here when it is done. `search` notes them all as they are read,
        so it has them also when they are not. A search used to find only
        what this process happened to hold: all tenants' documents together
        have a limit, and the start loads only so many.
        """
        filling = self._filling.setdefault(tenant_id, asyncio.Lock())
        async with filling:
            if tenant_id in self._whole:
                return
            self._whole.add(tenant_id)  # now, so that whatever is pushed out while this loads takes it back
            try:
                async with tenant_connection(self._db, tenant_id) as conn:
                    await self._load(conn, self._max_bytes, _NEWEST_OF_TENANT, self._max_documents, tenant_id,
                                     search=search)
            except BaseException:
                self._whole.discard(tenant_id)
                raise

    def _ask_again(self, tenant_id: str) -> None:
        """Memory no longer has all that Postgres has of the tenant's: its next search loads it, and what a load
        under way has read by now stays out."""
        self._whole.discard(tenant_id)
        for out_of_date in self._loads:
            out_of_date.add(tenant_id)

    async def _load(self, conn, budget: int, newest_first: str, *args,
                    search: _KeywordSearch | None = None) -> tuple[int, set[str], bool]:
        """Remember what `newest_first` reads, up to `budget` bytes: how many documents, whose, and whether all were read.

        Each goes in as older than every one its tenant has in memory, so the
        tenant's caps push it out before them, and an upsert's, which is
        newer, is never replaced. What a tenant's caps have no room for is
        left out. `search`, the tenant's own, notes each, kept or not.
        """
        loaded, tenants, pauses = 0, set(), _Pauses()
        out_of_date: set[str] = set()
        self._loads.append(out_of_date)
        try:
            async with (conn.transaction(readonly=True),
                        aclosing(_whole(conn, conn.cursor(newest_first, _SHORT_ROW_BYTES, *args,
                                                          prefetch=_BATCH_ROWS))) as rows):
                async for row in rows:
                    await pauses.point()
                    tenant_id, ns_key = row.tenant_id, self._ns_key(row.tenant_id, row.namespace)
                    tenants.add(tenant_id)
                    entry = self._bm25_index.get(ns_key, {}).get(row.id)
                    keep = entry is None and tenant_id not in out_of_date
                    if search is None and not keep:
                        continue
                    if entry is not None:
                        cost = self._remembered[tenant_id][ns_key, row.id]
                    else:
                        doc = Document(id=row.id, content=row.content, namespace=row.namespace, metadata=row.metadata)
                        _as_remembered(doc)
                        entry = _keyword_entry(doc)
                        cost = _memory_cost(doc, entry)
                    if cost > budget:
                        return loaded, tenants - out_of_date, False
                    keep = (keep and len(self._remembered.get(tenant_id, ())) < self._max_documents
                            and self._remembered_bytes[tenant_id] + cost <= self._max_bytes)
                    if search is not None:
                        search.note(ns_key, entry)
                    if search is not None or keep:
                        budget -= cost
                    if not keep:
                        continue
                    self._store.setdefault(ns_key, {})[doc.id] = doc
                    self._bm25_index.setdefault(ns_key, {})[doc.id] = entry
                    self._count_in(tenant_id, ns_key, doc.id, cost)
                    self._remembered[tenant_id].move_to_end((ns_key, doc.id), last=False)
                    self._push_out_past_the_total()
                    loaded += 1
        except UndefinedTableError:
            pass
        finally:
            self._loads = [load for load in self._loads if load is not out_of_date]
        return loaded, tenants - out_of_date, True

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

    async def _has_column(self, conn, name: str, table: str = "rag_documents") -> bool:
        """Whether the table has this later column yet: asked until it has (a catalog lookup), then never again.

        A migration a busy table held off, or a start before the migrations
        reached the table, leaves it out for a while; the store works without
        it meanwhile, as the release before did.
        """
        if name not in self._later_columns and await conn.fetchval(_HAS_COLUMN, table, name):
            self._later_columns.add(name)
        return name in self._later_columns

    async def _counts(self, conn) -> bool:
        """Whether Postgres has what a tenant's count and its deletions are kept in (migrations 9 and 10)."""
        return await self._has_column(conn, "deletions", "tenant_storage")

    async def _deleted_up_to(self, conn, tenant_id: str, namespace: str) -> float:
        """An unpersisted document of the namespace taken before this time.monotonic() may have been deleted since.

        Only the time that has passed is compared, by this process's clock and
        by Postgres's, so they need not agree. A document taken after the
        deletion is never held to be from before it: the answer comes a moment
        after `asked`, which makes the deletion look older by that much.
        """
        if not await self._counts(conn):
            return -math.inf
        asked = time.monotonic()
        return asked - await tenant_storage.since_deletion(conn, tenant_id, RAG_STORE, namespace)

    @staticmethod
    def _limit(max_stored_bytes: int | None) -> int:
        return max_stored_bytes or settings.rag_storage_max_bytes_per_tenant

    async def refuse_past_limit(self, tenant_id: str, namespace: str, documents: list[Document], *,
                                with_vectors: bool, max_stored_bytes: int | None = None) -> None:
        """Raise StorageFull or WrittenTooMuch if an upsert of `documents` would now: asked before their embeddings
        are paid for. The upsert decides, under a lock; when Postgres cannot say now, nothing is refused here."""
        documents = _in_id_order(documents)
        sizes = await self._sizes(tenant_id, namespace, documents, with_vectors=with_vectors)
        try:
            async with tenant_connection(self._db, tenant_id) as conn:
                if not await self._counts(conn):
                    return
                held = await tenant_storage.read(conn, tenant_id, RAG_STORE, self._limit(max_stored_bytes),
                                                 before_a_write=True)
                there = int(await conn.fetchval(_BYTES_OF_THESE, tenant_id, namespace, list(sizes)))
        except Exception as e:
            logger.debug("Could not look up a tenant's storage before its upsert: %s", e)
            return
        held.refuse(sum(sizes.values()) - there, sum(sizes.values()))

    @staticmethod
    async def _sizes(tenant_id: str, namespace: str, documents: list[Document], *,
                     with_vectors: bool = False) -> dict[str, int]:
        """The bytes each document counts for, by its id; `with_vectors`: each is still to get its vector."""
        sizes, pauses = {}, _Pauses()
        for doc in documents:
            sizes[doc.id] = _stored_bytes(tenant_id, namespace, doc,
                                          with_vector=with_vectors or len(doc.embedding) > 0)
            await pauses.point()
        return sizes

    async def _persist(self, tenant_id: str, namespace: str, documents: list[Document], limit: int) -> bool:
        """Write the batch to Postgres in one transaction. False when Postgres was not reached or refused it.

        PoolBusy when no connection came free: Postgres is well, so the
        documents must not be left in this process's memory, gone at its next
        restart (SEC-S1). The caller hears that nothing was stored.

        One transaction, so a write cancelled part way (its request's deadline,
        app/gateway/write_deadline.py) never sends its COMMIT and leaves no
        document. Its rows take their room on the disk all the same, so what it
        writes is counted before (tenant_storage.counted).
        A cancellation is not caught here: it is no Postgres failure, and the
        batch must not then be kept in memory either.
        """
        documents = _in_id_order(documents)
        sizes = await self._sizes(tenant_id, namespace, documents)
        written = sum(sizes.values())
        try:
            async with tenant_connection(self._db, tenant_id, many_rows=True) as conn:
                model = self._embedding_model if await self._has_column(conn, "embedding_model") else None

                async def bytes_there() -> int:
                    return int(await conn.fetchval(_BYTES_OF_THESE, tenant_id, namespace, list(sizes)))

                write: Write | None
                async with (tenant_storage.counted(self._db, conn, tenant_id, RAG_STORE, limit, written, bytes_there)
                            if await self._counts(conn) else conn.transaction()) as write:
                    before = await bytes_there() if write is not None else 0

                    def sending(part: list[Document], times: int) -> None:
                        if write is not None:
                            write.sending(times * sum(sizes[doc.id] for doc in part))

                    taken = await _write_documents(conn, tenant_id, namespace, documents, model=model, sending=sending)
                    if taken is not None:
                        raise DocumentIdTaken(taken)  # rolls the whole batch back
                    if write is not None:  # both by the rows, as the next count and a deletion have it
                        after = await bytes_there()
                        await tenant_storage.finish(conn, tenant_id, write, after - before, after)
        except (DocumentIdTaken, PoolBusy, StorageFull, WrittenTooMuch):
            raise
        except Exception as e:
            if _is_the_callers(e):
                raise DataRefused(e.sqlstate) from None
            logger.warning("Failed to persist RAG documents to Postgres (kept in this process's memory only): %s", e)
            return False
        return True

    async def _remember(self, tenant_id: str, namespace: str, documents: list[Document]) -> None:
        ns_key = self._ns_key(tenant_id, namespace)
        pauses = _Pauses()
        try:
            for doc in documents:
                await pauses.point()
                # Looked up for each: a namespace that is emptied during a pause leaves the maps.
                self._store.setdefault(ns_key, {})[doc.id] = doc
                # Replaces the entry of an earlier upsert of this id: its old text
                # must not keep matching queries.
                keyword_entry = self._bm25_index.setdefault(ns_key, {})[doc.id] = _keyword_entry(doc)
                self._count_in(tenant_id, ns_key, doc.id, _memory_cost(doc, keyword_entry))
        finally:  # the request's deadline can end it in a pause: what is in by then counts all the same
            self._forget_oldest_past_caps(tenant_id)

    def _count_in(self, tenant_id: str, ns_key: str, doc_id: str, cost: int) -> None:
        """Record the document as the tenant's newest remembered one (an upsert of its id replaces the old count)."""
        order = self._remembered.setdefault(tenant_id, OrderedDict())
        replaced = order.pop((ns_key, doc_id), 0)
        order[(ns_key, doc_id)] = cost
        self._remembered_bytes[tenant_id] += cost - replaced
        self._total_bytes += cost - replaced
        self._remembered.move_to_end(tenant_id)

    def _forget_oldest_past_caps(self, tenant_id: str) -> None:
        """Past its own caps the tenant's oldest documents leave memory, and past the limit for all, the oldest there."""
        order = self._remembered.get(tenant_id)
        forgotten = 0
        while order and (len(order) > self._max_documents or self._remembered_bytes[tenant_id] > self._max_bytes):
            self._forget(tenant_id, *next(iter(order)))
            forgotten += 1
        if forgotten:
            rag_documents_forgotten_total.labels(tenant_id=tenant_id).inc(forgotten)
            logger.warning("RAG memory cap: %d of tenant %s's oldest documents left this process's memory "
                           "(Postgres keeps those it has)", forgotten, tenant_id)
        self._push_out_past_the_total()

    def _push_out_past_the_total(self) -> None:
        """Make room when all tenants' documents together hold more than they may.

        What Postgres has goes first: its tenant's next search loads it back.
        What is nowhere else goes only when that was not enough.
        """
        excess = self._total_bytes - self._max_total_bytes
        if excess <= 0:
            return
        excess += self._max_total_bytes - self._cut_back_to
        forgotten: Counter[str] = Counter()
        lost = 0
        for stored_ones in (True, False):
            leaving = []
            for tenant_id, order in self._remembered.items():
                for (ns_key, doc_id), cost in order.items():
                    if excess <= 0:
                        break
                    if self._store[ns_key][doc_id].persisted is stored_ones:
                        leaving.append((tenant_id, ns_key, doc_id))
                        excess -= cost
            for tenant_id, ns_key, doc_id in leaving:
                self._forget(tenant_id, ns_key, doc_id)
                forgotten[tenant_id] += 1
            lost += 0 if stored_ones else len(leaving)
        for tenant_id, documents in forgotten.items():
            self._ask_again(tenant_id)  # so a load that has lost a part stops pushing out what others load
            rag_documents_forgotten_total.labels(tenant_id=tenant_id).inc(documents)
        logger.warning("RAG memory is full (INFERROUTE_RAG_MEMORY_MAX_BYTES): %d documents of %d tenants left it, "
                       "%d of them held nowhere else; the others are loaded back when their tenant searches",
                       forgotten.total(), len(forgotten), lost)

    def forget_tenant(self, tenant_id: str) -> int:
        """Drop every document `tenant_id` has in this process's memory (a deleted tenant): how many went."""
        prefix = self._ns_key(tenant_id, "")
        namespaces = [ns_key for ns_key in self._store if ns_key.startswith(prefix)]
        forgotten = sum(len(self._store[ns_key]) for ns_key in namespaces)
        for ns_key in set(namespaces) | {k for k in self._bm25_index if k.startswith(prefix)}:
            self._store.pop(ns_key, None)
            self._bm25_index.pop(ns_key, None)
        self._remembered.pop(tenant_id, None)
        self._total_bytes -= self._remembered_bytes.pop(tenant_id, 0)
        self._ask_again(tenant_id)
        self._rechecked_at = {k: at for k, at in self._rechecked_at.items() if not k.startswith(prefix)}
        return forgotten

    async def delete(self, tenant_id: str, namespace: str, ids: list[str] | None = None, *,
                     max_stored_bytes: int | None = None) -> int:
        """Delete the tenant's documents with these ids in its namespace, or all of it (None): how many there were.

        From Postgres, all or none, then from this process's memory. Another
        instance that has one in memory leaves it out of what it finds, and
        forgets it, when it asks Postgres for its text (documents()): the row
        is gone, or, for a document Postgres never took, the deletion's time is
        there. That time is the namespace's, so its other documents of that
        kind go too. Raises when Postgres cannot be asked: a document is not
        deleted while it is still there. One an upsert puts in meanwhile, after
        this deletion, stays.
        """
        ns_key = self._ns_key(tenant_id, namespace)
        here = dict(self._store.get(ns_key, {}))
        if ids is not None:
            here = {doc_id: here[doc_id] for doc_id in ids if doc_id in here}
        try:
            async with tenant_connection(self._db, tenant_id, many_rows=True) as conn, conn.transaction():
                counted = await self._counts(conn)
                # The lock an upsert takes too, and before it touches a document, so neither waits for the other in turn.
                held = await tenant_storage.hold(conn, tenant_id, RAG_STORE,
                                                 self._limit(max_stored_bytes)) if counted else None
                gone = await conn.fetchrow(_DELETE_DOCUMENTS, tenant_id, namespace, ids, list(here))
                if held is not None:
                    await tenant_storage.add(conn, tenant_id, held, -int(gone["bytes"]))
                    await tenant_storage.note_deletion(conn, tenant_id, RAG_STORE, namespace)
            count = gone["documents"] + len(here) - gone["of_these"]  # and those that only this process had
        except DataError as e:
            raise DataRefused(e.sqlstate) from None
        except UndefinedTableError:
            count = len(here)  # Postgres answered: it has no RAG table, so memory is all there is
        for doc_id, doc in here.items():
            if self._store.get(ns_key, {}).get(doc_id) is doc:
                self._forget(tenant_id, ns_key, doc_id)
        if self._loads:
            self._ask_again(tenant_id)  # one under way may have read them before they went
        logger.info("Deleted %d documents from namespace '%s'", count, ns_key)
        return count

    def _forget(self, tenant_id: str, ns_key: str, doc_id: str) -> None:
        order = self._remembered[tenant_id]
        cost = order.pop((ns_key, doc_id))
        self._remembered_bytes[tenant_id] -= cost
        self._total_bytes -= cost
        if not order:
            del self._remembered[tenant_id], self._remembered_bytes[tenant_id]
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
        digests, pauses = [], _Pauses()
        for doc in unpersisted:
            digests.append(_md5(doc.content))
            await pauses.point()
        try:
            async with tenant_connection(self._db, tenant_id) as conn:
                rows = await conn.fetch(_STORED_AS_GIVEN, tenant_id, namespace, [doc.id for doc in unpersisted],
                                        digests)
                deleted_up_to = await self._deleted_up_to(conn, tenant_id, namespace)
        except Exception as e:
            logger.debug("Could not ask Postgres about unpersisted RAG documents: %s", e)
            return
        stored = {row["id"] for row in rows}
        for doc in unpersisted:  # the ones asked about: an upsert meanwhile put its own in their place
            doc.persisted = doc.id in stored
            if not doc.persisted and doc.taken_at < deleted_up_to and self._store.get(ns_key, {}).get(doc.id) is doc:
                self._forget(tenant_id, ns_key, doc.id)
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
            async with tenant_connection(self._db, tenant_id) as conn:
                embedding_str = f"[{','.join(str(x) for x in query_embedding)}]"
                # Only vectors of this store's model: another's cannot be compared with
                # the query's. Without the column every row is of the model configured
                # when it comes (its default).
                of_this_model, model = ("AND embedding_model = $5", [self._embedding_model]) \
                    if await self._has_column(conn, "embedding_model") else ("", [])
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
        pauses = _Pauses()

        for doc_id, doc in list(self._store[ns_key].items()):  # a copy: an upsert may come in during a pause
            await pauses.point()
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
        ns_key = self._ns_key(tenant_id, namespace)
        search = _KeywordSearch(ns_key, query)
        if tenant_id not in self._whole or tenant_id in self._filling:
            try:
                await self._fill(tenant_id, search)
            except Exception as e:
                note_degraded_search()
                logger.debug("Could not load the tenant's documents, so keyword search has those in memory: %s", e)
        if tenant_id in self._remembered:
            self._remembered.move_to_end(tenant_id)
        pauses = _Pauses()
        search.count()  # what it noted while it loaded them
        for entry in list(self._bm25_index.get(ns_key, {}).values()):  # a copy: an upsert may come in during a pause
            search.note(ns_key, entry)
            search.count()
            await pauses.point()
        found = search.found
        if not found:
            return []

        avg_doc_len = sum(length for _, length, _ in found) / len(found)
        k1 = 1.5
        b = 0.75
        doc_freq: Counter[int] = Counter()
        for start in range(0, len(search.words), _WORDS_AT_A_TIME):
            doc_freq.update(search.words[start:start + _WORDS_AT_A_TIME])
            await pauses.point()
        N = len(found)
        weight = {word: max(0, (N - df + 0.5) / (df + 0.5) + 1) * (k1 + 1) for word, df in doc_freq.items()}
        scores = []
        words = zip(search.words, search.times, strict=True)

        for doc_id, length, has in found:
            await pauses.point()
            score = 0.0
            length_norm = k1 * (1 - b + b * length / avg_doc_len) if has else 0.0
            for word, tf in islice(words, has):
                score += weight[word] * tf / (tf + length_norm)
            if score > 0:
                scores.append((doc_id, score))

        # By id where scores are equal: the order the documents came in is another after each load.
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k or settings.rag_top_k]

    async def documents(self, tenant_id: str, namespace: str, ids: list[str]) -> AsyncGenerator[Document, None]:
        """The namespace's documents with these ids, each as Postgres, or else memory, has it. In no order, and one
        that was deleted since the search had it is left out.

        They are read a batch at a time (_whole), and the caller counts what has come before it takes the next.
        """
        ns_key = self._ns_key(tenant_id, namespace)
        here = self._store.get(ns_key, {})
        remembered = {doc_id: here[doc_id] for doc_id in ids if doc_id in here}
        left = dict.fromkeys(ids)
        # Try Postgres first
        try:
            async with tenant_connection(self._db, tenant_id) as conn:
                rows = await conn.fetch(_THESE_DOCUMENTS, tenant_id, namespace, ids, _SHORT_ROW_BYTES)
                async with aclosing(_whole(conn, _each(rows))) as whole:
                    async for row in whole:
                        del left[row.id]
                        yield Document(id=row.id, content=row.content, namespace=row.namespace, metadata=row.metadata)
                missing = {doc_id: doc for doc_id, doc in remembered.items() if doc_id in left}
                deleted_up_to = -math.inf
                if any(not doc.persisted for doc in missing.values()):
                    deleted_up_to = await self._deleted_up_to(conn, tenant_id, namespace)
                for doc_id, doc in missing.items():
                    if doc.persisted or doc.taken_at < deleted_up_to:
                        # Postgres had it and has it no more, or never had it: deleted, by another instance (delete()).
                        del left[doc_id]
                        if self._store.get(ns_key, {}).get(doc_id) is doc:
                            self._forget(tenant_id, ns_key, doc_id)
        except UndefinedTableError:
            pass
        except Exception as e:
            note_degraded_search()
            logger.debug("Reading documents from Postgres failed, falling back to in-memory: %s", e)

        for doc_id in left:
            kept = self._store.get(ns_key, {}).get(doc_id)
            if kept is not None:
                yield kept

    async def get_document(self, tenant_id: str, namespace: str, doc_id: str) -> Document | None:
        """One of documents(), or None."""
        async with aclosing(self.documents(tenant_id, namespace, [doc_id])) as found:
            return await anext(found, None)

    async def list_namespaces(self, tenant_id: str) -> list[str]:
        # Try Postgres first
        try:
            async with tenant_connection(self._db, tenant_id) as conn:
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

    def _cosine_similarity(self, a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
