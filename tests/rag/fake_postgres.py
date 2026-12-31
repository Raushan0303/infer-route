"""Stand-ins for the Postgres behind VectorStore, for tests of what the gateway does when it answers and when not."""
import contextlib
import hashlib
import json

from app.core.database import DatabaseUnavailable, UndefinedTableError
from app.rag import store


class _Connection:
    async def get_pool(self):
        return self

    @contextlib.asynccontextmanager
    async def acquire(self, timeout=None):  # noqa: ASYNC109 - asyncpg's Pool.acquire names it
        yield self

    @contextlib.asynccontextmanager
    async def transaction(self, readonly=False):
        yield


class NoRagTable(_Connection):
    """It answers, and has no RAG table (no pgvector): memory is all there is, and searches are cached as usual.

    As on a real server, a connection is there to be had, and each statement on the table fails.
    """

    async def fetchval(self, sql, *args):
        return False  # the table has none of the later columns: asked of the catalogue, which answers

    async def _no_table(self, *args):
        raise UndefinedTableError('relation "rag_documents" does not exist')

    execute = fetch = fetchrow = _no_table

    async def cursor(self, *args, prefetch=None):
        await self._no_table()
        yield


class DocumentTable(_Connection):
    """rag_documents, for the instances given it. Dense search finds every document of the namespace.

    An instance's own link to it (`link()`) can be cut, and then only that instance is without it.
    """

    def __init__(self):
        self.rows: dict[tuple[str, str, str], tuple[str, dict]] = {}
        self.asked = 0  # recheck_unpersisted's question

    def link(self) -> "Link":
        return Link(self)

    def _read(self, key, short=None):
        """The row as Postgres gives it: with a `short`, its size too, and NULLs for the texts of a longer one."""
        content, metadata = self.rows[key][0], json.dumps(self.rows[key][1])
        size = len(content.encode()) + len(metadata.encode())
        if short is not None and size > short:
            content = metadata = None
        return dict(zip(("tenant_id", "namespace", "id"), key, strict=True), size=size, content=content, metadata=metadata)

    def cursor(self, sql, short, *args, prefetch=None):
        async def newest():
            for key in list(self.rows):
                if key in self.rows:
                    yield self._read(key, short)
        return newest()

    async def fetchval(self, sql, *args):
        # Not tenant_storage's: what a tenant may store, and its deletions, are tested on a real Postgres.
        return args == ("rag_documents", "embedding_model")

    def _write(self, tenant, namespace, ids, contents, metadata):
        for doc_id, content, of_it in zip(ids, contents, metadata, strict=True):
            self.rows[tenant, namespace, doc_id] = (content, json.loads(of_it))

    async def execute(self, sql, tenant, namespace, ids, contents, embeddings, metadata, *model):
        assert sql.startswith("UPDATE")
        self._write(tenant, namespace, ids, contents, metadata)

    async def fetchrow(self, sql, tenant, namespace, ids, here):
        assert "DELETE" in sql
        there = {i for t, n, i in self.rows if (t, n) == (tenant, namespace)}
        gone = there if ids is None else there & set(ids)
        for i in gone:
            del self.rows[tenant, namespace, i]
        return {"documents": len(gone), "bytes": 0, "of_these": len(there & set(here))}

    async def fetch(self, sql, *args):
        if sql.startswith("INSERT"):
            tenant, namespace, ids, contents, _, metadata, *_ = args
            new = [i for i in ids if (tenant, namespace, i) not in self.rows]
            if new:
                self._write(tenant, namespace, *zip(*(row for row in zip(ids, contents, metadata, strict=True)
                                                      if row[0] in new), strict=True))
            return [{"id": i} for i in new]
        if sql == store._THESE_DOCUMENTS:
            tenant, namespace, ids, short = args
            return [self._read((tenant, namespace, i), short) for i in ids if (tenant, namespace, i) in self.rows]
        if sql == store._LONG_DOCUMENTS:
            return [self._read(key) for key in zip(*args, strict=True) if key in self.rows]
        if sql.endswith("FOR UPDATE"):
            tenant, namespace, ids = args
            return [{"id": i} for i in ids if (tenant, namespace, i) in self.rows]
        if "digest" in sql:
            self.asked += 1
            tenant, namespace, ids, digests = args
            return [{"id": i} for i, digest in zip(ids, digests, strict=True)
                    if hashlib.md5(self.rows.get((tenant, namespace, i), ("",))[0].encode()).hexdigest() == digest]
        _, tenant, namespace, top_k, *_ = args
        found = [doc_id for t, n, doc_id in self.rows if (t, n) == (tenant, namespace)]
        return [{"id": doc_id, "similarity": 1.0} for doc_id in found[:top_k]]


class Link:
    def __init__(self, table):
        self.table = table  # or the real Database
        self.cut = False

    async def get_pool(self):
        if self.cut:
            raise DatabaseUnavailable("Postgres is away for this instance")
        return await self.table.get_pool()
