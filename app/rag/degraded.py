"""Whether a search had to do without Postgres, so that nothing made from it is cached (CACHE-SK10).

With Postgres away a search answers from this process's memory, which may
hold fewer documents, or older ones, or none. That is better than an error
for the caller who is waiting. It was also cached, under the version every
instance reads: Postgres came back, and all of them went on serving the
poorer result, and the chat reply made from it, until it expired.

The store finds out; the RAG cache and the reply caches, with the whole
gateway in between, must know. So whoever caches watches:

    with watching_searches() as search:
        documents = await rag_service.query(...)
    if not search.degraded:
        ...  # may be cached

A watch is an object in a ContextVar: a search in a task of its own still
reaches the watch of the request that started it, and no other request's.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class SearchWatch:
    degraded: bool = False


_watches: ContextVar[tuple[SearchWatch, ...]] = ContextVar("inferroute_rag_search_watches", default=())


@contextmanager
def watching_searches() -> Iterator[SearchWatch]:
    """Notes whether a search made inside this block, however deep, was degraded. Watches nest: each one hears it."""
    watch = SearchWatch()
    token = _watches.set((*_watches.get(), watch))
    try:
        yield watch
    finally:
        _watches.reset(token)


def note_degraded_search() -> None:
    for watch in _watches.get():
        watch.degraded = True
