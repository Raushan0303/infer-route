"""What a search holds of its documents counts in the memory its call has in flight (app/gateway/body.py BodyHold, SEC-R6-1).

A question of 50 bytes can find documents of some MB, and only the store and the RAG service see their size, with the
whole gateway in between. So the call says where to count, and they count as they read:

    with counting_documents(hold.grow_by_document):  # which raises the caller's 429 or 503 when there is no room
        documents = await rag_service.query(...)
"""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_counted_in: ContextVar[Callable[[int], None] | None] = ContextVar("inferroute_documents_counted_in", default=None)


@contextmanager
def counting_documents(hold: Callable[[int], None] | None) -> Iterator[None]:
    """`hold` hears how many bytes of memory the documents read inside this block take, as they come in."""
    token = _counted_in.set(hold)
    try:
        yield
    finally:
        _counted_in.reset(token)


def count_held(size: int) -> None:
    hold = _counted_in.get()
    if hold is not None:
        hold(size)
