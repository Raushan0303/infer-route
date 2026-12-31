"""Work a value out once per object, for as long as the object lives.

A chat request is measured for the quota, for the budget and again for every
attempt, and serialised for its cache key at each look: the same answer each
time, and on a 30 MiB prompt 30 to 60 ms of the event loop each time, in
which no other tenant's call moves (SEC-N1).
"""
import functools
import weakref
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


def once_per_object(work: Callable[..., T]) -> Callable[..., T]:
    """`work(obj, **options)`, remembered per object and options until the object is gone.

    For objects nobody changes in place (a changed request is a model_copy(),
    another object with its own answers). Kept beside the object, not on it:
    a pydantic copy would carry the original's answers along. A failure is
    not remembered.
    """
    kept: dict[int, tuple[weakref.ref, dict[Any, T]]] = {}

    @functools.wraps(work)
    def once(obj: Any, **options: Any) -> T:
        found = kept.get(id(obj))
        if found is None or found[0]() is not obj:  # none yet, or an id reused before the old entry was dropped
            key = id(obj)
            ref = weakref.ref(obj, lambda gone: kept.pop(key, None) if kept.get(key, (None,))[0] is gone else None)
            found = kept[key] = (ref, {})
        answers, asked = found[1], tuple(sorted(options.items()))
        if asked not in answers:
            answers[asked] = work(obj, **options)
        return answers[asked]

    return once
