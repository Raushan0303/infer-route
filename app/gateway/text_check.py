"""Whether a request's text is text: a lone surrogate is valid JSON ("\\ud800") and no UTF-8 can carry it.

The budget's size check, a provider's body and any reply that echoes one all
fail on it, each a 500 that a client retries. So a body is gone over once,
before anything else reads it, and the 400 names the field.

It is gone over in steps, with the loop let go in between. Written out as
JSON and encoded, all at once, 28 MiB with one emoji in it held every other
call for up to 240 ms (GATE-SK3).
"""
import asyncio
from collections.abc import Iterator
from typing import Any

from app.core.foreign_text import is_storable, is_unicode
from app.gateway.errors import GatewayError

# How many letters are looked at before the loop is let go: well under a millisecond's work.
LETTERS_PER_STEP = 256 * 1024
# What looking at one key or value costs, in letters: 100,000 numbers must not be one step either.
_LETTERS_PER_VALUE = 128

_NOT_TEXT = "holds a lone surrogate (such as \\ud800), which is not text"
_NOT_STORABLE = "holds a NUL character (\\u0000), which Postgres cannot store"
_END: Any = object()


def refuse_unstorable(text: str, where: str) -> None:
    """A 400 that names `where` when Postgres cannot keep `text` (is_storable).

    For every text of a caller that goes there, before anything is paid for.
    Refused by Postgres, a NUL undid the whole write after its rows were on
    the disk (SEC-R5-1), and read as an outage: a 503 that said to try again,
    or a 200 for what only this process's memory had.
    """
    if not is_storable(text):
        raise GatewayError(400, f"{where} {_NOT_STORABLE if is_unicode(text) else _NOT_TEXT}", code="invalid_value",
                           param=where)


async def refuse_lone_surrogates(body: dict, *, skip: tuple[str, ...] = ()) -> None:
    """A 400 naming the first string (or key) in `body` that holds a lone surrogate, outside its `skip` fields."""
    for _ in _steps(body, skip):
        await asyncio.sleep(0)


def _steps(body: dict, skip: tuple[str, ...]) -> Iterator[None]:
    """Goes over `body`, stopping after each LETTERS_PER_STEP.

    Without recursion, so no nesting json.loads took overflows the stack. The
    place of a value is put together only for the error: written out for each
    value, the names above it took 306 MiB for a 90 KiB body.
    """
    levels = [_items(body)]
    names: list[str | int] = []  # the key or index of each level but the first
    seen = 0
    while levels:
        name, value = next(levels[-1], (_END, None))
        if name is _END:
            levels.pop()
            if names:
                names.pop()
            continue
        if isinstance(name, str) and not is_unicode(name):
            raise _bad_key(names)
        if not names and name in skip:
            continue
        seen += _LETTERS_PER_VALUE + (len(name) if isinstance(name, str) else 0)
        if isinstance(value, (dict, list)):
            levels.append(_items(value))
            names.append(name)
        for piece in _pieces(value):
            if not is_unicode(piece):
                raise _bad_text([*names, name])
            seen += len(piece)
            if seen >= LETTERS_PER_STEP:
                seen = 0
                yield


def _pieces(value: object) -> Iterator[str]:
    """What of `value` has to be looked at, a step's worth at a time; one empty piece when nothing has."""
    letters = value if isinstance(value, str) and not value.isascii() else ""
    for start in range(0, max(1, len(letters)), LETTERS_PER_STEP):  # a cut between two letters halves neither
        yield letters[start:start + LETTERS_PER_STEP]


def _items(value: dict | list) -> Iterator[tuple[Any, Any]]:
    return iter(value.items() if isinstance(value, dict) else enumerate(value))


def _bad_text(names: list[str | int]) -> GatewayError:
    where = _place(names)
    return GatewayError(400, f"{where} {_NOT_TEXT}", code="invalid_value", param=where)


def _bad_key(names: list[str | int]) -> GatewayError:
    if not names:
        return GatewayError(400, f"A field name in the request body {_NOT_TEXT}", code="invalid_value")
    where = _place(names)
    return GatewayError(400, f"A key in {where} {_NOT_TEXT}", code="invalid_value", param=where)


def _place(names: list[str | int]) -> str:
    """"messages[0].content", from the names on the way there."""
    return "".join(f"[{name}]" if isinstance(name, int) else f".{name}" for name in names).removeprefix(".")
