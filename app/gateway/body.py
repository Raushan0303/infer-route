"""What one request body may cost: checked as it arrives, and parsed in steps when it is large (SEC-N1).

A byte cap alone does not bound a body. 25 MiB of plain text parses in 20 ms;
25 MiB of small keys is 2.1 million Python objects: 0.8 s to parse, as long
again for every later walk (validation, the budget's bound, the cache key),
and 700 MiB. All of it ran on the event loop, so one tenant's call, refused
or not, stopped every other tenant's for 5 s and more. So three things here:

- JsonScan counts what makes JSON expensive (values, nesting, bytes outside
  text) on the raw chunks, and refuses the body at the chunk that goes too
  far: before the rest is read, and before anything is parsed. A tool call's
  arguments are JSON inside a string, which an adapter parses in turn, so
  read_chat_body() counts them on against the same limits.
- What is left of a large body is then nearly all text, and _loads_in_steps()
  decodes its long texts a step at a time, with the loop let go in between.
  A thread would not help (json holds the GIL for a whole parse), and a second
  interpreter copies the body there and back: 328 MiB at its peak for 27 MiB
  of text with one emoji, where the steps take 115.
- BodiesInFlight bounds the memory of the bodies held at once, per tenant and
  in all, with what a call asked for beside them (vectors, a tool's result, the
  documents a search found) and its reply until that has been read (reply.py).
  It counts what a body takes in Python, not its bytes on the wire: one emoji
  makes Python keep the whole text around it at 4 bytes a letter.

The scan and the count run in BodySizeLimitMiddleware (middleware.py), on
every route's body; the routes read theirs with read_json_object() or
read_chat_body().
"""
import asyncio
import json
import re
import secrets
from collections.abc import Iterator
from typing import Any

import anyio
from fastapi import Request

from app.auth.authenticator import Principal
from app.core.config import settings
from app.core.open_calls import cancelled_by_stop
from app.gateway.errors import GatewayError, ended_by_stop
from app.observability.metrics import gateway_overloaded_total, tenant_concurrency_rejected_total

# A body this large is parsed in steps. Below it a parse holds the loop for a few milliseconds.
LARGE_BODY_BYTES = 1024 * 1024
# The longest name a field of a body may have, in bytes as sent. A name is copied into the error that refuses it,
# into every location below it, and into the walks over the body; no API names a field with a page of text.
MAX_KEY_BYTES = 4096
# How much is scanned, or decoded, at a time, with the loop let go in between.
SCAN_STEP_BYTES = 256 * 1024
# A text of at least this many bytes is decoded by itself.
LONG_TEXT_BYTES = 64 * 1024
# What JSON holds while its call is in flight, beside its text, measured where the call waits for its provider: the
# validated request and the adapter's own copy together. A bare value in a list (a token id) takes little...
HELD_BYTES_PER_VALUE = 64
# ...and an object, a list or a named field much more: a short chat message (one object, two fields) is about
# 1,000 bytes, a small tool or tool call about 3,000.
HELD_BYTES_PER_OBJECT_OR_FIELD = 288
# A tenant may hold at most this many times what the whole limit leaves free (as app/resilience/in_flight.py shares the
# places): one alone up to three quarters of it, two 137 MiB each and three 96 MiB, of 320. However many there are, some
# stays free for the next, where a few with large bodies used to leave nothing (SHARE-N2).
TIMES_WHAT_IS_FREE = 3
# The gateway's own limit never refuses a body that takes no more than this: the calls in flight
# (gateway_max_in_flight, 512) already hold all of those together to 128 MiB. Without it a few tenants with large
# bodies had every other tenant's small chat refused for as long as their calls ran.
SMALL_BODY_BYTES = 256 * 1024
_RETRY_AFTER = {"Retry-After": "1"}  # as in_flight.py's refusals; that module may import this one
# The request state's name for the body's BodyHold: a call that goes on after its response holds it on.
BODY_HOLD_STATE_KEY = "body_hold"
# And for the JsonScan of the body, which read_chat_body() counts on with.
JSON_SCAN_STATE_KEY = "json_scan"
# JSON outside strings may average this many bytes per allowed value. Numbers are the reason: Python reads
# an integer of up to 4,300 digits in quadratic time, and 32 MiB of them took 0.7 s to read and 1.6 s to write.
_BYTES_PER_VALUE_OUTSIDE_TEXT = 16

_WHITESPACE = b" \t\r\n"
_NOT_BRACKETS = bytes(set(range(256)) - set(b"[]{}"))
_UTF8_CONTINUATION = bytes(range(0x80, 0xC0))
_BELOW_4_BYTE_LETTERS = bytes(range(0xF0))
_BELOW_2_BYTE_LETTERS = bytes(range(0xC4))  # U+0100, the first letter past Latin-1
_ESCAPED_4_BYTE_LETTER = re.compile(rb"\\u[dD][89abAB]")  # half of a surrogate pair


def _invalid_json(message: str = "The request body is not valid JSON") -> GatewayError:
    return GatewayError(400, message, code="invalid_json")


class _TextSize:
    """What one text takes while its call is in flight, worked out from its bytes as they come in.

    Python keeps every letter of a text at the width of its widest: 1, 2 or 4
    bytes. A text that is not ASCII is kept as UTF-8 besides, from the first
    time pydantic reads it.
    """

    def __init__(self, start: int = 0):
        self.start = start  # its place in the body
        self.length = 0
        self._letters = 0
        self._width = 1
        self._ascii = True
        self._tail = b""  # an escape can be cut in two

    def add(self, piece: bytes) -> None:
        self.length += len(piece)
        letters = piece
        if not piece.isascii():
            self._ascii = False
            letters = piece.translate(None, _UTF8_CONTINUATION)
            if letters.translate(None, _BELOW_4_BYTE_LETTERS):
                self._width = 4
            elif letters.translate(None, _BELOW_2_BYTE_LETTERS):
                self._width = max(self._width, 2)
        seam = self._tail + piece[:3]
        escapes = piece.count(b"\\u")
        self._letters += len(letters) - 5 * escapes
        if escapes or b"\\u" in seam:
            self._ascii = False
            wide = _ESCAPED_4_BYTE_LETTER.search(piece) or _ESCAPED_4_BYTE_LETTER.search(seam)
            self._width = 4 if wide else max(self._width, 2)
        self._tail = (self._tail + piece[-3:])[-3:]

    @property
    def held(self) -> int:
        return self.length if self._ascii else max(0, self._letters) * self._width + self.length


class JsonScan:
    """Counts a JSON body's values, nesting and non-text bytes chunk by chunk, without parsing it.

    Works on bytes with C-speed calls only (a 32 MiB prompt costs a few tens
    of milliseconds in all, spread over its chunks), and keeps two facts
    between chunks: whether the last one ended inside a string, and whether
    it ended on a backslash. Commas and braces inside text do not count.

    The count is of keys and values, a little high for empty lists and
    objects. It is right for valid JSON; the parser stops at the first byte
    that is not, and up to there the count was right.

    On the way it notes what the texts will take in memory, and where the long
    ones are.
    """

    def __init__(self, *, max_values: int, max_depth: int):
        self._max_values = max_values
        self._max_depth = max_depth
        self.values = 0
        self._held_by_values = 0
        self._quotes = 0  # quotes that open or close a string
        self._bytes_outside_text = 0
        self._depth = 0
        self._in_string = False
        self._after_backslash = False
        self.length = 0  # bytes counted so far
        self.long_texts: list[tuple[int, int]] = []  # start and end of each text of LONG_TEXT_BYTES and more
        self._text = _TextSize()  # the text the last chunk ended in
        self._closed_texts = 0
        self._own_keys = True  # the body's own, not those of JSON inside one of its texts
        self._after_long_text = False  # the last chunk ended on a text too long for a key: a colon would make it one

    @property
    def held_bytes(self) -> int:
        """What the values counted so far take in memory once they are parsed."""
        return self._held_by_values + self.held_by_texts

    @property
    def held_by_texts(self) -> int:
        return self._closed_texts + (self._text.held if self._in_string else 0)

    def feed(self, chunk: bytes) -> None:
        """Count `chunk`, or raise the 400 for the limit it breaks."""
        # JSON is UTF-8 (RFC 8259) and never holds a NUL byte. json.loads also reads UTF-16 and UTF-32, whose
        # every brace has one: there a byte that looks like a quote may be half of a letter, and would hide
        # all that follows it from this count.
        if b"\0" in chunk:
            raise _invalid_json("The request body is not valid JSON in UTF-8")
        self._feed(chunk)

    def begin_embedded(self) -> None:
        """What feed_embedded() gets next is a JSON document of its own: its values add to the count, its nesting does not."""
        if self._in_string:
            self._closed_texts += self._text.held
        self._depth = 0
        self._in_string = self._after_backslash = False
        # A model wrote these arguments, nobody echoes their keys, and a refusal would end the conversation they are in.
        self._own_keys = self._after_long_text = False

    def feed_embedded(self, piece: str) -> None:
        """feed(), for JSON that came as a string inside the body and is parsed later."""
        self._feed(piece.encode(errors="surrogatepass"))  # a lone surrogate is refused later, with its field's name

    def _feed(self, chunk: bytes) -> None:
        chunk = self._without_escapes(chunk)
        start = self.length
        self.length += len(chunk)
        quotes = chunk.count(b'"')
        if quotes == 0 and self._in_string:
            self._text.add(chunk)  # the inside of a long text: most of a large body
            return
        self._quotes += quotes
        if self._quotes > 2 * self._max_values:  # before the split: each piece of it is an object
            raise self._too_many_values()
        pieces = chunk.split(b'"')
        self._count(b"".join(pieces[1 if self._in_string else 0::2]))
        if self._own_keys:
            self._refuse_long_key(pieces)
        self._note_texts(pieces, start)

    def _refuse_long_key(self, pieces: list[bytes]) -> None:
        """A 400 for a key of more than MAX_KEY_BYTES: a text that a colon follows. `pieces` as in _note_texts."""
        first_text = 0 if self._in_string else 1
        begun = self._text.length if self._in_string else 0
        closed = range(first_text, len(pieces) - 1, 2)
        long_texts = [at for at in closed if len(pieces[at]) + (begun if at == 0 else 0) > MAX_KEY_BYTES]
        what_follows = [(at + 1, pieces[at + 1].lstrip(_WHITESPACE)) for at in long_texts]
        if self._after_long_text:
            what_follows.append((0, pieces[0].lstrip(_WHITESPACE)))
        if any(outside.startswith(b":") for _, outside in what_follows):
            raise GatewayError(400, f"A field name in the request body is longer than {MAX_KEY_BYTES} bytes",
                               code="json_key_too_long")
        self._after_long_text = any(not outside and at == len(pieces) - 1 for at, outside in what_follows)

    def _note_texts(self, pieces: list[bytes], start: int) -> None:
        """Size the texts of a chunk split at its quotes. The one it began in and the one it ends in are sized each
        by itself; those between as one, at the width of the widest: a little high, and no loop over them."""
        if self._in_string:
            self._text.add(pieces[0])
            self._close_text()
        opens_one = self._in_string ^ (len(pieces) % 2 == 0)
        within = _TextSize()
        within.add(b"".join(pieces[2 if self._in_string else 1:len(pieces) - 1 if opens_one else None:2]))
        self._closed_texts += within.held
        if opens_one:
            self._text = _TextSize(start + sum(map(len, pieces)) + len(pieces) - 1 - len(pieces[-1]))
            self._text.add(pieces[-1])
        self._in_string = opens_one

    def _close_text(self) -> None:
        self._closed_texts += self._text.held
        if self._text.length >= LONG_TEXT_BYTES:
            self.long_texts.append((self._text.start, self._text.start + self._text.length))

    def _without_escapes(self, chunk: bytes) -> bytes:
        """`chunk` with its escaped backslashes and quotes blotted out, so that every quote left opens or closes a
        string. As long as it was, or one byte apart where a pair is cut in two, so that places in it stay true."""
        if self._after_backslash:
            chunk = b"\\" + chunk
            self._after_backslash = False
        if b"\\" not in chunk:
            return chunk
        chunk = chunk.replace(b"\\\\", b"__")  # leftmost first, as a parser pairs them
        if chunk.endswith(b"\\"):  # its other half is in the next chunk
            self._after_backslash = True
            chunk = chunk[:-1]
        return chunk.replace(b'\\"', b"__")

    def _count(self, outside: bytes) -> None:
        opened = outside.count(b"{") + outside.count(b"[")
        after_commas = outside.count(b",")
        objects_and_fields = opened + outside.count(b":")
        self.values += objects_and_fields + after_commas
        self._held_by_values += (objects_and_fields * HELD_BYTES_PER_OBJECT_OR_FIELD
                                 + after_commas * HELD_BYTES_PER_VALUE)
        if self.values > self._max_values:
            raise self._too_many_values()
        self._bytes_outside_text += len(outside.translate(None, _WHITESPACE))
        most = self._max_values * _BYTES_PER_VALUE_OUTSIDE_TEXT
        if self._bytes_outside_text > most:
            raise GatewayError(400, f"The request body holds more than {most} bytes of JSON outside its strings "
                                    "(numbers and punctuation)", code="too_much_json")
        if self._depth + opened <= self._max_depth:  # cannot pass the limit within this chunk
            self._depth += opened - outside.count(b"}") - outside.count(b"]")
            return
        for bracket in outside.translate(None, _NOT_BRACKETS):
            self._depth += 1 if bracket in b"{[" else -1
            if self._depth > self._max_depth:
                raise GatewayError(400, f"The request body nests more than {self._max_depth} levels of objects "
                                        "and arrays", code="json_too_deep")

    def _too_many_values(self) -> GatewayError:
        return GatewayError(400, f"The request body holds more than {self._max_values} JSON keys and values, the most "
                                 "one request may hold (text of any length counts as one, and the JSON in a tool "
                                 "call's arguments counts too)", code="too_much_json")


class BodiesInFlight:
    """The memory this process holds in request bodies: each caller's, and all of it.

    A caller's count is of what its calls announced, so that one too many is
    refused at its first chunk. The total is of what has come in: were it of
    announced bytes, a few tenants that announce much and send a byte would
    have everybody else refused.
    """

    def __init__(self) -> None:
        self._held: dict[str, int] = {}
        self._unread: dict[str, int] = {}  # of it, the large replies the caller has not read yet
        self.total = 0

    def held_by(self, caller: str) -> int:
        return self._held.get(caller, 0)

    def unread_by(self, caller: str) -> int:
        return self._unread.get(caller, 0)

    def add(self, caller: str, *, announced: int, arrived: int) -> None:
        self.total += arrived
        left = self.held_by(caller) + announced
        if left > 0:
            self._held[caller] = left
        else:
            self._held.pop(caller, None)

    def add_unread(self, caller: str, more: int) -> None:
        left = self.unread_by(caller) + more
        if left:
            self._unread[caller] = left
        else:
            self._unread.pop(caller, None)


class BodyHold:
    """One request's part of BodiesInFlight, given back once, by the last part of the call that uses the body.

    The response holds it first. hold() is for a call that goes on after its
    response (a stream finishing after its client left).
    """

    def __init__(self, bodies: BodiesInFlight, principal: Principal | None):
        self._bodies = bodies
        self._principal = principal
        self._caller = principal.tenant_id if principal else ""
        self._is_tenant = principal is not None and principal.is_tenant
        self._announced = 0
        self._arrived = 0
        self._holders = 1
        self._documents = 0
        self._reply = 0
        self.reply_counted = False  # the route has counted its reply with grow_by()

    def grow_to(self, *, announced: int, arrived: int) -> None:
        """Hold this much, or raise the 429 (the tenant's limit) or 503 (the process's) and hold what it did.

        A tenant's only body is not held to the tenant's limit, nor the only
        one of all to any: each endpoint's byte cap bounds one. A small one is
        not held to the process's, unless its tenant's unread replies alone are
        over that tenant's share of it.
        """
        others_of_caller = self._bodies.held_by(self._caller) - self._announced
        if others_of_caller and others_of_caller + announced > settings.max_body_bytes_in_flight_per_tenant:
            raise _tenant_full(self._principal)
        others, whole = self._bodies.total - self._arrived, max(announced, arrived)
        free = settings.max_body_bytes_in_flight - others - whole  # once all of it is here
        held = others_of_caller + whole if whole > SMALL_BODY_BYTES else self._bodies.unread_by(self._caller)
        if others and held > max(SMALL_BODY_BYTES, TIMES_WHAT_IS_FREE * free):
            raise _gateway_full()
        self._set(announced, arrived)

    def grow_by(self, more: int) -> None:
        """Hold this much more, or raise as grow_to() does and hold nothing: bodies that arrived together and are
        each too much by a little would otherwise all refuse each other, where most of them fit."""
        try:
            self.grow_to(announced=self._announced + more, arrived=self._arrived + more)
        except GatewayError:
            self.give_back()
            raise

    def refusal_of_reply(self, size: int) -> GatewayError | None:
        """The answer in place of a large reply that nothing was paid for, when its tenant's unread replies hold all they
        may, or would hold more than they leave free for everybody else: tenants that read nothing are refused here,
        while there is still room for a body of one that holds nothing. Only replies are compared: one body with an
        emoji may hold more than the tenant's limit, and its tenant's other calls go on. The operator is not refused:
        /metrics is one of these."""
        if not self._is_tenant:
            return None
        unread, others = self._bodies.unread_by(self._caller), self._bodies.total
        if unread and unread + size > settings.max_body_bytes_in_flight_per_tenant:
            return _tenant_full(self._principal)
        free = settings.max_body_bytes_in_flight - others - size
        if others and unread + size > max(SMALL_BODY_BYTES, free):
            return _gateway_full()
        return None

    def hold_reply(self, size: int) -> None:
        """Hold this much of the reply from now on (ReplyInPieces). Never refused here: it is paid for by now, or
        refusal_of_reply() was asked. The operator's counts in all, and is never held against its own next call."""
        more, self._reply = size - self._reply, size
        of_tenant = more if self._is_tenant else 0
        self._bodies.add_unread(self._caller, of_tenant)
        if not self.reply_counted:
            self._set(self._announced + of_tenant, self._arrived + more)

    def grow_by_document(self, size: int) -> None:
        """grow_by() for one a search has read, until give_back_documents()."""
        self.grow_by(size)
        self._documents += size

    def give_back_documents(self) -> None:
        """The call has done with the documents its search read."""
        self._set(self._announced - self._documents, self._arrived - self._documents)
        self._documents = 0

    def give_back(self) -> None:
        """Hold nothing from now on: the body was refused, and its bytes are not kept."""
        self.hold_reply(0)
        self._set(0, 0)
        self._documents = 0

    def _set(self, announced: int, arrived: int) -> None:
        self._bodies.add(self._caller, announced=announced - self._announced, arrived=arrived - self._arrived)
        self._announced, self._arrived = announced, arrived

    def hold(self) -> None:
        self._holders += 1

    def release(self) -> None:
        self._holders -= 1
        if self._holders == 0:
            self.give_back()


def _gateway_full() -> GatewayError:
    gateway_overloaded_total.labels(cause="body_bytes").inc()
    return GatewayError(503, "The gateway holds as many bytes of request bodies, embeddings and replies as it can; "
                             "try again shortly",
                        error_type="server_error", code="gateway_overloaded",
                        headers=_RETRY_AFTER)


def _tenant_full(principal: Principal | None) -> GatewayError:
    tenant_concurrency_rejected_total.labels(tenant_id=principal.tenant_id if principal else "").inc()
    limit = settings.max_body_bytes_in_flight_per_tenant
    return GatewayError(429, f"This tenant's calls in flight already hold as much of its {limit} bytes of request "
                             "bodies as leaves no room for this one (plain text counts twice its size, an image three "
                             "times, text with an emoji about six times, an embedding asked for 768 bytes and 5 for "
                             "each of its numbers, and a reply its size until it has been read); send it when one ends",
                        error_type="rate_limit_error", code="tenant_concurrency_limit",
                        headers=_RETRY_AFTER, extra={"limit": limit})


async def _loads_in_steps(raw: bytes, long_texts: list[tuple[int, int]]) -> Any:
    """json.loads(raw), its long texts decoded a step at a time with the loop let go in between.

    Each long text is lifted out and a number left in its place, which no
    caller can guess; json hands every number with a fraction to
    parse_float, which puts the text back. The rest has at most
    max_json_values values and is parsed at once.
    """
    mark = f"0.{secrets.randbits(128)}"
    lifted: dict[str, str] = {}
    rest, end = [], 0
    for number, (text_start, text_end) in enumerate(long_texts):
        name = f"{mark}e{number}"
        lifted[name] = await _decoded_text(raw, text_start, text_end)
        rest += [raw[end:text_start - 1], name.encode()]
        end = text_end + 1
    rest.append(raw[end:])

    def text_or_number(literal: str) -> str | float:
        text = lifted.pop(literal, None)
        return float(literal) if text is None else text

    return json.loads(b"".join(rest), parse_float=text_or_number)


async def _decoded_text(raw: bytes, start: int, end: int) -> str:
    pieces = []
    while start < end:
        cut = _cut(raw, start, start + SCAN_STEP_BYTES) if end - start > SCAN_STEP_BYTES else end
        pieces.append(json.loads(b'"' + raw[start:cut] + b'"'))
        start = cut
        await asyncio.sleep(0)
    return "".join(pieces)


def _cut(raw: bytes, start: int, end: int) -> int:
    """The last place up to `end` to cut a JSON text that begins at `start`: not in a letter, an escape or a pair of them."""
    backslash = raw.rfind(b"\\", max(start, end - 6), end)
    if backslash >= 0 and _begins_escape(raw, start, backslash):
        first_half = backslash - 6  # \ud83d\ude00 is one letter
        if first_half >= start and _ESCAPED_4_BYTE_LETTER.match(raw, first_half) and _begins_escape(raw, start, first_half):
            backslash = first_half
        return backslash if backslash > start else end
    while end > start + 1 and raw[end] & 0xC0 == 0x80:
        end -= 1
    return end


def _begins_escape(raw: bytes, start: int, backslash: int) -> bool:
    """Whether the backslash there is the first byte of an escape, not the second of an escaped backslash."""
    before = raw[start:backslash]
    return (len(before) - len(before.rstrip(b"\\"))) % 2 == 0


def _refusal_in(error: BaseException) -> GatewayError | None:
    """The GatewayError inside an exception group, or None."""
    if isinstance(error, BaseExceptionGroup):
        return next((found for inner in error.exceptions if (found := _refusal_in(inner))), None)
    return error if isinstance(error, GatewayError) else None


async def _raw_body(request: Request) -> bytes:
    try:
        with anyio.CancelScope() as scope, cancelled_by_stop(scope):
            # Joined here, not request.body(): that keeps the raw bytes on the request for as long as the call lasts.
            return b"".join([chunk async for chunk in request.stream()])
        raise ended_by_stop("request", "no")  # its body was still on its way
    except BaseExceptionGroup as group:
        # BodySizeLimitMiddleware's refusal, as the middlewares' task groups wrapped it on its way through. Raised
        # by itself it is answered like any of the route's own errors, with its code on the span and in the log.
        refusal = _refusal_in(group)
        if refusal is None:
            raise
        raise refusal from None


async def _parsed(raw: bytes, scan: JsonScan | None) -> Any:
    """json.loads(raw), in steps when it is large and `scan` counted these very bytes."""
    if len(raw) >= LARGE_BODY_BYTES and scan is not None and scan.long_texts and scan.length == len(raw):
        try:
            return await _loads_in_steps(raw, scan.long_texts)
        except ValueError:
            pass  # not JSON, or a long text is a key, where a number cannot stand for it: json.loads says which
    return json.loads(raw)


async def read_json_object(request: Request) -> dict:
    """The request's body, a JSON object, or the 400 that says what is wrong with it."""
    raw = await _raw_body(request)
    try:
        body = await _parsed(raw, request.scope.get("state", {}).get(JSON_SCAN_STATE_KEY))
    # ValueError covers JSONDecodeError, UnicodeDecodeError and an integer past Python's 4,300-digit limit;
    # RecursionError, nesting deeper than the parser's stack. Each is the caller's body: a 400, not a 500.
    except (ValueError, RecursionError):
        raise _invalid_json() from None
    if not isinstance(body, dict):
        raise _invalid_json("The request body must be a JSON object")
    return body


async def read_chat_body(request: Request) -> dict:
    """A chat request's body, its tools and output schema within settings.max_chat_schema_bytes, and the JSON
    in its tool calls' arguments within what the body's own JSON leaves of the limits."""
    body = await read_json_object(request)
    state = request.scope.get("state", {})
    scan = state.get(JSON_SCAN_STATE_KEY) or JsonScan(max_values=settings.max_json_values,
                                                      max_depth=settings.max_json_depth)
    counted = scan.held_bytes
    await _count_arguments(body, scan)
    hold: BodyHold | None = state.get(BODY_HOLD_STATE_KEY)
    if hold is not None:  # an adapter holds the parsed arguments, texts and all, for as long as its call lasts
        hold.grow_by(scan.held_bytes - counted + _images_cut_out(body))
    _check_schemas(body)
    return body


def hold_vectors(request: Request, held: int) -> None:
    """Count the bytes `held` for the vectors a call asks for with its body: 2,048 of them are 1 to 32 MiB, asked for
    with 20 KB, and a tenant may have 30 such calls in flight. Before the call is made, so a refused one costs nothing."""
    hold: BodyHold | None = request.scope.get("state", {}).get(BODY_HOLD_STATE_KEY)
    if hold is not None:
        hold.grow_by(held)


async def let_others_run(request: Request) -> None:
    """Between two passes over a large body, let the loop go: each writes out or measures the whole of it, and
    together they held every other call for as long as all of them take."""
    scan = request.scope.get("state", {}).get(JSON_SCAN_STATE_KEY)
    if scan is not None and scan.length >= LARGE_BODY_BYTES:
        await asyncio.sleep(0)


async def _count_arguments(body: dict, scan: JsonScan) -> None:
    """Hold the JSON in the tool calls' arguments to the body's limits.

    The Claude adapter parses each string, and the SDK writes it out again,
    on the event loop: 26 MiB of small keys, one string to the body's own
    count, held it for 0.7 to 2.3 s. Their text needs no limit of its own:
    it costs what a message's does, which the byte cap bounds, and it counts
    towards the memory held.
    """
    since_let_go = 0
    for place, arguments in _tool_call_arguments(body):
        scan.begin_embedded()
        for start in range(0, len(arguments), SCAN_STEP_BYTES):
            piece = arguments[start:start + SCAN_STEP_BYTES]
            try:
                scan.feed_embedded(piece)
            except GatewayError as error:
                error.param = place
                raise
            since_let_go += len(piece)
            if since_let_go >= SCAN_STEP_BYTES:
                since_let_go = 0
                await asyncio.sleep(0)


def _tool_call_arguments(body: dict) -> Iterator[tuple[str, str]]:
    """Each tool call's place in `body` and its arguments. Nothing is validated yet: what is not a call is passed over."""
    messages = body.get("messages")
    for index, message in enumerate(messages if isinstance(messages, list) else ()):
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        for call_index, call in enumerate(calls if isinstance(calls, list) else ()):
            function = call.get("function") if isinstance(call, dict) else None
            arguments = function.get("arguments") if isinstance(function, dict) else None
            if isinstance(arguments, str):
                yield f"messages[{index}].tool_calls[{call_index}].function.arguments", arguments


def _images_cut_out(body: dict) -> int:
    """The bytes of the images sent as data URLs, which the Claude adapter holds once more: its API takes the
    data without the URL's head, so each is copied. Which provider serves the call is not known yet."""
    return sum(len(url) for url in _image_urls(body) if url.startswith("data:"))


def _image_urls(body: dict) -> Iterator[str]:
    """Each image's URL in `body`, of which nothing is validated yet."""
    messages = body.get("messages")
    for message in messages if isinstance(messages, list) else ():
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            image = part.get("image_url") if isinstance(part, dict) else None
            url = image.get("url") if isinstance(image, dict) else None
            if isinstance(url, str):
                yield url


def _check_schemas(body: dict) -> None:
    # Unlike text, schemas are walked again and again: by the validation, the budget, the cache key, the adapter.
    # Only their size is held here; a number JSON cannot write (NaN) is the request model's to refuse, by its place.
    given = [body[field] for field in ("tools", "response_format") if body.get(field) is not None]
    written = "".join(json.dumps(schemas, ensure_ascii=False, separators=(",", ":")) for schemas in given)
    size = len(written.encode(errors="surrogatepass"))
    if size > settings.max_chat_schema_bytes:
        raise GatewayError(400, f"A request's tools and response_format may hold at most "
                                f"{settings.max_chat_schema_bytes} bytes of JSON together; these hold {size}",
                           code="schemas_too_large", param="tools" if body.get("tools") else "response_format")
