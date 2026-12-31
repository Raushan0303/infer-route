"""POST /v1/chat/completions with "stream": true, in OpenAI's wire format.

    data: {"object": "chat.completion.chunk", ... "delta": {"role": "assistant", "content": ""}}
    data: {... "delta": {"content": "Hel"}}                     text, as it arrives
    data: {... "delta": {"reasoning_details": [...]}}           Claude's thinking, whole, before any tool call
    data: {... "delta": {"tool_calls": [{"index": 0, "id", "type", "function": {"name", "arguments": ""}}]}}
    data: {... "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\\"ci"}}]}}
    data: {... "delta": {"annotations": [...]}}                 the pages OpenAI's web search cites: once, all of them
    data: {... "delta": {}, "finish_reason": "tool_calls"}      stop | length | tool_calls | content_filter
    data: {... "choices": [], "usage": {...}, "cost_usd", "x_routing"}   only with stream_options.include_usage
    data: [DONE]

Providers' own events never reach the client: adapters yield neutral events
(app/adapters/stream_events.py) and ChunkFormatter writes the chunks.

Before the first byte, a failure gets its normal HTTP status: the route
reads the provider's first event before it answers (open_stream). After it,
the status line has already said 200, so a failure arrives the OpenAI way,
as data: {"error": {...}}, and the stream ends without [DONE].

Every stream ends exactly once, however it ends (finished, failed, or the
client went away): the provider's stream is closed, and the accounting
settles the budget hold and writes usage_log, quotas and metrics with what
is known by then.

Package 6 (PAY-ONCE) adds three things:

- One task reads the provider's stream (the reader), and the body takes its
  events from a short queue. While no event comes, the body writes an SSE
  comment every stream_keepalive_s (15 s), so a proxy that closes idle
  connections does not cut a stream while the model thinks (G2). Every SSE
  client ignores a comment line.
- A client that leaves no longer ends the provider's stream. The provider
  had the request and bills the reply whether anyone reads it, so the
  reader finishes it in the background, and the stream is billed from the
  usage the provider reports, not an estimate from what was relayed
  (finish_after_client_leaves; app/gateway/call_deadline.py says the same
  for a plain call). Until then it keeps its place in the tenant's in-flight
  limit (app/gateway/in_flight.py). Shutdown gives those still running
  finishing_streams_grace_s to end, then ends the rest (drain_finishing_streams).
- A stream runs at most stream_max_s from the request's arrival. Past it the
  gateway ends it with an error event that says it may be billed. So does a
  stop of the gateway, once its time for the calls still running is over.
"""
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import (
    AnnotationsDelta,
    ReasoningDelta,
    RefusalDelta,
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
)
from app.core.config import settings
from app.core.foreign_text import REPLACEMENT_CHARACTER, writable_text
from app.core.open_calls import cancelled_by_stop
from app.gateway.errors import (
    GATEWAY_STOPPED_MAYBE_BILLED,
    STREAM_CUT_OFF_MAYBE_BILLED,
    GatewayError,
    from_stream_failure,
)
from app.gateway.models import FinishReason, InferRouteResponse, InferRouteUsage
from app.gateway.openai_format import usage_block
from app.resilience.in_flight import CallPlace
from app.routing.pricing import CallCost
from app.routing.routing_service import OpenedStream

logger = logging.getLogger("inferroute")

DONE = "data: [DONE]\n\n"
# An SSE comment: proxies see bytes, and every SSE client skips the line.
KEEPALIVE = ": keep-alive\n\n"

# Events read ahead of the client: enough to keep the provider writing while
# a chunk goes out, few enough that a slow client slows the reader down.
_READ_AHEAD = 64

# Closing a stream (the provider's side, the budget, the usage log) runs
# shielded from cancellation, so a client that leaves cannot skip it. The
# deadline keeps a hung store from holding a finished request forever; the
# budget reservation then expires on its own.
CLOSE_TIMEOUT_S = 15.0

StreamOutcome = Literal["finished", "client_closed", "upstream_error"]


def _sse(body: dict) -> str:
    return f"data: {json.dumps(body, separators=(',', ':'))}\n\n"


@dataclass
class StreamResult:
    """What a stream amounted to. The accounting reads it when the stream is over."""

    provider_id: str
    start: StreamStart
    started_at: float  # time.monotonic() when the request arrived
    first_content_at: float | None = None
    reply: InferRouteResponse | None = None  # set only when the provider finished the reply
    # A reply the provider finished, and billed, that must not reach the
    # client (it broke a strict schema, or left out text already sent): the
    # stream ends with an error, and is priced from this reply's usage.
    unusable: InferRouteResponse | None = None
    usage_reported: bool = False
    outcome: StreamOutcome = "client_closed"  # until it is known to be otherwise
    error: Exception | None = None
    # UTF-8 bytes of text, refusal and tool-call arguments in the writes that
    # went out to the client: what a stream that broke off is known to have
    # produced. A write the client left in counts nothing.
    relayed_bytes: int = 0

    @property
    def billed(self) -> InferRouteResponse | None:
        """The finished reply the provider billed for, whether the client got it or not."""
        return self.reply if self.reply is not None else self.unusable

    @property
    def usage(self) -> InferRouteUsage:
        """The usage the provider reported: the whole reply's, or what it had counted when the stream broke off."""
        if self.billed is not None:
            return self.billed.usage
        return self.start.usage or InferRouteUsage(input_tokens=0, output_tokens=0)

    @property
    def finish_reason(self) -> FinishReason | None:
        return self.reply.finish_reason if self.reply is not None else None

    @property
    def time_to_first_token_s(self) -> float | None:
        if self.first_content_at is None:
            return None
        return self.first_content_at - self.started_at


class StreamAccounting(Protocol):

    def summary(self, result: StreamResult) -> tuple[CallCost, dict]:
        """The finished reply's cost and x_routing block, for the usage chunk."""
        ...

    async def settle(self, result: StreamResult) -> None:
        """Charge, count and log the stream, however it ended. Never raises."""
        ...


class ChunkFormatter:
    """chat.completion.chunk objects for one reply: one id and one created time throughout."""

    def __init__(self, start: StreamStart, *, include_usage: bool):
        self._base = {
            "id": writable_text(start.response_id) or f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            # The model the reply started with, until the reply is finished
            # (answered_by): a mid-reply fallback hands the rest to another model.
            "model": writable_text(start.model),
        }
        # With include_usage, OpenAI puts "usage": null on every chunk but the last.
        self._include_usage = include_usage

    def role(self) -> str:
        return self._delta({"role": "assistant", "content": ""})

    def answered_by(self, model: str) -> None:
        """The model that answered, named by every chunk from here on (the finish and usage chunks)."""
        if model:
            self._base["model"] = model

    def event(self, event: StreamEvent) -> str | None:
        """The chunk for one content event; None for an event that has none."""
        if isinstance(event, TextDelta):
            return self._delta({"content": event.text})
        if isinstance(event, ToolCallDelta):
            return self._delta({"tool_calls": [self._tool_call(event)]})
        if isinstance(event, RefusalDelta):
            return self._delta({"refusal": event.text})
        if isinstance(event, AnnotationsDelta):
            return self._delta({"annotations": [a.model_dump(mode="json") for a in event.annotations]})
        if isinstance(event, ReasoningDelta):
            return self._delta({"reasoning_details": [d.model_dump(mode="json", exclude_none=True)
                                                      for d in event.details]})
        return None

    def finish(self, finish_reason: FinishReason) -> str:
        return self._chunk([{"index": 0, "delta": {}, "finish_reason": finish_reason}])

    def usage(self, usage: dict | None, cost_usd: float | None, routing: dict) -> str:
        return _sse({**self._base, "choices": [], "usage": usage, "cost_usd": cost_usd, "x_routing": routing})

    @staticmethod
    def error(error: GatewayError) -> str:
        return _sse({"error": error.body()["error"]})

    @staticmethod
    def _tool_call(event: ToolCallDelta) -> dict:
        if event.id is None:
            return {"index": event.index, "function": {"arguments": event.arguments}}
        return {"index": event.index, "id": event.id, "type": "function",
                "function": {"name": event.name or "", "arguments": event.arguments}}

    def _delta(self, delta: dict) -> str:
        return self._chunk([{"index": 0, "delta": delta, "finish_reason": None}])

    def _chunk(self, choices: list[dict]) -> str:
        body = {**self._base, "choices": choices}
        if self._include_usage:
            body["usage"] = None
        return _sse(body)


class _WholeLetters:
    """A stream's texts with no letter cut in two (SK3-2).

    JSON writes an emoji as two halves ("\\ud83d\\ude00"), and a provider may
    end a chunk between them. Neither half can be written, so a good answer
    ended in "The gateway failed while streaming the reply". A first half now
    waits for the next piece of its text; a half that never gets its other
    one goes out as U+FFFD, as in a plain reply.
    """

    def __init__(self) -> None:
        self._waiting: dict[int | str, str] = {}  # a first half, by the text it ends: "text", "refusal", a call's index

    def in_event(self, event: StreamEvent) -> StreamEvent | None:
        """`event` with whole letters only; None when it held nothing else."""
        if isinstance(event, TextDelta):
            text = self._joined("text", event.text)
            return TextDelta(text) if text else None
        if isinstance(event, RefusalDelta):
            text = self._joined("refusal", event.text)
            return RefusalDelta(text) if text else None
        if isinstance(event, ToolCallDelta):
            arguments = self._joined(event.index, event.arguments)
            begins = event.id is not None
            return replace(event, arguments=arguments) if arguments or begins else None
        return event

    def left_over(self) -> list[StreamEvent]:
        """What ends the texts whose last half never got its other one."""
        waiting, self._waiting = self._waiting, {}
        return [TextDelta(REPLACEMENT_CHARACTER) if place == "text"
                else RefusalDelta(REPLACEMENT_CHARACTER) if place == "refusal"
                else ToolCallDelta(index=int(place), arguments=REPLACEMENT_CHARACTER) for place in waiting]

    def _joined(self, place: int | str, piece: str) -> str:
        text = self._waiting.pop(place, "") + piece
        if text and "\ud800" <= text[-1] <= "\udbff":
            self._waiting[place] = text[-1]
            text = text[:-1]
        return writable_text(text)


def _content_bytes(event: StreamEvent) -> int:
    if isinstance(event, TextDelta):
        return len(event.text.encode())
    if isinstance(event, RefusalDelta):
        return len(event.text.encode())
    if isinstance(event, ToolCallDelta):
        return len((event.arguments or "").encode()) + len((event.name or "").encode())
    return 0


class _Ended:
    """The reader's last item: the provider's stream ended (error None) or failed."""

    def __init__(self, error: Exception | None = None):
        self.error = error


# Streams finishing after their clients left, kept here so none is collected
# mid-way, and so shutdown can end them (stop_finishing_streams).
_finishing: set[asyncio.Task] = set()
# Streams whose books are being written (ChatCompletionStream._end). A stop waits for them and ends none.
_ending: set[asyncio.Task] = set()


class ChatCompletionStream:
    """One streamed reply: a reader takes the provider's events, the body writes the client's chunks."""

    def __init__(self, opened: OpenedStream, accounting: StreamAccounting, *, include_usage: bool,
                 started_at: float, keepalive_s: float | None = None, max_s: float | None = None,
                 finish_after_client_leaves: bool | None = None, place: CallPlace | None = None):
        self._opened = opened
        self._accounting = accounting
        self._place = place  # the call's place in its tenant's in-flight limit
        self._include_usage = include_usage
        self._chunks = ChunkFormatter(opened.start, include_usage=include_usage)
        self._letters = _WholeLetters()
        self._unsent_bytes = 0  # of content in the write that is going out
        self.result = StreamResult(provider_id=opened.provider_id, start=opened.start, started_at=started_at)
        self._closed = False
        self._keepalive_s = settings.stream_keepalive_s if keepalive_s is None else keepalive_s
        self._max_s = settings.stream_max_s if max_s is None else max_s
        self._finish_after_client_leaves = (settings.finish_after_client_leaves if finish_after_client_leaves
                                            is None else finish_after_client_leaves)
        self._events: asyncio.Queue = asyncio.Queue(maxsize=_READ_AHEAD)
        self._reader: asyncio.Task | None = None
        self._read_error: Exception | None = None  # how the provider's stream failed, if it did
        # The body ended by itself (the provider's stream ended or failed, or
        # the gateway failed): not a client that left, so nothing is finished
        # in the background.
        self._body_ended = False
        self._client_gone = False

    async def body(self):
        """The SSE lines. Serve them with EventStreamResponse: it calls close() however they end."""
        self._start_reading()
        try:  # the server takes the next chunk once the one before is written, so what follows a yield is sent
            yield self._chunks.role()
            last_write = time.monotonic()
            while True:
                item = await self._next(last_write)
                if item is None:  # silence for keepalive_s: a comment, so idle proxies keep the stream
                    yield KEEPALIVE
                    last_write = time.monotonic()
                    continue
                chunks, ended = self._ready_chunks(item)
                if chunks:
                    yield chunks
                    self._count_as_relayed()
                    last_write = time.monotonic()
                if ended is not None:
                    self._body_ended = True
                    if ended.error is not None:
                        raise ended.error
                    break
            left_over = "".join(self._content_chunk(event) or "" for event in self._letters.left_over())
            self._count_as_relayed()  # now: the usage chunk of this write states the cost, and the bill must be the same
            yield left_over + self._closing_chunks()
            self.result.outcome = "finished"  # the last chunk went out
        except Exception as exc:
            self._body_ended = True
            self.result.outcome, self.result.error = "upstream_error", exc
            if not isinstance(exc, ProviderError):
                logger.exception("Stream from %s failed in the gateway", self.result.provider_id)
            elif exc.billed is not None:
                # Finished and billed, and not to be used: the provider said what it cost.
                self.result.unusable, self.result.usage_reported = exc.billed, exc.billed.usage.reported
            yield self._chunks.error(from_stream_failure(exc))

    def _ready_chunks(self, item: StreamEvent | _Ended) -> tuple[str, _Ended | None]:
        """The chunks of `item` and of every event waiting behind it, for one write; and the stream's end, once it is there.

        Chunks wait only when the process or the client is behind. Written one by one they cost
        most of what they cost on time, so a process that fell behind stayed behind (PERF-R3-STREAMS).
        """
        chunks: list[str] = []
        while not isinstance(item, _Ended):
            try:
                chunks.append(self._content_chunk(self._letters.in_event(item)) or "")
            except Exception as exc:  # what came before it still goes out
                return "".join(chunks), _Ended(exc)
            if self._events.empty():
                return "".join(chunks), None
            item = self._events.get_nowait()
        return "".join(chunks), item

    def _content_chunk(self, event: StreamEvent | None) -> str | None:
        """The chunk for one content event, whose bytes count once it is written; None when there is nothing to send."""
        chunk = self._chunks.event(event) if event is not None else None
        if event is None or chunk is None:
            return None
        self._content_arrived()
        self._unsent_bytes += _content_bytes(event)
        return chunk

    def _count_as_relayed(self) -> None:
        self.result.relayed_bytes += self._unsent_bytes
        self._unsent_bytes = 0

    async def _next(self, last_write: float) -> StreamEvent | _Ended | None:
        """The reader's next item; None when keepalive_s passed since the last write with nothing to send."""
        if self._keepalive_s <= 0:
            return await self._events.get()
        wait = max(0.0, last_write + self._keepalive_s - time.monotonic())
        try:
            # A get() cancelled by the timeout takes nothing from the queue.
            return await asyncio.wait_for(self._events.get(), wait)
        except TimeoutError:
            return None

    def _start_reading(self) -> None:
        if self._reader is None:
            self._reader = asyncio.get_running_loop().create_task(self._read())

    async def _read(self) -> None:
        """Read the provider's stream to its end, the stream's limit, or a failure; hand each event to the body.

        The one place the provider's stream is read after it started, so a
        client that leaves does not stop it: once the body is gone, the
        events are only recorded (the reply, for the bill), not queued.
        """
        ended = _Ended()
        try:
            # A stream whose client left reads on through a stop: it has a time of its own (drain_finishing_streams).
            with anyio.CancelScope() as scope, cancelled_by_stop(scope, unless=lambda: self._client_gone):
                async with asyncio.timeout(self.result.started_at + self._max_s - time.monotonic()):
                    async for event in self._opened:
                        if isinstance(event, StreamEnd):
                            self.result.reply, self.result.usage_reported = event.reply, event.usage_reported
                            continue
                        await self._hand_over(event)
            if scope.cancelled_caught and self.result.reply is None:
                ended = _Ended(self._ended_by_the_stop())
        except TimeoutError:
            ended = _Ended(self._past_the_limit())
        except Exception as exc:  # the body turns it into the error event
            ended = _Ended(exc)
        self._read_error = ended.error
        await self._hand_over(ended)

    async def _hand_over(self, item: StreamEvent | _Ended) -> None:
        if not self._client_gone:
            await self._events.put(item)

    def _past_the_limit(self) -> ProviderError:
        # The gateway's limit, not the provider's failure: the breaker is not
        # charged (provider_answered), and the error event says it may be billed.
        return ProviderError(self.result.provider_id, FailureKind.PROVIDER, 504,
                             f"the stream ran past the gateway's limit of {self._max_s:g} s for one stream",
                             error_type="upstream_error", code=STREAM_CUT_OFF_MAYBE_BILLED, provider_answered=True)

    def _ended_by_the_stop(self) -> ProviderError:
        # As above: the gateway's doing, not the provider's.
        return ProviderError(self.result.provider_id, FailureKind.PROVIDER, 504,
                             "the gateway stopped (a deploy or a restart) before the reply was finished",
                             error_type="upstream_error", code=GATEWAY_STOPPED_MAYBE_BILLED, provider_answered=True)

    async def close(self) -> None:
        """End the stream once: close the provider's side, then settle. Safe to call again.

        When the body ended before the provider's stream did (the client went
        away), the provider is still writing a reply it will bill: the stream
        is finished in the background and settled from that reply's usage,
        unless finish_after_client_leaves is off.
        """
        if self._closed:
            return
        self._closed = True
        if self._body_ended:
            # The reader is done when it handed the body its last item. It still
            # runs only when the gateway failed in the body: the stream ends
            # there, so it is stopped, which closes the provider's stream.
            await self._end()
            return
        self._client_gone = True
        while not self._events.empty():  # a reader waiting for room gets it, then queues nothing more
            self._events.get_nowait()
        if not self._finish_after_client_leaves:
            await self._end()
            return
        self._start_reading()  # a client gone before the body started: read it now
        task = asyncio.get_running_loop().create_task(self._finish())
        _finishing.add(task)
        task.add_done_callback(_finishing.discard)
        if self._place is not None:
            # The provider still writes for this tenant: its place is free when that ends, not at the
            # hang-up. By callback, so that it is given back however the task ends.
            place = self._place
            place.hold()
            task.add_done_callback(lambda _: place.release())

    async def _stop_reading(self) -> None:
        if self._reader is not None and not self._reader.done():
            self._reader.cancel()
        if self._reader is not None:
            await asyncio.gather(self._reader, return_exceptions=True)

    async def _finish(self) -> None:
        assert self._reader is not None  # close() started it
        try:
            await self._reader
        finally:  # also when shutdown cancels it: the books are written with what is known
            await self._end()

    async def _end(self) -> None:
        """Close the provider's side and write the books, whatever happens to the request meanwhile.

        In a task of its own: anyio's shield keeps out the cancel of a scope,
        but not one of the task itself, which a server made to stop sends to
        every request. It lost the row and the place of a stream whose books
        were half written.
        """
        ending = asyncio.get_running_loop().create_task(self._close_and_settle())
        _ending.add(ending)
        ending.add_done_callback(_ending.discard)
        await asyncio.shield(ending)

    async def _close_and_settle(self) -> None:
        await self._stop_reading()
        with anyio.move_on_after(CLOSE_TIMEOUT_S):
            await self._opened.aclose(self.result.error or self._read_error)
            try:
                await self._accounting.settle(self.result)
            except Exception:
                logger.exception("Settling a stream from %s failed", self.result.provider_id)

    def _content_arrived(self) -> None:
        if self.result.first_content_at is None:
            self.result.first_content_at = time.monotonic()

    def _closing_chunks(self) -> str:
        """finish_reason, the usage chunk when asked for, and [DONE]: sent together, so all or none arrive."""
        reply = self.result.reply
        if reply is None:
            raise ProviderError.unavailable(self.result.provider_id, "the stream ended without a reply")
        self._chunks.answered_by(reply.model)
        closing = self._chunks.finish(reply.finish_reason)
        if self._include_usage:
            cost, routing = self._accounting.summary(self.result)
            usage = usage_block(reply) if self.result.usage_reported else None
            closing += self._chunks.usage(usage, cost.usd, routing)
        return closing + DONE


def _here(tasks: set[asyncio.Task]) -> set[asyncio.Task]:
    """Those of this event loop (a test's loop that closed may have left its own)."""
    loop = asyncio.get_running_loop()
    return {task for task in tasks if task.get_loop() is loop}


async def finishing_streams_done(timeout_s: float | None = None) -> None:
    """Until every stream finishing after its client left has settled, or `timeout_s` passed."""
    tasks = _here(_finishing | _ending)
    if tasks:
        await asyncio.wait(tasks, timeout=timeout_s)


async def drain_finishing_streams(grace_s: float) -> None:
    """At shutdown, first of all: give the streams finishing after their clients left `grace_s` to end.

    Each one that ends in time is billed from the usage its provider
    reported; the rest are ended (stop_finishing_streams) and settle with
    what they know. Either way the books are written before the provider
    clients, Redis and Postgres close.
    """
    await finishing_streams_done(grace_s)
    await stop_finishing_streams()


async def stop_finishing_streams() -> None:
    """At shutdown: end the streams still finishing after their clients left.

    Cancelling one cancels its reader, which closes the provider's stream;
    the stream then settles with what it knows, as one cut off part-way.
    Books that are being written are waited for, not cut off.
    """
    tasks = _here(_finishing)
    await asyncio.sleep(0)  # a task cancelled before its first step never runs: its books would not be written
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    ending = _here(_ending)
    if ending:
        await asyncio.wait(ending)


class EventStreamResponse(StreamingResponse):
    """An SSE response that closes its ChatCompletionStream once the response is over, however it ended.

    The one place close() runs, so it runs exactly once: after the last chunk
    went out (the client has its whole reply before the books are written,
    and a slow store never delays it), after a failure, when the client went
    away mid-chunk (Starlette abandons the body at a yield), and when it left
    before the body started (a body never started has no finally to run).
    """

    def __init__(self, stream: ChatCompletionStream, headers: dict[str, str]):
        super().__init__(stream.body(), media_type="text/event-stream", headers=headers)
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    # Unwind a body left at a yield now, not whenever it is collected.
                    await self.body_iterator.aclose()
                except RuntimeError as e:  # it is unwinding already
                    logger.debug("Stream body still running at close: %s", e)
                await self._stream.close()
