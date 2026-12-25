"""POST /v1/chat/completions with "stream": true, in OpenAI's wire format.

    data: {"object": "chat.completion.chunk", ... "delta": {"role": "assistant", "content": ""}}
    data: {... "delta": {"content": "Hel"}}                     text, as it arrives
    data: {... "delta": {"reasoning_details": [...]}}           Claude's thinking, whole, before any tool call
    data: {... "delta": {"tool_calls": [{"index": 0, "id", "type", "function": {"name", "arguments": ""}}]}}
    data: {... "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\\"ci"}}]}}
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
"""
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.adapters.errors import ProviderError
from app.adapters.stream_events import (
    ReasoningDelta,
    RefusalDelta,
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
)
from app.gateway.errors import GatewayError, from_stream_failure
from app.gateway.models import FinishReason, InferRouteResponse, InferRouteUsage
from app.gateway.openai_format import usage_block
from app.routing.pricing import CallCost
from app.routing.routing_service import OpenedStream

logger = logging.getLogger("inferroute")

DONE = "data: [DONE]\n\n"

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
    # UTF-8 bytes of text, refusal and tool-call arguments sent to the client:
    # what a stream that broke off is known to have produced.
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
            "id": start.response_id or f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            # The model the reply started with, until the reply is finished
            # (answered_by): a mid-reply fallback hands the rest to another model.
            "model": start.model,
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


def _content_bytes(event: StreamEvent) -> int:
    if isinstance(event, TextDelta):
        return len(event.text.encode())
    if isinstance(event, RefusalDelta):
        return len(event.text.encode())
    if isinstance(event, ToolCallDelta):
        return len((event.arguments or "").encode()) + len((event.name or "").encode())
    return 0


class ChatCompletionStream:
    """One streamed reply: reads the provider's events and writes the client's chunks."""

    def __init__(self, opened: OpenedStream, accounting: StreamAccounting, *, include_usage: bool,
                 started_at: float):
        self._opened = opened
        self._accounting = accounting
        self._include_usage = include_usage
        self._chunks = ChunkFormatter(opened.start, include_usage=include_usage)
        self.result = StreamResult(provider_id=opened.provider_id, start=opened.start, started_at=started_at)
        self._closed = False

    async def body(self):
        """The SSE lines. Serve them with EventStreamResponse: it calls close() however they end."""
        try:
            yield self._chunks.role()
            async for event in self._opened:
                if isinstance(event, StreamEnd):
                    self.result.reply, self.result.usage_reported = event.reply, event.usage_reported
                    continue
                chunk = self._chunks.event(event)
                if chunk is not None:
                    self._content_arrived()
                    self.result.relayed_bytes += _content_bytes(event)
                    yield chunk
            yield self._closing_chunks()
            self.result.outcome = "finished"  # the last chunk went out
        except Exception as exc:
            self.result.outcome, self.result.error = "upstream_error", exc
            if not isinstance(exc, ProviderError):
                logger.exception("Stream from %s failed in the gateway", self.result.provider_id)
            elif exc.billed is not None:
                # Finished and billed, and not to be used: the provider said what it cost.
                self.result.unusable, self.result.usage_reported = exc.billed, True
            yield self._chunks.error(from_stream_failure(exc))

    async def close(self) -> None:
        """End the stream once: close the provider's side, then settle. Safe to call again."""
        if self._closed:
            return
        self._closed = True
        with anyio.move_on_after(CLOSE_TIMEOUT_S, shield=True):
            await self._opened.aclose(self.result.error)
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
