"""What an adapter's stream() yields: provider-neutral events, in this order.

    StreamStart     exactly once, first. The provider accepted the call and the
                    reply has begun. Nothing has reached the client before it,
                    so up to this event the gateway may still fail over.
    StillWriting    the provider wrote something that is not passed on, or not
                    yet: thinking, a tool's input. Goes no further than routing
    TextDelta       answer text, as it arrives
    ToolCallDelta   a tool call: its id and name first, then its arguments in pieces
    RefusalDelta    the provider declined; the text says why
    ReasoningDelta  the reply's reasoning, whole, once it is known which of it
                    the client may send back (before the tool calls)
    AnnotationsDelta  the web pages the text cites (OpenAI's web search): at most
                    once, all of them, just before the end of a finished reply
    StreamEnd       exactly once, last: the whole reply, as complete() returns it

The gateway turns these into OpenAI chat.completion.chunk objects
(app/gateway/streaming.py), so no provider's own wire format reaches a client.
An adapter raises ProviderError for every failure, before StreamStart or after.
"""
from dataclasses import dataclass

from app.gateway.models import Annotation, InferRouteResponse, InferRouteUsage, ReasoningDetail


@dataclass(frozen=True)
class StreamStart:
    response_id: str
    model: str  # the model answering, as the provider names it when the reply starts
    # What the provider has counted so far (Anthropic reports the input when
    # the reply starts). The usage of a stream that never finishes.
    usage: InferRouteUsage | None = None


@dataclass(frozen=True)
class StillWriting:
    """Tells the breakers a provider at work from one that has stalled. A ping or a comment makes none (silence.py)."""


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallDelta:
    """One piece of a tool call. The first piece of each call carries its id and name."""

    index: int  # the call's position among this reply's tool calls
    arguments: str = ""
    id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class RefusalDelta:
    text: str


@dataclass(frozen=True)
class AnnotationsDelta:
    annotations: list[Annotation]


@dataclass(frozen=True)
class ReasoningDelta:
    details: list[ReasoningDetail]


@dataclass(frozen=True)
class StreamEnd:
    reply: InferRouteResponse
    # False when the provider sent no usage that can be read (an OpenAI-compatible
    # server that ignores stream_options): the reply's token counts are then zeros, not facts.
    usage_reported: bool = True


StreamEvent = StreamStart | StillWriting | TextDelta | ToolCallDelta | AnnotationsDelta | RefusalDelta | ReasoningDelta | StreamEnd
