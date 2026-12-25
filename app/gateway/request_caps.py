"""How many of each list one chat body may hold: checked before it is validated (PERF-13).

The body's bytes are capped before it is read (BodySizeLimitMiddleware, a
413). Within those bytes, the time validation takes grows with the number of
objects it builds: 50,001 one-letter messages (1.9 MB) were accepted, and at
the 32 MiB cap that is seconds of event-loop time, in which no other
tenant's request moves. Every list the request model turns into objects is
such a lever, not only the messages: 300,000 tools, or one assistant message
with 300,000 tool calls, each took more than a second. So the counts are
checked on the decoded JSON, before the surrogate walk and the model
validation, and a body past one of them is a 400.

Lists of plain JSON (stop words, annotations, a tool's parameters) build no
objects; what they cost is the decoding and the surrogate walk, which the
byte cap bounds.
"""
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import settings
from app.gateway.errors import GatewayError


@dataclass(frozen=True)
class _MessageList:
    """A list each message may hold, capped over all the messages together."""

    field: str
    what: str  # its name in the 400's message
    code: str
    cap: Callable[[], int]  # read at each call, so a setting changed at run time counts


_MESSAGE_LISTS = (
    _MessageList("content", "content parts", "too_many_content_parts", lambda: settings.max_chat_content_parts),
    _MessageList("tool_calls", "tool calls", "too_many_tool_calls", lambda: settings.max_chat_tool_calls),
    _MessageList("reasoning_details", "reasoning details", "too_many_reasoning_details",
                 lambda: settings.max_chat_reasoning_details),
)


def check_chat_counts(body: dict) -> None:
    """A 400 when the body holds more messages or tools, or more of a message list in all its messages, than allowed."""
    messages = body.get("messages")
    if isinstance(messages, list) and len(messages) > settings.max_chat_messages:
        raise GatewayError(400, f"A request may hold at most {settings.max_chat_messages} messages; this one holds "
                                f"{len(messages)}", code="too_many_messages", param="messages")
    tools = body.get("tools")
    if isinstance(tools, list) and len(tools) > settings.max_chat_tools:
        raise GatewayError(400, f"A request may hold at most {settings.max_chat_tools} tools; this one holds "
                                f"{len(tools)}", code="too_many_tools", param="tools")
    if not isinstance(messages, list):
        return  # validation says what is wrong with it
    for kind in _MESSAGE_LISTS:
        _check_message_list(messages, kind)


def _check_message_list(messages: list, kind: _MessageList) -> None:
    held = 0
    for message in messages:
        items = message.get(kind.field) if isinstance(message, dict) else None
        if isinstance(items, list):
            held += len(items)
    cap = kind.cap()
    if held > cap:
        raise GatewayError(400, f"A request's messages may hold at most {cap} {kind.what} in all; this one holds "
                                f"{held}", code=kind.code, param="messages")
