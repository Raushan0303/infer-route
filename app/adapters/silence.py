"""How long a provider may send signs of life and nothing else (ROUTE-C2).

The read timeout is the longest wait for the next byte. A Claude that stalls
goes on sending pings, and some OpenAI-compatible servers send comments, empty
chunks or blank lines, so every byte came in time: each call waited for its
whole deadline, a stream for up to stream_max_s, and no breaker heard of it.

So the wait for the next event that says something has a limit too, and past
it the call ends as one whose read timed out: a 504 that may be billed, never
sent again, counted on the breakers. The limit is twice the model's read
timeout (240 s by default), which an operator sets per model.

A model at work out of sight is not stalled, and Claude says when it may be.
Reasoning is not shown by default, a tool's input is held back until a whole
parameter is written (minutes, for a file), and output that must match a
schema is checked before it is sent (claude-api reference,
shared/tool-use-concepts.md and shared/model-migration.md). In all that time
it sends pings, up to 30 s apart, or empty thinking deltas, which count as
something said. There the limit is UNSEEN_WORK_S, if that is longer.
"""
import asyncio
from collections.abc import AsyncIterator
from typing import Any

from app.resilience.timeouts import ReadTimeouts

SILENCE_PER_READ_TIMEOUT = 2.0
# 15 min: the reference calls a single request of that length normal for a hard task, and that is all of its blocks.
UNSEEN_WORK_S = 900.0


class WentSilent(Exception):
    """Nothing but signs of life for longer than the limit."""


def silence_limit_s(timeouts: ReadTimeouts, model: str) -> float:
    return SILENCE_PER_READ_TIMEOUT * timeouts.for_model(model)


class Silence:
    """The time since a provider last said something, for a reader that sees the signs of life itself.

    Needs no timer: while bytes come, each is a moment to look; when none do, the read timeout ends the call.
    """

    def __init__(self, limit_s: float):
        self._limit_s = limit_s
        self._clock = asyncio.get_running_loop().time
        self._since = self._clock()

    def heard(self, something: bool) -> None:
        """More arrived, and said `something` or was a sign of life. Raises WentSilent past the limit."""
        now = self._clock()
        if something:
            self._since = now
        elif now - self._since >= self._limit_s:
            raise WentSilent


class ClaudeEvents:
    """The events of an SDK message stream, each within its limit of the one before. The SDK drops the pings.

    `checked`: the reply must match a schema, so Claude may write it unseen in any block.
    """

    def __init__(self, stream: AsyncIterator[Any], limit_s: float, *, checked: bool):
        self._events = aiter(stream)
        self._limit_s = limit_s
        self._checked = checked
        self._begun = False
        self._block: str | None = None  # the type of the block open now

    def __aiter__(self) -> "ClaudeEvents":
        return self

    async def __anext__(self) -> Any:
        try:
            async with asyncio.timeout(self.limit_s):
                event = await anext(self._events)
        except TimeoutError:
            raise WentSilent from None
        if event.type == "message_start":
            self._begun = True
        elif event.type == "content_block_start":
            self._block = event.content_block.type
        elif event.type == "content_block_stop":
            self._block = None
        return event

    @property
    def limit_s(self) -> float:
        """The longest wait for the next event, by what Claude is doing."""
        unseen = self._begun and self._checked or self._block not in (None, "text")
        return max(self._limit_s, UNSEEN_WORK_S) if unseen else self._limit_s
