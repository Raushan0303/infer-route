"""The calls this process is serving, so that a stop ends them itself and waits until their books are kept.

A deploy stops the process while calls run. The server gives them a while,
then cancels them, and all its caller got of a cancelled call was a bare text
500: no request id, no X-InferRoute-Billed, no x-should-retry. The OpenAI SDK
repeats a 500 by itself, at another instance, and the tenant paid twice. The
cancel also fell into the call's bookkeeping, so its usage row could be
missing until a gateway ran again on the same volume.

So the entrypoint (app/serve.py) ends the calls itself, a moment before the
server would. A call marks the places where it waits for a provider, a tool
server or its client (cancelled_by_stop): end() cancels it there, and there
only, as its deadline passing does, so what comes after the wait, the books
and the reply, runs in peace. What waits anywhere else (a slow Postgres)
is left to the server's own cancel, and StopMiddleware
(app/gateway/middleware.py) writes its reply.
"""
import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import anyio


class StopMark:
    """Whether the stop is what cancelled a marked scope (and not its deadline, or its client)."""

    fired = False


class OpenCalls:

    def __init__(self) -> None:
        self.ended = False
        self._open = 0
        self._waits: dict[StopMark, Callable[[], None]] = {}

    def begin(self) -> None:
        """The process starts to serve (one that served before, in a test, was stopped)."""
        self.ended = False

    @contextmanager
    def serving(self) -> Iterator[None]:
        """One call, from its first byte to its last book."""
        self._open += 1
        token = _serving.set(self)
        try:
            yield
        finally:
            _serving.reset(token)
            self._open -= 1

    def end(self) -> int:
        """End every call where it waits, and each one that would wait from now on. How many were waiting."""
        self.ended = True
        waits = list(self._waits.values())
        for cancel in waits:
            cancel()
        return len(waits)

    async def finished(self) -> None:
        """Until no call is open."""
        while self._open:  # noqa: ASYNC110
            await asyncio.sleep(0.02)

    @contextmanager
    def _waiting(self, mark: StopMark, cancel: Callable[[], None]) -> Iterator[None]:
        self._waits[mark] = cancel
        try:
            if self.ended:
                cancel()
            yield
        finally:
            del self._waits[mark]


# A call's tasks inherit it, so a wait marked anywhere in the call is its own process's.
_serving: ContextVar[OpenCalls | None] = ContextVar("inferroute_open_calls", default=None)


def stop_has_ended_calls() -> bool:
    """Whether the calls of this process were ended: a request must not go out to a provider any more."""
    calls = _serving.get()
    return calls is not None and calls.ended


@contextmanager
def cancelled_by_stop(scope: anyio.CancelScope, *, unless: Callable[[], bool] = lambda: False) -> Iterator[StopMark]:
    """The wait inside, which a stop cancels through `scope` (at once, when the calls were ended before it began).

    `unless`: asked at that moment, says the wait may go on. Outside a call, nothing cancels it.
    """
    mark, calls = StopMark(), _serving.get()

    def cancel() -> None:
        if not scope.cancel_called and not unless():
            mark.fired = True
            scope.cancel()

    if calls is None:
        yield mark
        return
    with calls._waiting(mark, cancel):
        yield mark
