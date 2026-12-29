"""An event loop whose time passes only when nothing is left to run, for simulations (SK3-ROUTE-1).

Two minutes of calls, waits and retries take as long as their Python does, and go the same way on every
machine: nothing sleeps, and a slow machine moves no event before another. Work handed to a thread is done on
the loop, and takes no time. Only for code that waits on the loop alone: a real socket, or a thread of
somebody's own, would find that hours had passed.

    elapsed = run_in_virtual_time(scenario())   # inside: asyncio.sleep(), asyncio.get_running_loop().time()
"""
import asyncio
import selectors
from collections.abc import Callable, Coroutine
from typing import Any


class _SkippingSelector(selectors.DefaultSelector):
    """Where the loop would sleep until its next timer, the time moves there instead."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 1_000.0

    def select(self, timeout: float | None = None):
        ready = super().select(0)
        if timeout is None and not ready:
            raise RuntimeError("nothing left to run, and no timer to wait for: the simulation is stuck")
        if not ready:
            self.now += timeout or 0
        return ready


class _VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._skipping = _SkippingSelector()
        super().__init__(self._skipping)

    def time(self) -> float:
        return self._skipping.now

    def run_in_executor(self, executor: Any, func: Callable[..., Any], *args: Any) -> asyncio.Future:
        """Here, at the loop's next turn, and in no thread: the time would run on ahead of one (Claude's client asks its
        platform in one). Nor could the loop close: it waits for its threads, on Python 3.11 with no timer to skip to."""
        done = self.create_future()

        def work() -> None:
            if done.cancelled():
                return
            try:
                done.set_result(func(*args))
            except Exception as error:
                done.set_exception(error)

        self.call_soon(work)
        return done


def stall(seconds: float) -> None:
    """The code that runs now holds the loop for `seconds`: what falls due meanwhile runs late."""
    loop = asyncio.get_running_loop()
    assert isinstance(loop, _VirtualTimeLoop)
    loop._skipping.now += seconds


def run_in_virtual_time(scenario: Coroutine[Any, Any, Any]) -> Any:
    with asyncio.Runner(loop_factory=_VirtualTimeLoop) as runner:
        return runner.run(scenario)
