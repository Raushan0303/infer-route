"""How long the event loop was held: the most CPU time one step of it took.

    await steps.begin()
    ...  # what is measured
    assert await steps.longest_s() < 0.5

CPU time and not the clock: a busy machine does not change it much.
tests/conftest.py registers this module as a plugin, so any test can ask for `steps`.
"""
import asyncio
import time

import pytest


class LoopSteps:
    def __init__(self) -> None:
        self.seen_s = 0.0

    async def begin(self) -> None:
        await asyncio.sleep(0)  # what the test did up to here is not measured
        self.seen_s = 0.0

    async def longest_s(self) -> float:
        await asyncio.sleep(0)  # a step counts once it is over, and the last one is still running
        return self.seen_s


@pytest.fixture
def steps(monkeypatch) -> LoopSteps:
    measured = LoopSteps()
    run = asyncio.events.Handle._run

    def timed(handle):
        began = time.thread_time()
        try:
            return run(handle)
        finally:
            measured.seen_s = max(measured.seen_s, time.thread_time() - began)

    monkeypatch.setattr(asyncio.events.Handle, "_run", timed)
    return measured
