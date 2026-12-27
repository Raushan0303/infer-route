"""Loads a gateway process as many callers do, and reads what it cost: for the figures and the nightly load tests.

The callers are httpx2 clients: its pool, unlike httpx's, does not grow
slower with the calls it holds (app/adapters/split_pool.py), and a caller
that falls behind would be measured as the gateway.
"""
import asyncio
import os
import signal
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx2

from benchmarks.slow_provider import MODEL

ENTRY = str(Path(__file__).resolve().parent.parent / "tests" / "smoke" / "instrumented_gateway.py")
RUN = uuid.uuid4().hex  # in every prompt, so that no run is answered from another's cache


@dataclass(frozen=True)
class Answer:
    status: int  # 0: none came
    code: str | None  # the error's code
    seconds: float


class Caller:
    """One tenant's calls to one gateway (or, with no key, straight to a provider)."""

    def __init__(self, base_url: str, key: str = "") -> None:
        self._client = httpx2.AsyncClient(
            base_url=base_url, headers={"authorization": f"Bearer {key}"} if key else {}, timeout=300,
            limits=httpx2.Limits(max_connections=None))

    async def __aenter__(self) -> "Caller":
        return self

    async def __aexit__(self, *failure) -> None:
        await self._client.aclose()

    async def ask(self, prompt: str) -> Answer:
        started = time.perf_counter()
        try:
            reply = await self._client.post("/chat/completions", json={
                "model": MODEL, "max_tokens": 50, "messages": [{"role": "user", "content": f"{prompt} ({RUN})"}]})
        except httpx2.TransportError as error:  # a gateway whose loop stands still refuses connections
            return Answer(0, type(error).__name__, time.perf_counter() - started)
        code = None if reply.status_code == 200 else (reply.json().get("error") or {}).get("code")
        return Answer(reply.status_code, code, time.perf_counter() - started)


async def at_once(caller: Caller, prompts: list[str], callers: int) -> list[Answer]:
    """Every prompt, `callers` at a time: each caller asks again when it is answered."""
    waiting = iter(prompts)

    async def one() -> list[Answer]:
        return [await caller.ask(prompt) for prompt in waiting]

    return [answer for answers in await asyncio.gather(*(one() for _ in range(callers))) for answer in answers]


async def arriving(ask: Callable[[int], Awaitable[Answer]], a_second: float, calls: int) -> list[Answer]:
    """`calls` calls that arrive `a_second`, whether or not the earlier ones are answered: ask(0), ask(1), ..."""
    started, under_way = time.perf_counter(), []
    for number in range(calls):
        await asyncio.sleep(max(0.0, started + number / a_second - time.perf_counter()))
        under_way.append(asyncio.create_task(ask(number)))
    return await asyncio.gather(*under_way)


def outcomes(answers: list[Answer]) -> dict[str, int]:
    """How many of each answer: {"200": 90, "503 limits_unavailable": 2}."""
    return dict(Counter(f"{a.status} {a.code}" if a.code else str(a.status) for a in answers))


def cpu_seconds(pid: int, shared: Path) -> float:
    """The CPU a gateway started from ENTRY has used, which it writes to `shared` when it is signalled."""
    report = shared / f"cpu-{pid}"
    report.unlink(missing_ok=True)
    os.kill(pid, signal.SIGUSR1)
    deadline = time.monotonic() + 60
    while not report.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("the gateway did not report its CPU time")
        time.sleep(0.005)
    return float(report.read_text())
