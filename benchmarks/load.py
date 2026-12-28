"""Loads a gateway process as many callers do, and reads what it cost: for the figures and the nightly load tests.

The callers are httpx2 clients: its pool, unlike httpx's, does not grow
slower with the calls it holds (app/adapters/split_pool.py), and a caller
that falls behind would be measured as the gateway.
"""
import asyncio
import json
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


@dataclass(frozen=True)
class Written:
    """A "write" reply (benchmarks/slow_provider.py) as its caller got it."""
    status: int  # 0: the connection broke
    whole: bool  # every piece of text, in order, and [DONE] when it was streamed
    first_piece_s: float  # from the request
    late_s: list[float]  # each piece of a stream, against the one that came soonest for its place


class _Reply(asyncio.Protocol):
    """One request and its reply on a connection of its own, read with as little CPU as can be."""

    def __init__(self, request: bytes) -> None:
        self._request, self._rest = request, b""
        self.done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.lines: list[tuple[float, bytes]] = []  # (when it came, a line of the head or the body)

    def connection_made(self, transport) -> None:
        transport.write(self._request)

    def data_received(self, data: bytes) -> None:
        now = time.perf_counter()
        *lines, self._rest = (self._rest + data).split(b"\n")
        self.lines += [(now, line) for line in lines]

    def connection_lost(self, error: Exception | None) -> None:
        self.lines.append((time.perf_counter(), self._rest))
        if not self.done.done():
            self.done.set_result(None)


async def write(port: int, key: str, model: str, *, pieces: int, gap_ms: float, stream: bool, number: str) -> Written:
    """Have the gateway on `port` pass on a reply of `pieces` pieces of text, one every `gap_ms`."""
    body = json.dumps({"model": model, "max_tokens": 2 * pieces, "stream": stream, "messages": [
        {"role": "user", "content": f"write {pieces} {gap_ms} {number} ({RUN})"}]}).encode()
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nhost: gateway\r\nconnection: close\r\nauthorization: Bearer {key}"
            f"\r\ncontent-type: application/json\r\ncontent-length: {len(body)}\r\n\r\n").encode()
    asked = time.perf_counter()
    try:
        _, reply = await asyncio.get_running_loop().create_connection(lambda: _Reply(head + body), "127.0.0.1", port)
    except OSError:
        return Written(0, False, 0.0, [])
    await asyncio.wait_for(reply.done, 300)
    lines = reply.lines
    status = int(lines[0][1].split()[1]) if lines[0][1].startswith(b"HTTP/") else 0
    if stream:
        came = [(at, json.loads(line[len(b"data: "):])) for at, line in lines if line.startswith(b"data: {")]
        texts = [(at, choice["delta"].get("content") or "") for at, event in came for choice in event.get("choices", [])]
        ended = any(line.startswith(b"data: [DONE]") for _, line in lines)
    else:
        texts = [(at, json.loads(line)["choices"][0]["message"]["content"]) for at, line in lines
                 if line.startswith(b'{"') and status == 200]
        ended = True
    words = [(at, word) for at, text in texts for word in text.split()]
    whole = ended and [word for _, word in words] == [f"w{piece}" for piece in range(pieces)]
    on_time = [at - piece * gap_ms / 1000 for piece, (at, _) in enumerate(words)] if stream else []
    return Written(status, whole, words[0][0] - asked if words else 0.0, [at - min(on_time) for at in on_time])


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
