"""A caller's strict JSON schema, checked in a process with a time limit (WIRE-P1).

The check used to run on the event loop: a pattern such as ^(a+)+$ and a
29-character reply froze every tenant for seconds, and each further
character doubled it. SchemaChecker hands the work to a few worker processes
(app/adapters/schema_worker.py), and kills the one whose job overruns.

A worker is started when the first strict schema needs it, and kept: a check
then costs a round trip over a pipe. Each caller has one job running at a
time, so one tenant's slow schemas take turns with each other, and cannot
hold every worker against the rest. Nor can several, for long: callers whose
last check was killed wait behind everyone else and leave them a worker, until
one of their checks ends in time (WIRE-N2). A check that waits too long for its
turn before a call is given up, since nothing is lost yet. After the call it
waits on, as the reply is paid for.
"""
import asyncio
import hashlib
import json
import logging
import os
import sys
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

logger = logging.getLogger("inferroute")

DEFAULT_LIMIT_S = 2.0
DEFAULT_WORKERS = 2
# Importing the validator takes about 0.2 s; a loaded machine takes longer. Not counted in a job's limit.
_START_LIMIT_S = 30.0
_CLOSE_WAIT_S = 5.0
# The longest a check waits for its turn before the call is paid for: as long as a call waits for a connection.
_WAIT_LIMIT_S = 5.0
# Schemas known to run, by digest: an agent sends the same strict tools on every turn, and checking a schema
# takes about 2 ms.
_KNOWN_SCHEMAS = 1024
_KNOWN_SLOW_CALLERS = 1024
# All the worker gets of the gateway's environment, which holds provider keys: where a Python built with a
# shared library finds it.
_PASSED_ON = ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")

_ROOT = str(Path(__file__).resolve().parents[2])
# -I: no PYTHONPATH, no user site and no current directory, so nothing but this code is imported.
_COMMAND = (sys.executable, "-I", "-c",
            "import sys; sys.path.append(sys.argv[1]); from app.adapters.schema_worker import main; "
            "main(float(sys.argv[2]))")


class SchemaCheckFailed(Exception):
    """The check gave no verdict: it ran past its limit, or the validator raised. `str()` says which."""


class SchemaCheckUnavailable(Exception):
    """No worker could be started, or none came free in time: the gateway's own trouble, whatever the schema."""


def _encoded(value: object) -> bytes:
    try:
        return json.dumps(value).encode()
    except RecursionError:
        raise SchemaCheckFailed("the schema nests too deep") from None


def _digest(schema: dict) -> bytes:
    return hashlib.sha256(_encoded(schema)).digest()


class _Worker:
    """One worker process, answering one job at a time."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process

    @classmethod
    async def start(cls, limit_s: float) -> "_Worker":
        """A worker that said it is ready. Its own alarm is well past the limit the gateway kills it at."""
        try:
            process = await asyncio.create_subprocess_exec(
                *_COMMAND, _ROOT, str(limit_s * 2 + 1), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                env={name: os.environ[name] for name in _PASSED_ON if name in os.environ},
                start_new_session=True)  # a Ctrl-C at the terminal is the gateway's to handle
        except OSError as error:
            raise SchemaCheckUnavailable(f"the schema worker did not start: {type(error).__name__}") from error
        worker = cls(process)
        try:
            async with asyncio.timeout(_START_LIMIT_S):
                await worker._read()
        except BaseException as error:
            worker.kill()
            if isinstance(error, (TimeoutError, OSError, ValueError)):
                raise SchemaCheckUnavailable("the schema worker did not start") from error
            raise
        return worker

    @property
    def alive(self) -> bool:
        return self._process.returncode is None

    async def ask(self, job: bytes) -> dict:
        assert self._process.stdin is not None
        self._process.stdin.write(job)
        await self._process.stdin.drain()
        return await self._read()

    async def _read(self) -> dict:
        assert self._process.stdout is not None
        return json.loads(await self._process.stdout.readline())  # a worker that died sends b"": a ValueError

    def kill(self) -> None:
        if self.alive:
            try:
                self._process.kill()
            except ProcessLookupError:
                pass  # it ended by itself just now

    async def ended(self) -> None:
        await self._process.wait()


class _Slots:
    """The workers' places, given out in order of arrival, a caller known to be slow after everyone else.

    Such callers never have all of them, unless there is only one: a check is
    killed only at its limit, so the next caller would wait that long.
    """

    def __init__(self, count: int) -> None:
        self._free = count
        self._free_to_slow = max(1, count - 1)
        self._waiting: tuple[deque[asyncio.Future], deque[asyncio.Future]] = (deque(), deque())

    @asynccontextmanager
    async def one(self, *, slow: bool) -> AsyncIterator[None]:
        turn = asyncio.get_running_loop().create_future()
        self._waiting[slow].append(turn)
        self._give_out()
        try:
            await turn
        except asyncio.CancelledError:
            if not turn.cancelled():  # the place came just as the wait ended
                self._give_back(slow)
            raise
        try:
            yield
        finally:
            self._give_back(slow)

    def _give_back(self, slow: bool) -> None:
        self._free += 1
        self._free_to_slow += slow
        self._give_out()

    def _give_out(self) -> None:
        for slow, waiting in enumerate(self._waiting):
            while waiting and self._free and (self._free_to_slow or not slow):
                turn = waiting.popleft()
                if not turn.done():  # done: its caller has left
                    self._free -= 1
                    self._free_to_slow -= slow
                    turn.set_result(None)


class SchemaChecker:
    """Runs strict schemas in worker processes, each job within `limit_s`. close() ends them."""

    def __init__(self, limit_s: float = DEFAULT_LIMIT_S, workers: int = DEFAULT_WORKERS) -> None:
        self._limit_s = limit_s
        self._slots = _Slots(workers)
        self._slow: OrderedDict[str, None] = OrderedDict()  # the callers whose last check was killed
        self._idle: list[_Worker] = []
        self._started: set[_Worker] = set()  # every worker not known to have ended, for close()
        self._turns: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._known: OrderedDict[bytes, None] = OrderedDict()

    async def schema_problem(self, schemas: list[dict], caller: str) -> tuple[int, str] | None:
        """The first of `schemas` that cannot be run, as (its index, why), or None.

        Raises SchemaCheckFailed, or SchemaCheckUnavailable when no worker came free in time.
        """
        digests = [_digest(schema) for schema in schemas]
        new = [index for index, digest in enumerate(digests) if digest not in self._known]
        if new:
            verdict = await self._ask({"schemas": [schemas[index] for index in new]}, caller,
                                      wait_s=_WAIT_LIMIT_S)
            if verdict["problem"] is not None:
                return new[verdict["index"]], verdict["problem"]
        self._remember(digests)
        return None

    async def violation(self, replies: list[tuple[dict, str]], caller: str) -> str | None:
        """The rule the first bad (schema, text) breaks, or None when each text keeps its schema.

        Raises SchemaCheckFailed.
        """
        return (await self._ask({"replies": replies}, caller))["violation"]

    def _remember(self, digests: list[bytes]) -> None:
        for digest in digests:
            self._known[digest] = None
            self._known.move_to_end(digest)
        while len(self._known) > _KNOWN_SCHEMAS:
            self._known.popitem(last=False)

    def _note_slow(self, caller: str) -> None:
        self._slow[caller] = None
        self._slow.move_to_end(caller)
        while len(self._slow) > _KNOWN_SLOW_CALLERS:
            self._slow.popitem(last=False)

    async def close(self) -> None:
        for worker in list(self._started):
            worker.kill()
        async with asyncio.timeout(_CLOSE_WAIT_S):
            await asyncio.gather(*(worker.ended() for worker in self._started))
        self._started.clear()
        self._idle.clear()

    async def _ask(self, job: dict, caller: str, wait_s: float | None = None) -> dict:
        line = _encoded(job) + b"\n"
        async with self._place(caller, wait_s), self._worker() as worker:
            try:
                async with asyncio.timeout(self._limit_s):
                    verdict = await worker.ask(line)
            except TimeoutError:
                self._note_slow(caller)
                logger.warning("A strict JSON schema's check ran past %g s and was killed", self._limit_s)
                raise SchemaCheckFailed(f"the check did not finish within {self._limit_s:g} s") from None
            except (OSError, ValueError):
                logger.warning("A schema worker died during a check")
                raise SchemaCheckFailed("the check ended without a verdict") from None
        self._slow.pop(caller, None)
        if "failed" in verdict:
            raise SchemaCheckFailed(f"the validator could not run the schema ({verdict['failed']})")
        return verdict

    @asynccontextmanager
    async def _place(self, caller: str, wait_s: float | None) -> AsyncIterator[None]:
        """The caller's turn and one of the workers' slots, held for one job. Waits `wait_s` at most (None: no limit)."""
        # The caller's own lock. The table holds it only while someone waits on it or has it.
        turn = self._turns.setdefault(caller, asyncio.Lock())
        async with AsyncExitStack() as held:
            try:
                async with asyncio.timeout(wait_s):
                    await held.enter_async_context(turn)
                    await held.enter_async_context(self._slots.one(slow=caller in self._slow))
            except TimeoutError:
                raise SchemaCheckUnavailable(f"no schema worker came free within {wait_s:g} s") from None
            yield

    @asynccontextmanager
    async def _worker(self) -> AsyncIterator[_Worker]:
        """A worker for one job: kept when the job ends well, killed otherwise (its pipe holds a late answer)."""
        worker = await self._idle_or_new()
        try:
            yield worker
        except BaseException:
            worker.kill()
            raise
        self._idle.append(worker)

    async def _idle_or_new(self) -> _Worker:
        self._started = {worker for worker in self._started if worker.alive}
        while self._idle:
            worker = self._idle.pop()
            if worker.alive:
                return worker
        worker = await _Worker.start(self._limit_s)
        self._started.add(worker)
        return worker
