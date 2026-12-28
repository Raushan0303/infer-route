"""CPU per call, in units of a fixed piece of work, so that a busy or a slower machine reads the same.

Latency and calls per second say as much about what else the machine is doing
as about the gateway. CPU time does not count waiting, but it still depends on
the processor, on its clock speed at the moment, and on what shares its
caches. So a fixed task runs in a process of its own while the calls are made
(Reference), and the gateway's CPU per call is divided by the CPU that task
took in the same seconds. Run before the calls instead, it had quiet moments
that the calls did not: the same code read 1.7 times as dear on a busy laptop.

results/cpu_per_call.json holds the figures of each kind of processor, since
the two tasks do not speed up alike from one to another: what a call costs,
and a chunk of a stream on the OpenAI path and on Claude's. The nightly load
tests (tests/smoke/test_load.py, test_stream_load.py) compare with the ones for
their own; where there is none they record what they measured, say so and pass
(judged). Record a new
one, on a quiet machine, when a change is meant to cost CPU:

    LOAD_TEST_RECORD=1 make test-load TEST_ENV=<file naming the test services>
"""
import hashlib
import json
import platform
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT = Path(__file__).parent / "results" / "cpu_per_call.json"
# Between the two, measured on an arm64 laptop: the same code read 0.35 to
# 0.38 units when it was quiet and at most 0.41 with 6 to 24 other processes
# busy (1.2 times), and a call that costs twice as much must fail.
FAILS_ABOVE = 1.5

_DOCUMENT = {"model": "m", "messages": [{"role": "user", "content": f"line {i} of a prompt"} for i in range(40)]}
_WORD = re.compile(r"\w+")
_TASK = 150  # repeats in one unit
_BURST = 20
# It rests three times as long as it works. With rests as long as the work, a
# round now and then read 1.7 times too dear.
_REST = 3


def _work(repeats: int) -> float:
    """The CPU seconds this thread takes for what the gateway does too: JSON, hashing, regular expressions."""
    started = time.thread_time()
    for _ in range(repeats):
        text = json.dumps(json.loads(json.dumps(_DOCUMENT)), sort_keys=True)
        hashlib.sha256(text.encode()).hexdigest()
        len(_WORD.findall(text))
    return time.thread_time() - started


class Reference:
    """The fixed task, over and over in a process of its own while the context is open."""

    def __enter__(self) -> "Reference":
        self._process = subprocess.Popen([sys.executable, "-m", "benchmarks.cpu_per_call"], cwd=ROOT, text=True,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self

    def __exit__(self, *failure) -> None:
        self._process.communicate()  # closes its stdin, which ends it

    def ms(self) -> float:
        """The CPU one unit of the task has taken, on average, since this was last asked."""
        self._process.stdin.write("\n")
        self._process.stdin.flush()
        return float(self._process.stdout.readline())


def _serve_reference() -> None:
    """The process behind Reference: works in bursts, and answers each line on stdin with the average so far."""
    bursts: list[float] = []
    more = threading.Condition()

    def work() -> None:
        while True:
            seconds = _work(_BURST)
            with more:
                bursts.append(seconds)
                more.notify()
            time.sleep(seconds * _REST)

    threading.Thread(target=work, daemon=True).start()
    for _ in sys.stdin:
        with more:
            more.wait_for(lambda: bursts)
            average = sum(bursts) / len(bursts)
            bursts.clear()
        print(average * 1000 * _TASK / _BURST, flush=True)


def in_reference_units(rounds: list[tuple[float, float]]) -> float:
    """The lowest of (a call's CPU, the reference's CPU) over the rounds: other work adds to a round more often than not."""
    return min(call_ms / reference_ms for call_ms, reference_ms in rounds)


def _figures() -> dict[str, dict]:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {}


def recorded(machine: str | None = None, *, of: str = "call") -> float | None:
    """The figure for this kind of processor (or `machine`), or None when nobody has recorded one."""
    return _figures().get(machine or platform.machine(), {}).get(f"cpu_per_{of}_in_reference_units")


def record(units: float, cpu_ms: float, *, of: str = "call") -> None:
    """Replace this kind of processor's figure `of` one thing; the others stay."""
    figures = _figures()
    figures[platform.machine()] = {
        **figures.get(platform.machine(), {}),
        f"cpu_per_{of}_in_reference_units": round(units, 6), f"cpu_ms_per_{of}_there": round(cpu_ms, 4),
        "python": platform.python_version(),
        "recorded_at" if of == "call" else f"{of}_recorded_at": datetime.now(timezone.utc).date().isoformat()}
    RESULT.write_text(json.dumps(figures, indent=2, sort_keys=True) + "\n")


def judged(units: float, cpu_ms: float, *, of: str = "call") -> tuple[bool, str]:
    """Whether the cost `of` a call (or a chunk) is still about the recorded one, and what to tell whoever reads the run.

    On a kind of processor nobody has a figure for, nothing can be compared:
    this run's figure is recorded, for somebody to commit, and it passes. It
    used to fail there, so the nightly job was red for a reason that no
    change to the code could mend, and a red job hides the next failure
    (CACHE-SK8).
    """
    measured = f"one {of.replace('_', ' ')} costs {units:.4f} reference units of CPU ({cpu_ms:.3f} ms)"
    figure = recorded(of=of)
    if figure is None:
        record(units, cpu_ms, of=of)
        return True, (f"NOTHING COMPARED: {measured} on {platform.machine()}, which had no figure. "
                      f"It is now in {RESULT}: commit that file, and later runs are held to it")
    return not too_dear(units, figure), f"{measured}, against {figure:.4f} recorded in {RESULT}"


def too_dear(units: float, figure: float) -> bool:
    return units > figure * FAILS_ABOVE


if __name__ == "__main__":
    _serve_reference()
