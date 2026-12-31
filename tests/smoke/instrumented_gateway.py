"""app.serve, with what a load test needs from inside the process: its CPU time, a disk and a loop it can hold.

Run in place of `-m app.serve` by tests/smoke/test_load.py, test_busy_gateway.py, test_stream_load.py and
benchmarks/gateway_figures.py, which share a folder with it (LOAD_TEST_DIR):

- on SIGUSR1 the process writes the CPU seconds it has used to `cpu-<pid>`;
- while the file `hold-disk` exists, every os.fsync waits: a disk that has stopped answering. Each
  sync adds a line to `syncs-<pid>` when it starts;
- once the file `late-connects` exists, the event loop is held past INFERROUTE_REDIS_CONNECT_TIMEOUT_S while each
  of the next LATE_CONNECTS connections to Redis is being made: a process with more work than its CPU can do;
- LOAD_TEST_CLAUDE_URL, when it is set, is where the Claude adapter calls: its address is no setting.
"""
import asyncio
import os
import signal
import sys
import time
from functools import partial
from pathlib import Path

LATE_CONNECTS = 5
SHARED = Path(os.environ["LOAD_TEST_DIR"])
_real_fsync = os.fsync
_real_open_connection = asyncio.open_connection
_late_connects_left = LATE_CONNECTS


def _report_cpu(signum, frame) -> None:
    staged = SHARED / f".cpu-{os.getpid()}"
    staged.write_text(repr(time.process_time()))
    staged.rename(SHARED / f"cpu-{os.getpid()}")  # whole, or not there


def _fsync(fd) -> None:
    with (SHARED / f"syncs-{os.getpid()}").open("a") as syncs:
        syncs.write("sync\n")
    while (SHARED / "hold-disk").exists():
        time.sleep(0.01)
    _real_fsync(fd)


async def _open_connection(*args, **kwargs):
    """asyncio.open_connection, which only redis-py calls here."""
    global _late_connects_left
    if _late_connects_left and (SHARED / "late-connects").exists():
        _late_connects_left -= 1
        asyncio.get_running_loop().call_soon(time.sleep, 0.7)  # the default timeout is 0.5
    return await _real_open_connection(*args, **kwargs)


def _with_url(adapter, url: str, **settings):
    return adapter(**{**settings, "base_url": url})


if __name__ == "__main__":
    signal.signal(signal.SIGUSR1, _report_cpu)
    os.fsync = _fsync
    asyncio.open_connection = _open_connection
    if claude_url := os.environ.get("LOAD_TEST_CLAUDE_URL"):
        import app.main
        app.main.AnthropicAdapter = partial(_with_url, app.main.AnthropicAdapter, claude_url)
    from app.serve import main
    sys.exit(main([]))
