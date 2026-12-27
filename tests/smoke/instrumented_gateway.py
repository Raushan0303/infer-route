"""app.serve, with two things a load test needs from inside the process: its CPU time, and a disk it can hold.

Run in place of `-m app.serve` by tests/smoke/test_load.py, which shares a folder with it (LOAD_TEST_DIR):

- on SIGUSR1 the process writes the CPU seconds it has used to `cpu-<pid>`;
- while the file `hold-disk` exists, every os.fsync waits: a disk that has stopped answering. Each
  sync adds a line to `syncs-<pid>` when it starts.
"""
import os
import signal
import sys
import time
from pathlib import Path

SHARED = Path(os.environ["LOAD_TEST_DIR"])
_real_fsync = os.fsync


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


if __name__ == "__main__":
    signal.signal(signal.SIGUSR1, _report_cpu)
    os.fsync = _fsync
    from app.serve import main
    sys.exit(main([]))
