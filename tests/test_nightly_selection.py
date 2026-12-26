"""Which runs include the nightly tests (tests/nightly.py), and that a command can ask for them itself.

SK-P21-3: the smoke and upgrade bite specs named tests/smoke and relied on INFERROUTE_TEST_NIGHTLY=1 in the
shell. Without it every test was deselected, pytest exited 5 with nothing run, and the bite check read that
non-zero exit as "the tests failed". --nightly puts the switch in the command.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def collect(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "INFERROUTE_TEST_NIGHTLY"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args,
                           "tests/smoke"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("extra", [[], ["--nightly"]], ids=["by-default", "with-nightly"])
def test_the_nightly_tests_are_left_out_unless_the_command_asks_for_them(extra):
    result = collect(*extra)
    collected = [line for line in result.stdout.splitlines() if line.startswith("tests/smoke/")]
    if extra:
        assert result.returncode == 0, result.stdout[-800:] + result.stderr[-800:]
        assert any("test_two_workers.py::" in line for line in collected), result.stdout[-800:]
        assert any("test_upgrade.py::" in line for line in collected), result.stdout[-800:]
    else:
        # Nothing selected: pytest's "no tests ran", the exit a bite check must not take for a failure.
        assert result.returncode == 5 and collected == [], result.stdout[-800:]
        assert "deselected" in result.stdout, result.stdout[-800:]
