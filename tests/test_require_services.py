"""INFERROUTE_TEST_REQUIRE_SERVICES=1 (set in CI only): a test that skips for a missing service fails.

Each case runs pytest in a child process on a throwaway test file, with only
tests/require_services.py loaded (not this suite's conftest).
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SKIPS = """
import pytest

@pytest.fixture
def redis():
    pytest.skip("Redis not reachable")

def test_skips_in_its_body():
    pytest.skip("INFERROUTE_TEST_POSTGRES_DSN is not set")

def test_skips_in_a_fixture(redis):
    pass

@pytest.mark.xfail(strict=True, reason="a known gap")
def test_a_known_gap():
    assert False

def test_runs():
    pass
"""

SKIPS_AT_COLLECTION = """
import pytest

pytest.importorskip("a_module_nobody_installed")

def test_never_collected():
    pass
"""


def run_pytest(tmp_path: Path, source: str, *, required: bool) -> subprocess.CompletedProcess:
    (tmp_path / "test_case.py").write_text(textwrap.dedent(source))
    # The child's own settings, so it reads neither this repo's pyproject.toml nor its conftest.
    (tmp_path / "pytest.ini").write_text("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("INFERROUTE_TEST_REQUIRE_SERVICES", None)
    if required:
        env["INFERROUTE_TEST_REQUIRE_SERVICES"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.require_services",
         "-c", str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path), str(tmp_path / "test_case.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)


def test_without_the_flag_a_missing_service_is_a_skip(tmp_path):
    result = run_pytest(tmp_path, SKIPS, required=False)
    assert result.returncode == 0, result.stdout
    assert "1 passed, 2 skipped, 1 xfailed" in result.stdout


def test_with_the_flag_a_skip_in_a_test_or_its_fixture_fails_and_says_why(tmp_path):
    result = run_pytest(tmp_path, SKIPS, required=True)
    assert result.returncode == 1, result.stdout
    # A skip in a fixture fails the test's setup, which pytest reports as an error. The xfail is a
    # result, so it stays one.
    assert "1 failed, 1 passed, 1 xfailed, 1 error" in result.stdout
    assert "INFERROUTE_TEST_REQUIRE_SERVICES=1, so this skip is a failure: Skipped: Redis not reachable" \
        in result.stdout
    assert "Skipped: INFERROUTE_TEST_POSTGRES_DSN is not set" in result.stdout


@pytest.mark.parametrize("required", [False, True])
def test_with_the_flag_a_module_that_skips_at_collection_is_an_error(tmp_path, required):
    result = run_pytest(tmp_path, SKIPS_AT_COLLECTION, required=required)
    if required:
        assert result.returncode != 0, result.stdout
        assert "1 error" in result.stdout and "a_module_nobody_installed" in result.stdout
    else:
        assert result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED and "1 skipped" in result.stdout, \
            result.stdout
