"""ops/smoke_image.sh, run against real gateway processes with a `docker` that starts no container.

The script itself needs a Docker daemon (CI's image job has one). What can go wrong in it without
one is checked here: that each of its steps passes on a gateway that works, that it fails on one
that does not start, is killed or cuts off a call, and that it cleans up either way.
"""
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.config import Settings
from tests.postgres_server import fresh_dsn  # noqa: F401 - the fixture
from tests.smoke.gateways import free_port, smoke_redis_url

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "ops" / "smoke_image.sh"


@pytest.fixture
def docker(tmp_path, fresh_dsn):  # noqa: F811
    """An environment in which `docker` is tests/ops/fake_docker.py, and the folder it keeps its state in."""
    folder, tools = tmp_path / "docker", tmp_path / "bin"
    folder.mkdir()
    tools.mkdir()
    (tools / "docker").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO}/tests/ops/fake_docker.py" "$@"\n')
    (tools / "docker").chmod(0o755)
    env = {"PATH": f"{tools}:{os.environ['PATH']}", "HOME": str(tmp_path), "TMPDIR": str(tmp_path),
           "FAKE_DOCKER_DIR": str(folder), "FAKE_DOCKER_DSN": fresh_dsn, "FAKE_DOCKER_REDIS_URL": smoke_redis_url(),
           "FAKE_DOCKER_PORT": str(free_port()), "FAKE_DOCKER_PROVIDER_PORT": str(free_port()),
           "FAKE_DOCKER_GATEWAY": json.dumps(["-m", "app.serve"]), "FAKE_DOCKER_GRACE_S": "45"}
    yield env, folder


async def _run(env: dict[str, str]) -> subprocess.CompletedProcess:
    return await asyncio.to_thread(subprocess.run, ["bash", str(SMOKE)], env=env, capture_output=True, text=True,
                                   timeout=400)


def _commands(folder: Path) -> list[list[str]]:
    return [json.loads(line) for line in (folder / "commands").read_text().splitlines()]


def _cleaned_up(folder: Path, tmp_path: Path) -> bool:
    downs = [one for one in _commands(folder) if "down" in one]
    leftovers = [one for one in tmp_path.iterdir() if one.name.startswith("tmp")]
    return len(downs) == 1 and "--volumes" in downs[0] and not leftovers


@pytest.mark.asyncio
async def test_every_step_passes_on_a_gateway_that_works(docker, tmp_path):
    env, folder = docker
    result = await _run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "the image works" in result.stdout
    assert _cleaned_up(folder, tmp_path)


@pytest.mark.asyncio
async def test_a_gateway_that_exits_at_startup_fails_at_once_and_its_log_is_shown(docker, tmp_path):
    env, folder = docker
    result = await _run({**env, "FAKE_DOCKER_GATEWAY": json.dumps(["-c", "raise SystemExit('no such setting')"])})
    assert result.returncode == 1
    assert "the gateway exited" in result.stderr and "no such setting" in result.stderr
    assert _cleaned_up(folder, tmp_path)


@pytest.mark.asyncio
async def test_a_gateway_killed_for_outliving_its_grace_period_fails(docker, tmp_path):
    """With one second of grace, SIGKILL lands in the drain, as docker's does when the grace is too short."""
    env, folder = docker
    result = await _run({**env, "FAKE_DOCKER_GRACE_S": "1"})
    assert result.returncode == 1
    assert "cut off" in result.stderr or "ended with 137" in result.stderr, result.stderr
    assert _cleaned_up(folder, tmp_path)


@pytest.mark.asyncio
async def test_a_gateway_that_cuts_calls_off_just_after_the_drain_fails(docker, tmp_path):
    """The slow chat used to end inside the drain, while the gateway still serves as ever: this one passed."""
    env, folder = docker
    result = await _run({**env, "FAKE_DOCKER_SETTINGS": json.dumps({"INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S": "1"})})
    assert result.returncode == 1 and "cut off" in result.stderr, result.stdout + result.stderr
    assert _cleaned_up(folder, tmp_path)


def test_the_slow_chat_outlives_the_drain_and_fits_in_the_time_after_it():
    """Up to 8 s may pass between its start and the SIGTERM (each docker command takes about one)."""
    [slow_s] = re.findall(r"^SLOW_S = ([\d.]+)$", (REPO / "ops/smoke/fake_provider.py").read_text(), re.M)
    default = {name: field.default for name, field in Settings.model_fields.items()}
    assert default["shutdown_drain_s"] + 8 < float(slow_s) < default["graceful_shutdown_timeout_s"]
    [allowed_s] = re.findall(r"^chat\(\) \{\n    curl -fsS --max-time (\d+)", SMOKE.read_text(), re.M)
    assert float(slow_s) < float(allowed_s)


@pytest.mark.asyncio
async def test_an_image_that_names_another_commit_fails(docker, tmp_path):
    env, folder = docker
    result = await _run({**env, "FAKE_DOCKER_COMMIT": "0" * 40})
    assert result.returncode == 1 and "does not name the commit" in result.stderr
    assert _cleaned_up(folder, tmp_path)


def test_it_uses_a_compose_project_of_its_own():
    """Its cleanup removes volumes: under the deployment's own project name it would remove the bill."""
    text = SMOKE.read_text()
    assert 'project="inferroute-smoke-$$"' in text and '--project-name "$project"' in text
