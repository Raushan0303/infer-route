#!/usr/bin/env python3
"""A `docker` for tests/ops/test_smoke_image.py: the gateway and the provider as processes, not containers.

It answers the commands ops/smoke_image.sh gives, and only those: anything else exits 2, so a new
command in the script fails its test until it is written here. Its state (process ids, ports, the
commands it was given) is in FAKE_DOCKER_DIR; the stores are the test servers FAKE_DOCKER_* names.
"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(os.environ["FAKE_DOCKER_DIR"])
REPO = Path(__file__).resolve().parents[2]
STATE = HERE / "state.json"


def _state() -> dict:
    return json.loads(STATE.read_text())


def _env_file(path: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in Path(path).read_text().splitlines())


def _start(argv: list[str], env: dict[str, str], name: str) -> int:
    with (HERE / f"{name}.log").open("wb") as out:
        return subprocess.Popen(argv, cwd=HERE, env={"PATH": os.environ["PATH"], **env}, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True).pid


def _built_commit() -> str:
    """What `docker build` was given: the image it stands for would hold it."""
    path = HERE / "commit"
    return path.read_text() if path.exists() else ""


def up(env_file: str) -> int:
    deploy = _env_file(env_file)
    port, provider_port = os.environ["FAKE_DOCKER_PORT"], os.environ["FAKE_DOCKER_PROVIDER_PORT"]
    provider = _start([sys.executable, str(Path(deploy["SMOKE_DIR"]) / "fake_provider.py")],
                      {"FAKE_PROVIDER_HOST": "127.0.0.1", "FAKE_PROVIDER_PORT": provider_port}, "provider")
    redis = os.environ["FAKE_DOCKER_REDIS_URL"]
    # A supervisor, so that the exit code outlives the gateway for `docker inspect` to read.
    gateway = _start(
        [sys.executable, "-c",
         "import signal, subprocess, sys\n"
         "p = subprocess.Popen(sys.argv[2:])\n"
         "signal.signal(signal.SIGTERM, lambda *_: p.terminate())\n"
         "open(sys.argv[1], 'w').write(str(p.wait() if p.wait() >= 0 else 128 - p.wait()))",
         str(HERE / "exit"), sys.executable, *json.loads(os.environ["FAKE_DOCKER_GATEWAY"])],
        {**_env_file(deploy["GATEWAY_ENV_FILE"]), "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1",
         "INFERROUTE_GATEWAY_HOST": "127.0.0.1", "INFERROUTE_GATEWAY_PORT": port, "INFERROUTE_KEY_STORE": "postgres",
         "INFERROUTE_POSTGRES_DSN": os.environ["FAKE_DOCKER_DSN"], "INFERROUTE_REDIS_URL": redis,
         "INFERROUTE_LEDGER_REDIS_URL": redis, "INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK": "true",
         "INFERROUTE_USAGE_OUTBOX_PATH": str(HERE / "outbox.jsonl"), "INFERROUTE_CACHE_ENABLED": "false",
         "INFERROUTE_BUILD_COMMIT": _built_commit(), "INFERROUTE_GROQ_API_KEY": "gsk-fake", "INFERROUTE_GROQ_BASE_URL": f"http://127.0.0.1:{provider_port}/v1",
         "INFERROUTE_VLLM_BASE_URL": "http://127.0.0.1:1/v1", "INFERROUTE_TRACING_ENABLED": "false",
         **json.loads(os.environ.get("FAKE_DOCKER_SETTINGS", "{}"))}, "gateway")
    STATE.write_text(json.dumps({"gateway": gateway, "provider": provider}))
    return 0


def _exit_code() -> str:
    path = HERE / "exit"
    return path.read_text() if path.exists() else ""


def stop_gateway(grace_s: float) -> int:
    os.kill(_state()["gateway"], signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while not _exit_code() and time.monotonic() < deadline:
        time.sleep(0.1)
    if not _exit_code():
        (HERE / "exit").write_text("137")
        os.killpg(_state()["gateway"], signal.SIGKILL)
    return 0


def down() -> int:
    for pid in _state().values():  # only the process groups `up` started
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return 0


def psql(sql: str) -> int:
    import asyncpg

    async def ask():
        conn = await asyncpg.connect(os.environ["FAKE_DOCKER_DSN"])
        try:
            return await conn.fetchval(sql)
        finally:
            await conn.close()

    print(asyncio.run(ask()))
    return 0


def compose(options: dict[str, str], command: list[str]) -> int:
    match command:
        case ["up", "--detach", "gateway"]:
            return up(options["--env-file"])
        case ["ps", "--all", "--quiet", "gateway"]:
            print("c0ntainer")
            return 0
        case ["ps", "--all", "--quiet", "--status", "exited", "gateway"]:
            print("c0ntainer" if _exit_code() else "")
            return 0
        case ["port", "gateway", "8070"]:
            print(f"127.0.0.1:{os.environ['FAKE_DOCKER_PORT']}")
            return 0
        case ["stop", "gateway"]:
            return stop_gateway(float(os.environ["FAKE_DOCKER_GRACE_S"]))
        case ["exec", "-T", "postgres", "psql", *_, sql]:
            return psql(sql)
        case ["logs", *_]:
            for name in ("provider", "gateway"):
                print((HERE / f"{name}.log").read_text(errors="replace"))
            return 0
        case ["down", "--volumes", "--remove-orphans", *_]:
            return down()
    return 2


def main(argv: list[str]) -> int:
    with (HERE / "commands").open("a") as log:
        log.write(json.dumps(argv) + "\n")
    match argv:
        case ["build", "--build-arg", commit, "--tag", _, _] if commit.startswith("BUILD_COMMIT="):
            (HERE / "commit").write_text(os.environ.get("FAKE_DOCKER_COMMIT") or commit.partition("=")[2])
            return 0
        case ["inspect", "--format", "{{.State.Health.Status}}", "c0ntainer"]:
            print("healthy")
            return 0
        case ["inspect", "--format", "{{.State.ExitCode}}", "c0ntainer"]:
            print(_exit_code())
            return 0
        case ["compose", "--project-name", project, "--env-file", env_file, "-f", _, "-f", _, *command]:
            return compose({"--project-name": project, "--env-file": env_file}, command)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
