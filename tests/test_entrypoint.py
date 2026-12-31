"""The production entrypoint (`python -m app.serve`), run as the image runs it: a process, then SIGTERM.

server.py, the development server, runs uvicorn's reloader and sets no
graceful timeout, so a SIGTERM with one request held open never ends, and
health says "ok" until the socket stops answering. These tests start the real
entrypoint on a free 127.0.0.1 port, in a temporary folder (no .env is read),
and stop it with SIGTERM by its PID. The child process is outside
tests/conftest.py's network guard, so its environment is built from nothing:
no provider key, every store and endpoint at a closed loopback port, tracing,
RAG and MCP off. Nothing in it has an address beyond this machine to call.
"""
from __future__ import annotations

import gc
import http.server
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.serve import (
    ENDING_S,
    MoreThanOneWorker,
    health_url,
    probe_health,
    production_config,
    refuse_more_than_one_worker,
)
from tests.dockerfile import REPO, healthcheck_argv

STARTUP_TIMEOUT_S = 60.0  # imports and the lifespan, on a loaded machine
EXIT_SLACK_S = 10.0  # the lifespan's shutdown, and a loaded machine, past the configured bound


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _gateway_env(tmp_path: Path, port: int, **extra: str) -> dict[str, str]:
    """Only what the gateway needs: no provider key or store of the caller's shell leaks in."""
    return {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
        "INFERROUTE_AUTH_MODE": "open",
        "INFERROUTE_GATEWAY_HOST": "127.0.0.1",
        "INFERROUTE_GATEWAY_PORT": str(port),
        "INFERROUTE_TRACING_ENABLED": "false",
        "INFERROUTE_OTLP_EXPORTER_ENDPOINT": "",
        "INFERROUTE_BUDGET_ENABLED": "false",
        "INFERROUTE_KEY_STORE": "json",
        "INFERROUTE_KEY_STORE_PATH": str(tmp_path / "keys.json"),
        "INFERROUTE_USAGE_OUTBOX_PATH": str(tmp_path / "usage_outbox.jsonl"),
        "INFERROUTE_POSTGRES_DSN": "postgresql://inferroute-tests@127.0.0.1:1/inferroute-tests",
        "INFERROUTE_REDIS_URL": "redis://127.0.0.1:1/0",
        "INFERROUTE_VLLM_BASE_URL": "http://127.0.0.1:1/v1",
        "INFERROUTE_RAG_ENABLED": "false",
        "INFERROUTE_MCP_ENABLED": "false",
        **extra,
    }


def _get(url: str) -> int | str:
    """The status, or the kind of failure when nothing answers."""
    try:
        with urllib.request.urlopen(url, timeout=2) as reply:
            return reply.status
    except urllib.error.HTTPError as e:
        with e:  # an HTTPError is the reply too: close it, or the socket is left for the collector
            return e.code
    except OSError as e:
        return type(e).__name__


@dataclass
class Gateway:
    process: subprocess.Popen
    port: int
    env: dict[str, str]
    cwd: Path

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def wait_until_healthy(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                pytest.fail(f"the gateway exited at startup ({self.process.returncode}):\n{self.output()}")
            if _get(self.url("/v1/health/live")) == 200:
                return
            time.sleep(0.2)
        pytest.fail("the gateway did not answer health in time")

    def health_check(self) -> int:
        """Run the image's HEALTHCHECK command against this gateway; its exit code."""
        argv = healthcheck_argv()
        assert argv[0] == "python"
        result = subprocess.run([sys.executable, *argv[1:]], env=self.env, cwd=self.cwd,
                                capture_output=True, timeout=30)
        return result.returncode

    def output(self) -> str:
        if self.process.poll() is None:
            return ""
        return self.process.stdout.read().decode(errors="replace") if self.process.stdout else ""


@pytest.fixture
def start_gateway(tmp_path: Path) -> Iterator:
    started: list[Gateway] = []

    def start(argv: tuple[str, ...] = ("-m", "app.serve"), **extra: str) -> Gateway:
        port = _free_port()
        env = _gateway_env(tmp_path, port, **extra)
        process = subprocess.Popen([sys.executable, *argv], cwd=tmp_path, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        gateway = Gateway(process, port, env, tmp_path)
        started.append(gateway)
        return gateway

    yield start
    for gateway in started:  # only the processes this test started, by their PID
        if gateway.process.poll() is None:
            gateway.process.kill()
        gateway.process.wait(timeout=30)
        if gateway.process.stdout:
            gateway.process.stdout.close()


def _hold_a_request_open(port: int) -> socket.socket:
    """A request whose body never finishes arriving: in flight until the gateway ends it."""
    held = socket.create_connection(("127.0.0.1", port))
    held.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                 b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{")
    return held


def _wait_for_exit(process: subprocess.Popen, within_s: float) -> float | None:
    """Seconds until the process exited, or None if it was still running after within_s."""
    started = time.monotonic()
    try:
        process.wait(timeout=within_s)
    except subprocess.TimeoutExpired:
        return None
    return time.monotonic() - started


def test_on_sigterm_health_answers_503_while_requests_are_still_served(start_gateway):
    gateway = start_gateway(INFERROUTE_SHUTDOWN_DRAIN_S="4", INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S="1")
    gateway.wait_until_healthy()
    assert gateway.health_check() == 0, "the image's health check passes on a serving gateway"

    gateway.process.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + 3
    while (status := _get(gateway.url("/v1/health/live"))) != 503 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert status == 503, f"liveness after SIGTERM: {status}"
    # Still serving during the drain: a load balancer that has not yet moved away loses nothing.
    assert _get(gateway.url("/v1/models")) == 200
    assert gateway.health_check() == 1, "the image's health check fails once shutdown has begun"

    assert _wait_for_exit(gateway.process, 4 + 1 + EXIT_SLACK_S) is not None, "the drain ends on its own"
    assert "Application shutdown complete" in gateway.output()


def test_shutdown_with_a_request_held_open_ends_it_with_a_reply(start_gateway):
    gateway = start_gateway(INFERROUTE_SHUTDOWN_DRAIN_S="0", INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S="2")
    gateway.wait_until_healthy()
    with _hold_a_request_open(gateway.port) as held:
        time.sleep(0.3)  # the request is in flight
        gateway.process.send_signal(signal.SIGTERM)
        took = _wait_for_exit(gateway.process, 2 + EXIT_SLACK_S)
        head = held.makefile("rb").read().decode().lower()
    assert took is not None, "a request held open must not hold the shutdown past its timeout"
    # Changed on purpose: the gateway ends it, and says it may be sent again. The server's cancel and its bare 500
    # come later, for what the gateway could not end.
    assert head.startswith("http/1.1 503") and "x-inferroute-billed: no" in head and "gateway_stopping" in head
    output = gateway.output()
    assert "Ended 1 calls" in output and "timeout graceful shutdown exceeded" not in output
    assert "Application shutdown complete" in output


def test_an_outbox_it_may_not_write_ends_the_start_and_is_named(start_gateway, tmp_path):
    """A volume that belongs to root: it served, was ready, and lost the calls it had when it was killed (RUN5-1)."""
    if os.geteuid() == 0:
        pytest.skip("root may write to any folder")
    volume = tmp_path / "volume"
    volume.mkdir(0o500)
    gateway = start_gateway(INFERROUTE_AUTH_MODE="keys", INFERROUTE_TENANT_ID_SECRET="s" * 40,
                            INFERROUTE_USAGE_OUTBOX_PATH=str(volume / "usage_outbox.jsonl"))
    assert _wait_for_exit(gateway.process, STARTUP_TIMEOUT_S) is not None, "it serves, and keeps no usage row"
    assert gateway.process.returncode != 0
    output = gateway.output()
    assert f"The usage outbox {volume}/usage_outbox.jsonl" in output and "cannot be written" in output


def test_more_than_one_worker_is_refused_before_binding(start_gateway):
    gateway = start_gateway(WEB_CONCURRENCY="4")
    assert _wait_for_exit(gateway.process, STARTUP_TIMEOUT_S) is not None
    assert gateway.process.returncode != 0
    assert "WEB_CONCURRENCY=4" in gateway.output()


def test_the_health_check_fails_when_nothing_answers(tmp_path):
    env = _gateway_env(tmp_path, _free_port())
    result = subprocess.run([sys.executable, *healthcheck_argv()[1:]], env=env, cwd=tmp_path,
                            capture_output=True, timeout=30)
    assert result.returncode == 1


class _HealthyHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200 if self.path == "/v1/health/live" else 404)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


def test_the_health_check_ignores_a_proxy_in_the_environment(monkeypatch):
    """An HTTP_PROXY set for the container's outbound calls must not carry the loopback probe away."""
    server = http.server.HTTPServer(("127.0.0.1", 0), _HealthyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for name in ("HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(name, "http://127.0.0.1:1")  # a closed port stands in for the proxy
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        assert probe_health(Settings(gateway_host="127.0.0.1", gateway_port=server.server_port)) == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _ShuttingDownHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b'{"status": "shutting_down"}'
        self.send_response(503)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def shutting_down_port() -> Iterator[int]:
    """A loopback server whose every answer is a 503 with a body, as health gives while draining."""
    server = http.server.HTTPServer(("127.0.0.1", 0), _ShuttingDownHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _resource_warnings_from(call: Callable[[], object]) -> tuple[object, list[str]]:
    """What `call` returns, and the ResourceWarnings for what it left open (collected at once, not later)."""
    gc.collect()  # what earlier tests left open is not `call`'s
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        result = call()
        gc.collect()
    return result, [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]


def test_a_503_reply_is_closed_once_read(shutting_down_port):
    """An HTTPError carries the reply's socket: left to the collector it warns, here or in a later test."""
    url = f"http://127.0.0.1:{shutting_down_port}/v1/health"
    config = Settings(gateway_host="127.0.0.1", gateway_port=shutting_down_port)
    assert _resource_warnings_from(lambda: _get(url)) == (503, [])
    assert _resource_warnings_from(lambda: probe_health(config)) == (1, [])


def test_production_runs_one_worker_with_no_reloader_and_a_bounded_shutdown():
    config = production_config(object(), Settings(shutdown_drain_s=7, graceful_shutdown_timeout_s=11))
    assert config.reload is False
    assert config.workers == 1
    assert config.timeout_lame_duck == 7
    # The calls' time, and then the gateway's to end what is left: the server cancels nothing before that.
    assert config.timeout_graceful_shutdown == 11 + ENDING_S


def test_the_shutdown_defaults():
    # Default taken 2026-12-25: a 5 s drain, then 30 s for requests in flight.
    fields = Settings.model_fields
    assert fields["shutdown_drain_s"].default == 5
    assert fields["graceful_shutdown_timeout_s"].default == 30


@pytest.mark.parametrize("value", ["", "1", " 1 "])
def test_one_worker_or_none_named_is_accepted(value):
    refuse_more_than_one_worker({"WEB_CONCURRENCY": value} if value else {})


@pytest.mark.parametrize("value", ["2", "0", "auto"])
def test_any_other_worker_count_is_refused(value):
    with pytest.raises(MoreThanOneWorker, match="one process per container"):
        refuse_more_than_one_worker({"WEB_CONCURRENCY": value})


@pytest.mark.parametrize("host, url", [
    ("0.0.0.0", "http://127.0.0.1:8070/v1/health/live"),
    ("::", "http://[::1]:8070/v1/health/live"),
    ("127.0.0.1", "http://127.0.0.1:8070/v1/health/live"),
    ("10.0.0.5", "http://10.0.0.5:8070/v1/health/live"),
])
def test_the_health_check_asks_the_address_the_gateway_listens_on(host, url):
    assert health_url(Settings(gateway_host=host, gateway_port=8070)) == url


def test_health_answers_503_once_shutdown_has_begun(monkeypatch):
    from app.main import app

    # Changed on purpose (package 14): liveness, not /v1/health, is the 200 here:
    # /v1/health answers as ready, and Postgres is at a closed port.
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/v1/health/live").status_code == 200
        monkeypatch.setattr(app.state, "shutting_down", True, raising=False)
        replies = [client.get(path) for path in ("/v1/health/live", "/v1/health/ready", "/v1/health")]
    for reply in replies:
        assert reply.status_code == 503
        assert reply.json() == {"status": "shutting_down", "service": "inferroute"}
