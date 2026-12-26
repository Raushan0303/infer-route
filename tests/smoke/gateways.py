"""Real gateway processes on 127.0.0.1, sharing one Redis and one Postgres, and a provider they all call.

For what only separate processes show: a limit kept in one process's memory, a usage row id two
processes could both hand out, a migration two processes race at startup, and an older release
running against a schema the newer one migrated (C-MS12, C-ROWID). tests/test_entrypoint.py starts
one process the same way.

The provider is an OpenAI-compatible server on a thread (Groq's slot: a priced model, so USD caps
apply), answering every chat with a fixed usage. A child process is outside tests/conftest.py's
network guard, so its environment is built from nothing: the shared stores, the stub provider, every
other endpoint at a closed loopback port, tracing, RAG, MCP and the response cache off.
"""
from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

REPO = Path(__file__).resolve().parents[2]
ADMIN_TOKEN = "smoke-admin-token-" + "0123456789abcdef" * 2
MODEL = "llama-3.3-70b-versatile"  # Groq's default: $0.59 in, $0.79 out per million tokens
PROMPT_TOKENS, COMPLETION_TOKENS = 5, 20
STARTUP_TIMEOUT_S = 60.0
# The stores the smoke tests share with no other suite: database 12 on the test Redis.
SMOKE_REDIS_DB = 12


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def smoke_redis_url() -> str:
    url = os.environ.get("INFERROUTE_TEST_REDIS_URL")
    if not url:
        pytest.skip("INFERROUTE_TEST_REDIS_URL is not set: no Redis for the gateways to share")
    return urlunsplit(urlsplit(url)._replace(path=f"/{SMOKE_REDIS_DB}"))


class _Provider(http.server.BaseHTTPRequestHandler):
    calls: list[dict]
    lock: threading.Lock

    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
        with self.lock:
            self.calls.append(body)
        reply = json.dumps({
            "id": f"chatcmpl-smoke-{len(self.calls)}", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", MODEL),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS,
                      "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def do_GET(self) -> None:  # noqa: N802 - the health checker's /models
        reply = json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args) -> None:
        pass


@contextmanager
def stub_provider() -> Iterator[tuple[str, list[dict]]]:
    """An OpenAI-compatible provider on a thread: its base URL, and the body of each call it got."""
    calls: list[dict] = []
    handler = type("Provider", (_Provider,), {"calls": calls, "lock": threading.Lock()})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, name="smoke-provider", daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


def gateway_env(home: Path, *, port: int, dsn: str, redis_url: str, provider_url: str, **extra: str) -> dict:
    return {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "INFERROUTE_AUTH_MODE": "keys",
        "INFERROUTE_ADMIN_TOKEN": ADMIN_TOKEN,
        "INFERROUTE_TENANT_ID_SECRET": "smoke-tenant-secret-" + "f" * 32,
        "INFERROUTE_GATEWAY_HOST": "127.0.0.1",
        "INFERROUTE_GATEWAY_PORT": str(port),
        "INFERROUTE_KEY_STORE": "postgres",
        "INFERROUTE_POSTGRES_DSN": dsn,
        "INFERROUTE_REDIS_URL": redis_url,
        "INFERROUTE_LEDGER_REDIS_URL": redis_url,
        "INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK": "true",  # a test Redis, without appendonly
        "INFERROUTE_BUDGET_ENABLED": "true",
        "INFERROUTE_GROQ_API_KEY": "gsk-smoke-test",
        "INFERROUTE_GROQ_BASE_URL": provider_url,
        "INFERROUTE_VLLM_BASE_URL": "http://127.0.0.1:1/v1",
        "INFERROUTE_USAGE_OUTBOX_PATH": str(home / "usage_outbox.jsonl"),
        "INFERROUTE_KEY_STORE_PATH": str(home / "keys.json"),
        "INFERROUTE_CACHE_ENABLED": "false",
        "INFERROUTE_TRACING_ENABLED": "false",
        "INFERROUTE_OTLP_EXPORTER_ENDPOINT": "",
        "INFERROUTE_RAG_ENABLED": "false",
        "INFERROUTE_MCP_ENABLED": "false",
        **extra,
    }


@dataclass
class GatewayProcess:
    process: subprocess.Popen
    port: int
    log: Path
    replies: list = field(default_factory=list)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def output(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def wait_until_healthy(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                pytest.fail(f"the gateway on {self.port} exited at startup ({self.process.returncode}):\n"
                            f"{self.output()[-4000:]}")
            if call(self, "GET", "/v1/health")[0] == 200:
                return
            time.sleep(0.2)
        pytest.fail(f"the gateway on {self.port} did not answer health in time:\n{self.output()[-4000:]}")


def call(gateway: GatewayProcess, method: str, path: str, *, key: str | None = None,
         body: dict | None = None) -> tuple[int, dict, dict]:
    """(status, JSON body, headers) of one request; status 0 when nothing answered."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(gateway.url(path), data=data, method=method)
    request.add_header("content-type", "application/json")
    if key:
        request.add_header("authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, json.loads(reply.read() or b"{}"), dict(reply.headers)
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read() or b"{}"), dict(e.headers)
    except OSError:
        return 0, {}, {}


def chat(gateway: GatewayProcess, key: str, **fields) -> tuple[int, dict, dict]:
    return call(gateway, "POST", "/v1/chat/completions", key=key, body={
        "model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50, **fields})


@contextmanager
def gateways(home: Path, count: int, *, source: Path = REPO, entry: list[str] | None = None,
             **env: str) -> Iterator[list[GatewayProcess]]:
    """`count` gateway processes from the tree at `source`, started at once; stopped by their PIDs after."""
    started: list[GatewayProcess] = []
    try:
        for index in range(count):
            port = free_port()
            folder = home / f"gateway-{index}-{port}"
            folder.mkdir(parents=True)
            log = folder / "output.log"
            with log.open("wb") as out:
                process = subprocess.Popen(
                    [sys.executable, *(entry or ["-m", "app.serve"])],
                    cwd=folder,  # no .env is read
                    env={**gateway_env(folder, port=port, **env), "PYTHONPATH": str(source)},
                    stdout=out, stderr=subprocess.STDOUT)
            started.append(GatewayProcess(process, port, log))
        for gateway in started:
            gateway.wait_until_healthy()
        yield started
    finally:
        for gateway in started:  # only the processes this test started
            if gateway.process.poll() is None:
                gateway.process.terminate()
        for gateway in started:
            try:
                gateway.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                gateway.process.kill()
                gateway.process.wait(timeout=10)
