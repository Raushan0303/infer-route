"""What the chaos suite breaks, and how it reads the claims it checks.

- An OpenAI-compatible provider on a real 127.0.0.1 socket (tests/adapters/loopback_server.py) behind the
  real OpenAIAdapter, so a timeout is httpx's read timeout firing, and a stream cut off is a connection
  closed in the middle of a chunked body: nothing is simulated above the socket.
- The rows of README's error table, read from README.md itself, so a row added there without a test
  here fails the suite (test_error_table.py::test_every_row_of_the_readme_error_table_has_its_test).
- expect(): the status, the code and the Retry-After a row promises, in one assertion.
"""
import contextlib
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from app.adapters.openai import OpenAIAdapter
from tests.adapters.loopback_server import Abrupt, Held, LoopbackServer, loopback

README = Path(__file__).resolve().parents[2] / "README.md"
GPT = "gpt-4o-mini"
GPT_PATTERNS = ("gpt-*",)
# Statuses a client retries (meshloop and the OpenAI SDKs): only these may tell it to wait.
RETRYABLE = frozenset({408, 409, 429, 500, 502, 503, 504})


# --- the provider ------------------------------------------------------------------------------

def http(status: int, body: dict | bytes, headers: dict[str, str] | None = None) -> bytes:
    """A whole HTTP/1.1 answer that keeps the connection open."""
    payload = body if isinstance(body, bytes) else json.dumps(body).encode()
    head = [f"HTTP/1.1 {status} X", "content-type: application/json", f"content-length: {len(payload)}"]
    head += [f"{name}: {value}" for name, value in (headers or {}).items()]
    return ("\r\n".join(head) + "\r\n\r\n").encode() + payload


def completion(content: str = "ok", *, prompt_tokens: int = 60, completion_tokens: int = 12) -> bytes:
    return http(200, {
        "id": "chatcmpl-chaos", "object": "chat.completion", "created": 1_798_000_000, "model": GPT,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens}})


def provider_error(status: int, message: str, *, code: str | None = None, error_type: str = "invalid_request_error",
                   param: str | None = None, retry_after: str | None = None) -> bytes:
    headers = {"retry-after": retry_after} if retry_after is not None else None
    return http(status, {"error": {"message": message, "type": error_type, "param": param, "code": code}}, headers)


def _chunk(payload: str) -> bytes:
    data = f"data: {payload}\n\n".encode()
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def _delta(content: str, finish: str | None = None) -> str:
    return json.dumps({"id": "chatcmpl-chaos", "object": "chat.completion.chunk", "created": 1_798_000_000,
                       "model": GPT, "choices": [{"index": 0, "delta": {"content": content},
                                                  "finish_reason": finish}]})


STREAM_HEAD = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"


def stream(*pieces: str) -> bytes:
    """A whole SSE stream: the pieces, a finish chunk, the usage chunk and [DONE]."""
    usage = json.dumps({"id": "chatcmpl-chaos", "object": "chat.completion.chunk", "created": 1_798_000_000,
                        "model": GPT, "choices": [],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72}})
    body = b"".join(_chunk(_delta(piece)) for piece in pieces) + _chunk(_delta("", "stop")) + _chunk(usage)
    return STREAM_HEAD + body + _chunk("[DONE]") + b"0\r\n\r\n"


def stream_cut_off(*pieces: str) -> Abrupt:
    """A stream whose connection closes after `pieces`, with no finish, no usage and no last chunk."""
    return Abrupt(STREAM_HEAD + b"".join(_chunk(_delta(piece)) for piece in pieces))


class Upstream:
    """The loopback provider's script: one answer per request, in order, the last repeating."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.server: LoopbackServer | None = None

    def __call__(self, served: int, body: dict):
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def then(self, *answers) -> None:
        """What later requests get, from the next one on."""
        self.answers = list(answers)

    @property
    def requests(self) -> list[dict]:
        return self.server.received if self.server else []


@contextlib.asynccontextmanager
async def openai_upstream(*answers, read_timeout: float = 5.0) -> AsyncIterator[tuple[Upstream, OpenAIAdapter]]:
    """A loopback OpenAI-compatible provider answering `answers`, and the real adapter pointed at it."""
    script = Upstream(*answers)
    async with loopback(script) as server:
        script.server = server
        adapter = OpenAIAdapter(f"{server.url}/v1", "sk-chaos-test", provider_id="openai",
                                model_mapping={"auto": GPT, "default": GPT}, connect_timeout=2,
                                read_timeout=read_timeout)  # type: ignore[arg-type]
        try:
            yield script, adapter
        finally:
            await adapter.close()


def held(seconds: float, then: bytes | None = None) -> Held:
    """The provider takes the request and answers after `seconds` (a model writing, or a hung server)."""
    return Held(seconds, then)


# --- the claims -----------------------------------------------------------------------------------

def readme_error_rows() -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
    """Each row of README's error table (under "#### Errors") as (statuses, codes).

    A row whose code cell names no code ("the provider's") has the codes ("*",).
    """
    text = README.read_text()
    table = text[text.index("#### Errors"):]
    table = table[table.index("| Status |"):]
    rows = []
    for line in table.splitlines()[2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        statuses = tuple(int(s) for s in re.findall(r"\b\d{3}\b", cells[0]))
        codes = tuple(re.findall(r"`([a-z_]+)`", re.sub(r"\(.*?\)", "", cells[1]))) or ("*",)  # not "(`param` x)"
        rows.append((statuses, codes))
    return rows


# Filled by @proves: which README row each test proves.
PROVEN: list[tuple[tuple[int, ...], tuple[str, ...], str]] = []


def proves(statuses: tuple[int, ...] | int, codes: tuple[str, ...] | str):
    """Mark a test as the proof of one README row (its statuses and codes, as the row lists them)."""
    statuses = (statuses,) if isinstance(statuses, int) else statuses
    codes = (codes,) if isinstance(codes, str) else codes

    def mark(test):
        PROVEN.append((tuple(statuses), tuple(codes), test.__name__))
        return test
    return mark


# Retry-After expectations: an exact value, "seconds" (a whole number, at least 1), or None (none promised).
def expect(r: httpx.Response, status: int, code: str, retry_after: str | int | None = None) -> dict:
    """Assert the row's promise: the status, error.code, and Retry-After; return error.

    A status the client does not retry must not carry a Retry-After: it would tell the caller to wait for a
    request that cannot succeed. Where a retryable row promises none, its presence is not checked (RR-9
    adds one to more rows).
    """
    assert r.status_code == status, (r.status_code, r.text[:400])
    error = r.json()["error"]
    assert error["code"] == code, error
    assert r.json()["detail"] == error["message"]  # the FastAPI-style detail every error carries
    seconds = r.headers.get("retry-after")
    if retry_after == "seconds":
        assert seconds is not None and seconds.isdigit() and int(seconds) >= 1, seconds
    elif retry_after is not None:
        assert seconds == str(retry_after), seconds
    elif status not in RETRYABLE:
        assert seconds is None, seconds
    return error
