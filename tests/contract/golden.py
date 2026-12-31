"""Golden replies: what InferRoute answers, recorded as files a client's own tests can replay (Q-07).

    python -m tests.contract.golden            # check the files against today's gateway (as the test does)
    python -m tests.contract.golden --write    # record them again, after a change to the wire on purpose

Each case drives the assembled app (tests/gateway/app_harness.py: every middleware and handler, a fake
provider behind it) into one reply: a completion, a stream, a stream that breaks off, and each error class
a client must tell apart. tests/contract/golden/<case>.json keeps it:

    {"case": ..., "describes": ..., "client_should": "use" | "retry" | "not retry",
     "request": {"method", "path", "body"},
     "response": {"status", "headers": {content-type, retry-after, x-inferroute-billed: when sent},
                  "body": the JSON reply | "events": the stream's data lines, parsed ([DONE] as the string)}}

Values that change on every call (ids, timestamps, latencies, the request id) are replaced by "<id>",
"<time>" and the like, so a file changes only when the wire does. client_should is the contract a client
holds to (meshloop's rule: retry 408, 409, 429 and the 5xx at most twice, honouring Retry-After; never a
reply a provider may have billed, once X-InferRoute-Billed says maybe or yes).

meshloop's tests read these files (a copy, or INFERROUTE_GOLDEN_DIR pointing at this folder) and feed each
response through its OpenAI-compatible provider, so a change to InferRoute's wire that meshloop would
misread fails on both sides. tests/contract/test_golden_replies.py fails here when a reply no longer
matches its file.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

GOLDEN = Path(__file__).resolve().parent / "golden"
HEADERS = ("content-type", "retry-after", "x-inferroute-billed")

_VOLATILE = {"id": "<id>", "created": "<time>", "request_id": "<id>", "trace_id": "<id>", "span_id": "<id>",
             "latency_ms": "<ms>", "time_to_first_token_ms": "<ms>", "resets_at": "<time>", "retry_at": "<time>",
             "reset_at": "<time>", "system_fingerprint": "<id>"}
_ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?")


def normalize(value):
    """`value` with what changes on every call replaced by a placeholder."""
    if isinstance(value, dict):
        return {key: (_VOLATILE[key] if key in _VOLATILE and value[key] is not None else normalize(item))
                for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, str):
        return _ISO_TIME.sub("<time>", value)
    return value


@dataclass(frozen=True)
class Case:
    name: str
    describes: str
    client_should: str
    run: Callable[[object], Awaitable[tuple[dict, httpx.Response]]]
    # Headers whose value depends on the clock (a quota's reset): recorded as "<seconds>".
    timed_headers: tuple[str, ...] = ()


CASES: list[Case] = []


def case(name: str, describes: str, client_should: str, *, timed_headers: tuple[str, ...] = ()):
    def register(run):
        CASES.append(Case(name, describes, client_should, run, timed_headers))
        return run
    return register


# --- the cases ----------------------------------------------------------------------------------------

def _chat(**fields) -> dict:
    return {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100,
            **fields}


async def _post(harness, key: str | None, body: dict) -> tuple[dict, httpx.Response]:
    return body, await harness.request("POST", "/v1/chat/completions", key=key, json=body)


async def _tenant(harness, limits=None, **issue) -> str:
    harness.keys_mode()
    if limits is not None:
        await harness.keys.set_tenant_limits("acme", limits)
    return await harness.issue("acme", **issue)


@case("chat_completion", "A completion, with usage, cost and the routing it took", "use")
async def _completion(harness):
    from tests.gateway.app_harness import reply
    harness.sonnet(reply("TCP delivers bytes in order."))
    return await _post(harness, await _tenant(harness), _chat())


@case("chat_completion_tool_call", "A completion that calls a tool", "use")
async def _tool_call(harness):
    from app.gateway.models import FunctionCall, ToolCall
    from tests.gateway.app_harness import reply
    call = ToolCall(id="call_1", type="function", function=FunctionCall(name="lookup", arguments='{"q": "tcp"}'))
    harness.sonnet(reply(None, tool_calls=[call], finish_reason="tool_calls"))
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
    return await _post(harness, await _tenant(harness), _chat(tools=[tool]))


@case("chat_stream", "A stream with the usage chunk (stream_options.include_usage), ending in [DONE]", "use")
async def _stream(harness):
    from tests.gateway.app_harness import reply
    harness.sonnet(reply("TCP delivers bytes in order."))
    return await _post(harness, await _tenant(harness), _chat(stream=True, stream_options={"include_usage": True}))


@case("chat_stream_broke_off", "A stream the provider cut off part-way: a 200, an error event, no [DONE]",
      "not retry")
async def _stream_broke_off(harness):
    from app.adapters.errors import ProviderError
    from app.adapters.stream_events import StreamStart, TextDelta
    from app.gateway.models import InferRouteUsage
    harness.sonnet([StreamStart("msg_1", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=10, output_tokens=0)),
                    TextDelta("TCP deli"),
                    ProviderError.unavailable("anthropic", "the provider's stream broke off")])
    return await _post(harness, await _tenant(harness), _chat(stream=True))


@case("error_400_invalid_value", "The caller's request is malformed: error.param names the field", "not retry")
async def _invalid(harness):
    harness.sonnet()
    return await _post(harness, await _tenant(harness), _chat(max_completion_tokens=20))


@case("error_401_invalid_api_key", "An unknown key", "not retry")
async def _unauthorized(harness):
    harness.sonnet()
    harness.keys_mode()
    return await _post(harness, "ir_" + "0" * 43, _chat())


@case("error_402_budget_exceeded", "The call might cost more than the tenant's USD budget has left", "not retry")
async def _budget(harness):
    from app.auth.keys import Limits
    harness.sonnet()
    harness.budgets()
    return await _post(harness, await _tenant(harness, Limits(monthly_usd=0.001)), _chat(max_tokens=4000))


@case("error_403_model_not_allowed", "The key may not use the model", "not retry")
async def _not_allowed(harness):
    harness.sonnet()
    return await _post(harness, await _tenant(harness, allowed_models=["claude-haiku-*"]), _chat())


@case("error_404_model_not_found", "No provider serves the model", "not retry")
async def _not_found(harness):
    harness.sonnet()
    return await _post(harness, await _tenant(harness), _chat(model="mistral-large-2"))


@case("error_413_request_too_large", "The body is larger than the endpoint takes", "not retry")
async def _too_large(harness):
    from app.core.config import settings
    harness.monkeypatch.setattr(settings, "max_body_bytes_chat", 1024)
    harness.sonnet()
    return await _post(harness, await _tenant(harness), _chat(messages=[{"role": "user", "content": "x" * 2048}]))


@case("error_429_rate_limit_exceeded", "The tenant's request rate: wait Retry-After seconds", "retry")
async def _rate_limited(harness):
    from app.auth.keys import Limits
    harness.sonnet()
    harness.rate_limits()
    key = await _tenant(harness, Limits(requests_per_minute=1))
    await _post(harness, key, _chat())
    return await _post(harness, key, _chat())


@case("error_429_quota_exceeded", "The tenant's token quota has no room for the call until it resets", "retry",
      timed_headers=("retry-after",))
async def _quota(harness):
    from app.auth.keys import Limits
    from tests.gateway.app_harness import reply
    harness.sonnet(reply())  # 1,200 tokens a call
    harness.quotas()
    key = await _tenant(harness, Limits(daily_tokens=1250))
    await _post(harness, key, _chat())
    return await _post(harness, key, _chat())


@case("error_500_internal_error", "The gateway itself failed; the message says nothing of its insides", "retry")
async def _internal(harness):
    class BrokenRAG:
        async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
            raise ConnectionError("Error 111 connecting to redis-rag.internal:6379")
    harness.sonnet()
    key = await _tenant(harness)
    harness.set_state(rag_service=BrokenRAG())
    return await _post(harness, key, _chat(namespace="docs"))


@case("error_502_upstream_error", "Every provider tried failed before taking the request's work", "retry")
async def _upstream(harness):
    from app.adapters.errors import ProviderError
    harness.sonnet(ProviderError.from_status("anthropic", 500, "Internal server error", error_type="api_error"))
    return await _post(harness, await _tenant(harness), _chat())


@case("error_502_schema_validation_failed", "The provider billed a reply that broke the caller's strict schema",
      "not retry")
async def _schema(harness):
    from app.adapters.errors import ProviderError
    from tests.gateway.app_harness import reply
    harness.sonnet(ProviderError.unusable_reply("anthropic", "the reply broke the strict JSON schema it was asked for",
                                                code="schema_validation_failed", billed=reply()))
    return await _post(harness, await _tenant(harness), _chat())


@case("error_503_provider_overloaded", "Every provider tried is overloaded: wait Retry-After seconds", "retry")
async def _overloaded(harness):
    from app.adapters.errors import ProviderError
    harness.sonnet(ProviderError.from_status("anthropic", 529, "Overloaded", error_type="overloaded_error",
                                             retry_after_s=3))
    return await _post(harness, await _tenant(harness), _chat())


@case("error_503_limits_unavailable", "A USD cap could not be checked (Redis is away): wait Retry-After", "retry")
async def _limits_unavailable(harness):
    from app.auth.keys import Limits
    from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable

    class Away(BudgetLedger):
        async def reserve(self, *args, **kwargs):
            raise BudgetStoreUnavailable("Redis is away", retry_after_s=5)
    harness.sonnet()
    harness.set_state(budget_ledger=Away(harness.redis))
    return await _post(harness, await _tenant(harness, Limits(monthly_usd=5.0)), _chat())


@case("error_503_gateway_overloaded", "The gateway is full; nothing was sent: wait Retry-After", "retry")
async def _gateway_full(harness):
    from app.core.config import settings
    harness.monkeypatch.setattr(settings, "gateway_max_in_flight", 0)
    harness.sonnet()
    return await _post(harness, await _tenant(harness), _chat())


@case("error_504_upstream_timeout_maybe_billed", "The provider took the request and never answered: it may still bill it",
      "not retry")
async def _timeout(harness):
    from app.adapters.errors import ProviderError
    harness.sonnet(ProviderError.no_answer("anthropic", "timed out waiting for the provider",
                                           model="claude-sonnet-5-5"))
    return await _post(harness, await _tenant(harness), _chat())


# --- recording ----------------------------------------------------------------------------------------

def _events(text: str) -> list:
    events: list = []
    for line in text.splitlines():
        if line.startswith("data: "):
            data = line[len("data: "):]
            events.append(data if data == "[DONE]" else normalize(json.loads(data)))
    return events


async def record(chosen: Case, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """The golden file for `chosen`, from today's gateway."""
    from tests.gateway.app_harness import Harness
    harness = Harness(monkeypatch, tmp_path)
    try:
        body, response = await chosen.run(harness)
    finally:
        harness.restore()
    headers = {name: response.headers[name] for name in HEADERS if name in response.headers}
    for name in chosen.timed_headers:
        if name in headers:
            assert headers[name].isdigit(), headers[name]
            headers[name] = "<seconds>"
    assert response.headers.get("x-request-id"), "every reply carries its request id"
    out: dict = {"status": response.status_code, "headers": headers}
    if headers.get("content-type", "").startswith("text/event-stream"):
        out["events"] = _events(response.text)
    else:
        out["body"] = normalize(response.json())
    return {"case": chosen.name, "describes": chosen.describes, "client_should": chosen.client_should,
            "request": {"method": "POST", "path": "/v1/chat/completions", "body": body}, "response": out}


def path_of(name: str) -> Path:
    return GOLDEN / f"{name}.json"


def render(golden: dict) -> str:
    return json.dumps(golden, indent=2, sort_keys=False) + "\n"


async def _all(write: bool) -> list[str]:
    stale = []
    for chosen in CASES:
        with pytest.MonkeyPatch.context() as monkeypatch, tempfile.TemporaryDirectory() as scratch:
            golden = await record(chosen, monkeypatch, Path(scratch))
        text = render(golden)
        target = path_of(chosen.name)
        if write:
            GOLDEN.mkdir(exist_ok=True)
            target.write_text(text)
        elif not target.exists() or target.read_text() != text:
            stale.append(chosen.name)
    return stale


def main(argv: list[str]) -> int:
    import tests.conftest  # noqa: F401 - the test settings (open mode off the network, no stores) before the app
    stale = asyncio.run(_all(write="--write" in argv))
    if stale:
        print(f"golden replies out of date: {', '.join(stale)}; if the change is on purpose, run "
              "python -m tests.contract.golden --write", file=sys.stderr)
        return 1
    print(f"{len(CASES)} golden replies {'written' if '--write' in argv else 'match'} ({GOLDEN})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
