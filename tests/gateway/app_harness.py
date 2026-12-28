"""Drive the real app (middleware, routes, error handlers) with fakes behind it.

A Harness puts a fake provider registry, an authenticator over a temporary
key registry and, when asked, fakeredis-backed budgets, quotas and rate
limits on app.state, and puts the old values back when the test ends
(restore()). Usage rows are captured instead of written to Postgres.

app.state is saved and restored by hand: Starlette keeps its attributes
outside the instance __dict__, where pytest's monkeypatch cannot see an old
value to put back.
"""
import asyncio
from dataclasses import dataclass, field, replace

import fakeredis
import httpx

from app.adapters.stream_events import RefusalDelta, StreamEnd, StreamStart, TextDelta, ToolCallDelta
from app.auth.authenticator import Authenticator
from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore
from app.budget.ledger import BudgetLedger
from app.gateway import routes
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.main import app
from app.ratelimit.quota import QuotaEnforcer
from app.ratelimit.token_bucket import TokenBucketRateLimiter
from app.resilience.circuit_breaker import CircuitBreaker
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService

ADMIN_TOKEN = "admin-token-" + "0123456789abcdef" * 2
READONLY_ADMIN_TOKEN = "readonly-admin-token-" + "fedcba9876543210" * 2
_MISSING = object()
SONNET = ("claude-sonnet-5-5", ("claude-*",))

# How a provider starts a stream. Claude counts the input first and says so when the reply starts; OpenAI,
# and every server that speaks its API, says nothing of usage until the stream's last chunk. A stream that ends
# early is billed differently for each, so the billing tests run in both: @pytest.mark.parametrize("shape", STREAM_SHAPES).
CLAUDE_SHAPE, OPENAI_SHAPE = STREAM_SHAPES = ("claude", "openai")

# Every app.state attribute a test may depend on; all are reset per test.
_STATE = ("rate_limiter", "quota_enforcer", "budget_ledger", "cache_pipeline", "rag_service", "shadow_traffic",
          "tracing_ctx", "ab_router", "db", "registry", "routing_service", "auth", "key_registry",
          "config_registry", "mcp_gateway", "mcp_registry", "readiness")


def reply(content="ok", model="claude-sonnet-5-5", provider="anthropic", **fields) -> InferRouteResponse:
    fields.setdefault("usage", InferRouteUsage(input_tokens=1000, output_tokens=200))
    return InferRouteResponse(content=content, model=model, provider=provider, **fields)


def stream_events(response: InferRouteResponse) -> list:
    """What an adapter streams for `response`: its text in two pieces, each tool call in pieces, the end."""
    usage = response.usage
    events: list = [StreamStart(response.id or "chatcmpl-test", response.model, usage=InferRouteUsage(
        input_tokens=usage.input_tokens, output_tokens=0, cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens))]
    text = response.content or ""
    events += [TextDelta(piece) for piece in (text[:len(text) // 2], text[len(text) // 2:]) if piece]
    for index, call in enumerate(response.tool_calls or []):
        arguments = call.function.arguments
        events.append(ToolCallDelta(index, id=call.id, name=call.function.name))
        events += [ToolCallDelta(index, arguments=piece)
                   for piece in (arguments[:len(arguments) // 2], arguments[len(arguments) // 2:]) if piece]
    if response.refusal:
        events.append(RefusalDelta(response.refusal))
    events.append(StreamEnd(response))
    return events


async def until(condition) -> None:
    """Waits for what a test needs to have happened, however slow the machine is."""
    for _ in range(2_000):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


class FakeAdapter:
    """Answers complete() with the queued replies (the last one repeating), and stream() with their events.

    A queued item may be an exception (raised before anything is sent) or,
    for stream(), a list of events, where an exception is raised at its
    place and an asyncio.Event is waited on. `shape` OPENAI_SHAPE: every
    stream starts without usage, whatever its events say.
    """

    def __init__(self, *replies, shape: str = CLAUDE_SHAPE):
        self.replies = list(replies) or [reply()]
        self.shape = shape
        self.requests = []
        self.headers = []  # the extra_headers each call got
        self.open_streams = 0  # streams started and not yet closed

    def _next(self):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    async def complete(self, request, extra_headers=None):
        self.requests.append(request)
        self.headers.append(extra_headers)
        item = self._next()
        if isinstance(item, Exception):
            raise item
        return item

    async def stream(self, request, extra_headers=None):
        self.requests.append(request)
        self.headers.append(extra_headers)
        item = self._next()
        if isinstance(item, Exception):
            raise item
        self.open_streams += 1
        try:
            for event in item if isinstance(item, list) else stream_events(item):
                if isinstance(event, Exception):
                    raise event
                if isinstance(event, asyncio.Event):
                    await event.wait()
                    continue
                if isinstance(event, StreamStart) and self.shape == OPENAI_SHAPE:
                    event = replace(event, usage=None)
                yield event
        finally:
            self.open_streams -= 1

    async def close(self):
        pass


@dataclass
class Harness:
    monkeypatch: object
    tmp_path: object
    usage_rows: list = field(default_factory=list)
    _saved: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in _STATE:
            self.set_state(**{name: None})
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        self.keys = KeyRegistry(JsonFileKeyStore(self.tmp_path / "keys.json"))
        self.set_state(key_registry=self.keys)

        async def capture_usage(tenant_id, provider, model, input_tokens, output_tokens, **fields):
            self.usage_rows.append({"tenant_id": tenant_id, "provider": provider, "model": model,
                                    "input_tokens": input_tokens, "output_tokens": output_tokens, **fields})

        self.monkeypatch.setattr(routes, "_log_usage", capture_usage)

    def set_state(self, **values) -> None:
        for name, value in values.items():
            self._saved.setdefault(name, getattr(app.state, name, _MISSING))
            setattr(app.state, name, value)

    def restore(self) -> None:
        for name, value in self._saved.items():
            if value is not _MISSING:
                setattr(app.state, name, value)
            elif hasattr(app.state, name):
                delattr(app.state, name)

    # -- what sits behind the routes -------------------------------------------

    def providers(self, **providers) -> RoutingService:
        """provider_id=(default_model, patterns, adapter)."""
        registry = ProviderRegistry(strategy_name="round_robin")
        for pid, (default, patterns, adapter) in providers.items():
            registry.register(pid, adapter, base_url="", default_model=default, model_patterns=patterns)
        service = RoutingService(registry)
        for pid in providers:
            service.register_circuit_breaker(pid, CircuitBreaker(pid, failure_threshold=5, cooldown_seconds=30))
        self.set_state(registry=registry, routing_service=service)
        return service

    def sonnet(self, *replies, shape: str = CLAUDE_SHAPE) -> FakeAdapter:
        adapter = FakeAdapter(*replies, shape=shape)
        self.providers(anthropic=(*SONNET, adapter))
        return adapter

    def keys_mode(self, admin_token: str = ADMIN_TOKEN, cache_ttl_s: float = 30.0) -> Authenticator:
        auth = Authenticator(mode="keys", registry=self.keys, admin_token=admin_token, cache_ttl_s=cache_ttl_s)
        self.set_state(auth=auth)
        return auth

    def open_mode(self, admin_token: str = "") -> Authenticator:
        auth = Authenticator(mode="open", registry=self.keys, admin_token=admin_token)
        self.set_state(auth=auth)
        return auth

    def budgets(self, redis=None) -> BudgetLedger:
        ledger = BudgetLedger(redis or self.redis)
        self.set_state(budget_ledger=ledger)
        return ledger

    def quotas(self) -> QuotaEnforcer:
        enforcer = QuotaEnforcer(self.redis)
        self.set_state(quota_enforcer=enforcer)
        return enforcer

    def rate_limits(self) -> TokenBucketRateLimiter:
        limiter = TokenBucketRateLimiter(self.redis)
        self.set_state(rate_limiter=limiter)
        return limiter

    async def issue(self, tenant: str = "acme", name: str = "test", *, limits: Limits | None = None,
                    allowed_models=None) -> str:
        api_key, _ = await self.keys.issue(tenant, name, limits=limits, allowed_models=allowed_models)
        return api_key

    # -- requests ---------------------------------------------------------------

    async def request(self, method: str, path: str, *, key: str | None = None, headers: dict | None = None,
                      base_url: str = "http://test", root_path: str = "", **kwargs) -> httpx.Response:
        """One request to the app at `path`.

        root_path: serve as uvicorn --root-path does. uvicorn puts the prefix
        in front of the path it receives and also passes it as scope["root_path"],
        so the app sees "/api/v1/usage" with root_path "/api".
        """
        headers = dict(headers or {})
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        transport = httpx.ASGITransport(app=app, root_path=root_path)
        async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
            return await client.request(method, root_path + path, headers=headers, **kwargs)

    async def chat(self, key: str | None = None, *, model: str = "claude-sonnet-5-5", headers: dict | None = None,
                   **fields) -> httpx.Response:
        body = {"model": model, "messages": [{"role": "user", "content": "hi"}], **fields}
        return await self.request("POST", "/v1/chat/completions", key=key, headers=headers, json=body)
