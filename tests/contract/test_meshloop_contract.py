"""meshloop agents, run for real through the real InferRoute app.

Everything on the path is production code except the model provider at the far end:

    meshloop Agent -> OpenAICompatible --httpx.ASGITransport--> InferRoute app
        every middleware; auth by a real ir_ key from a key file; rate limit, token
        quota and USD budget on fakeredis; routing, model pinning, failover; pricing
      -> AnthropicAdapter -> the official anthropic SDK -> httpx2.MockTransport (FakeClaude)
      -> OpenAIAdapter -> httpx.MockTransport (FakeOpenAI)

Nothing leaves the process. Each test reads what meshloop made of InferRoute's replies
(its RunResult and event log) and what the fake provider was sent, so a field that is
lost or misread anywhere on the way fails here. tests/gateway/test_chat_contract.py
checks the same contract one reply at a time; this file checks that whole runs hold.

The contract, as meshloop reads it (meshloop/providers/openai_compat.py):
  - choices[0].message.content (a string or null) and .tool_calls;
  - finish_reason stop / length / tool_calls / content_filter;
  - usage.prompt_tokens counting every prompt token, cached or not, plus
    prompt_tokens_details.cached_tokens (reads) and .cache_write_tokens (writes);
  - cost_usd: a number, or null when the price is unknown;
  - x_routing.model: the model that actually answered;
  - errors: 408, 409, 429 and 5xx are retried at most twice, waiting Retry-After
    seconds (capped at 60); any other status ends the run at once.
"""
import asyncio
import inspect
import json
import random
from dataclasses import dataclass, field

import httpx
import httpx2
import pytest
import pytest_asyncio

pytest.importorskip("meshloop")  # the agent SDK lives in its own repo; CI may not have it

from tests.contract import meshloop_pin  # noqa: E402

if meshloop_pin.problem():  # test_meshloop_installed.py fails with what to do about it, once
    pytest.skip("the installed meshloop is older than these tests", allow_module_level=True)

from meshloop import (  # noqa: E402
    Agent,
    Hooks,
    JsonlJournal,
    ModelResponded,
    OpenAICompatible,
    RunResult,
    StopReason,
    ToolFinished,
    Usage,
    tool,
)
from meshloop.testing import FakeLLM, call, calls  # noqa: E402

from app.adapters.anthropic import AnthropicAdapter  # noqa: E402
from app.adapters.openai import OpenAIAdapter  # noqa: E402
from app.auth.authenticator import Authenticator  # noqa: E402
from app.auth.keys import Limits  # noqa: E402
from app.cache.coalescer import RequestCoalescer  # noqa: E402
from app.cache.exact_cache import ExactMatchCache  # noqa: E402
from app.cache.pipeline import CachePipeline  # noqa: E402
from app.cache.semantic_cache import SemanticCache  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.gateway.tenancy import tenant_id_for_name, upstream_id_for  # noqa: E402
from app.main import app  # noqa: E402
from app.ratelimit.quota import QuotaEnforcer  # noqa: E402
from app.resilience.circuit_breaker import CircuitBreaker  # noqa: E402
from app.routing.pricing import price_for  # noqa: E402
from app.routing.provider_registry import ProviderRegistry  # noqa: E402
from app.routing.routing_service import RoutingService  # noqa: E402
from app.routing.strategies import IntelligenceAware  # noqa: E402
from tests.adapters.anthropic_fake import (  # noqa: E402
    error_response,
    fallback,
    message,
    sse_response,
    text,
    tool_use,
)
from tests.gateway.app_harness import Harness  # noqa: E402

GATEWAY_URL = "http://inferroute.test/v1"
TENANT = "acme"
SONNET, HAIKU, GPT_MINI = "claude-sonnet-5-5", "claude-haiku-5-5", "gpt-4o-mini"
RUN_TIMEOUT_S = 10  # a run that hangs fails the test instead of the whole suite

PLAN = "Ship the gateway on Friday."


@tool
async def read_file(path: str) -> str:
    """Read a text file from the project.

    Args:
        path: the file's path, relative to the project root.
    """
    return PLAN if path == "plan.txt" else f"no such file: {path}"


# ---------------------------------------------------------------------------------------------
# The fake providers: the only fakes on the path
# ---------------------------------------------------------------------------------------------


class FakeClaude:
    """The Claude Messages API, behind the official anthropic SDK.

    The SDK runs on httpx2, so the fake is an httpx2.MockTransport. Each call takes the next
    scripted reply: a message dict, sent as the real SSE event stream
    (tests/adapters/anthropic_fake.py), or an httpx2.Response such as an error. Every request
    body is kept. A call past the end of the script gets a 400 that says so, which ends a
    meshloop run at once, so an unexpected call shows up in the run's error.
    """

    def __init__(self) -> None:
        self.script: list[dict | httpx2.Response] = []
        self.bodies: list[dict] = []

    def answer(self, *replies: dict | httpx2.Response) -> None:
        self.script.extend(replies)

    def adapter(self) -> AnthropicAdapter:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))
        return AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test-key", provider_id="anthropic",
                                model=SONNET, http_client=client)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        if not self.script:
            return error_response(400, "invalid_request_error", f"FakeClaude: unexpected call #{len(self.bodies)}")
        reply = self.script.pop(0)
        return reply if isinstance(reply, httpx2.Response) else sse_response(reply)


class FakeOpenAI:
    """OpenAI's chat-completions API, behind InferRoute's OpenAIAdapter (httpx.MockTransport).

    Scripted like FakeClaude: each call takes the next httpx.Response, or raises the next
    exception (httpx.ReadTimeout: the request went out and no answer came).
    """

    def __init__(self) -> None:
        self.script: list[httpx.Response | Exception] = []
        self.bodies: list[dict] = []

    def answer(self, *replies: httpx.Response | Exception) -> None:
        self.script.extend(replies)

    def adapter(self) -> OpenAIAdapter:
        return OpenAIAdapter("https://api.openai.test/v1", "sk-openai-test-key", provider_id="openai",
                             model_mapping={"auto": GPT_MINI, "default": GPT_MINI},
                             transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        if not self.script:
            return openai_error(400, f"FakeOpenAI: unexpected call #{len(self.bodies)}")
        reply = self.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def openai_reply(content: str | None = None, *, tool_calls: list[dict] | None = None,
                 finish_reason: str = "stop", usage: dict | None = None, model: str = GPT_MINI) -> httpx.Response:
    message_body: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message_body["tool_calls"] = tool_calls
    return httpx.Response(200, json={
        "id": "chatcmpl-fake", "object": "chat.completion", "created": 1_766_620_800, "model": model,
        "choices": [{"index": 0, "message": message_body, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72},
    })


def openai_tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def openai_error(status: int, detail: str, *, param: str | None = None) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": detail, "type": "invalid_request_error",
                                                  "param": param, "code": None}})


def claude_usage(input_tokens: int, output_tokens: int, *, cache_read: int = 0, cache_write: int = 0) -> dict:
    """Claude's usage block: input_tokens counts only the UNCACHED part of the prompt."""
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_write}


# ---------------------------------------------------------------------------------------------
# The gateway, and the agents that call it
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Exchange:
    """One request meshloop sent the gateway, and the gateway's reply."""

    request: httpx.Request
    status: int
    headers: httpx.Headers
    body: dict

    @property
    def sent(self) -> dict:
        return json.loads(self.request.content)


class GatewayTransport(httpx.ASGITransport):
    """The in-process way into the app (no sockets), keeping every exchange, retries included."""

    def __init__(self) -> None:
        super().__init__(app=app)
        self.exchanges: list[Exchange] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        content = await response.aread()
        self.exchanges.append(Exchange(request, response.status_code, response.headers, json.loads(content)))
        return httpx.Response(response.status_code, headers=response.headers, content=content, request=request)


class NoEmbeddings:
    """The semantic cache's embedding model, absent (as without an OpenAI key): every semantic lookup misses."""

    async def embed(self, text: str) -> list[float]:
        raise RuntimeError("no embedding model in this test")


@dataclass
class Gateway:
    """The real InferRoute app with fakes only at the far end, and a tenant key to call it with."""

    harness: Harness
    auth: Authenticator
    quotas: QuotaEnforcer
    claude: FakeClaude
    openai: FakeOpenAI
    api_key: str
    transport: GatewayTransport = field(default_factory=GatewayTransport)
    waits: list[float] = field(default_factory=list)  # each pause meshloop took before a retry

    def agent(self, model: str, *, api_key: str | None = None, headers: dict[str, str] | None = None,
              extra_body: dict | None = None, **settings) -> Agent:
        """A meshloop Agent whose provider is the gateway, as `inferroute/<model>` would give it."""
        provider = OpenAICompatible(
            base_url=GATEWAY_URL, api_key=self.api_key if api_key is None else api_key, headers=headers,
            extra_body=extra_body, transport=self.transport, sleep=self._record_wait, rng=random.Random(0),
        )
        return Agent(model, provider=provider, **settings)

    async def _record_wait(self, seconds: float) -> None:
        self.waits.append(seconds)  # instead of sleeping: retries cost no time, and are visible

    @property
    def exchanges(self) -> list[Exchange]:
        return self.transport.exchanges

    @property
    def statuses(self) -> list[int]:
        return [exchange.status for exchange in self.exchanges]

    async def set_plan(self, **limits) -> None:
        await self.harness.keys.set_tenant_limits(TENANT, Limits(**limits))
        self.auth.forget()  # the key's cached lookup still holds the old plan

    def cache_responses(self) -> None:
        """The response cache as app/main.py builds it (on by default): exact, semantic, coalescing."""
        redis = self.harness.redis
        self.harness.set_state(cache_pipeline=CachePipeline(
            exact_cache=ExactMatchCache(redis), semantic_cache=SemanticCache(redis, NoEmbeddings()),
            coalescer=RequestCoalescer(), routing_service=app.state.routing_service,
        ))


def _register_providers(claude: AnthropicAdapter, openai: OpenAIAdapter) -> RoutingService:
    """Claude and OpenAI, registered with the catalogs and prices app/main.py gives them."""
    registry = ProviderRegistry(strategy=IntelligenceAware())  # main.py's strategy, minus the paid classifier
    registry.register("anthropic", claude, base_url="https://api.anthropic.test/v1", tier="premium",
                      cost_per_1m_input=2.0, cost_per_1m_output=10.0,
                      default_model=SONNET, model_patterns=("claude-*",))
    registry.register("openai", openai, base_url="https://api.openai.test/v1", tier="cheap",
                      cost_per_1m_input=0.15, cost_per_1m_output=0.60,
                      default_model=GPT_MINI, model_patterns=tuple(settings.openai_models.split(",")))
    service = RoutingService(registry)
    for provider in registry.get_all():
        service.register_circuit_breaker(provider.provider_id, CircuitBreaker(provider.provider_id))
    return service


@pytest_asyncio.fixture
async def gateway(monkeypatch, tmp_path):
    harness = Harness(monkeypatch, tmp_path)  # puts app.state back afterwards; captures usage rows
    claude, openai = FakeClaude(), FakeOpenAI()
    adapters = (claude.adapter(), openai.adapter())
    try:
        auth = harness.keys_mode()  # every call needs an ir_ key from tmp_path/keys.json
        harness.rate_limits()
        quotas = harness.quotas()
        harness.budgets()
        service = _register_providers(*adapters)
        harness.set_state(registry=service._registry, routing_service=service)
        api_key = await harness.issue(TENANT, "meshloop agents")
        yield Gateway(harness, auth, quotas, claude, openai, api_key)
    finally:
        harness.restore()
        for adapter in adapters:
            await adapter.close()


async def run(agent: Agent, input: str | None = None, **options) -> RunResult:
    """One run, then the agent's HTTP client is closed: it belongs to this test's event loop."""
    try:
        async with asyncio.timeout(RUN_TIMEOUT_S):
            return await agent.arun(input, **options)
    finally:
        await agent.aclose()


def replies(result: RunResult) -> list[ModelResponded]:
    return [event for event in result.events if isinstance(event, ModelResponded)]


def tool_results(result: RunResult) -> list[ToolFinished]:
    return [event for event in result.events if isinstance(event, ToolFinished)]


# ---------------------------------------------------------------------------------------------
# 1. A tool-using run finishes, and tool-call ids survive the round trip
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tool_using_run_on_claude_finishes_with_its_tool_call_ids_intact(gateway):
    gateway.claude.answer(
        message(text("Let me read it."), tool_use("toolu_01PLAN", "read_file", {"path": "plan.txt"}),
                stop_reason="tool_use"),
        message(text("The plan: ship the gateway on Friday.")),
    )
    result = await run(gateway.agent(SONNET, tools=[read_file], system="You manage a project."),
                       "What does plan.txt say?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert result.answer == "The plan: ship the gateway on Friday."
    first, second = replies(result)
    assert first.finish_reason == "tool_calls" and second.finish_reason == "stop"
    assert [(c.id, c.name, json.loads(c.arguments)) for c in first.message.tool_calls] == [
        ("toolu_01PLAN", "read_file", {"path": "plan.txt"})]
    assert [(r.call_id, r.output) for r in tool_results(result)] == [("toolu_01PLAN", PLAN)]

    # meshloop's second request carried the call and its result under Claude's id ...
    sent = gateway.exchanges[1].sent["messages"]
    assert sent[2]["content"] == "Let me read it." and sent[2]["tool_calls"][0]["id"] == "toolu_01PLAN"
    assert sent[3] == {"role": "tool", "tool_call_id": "toolu_01PLAN", "content": PLAN}
    # ... and InferRoute handed both to Claude under that same id.
    to_claude = gateway.claude.bodies[1]
    # The gateway's default cache breakpoint follows the system prompt (G5).
    assert to_claude["system"] == [{"type": "text", "text": "You manage a project.",
                                    "cache_control": {"type": "ephemeral"}}]
    assert to_claude["messages"][1] == {"role": "assistant", "content": [
        {"type": "text", "text": "Let me read it."},
        {"type": "tool_use", "id": "toolu_01PLAN", "name": "read_file", "input": {"path": "plan.txt"}}]}
    assert to_claude["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_01PLAN", "content": PLAN}]}
    assert to_claude["tools"][0]["name"] == "read_file"
    assert gateway.statuses == [200, 200] and gateway.waits == []


@pytest.mark.asyncio
async def test_a_tool_using_run_on_openai_finishes_with_its_tool_call_ids_intact(gateway):
    gateway.openai.answer(
        openai_reply(tool_calls=[openai_tool_call("call_7Qx", "read_file", {"path": "plan.txt"})],
                     finish_reason="tool_calls"),
        openai_reply("The plan: ship the gateway on Friday."),
    )
    result = await run(gateway.agent(GPT_MINI, tools=[read_file]), "What does plan.txt say?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert result.answer == "The plan: ship the gateway on Friday."
    assert [c.id for c in replies(result)[0].message.tool_calls] == ["call_7Qx"]
    assert [(r.call_id, r.output) for r in tool_results(result)] == [("call_7Qx", PLAN)]
    to_openai = gateway.openai.bodies[1]["messages"]
    assert to_openai[1]["tool_calls"] == [openai_tool_call("call_7Qx", "read_file", {"path": "plan.txt"})]
    assert to_openai[2] == {"role": "tool", "tool_call_id": "call_7Qx", "content": PLAN}
    assert gateway.statuses == [200, 200]


# ---------------------------------------------------------------------------------------------
# 2. Usage, prompt-cache tokens and cost reach meshloop's books
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_claude_cache_reads_writes_and_their_cost_reach_meshloop(gateway):
    # Turn 1 writes the prompt prefix to Claude's cache; turn 2 reads it back and writes the new tail.
    gateway.claude.answer(
        message(tool_use("toolu_01", "read_file", {"path": "plan.txt"}), stop_reason="tool_use",
                usage=claude_usage(300, 50, cache_write=4_000)),
        message(text("Ship on Friday."), usage=claude_usage(120, 80, cache_read=4_000, cache_write=350)),
    )
    result = await run(gateway.agent(SONNET, tools=[read_file], budget_usd=1.0), "What does plan.txt say?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    # On the wire, prompt_tokens is inclusive: Claude's uncached input plus every cached token.
    # (Checked here too because meshloop re-adds cache tokens to a prompt_tokens smaller than
    # them, which would hide an exclusive count from the checks on meshloop's side below.)
    assert [e.body["usage"] for e in gateway.exchanges] == [
        {"prompt_tokens": 4_300, "completion_tokens": 50, "total_tokens": 4_350,
         "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4_000}},
        {"prompt_tokens": 4_470, "completion_tokens": 80, "total_tokens": 4_550,
         "prompt_tokens_details": {"cached_tokens": 4_000, "cache_write_tokens": 350}},
    ]
    first, second = replies(result)
    assert first.usage == Usage(input_tokens=4_300, output_tokens=50, cache_read_tokens=0, cache_write_tokens=4_000)
    assert second.usage == Usage(input_tokens=4_470, output_tokens=80, cache_read_tokens=4_000,
                                 cache_write_tokens=350)
    # Claude Sonnet 5.5, USD per 1M tokens: input 2.00, cache read 0.10, 5-minute cache write 2.50, output 10.00.
    #   turn 1:  300 x 2.00 + 4000 x 2.50 + 50 x 10                 = 11,100 -> $0.011100
    #   turn 2:  120 x 2.00 + 4000 x 0.10 + 350 x 2.50 + 80 x 10    =  2,315 -> $0.002315
    assert first.cost_usd == pytest.approx(0.0111)
    assert second.cost_usd == pytest.approx(0.002315)
    assert result.cost_usd == pytest.approx(0.013415)
    assert result.usage == Usage(input_tokens=8_770, output_tokens=130, cache_read_tokens=4_000,
                                 cache_write_tokens=4_350)
    assert [e.body["cost_usd"] for e in gateway.exchanges] == pytest.approx([0.0111, 0.002315])
    assert gateway.claude.bodies[0]["cache_control"] == {"type": "ephemeral"}  # InferRoute asked Claude to cache


@pytest.mark.asyncio
async def test_openai_cached_tokens_and_their_cost_reach_meshloop(gateway):
    gateway.openai.answer(openai_reply("Ship on Friday.", usage={
        "prompt_tokens": 2_000, "completion_tokens": 100, "total_tokens": 2_100,
        "prompt_tokens_details": {"cached_tokens": 1_536}}))
    result = await run(gateway.agent(GPT_MINI), "What is the plan?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert result.usage == Usage(input_tokens=2_000, output_tokens=100, cache_read_tokens=1_536)
    # gpt-4o-mini, USD per 1M: input 0.15, cached input 0.075, output 0.60.
    #   464 x 0.15 + 1536 x 0.075 + 100 x 0.60 = 244.8 -> $0.0002448
    assert result.cost_usd == pytest.approx(0.0002448)


# ---------------------------------------------------------------------------------------------
# 3. The model meshloop names is the model that answers, and meshloop logs it
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_pinned_model_is_the_one_that_answers_and_meshloop_logs_it(gateway):
    # The gateway's default Claude model is Sonnet; the agent pins Haiku.
    gateway.claude.answer(message(text("Friday."), model=HAIKU, usage=claude_usage(1_000, 100)))
    result = await run(gateway.agent(HAIKU), "When do we ship?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert gateway.claude.bodies[0]["model"] == HAIKU  # what Claude was asked for
    routing = gateway.exchanges[0].body["x_routing"]
    assert (routing["model"], routing["requested_model"], routing["provider"]) == (HAIKU, HAIKU, "anthropic")
    (reply,) = replies(result)
    assert reply.model == HAIKU  # meshloop's log names the model that answered
    # ... and it is billed at Haiku's rates, not Sonnet's: 1000 x 0.10 + 100 x 0.50 = 150 -> $0.00015
    assert reply.cost_usd == pytest.approx(0.00015)


@pytest.mark.asyncio
async def test_meshloop_logs_the_snapshot_openai_says_answered_not_the_name_it_asked_for(gateway):
    gateway.openai.answer(openai_reply("Friday.", model="gpt-4o-mini-2024-07-18"))
    result = await run(gateway.agent(GPT_MINI), "When do we ship?")

    assert gateway.openai.bodies[0]["model"] == GPT_MINI
    assert gateway.exchanges[0].body["x_routing"]["model"] == "gpt-4o-mini-2024-07-18"
    (reply,) = replies(result)
    assert reply.model == "gpt-4o-mini-2024-07-18"
    assert reply.cost_usd == pytest.approx((60 * 0.15 + 12 * 0.60) / 1e6)  # a snapshot is priced as its family


@pytest.mark.asyncio
async def test_with_auto_the_gateway_picks_and_meshloop_logs_the_model_it_picked(gateway):
    gateway.claude.answer(message(text("Friday.")))
    gateway.openai.answer(openai_reply("Friday."))
    result = await run(gateway.agent("auto"), "When do we ship?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    picked = gateway.exchanges[0].body["x_routing"]["model"]
    assert picked in (SONNET, GPT_MINI)  # whichever the router chose ...
    assert replies(result)[0].model == picked  # ... is in meshloop's log, never "auto"


OPUS, OPUS_FALLBACK = "claude-opus-5-5", "claude-opus-5"


@pytest.mark.asyncio
async def test_a_server_side_fallback_is_logged_as_the_model_that_answered_and_billed_per_attempt(gateway):
    # Pinning is exact, with one exception InferRoute turns on by default for Opus 5.5: when
    # it declines, Claude's server-side fallback answers with another model, in the same call.
    gateway.claude.answer(message(
        fallback(OPUS, OPUS_FALLBACK), text("Here is the draft."), model=OPUS_FALLBACK,
        usage={**claude_usage(300, 40), "iterations": [
            {"type": "message", **claude_usage(300, 0)},
            {"type": "fallback_message", "model": OPUS_FALLBACK, **claude_usage(300, 40)}]},
    ))
    result = await run(gateway.agent(OPUS), "Draft the outreach email.")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert gateway.claude.bodies[0]["fallbacks"] == "default"
    routing = gateway.exchanges[0].body["x_routing"]
    assert (routing["model"], routing["requested_model"], routing["fallback_from"]) == (OPUS_FALLBACK, OPUS, OPUS)
    (reply,) = replies(result)
    assert reply.model == OPUS_FALLBACK
    # Each attempt at its own model's rates, USD per 1M: Opus 5.5 input 4.00; Opus 5 input 5.00, output 25.00.
    #   300 x 4.00 + (300 x 5.00 + 40 x 25.00) = 3,700 -> $0.0037
    assert reply.cost_usd == pytest.approx(0.0037)
    assert reply.usage == Usage(input_tokens=600, output_tokens=40)


# ---------------------------------------------------------------------------------------------
# 4. How a run stops: the output limit, a refusal, an unknown price under a budget
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_claude_reply_cut_off_by_its_output_limit_is_meshloops_max_tokens_stop(gateway):
    gateway.claude.answer(message(text("The plan is to ship the"), stop_reason="max_tokens"))
    result = await run(gateway.agent(SONNET, max_output_tokens=6), "What is the plan?")

    assert result.stop_reason is StopReason.MAX_TOKENS
    assert result.answer == "The plan is to ship the"  # the partial reply is kept
    assert replies(result)[0].finish_reason == "length"
    assert gateway.claude.bodies[0]["max_tokens"] == 6  # meshloop's limit reached Claude


@pytest.mark.asyncio
async def test_an_openai_reply_cut_off_by_its_output_limit_is_meshloops_max_tokens_stop(gateway):
    gateway.openai.answer(openai_reply("The plan is to ship the", finish_reason="length"))
    result = await run(gateway.agent(GPT_MINI, max_output_tokens=6), "What is the plan?")

    assert result.stop_reason is StopReason.MAX_TOKENS
    assert result.answer == "The plan is to ship the"
    assert gateway.openai.bodies[0]["max_tokens"] == 6


@pytest.mark.asyncio
async def test_a_refusal_ends_the_run_as_a_content_filter_stop_never_as_an_answer(gateway):
    gateway.claude.answer(message(stop_reason="refusal"))
    result = await run(gateway.agent(SONNET), "Write the outreach email.")

    if hasattr(StopReason, "REFUSED"):
        # meshloop from agent-mesh dcddf4f on (CI's pin, ADR 0007 E): a stop of its own, which a
        # caller can tell from a broken run, carrying the refusal text the gateway sent.
        assert result.stop_reason is StopReason.REFUSED
        assert result.error == "The model declined to answer."
    else:  # earlier meshloop (agent-mesh master before that branch merges)
        assert result.stop_reason is StopReason.ERROR
        assert "content filter" in result.error
    assert result.answer is None
    assert replies(result)[0].finish_reason == "content_filter"


UNPRICED = "claude-unpriced-test"  # served by the claude-* catalog, absent from the price table


@pytest.mark.asyncio
async def test_an_unknown_price_stops_a_budgeted_run_and_not_an_unbudgeted_one(gateway):
    assert price_for(UNPRICED) is None  # the premise: InferRoute has no price for this model
    tool_turn = message(tool_use("toolu_01", "read_file", {"path": "plan.txt"}), model=UNPRICED,
                        stop_reason="tool_use")
    answer = message(text("Ship on Friday."), model=UNPRICED)

    gateway.claude.answer(tool_turn, answer)
    budgeted = await run(gateway.agent(UNPRICED, tools=[read_file], budget_usd=1.0), "What does plan.txt say?")
    assert gateway.exchanges[0].body["cost_usd"] is None
    assert gateway.exchanges[0].body["x_routing"]["cost_status"] == "unknown"
    assert budgeted.stop_reason is StopReason.ERROR
    assert "cost of a call" in budgeted.error and "unknown" in budgeted.error
    assert budgeted.cost_usd is None
    assert tool_results(budgeted) == []  # it stopped before running the tool
    assert len(gateway.claude.bodies) == 1

    gateway.claude.script.clear()
    gateway.claude.answer(tool_turn, answer)
    unbudgeted = await run(gateway.agent(UNPRICED, tools=[read_file]), "What does plan.txt say?")
    assert unbudgeted.stop_reason is StopReason.ANSWER, unbudgeted.error
    assert unbudgeted.answer == "Ship on Friday." and unbudgeted.cost_usd is None


# ---------------------------------------------------------------------------------------------
# 5. Errors: what meshloop retries, and what ends the run at once
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tenant_over_its_usd_budget_gets_a_402_and_the_run_ends_without_a_retry(gateway):
    await gateway.set_plan(monthly_usd=0.0001)
    result = await run(gateway.agent(SONNET, tools=[read_file], max_output_tokens=4_000), "What does plan.txt say?")

    assert result.stop_reason is StopReason.ERROR
    assert "HTTP 402" in result.error and "budget_exceeded" in result.error
    assert gateway.statuses == [402] and gateway.waits == []  # asked once: a 402 is not retried
    assert gateway.claude.bodies == []  # refused before any provider was called


@pytest.mark.asyncio
@pytest.mark.parametrize("model,upstream_error", [
    (SONNET, error_response(400, "invalid_request_error", "tools.0.input_schema: JSON schema is invalid")),
    (GPT_MINI, openai_error(400, "Invalid schema for function 'read_file'", param="tools[0].function.parameters")),
], ids=["claude", "openai"])
async def test_an_upstream_400_reaches_meshloop_as_an_error_it_does_not_retry(gateway, model, upstream_error):
    fake = gateway.claude if model == SONNET else gateway.openai
    fake.answer(upstream_error)
    result = await run(gateway.agent(model, tools=[read_file]), "What does plan.txt say?")

    assert result.stop_reason is StopReason.ERROR
    # The status, and a fixed text: the provider's own words stay in the gateway's log (SEC-G18).
    assert "HTTP 400" in result.error and "refused the request as invalid" in result.error
    assert "JSON schema is invalid" not in result.error and "Invalid schema" not in result.error
    assert gateway.statuses == [400] and gateway.waits == []  # a 400 is never turned into a retryable 502
    assert len(fake.bodies) == 1  # and InferRoute did not fail over or retry it either


@pytest.mark.asyncio
async def test_a_rate_limited_provider_makes_meshloop_wait_the_seconds_inferroute_sends(gateway):
    gateway.claude.answer(error_response(429, "rate_limit_error", "Slow down", headers={"retry-after": "7"}),
                          message(text("Friday.")))
    # The gateway keeps calls from the provider for those 7 s too: its clock moves as meshloop waits.
    app.state.routing_service._failover_chain._retry_after._clock = lambda: sum(gateway.waits)
    result = await run(gateway.agent(SONNET), "When do we ship?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert gateway.statuses == [429, 200]
    assert gateway.exchanges[0].headers["retry-after"] == "7"  # a delay in seconds
    assert gateway.waits == [7.0]  # meshloop waited exactly that long, then retried


@pytest.mark.asyncio
async def test_an_exhausted_token_quota_ends_the_run_at_once_rather_than_waiting_for_nothing(gateway, monkeypatch):
    await gateway.set_plan(daily_tokens=1_000_000)  # one call fits in it: a quota too small for any call is a 400
    await gateway.quotas.consume(tenant_id_for_name(TENANT), 1_000_000)  # today's tokens are used up
    monkeypatch.setattr(gateway.quotas, "_seconds_until_midnight_utc", lambda: 5 * 3600)  # resets in 5 h
    result = await run(gateway.agent(SONNET), "When do we ship?")

    assert gateway.exchanges[0].body["error"]["code"] == "quota_exceeded"
    assert gateway.exchanges[0].headers["retry-after"] == str(5 * 3600)  # InferRoute's side: a delay in seconds
    # A run that is out of quota can be resumed once the quota resets, so it is not an error (agent-mesh ADR 0004).
    assert result.stop_reason is StopReason.PROVIDER_UNAVAILABLE and gateway.claude.bodies == []
    assert gateway.statuses == [429] and gateway.waits == []  # meshloop's side: no wait, no retry


@pytest.mark.asyncio
async def test_a_model_no_provider_serves_is_a_404_that_ends_the_run_at_once(gateway):
    result = await run(gateway.agent("mistral-large-2"), "When do we ship?")

    assert result.stop_reason is StopReason.ERROR
    assert "HTTP 404" in result.error and "model_not_found" in result.error
    assert gateway.statuses == [404] and gateway.waits == []
    assert gateway.claude.bodies == [] and gateway.openai.bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key,code", [("", "missing_api_key"), ("ir_" + "x" * 43, "invalid_api_key")],
                         ids=["no-key", "unknown-key"])
async def test_an_agent_without_a_valid_key_is_refused_and_the_run_ends_at_once(gateway, api_key, code):
    result = await run(gateway.agent(SONNET, api_key=api_key), "When do we ship?")

    assert result.stop_reason is StopReason.ERROR
    assert "HTTP 401" in result.error and code in result.error
    assert gateway.statuses == [401] and gateway.claude.bodies == []


def _reads_the_billing_signal() -> bool:
    """Whether the meshloop under test stops retrying on InferRoute's billing signal.

    InferRoute says it on every error (X-InferRoute-Billed), and on a maybe or a yes also
    with x-should-retry: false. agent-mesh's m0/integration branch (CI's pin) honours the
    latter; an older master retries by status alone.
    """
    from meshloop.providers import openai_compat
    source = inspect.getsource(openai_compat).lower()
    return "x-inferroute-billed" in source or "x-should-retry" in source


def _timeouts(n: int) -> list[httpx.ReadTimeout]:
    request = httpx.Request("POST", "https://api.openai.test/v1/chat/completions")
    return [httpx.ReadTimeout("the provider took too long", request=request) for _ in range(n)]


@pytest.mark.asyncio
async def test_after_a_504_that_may_be_billed_each_attempt_reaches_one_provider_once_and_is_charged(gateway):
    # Q-07 and package 6 (PAY-ONCE): what InferRoute does after a provider took the request and did not
    # answer, whatever the meshloop under test then does. Every reply says maybe billed, in its
    # header and its code; no attempt is sent to a second provider or sent again; each is charged.
    await gateway.set_plan(monthly_usd=5.0)
    gateway.openai.answer(*_timeouts(3))
    result = await run(gateway.agent(GPT_MINI), "Draft the launch plan.")

    assert result.stop_reason is not StopReason.ANSWER
    assert 1 <= len(gateway.exchanges) <= 3  # meshloop's own rule: at most two retries
    for exchange in gateway.exchanges:
        assert exchange.status == 504  # unchanged, so an older client works as before
        assert (exchange.headers["x-inferroute-billed"], exchange.headers["x-should-retry"]) == ("maybe", "false")
        assert exchange.body["error"]["code"] == "upstream_timeout_maybe_billed"
    assert len(gateway.openai.bodies) == len(gateway.exchanges) and gateway.claude.bodies == []
    unanswered = [row for row in gateway.harness.usage_rows if row["routing_decision"] == "attempt:unanswered"]
    assert len(unanswered) == len(gateway.exchanges)  # each paid attempt is on the tenant's books


@pytest.mark.asyncio
@pytest.mark.xfail(condition=not _reads_the_billing_signal(), strict=True, reason=(
    "This meshloop retries a 504 by its status alone, so a call the provider may have billed is paid "
    "for up to three times. The shared billing contract: meshloop never retries a reply whose "
    "X-InferRoute-Billed is maybe or yes (and honours x-should-retry: false). The condition lifts "
    "itself once the meshloop under test reads either header."))
async def test_after_a_504_that_may_be_billed_meshloop_does_not_pay_for_the_call_again(gateway):
    gateway.openai.answer(*_timeouts(3))
    result = await run(gateway.agent(GPT_MINI), "Draft the launch plan.")

    assert result.stop_reason is not StopReason.ANSWER
    assert gateway.statuses == [504] and gateway.waits == []  # one paid attempt: the run decides what next
    assert len(gateway.openai.bodies) == 1


@pytest.mark.asyncio
async def test_a_502_that_billed_nothing_is_still_retried_by_meshloop_and_the_retry_answers(gateway):
    # The other side of the contract: X-InferRoute-Billed: no keeps the old retry rule.
    gateway.openai.answer(openai_error(500, "internal error"), openai_reply("Friday."))
    result = await run(gateway.agent(GPT_MINI), "When do we ship?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    assert gateway.statuses == [502, 200]
    assert gateway.exchanges[0].headers["x-inferroute-billed"] == "no"
    assert "x-should-retry" not in gateway.exchanges[0].headers


# ---------------------------------------------------------------------------------------------
# 6. A resumed run: its log already holds tool turns
# ---------------------------------------------------------------------------------------------


class ProcessCrashed(Exception):
    """Stands in for the process dying."""


class CrashAfterToolResult(Hooks):
    def on_event(self, run_id, record):
        if isinstance(record.event, ToolFinished):
            raise ProcessCrashed  # the result is on disk; the next model call never happens


@pytest.mark.asyncio
async def test_a_resumed_run_whose_log_holds_a_tool_turn_finishes_through_the_gateway(gateway, tmp_path):
    runs = tmp_path / "runs"
    # A run starts on meshloop's scripted model and dies right after its tool result is stored.
    # Its log now holds an assistant turn with content null and one tool call.
    first = Agent(SONNET, provider=FakeLLM(calls(call("read_file", {"path": "plan.txt"}, id="toolu_01PLAN"))),
                  tools=[read_file], journal=JsonlJournal(runs), hooks=[CrashAfterToolResult()])
    with pytest.raises(ProcessCrashed):
        await first.arun("What does plan.txt say?", run_id="run-1")

    # A new process picks the run up from its log, through InferRoute.
    gateway.claude.answer(message(text("The plan: ship the gateway on Friday.")))
    resumed = await run(gateway.agent(SONNET, tools=[read_file], journal=JsonlJournal(runs)), run_id="run-1")

    assert resumed.stop_reason is StopReason.ANSWER, resumed.error
    assert resumed.answer == "The plan: ship the gateway on Friday."
    assert resumed.turns == 2 and len(tool_results(resumed)) == 1  # the tool did not run again
    assert gateway.statuses == [200]
    sent = gateway.exchanges[0].sent["messages"]
    assert sent[1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "toolu_01PLAN", "type": "function", "function": {"name": "read_file",
                                                                "arguments": '{"path": "plan.txt"}'}}]}
    assert gateway.claude.bodies[0]["messages"][1:] == [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_01PLAN", "name": "read_file", "input": {"path": "plan.txt"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01PLAN", "content": PLAN}]},
    ]


# ---------------------------------------------------------------------------------------------
# 7. The response cache (on by default): a repeat is free, and an agent can opt out
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cached_reply_costs_a_known_zero_and_no_store_gets_a_fresh_one(gateway):
    gateway.cache_responses()
    gateway.claude.answer(message(text("Friday.")), message(text("Still Friday.")))

    first = await run(gateway.agent(SONNET, budget_usd=1.0), "When do we ship?")
    repeat = await run(gateway.agent(SONNET, budget_usd=1.0), "When do we ship?")
    fresh = await run(gateway.agent(SONNET, headers={"Cache-Control": "no-store"}), "When do we ship?")

    assert [r.answer for r in (first, repeat, fresh)] == ["Friday.", "Friday.", "Still Friday."]
    assert [e.body["x_routing"]["cache_status"] for e in gateway.exchanges] == ["upstream", "exact", "upstream"]
    assert first.cost_usd > 0
    assert repeat.stop_reason is StopReason.ANSWER and repeat.cost_usd == 0.0  # paid once, known, not unknown
    assert len(gateway.claude.bodies) == 2  # the repeat never reached Claude


# ---------------------------------------------------------------------------------------------
# 8. Attribution: what a run was for is logged with its usage, and never reaches the provider
# ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_runs_metadata_is_logged_with_its_usage_and_never_sent_to_the_provider(gateway):
    gateway.claude.answer(message(text("Friday.")))
    agent = gateway.agent(
        SONNET,
        extra_body={"metadata": {"campaign": "launch", "run_id": "run-42"}},  # OpenAI's body field
        headers={"X-InferRoute-Metadata": json.dumps({"step": "draft", "campaign": "from-header"})},
    )
    result = await run(agent, "When do we ship?")

    assert result.stop_reason is StopReason.ANSWER, result.error
    (row,) = gateway.harness.usage_rows
    assert row["metadata"] == {"step": "draft", "campaign": "launch", "run_id": "run-42"}  # the body wins a clash
    assert row["request_id"] == gateway.exchanges[0].headers["x-request-id"]  # one id joins reply and row
    # InferRoute's own field stays in the gateway: Claude's metadata carries the tenant's upstream ID alone.
    assert gateway.claude.bodies[0]["metadata"] == {"user_id": upstream_id_for(tenant_id_for_name(TENANT))}
