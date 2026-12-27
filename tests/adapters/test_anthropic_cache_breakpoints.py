"""Claude prompt-cache breakpoints: the gateway's default, and the ones a client places (G5).

Every Claude call used to get top-level automatic caching and nothing else:
the breakpoint landed after the prompt's last block, so a request that ends
in unique content paid the write premium on bytes never read back, and a
client could neither choose the 1-hour lifetime, nor opt out, nor place a
breakpoint (cache_control on a content part was a 400). Now:

- by default, one breakpoint after the system prompt (or the last tool, with
  no system prompt) plus automatic caching for the conversation tail, both
  at 5 minutes, as Claude's guide advises for agent loops;
- `prompt_cache` ("5m", "1h", "off") sets that per request;
- `cache_control` ({"type": "ephemeral", "ttl"}) on a text part or a tool
  places a breakpoint there, the convention OpenRouter and LiteLLM use. It
  never reaches OpenAI, never splits the response cache, and never changes a
  question's digest;
- 1-hour writes are billed at their own rate, and held at it.

The SDK serializes every request (FakeAnthropic is the HTTP end), so what
is checked is what Claude would receive.
"""
import pytest

from app.adapters.anthropic import AnthropicAdapter, question_digest
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import build_payload
from app.budget.estimate import attempt_usd, call_bound
from app.cache.exact_cache import request_hash
from app.gateway.errors import from_validation_error
from app.gateway.models import InferRouteRequest, InferRouteUsage
from app.routing.pricing import cost_of_call, price_for
from app.routing.strategies import ProviderHealth
from tests.adapters.anthropic_fake import FakeAnthropic, message, text

EPHEMERAL = {"type": "ephemeral"}
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}
SYSTEM = {"role": "system", "content": "You are a careful agent."}
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}


def _adapter(fake: FakeAnthropic | None = None, **kw) -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test",
                            http_client=(fake or FakeAnthropic()).http_client(), **kw)


def _request(*messages: dict, **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "claude-sonnet-5-5", "messages": list(messages), **fields})


def _user(*parts: dict) -> dict:
    return {"role": "user", "content": list(parts)}


def _part(value: str, cache_control: dict | None = None) -> dict:
    part = {"type": "text", "text": value}
    if cache_control is not None:
        part["cache_control"] = cache_control
    return part


async def _sent(request: InferRouteRequest, **adapter_options) -> dict:
    """The body Claude gets for `request`, serialized by the SDK."""
    fake = FakeAnthropic(message(text("ok")))
    await _adapter(fake, **adapter_options).complete(request)
    return fake.last_body


def _unsupported(request: InferRouteRequest) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        _adapter().build_params(request)
    assert (caught.value.kind, caught.value.status) == (FailureKind.UNSUPPORTED, 400)
    return caught.value


# ----------------------------------------------------------------------
# The gateway's default
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_by_default_a_breakpoint_follows_the_system_prompt_and_automatic_caching_takes_the_tail():
    body = await _sent(_request(SYSTEM, {"role": "user", "content": "hi"}))
    assert body["system"] == [{"type": "text", "text": "You are a careful agent.", "cache_control": EPHEMERAL}]
    assert body["cache_control"] == EPHEMERAL


@pytest.mark.asyncio
async def test_with_no_system_prompt_the_default_breakpoint_follows_the_tools():
    body = await _sent(_request({"role": "user", "content": "hi"}, tools=[TOOL, TOOL | {
        "function": {"name": "fetch", "parameters": {"type": "object", "properties": {}}}}]))
    assert "cache_control" not in body["tools"][0]
    assert body["tools"][1]["cache_control"] == EPHEMERAL
    assert body["cache_control"] == EPHEMERAL


@pytest.mark.asyncio
async def test_a_request_may_choose_the_one_hour_lifetime():
    body = await _sent(_request(SYSTEM, {"role": "user", "content": "hi"}, prompt_cache="1h"))
    assert body["system"][0]["cache_control"] == ONE_HOUR
    assert body["cache_control"] == ONE_HOUR


@pytest.mark.asyncio
async def test_a_request_may_opt_out_of_caching():
    body = await _sent(_request(SYSTEM, {"role": "user", "content": "hi"}, tools=[TOOL], prompt_cache="off"))
    assert body["system"] == "You are a careful agent."
    assert "cache_control" not in body and "cache_control" not in body["tools"][0]


@pytest.mark.asyncio
async def test_the_operator_switch_still_turns_the_gateways_own_breakpoints_off():
    body = await _sent(_request(SYSTEM, {"role": "user", "content": "hi"}), prompt_caching=False)
    assert body["system"] == "You are a careful agent." and "cache_control" not in body


def test_an_unknown_prompt_cache_value_is_a_400_naming_it():
    with pytest.raises(Exception) as caught:
        _request({"role": "user", "content": "hi"}, prompt_cache="24h")
    error = from_validation_error(caught.value)
    assert (error.status, error.param) == (400, "prompt_cache")


# ----------------------------------------------------------------------
# Breakpoints the client places
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_breakpoint_on_a_user_text_part_goes_on_that_block_and_replaces_the_system_default():
    body = await _sent(_request(SYSTEM, _user(_part("shared context", ONE_HOUR), _part("the question"))))
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "shared context", "cache_control": ONE_HOUR},
        {"type": "text", "text": "the question"}]
    assert body["system"] == "You are a careful agent."  # the client chose where the breakpoints go
    assert body["cache_control"] == EPHEMERAL  # the tail still caches


@pytest.mark.asyncio
async def test_a_breakpoint_inside_the_system_prompt_splits_it_there_and_keeps_its_text():
    body = await _sent(_request(
        {"role": "system", "content": [_part("Stable core.", EPHEMERAL), _part(" Today is Friday.")]},
        {"role": "developer", "content": "Answer in English."},
        {"role": "user", "content": "hi"}))
    assert body["system"] == [
        {"type": "text", "text": "Stable core.", "cache_control": EPHEMERAL},
        {"type": "text", "text": " Today is Friday.\n\nAnswer in English."}]


@pytest.mark.asyncio
async def test_a_breakpoint_on_a_tool_goes_on_that_tool():
    body = await _sent(_request({"role": "user", "content": "hi"}, tools=[TOOL | {"cache_control": ONE_HOUR}]))
    assert body["tools"][0]["cache_control"] == ONE_HOUR


@pytest.mark.asyncio
async def test_a_breakpoint_on_a_tool_result_goes_on_its_tool_result_block():
    body = await _sent(_request(
        {"role": "user", "content": "look it up"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "toolu_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": [_part("a long result", EPHEMERAL)]},
        tools=[TOOL]))
    [result] = body["messages"][2]["content"]
    assert result == {"type": "tool_result", "tool_use_id": "toolu_1", "content": "a long result",
                      "cache_control": EPHEMERAL}


@pytest.mark.asyncio
async def test_a_breakpoint_on_the_last_block_makes_the_automatic_one_redundant_so_it_is_not_sent():
    # Claude refuses an explicit marker on the last block whose lifetime differs from the top-level one.
    body = await _sent(_request(_user(_part("question", ONE_HOUR))))
    assert body["messages"][0]["content"][0]["cache_control"] == ONE_HOUR
    assert "cache_control" not in body


def test_a_breakpoint_on_an_assistant_turn_is_unsupported():
    error = _unsupported(_request(
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [_part("hello", EPHEMERAL)]},
        {"role": "user", "content": "go on"}))
    assert error.param == "messages[1].content[0].cache_control"


def test_a_breakpoint_on_a_later_system_message_is_unsupported():
    error = _unsupported(_request(
        {"role": "user", "content": "hi"}, {"role": "system", "content": [_part("now formal", EPHEMERAL)]}))
    assert error.param == "messages[1].content[0].cache_control"


def test_more_than_four_breakpoints_are_refused_before_the_call():
    # Claude takes four, the automatic one for the tail included.
    parts = [_part(f"chunk {i}", EPHEMERAL) for i in range(4)] + [_part("question")]
    error = _unsupported(_request(_user(*parts)))
    assert error.param == "cache_control"
    _adapter().build_params(_request(_user(*parts), prompt_cache="off"))  # four, with no automatic one: fine


def test_a_one_hour_breakpoint_after_a_five_minute_one_is_refused_before_the_call():
    # Claude's rule: longer lifetimes first.
    error = _unsupported(_request(_user(_part("a", EPHEMERAL), _part("b", ONE_HOUR), _part("c"))))
    assert error.param == "cache_control"
    error = _unsupported(_request(_user(_part("a", EPHEMERAL), _part("b")), prompt_cache="1h"))
    assert error.param == "prompt_cache"


@pytest.mark.parametrize("cache_control", [{"type": "persistent"}, {"type": "ephemeral", "ttl": "2h"},
                                           {"type": "ephemeral", "scope": "global"}])
def test_a_cache_control_claude_does_not_take_is_a_400_naming_it(cache_control):
    with pytest.raises(Exception) as caught:
        _request(_user(_part("x", cache_control)))
    error = from_validation_error(caught.value)
    assert error.status == 400
    assert error.param.startswith("messages[0].content[0].cache_control")


# ----------------------------------------------------------------------
# Breakpoints are Claude's alone, and change no answer
# ----------------------------------------------------------------------

def test_openai_never_receives_a_breakpoint_or_prompt_cache():
    request = _request(_user(_part("x", EPHEMERAL)), tools=[TOOL | {"cache_control": EPHEMERAL}], prompt_cache="1h")
    payload = build_payload(request, "gpt-4o")
    assert "prompt_cache" not in payload
    assert payload["messages"][0]["content"] == [{"type": "text", "text": "x"}]
    assert "cache_control" not in payload["tools"][0]


def test_breakpoints_neither_split_the_response_cache_nor_change_a_questions_digest():
    plain = _request(_user(_part("x")), tools=[TOOL])
    marked = _request(_user(_part("x", ONE_HOUR)), tools=[TOOL | {"cache_control": EPHEMERAL}], prompt_cache="1h")
    assert request_hash(plain) == request_hash(marked)
    assert question_digest(plain.messages[0]) == question_digest(marked.messages[0])


# ----------------------------------------------------------------------
# The 1-hour lifetime's price
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_reply_says_how_many_writes_were_one_hour_ones():
    fake = FakeAnthropic(message(text("ok"), usage={
        "input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 1000,
        "cache_creation": {"ephemeral_5m_input_tokens": 400, "ephemeral_1h_input_tokens": 600}}))
    reply = await _adapter(fake).complete(_request({"role": "user", "content": "hi"}, prompt_cache="1h"))
    assert (reply.usage.cache_write_tokens, reply.usage.cache_write_1h_tokens) == (1000, 600)


def test_one_hour_writes_cost_twice_the_input_rate():
    # Sonnet 5.5: $2 input, $2.50 5-minute writes, $4 1-hour writes (per 1M).
    usage = InferRouteUsage(input_tokens=1_010, output_tokens=0, cache_write_tokens=1_000, cache_write_1h_tokens=600)
    cost = cost_of_call("claude-sonnet-5-5", usage)
    assert cost.usd == pytest.approx((10 * 2.00 + 400 * 2.50 + 600 * 4.00) / 1e6)


def test_one_hour_writes_on_a_model_without_that_rate_have_an_unknown_cost():
    usage = InferRouteUsage(input_tokens=1_000, output_tokens=0, cache_write_tokens=1_000, cache_write_1h_tokens=1_000)
    assert cost_of_call("gpt-4o", usage).status == "unknown"


def test_a_request_that_may_write_one_hour_entries_is_held_at_that_rate():
    claude = ProviderHealth(provider_id="anthropic", adapter=object(), base_url="", default_model="claude-sonnet-5-5",
                            model_patterns=("claude-*",))
    bound = dict(bytes_per_token=1.0, tokens_per_image=5000, assumed_output_tokens=10)
    five = call_bound(_request({"role": "user", "content": "x" * 10_000}, max_tokens=10), [claude], **bound)
    hour = call_bound(_request({"role": "user", "content": "x" * 10_000}, max_tokens=10, prompt_cache="1h"),
                      [claude], **bound)
    price = price_for("claude-sonnet-5-5")
    assert five.usd == pytest.approx(attempt_usd(price, five.input_tokens, 10))
    assert hour.usd == pytest.approx(attempt_usd(price, hour.input_tokens, 10, one_hour_cache_writes=True))
    assert hour.usd > five.usd * 1.5  # 2x input against 1.25x
    placed = _request(_user(_part("x" * 10_000, ONE_HOUR)), max_tokens=10)
    marked = call_bound(placed, [claude], **bound)  # a few tokens more than `hour`: the mark is sent too
    assert marked.usd == pytest.approx(attempt_usd(price, marked.input_tokens, 10, one_hour_cache_writes=True))
