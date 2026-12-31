"""Response caches must never serve an agent a reply produced for a different request."""
import asyncio

import pytest

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import request_hash
from app.cache.pipeline import CachePipeline
from app.cache.policy import CachePolicy
from app.cache.semantic_cache import semantic_eligible, semantic_partition
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
SCHEMA = {"type": "json_schema", "json_schema": {"name": "o", "schema": {"type": "object"}}}


def req(**fields) -> InferRouteRequest:
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]}
    body.update(fields)
    return InferRouteRequest.model_validate(body)


def resp(content="ok", **fields) -> InferRouteResponse:
    return InferRouteResponse(content=content, model="claude-sonnet-5-5", provider="anthropic",
                              usage=InferRouteUsage(input_tokens=1, output_tokens=1), **fields)


@pytest.mark.parametrize("change", [
    {"model": "claude-haiku-5-5"},
    {"tools": TOOLS},
    {"tools": TOOLS, "tool_choice": "required"},
    {"tools": TOOLS, "parallel_tool_calls": False},
    {"response_format": SCHEMA},
    {"reasoning_effort": "high"},
    {"temperature": 0.5},
    {"top_p": 0.5},
    {"seed": 3},
    {"max_completion_tokens": 9},
    {"stop": ["X"]},
    {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "result"}]},
])
def test_every_answer_changing_field_changes_the_exact_key(change):
    assert request_hash(req(**change)) != request_hash(req())


@pytest.mark.parametrize("neutral", [{"user": "someone"}, {"metadata": {"run": "r"}}, {"store": True}])
def test_answer_neutral_fields_do_not_split_the_cache(neutral):
    assert request_hash(req(**neutral)) == request_hash(req())


def test_tool_results_with_different_content_get_different_keys():
    def turn(result):
        return req(messages=[
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [{"id": "c", "type": "function",
                                                  "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": result}])
    assert request_hash(turn("3 files")) != request_hash(turn("0 files"))


@pytest.mark.parametrize("fields,eligible", [
    ({}, True),
    ({"tools": TOOLS}, False),
    ({"response_format": SCHEMA}, False),
    ({"response_format": {"type": "json_object"}}, False),
    ({"response_format": {"type": "text"}}, True),
    ({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]}]}, False),
    ({"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "r"}]}, False),
])
def test_semantic_cache_is_skipped_for_agent_turns(fields, eligible):
    assert semantic_eligible(req(**fields)) is eligible


def test_semantic_partition_includes_the_model_and_settings():
    assert semantic_partition(req()) != semantic_partition(req(model="claude-haiku-5-5"))
    assert semantic_partition(req()) != semantic_partition(req(temperature=0.1))
    assert semantic_partition(req()) == semantic_partition(req(messages=[{"role": "user", "content": "other"}]))


class RecordingCache:
    def __init__(self, hit=None):
        self.hit = hit
        self.gets = self.sets = 0

    async def get(self, tenant_id, request, question=None):
        self.gets += 1
        return self.hit

    async def set(self, tenant_id, request, response, question=None):
        self.sets += 1

    def embedding_of(self, request):  # as the semantic tier
        return object()


class SlowRouting:
    def __init__(self, response=None, delay=0.05):
        self.calls = 0
        self.response = response or resp()
        self.delay = delay

    async def route(self, request, extra_headers=None, preferred_provider=None, inputs=None):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return self.response


def pipeline(exact=None, semantic=None, routing=None):
    return CachePipeline(exact or RecordingCache(), semantic or RecordingCache(), RequestCoalescer(),
                         routing or SlowRouting())


@pytest.mark.asyncio
async def test_no_store_skips_every_cache_and_coalescing():
    exact, semantic, routing = RecordingCache(hit=resp("stale")), RecordingCache(), SlowRouting()
    p = pipeline(exact, semantic, routing)
    results = await asyncio.gather(*[
        p.process("t", req(), policy=CachePolicy.from_header("no-store")) for _ in range(3)])
    assert [source for _, source in results] == ["upstream"] * 3
    assert routing.calls == 3  # nobody shared another caller's in-flight answer
    assert (exact.gets, exact.sets, semantic.gets, semantic.sets) == (0, 0, 0, 0)


@pytest.mark.asyncio
async def test_no_cache_reads_fresh_but_stores_the_answer():
    exact = RecordingCache(hit=resp("stale"))
    response, source = await pipeline(exact=exact).process("t", req(), policy=CachePolicy.from_header("no-cache"))
    assert (response.content, source) == ("ok", "upstream")
    assert (exact.gets, exact.sets) == (0, 1)


def test_cache_control_parsing():
    assert CachePolicy.from_header(None) == CachePolicy(read=True, write=True)
    assert CachePolicy.from_header("max-age=0, No-Store") == CachePolicy(read=False, write=False)
    assert CachePolicy.from_header("no-cache") == CachePolicy(read=False, write=True)
    assert CachePolicy.from_header(None).semantic is False
    assert CachePolicy.from_header(None, semantic=True) == CachePolicy(semantic=True)
    assert CachePolicy.from_header("no-cache", semantic=True) == CachePolicy(read=False, write=True, semantic=True)
    assert CachePolicy.from_header("no-store", semantic=True) == CachePolicy(read=False, write=False)


@pytest.mark.asyncio
async def test_a_billed_leader_is_never_labelled_coalesced():
    # Two different requests in flight at once: "slow" starts while "fast" is
    # in flight, and "fast" finishes first. The old in_flight_count comparison
    # then labelled the billed "slow" call as coalesced (cost 0).
    class Routing:
        async def route(self, request, extra_headers=None, preferred_provider=None, inputs=None):
            await asyncio.sleep(0.01 if request.messages[0].content == "fast" else 0.05)
            return resp(request.messages[0].content)

    p = pipeline(routing=Routing())
    fast, slow = await asyncio.gather(
        p.process("t", req(messages=[{"role": "user", "content": "fast"}])),
        p.process("t", req(messages=[{"role": "user", "content": "slow"}])),
    )
    assert (fast[1], slow[1]) == ("upstream", "upstream")


@pytest.mark.asyncio
async def test_followers_of_one_call_are_coalesced():
    routing = SlowRouting()
    p = pipeline(routing=routing)
    results = await asyncio.gather(*[p.process("t", req()) for _ in range(4)])
    assert sorted(source for _, source in results) == ["coalesced"] * 3 + ["upstream"]
    assert routing.calls == 1


@pytest.mark.asyncio
async def test_a_declined_reply_is_not_cached():
    exact, semantic = RecordingCache(), RecordingCache()
    routing = SlowRouting(resp(content=None, finish_reason="content_filter"), delay=0)
    await pipeline(exact, semantic, routing).process("t", req())
    assert exact.sets == 0 and semantic.sets == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("unfinished,kept", [(True, 0), (False, 1)])
async def test_a_reply_that_stopped_for_a_reason_the_gateway_does_not_know_is_not_cached(unfinished, kept):
    """WIRE-N3: half an answer was given again to everyone who asked, until its entry expired."""
    exact = RecordingCache()
    routing = SlowRouting(resp(content="half", finish_reason="length", unfinished=unfinished), delay=0)
    await pipeline(exact, routing=routing).process("t", req())
    assert exact.sets == kept


@pytest.mark.asyncio
async def test_the_semantic_tier_is_asked_only_when_the_policy_turns_it_on():
    """Off by default: similar questions can have different answers, so a tenant's plan opts in."""
    semantic = RecordingCache(hit=resp("similar"))
    p = pipeline(semantic=semantic)
    assert (await p.process("t", req()))[1] == "upstream"
    await p.drain()
    assert (semantic.gets, semantic.sets) == (0, 0)
    assert await p.process("t", req(), policy=CachePolicy(semantic=True)) == (resp("similar"), "semantic")

    semantic.hit = None
    assert (await p.process("t", req(), policy=CachePolicy(semantic=True)))[1] == "upstream"
    await p.drain()
    assert semantic.sets == 1
    # A call with tools is not a question to match by meaning, whatever the plan says.
    semantic.gets = 0
    await p.process("t", req(tools=TOOLS), policy=CachePolicy(semantic=True))
    await p.drain()
    assert (semantic.gets, semantic.sets) == (0, 1)
