"""One caller's large request or reply does not hold the event loop, and every other tenant's calls, for long (SEC-R1).

Each bound is several times what the longest step takes (tests/loop_steps.py), and a fraction of what it took before.
"""
import asyncio
import json
import random
import re
import time
import tracemalloc
from array import array

import httpx
import pytest

from app.budget import estimate
from app.gateway.embeddings import EmbeddingRequest, embeddings_reply
from app.gateway.models import InferRouteRequest
from app.rag.embeddings import (
    VECTORS_PER_STEP,
    RAGEmbeddingService,
    _Reply,
    _vectors,
    held_bytes,
)
from app.rag.store import SEARCHED_CHARS, Document, VectorStore
from app.resilience.circuit_breaker import CircuitBreaker
from app.routing.complexity_classifier import ComplexityClassifier
from app.routing.pricing import CallCost
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService
from app.routing.strategies import (
    CLASSIFIED_CHARS,
    COMPLEXITY_KEYWORDS,
    IntelligenceAware,
)
from tests.gateway.app_harness import SONNET, FakeAdapter, reply

MIB = 1024 * 1024
HELD_AT_MOST_S = 0.5


def shipped_routing(harness, adapter) -> None:
    """The provider behind the strategy app/main.py builds; the harness's own providers() are round robin."""
    registry = ProviderRegistry(strategy=IntelligenceAware(classifier=ComplexityClassifier()))
    default, patterns = SONNET
    registry.register("anthropic", adapter, base_url="", default_model=default, model_patterns=patterns)
    service = RoutingService(registry)
    service.register_circuit_breaker("anthropic", CircuitBreaker("anthropic", failure_threshold=5, cooldown_seconds=30))
    harness.set_state(registry=registry, routing_service=service)


# -- the classification of an `auto` prompt ---------------------------------------


@pytest.mark.asyncio
async def test_a_long_auto_prompt_does_not_hold_the_loop(harness, steps):
    shipped_routing(harness, FakeAdapter(reply()))
    harness.keys_mode()
    key = await harness.issue("acme")
    prompt = "please look at this and that for me " * (8 * MIB // 36)
    body = json.dumps({"model": "auto", "max_tokens": 16, "messages": [{"role": "user", "content": prompt}]}).encode()
    await steps.begin()
    answer = await harness.request("POST", "/v1/chat/completions", key=key, content=body)
    assert answer.status_code == 200, answer.text
    assert await steps.longest_s() < HELD_AT_MOST_S


def classified_as_before(prompt: str, output_cap: int | None) -> str:
    """The rules as they were: one search of the whole prompt for each keyword."""
    lower = prompt.lower()
    complex_score, simple_score = (sum(1 for keyword in COMPLEXITY_KEYWORDS[tier]
                                       if re.search(r"\b" + re.escape(keyword) + r"\b", lower))
                                   for tier in ("complex", "simple"))
    complex_score += 2 if output_cap and output_cap > 2000 else 0
    complex_score += 2 if len(lower) > 2000 else 1 if len(lower) > 500 else 0
    simple_score += 1 if len(lower) < 100 else 0
    if complex_score >= 3 and (simple_score == 0 or complex_score >= 4):
        return "complex"
    if simple_score >= 2 and complex_score == 0 or simple_score >= 3 and complex_score <= 1:
        return "simple"
    return "complex" if complex_score >= 3 else "simple" if simple_score >= 2 else "medium"


@pytest.mark.asyncio
async def test_prompts_up_to_the_limit_are_classified_as_they_were():
    rng = random.Random(10)
    words = [*COMPLEXITY_KEYWORDS["complex"], *COMPLEXITY_KEYWORDS["simple"], "the", "code", "system", "write", "a",
             "designer", "co-design", "multi", "step", "नमस्ते", "\n", "thank", "you"]
    tiers = {None: IntelligenceAware(), "shipped": IntelligenceAware(classifier=ComplexityClassifier())}
    seen = set()
    for _ in range(1500):
        prompt = "".join(rng.choice(words) + rng.choice([" ", " ", "-", ", ", ""])
                         for _ in range(rng.choice([2, 5, 12, 60, 400])))
        cap = rng.choice([None, 100, 4000])
        request = InferRouteRequest(model="auto", max_tokens=cap, messages=[{"role": "user", "content": prompt}])
        expected = classified_as_before(prompt, cap)
        for strategy in tiers.values():
            assert (await strategy.classify_complexity(request))[0] == expected, prompt
        seen.add(expected)
    assert seen == {"complex", "medium", "simple"}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,expected", [
    # Four words of a hard task where the instructions are, then where the question is, then where nobody looks.
    (["analyze debug design prove. ", "x " * CLASSIFIED_CHARS], "complex"),
    (["x " * CLASSIFIED_CHARS, " analyze debug design prove"], "complex"),
    (["x " * CLASSIFIED_CHARS, " analyze debug design prove ", "x " * CLASSIFIED_CHARS], "medium"),
], ids=["start", "end", "middle"])
async def test_a_longer_prompt_is_classified_by_its_start_and_its_end(prompt, expected):
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "".join(prompt)}])
    assert await IntelligenceAware().classify_complexity(request) == (expected, "heuristic")


# -- the budget's look at a tool call's arguments ---------------------------------


def test_arguments_of_any_text_are_looked_through_quickly():
    for text in ("e.e.", "e", "1.", "0" * 16 + "x"):
        arguments = json.dumps({"a": text * (28 * MIB // len(text))})
        began = time.thread_time()
        assert estimate._growth_as_an_object(arguments) == 0
        assert time.thread_time() - began < HELD_AT_MOST_S, text


def test_the_look_finds_the_numbers_the_regex_did():
    regex = re.compile(r"[eE.](?:(?<=[0-9][eE])|(?<=[0-9]{17}\.))")
    rng = random.Random(11)
    for _ in range(30_000):
        text = "".join(rng.choice(["1", "9" * 16, "0" * 17, ".", "e", "E", " ", "é", "५", "\ud800"])
                       for _ in range(rng.randrange(8)))
        assert estimate._may_grow(text) == bool(regex.search(text)), ascii(text)


# -- the keyword search of RAG ----------------------------------------------------


async def _store_with(contents: list[str]) -> VectorStore:
    store = VectorStore()
    await store._remember("t", "docs", [Document(id=f"d{i}", content=content, namespace="docs")
                                        for i, content in enumerate(contents)])
    return store


@pytest.mark.asyncio
async def test_a_long_query_over_long_documents_does_not_hold_the_loop():
    words = " ".join(f"w{number:x}" for number in range(6000))[:32 * 1024]
    store = await _store_with([words] * 50)
    began = time.thread_time()
    found = await store.query_bm25("t", "docs", words, top_k=5)
    assert time.thread_time() - began < HELD_AT_MOST_S
    assert len(found) == 5


@pytest.mark.asyncio
async def test_a_keyword_search_reads_both_ends_of_a_query_of_any_length():
    """A chat's message is the query, up to 28 MiB of it: 25 MiB of different words held the loop for 0.9 s."""
    store = await _store_with(["first", "middle", "last", "w7"])
    padding = " ".join(f"p{number:x}" for number in range(SEARCHED_CHARS // 4))
    found = await store.query_bm25("t", "docs", f"first {padding} middle {padding} last", top_k=10)
    assert {name for name, _ in found} == {"d0", "d2"}
    whole = ("w7 " * SEARCHED_CHARS)[:SEARCHED_CHARS - 7] + " middle"
    assert {name for name, _ in await store.query_bm25("t", "docs", whole, top_k=10)} == {"d1", "d3"}


@pytest.mark.asyncio
async def test_the_keyword_scores_are_bm25s():
    rng = random.Random(12)
    contents = [" ".join(rng.choices("alpha Beta gamma delta eps zeta".split(), k=rng.randrange(1, 30)))
                for _ in range(40)]
    query = "beta GAMMA zeta absent beta"
    documents = [content.lower().split() for content in contents]
    mean = sum(map(len, documents)) / len(documents)

    def score(document: list[str]) -> float:
        total = 0.0
        for word in {"beta", "gamma", "zeta"} & set(document):
            holding = sum(word in other for other in documents)
            idf = (len(documents) - holding + 0.5) / (holding + 0.5) + 1
            count = document.count(word)
            total += idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * len(document) / mean))
        return total

    expected = {f"d{i}": score(document) for i, document in enumerate(documents) if score(document) > 0}
    found = dict(await (await _store_with(contents)).query_bm25("t", "docs", query, top_k=100))
    assert found == pytest.approx(expected)


# -- the reply of /v1/embeddings --------------------------------------------------


@pytest.mark.asyncio
async def test_the_loop_is_let_go_while_a_replys_vectors_are_checked():
    turns = 0

    async def another_call():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    other = asyncio.create_task(another_call())
    data = {"data": [{"index": i, "embedding": [0.5]} for i in range(4 * VECTORS_PER_STEP)]}
    assert list(map(list, await _vectors(data, 4 * VECTORS_PER_STEP))) == [[0.5]] * (4 * VECTORS_PER_STEP)
    other.cancel()
    assert turns >= 4


def _provider_reply(count: int, dimensions: int) -> bytes:
    vector = json.dumps([round(0.0123456789 + i / 1e6, 10) for i in range(dimensions)])
    entries = ", ".join(f'{{"object": "embedding", "index": {i}, "embedding": {vector}}}' for i in range(count))
    return (f'{{"object": "list", "data": [{entries}], "model": "m", '
            f'"usage": {{"prompt_tokens": {count}, "total_tokens": {count}}}}}').encode()


def _embeddings_from(raw: bytes) -> RAGEmbeddingService:
    return RAGEmbeddingService(base_url="https://api.openai.test/v1", api_key="k", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, content=raw)))


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding_format", ["float", "base64"])
async def test_the_largest_embeddings_reply_does_not_hold_the_loop(harness, steps, encoding_format):
    raw = _provider_reply(2048, 1536)
    harness.set_state(rag_embedding=_embeddings_from(raw))
    harness.keys_mode()
    key = await harness.issue("acme")
    await steps.begin()
    answer = await harness.request("POST", "/v1/embeddings", key=key, json={
        "model": "text-embedding-3-small", "input": ["x"] * 2048, "encoding_format": encoding_format})
    assert answer.status_code == 200, answer.text[:300]
    assert await steps.longest_s() < HELD_AT_MOST_S
    assert answer.headers["content-type"] == "application/json"
    body = answer.json()
    assert [entry["index"] for entry in body["data"]] == list(range(2048))
    if encoding_format == "float":
        assert array("f", body["data"][2047]["embedding"]) == array("f", json.loads(raw)["data"][2047]["embedding"])


@pytest.mark.asyncio
async def test_others_run_while_a_large_reply_is_written():
    """Counted in turns of the loop: written as fast as it can be, 64 vectors let everybody else run four times."""
    turns = 0

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)
    asked = EmbeddingRequest(model="m", dimensions=None, encoding_format="float", user=None)
    running = asyncio.create_task(others())
    async for _ in embeddings_reply([array("f", [0.5])] * (4 * VECTORS_PER_STEP), asked, prompt_tokens=1,
                                    cost=CallCost(1.0, "priced")):
        pass
    running.cancel()
    assert turns >= 4


@pytest.mark.asyncio
async def test_a_large_provider_reply_is_read_in_steps(steps):
    raw = _provider_reply(2048, 3072)
    await steps.begin()
    vectors, tokens = await _embeddings_from(raw).embed_with_usage(["x"] * 2048, model="text-embedding-3-large")
    assert await steps.longest_s() < 0.3  # 0.6 s and more at once
    assert tokens == 2048 and vectors == [array("f", entry["embedding"]) for entry in json.loads(raw)["data"]]


async def _read(raw: bytes, pieces_of: int) -> object:
    reply = _Reply()
    for at in range(0, len(raw), pieces_of):
        await reply.feed(raw[at:at + pieces_of])
    return reply.value()


@pytest.mark.asyncio
@pytest.mark.parametrize("pieces_of", [10**9, 65_536, 997])
@pytest.mark.parametrize("change", [
    lambda raw: raw,
    lambda raw: raw.replace(b'"model": "m"', b'"model": "m] [", "x": [[1, [2]], [' + b" " * 2000 + b"]]"),
    lambda raw: raw.replace(b", ", b",").replace(b"[0.0", b"[ 0.0"),
    lambda raw: raw.replace(b'"model": "m"', b'"model": "[' + b"1, " * 600 + b'1], {\\"embedding\\": [1, 2]}"'),  # a text
])
async def test_what_a_reply_says_is_read_as_it_stands_however_it_is_cut(change, pieces_of):
    raw = change(_provider_reply(40, 1536))
    read = json.loads(json.dumps(await _read(raw, pieces_of), default=list))  # a vector is an array there
    said = json.loads(raw)
    for entry, float32s in zip(said["data"], read["data"], strict=True):
        assert float32s["embedding"] == list(array("f", entry["embedding"]))
        entry["embedding"] = float32s["embedding"] = None
    assert read == said


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [
    lambda raw: raw[:-1],
    lambda raw: raw[:len(raw) // 2],
    lambda raw: raw.replace(b", ", b",, ", 1),
])
async def test_a_reply_that_is_not_json_is_an_error(broken):
    with pytest.raises(ValueError):
        await _read(broken(_provider_reply(20, 1536)), 65_536)


@pytest.mark.asyncio
@pytest.mark.parametrize("count, size, calls", [(500, 3072, 1), (2048, 100, 4), (2048, 64, 4), (2048, 8, 4), (2048, 1, 4)])
@pytest.mark.parametrize("encoding_format", ["float", "base64"])
async def test_an_embeddings_call_holds_what_it_counts_for_and_never_a_whole_reply(encoding_format, count, size, calls):
    """2,048 vectors of 3,072 numbers, asked for with 10 KB, took 300 of the 320 MiB all bodies together may (SHARE-N2).
    And short vectors, of up to about 76 numbers, were kept as Python floats: up to 12 times what was counted.

    By a server on a socket that writes as it is read, as OpenAI's is. Counted with tracemalloc: bytes, not time.
    """
    raw = _provider_reply(count, size)

    async def serve(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        await reader.readexactly(int(re.search(rb"(?i)content-length: (\d+)", head)[1]))  # unread, a close is a reset
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n")
        for at in range(0, len(raw), 65_536):
            writer.write(raw[at:at + 65_536])
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()
    client = RAGEmbeddingService(base_url=f"http://{host}:{port}", api_key="k")
    asked = EmbeddingRequest(model="m", dimensions=None, encoding_format=encoding_format, user=None)

    async def call() -> int:
        vectors, _ = await client.embed_with_usage(["x"] * count)
        return sum([len(piece) async for piece in embeddings_reply(vectors, asked, prompt_tokens=1,
                                                                   cost=CallCost(1.0, "priced"))])

    await call()  # what the first call loads is not the vectors'
    tracemalloc.start(1)
    try:
        [written, *_] = await asyncio.gather(*(call() for _ in range(calls)))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        server.close()
        await client.close()
    assert peak < calls * held_bytes(count, size) + MIB
    if size > 100:
        assert written > peak  # so the reply was not held whole either
