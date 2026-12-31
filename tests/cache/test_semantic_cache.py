"""The semantic cache: what it compares, how close is close enough, how long and how much it keeps.

Real cache code on fakeredis, with an embedder whose vectors the test picks.
"""
import importlib.util
import math
import threading

import fakeredis
import pytest

import app.cache.semantic_cache as semantic_cache
from app.cache.semantic_cache import (
    SemanticCache,
    most_similar,
    pack_vector,
    semantic_eligible,
    semantic_partition,
    unit_vector,
    unpack_vector,
)
from app.core.config import settings
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage

THRESHOLD = settings.cache_similarity_threshold


def chat(*turns: tuple[str, str], **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate(
        {"model": "gpt-4o-mini", "messages": [{"role": role, "content": text} for role, text in turns], **fields})


def ask(text: str, **fields) -> InferRouteRequest:
    return chat(("user", text), **fields)


def reply(text: str) -> InferRouteResponse:
    return InferRouteResponse(content=text, model="gpt-4o-mini", provider="openai",
                              usage=InferRouteUsage(input_tokens=10, output_tokens=2))


class Embedder:
    """The vector the test gave a text; any other text gets a direction of its own."""

    def __init__(self, **vectors: list[float]):
        self._vectors = vectors
        self.texts: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return self._vectors.get(text) or [1.0, 0.0, 0.0]  # by default every question looks the same


def at_similarity(similarity: float) -> list[float]:
    """A vector whose cosine similarity to [1, 0, 0] is `similarity`; its length is not 1, as a server's need not be."""
    return [3 * similarity, 3 * math.sqrt(1 - similarity ** 2), 0.0]


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


# --- What is compared by meaning, and what must match ------------------------


@pytest.mark.asyncio
async def test_a_shared_system_prompt_does_not_make_two_questions_alike(redis):
    """The reported fault: 60 shared rules, and the aspirin question got the ibuprofen answer."""
    embedder = Embedder()
    cache = SemanticCache(redis, embedder)
    rules = " ".join(f"Rule {i}: follow the clinic's policy {i}." for i in range(60))
    asked = chat(("system", rules), ("user", "Is ibuprofen safe for a child of 2?"))
    await cache.set("t", asked, reply("ibuprofen"))
    await cache.get("t", chat(("system", rules), ("user", "Is aspirin safe for a child of 2?")))
    assert embedder.texts == ["Is ibuprofen safe for a child of 2?", "Is aspirin safe for a child of 2?"]


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [
    chat(("system", "Repeat:"), ("user", "approved")),
    chat(("user", "Delete it?"), ("assistant", "ok"), ("user", "no")),
    chat(("user", "Delete it?"), ("assistant", "no"), ("user", "ok"), temperature=0.2),
    chat(("user", "Delete it?"), ("assistant", "no"), ("user", "ok"), model="gpt-4.1"),
    chat(("system", "Delete it?"), ("assistant", "no"), ("user", "ok")),
    chat(("user", "Delete it?"), ("assistant", "no"), ("user", "ok"), namespace="faq"),
], ids=["another conversation", "answers swapped", "setting", "model", "role", "namespace"])
async def test_the_same_looking_question_elsewhere_is_never_answered(redis, other):
    """The embedder calls every question the same here, so only the partition keeps these apart."""
    cache = SemanticCache(redis, Embedder())
    asked = chat(("user", "Delete it?"), ("assistant", "no"), ("user", "ok"))
    await cache.set("t", asked, reply("kept"))
    assert await cache.get("t", other) is None
    again = await cache.get("t", chat(("user", "Delete it?"), ("assistant", "no"), ("user", "okay")))
    assert again is not None and again.content == "kept"  # the control: this one may be served


def test_another_embedding_model_is_another_partition(monkeypatch):
    before = semantic_partition(ask("hi"))
    monkeypatch.setattr(settings, "cache_embedding_model", "text-embedding-3-large")
    assert semantic_partition(ask("hi")) != before


def test_the_order_a_caller_wrote_a_logit_bias_in_makes_no_other_partition():
    # Else the same question is paid for again. Every other field comes in the model's own order.
    one, other = ({"1": 1, "2": 2}, {"2": 2, "1": 1})
    assert semantic_partition(ask("hi", logit_bias=one)) == semantic_partition(ask("hi", logit_bias=other))
    assert semantic_partition(ask("hi", logit_bias=one)) != semantic_partition(ask("hi"))


def test_a_long_question_or_one_without_a_last_user_turn_is_skipped():
    longest = settings.cache_semantic_max_chars
    assert semantic_eligible(ask("x" * longest)) and not semantic_eligible(ask("x" * (longest + 1)))
    assert semantic_eligible(ask("x")) and not semantic_eligible(ask(""))
    assert semantic_eligible(chat(("system", "y" * (longest * 5)), ("user", "short")))  # only the question counts
    assert not semantic_eligible(chat(("user", "Write a poem"), ("assistant", "Roses are")))


# --- How close is close enough ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("similarity,served", [
    (THRESHOLD + 0.001, True), (THRESHOLD - 0.001, False), (0.5, False), (-0.9, False)])
async def test_only_a_question_at_the_threshold_or_over_is_answered(redis, similarity, served):
    cache = SemanticCache(redis, Embedder(stored=[1.0, 0.0, 0.0], asked=at_similarity(similarity)))
    await cache.set("t", ask("stored"), reply("answer"))
    assert (await cache.get("t", ask("asked")) is not None) is served


@pytest.mark.asyncio
async def test_a_question_exactly_at_the_threshold_is_answered(redis, monkeypatch):
    monkeypatch.setattr(settings, "cache_similarity_threshold", 1.0)
    cache = SemanticCache(redis, Embedder())
    await cache.set("t", ask("stored"), reply("answer"))
    assert await cache.get("t", ask("asked")) is not None


@pytest.mark.asyncio
async def test_the_closest_answer_is_the_one_served(redis):
    cache = SemanticCache(redis, Embedder(near=at_similarity(0.97), nearest=at_similarity(0.99),
                                          far=at_similarity(0.2), asked=[1.0, 0.0, 0.0]))
    for text in ("near", "nearest", "far"):
        await cache.set("t", ask(text), reply(text))
    assert (await cache.get("t", ask("asked"))).content == "nearest"


def test_similarity_is_the_cosine_whatever_the_lengths():
    question = unit_vector([2.0, 0.0])
    stored = {"same": pack_vector(unit_vector([5.0, 0.0])), "diagonal": pack_vector(unit_vector([1.0, 1.0]))}
    assert most_similar(question, stored) == ("same", pytest.approx(1.0))
    del stored["same"]
    assert most_similar(question, stored) == ("diagonal", pytest.approx(math.sqrt(0.5)))
    assert unit_vector([0.0, 0.0]) is None
    assert unpack_vector(pack_vector([0.25, -1.5])) == (0.25, -1.5)


def test_similarity_works_on_python_3_11_which_has_no_math_sumprod(monkeypatch):
    # Load a fresh copy of the module as 3.11 would: math without sumprod.
    monkeypatch.delattr(math, "sumprod", raising=False)
    spec = importlib.util.spec_from_file_location("semantic_cache_on_311", semantic_cache.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._dot is module._python_dot
    stored = {"a": module.pack_vector(module.unit_vector([1.0, 2.0]))}
    assert module.most_similar(module.unit_vector([2.0, 4.0]), stored) == ("a", pytest.approx(1.0))
    # The shorter length alone would look the same.
    assert module.most_similar([1.0], {"a": module.pack_vector([1.0, 0.0])}) is None


@pytest.mark.asyncio
async def test_a_zero_vector_is_neither_stored_nor_compared(redis):
    embedder = Embedder(nothing=[0.0, 0.0, 0.0])
    cache = SemanticCache(redis, embedder)
    await cache.set("t", ask("nothing"), reply("x"))
    assert await redis.keys("*") == []
    await cache.set("t", ask("something"), reply("x"))
    assert await cache.get("t", ask("nothing")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [[math.nan, 1.0, 0.0], [math.inf, 1.0, 0.0], [-math.inf, 0.0, 0.0],
                                    [1e200, 0.0, 0.0]], ids=["nan", "inf", "-inf", "overflow"])
async def test_a_vector_that_is_not_a_direction_is_neither_stored_nor_compared(redis, broken):
    """A similarity of NaN was "not below the threshold", so an unrelated stored answer was served."""
    cache = SemanticCache(redis, Embedder(broken=broken))
    await cache.set("t", ask("broken"), reply("x"))
    assert await redis.keys("*") == []
    await cache.set("t", ask("something"), reply("x"))
    assert await cache.get("t", ask("broken")) is None
    assert await cache.get("t", ask("fine")) is not None  # the control


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [[math.nan, 0.0, 0.0], [math.inf, 0.0, 0.0], [1.0, 0.0]],
                         ids=["nan", "inf against 0", "another length"])
async def test_a_stored_vector_that_cannot_be_compared_is_never_a_hit(redis, stored):
    """Put in Redis by hand: set() stores none, another version or another writer might."""
    cache = SemanticCache(redis, Embedder(asked=[0.0, 1.0, 0.0]))
    await cache.set("t", ask("something"), reply("x"))
    [key] = await redis.keys("*:vector")
    await redis.set(key, pack_vector(stored))
    assert await cache.get("t", ask("asked")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("odd", [[1.0, 0.0], [1.0, 0.0, 0.0, 0.0]], ids=["shorter", "longer"])
async def test_a_stored_vector_of_another_length_does_not_hide_the_others(redis, odd):
    """One such entry ended every lookup of its partition until it expired (CACHE-SK9)."""
    embedder = Embedder(odd=odd)
    cache = SemanticCache(redis, embedder)
    await cache.set("t", ask("odd"), reply("made at another size"))
    await cache.set("t", ask("good"), reply("good"))
    assert (await cache.get("t", ask("asked"))).content == "good"
    assert (await cache.get("t", ask("odd"))).content == "made at another size"  # still found by its own size


# --- How long, and how much ---------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_and_its_index_live_for_the_cache_lifetime(redis):
    cache = SemanticCache(redis, Embedder())
    await cache.set("t", ask("hi"), reply("x"))
    ttl, jitter = settings.cache_ttl_seconds, settings.cache_ttl_jitter
    lifetimes = {key: await redis.ttl(key) for key in await redis.keys("*")}
    index = next(key for key in lifetimes if ":index:" in key)
    index_lifetime = lifetimes.pop(index)
    assert len(lifetimes) == 2  # the reply and its vector
    assert all(ttl * (1 - jitter) - 5 <= lifetime <= ttl * (1 + jitter) for lifetime in lifetimes.values())
    assert 55 <= index_lifetime - max(lifetimes.values()) <= 65  # it outlives its newest entry, by a minute


@pytest.mark.asyncio
async def test_a_partition_keeps_its_newest_answers_up_to_the_cap(redis, monkeypatch):
    monkeypatch.setattr(settings, "cache_semantic_max_entries", 3)
    vectors = {f"q{i}": [0.0] * i + [1.0] + [0.0] * (7 - i) for i in range(8)}  # each question unlike the others
    cache = SemanticCache(redis, Embedder(**vectors))
    for i in range(5):
        await cache.set("t", ask(f"q{i}"), reply(f"a{i}"))
    await cache.set("t", ask("q7", model="other"), reply("another partition"))
    # Before any lookup, which would drop them from the index too.
    assert await redis.scard(cache._index_key("t", None, semantic_partition(ask("x")))) == 3

    served = {i: await cache.get("t", ask(f"q{i}")) for i in range(5)}
    assert {i: hit.content for i, hit in served.items() if hit} == {2: "a2", 3: "a3", 4: "a4"}
    assert await cache.get("t", ask("q7", model="other")) is not None  # its cap is its own
    # Nothing of the evicted ones is left: 4 replies, 4 vectors, 2 indexes.
    assert len(await redis.keys("*")) == 10


@pytest.mark.asyncio
async def test_an_entry_that_expired_leaves_the_index(redis):
    vectors = {"gone": [1.0, 0.0], "kept": [0.0, 1.0]}
    cache = SemanticCache(redis, Embedder(**vectors))
    await cache.set("t", ask("gone"), reply("x"))
    for key in await redis.keys("cache:semantic:t:*"):
        await redis.delete(key)
    await cache.set("t", ask("kept"), reply("y"))
    assert (await cache.get("t", ask("kept"))).content == "y"
    assert await redis.scard(cache._index_key("t", None, semantic_partition(ask("x")))) == 1


# --- What a lookup costs ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_lookups_embedding_serves_the_write(redis):
    embedder = Embedder(first=[1.0, 0.0], second=[0.0, 1.0])
    cache = SemanticCache(redis, embedder)
    await cache.set("t", ask("first"), reply("1"))
    embedder.texts.clear()

    question = cache.embedding_of(ask("second"))
    assert await cache.get("t", ask("second"), question) is None
    await cache.set("t", ask("second"), reply("2"), question)

    assert embedder.texts == ["second"]  # one paid call, where there were two
    assert (await cache.get("t", ask("second"))).content == "2"


@pytest.mark.asyncio
async def test_an_embedding_that_failed_is_not_paid_for_again(redis):
    embedder = Embedder()
    cache = SemanticCache(redis, embedder)
    await cache.set("t", ask("first"), reply("1"))

    async def fails(text):
        embedder.texts.append(text)
        raise TimeoutError

    embedder.texts.clear()
    embedder.embed = fails
    question = cache.embedding_of(ask("second"))
    assert await cache.get("t", ask("second"), question) is None  # a miss, not an error
    await cache.set("t", ask("second"), reply("2"), question)
    assert embedder.texts == ["second"]


@pytest.mark.asyncio
async def test_scoring_runs_off_the_event_loops_thread(redis, monkeypatch):
    threads = []

    def recording(question, vectors):
        threads.append(threading.current_thread())
        return most_similar(question, vectors)

    monkeypatch.setattr(semantic_cache, "most_similar", recording)
    cache = SemanticCache(redis, Embedder())
    await cache.set("t", ask("hi"), reply("x"))
    assert await cache.get("t", ask("hello")) is not None
    assert len(threads) == 1 and threads[0] is not threading.current_thread()


@pytest.mark.asyncio
async def test_a_lookup_reads_one_reply_however_many_are_stored(redis, monkeypatch):
    """The replies used to come with the vectors: one lookup could read megabytes."""
    cache = SemanticCache(redis, Embedder())
    for i in range(20):
        await cache.set("t", ask(f"q{i}"), reply("x" * 1000))
    read = {"get": [], "mget": []}
    real_get, real_mget = redis.get, redis.mget

    async def get(key):
        read["get"].append(key)
        return await real_get(key)

    async def mget(keys):
        read["mget"].append(keys)
        return await real_mget(keys)

    monkeypatch.setattr(redis, "get", get)
    monkeypatch.setattr(redis, "mget", mget)
    assert await cache.get("t", ask("q")) is not None
    assert (len(read["get"]), len(read["mget"])) == (1, 1)
    assert len(read["mget"][0]) == 20 and all(key.endswith(":vector") for key in read["mget"][0])


@pytest.mark.asyncio
async def test_a_reply_that_went_since_its_vector_was_read_is_a_miss(redis):
    cache = SemanticCache(redis, Embedder())
    await cache.set("t", ask("hi"), reply("x"))
    for key in await redis.keys("cache:semantic:t:*"):
        if not key.endswith(":vector"):
            await redis.delete(key)
    assert await cache.get("t", ask("hi")) is None


@pytest.mark.asyncio
async def test_a_redis_that_fails_is_a_miss_and_not_an_error(redis, monkeypatch):
    async def down(*args, **kwargs):
        raise ConnectionError("redis is away")

    cache = SemanticCache(redis, Embedder())
    monkeypatch.setattr(redis, "smembers", down)
    monkeypatch.setattr(redis, "setex", down)
    assert await cache.get("t", ask("hi")) is None
    await cache.set("t", ask("hi"), reply("x"))
