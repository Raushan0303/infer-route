"""A body's text is checked in steps, at a cost that follows its size, and the 400 names the field (GATE-SK3)."""
import asyncio
import json
import random
import tracemalloc

import pytest

from app.gateway import text_check
from app.gateway.errors import GatewayError
from app.gateway.text_check import LETTERS_PER_STEP, refuse_lone_surrogates


async def refusal(body: dict, **options) -> GatewayError | None:
    try:
        await refuse_lone_surrogates(body, **options)
    except GatewayError as error:
        return error
    return None


async def turns_given(body: dict) -> int:
    """How often the loop was let go while `body` was checked."""
    turns = 0

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    other = asyncio.create_task(others())
    await asyncio.sleep(0)
    turns = 0
    assert await refusal(body) is None
    other.cancel()
    return turns


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["x" * (8 * LETTERS_PER_STEP) + "😀", "न" * (8 * LETTERS_PER_STEP)],
                         ids=["one emoji", "hindi"])
async def test_other_calls_go_on_while_a_long_text_is_checked(text):
    assert await turns_given({"messages": [{"role": "user", "content": text}]}) >= 8


@pytest.mark.asyncio
@pytest.mark.parametrize("many", [
    {"tools": list(range(20_000))}, {"tools": {f"k{i}": {} for i in range(20_000)}}, {"tools": ["न" * 100] * 20_000},
    {"tools": {f"{i}" + "न" * 4000: 1 for i in range(1000)}},
], ids=["numbers", "objects", "short texts", "long names"])
async def test_other_calls_go_on_while_many_small_values_are_checked(many):
    assert await turns_given(many) >= 5


@pytest.mark.asyncio
async def test_a_small_body_is_checked_at_once():
    assert await turns_given({"model": "m", "messages": [{"role": "user", "content": "नमस्ते 😀"}] * 100}) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("place", [0, LETTERS_PER_STEP - 1, LETTERS_PER_STEP, 2 * LETTERS_PER_STEP + 7])
async def test_a_half_letter_is_found_wherever_the_steps_cut(place):
    text = "😀" * place + "\ud83d" + "x" * 10
    assert (await refusal({"messages": [{"content": "ok"}, {"content": text}]})).param == "messages[1].content"


@pytest.mark.asyncio
async def test_it_refuses_what_utf8_cannot_carry_and_nothing_else(monkeypatch):
    """However the steps cut, and however the body nests."""
    monkeypatch.setattr(text_check, "LETTERS_PER_STEP", 3)
    rnd = random.Random(20261227)
    texts = ["", "abc", "नमस्ते", "😀😀", "ab😀cd"]

    def text() -> str:
        return rnd.choice(["\ud83d", "abcd\ude00", "😀\ud83d"]) if rnd.random() < 0.03 else rnd.choice(texts)

    def value(depth: int):
        kind = rnd.random()
        if depth and kind < 0.35:
            return {text() + str(i): value(depth - 1) for i in range(rnd.randint(0, 4))}
        if depth and kind < 0.7:
            return [value(depth - 1) for _ in range(rnd.randint(0, 4))]
        return rnd.choice([text(), 1, 0.5, None, True])

    refused = 0
    for _ in range(3000):
        body = {text() + str(i): value(4) for i in range(3)}
        try:
            json.dumps(body, ensure_ascii=False).encode()
            writable = True
        except UnicodeEncodeError:
            writable = False
        error = await refusal(body)
        assert (error is None) == writable, body
        refused += not writable
    assert 300 < refused < 2700


@pytest.mark.asyncio
@pytest.mark.parametrize("body, param, start", [
    ({"a": [{"b": 1}, {"b": [2, "\ud800"]}]}, "a[1].b[1]", "a[1].b[1] holds"),
    ({"a": [], "b": {"c": {"\ud800": 1}}}, "b.c", "A key in b.c holds"),
    ({"a": {}, "\ud800": 1}, None, "A field name in the request body holds"),
    ({"metadata": {"a": "x"}, "b": "\ud800"}, "b", "b holds"),
    ({"a": {"metadata": "\ud800"}}, "a.metadata", "a.metadata holds"),  # only the body's own metadata is passed over
])
async def test_the_error_names_the_place(body, param, start):
    error = await refusal(body, skip=("metadata",))
    assert (error.status, error.code, error.param) == (400, "invalid_value", param)
    assert error.message.startswith(start)


@pytest.mark.asyncio
async def test_a_field_passed_over_is_another_checks_to_refuse():
    assert await refusal({"metadata": {"a": "\ud800"}, "b": 1}, skip=("metadata",)) is None


@pytest.mark.asyncio
async def test_long_names_above_many_values_take_no_memory_for_each_value():
    """The place of every value was written out, to name one: a 90 KiB body took 306 MiB, and 600 KiB would have
    taken gigabytes."""
    inner: object = [1] * 4000 + ["\ud800"]
    for _ in range(20):
        inner = {"k" * 4000: inner}
    tracemalloc.start()
    try:
        error = await refusal({"z": inner})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert error.param.endswith("[4000]")
    assert peak < 2 * 2**20
