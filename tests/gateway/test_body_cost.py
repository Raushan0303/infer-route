"""A body is refused for what it would cost before it is parsed, a large one is parsed in steps, and the memory they hold is bounded (SEC-N1)."""
import asyncio
import contextlib
import json
import random
import sys

import pytest
from fastapi import Request

from app.auth.authenticator import Principal
from app.auth.keys import Limits
from app.core.config import settings
from app.gateway import body as body_module
from app.gateway import routes
from app.gateway.body import (
    BODY_HOLD_STATE_KEY,
    HELD_BYTES_PER_OBJECT_OR_FIELD,
    HELD_BYTES_PER_VALUE,
    JSON_SCAN_STATE_KEY,
    LARGE_BODY_BYTES,
    LONG_TEXT_BYTES,
    SCAN_STEP_BYTES,
    SMALL_BODY_BYTES,
    BodiesInFlight,
    BodyHold,
    JsonScan,
    read_chat_body,
    read_json_object,
)
from app.gateway.errors import GatewayError
from app.gateway.middleware import BodySizeLimitMiddleware, json_values_limit_for
from app.observability.metrics import gateway_overloaded_total, tenant_concurrency_rejected_total
from tests.gateway.app_harness import ADMIN_TOKEN, FakeAdapter, reply

CHAT = "/v1/chat/completions"
MODEL = "claude-sonnet-5-5"


def scan(raw: bytes, *, step: int | None = None, max_values: int = 10**9, max_depth: int = 10**9) -> JsonScan:
    counted = JsonScan(max_values=max_values, max_depth=max_depth)
    step = step or max(1, len(raw))
    for start in range(0, len(raw), step):
        counted.feed(raw[start:start + step])
    return counted


def refusal(raw: bytes, **limits) -> str | None:
    with pytest.raises(GatewayError) as caught:
        scan(raw, **limits)
    assert caught.value.status == 400
    return caught.value.code


def parsed_values(value: object) -> int:
    """Keys and values in a parsed document."""
    if isinstance(value, dict):
        return 1 + sum(1 + parsed_values(item) for item in value.values())
    if isinstance(value, list):
        return 1 + sum(parsed_values(item) for item in value)
    return 1


# -- the count ------------------------------------------------------------------


def test_the_count_agrees_with_the_parser_however_the_bytes_are_cut():
    rnd = random.Random(20261226)
    strings = ['"', "\\", '\\"', '"}],{[:', "\\\\", "é, नम", "a\nb", ""]

    def value(depth: int):
        kind = rnd.random()
        if depth and kind < 0.3:
            return {rnd.choice(strings) + str(i): value(depth - 1) for i in range(rnd.randint(0, 4))}
        if depth and kind < 0.6:
            return [value(depth - 1) for _ in range(rnd.randint(0, 4))]
        return rnd.choice([*strings, 1, -2.5e-3, None, True])

    for _ in range(1500):
        document = [value(5)]
        raw = json.dumps(document, ensure_ascii=rnd.random() < 0.5, indent=rnd.choice([None, 2])).encode()
        counted = JsonScan(max_values=10**9, max_depth=10**9)
        start = 0
        while start < len(raw):
            end = start + rnd.randint(1, 9)
            counted.feed(raw[start:end])
            start = end
        values = parsed_values(document)
        empty = raw.count(b"[]") + raw.count(b"{}")  # each counted once too often, and some of these are text
        assert values - 1 <= counted.values <= values + empty, raw
        assert scan(raw).values == counted.values


def test_commas_and_braces_inside_text_are_not_counted():
    text = 'if (a[0] == "x") { b = {1, 2, 3}; } // \\" , : [ {' * 5000
    assert scan(json.dumps({"content": text}).encode(), step=1000, max_values=10, max_depth=5).values == 2


@pytest.mark.parametrize("step", [1, 7, 4096])
def test_values_past_the_limit_are_refused(step):
    document = json.dumps({f"k{i}": i for i in range(50)}).encode()  # 50 keys, 50 values, and the object
    scan(document, step=step, max_values=100)
    assert refusal(document, step=step, max_values=99) == "too_much_json"


def test_a_long_text_is_one_value():
    raw = json.dumps({"content": "word, " * 100_000}).encode()
    assert scan(raw, step=65536, max_values=5).values == 2


@pytest.mark.parametrize("step", [1, 1000])
def test_nesting_past_the_limit_is_refused(step):
    def nested(levels: int) -> bytes:
        return b"[" * levels + b"1" + b"]" * levels

    scan(nested(20), step=step, max_depth=20)
    assert refusal(nested(21), step=step, max_depth=20) == "json_too_deep"


def test_many_shallow_objects_are_not_deep():
    raw = json.dumps([{"a": [1]}] * 500).encode()
    scan(raw, max_depth=3)
    assert refusal(raw, max_depth=2) == "json_too_deep"


def test_huge_numbers_are_refused_for_their_bytes():
    # Few values, but Python reads each in time quadratic in its digits.
    raw = json.dumps([10**4000] * 50).encode()
    assert refusal(raw, max_values=1000) == "too_much_json"
    scan(json.dumps([10**15] * 900, indent=40).encode(), max_values=1000)  # indentation is free


def test_strings_without_commas_are_bounded_too():
    # Not JSON, and the parser would say so at once; the scan must not make an object of each piece first.
    assert refusal(b'""' * 1000, max_values=999) == "too_much_json"


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32"])
def test_an_encoding_that_could_hide_json_from_the_count_is_refused(encoding):
    # json.loads reads UTF-16, where U+0122 holds a quote's byte: read as bytes, all after it looks like text.
    hidden = '{"a\u0122": {' + ",".join(f'"k{i}": 1' for i in range(500)) + "}}"
    assert json.loads(hidden.encode(encoding))
    assert refusal(hidden.encode(encoding), max_values=100) == "invalid_json"


# -- what a body takes in memory --------------------------------------------------

LONG = 30_000
TEXTS = {
    "ascii": "x" * LONG, "latin": "é" * LONG, "hindi": "न" * LONG, "emoji": "😀" * LONG,
    "one emoji": "x" * LONG + "😀", "one emoji first": "😀" + "x" * LONG, "one dash": "x" * LONG + "\u2013",
    "lines": "ab\n" * LONG, "a script": "\\ud83d" * LONG,
}


def kept(text: str) -> int:
    """What a text takes while its call runs: itself, and its UTF-8, which it shares when it is ASCII."""
    return sys.getsizeof(text) + (0 if text.isascii() else len(text.encode()))


@pytest.mark.parametrize("escaped", [True, False])
@pytest.mark.parametrize("name", TEXTS)
@pytest.mark.parametrize("step", [1, 5, 1000, 10**9])
def test_a_text_counts_for_what_python_makes_of_it(name, escaped, step):
    text = TEXTS[name][:3000] if step < 10 else TEXTS[name]
    if step < 10 and "one emoji" == name:
        text = text[:-1] + "😀"
    raw = json.dumps({"content": text}, ensure_ascii=escaped).encode()
    counted = scan(raw, step=step).held_bytes
    assert kept(text) <= counted + 200  # an object's own few dozen bytes are the values' allowance
    assert counted <= 2.8 * kept(text) + 1000  # escapes are longer than what they stand for


def test_a_text_counts_while_it_is_still_arriving():
    assert scan(b'{"content": "' + b"x" * 5000, step=1000).held_bytes > 5000


def test_one_wide_letter_does_not_widen_the_other_texts():
    """An image beside a prompt with an emoji: only the prompt is kept wide."""
    image, prompt = "QUJD" * 100_000, "what is this? 😀" * 10
    for texts in ([image, prompt], [prompt, image]):
        raw = json.dumps(texts).encode()
        assert scan(raw, step=65536).held_bytes < 1.2 * len(image)


# -- through the app ------------------------------------------------------------


@pytest.fixture
def small_json_limits(monkeypatch):
    monkeypatch.setattr(settings, "max_json_values", 200)
    monkeypatch.setattr(settings, "max_json_values_embeddings", 400)
    monkeypatch.setattr(settings, "max_json_depth", 12)


def with_parameters(parameters: dict) -> dict:
    return {"model": MODEL, "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": parameters}}]}


@pytest.mark.asyncio
async def test_a_chat_of_too_many_keys_is_refused_before_it_is_parsed_or_reaches_a_provider(
        harness, small_json_limits, monkeypatch):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    raw = json.dumps(with_parameters({f"k{i}": i for i in range(500)})).encode()
    taken = []

    async def chunks():
        for start in range(0, len(raw), 512):
            taken.append(start)
            yield raw[start:start + 512]

    parses = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda text, **kw: parses.append(len(text)) or loads(text, **kw))
    r = await harness.request("POST", CHAT, key=key, content=chunks(), headers={"Content-Type": "application/json"})
    monkeypatch.undo()
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "too_much_json"
    assert r.headers["x-inferroute-billed"] == "no"
    assert r.headers["x-request-id"]
    assert adapter.requests == []
    assert len(taken) < len(raw) / 512 / 2  # the rest was not read
    assert parses == [n for n in parses if n < 500]  # and nothing of its size was parsed


@pytest.mark.asyncio
async def test_a_deep_chat_is_refused(harness, small_json_limits):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    nested: dict = {}
    for _ in range(20):
        nested = {"a": nested}
    r = await harness.request("POST", CHAT, key=await harness.issue("acme"), json=with_parameters(nested))
    assert (r.status_code, r.json()["error"]["code"]) == (400, "json_too_deep")
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_every_json_endpoint_is_held_to_it(harness, small_json_limits):
    harness.keys_mode()
    r = await harness.request("POST", "/v1/admin/keys", key=ADMIN_TOKEN, json={"tenant": "acme", "name": list(range(500))})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "too_much_json")


def test_embeddings_have_room_for_openais_token_ids():
    assert json_values_limit_for("/v1/embeddings") == json_values_limit_for("/v1/rag/upsert") == 350_000
    assert json_values_limit_for(CHAT) == json_values_limit_for("/v1/admin/keys") == 100_000


@pytest.mark.asyncio
async def test_a_long_prompt_and_a_large_image_still_pass(harness):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    prompt = 'He said "no, {never}", then [left]:\n' * 60_000  # 2 MB, full of JSON's own characters
    image = "data:image/png;base64," + "QUJD" * 1_000_000
    r = await harness.chat(key, max_tokens=10, messages=[{"role": "user", "content": [
        {"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": image}}]}])
    assert r.status_code == 200, r.text[:300]
    assert adapter.requests[0].messages[0].content[0].text == prompt


# -- bytes in flight ------------------------------------------------------------


def limits(monkeypatch, per_tenant: int, in_all: int) -> None:
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", per_tenant)
    monkeypatch.setattr(settings, "max_body_bytes_in_flight", in_all)


def holder(bodies: BodiesInFlight, tenant: str) -> BodyHold:
    return BodyHold(bodies, Principal(tenant_id=tenant, tenant=tenant))


def refused_growth(hold: BodyHold, **size) -> tuple[int, str | None]:
    with pytest.raises(GatewayError) as caught:
        hold.grow_to(**size)
    return caught.value.status, caught.value.code


@pytest.fixture
def every_body_is_large(monkeypatch):
    monkeypatch.setattr(body_module, "SMALL_BODY_BYTES", 0)


def test_a_hold_is_the_tenants_and_the_gateways_and_is_given_back_once(monkeypatch, every_body_is_large):
    limits(monkeypatch, 100, 150)
    bodies = BodiesInFlight()
    first, second, other = holder(bodies, "acme"), holder(bodies, "acme"), holder(bodies, "globex")
    first.grow_to(announced=60, arrived=60)
    assert refused_growth(second, announced=41, arrived=1) == (429, "tenant_concurrency_limit")
    assert (bodies.held_by("acme"), bodies.total) == (60, 60)  # the refused one holds nothing
    second.grow_to(announced=40, arrived=1)
    second.grow_to(announced=40, arrived=40)
    assert refused_growth(other, announced=38, arrived=1) == (503, "gateway_overloaded")  # at its first chunk
    other.grow_to(announced=37, arrived=37)  # not more than three times the 13 it leaves
    assert bodies.total == 137
    first.hold()  # a stream that goes on after its response
    first.release()
    assert bodies.held_by("acme") == 100
    second.give_back()  # refused: it holds nothing from then on, and gives nothing back twice
    assert (bodies.held_by("acme"), bodies.total) == (60, 97)
    for hold in (first, second, other):
        hold.release()
    assert (bodies.total, bodies.held_by("acme"), bodies._held) == (0, 0, {})


def test_a_body_alone_fits_whatever_the_limits(monkeypatch, every_body_is_large):
    limits(monkeypatch, 100, 150)
    alone = holder(BodiesInFlight(), "acme")
    alone.grow_to(announced=500, arrived=500)
    alone.grow_by(500)


def test_bodies_that_grow_too_large_together_do_not_all_refuse_each_other(monkeypatch, every_body_is_large):
    """What an image or a tool call takes beyond its bytes is known once the body is parsed. Of five that then
    grow from 50 to 80, one was served where four fit: each refused one still counted."""
    limits(monkeypatch, 100, 350)
    bodies = BodiesInFlight()
    together = [holder(bodies, f"t{n}") for n in range(5)]
    for hold in together:
        hold.grow_to(announced=50, arrived=50)
    served = []
    for hold in together:
        try:
            hold.grow_by(30)
            served.append(hold)
        except GatewayError as refused:
            assert (refused.status, refused.code) == (503, "gateway_overloaded")
    assert len(served) == 4
    assert bodies.total == 4 * 80


def test_bytes_only_announced_take_no_room_from_other_tenants(monkeypatch, every_body_is_large):
    limits(monkeypatch, 100, 150)
    bodies = BodiesInFlight()
    for n in range(4):
        holder(bodies, f"slow-{n}").grow_to(announced=100, arrived=1)
    holder(bodies, "honest").grow_to(announced=90, arrived=90)


@pytest.mark.parametrize("tenants, each", [(2, 137), (3, 96), (8, 38)])
def test_however_many_tenants_hold_all_they_may_some_is_left_for_the_next(monkeypatch, every_body_is_large, tenants,
                                                                          each):
    """Two large calls of two tenants held 320 of 320, and everybody else's upsert was a 503 while they ran."""
    limits(monkeypatch, 10**9, 320)
    bodies = BodiesInFlight()
    growing = [holder(bodies, f"t{n}") for n in range(tenants)]
    for _ in range(320):  # each a little at a time, as bodies come in
        for hold in growing:
            size = hold._arrived + 1
            with contextlib.suppress(GatewayError):
                hold.grow_to(announced=size, arrived=size)
    assert all(abs(hold._arrived - each) <= 2 for hold in growing)
    left = 320 - bodies.total
    assert left >= 320 // (1 + 3 * tenants)
    holder(bodies, "next").grow_to(announced=left * 3 // 4, arrived=left * 3 // 4)


def test_a_small_body_is_not_refused_for_what_large_ones_hold(monkeypatch):
    limits(monkeypatch, 10**9, 10**6)
    bodies = BodiesInFlight()
    holder(bodies, "large").grow_to(announced=10**6, arrived=10**6)
    small = holder(bodies, "small")
    small.grow_to(announced=SMALL_BODY_BYTES, arrived=SMALL_BODY_BYTES)
    assert bodies.total == 10**6 + SMALL_BODY_BYTES  # counted all the same
    for size in ({"announced": SMALL_BODY_BYTES + 1, "arrived": 1}, {"announced": 1, "arrived": SMALL_BODY_BYTES + 1}):
        assert refused_growth(holder(bodies, "larger"), **size) == (503, "gateway_overloaded")


def test_a_small_body_does_count_towards_its_tenants_share(monkeypatch):
    limits(monkeypatch, 1000, 10**9)
    bodies = BodiesInFlight()
    holder(bodies, "acme").grow_to(announced=990, arrived=990)
    assert refused_growth(holder(bodies, "acme"), announced=20, arrived=20)[0] == 429


async def _arriving_together(bodies: BodiesInFlight, contents: list[bytes], *, chunk: int = 1000) -> list[int | None]:
    """Each content sent by its own tenant, a chunk of each in turn: the refusal's status, or None where it was let in.
    A body let in is held until all have come."""
    all_in = asyncio.Event()
    outcomes: list[int | None] = [None] * len(contents)
    finished = 0

    async def one(number: int, raw: bytes) -> None:
        left = [raw[at:at + chunk] for at in range(0, len(raw), chunk)]

        async def receive():
            await asyncio.sleep(0)
            return {"type": "http.request", "body": left.pop(0), "more_body": bool(left)}

        async def app(scope, receive, send):
            nonlocal finished
            try:
                while (await receive())["more_body"]:
                    pass
            except GatewayError as error:
                outcomes[number] = error.status
            finished += 1
            if finished == len(contents):
                all_in.set()
            await all_in.wait()  # its answer is still being sent, or its call still runs

        principal = Principal(tenant_id=f"t{number}", tenant=f"t{number}")
        scope = {"type": "http", "path": CHAT, "headers": [(b"content-length", str(len(raw)).encode())],
                 "state": {"principal": principal}}
        await BodySizeLimitMiddleware(app, bodies=bodies)(scope, receive, None)

    async with asyncio.TaskGroup() as group:
        for number, raw in enumerate(contents):
            group.create_task(one(number, raw))
    return outcomes


@pytest.mark.asyncio
async def test_of_bodies_that_arrive_together_only_what_does_not_fit_is_refused(monkeypatch, every_body_is_large):
    """A refused body went on counting until its answer was sent, so the next chunk of each other one was refused too."""
    body = b'"' + b"x" * 20_000 + b'"'  # 40,000 as counted
    limits(monkeypatch, 10**9, 100_000)
    bodies = BodiesInFlight()
    assert sorted(await _arriving_together(bodies, [body] * 3), key=str) == [503, None, None]
    assert sorted(await _arriving_together(bodies, [body] * 9), key=str) == [503] * 7 + [None] * 2
    assert (bodies.total, bodies._held) == (0, {})


@pytest.mark.asyncio
async def test_text_with_one_wide_letter_leaves_less_room_than_plain_text_of_its_size(monkeypatch, every_body_is_large):
    limits(monkeypatch, 10**9, 100_000)
    plain, wide = b'"' + b"x" * 20_000 + b'"', b'"\\ud83d\\ude00' + b"x" * 19_988 + b'"'
    assert len(plain) == len(wide)
    assert await _arriving_together(BodiesInFlight(), [plain, plain]) == [None, None]
    assert sorted(await _arriving_together(BodiesInFlight(), [wide, wide]), key=str) == [503, None]


class Waiting(FakeAdapter):
    """Answers once `go` is set."""

    def __init__(self):
        super().__init__(reply())
        self.go = asyncio.Event()

    async def complete(self, request, extra_headers=None):
        self.requests.append(request)
        await self.go.wait()
        return reply()


async def _until(condition) -> None:
    for _ in range(100_000):  # turns of the loop, not seconds: a loaded machine takes longer, and still gets there
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("never happened")


@pytest.mark.asyncio
@pytest.mark.parametrize("per_tenant, in_all, second_tenant, status, code", [
    (12_000, 200_000, "acme", 429, "tenant_concurrency_limit"),
    (12_000, 200_000, "globex", 200, None),  # another tenant is not held back by the first one's bodies
    (200_000, 12_000, "globex", 503, "gateway_overloaded"),
])
async def test_bodies_held_at_once_are_bounded(harness, monkeypatch, every_body_is_large, per_tenant, in_all,
                                               second_tenant, status, code):
    limits(monkeypatch, per_tenant, in_all)
    adapter = Waiting()
    harness.providers(anthropic=(MODEL, ("claude-*",), adapter))
    harness.keys_mode()
    keys = {"acme": await harness.issue("acme"), "globex": await harness.issue("globex")}

    def chat(tenant: str, text: str):
        return harness.chat(keys[tenant], max_tokens=10, messages=[{"role": "user", "content": text * 4000}])

    rejected = (tenant_concurrency_rejected_total if status == 429 else gateway_overloaded_total)
    before = sum(s.value for m in rejected.collect() for s in m.samples if s.name.endswith("_total"))
    first = asyncio.create_task(chat("acme", "a"))
    await _until(lambda: adapter.requests)
    if status == 200:
        adapter.go.set()
    r = await chat(second_tenant, "b")
    assert r.status_code == status, r.text
    if code:
        assert r.json()["error"]["code"] == code
        assert r.headers["retry-after"] == "1"
        assert r.headers["x-inferroute-billed"] == "no"
        assert len(adapter.requests) == 1
        after = sum(s.value for m in rejected.collect() for s in m.samples if s.name.endswith("_total"))
        assert after == before + 1
    adapter.go.set()
    assert (await first).status_code == 200
    assert (await chat(second_tenant, "c")).status_code == 200  # the first one's bytes were given back


async def _through_middleware(app, chunks: list[bytes], headers: list, **options) -> tuple[list, BodiesInFlight, int]:
    """`app` behind the middleware: what was sent, the counts, and how many chunks were read."""
    bodies, sent, left = BodiesInFlight(), [], list(chunks)

    async def receive():
        chunk = left.pop(0)
        return {"type": "http.request", "body": chunk, "more_body": bool(left)}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": CHAT, "headers": headers, "state": {}}
    await BodySizeLimitMiddleware(app, bodies=bodies, **options)(scope, receive, send)
    return sent, bodies, len(chunks) - len(left)


@pytest.mark.asyncio
async def test_a_declared_body_is_its_callers_whole_from_the_first_chunk_and_the_totals_as_it_arrives():
    seen = []

    async def app(scope, receive, send):
        for _ in range(2):
            await receive()
            held = scope["state"][BODY_HOLD_STATE_KEY]._bodies
            seen.append((held.held_by(""), held.total))

    _, bodies, _ = await _through_middleware(app, [b"[1,2,", b"3]"], [(b"content-length", b"5000")])
    values = HELD_BYTES_PER_OBJECT_OR_FIELD + 2 * HELD_BYTES_PER_VALUE  # the list, and two after a comma
    assert seen == [(10_000, 5 + values), (10_000, 7 + values)]  # announced: its bytes, and its text in Python
    assert bodies.total == 0  # given back when the app is done


@pytest.mark.asyncio
async def test_a_body_there_is_no_room_for_is_refused_before_its_json_is_looked_at(monkeypatch, every_body_is_large):
    """The caller hears that its share is full, and may send the body again, not what is wrong with its first piece."""
    limits(monkeypatch, 10_000, 100_000)
    monkeypatch.setattr(settings, "max_json_depth", 3)
    bodies, refused = BodiesInFlight(), []
    bodies.add("", announced=100, arrived=100)  # another body of the same caller

    async def receive():
        return {"type": "http.request", "body": b"[" * 10, "more_body": True}

    async def app(scope, receive, send):
        with pytest.raises(GatewayError) as caught:
            await receive()
        refused.append((caught.value.status, caught.value.code))

    for declared in (b"5000", b"10"):
        scope = {"type": "http", "path": CHAT, "headers": [(b"content-length", declared)], "state": {}}
        await BodySizeLimitMiddleware(app, bodies=bodies)(scope, receive, None)
    assert refused == [(429, "tenant_concurrency_limit"), (400, "json_too_deep")]


@pytest.mark.asyncio
async def test_the_refusal_is_the_same_when_the_body_is_read_on():
    errors = []

    async def app(scope, receive, send):
        for _ in range(2):
            try:
                await receive()
            except GatewayError as error:
                errors.append(error)

    await _through_middleware(app, [b"x" * 11, b"y"], [], limit_for=lambda path: 10)
    assert errors[0] is errors[1]
    assert errors[0].status == 413


@pytest.mark.asyncio
async def test_other_calls_go_on_while_one_large_chunk_is_counted():
    turns = 0

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    async def app(scope, receive, send):
        nonlocal turns
        other = asyncio.create_task(others())
        await asyncio.sleep(0)
        turns = 0
        await receive()
        other.cancel()

    await _through_middleware(app, [b'"' + b"x" * (4 * SCAN_STEP_BYTES)], [])
    assert turns >= 4


# -- the time a body takes to arrive ---------------------------------------------


def _trickle(never: asyncio.Event):
    async def chunks():
        yield b"{"
        await never.wait()
    return chunks()


@pytest.mark.asyncio
async def test_a_body_that_never_ends_is_a_408_and_gives_its_bytes_and_its_place_back(harness, monkeypatch):
    monkeypatch.setattr(settings, "body_read_timeout_s", 0.05)
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    await harness.keys.set_tenant_limits("acme", Limits(max_in_flight=1))
    key = await harness.issue("acme")
    async with asyncio.timeout(60):
        r = await harness.request("POST", CHAT, key=key, content=_trickle(asyncio.Event()),
                                  headers={"Content-Type": "application/json"})
    assert (r.status_code, r.json()["error"]["code"]) == (408, "request_timeout")
    assert r.headers["retry-after"] == "1"
    assert r.headers["x-inferroute-billed"] == "no"
    assert adapter.requests == []
    monkeypatch.undo()
    harness.sonnet(reply())
    assert (await harness.chat(key, max_tokens=10)).status_code == 200


@pytest.mark.asyncio
async def test_the_time_is_the_whole_bodys_not_each_chunks(monkeypatch):
    monkeypatch.setattr(settings, "body_read_timeout_s", 0.05)
    caught = []

    async def one_more_byte():
        await asyncio.sleep(0.01)
        return {"type": "http.request", "body": b" ", "more_body": True}

    async def app(scope, receive, send):
        try:
            for _ in range(10_000):  # it would take 100 s
                await receive()
        except GatewayError as error:
            caught.append((error.status, bodies.total))

    bodies = BodiesInFlight()
    scope = {"type": "http", "path": CHAT, "headers": [], "state": {}}
    await BodySizeLimitMiddleware(app, bodies=bodies)(scope, one_more_byte, None)
    assert caught == [(408, 0)]  # what came in is not kept while the answer is sent


@pytest.mark.asyncio
@pytest.mark.parametrize("last", [{"more_body": False}, {}], ids=["said to be the last", "not said to have more"])
async def test_a_call_may_wait_for_its_client_to_leave_longer_than_a_body_may_take(monkeypatch, last):
    monkeypatch.setattr(settings, "body_read_timeout_s", 0.01)
    messages = [{"type": "http.request", "body": b"{}", **last}]

    async def receive():
        if messages:
            return messages.pop()
        await asyncio.sleep(0.05)
        return {"type": "http.disconnect"}

    seen = []

    async def app(scope, receive, send):
        seen.extend([(await receive())["type"], (await receive())["type"]])

    await BodySizeLimitMiddleware(app)({"type": "http", "path": CHAT, "headers": [], "state": {}}, receive, None)
    assert seen == ["http.request", "http.disconnect"]


@pytest.mark.asyncio
async def test_a_timeout_of_the_servers_own_is_not_answered_as_a_slow_body():
    async def receive():
        raise TimeoutError("the server's")

    async def app(scope, receive, send):
        await receive()

    with pytest.raises(TimeoutError):
        await BodySizeLimitMiddleware(app)({"type": "http", "path": CHAT, "headers": [], "state": {}}, receive, None)


# -- parsing --------------------------------------------------------------------


def request_with(raw: bytes) -> Request:
    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request({"type": "http", "method": "POST", "headers": []}, receive)


async def read_as_the_app_does(raw: bytes) -> dict:
    done = {}

    async def app(scope, receive, send):
        done["body"] = await read_json_object(Request(scope, receive))

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    scope = {"type": "http", "method": "POST", "path": CHAT, "headers": [], "state": {}}
    await BodySizeLimitMiddleware(app)(scope, receive, None)
    return done["body"]


@pytest.fixture
def parsed_at_once(monkeypatch):
    """The size of each text json.loads was given."""
    sizes = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda text, **kw: sizes.append(len(text)) or loads(text, **kw))
    return sizes


@pytest.mark.asyncio
@pytest.mark.parametrize("unit", ["x", "न", "नमस्ते\n", '"\\', "😀", "\\ud83d"],
                         ids=["plain", "one letter", "hindi", "quotes", "emoji", "a script"])
@pytest.mark.parametrize("escaped", [True, False])
async def test_the_long_texts_of_a_large_body_are_decoded_in_steps(parsed_at_once, unit, escaped):
    text = unit * (LARGE_BODY_BYTES // len(unit) + 1)
    large = {"temperature": 0.25, "messages": [{"content": text}, {"content": "short"}, {"content": text + "."}], "top_p": 1.5}
    raw = json.dumps(large, ensure_ascii=escaped).encode()
    parsed_at_once.clear()
    assert await read_as_the_app_does(raw) == large
    assert len(parsed_at_once) > 2 * LARGE_BODY_BYTES / SCAN_STEP_BYTES
    assert max(parsed_at_once) <= SCAN_STEP_BYTES + 2


@pytest.mark.asyncio
async def test_other_calls_go_on_while_a_long_text_is_decoded():
    turns = 0

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    other = asyncio.create_task(others())
    raw = b'"' + b"x" * (8 * SCAN_STEP_BYTES) + b'"'
    await asyncio.sleep(0)
    turns = 0
    assert await body_module._loads_in_steps(raw, [(1, len(raw) - 1)]) == "x" * (8 * SCAN_STEP_BYTES)
    other.cancel()
    assert turns >= 8


@pytest.mark.asyncio
async def test_a_small_body_is_parsed_at_once(parsed_at_once):
    raw = b'{"a": "' + b"x" * (LARGE_BODY_BYTES // 2) + b'"}'
    assert list(await read_as_the_app_does(raw)) == ["a"]
    assert parsed_at_once == [len(raw)]


_PIECES = [b"a", b"xyz ", b"\\n", b"\\\\", b'\\"', b"\\u0928", b"\\ud83d\\ude00", b"\\ud83d", b"\\ude00", "é".encode(),
           "न".encode(), "😀".encode(), b",{[:", b"\\\\ud83d", b"\\\\u", b"\xed\xa0\xbd"]


@pytest.mark.asyncio
async def test_in_steps_or_at_once_the_answer_is_the_same(monkeypatch):
    """However the steps cut the text: in an escape, a pair of them or a letter, nothing is lost."""
    rnd = random.Random(20261227)
    monkeypatch.setattr(body_module, "LARGE_BODY_BYTES", 0)

    def text() -> bytes:
        some = rnd.sample(_PIECES, rnd.choice([1, 2, len(_PIECES)]))
        return b'"' + b"".join(rnd.choice(some) for _ in range(rnd.choice([0, 3, 60]))) + b'"'

    def document() -> bytes:
        items = [rnd.choice([text(), b"0.5", b"-2e3", b"NaN", b'{"k": %s}' % text(), b"{%s: 1}" % text()])
                 for _ in range(rnd.randint(1, 5))]
        raw = b"[" + b", ".join(items) + b"]"
        return raw if rnd.random() < 0.9 else raw[:rnd.randint(0, len(raw))]

    stepped = 0
    for _ in range(3000):
        raw = document()
        monkeypatch.setattr(body_module, "SCAN_STEP_BYTES", rnd.randint(13, 60))
        monkeypatch.setattr(body_module, "LONG_TEXT_BYTES", rnd.randint(1, 50))
        counted = JsonScan(max_values=10**9, max_depth=10**9)
        start = 0
        while start < len(raw):
            end = start + rnd.randint(1, 30)
            counted.feed(raw[start:end])
            start = end
        stepped += bool(counted.long_texts)
        try:
            expected = repr(json.loads(raw))
        except ValueError:
            with pytest.raises(ValueError):
                await body_module._parsed(raw, counted)
        else:
            assert repr(await body_module._parsed(raw, counted)) == expected, raw
    assert stepped > 500


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    b"", b"{", b'"\xff"', b"[" + b"1" * 5000 + b"]", b"[1]", b"null",
    b'{"a": "' + b"x" * LARGE_BODY_BYTES, b'{"a": "\xff' + b"x" * LARGE_BODY_BYTES + b'"}',
    b'{"a": "' + b"x" * LARGE_BODY_BYTES + b'\\"}', b'["' + b"x" * LARGE_BODY_BYTES + b'"]',
    b'"' + b"x" * LARGE_BODY_BYTES + b'"',
], ids=["empty", "cut off", "not UTF-8", "a number too long", "a list", "null", "large, cut off", "large, not UTF-8",
        "large, a quote left open", "large, a list", "large, a text"])
async def test_a_body_that_is_not_a_json_object_is_the_callers_400(raw):
    with pytest.raises(GatewayError) as caught:
        await read_as_the_app_does(raw)
    assert (caught.value.status, caught.value.code) == (400, "invalid_json")


@pytest.mark.asyncio
async def test_a_body_the_scan_did_not_count_is_parsed_at_once():
    """Something put another body in its place: the places noted are not this one's, and may lie past its end."""
    raw = json.dumps({"a": "x" * LARGE_BODY_BYTES}).encode()
    other = scan(json.dumps({"a": "x" * (4 * LARGE_BODY_BYTES)}).encode(), step=65536)
    assert (await body_module._parsed(raw, other))["a"] == "x" * LARGE_BODY_BYTES


@pytest.mark.asyncio
async def test_a_long_text_as_a_key_is_read_too(monkeypatch):
    """The scan refuses such a key today (MAX_KEY_BYTES); with another limit the parser must still read it."""
    monkeypatch.setattr(body_module, "MAX_KEY_BYTES", 2 * LARGE_BODY_BYTES)
    large = {"k" * LARGE_BODY_BYTES: "v" * LONG_TEXT_BYTES * 8}
    assert await read_as_the_app_does(json.dumps(large).encode()) == large


@pytest.mark.asyncio
async def test_a_refusal_wrapped_by_a_middlewares_task_group_is_raised_as_itself():
    refused = GatewayError(413, "too large", code="request_too_large")

    async def receive():
        raise ExceptionGroup("outer", [ExceptionGroup("inner", [refused])])

    with pytest.raises(GatewayError) as caught:
        await read_json_object(Request({"type": "http", "method": "POST", "headers": []}, receive))
    assert caught.value is refused


@pytest.mark.asyncio
async def test_another_failure_in_a_task_group_is_not_mistaken_for_a_refusal():
    async def receive():
        raise ExceptionGroup("outer", [OSError("gone")])

    with pytest.raises(ExceptionGroup):
        await read_json_object(Request({"type": "http", "method": "POST", "headers": []}, receive))


@pytest.mark.asyncio
async def test_tools_and_the_output_schema_are_bounded_together(monkeypatch):
    monkeypatch.setattr(settings, "max_chat_schema_bytes", 1000)
    tool = {"type": "function", "function": {"name": "f", "description": "é" * 200}}
    schema = {"type": "json_schema", "json_schema": {"name": "s", "schema": {"description": "x" * 700}}}

    async def read(**fields):
        return await read_chat_body(request_with(json.dumps({"messages": ["m" * 5000], **fields}).encode()))

    assert await read(tools=[tool])
    assert await read(response_format=schema)
    for fields, param in (({"tools": [tool], "response_format": schema}, "tools"),
                          ({"response_format": {"schema": "x" * 1000}}, "response_format")):
        with pytest.raises(GatewayError) as caught:
            await read(**fields)
        assert (caught.value.status, caught.value.code, caught.value.param) == (400, "schemas_too_large", param)


@pytest.mark.asyncio
async def test_a_long_prompt_does_not_count_as_schemas(monkeypatch):
    monkeypatch.setattr(settings, "max_chat_schema_bytes", 100)
    assert await read_chat_body(request_with(json.dumps({"messages": ["m" * 5000]}).encode()))


# -- the JSON inside a tool call's arguments --------------------------------------


def calling(*arguments: object) -> dict:
    """A chat that replays one assistant message with a tool call for each of `arguments`."""
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": "f", "arguments": each}}
             for i, each in enumerate(arguments)]
    return {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": calls}]}


def keys(count: int) -> str:
    return json.dumps({f"k{i}": i for i in range(count)})


async def read_counted(body: dict, bodies: BodiesInFlight | None = None) -> tuple[dict, JsonScan, BodiesInFlight]:
    """read_chat_body() as the app runs it, behind the middleware that counts the body itself."""
    done = {}

    async def app(scope, receive, send):
        done["body"] = await read_chat_body(Request(scope, receive))
        done["held"] = scope["state"][BODY_HOLD_STATE_KEY]._arrived
        done["scan"] = scope["state"][JSON_SCAN_STATE_KEY]

    raw = json.dumps(body).encode()
    scope = {"type": "http", "method": "POST", "path": CHAT, "headers": [], "state": {}}

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    await BodySizeLimitMiddleware(app, bodies=bodies)(scope, receive, None)
    return done["body"], done["scan"], done["held"] - len(raw)


async def refused_arguments(body: dict) -> tuple[str | None, str | None]:
    with pytest.raises(GatewayError) as caught:
        await read_chat_body(request_with(json.dumps(body).encode()))
    assert caught.value.status == 400
    return caught.value.code, caught.value.param


@pytest.mark.asyncio
async def test_json_in_arguments_counts_against_the_bodys_own_limit(monkeypatch):
    """An adapter parses it on the event loop, so as one text it was the whole attack again."""
    body = calling(keys(40), keys(40))  # 80 each: a key and a value, and the object for the last comma
    _, scan, held = await read_counted(body)
    own = JsonScan(max_values=10**9, max_depth=10**9)
    own.feed(json.dumps(body).encode())
    assert scan.values == own.values + 2 * 80
    assert held == scan.held_bytes  # an adapter holds them while its call lasts
    monkeypatch.setattr(settings, "max_json_values", scan.values)
    assert (await read_counted(body))[0] == body
    monkeypatch.setattr(settings, "max_json_values", scan.values - 1)
    with pytest.raises(GatewayError) as caught:
        await read_counted(body)
    assert (caught.value.status, caught.value.code) == (400, "too_much_json")
    assert caught.value.param == "messages[1].tool_calls[1].function.arguments"


@pytest.mark.asyncio
async def test_arguments_cut_off_in_a_text_count_for_what_there_is_of_it():
    _, _, held = await read_counted(calling('{"a":"' + "x" * 5000, "{}"))
    assert held > 2 * 5000  # in the body's own text, and parsed


@pytest.mark.asyncio
async def test_what_arguments_take_once_parsed_can_be_too_much_beside_other_calls(monkeypatch):
    """Escaped twice, an emoji is plain text to the body and four bytes a letter to the adapter that parses it."""
    limits(monkeypatch, 10**9, 2_000_000)
    monkeypatch.setattr(body_module, "SMALL_BODY_BYTES", 0)
    body = calling(json.dumps({"text": "x" * 200_000 + "😀"}))
    bodies = BodiesInFlight()
    first = await read_counted(body, bodies)
    assert 1_200_000 < first[2] < 1_300_000  # 0.2 MB as sent, and parsed 0.8 at 4 bytes a letter with its UTF-8
    others = holder(bodies, "others")
    others.grow_to(announced=10**6, arrived=10**6)
    with pytest.raises(GatewayError) as caught:
        await read_counted(body, bodies)
    assert (caught.value.status, caught.value.code) == (503, "gateway_overloaded")
    assert bodies.total == 10**6


@pytest.mark.asyncio
async def test_arguments_are_counted_without_the_middleware_too(monkeypatch):
    monkeypatch.setattr(settings, "max_json_values", 100)
    assert await read_chat_body(request_with(json.dumps(calling(keys(49))).encode()))
    assert await refused_arguments(calling(keys(60))) == ("too_much_json", "messages[1].tool_calls[0].function.arguments")


@pytest.mark.asyncio
async def test_each_calls_arguments_nest_on_their_own(monkeypatch):
    monkeypatch.setattr(settings, "max_json_depth", 10)
    cut_short = '{"a":' * 9  # a model's reply that hit its token limit: not JSON, and not counted on the next one
    assert await read_chat_body(request_with(json.dumps(calling(cut_short, cut_short)).encode()))
    deep = '{"a":' * 11 + "1" + "}" * 11
    assert await refused_arguments(calling("{}", deep)) == ("json_too_deep",
                                                            "messages[1].tool_calls[1].function.arguments")


@pytest.mark.asyncio
@pytest.mark.parametrize("before", ['{"a":"cut off', '{"a":"cut off\\'], ids=["in a text", "on a backslash"])
async def test_arguments_cut_off_in_a_text_do_not_hide_the_next_ones(monkeypatch, before):
    monkeypatch.setattr(settings, "max_json_values", 100)
    code, param = await refused_arguments(calling(before, keys(60)))
    assert (code, param) == ("too_much_json", "messages[1].tool_calls[1].function.arguments")


@pytest.mark.asyncio
async def test_a_large_file_written_by_a_tool_call_is_one_value():
    file = json.dumps({"path": "a.py", "text": 'x = {"a": [1, 2]}  # नमस्ते\n' * 60_000}, ensure_ascii=False)
    body = calling(file)
    assert len(file) > 4 * SCAN_STEP_BYTES
    read, scan, _ = await read_counted(body)
    assert read == body
    assert scan.values < 30


@pytest.mark.asyncio
async def test_other_calls_go_on_while_arguments_are_counted():
    turns = 0

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    pieces = ['"' + "x" * (SCAN_STEP_BYTES // 2)] * 4  # none of them long enough by itself
    scan = JsonScan(max_values=100, max_depth=100)
    other = asyncio.create_task(others())
    await asyncio.sleep(0)
    turns = 0
    await body_module._count_arguments(calling('"' + "x" * (4 * SCAN_STEP_BYTES), *pieces), scan)
    other.cancel()
    assert turns >= 6


@pytest.mark.asyncio
async def test_arguments_that_are_not_json_are_left_to_the_adapter():
    """They are a model's words, which an OpenAI provider takes back as they were."""
    body = calling('{"a": NaN}', '{"a": 1e999}', "No JSON at all, Sir")
    assert (await read_counted(body))[0] == body


@pytest.mark.asyncio
@pytest.mark.parametrize("messages", [
    None, "hi", [None, "x", 5], [{"tool_calls": None}], [{"tool_calls": {"a": 1}}], [{"tool_calls": [None, 7]}],
    [{"tool_calls": [{"function": "f"}, {"function": {"name": "f"}}, {"function": {"arguments": {"a": 1}}}]}],
    [{"tool_calls": [{"function": {"arguments": "\ud800\u0000 not JSON"}}]}],
])
async def test_what_is_not_a_tool_call_is_left_to_the_validation(messages):
    body = {"messages": messages}
    assert await read_chat_body(request_with(json.dumps(body).encode())) == body


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_other_calls_get_a_turn_between_the_passes_over_a_large_body(harness, monkeypatch, stream):
    """The check of its text, the validation, the token bound and what follows each go over all of it. Without a
    turn in between, 29 MiB with an emoji held every other call for all of them together."""
    turns, passes = 0, []

    def noted(name):
        original = getattr(routes, name)

        def run(*args, **kwargs):
            passes.append((name, turns))
            return original(*args, **kwargs)
        monkeypatch.setattr(routes, name, run)

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    noted("refuse_lone_surrogates")
    noted("_named_upstream")  # the first after the validation
    noted("_chat_token_bound")
    noted("_reserve_quota")
    harness.sonnet(reply())
    body = {"model": MODEL, "max_tokens": 10, "stream": stream,
            "messages": [{"role": "user", "content": "x" * (LARGE_BODY_BYTES + 1)}]}
    other = asyncio.create_task(others())
    try:
        await harness.request("POST", CHAT, json=body)
    finally:
        other.cancel()
    at = dict(passes)
    assert at["refuse_lone_surrogates"] < at["_named_upstream"]
    assert at["_chat_token_bound"] < at["_reserve_quota"]
