"""A 200 from the embeddings API that is not what it should be: a good answer is served, a paid one is booked (GATE-SK2).

A broken `usage` beside good vectors was a 500 billed `no`, so a client could
pay for the call again; three billion tokens were charged as three billion;
a vector holding NaN was a 500 as the reply was written. Every test drives the
real app and the real embeddings client, over a fake OpenAI.
"""
import json

import httpx
import pytest

from app.budget.ledger import to_nanos
from app.gateway.tenancy import tenant_id_for_name
from tests.gateway.app_harness import reply
from tests.gateway.test_budget_routes import month_ledger
from tests.gateway.test_embedding_attempts import (
    BOUND_TOKENS,
    MODEL,
    ROUTES,
    TEXT,
    USD_PER_TOKEN,
    _capped_key,
    _embeddings_from,
)

GOOD = '[{"index": 0, "embedding": [0.1, 0.2]}]'
SAID_3 = '{"prompt_tokens": 3}'


def sends(data: str, usage: str):
    raw = '{"object": "list", "data": %s, "usage": %s}' % (data, usage)
    return lambda request: httpx.Response(200, content=raw.encode(), headers={"content-type": "application/json"})


async def booked(harness, quota) -> tuple:
    """What the call left: its rows, the month's nanos, and the day's tokens."""
    rows = [(row["routing_decision"], row["input_tokens"], row["cost_status"]) for row in harness.usage_rows]
    return rows, await month_ledger(harness), (await quota.used(tenant_id_for_name("acme")))[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", [
    "null", "[1]", '"x"', "7", "{}", '{"prompt_tokens": -5}', '{"prompt_tokens": 3000000000}',
    '{"prompt_tokens": true}', '{"prompt_tokens": NaN}', '{"prompt_tokens": 1e999}', '{"prompt_tokens": "3"}',
    '{"prompt_tokens": 2.5}', '{"prompt_tokens": 0}',
])
async def test_good_vectors_beside_a_usage_nobody_can_read_are_served_at_the_bound(harness, usage):
    _embeddings_from(harness, sends(GOOD, usage))
    quota = harness.quotas()
    r = await harness.request("POST", "/v1/embeddings", key=await _capped_key(harness), json={"input": TEXT})
    assert r.status_code == 200, r.text
    assert r.json()["data"][0]["embedding"] == [0.1, 0.2]
    assert await booked(harness, quota) == (
        [("embeddings", BOUND_TOKENS, "estimated")], (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0),
        BOUND_TOKENS)


UNUSABLE = {
    "NaN": '[{"index": 0, "embedding": [NaN, 0.2]}]',
    "infinite": '[{"index": 0, "embedding": [1e999]}]',
    "both infinities": '[{"index": 0, "embedding": [1e999, -1e999]}]',
    "past float32": '[{"index": 0, "embedding": [1e300]}]',
    "a huge number": '[{"index": 0, "embedding": [1%s]}]' % ("0" * 400),
    "text in it": '[{"index": 0, "embedding": ["0.1"]}]',
    "text": '[{"index": 0, "embedding": "\\ud83d"}]',
    "null": '[{"index": 0, "embedding": null}]',
    "empty": '[{"index": 0, "embedding": []}]',
    "no vector": '[{"index": 0}]',
    "none": "[]",
    "two for one": '[{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [0.1]}]',
    "another's index": '[{"index": 1, "embedding": [0.1]}]',
    "no list": "null",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["float", "base64"])
@pytest.mark.parametrize("name", UNUSABLE)
async def test_vectors_nobody_can_use_are_a_502_billed_yes_at_what_they_cost(harness, name, encoding):
    _embeddings_from(harness, sends(UNUSABLE[name], SAID_3))
    quota = harness.quotas()
    r = await harness.request("POST", "/v1/embeddings", key=await _capped_key(harness),
                              json={"input": TEXT, "encoding_format": encoding})
    assert (r.status_code, r.json()["error"]["code"]) == (502, "unusable_reply")
    assert (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("yes", "false")
    assert await booked(harness, quota) == ([("attempt:unusable", 3, "priced")],
                                            (to_nanos(3 * USD_PER_TOKEN), 0), 3)
    assert harness.usage_rows[0]["model"] == MODEL


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
async def test_an_unusable_answer_of_unknown_cost_is_charged_the_bound_on_every_route(harness, path):
    _embeddings_from(harness, sends(UNUSABLE["NaN"], "null"))
    quota = harness.quotas()
    r = await harness.request("POST", path, key=await _capped_key(harness), json=ROUTES[path])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "yes")
    assert await booked(harness, quota) == (
        [("attempt:unusable", 0, "unknown")], (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0),
        BOUND_TOKENS)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ['{"data": []}', "{}"], ids=["no vectors, no usage", "nothing"])
async def test_a_200_with_no_sign_that_the_call_ran_is_a_502_billed_no(harness, raw):
    """As on chat: neither vectors nor a count of what was billed."""
    _embeddings_from(harness, lambda request: httpx.Response(200, content=raw.encode()))
    quota = harness.quotas()
    r = await harness.request("POST", "/v1/embeddings", key=await _capped_key(harness), json={"input": TEXT})
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "no")
    assert await booked(harness, quota) == ([], (0, 0), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("raw", ['{"z": %s1%s}' % ("[" * 300_000, "]" * 300_000), "[1]", "no JSON", ""],
                         ids=["too deep", "a list", "not JSON", "empty"])
async def test_a_200_that_is_no_json_object_may_be_billed_and_is_charged_the_bound(harness, raw, path):
    """As on chat (MONEY-S1): the provider took the call, and its answer does not say what it cost."""
    _embeddings_from(harness, lambda request: httpx.Response(200, content=raw.encode()))
    quota = harness.quotas()
    r = await harness.request("POST", path, key=await _capped_key(harness), json=ROUTES[path])
    assert (r.status_code, r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == (502, "maybe", "false")
    assert await booked(harness, quota) == (
        [("attempt:unanswered", 0, "unknown")], (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0),
        BOUND_TOKENS)


@pytest.mark.asyncio
async def test_vectors_that_come_out_of_order_are_put_in_the_inputs_order(harness):
    entries = [{"index": i, "embedding": [i / 4]} for i in (2, 0, 1)]
    _embeddings_from(harness, sends(json.dumps(entries), SAID_3))
    harness.open_mode()
    r = await harness.request("POST", "/v1/embeddings", json={"input": ["a", "b", "c"]})
    assert [item["embedding"] for item in r.json()["data"]] == [[0.0], [0.25], [0.5]]


@pytest.mark.asyncio
async def test_a_chats_retrieval_whose_answer_was_unusable_is_booked_and_the_chat_stays_billed_no(harness):
    adapter = harness.sonnet(reply())
    _embeddings_from(harness, sends(UNUSABLE["NaN"], SAID_3))
    quota = harness.quotas()
    r = await harness.chat(await _capped_key(harness), namespace="kb", max_tokens=5,
                           messages=[{"role": "user", "content": TEXT}])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "no")  # no model call was made
    assert adapter.requests == []
    assert await booked(harness, quota) == ([("attempt:unusable", 3, "priced")],
                                            (to_nanos(3 * USD_PER_TOKEN), 0), 3)
