"""What each call was for and which request it was: usage rows, metadata, and X-Request-Id."""
import json

import pytest
from pydantic import ValidationError

from app.adapters.openai import build_payload
from app.auth.keys import Limits
from app.gateway import attribution, models, routes
from app.gateway.attribution import METADATA_BYTES_A_CALL, MetadataAllowance, TooMuchMetadata
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.models import InferRouteRequest, InferRouteUsage, ModelUsage
from tests.gateway.app_harness import SONNET, FakeAdapter, reply


@pytest.mark.asyncio
async def test_the_usage_row_attributes_the_call(harness):
    harness.sonnet(reply(
        model="claude-opus-4-8", finish_reason="tool_calls",
        usage=InferRouteUsage(input_tokens=5000, output_tokens=300, cache_read_tokens=4000, cache_write_tokens=600),
        billed_usage=[ModelUsage(model="claude-opus-4-8", input_tokens=5000, output_tokens=300,
                                 cache_read_tokens=4000, cache_write_tokens=600)],
    ))
    harness.keys_mode()
    api_key, record = await harness.keys.issue("acme", "video-studio")
    r = await harness.chat(api_key, metadata={"campaign": "q4-launch", "step": "draft"},
                           headers={"X-InferRoute-Metadata": json.dumps({"run_id": "run_42", "step": "outline"})})
    assert r.status_code == 200, r.text
    row = harness.usage_rows[0]
    assert row["request_id"] == r.headers["x-request-id"] and row["request_id"].startswith("req_")
    assert row["key_id"] == record.key_id
    assert (row["requested_model"], row["model"]) == ("claude-sonnet-5-5", "claude-opus-4-8")
    assert (row["cache_read_tokens"], row["cache_write_tokens"]) == (4000, 600)
    assert row["finish_reason"] == "tool_calls"
    # The body wins over the header for a key both name.
    assert row["metadata"] == {"run_id": "run_42", "step": "draft", "campaign": "q4-launch"}
    assert row["cost_usd"] == r.json()["cost_usd"]


@pytest.mark.asyncio
async def test_no_metadata_is_an_empty_object(harness):
    harness.sonnet()
    harness.open_mode()
    assert (await harness.chat("dev")).status_code == 200
    assert harness.usage_rows[0]["metadata"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("fields,headers,param", [
    ({"metadata": {"n": 3}}, None, "metadata"),
    ({"metadata": {"k" * 65: "v"}}, None, "metadata"),
    ({"metadata": {"k": "v" * 513}}, None, "metadata"),
    ({"metadata": {f"k{i}": "v" for i in range(17)}}, None, "metadata"),
    ({}, {"X-InferRoute-Metadata": "campaign=q4"}, "X-InferRoute-Metadata"),
    ({}, {"X-InferRoute-Metadata": '["q4"]'}, "X-InferRoute-Metadata"),
    ({}, {"X-InferRoute-Metadata": '{"n": 3}'}, "X-InferRoute-Metadata"),
    ({"metadata": {f"b{i}": "v" for i in range(10)}},
     {"X-InferRoute-Metadata": json.dumps({f"h{i}": "v" for i in range(10)})}, "metadata"),
    # Postgres cannot store NUL or a lone surrogate (in jsonb or text): a row
    # holding one was refused after the call was billed, and the call left no
    # usage row. No control character is taken, so the rule is one rule.
    ({"metadata": {"campaign": "q4\u0000"}}, None, "metadata"),
    ({"metadata": {"camp\u0000aign": "q4"}}, None, "metadata"),
    ({"metadata": {"campaign": "two\nlines"}}, None, "metadata"),
    ({}, {"X-InferRoute-Metadata": '{"campaign": "q4\\u0000"}'}, "X-InferRoute-Metadata"),
    ({}, {"X-InferRoute-Metadata": '{"campaign": "\\ud800"}'}, "X-InferRoute-Metadata"),
])
async def test_metadata_beyond_openais_limits_is_a_400(harness, fields, headers, param):
    adapter = harness.sonnet()
    harness.open_mode()
    r = await harness.chat("dev", headers=headers, **fields)
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", param)
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_lone_surrogate_in_body_metadata_is_a_400(harness):
    # Valid JSON (an escape for half a UTF-16 pair) that Python reads into a str Postgres cannot store.
    adapter = harness.sonnet()
    harness.open_mode()
    body = (b'{"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}], '
            b'"metadata": {"campaign": "\\ud800"}}')
    r = await harness.request("POST", "/v1/chat/completions", key="dev", content=body,
                              headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", "metadata")
    assert not adapter.requests


@pytest.mark.parametrize("model", ["a" * 257, "a" * 1_000_000, "\n".join(["a"] * 1000)])
def test_a_long_model_name_is_refused_for_its_length_before_its_letters_are_read(monkeypatch, model):
    """They are read one by one: 28 million held every other tenant's call for over a second (GATE-SK1)."""
    read = []
    first = models.first_control_character
    monkeypatch.setattr(models, "first_control_character", lambda text: read.append(len(text)) or first(text))
    with pytest.raises(ValidationError, match="model is longer than 256 characters"):
        InferRouteRequest(model=model, messages=[{"role": "user", "content": "hi"}])
    assert read == []


def test_a_control_character_in_a_model_name_is_refused():
    with pytest.raises(ValidationError, match=r"model contains U\+000A"):
        InferRouteRequest(model="claude\nsonnet", messages=[{"role": "user", "content": "hi"}])
    assert len(InferRouteRequest(model="m" * 256, messages=[{"role": "user", "content": "hi"}]).model) == 256


@pytest.mark.asyncio
async def test_a_model_padded_with_whitespace_is_served_and_logged_under_its_own_name(harness):
    # The router always ignored the padding; the usage row kept it, and 300
    # tabs overflowed requested_model's 256 characters, so the row was lost.
    adapter = harness.sonnet()
    harness.open_mode()
    r = await harness.chat("dev", model=" claude-sonnet-5-5" + "\t" * 300)
    assert r.status_code == 200, r.text
    assert adapter.requests[0].model == "claude-sonnet-5-5"
    assert harness.usage_rows[0]["requested_model"] == "claude-sonnet-5-5"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["claude-sonnet-5-5\u0000", "claude\tsonnet-5-5", "claude-" + "x" * 250])
async def test_a_model_name_postgres_could_not_keep_is_a_400(harness, model):
    adapter = harness.sonnet()
    harness.open_mode()
    r = await harness.chat("dev", model=model)
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", "model")
    assert not adapter.requests


@pytest.mark.asyncio
async def test_sixteen_pairs_from_header_and_body_together_are_fine(harness):
    harness.sonnet()
    harness.open_mode()
    r = await harness.chat("dev", metadata={f"b{i}": "v" for i in range(8)},
                           headers={"X-InferRoute-Metadata": json.dumps({f"h{i}": "v" for i in range(8)})})
    assert r.status_code == 200 and len(harness.usage_rows[0]["metadata"]) == 16


@pytest.mark.asyncio
async def test_metadata_from_either_place_is_never_sent_to_the_provider(harness):
    adapter = harness.sonnet()
    harness.open_mode()
    await harness.chat("dev", metadata={"campaign": "q4"}, headers={"X-InferRoute-Metadata": '{"lead": "l1"}'})
    payload = json.dumps(build_payload(adapter.requests[0], "gpt-4o"))
    assert "metadata" not in payload and "q4" not in payload and "l1" not in payload


@pytest.mark.asyncio
async def test_every_response_carries_its_own_request_id(harness):
    harness.providers(anthropic=(*SONNET, FakeAdapter()))
    harness.keys_mode()
    harness.rate_limits()
    harness.budgets()
    key = await harness.issue("acme", limits=Limits(requests_per_minute=2))
    poor = await harness.issue("poor")
    await harness.keys.set_tenant_limits("poor", Limits(monthly_usd=0.0001))

    responses = [(200, await harness.chat(key)),
                 (404, await harness.chat(key, model="mistral-large")),  # the key's 2 per minute are spent now
                 (429, await harness.chat(key)),
                 (401, await harness.chat("ir_" + "x" * 43)),
                 (402, await harness.chat(poor, max_tokens=4000))]
    for status, response in responses:
        assert response.status_code == status, (status, response.text)
    ids = [response.headers["x-request-id"] for _, response in responses]
    assert all(i.startswith("req_") for i in ids) and len(set(ids)) == len(ids)
    limited = responses[2][1]
    assert limited.json()["error"]["code"] == "rate_limit_exceeded"
    assert int(limited.headers["retry-after"]) >= 1 and limited.json()["retry_after"] >= 1


@pytest.mark.asyncio
async def test_a_crash_is_an_openai_shaped_500_with_a_request_id(harness, monkeypatch):
    harness.sonnet()
    harness.open_mode()

    def crash(*args, **kwargs):
        raise RuntimeError("a bug, not a provider failure")

    monkeypatch.setattr(routes, "_check_model_allowed", crash)
    r = await harness.chat("dev")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error" and r.headers["x-request-id"].startswith("req_")
    assert "a bug" not in r.text  # internals stay in the log


# --- What a tenant's metadata may take of the disk every tenant's bill is on ---

MOST = {f"{i:02d}" + "k" * 62: "v" * 512 for i in range(16)}  # the most OpenAI's limits allow: 9,216 bytes
MOST_BYTES = 16 * (64 + 512)
DAY_S = 24 * 3600


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def refusal(allowance: MetadataAllowance, metadata: dict[str, str], tenant: str = "t", rate: float = 60) -> int | None:
    """Seconds to wait, or None when the call was let through and counted."""
    try:
        allowance.take(tenant, metadata, rate)
    except TooMuchMetadata as e:
        assert e.a_day == rate * 60 * 24 * METADATA_BYTES_A_CALL
        return e.retry_after_s
    return None


def let_through(allowance: MetadataAllowance, metadata: dict[str, str], rate: float) -> int:
    """How many calls, one after the other, go through before one is refused."""
    for calls in range(20_000):
        if refusal(allowance, metadata, rate=rate) is not None:
            return calls
    pytest.fail("no call was refused")


def test_a_tenants_metadata_is_held_to_what_its_rate_admits():
    """At 10 calls a second, each with all that OpenAI allows, a tenant's free cache hits wrote 9 GB a day."""
    clock = Clock()
    allowance = MetadataAllowance(clock)
    past = MOST_BYTES - METADATA_BYTES_A_CALL
    a_day = 60 * 60 * 24 * METADATA_BYTES_A_CALL  # of a plan with 60 calls a minute
    assert let_through(allowance, MOST, rate=60) == a_day // past == 10_800  # a day's worth at once
    wait = refusal(allowance, MOST)
    assert wait == 8  # of 8 KB more, at 1 KB a second
    assert refusal(allowance, MOST, tenant="other") is None  # each tenant has its own
    clock.now += wait - 1
    assert refusal(allowance, MOST) == 1
    clock.now += 1
    assert refusal(allowance, MOST) is None and refusal(allowance, MOST) == 8
    clock.now += DAY_S
    assert let_through(allowance, MOST, rate=60) == 10_800  # made good in a day


def test_metadata_is_counted_in_bytes_and_a_plan_with_a_higher_rate_may_have_more():
    # Characters of four bytes took 31 GB a day.
    wide = {f"{i}": "\U00020000" * 512 for i in range(4)}  # 8,196 bytes: 7,172 past the first 1,024
    for rate in (1, 5):
        assert let_through(MetadataAllowance(Clock()), wide, rate) == rate * 60 * 24 * 1024 // 7_172


def test_a_kilobyte_a_call_is_never_refused_nor_counted():
    allowance = MetadataAllowance(Clock())
    let_through(allowance, MOST, rate=2)  # and then the plan's rate is halved
    kilobyte = {"k" * 24: "v" * 500, "l" * 24: "v" * 476}
    assert [refusal(allowance, kilobyte, rate=1) for _ in range(1000)] == [None] * 1000
    assert refusal(allowance, {**kilobyte, "k" * 24: "v" * 501}, rate=2) == 1


@pytest.mark.asyncio
async def test_a_call_with_too_much_metadata_is_a_429_that_says_so_and_goes_nowhere(harness, monkeypatch):
    adapter = harness.sonnet()
    harness.keys_mode()
    monkeypatch.setattr(routes, "metadata_allowance", MetadataAllowance(Clock()))
    api_key = await harness.issue()
    await harness.keys.set_tenant_limits("acme", Limits(requests_per_minute=10))
    few = 10 * 60 * 24 * METADATA_BYTES_A_CALL // (MOST_BYTES - METADATA_BYTES_A_CALL)
    for _ in range(few):
        routes.metadata_allowance.take(tenant_id_for_name("acme"), MOST, 10)
    r = await harness.chat(api_key, metadata=MOST)
    error = r.json()["error"]
    assert (r.status_code, error["type"], error["code"], error["param"]) == (
        429, "rate_limit_error", "metadata_limit", "metadata"), r.text
    assert r.headers["retry-after"] == str(error["retry_after"]) == "48"  # 8 KB at 10 calls a minute
    assert error["limit_bytes"] == 14_745_600 and "14745600 bytes a day" in error["message"]
    assert not adapter.requests and not harness.usage_rows
    assert (await harness.chat(api_key, metadata={"campaign": "q4"})).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled, plans_rate, answer", [(False, None, 200), (False, 10, 429), (True, None, 429)])
async def test_with_no_rate_to_stay_under_there_is_no_allowance_of_metadata(harness, monkeypatch, enabled, plans_rate, answer):
    """With rate limits off, a tenant at 100 calls a second was held to the metadata of the default 10."""
    harness.sonnet()
    harness.keys_mode()
    monkeypatch.setattr(routes.settings, "rate_limit_enabled", enabled)
    monkeypatch.setattr(attribution, "_DAY_S", 60)
    allowance = MetadataAllowance(Clock())
    monkeypatch.setattr(routes, "metadata_allowance", allowance)
    api_key = await harness.issue()
    await harness.keys.set_tenant_limits("acme", Limits(requests_per_minute=plans_rate))
    allowance.take(tenant_id_for_name("acme"), {"k": "v" * 700_000}, 600)  # more than a minute's at the default rate
    assert (await harness.chat(api_key, metadata=MOST)).status_code == answer
