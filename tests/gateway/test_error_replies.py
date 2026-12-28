"""What an error reply says, case by case: its words, its type and code, the field it names, and when to ask again."""
from typing import Annotated

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, BeforeValidator, Field, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.adapters.errors import ProviderError
from app.budget.estimate import UnpricedModel
from app.budget.ledger import BudgetExceeded, BudgetScope, BudgetStoreUnavailable
from app.core.config import settings
from app.core.connection_share import PoolBusy
from app.gateway import errors
from app.gateway.errors import GatewayError, from_routing_failure, from_validation_error
from app.gateway.errors import STREAM_CUT_OFF_MAYBE_BILLED as CUT_OFF
from app.gateway.models import ImagePart, InferRouteRequest, TextPart
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from tests.gateway.app_harness import reply


# -- the framework's own errors -------------------------------------------------------------------------------


@pytest.mark.parametrize("status, error_type, code", [
    (400, "invalid_request_error", "invalid_value"), (401, "authentication_error", "unauthorized"),
    (403, "permission_error", "forbidden"), (404, "invalid_request_error", "not_found"),
    (405, "invalid_request_error", "method_not_allowed"), (409, "invalid_request_error", "conflict"),
    (413, "invalid_request_error", "request_too_large"), (422, "invalid_request_error", "invalid_value"),
    (429, "rate_limit_error", "rate_limit_exceeded"), (500, "server_error", "internal_error"),
    (502, "server_error", "upstream_error"), (503, "server_error", "service_unavailable"),
    (504, "server_error", "timeout"), (418, "invalid_request_error", None), (507, "server_error", "internal_error"),
])
def test_a_routes_plain_error_has_openais_type_and_a_code_for_its_status(status, error_type, code):
    error = errors.from_http_exception(HTTPException(status, "no"))
    assert (error.status, error.error_type, error.code, error.message) == (status, error_type, code, "no")


@pytest.mark.parametrize("detail", ["", {"why": "a dict"}])
def test_an_error_without_words_says_its_status(detail):
    error = StarletteHTTPException(404)
    error.detail = detail
    assert errors.from_http_exception(error).message == "HTTP 404"


@pytest.mark.asyncio
async def test_a_route_parameter_that_cannot_be_read_is_a_400_that_names_it():
    app = FastAPI()
    errors.add_framework_error_handlers(app)

    @app.get("/items/{number}")
    async def item(number: int, top: int = 1):
        return {}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for path, param in (("/items/x", "number"), ("/items/1?top=x", "top")):
            r = await client.get(path)
            error = r.json()["error"]
            assert (r.status_code, error["code"], error["param"]) == (400, "invalid_value", param)
            assert error["message"].startswith(f"Invalid value for {param}: ")


@pytest.mark.asyncio
async def test_a_busy_pool_is_a_503_that_says_nothing_was_stored_and_when_to_ask_again():
    app = FastAPI()
    errors.add_framework_error_handlers(app)

    @app.get("/documents")
    async def documents():
        raise PoolBusy("two reads of this tenant's run")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/documents")
    assert (r.status_code, r.json()["error"]["code"], r.headers["retry-after"]) == (503, "gateway_overloaded", "1")
    assert "nothing of this request was stored" in r.json()["error"]["message"] and "two reads" not in r.text


# -- how long an error is, and what it may not repeat ---------------------------------------------------------


def test_a_message_is_cut_past_800_characters():
    assert GatewayError(400, "x" * 800).message == "x" * 800
    cut = GatewayError(400, "x" * 801).message
    assert len(cut) == 800 and "[...]" in cut


def test_the_log_keeps_4000_characters_of_a_providers_own_words_where_they_may_stand_there(caplog, monkeypatch):
    monkeypatch.setattr(settings, "trace_content_tenants", "*")
    for size, kept in ((4000, True), (4001, False)):
        caplog.clear()
        from_routing_failure(ProviderError.from_status("vllm", 400, "y" * size))
        assert ("y" * 4000 in caplog.text) is kept and "yyyy" in caplog.text


def test_a_secret_of_eight_characters_is_taken_out(monkeypatch):
    # A shorter one is no key, and a word of the message could be it.
    for secret, shown in (("s3cretk8", False), ("s3cret7", True)):
        monkeypatch.setattr(settings, "openai_api_key", secret)
        message = from_routing_failure(ProviderError.unavailable("vllm", f"could not use {secret}")).message
        assert (secret in message) is shown


# -- the field an error names ---------------------------------------------------------------------------------


@pytest.mark.parametrize("part", [{"type": "text", "text": "x"},
                                  {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}])
def test_an_unknown_field_of_a_content_part_is_named_though_it_spells_a_type(part):
    named = {"messages[0].content[0].str": {**part, "str": 1}}
    if part["type"] == "image_url":
        named["messages[0].content[0].image_url.str"] = {**part, "image_url": {**part["image_url"], "str": 1}}
    for param, content in named.items():
        with pytest.raises(ValidationError) as caught:
            InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": [content]}]})
        assert from_validation_error(caught.value).param == param


class Untyped(BaseModel):
    """What a request model may hold one day: a list of anything, and a union told apart after a check of its own."""

    items: list
    parts: list[Annotated[TextPart | ImagePart, BeforeValidator(lambda value: value), Field(discriminator="type")]]


def test_the_walk_to_a_field_knows_a_list_of_anything_and_a_checked_union():
    assert errors._format_loc(("items", 0, "a"), Untyped) == "items[0].a"
    assert errors._format_loc(("parts", 0, "text", "text"), Untyped) == "parts[0].text"


@pytest.mark.parametrize("loc, path", [
    (("ids", "list[int]", 0), "ids[0]"), (("ids", "function-after[check(), int]"), "ids"), (("ids", "int"), "ids"),
    (("ids", "name"), "ids.name")])
def test_a_types_label_is_no_field_where_the_model_is_not_known(loc, path):
    assert errors._format_loc(loc) == path


# -- a provider's error in the gateway's words ----------------------------------------------------------------


@pytest.mark.parametrize("status, words", [
    (400, "refused the request as invalid"), (401, "refused the gateway's credentials"),
    (402, "refused the call for the gateway's account (billing)"),
    (403, "refused the call for the gateway's account (permission)"),
    (404, "does not know the model or resource the request names"), (408, "timed out reading the request"),
    (409, "refused the request as conflicting"), (413, "refused the request as too large"),
    (422, "could not process the request"), (429, "is rate-limiting the gateway"), (529, "is overloaded"),
    (502, "is unavailable"), (503, "is unavailable"), (504, "is unavailable"), (500, "failed (HTTP 500)"),
])
def test_a_providers_status_is_put_in_words(status, words):
    said = errors._provider_words(ProviderError.from_status("vllm", status, "gpu-7.internal said no"))
    assert said.startswith(f"the provider {words}.") and "gpu-7" not in said


# -- a budget's refusal ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("spent, held, left", [(0.5, 0.25, "$0.250000"), (0.9, 0.3, "$0.000000"), (0.0, 0.0, "$1.000000")])
def test_a_402_says_what_is_left_and_never_less_than_nothing(spent, held, left):
    scope = BudgetScope("tenant", "month", 1.0, "k", "p", 60, 1_800_000_000)
    error = from_routing_failure(BudgetExceeded(scope, spent_usd=spent, reserved_usd=held, requested_usd=2.0))
    assert error.status == 402 and f"has {left} left" in error.message


@pytest.mark.parametrize("refusal, own", [
    (BudgetExceeded(BudgetScope("key", "month", 1.0, "k", "p", 60, 1_800_000_000), spent_usd=1.0, reserved_usd=0.0,
                    requested_usd=0.1), True),
    (BudgetStoreUnavailable("away", retry_after_s=5), True), (UnpricedModel("new-model", "a"), True),
    (GatewayError(429, "no tokens left", code="quota_exceeded"), True),
    (GatewayError(503, "full", code="gateway_overloaded"), False),
    (ProviderError.from_status("a", 500, "broken"), False), (NoProviderAvailable("none"), False),
])
def test_only_a_refusal_for_the_callers_own_budget_or_quota_is_not_shared_with_callers_who_wait(refusal, own):
    assert errors.refused_by_own_limits(refusal) is own


# -- when to ask again ----------------------------------------------------------------------------------------


def _held(status: int, wait_s: float, provider: str = "vllm") -> ProviderError:
    return ProviderError.held_back(provider, status, "not now", code="rate_limit_exceeded", retry_after_s=wait_s)


@pytest.mark.parametrize("waits, soonest, told", [
    ([(503, 9.0), (429, 4.2)], 429, "5"), ([(429, 4.2), (503, 9.0)], 429, "5"), ([(503, 0.5), (429, 0.0)], 429, "1")])
def test_a_call_held_back_everywhere_has_the_answer_that_is_over_first(waits, soonest, told):
    held = [_held(status, wait_s) for status, wait_s in waits]
    error = from_routing_failure(ProvidersExhausted(["vllm"] * len(held), held))
    assert (error.status, error.headers["Retry-After"]) == (soonest, told)
    assert error.error_type == "rate_limit_error"


@pytest.mark.parametrize("failure, status, told", [
    (NoProviderAvailable("none"), 503, "1"),
    (NoProviderAvailable("none", retry_after_s=7.1), 503, "8"),
    (BudgetStoreUnavailable("away", retry_after_s=5), 503, "5"),
    (ProviderError.from_status("a", 429, "slow down", retry_after_s=1), 429, "1"),
    (ProviderError.from_status("a", 500, "broken"), 502, None),
    (ProvidersExhausted(["a", "b", "c"], [ProviderError.from_status("a", 500, "x", retry_after_s=30),
                                          ProviderError.from_status("b", 500, "x", retry_after_s=12),
                                          ProviderError.from_status("c", 500, "x")]), 502, "12"),
])
def test_an_error_says_when_to_ask_again_when_something_knows(failure, status, told):
    error = from_routing_failure(failure)
    assert (error.status, error.headers.get("Retry-After")) == (status, told)


# -- a stream that broke off ----------------------------------------------------------------------------------


@pytest.mark.parametrize("failure, status, error_type, code, billed, part_way", [
    (ProviderError.unavailable("a", "dropped"), 502, "server_error", CUT_OFF, "maybe", True),
    (ProviderError.from_status("a", 429, "slow down"), 429, "rate_limit_error", CUT_OFF, "maybe", True),
    # Its own code would read as a call that failed whole, and for free.
    (ProviderError.from_status("a", 500, "broken", code="server_error"), 500, "server_error", CUT_OFF, "maybe", True),
    (ProviderError.unusable_reply("a", "broke the schema", code="schema_validation_failed", billed=reply()),
     502, "server_error", "schema_validation_failed", "yes", True),
    (ProviderError.from_status("a", 400, "maximum context length", code="context_length_exceeded"),
     400, "invalid_request_error", CUT_OFF, "maybe", False),
    (KeyError("a bug of the gateway's own"), 500, "server_error", "internal_error", "maybe", False),
])
def test_a_streams_last_event_says_what_failed_and_that_it_may_be_billed(failure, status, error_type, code, billed,
                                                                         part_way):
    error = errors.from_stream_failure(failure)
    assert (error.status, error.error_type, error.code, error.billed) == (status, error_type, code, billed)
    assert error.message.startswith("The reply stopped part-way: ") is part_way and "a bug" not in error.message


def test_an_error_the_gateway_already_put_in_words_ends_a_stream_as_it_is():
    error = GatewayError(504, "past its deadline", code="deadline_exceeded")
    assert errors.from_stream_failure(error) is error
