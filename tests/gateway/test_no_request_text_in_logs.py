"""No log line holds a request's text, unless its tenant opted in to trace content (RUN-R2).

A provider's 400 that quoted the prompt put it word for word in two WARNING lines, and a library's exception that
quoted it would have put it in a traceback. Each failure here quotes the prompt; what is read is what production's
handler writes.
"""
import json
import logging

import asyncpg
import httpx
import openai
import pytest
from pydantic import BaseModel, ValidationError
from redis.exceptions import ConnectionError as RedisDown

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamStart, TextDelta
from app.core.config import settings
from app.gateway.errors import internal_error
from app.gateway.models import InferRouteUsage
from app.observability.log_words import known_words, place, reason, told
from app.observability.logs import bind_request_state, configure_logging, unbind_request_state
from tests.gateway.app_harness import FakeAdapter

SECRET = "PROMPTSECRET my HIV result came back"
QUOTED = f"Invalid content: '{SECRET}' is not allowed"
BARE = f"Input should be a valid string, got {SECRET}"
MARKS = ("PROMPTSECRET", "HIV")


@pytest.fixture(params=["json", "text"])
def written(request, capsys):
    """What the production handler has written to stdout since the last call, at every level."""
    configure_logging("DEBUG", request.param)  # tests/conftest.py puts the old setup back afterwards
    capsys.readouterr()
    return lambda: capsys.readouterr().out


def _provider_says(text: str, status: int = 400, **fields) -> ProviderError:
    return ProviderError.from_status("vllm", status, text, error_type="invalid_request_error", **fields)


def _library_bug() -> ValueError:
    """An adapter's bug whose exception quotes the request, raised while an SDK's error that quotes it is handled."""
    response = httpx.Response(400, request=httpx.Request("POST", "http://vllm/v1/chat/completions"))
    try:
        try:
            raise openai.BadRequestError(QUOTED, response=response, body={"message": QUOTED})
        except openai.BadRequestError as error:
            raise KeyError(SECRET) from error
    except KeyError:
        bug = ValueError(BARE)
        bug.__context__ = ExceptionGroup(SECRET, [TypeError(QUOTED)])
        return bug


FAILURES = {
    "a 400 that quotes the prompt": lambda: _provider_says(QUOTED),
    "a 400 that repeats it without quotes": lambda: _provider_says(BARE, 422),
    "a code, a type and a param that are the prompt": lambda: ProviderError.from_status(
        "vllm", 400, SECRET, error_type=SECRET, code=SECRET, param=f"messages.{SECRET}"),
    "a 500 that quotes it": lambda: _provider_says(QUOTED, 500),
    "a 429 that quotes it": lambda: _provider_says(QUOTED, 429),
    "the gateway's own words about a value": lambda: ProviderError.unsupported("vllm", QUOTED, param="messages"),
    "a bug whose text quotes it": _library_bug,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("failure", FAILURES)
async def test_no_line_of_a_failed_call_holds_the_prompt(harness, written, failure, stream):
    harness.providers(vllm=("llama", ("llama*",), FakeAdapter(FAILURES[failure]())))
    harness.open_mode()
    r = await harness.chat(model="llama", stream=stream, messages=[{"role": "user", "content": SECRET}])
    out = written()
    assert r.status_code >= 400 and "vllm" in out  # a line was written
    assert not [mark for mark in MARKS if mark.lower() in out.lower()], out


def test_nor_does_the_line_of_a_failure_inside_the_gateway(written):
    token = bind_request_state({"request_id": "req_abc"})
    try:
        internal_error(ValueError(BARE))
    finally:
        unbind_request_state(token)
    out = written()
    assert "ValueError: input should be a valid string" in out and "PROMPTSECRET" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [_provider_says(QUOTED, 500), _library_bug()], ids=["provider", "bug"])
async def test_nor_does_a_line_of_a_stream_that_breaks_off(harness, written, failure):
    begun = [StreamStart("chatcmpl-1", "llama", usage=InferRouteUsage(input_tokens=1, output_tokens=0)),
             TextDelta("Hel"), failure]
    harness.providers(vllm=("llama", ("llama*",), FakeAdapter(begun)))
    harness.open_mode()
    r = await harness.chat(model="llama", stream=True, messages=[{"role": "user", "content": SECRET}])
    out = written()
    assert r.status_code == 200 and "Hel" in r.text and "vllm" in out
    assert not [mark for mark in MARKS if mark.lower() in out.lower()], out


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in,logged", [("beta, acme", True), ("beta", False), ("", False)])
async def test_a_tenant_that_opted_in_gets_the_providers_own_words(harness, written, monkeypatch, opted_in, logged):
    monkeypatch.setattr(settings, "trace_content_tenants", opted_in)
    harness.providers(vllm=("llama", ("llama*",), FakeAdapter(_provider_says(QUOTED))))
    harness.keys_mode()
    await harness.chat(await harness.issue("acme"), model="llama", messages=[{"role": "user", "content": SECRET}])
    out = written()
    assert out.count(SECRET) == (2 if logged else 0), out  # the attempt's line, and the one of the caller's error


@pytest.mark.asyncio
async def test_an_operator_can_still_tell_why_a_provider_refuses(harness, capsys):
    configure_logging("INFO", "json")
    harness.providers(vllm=("llama", ("llama*",), FakeAdapter(_provider_says(
        "Your credit balance is too low to access the Anthropic API.", code="billing_not_active"))))
    harness.open_mode()
    await harness.chat(model="llama")
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    [attempt] = [line for line in lines if line.get("event") == "provider_attempt"]
    assert (attempt["status"], attempt["code"], attempt["type"], attempt["detail"]) == (
        402, "billing_not_active", "invalid_request_error",
        "your credit balance is too low to access the anthropic api.")


@pytest.mark.parametrize("text,said", [
    ("This model's maximum context length is 8192 tokens. However, you requested 9000 tokens",
     "this model's maximum context length is … tokens. however, you requested … tokens"),
    ("Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
     "unsupported parameter: max_tokens is not supported with this model. use max_completion_tokens instead."),
    ("bad value 'the account is not active' for user", "bad value … for user"),  # known words, but quoted text
    ('it said "and never closed', "it …"),
    ("card 4111 1111 1111 1111, माझा निकाल, naïve", "…"),
    ("", ""),
])
def test_only_known_words_are_said(text, said):
    assert known_words(text) == said


def test_a_long_text_is_read_and_said_only_in_part():
    assert len(known_words("too long " * 10**6)) <= 300


def test_a_reason_is_one_name_and_a_place_holds_no_key_of_the_callers():
    assert [reason(value) for value in (None, "model_not_found", "400", SECRET)] == [None, "model_not_found", "400", "…"]
    assert [place(value) for value in (None, "messages[0].content", "logit_bias.alice", "x.5551234567", SECRET)] == [
        None, "messages[0].content", "logit_bias.…", "….…", "…"]


class _Row(BaseModel):
    count: int


def _refused_by_pydantic() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        _Row(count=SECRET)
    return caught.value


@pytest.mark.parametrize("error,kept", [
    (ConnectionRefusedError(61, "Connect call failed ('10.0.0.7', 5432)"), "10.0.0.7"),
    (RedisDown("Error 61 connecting to ledger:6379."), "ledger:6379"),
    (asyncpg.UndefinedTableError('relation "usage_log" does not exist'), "usage_log"),
    (ProviderError("vllm", FailureKind.PROVIDER, 502, "could not reach 10.0.0.9"), "10.0.0.9"),
])
def test_a_stores_and_the_systems_own_words_stay(error, kept):
    assert kept in told(error)


@pytest.mark.parametrize("in_request", [True, False], ids=["in a request", "outside one"])
@pytest.mark.parametrize("error", [
    _refused_by_pydantic(), asyncpg.DataError(f"invalid input for query argument $3: '{SECRET}'"),
    asyncpg.UniqueViolationError(f"duplicate key value: {SECRET}")], ids=["pydantic", "postgres", "a constraint"])
def test_what_quotes_its_input_is_cut_outside_a_request_too(written, error, in_request):
    """A usage row is written after its request: Postgres may quote it then."""
    token = bind_request_state({"request_id": "req_abc"} if in_request else None)
    try:
        logging.getLogger("inferroute").error("Not written: %s", error, exc_info=error)
    finally:
        unbind_request_state(token)
    out = written()
    assert "PROMPTSECRET" not in out and type(error).__name__ in out


def test_the_record_other_handlers_get_is_not_changed():
    error = ValueError(SECRET)
    record = logging.getLogger("inferroute").makeRecord("inferroute", logging.ERROR, __file__, 1, "%s", (error,),
                                                        (ValueError, error, None))
    token = bind_request_state({"request_id": "req_abc"})
    try:
        assert SECRET not in configure_logging("INFO", "json").format(record)
    finally:
        unbind_request_state(token)
    assert record.args == (error,) and record.exc_text is None
