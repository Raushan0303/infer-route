"""No log line holds a request's text, unless its tenant opted in to trace content (RUN-R2).

A provider's 400 that quoted the prompt put it word for word in two WARNING lines, and a library's exception that
quoted it would have put it in a traceback. Each failure here quotes the prompt; what is read is what production's
handler writes.
"""
import asyncio
import gc
import json
import logging
import traceback
import warnings
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import asyncpg
import httpx
import openai
import pytest
from mcp import Client, MCPError
from mcp.server.lowlevel import Server
from pydantic import BaseModel, ValidationError
from redis.exceptions import ConnectionError as RedisDown

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamStart, TextDelta
from app.core.config import settings
from app.gateway.errors import internal_error
from app.gateway.models import InferRouteUsage
from app.mcp.gateway import MCPGateway, MCPNoAnswer, MCPUnavailable
from app.mcp.registry import MCPRegistry, MCPReplica
from app.observability.log_words import known_words, place, reason, told
from app.observability.logs import EVENT_FIELDS, bind_request_state, configure_logging, unbind_request_state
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
    ("bad 'alice' in 'model'", "bad … in model"),
    ("wrong model.: too low", "wrong model. too low"),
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


ERROR = ValueError(BARE)
OURS, LIBRARY = "inferroute", "mcp.client.streamable_http"


class _Holder:
    """An object of nobody's the log knows, with the request in its repr."""

    def __repr__(self) -> str:
        return f"<_Holder {SECRET}>"


@pytest.mark.parametrize("in_request", [True, False], ids=["in a request", "outside one"])
@pytest.mark.parametrize("logger,message,args,said", [
    (OURS, ERROR, (), "input should be a valid string"),
    (OURS, "Failed: %s", (ERROR,), "Failed: input should be a valid string"),
    (OURS, "Failed: %(why)s of %(tool)s", ({"why": ERROR, "tool": "search"},), "back of search"),
    (OURS, "Failed: %s", ([{"why": (ERROR,)}],), "input should be a valid string"),
    (OURS, "Failed: %s", (_Holder(),), "Failed: …"),
    (OURS, "Failed: %s", (OSError(BARE),), "Failed: input should be a valid string"),
    (LIBRARY, f"Unknown SSE event: {SECRET}", (), "unknown sse event: …"),
    (LIBRARY, "Tried %d times: %s", (3, SECRET), "Tried 3 times: …"),
    (LIBRARY, "Got %s", ({SECRET: [SECRET, 401, None]},), "401, None"),
    (LIBRARY, "Failed: %(why)s", ({"why": SECRET},), "Failed: … result … back"),
    (LIBRARY, _Holder(), (), "…"),
])
def test_wherever_a_foreign_text_stands_in_a_line_only_known_words_are_left(written, logger, message, args, said, in_request):
    token = bind_request_state({"request_id": "req_abc"} if in_request else None)
    try:
        logging.getLogger(logger).error(message, *args)
    finally:
        unbind_request_state(token)
    out = written()
    assert said in out.replace("\\u2026", "…"), out
    assert not [mark for mark in MARKS if mark in out], out


def test_the_fields_of_a_line_hold_no_exceptions_text(written):
    logging.getLogger(OURS).error("Failed", extra={EVENT_FIELDS: {"why": ERROR, "at": [ERROR], "model": "llama"}})
    out = written()
    assert "input should be a valid string" in out and "llama" in out and "PROMPTSECRET" not in out


def test_what_the_gateway_names_and_counts_with_is_written_whole(written):
    at = datetime(2026, 12, 28, tzinfo=timezone.utc)
    logging.getLogger(OURS).error("%s %s %s %s %s", "a tenant's own name", Path("/data/outbox"), Decimal("0.25"), at, True)
    logging.getLogger("uvicorn.error").error("Uvicorn running on %s://%s:%d", "http", "0.0.0.0", 8070)
    out = written()
    assert "a tenant's own name /data/outbox 0.25 2026-12-28 00:00:00+00:00 True" in out
    assert "Uvicorn running on http://0.0.0.0:8070" in out
    replica = MCPReplica("r1", "search", "mcp://r1")
    logging.getLogger(OURS).error("%s", replica)
    assert "mcp://r1" in written()


def test_the_text_of_a_failed_start_keeps_its_frames_and_not_what_an_error_quotes(written):
    """uvicorn is handed the traceback of a lifespan that failed as a string, and logs it as its own line."""
    try:
        raise ERROR
    except ValueError:
        logging.getLogger("uvicorn.error").error(traceback.format_exc())
    first = written()
    logging.getLogger("uvicorn.error").error(f"Traceback (most recent call last):\n{SECRET}")  # no error is handled now
    assert "raise ERROR" in first and "ValueError: input should be a valid string" in first
    assert "PROMPTSECRET" not in first + written()


@pytest.mark.asyncio
async def test_nor_does_asyncios_line_of_a_task_nobody_waited_for(written):
    async def fails():
        raise ValueError(BARE)
    task = asyncio.create_task(fails(), name="t")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    del task
    gc.collect()
    out = written()
    assert "task exception was never retrieved" in out and "in fails" in out and "input should be a valid string" in out
    assert "PROMPTSECRET" not in out


def test_nor_does_a_python_warning_which_is_a_line_now(written, capsys):
    capsys.readouterr()
    configure_logging("INFO", "text")
    warnings.warn(f"Expected `dict` but got `{SECRET}` with value {SECRET}", stacklevel=1)
    said = capsys.readouterr()
    assert "WARNING inferroute UserWarning at" in said.out and "test_no_request_text_in_logs.py" in said.out
    assert "but" in said.out and "PROMPTSECRET" not in said.out + said.err


def test_a_line_that_cannot_be_written_says_where_and_not_what(capsys):
    handler = configure_logging("INFO", "json")  # not through the logger: pytest's own handler raises
    handler.handle(logging.getLogger(LIBRARY).makeRecord(LIBRARY, logging.ERROR, __file__, 7, "%d calls", (SECRET,), None))
    said = capsys.readouterr()
    [line] = [json.loads(text) for text in said.out.splitlines()]
    assert line["message"].startswith("A log line could not be written: ") and LIBRARY in line["message"]
    assert f"{Path(__file__).name}:7 " in line["message"] and "PROMPTSECRET" not in said.out + said.err


def test_a_line_of_an_opted_in_tenants_request_is_written_whole(written, monkeypatch):
    monkeypatch.setattr(settings, "trace_content_tenants", "acme")
    token = bind_request_state({"principal": type("P", (), {"tenant": "acme"})()})
    try:
        logging.getLogger(LIBRARY).error(f"Unknown SSE event: {SECRET}")
    finally:
        unbind_request_state(token)
    assert SECRET in written()


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [True, False], ids=["the call was sent", "it was not"])
async def test_nor_do_the_two_lines_of_a_tool_call_nobody_answered(written, sent):
    """The second said, whole, what the first had cut: the gateway's own exception had taken the text over."""
    from mcp.shared.exceptions import ConnectionClosedError

    class Gone(Client):
        async def __aenter__(self):
            if not sent:
                raise MCPError(-32000, f"no record found for {SECRET}")
            return await super().__aenter__()

        async def call_tool(self, *args, **kwargs):
            raise ConnectionClosedError(-32000, f"no record found for {SECRET}")

    registry = MCPRegistry()
    registry.register("search", "r1", "mcp://r1")
    with pytest.raises(MCPNoAnswer if sent else MCPUnavailable) as failed:
        await MCPGateway(registry, lambda *_: Gone(Server("s"))).invoke("search", {"q": SECRET})
    logging.getLogger(OURS).warning("MCP tool %r failed: %s", "search", failed.value)
    out = written()
    assert out.count("found for") == 2 and not [mark for mark in MARKS if mark in out], out


# What an operator meets, as the libraries word it, and what must still be read of it.
@pytest.mark.parametrize("text,said", [
    ("unexpected connection_lost() call", "unexpected connection_lost … call"),
    ("cannot perform operation: another operation is in progress", None),
    ("connection was closed in the middle of operation", None),
    ("pool is closing", None),
    ("All connection attempts failed", None),
    ("Server disconnected without sending a response.", None),
    ("MISCONF Redis is configured to save RDB snapshots, but it's currently unable to persist to disk.",
     "… redis is configured to … but it's currently unable to persist to …"),
    ("OOM command not allowed when used memory > 'maxmemory'.", "oom command not allowed when used memory … maxmemory."),
    ("READONLY You can't write against a read only replica.", None),
    ("Failed to export span batch code: 401, reason: Unauthorized", "failed to export span batch code: … reason: unauthorized"),
    ("no answer from Postgres within 5.0 s", "no answer from postgres within … s"),
    ("list index out of range", None),
])
def test_the_common_failures_can_still_be_told_apart(text, said):
    assert known_words(text) == (said or text.lower())


def _failed(work) -> Exception:
    try:
        work()
    except Exception as error:
        return error
    raise AssertionError("it did not fail")


def _of(cause: str):
    """Raises, while another error is handled, an error with that link to it."""
    def work():
        try:
            raise RedisDown("Error 61 connecting to ledger:6379.")
        except RedisDown as e:
            down = ConnectionRefusedError(61, "Connect call failed")
            if cause == "hidden":
                raise down from None
            if cause == "direct":
                raise down from e
            raise down  # noqa: B904 - the link Python makes by itself is the case
    return work


def _line_of(error: Exception) -> str:
    record = logging.getLogger(OURS).makeRecord(OURS, logging.ERROR, __file__, 1, "Failed", (), (type(error), error, None))
    return json.loads(configure_logging("INFO", "json").format(record))["traceback"]


@pytest.mark.parametrize("cause", ["direct", "hidden", "in between"])
def test_a_traceback_is_the_one_python_prints_when_there_is_nothing_to_cut(cause):
    error = _failed(_of(cause))
    assert _line_of(error) == "".join(traceback.format_exception(error)).rstrip()


def test_a_traceback_names_each_error_of_a_group_once():
    inner, other = _failed(_of("hidden")), OSError(5, "Input/output error")
    group = ExceptionGroup(SECRET, [inner, other])
    group.__cause__ = inner  # it is written above, and not again as the group's first
    lines = _line_of(group).splitlines()
    assert [line for line in lines if line.startswith("Exception ")] == ["Exception 2 of ExceptionGroup:"]
    assert lines.count("ConnectionRefusedError: [Errno 61] Connect call failed") == 1
    assert lines.count("OSError: [Errno 5] Input/output error") == 1 and "PROMPTSECRET" not in "".join(lines)
    alone = _line_of(ExceptionGroup("", [other])).splitlines()
    assert "Exception 1 of ExceptionGroup:" in alone


def test_errors_that_name_each_other_as_their_cause_are_written_once():
    one, two = OSError(1, "one"), OSError(2, "two")
    one.__cause__, two.__cause__ = two, one
    assert [line for line in _line_of(one).splitlines() if "Errno" in line] == [
        "FileNotFoundError: [Errno 2] two", "PermissionError: [Errno 1] one"]
