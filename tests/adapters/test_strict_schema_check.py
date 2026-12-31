"""A caller's strict JSON schema is run in a process that can be killed, and never fetches anything (WIRE-P1).

It used to run on the event loop: one tenant's pattern froze every tenant,
and a remote $ref made the gateway send a GET to a URL the tenant wrote.
SLOW would take years to finish: a test that passes ended it, whatever the
machine's speed.
"""
import asyncio
import json
import signal

import pytest
from pydantic import ValidationError

from app.adapters import schema_check
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.schema_check import SchemaChecker, SchemaCheckFailed, SchemaCheckUnavailable, _Worker
from app.adapters.schema_worker import answer, schema_problem, schema_violation
from app.gateway.errors import from_routing_failure, from_validation_error
from app.gateway import models
from app.gateway.models import InferRouteRequest
from app.resilience.billable_attempts import collect_billable_attempts
from tests.adapters.anthropic_fake import FakeAnthropic, message, text, tool_use
from tests.adapters.test_anthropic_adapter import _adapter
from tests.adapters.test_client_shapes import nested


def _object(a: dict, **more) -> dict:
    return {"type": "object", "properties": {"a": a}, "required": ["a"], "additionalProperties": False, **more}


SLOW = _object({"type": "string", "pattern": "^(a+)+$"})
SLOW_TEXT = json.dumps({"a": "a" * 60 + "!"})
QUICK = _object({"type": "string", "maxLength": 3})


def _format(schema: dict, strict: bool = True) -> dict:
    return {"type": "json_schema", "json_schema": {"name": "x", "strict": strict, "schema": schema}}


def _tool(schema: dict, strict: bool = True) -> dict:
    return {"type": "function", "function": {"name": "f", "strict": strict, "parameters": schema}}


def _request(**fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({
        "model": "claude-opus-5", "messages": [{"role": "user", "content": "hi"}], **fields})


# --- What a schema may refer to ---------------------------------------


@pytest.mark.parametrize("schema", [
    _object({"type": "string"}, **{"not": {"$ref": "http://169.254.169.254/latest/meta-data"}}),
    _object({"$ref": "https://schemas.test/a.json#/x"}),
    _object({"anyOf": [{"type": "string"}, {"$dynamicRef": "other.json"}]}),
    {"$defs": {"enum": {"$recursiveRef": "file:///etc/passwd"}}, **_object({"type": "string"})},  # a name, not the keyword
])
@pytest.mark.parametrize("field,param", [("response_format", "response_format.json_schema.schema"),
                                         ("tools", "tools[0].function.parameters")])
def test_a_reference_out_of_the_schema_is_the_callers_400(schema, field, param):
    with pytest.raises(ValidationError) as refused:
        _request(**{field: _format(schema) if field == "response_format" else [_tool(schema)]})
    error = from_validation_error(refused.value)
    assert (error.status, error.code, error.param, error.billed) == (400, "invalid_value", param, "no")


@pytest.mark.parametrize("schema", [
    {"$defs": {"s": {"type": "string"}}, **_object({"$ref": "#/$defs/s"})},
    _object({"type": "string", "const": "x", "default": {"$ref": "http://data.test"}}),  # data, not a reference
    {"type": "object", "properties": {"$ref": {"type": "string"}}},  # a property that has the keyword's name
])
def test_a_schema_that_refers_only_to_itself_is_taken(schema):
    _request(response_format=_format(schema), tools=[_tool(schema)])


def test_a_loose_tools_schema_is_never_run_so_it_goes_as_written():
    schema = _object({"$ref": "https://schemas.test/a.json"})
    assert _request(tools=[_tool(schema, strict=False)]).tools[0].function.parameters == schema


def _refusal(**fields):
    with pytest.raises(ValidationError) as refused:
        _request(**fields)
    return from_validation_error(refused.value)


def test_the_schemas_of_one_request_are_bounded_together(monkeypatch):
    size = len(json.dumps(QUICK, separators=(",", ":")))
    monkeypatch.setattr(models.settings, "json_schema_max_chars", 2 * size)
    _request(response_format=_format(QUICK), tools=[_tool(QUICK), _tool(SLOW, strict=False)])  # a loose one is free
    error = _refusal(response_format=_format(QUICK, strict=False), tools=[_tool(QUICK), _tool(QUICK)])
    assert (error.status, error.code, error.param) == (400, "invalid_value", "tools[1].function.parameters")
    assert f"more than {2 * size} characters" in error.message


def test_a_schema_past_the_bound_is_never_walked(monkeypatch):
    walked = []
    monkeypatch.setattr(models, "remote_reference", walked.append)
    error = _refusal(response_format=_format(_object({"type": "string", "enum": ["x" * 262_144]})))
    assert (error.status, error.param, walked) == (400, "response_format.json_schema.schema", [])


def test_a_schema_nested_deeper_than_json_can_be_written_is_the_callers_400():
    assert "nests too deep" in _refusal(response_format=_format(nested(200_000))).message


# --- The worker's own rules -------------------------------------------


@pytest.mark.parametrize("schema,why", [
    ({"type": "foo"}, "type: 'foo'"),
    ({"type": "string", "pattern": "("}, "pattern: "),
    (_object({"$ref": "#/$defs/missing"}), "'#/$defs/missing' points at nothing"),
    # A property called "id" or "$id" is a name, and hides nothing.
    ({"properties": {"id": {"type": "string"}}, "not": {"$ref": "#/$defs/gone"}}, "'#/$defs/gone' points at nothing"),
    ({"properties": {"$id": {"type": "string"}}, "not": {"$ref": "#/$defs/gone"}}, "'#/$defs/gone' points at nothing"),
    ({"$id": "urn:a", "not": {"$ref": "#/$defs/gone"}}, "'#/$defs/gone' points at nothing"),
    ({"$defs": {"n": {"$id": "urn:n", "$ref": "#/$defs/m"}, "m": {}}}, "'#/$defs/m' points at nothing"),  # not urn:n's
    ({"not": {"$ref": "#gone"}}, "'#gone' points at nothing"),
    ({"not": {"$dynamicRef": "#gone"}}, "'#gone' points at nothing"),
    ({"$ref": "#/x/y", "x": {"y": {"not": {"$ref": "#/z"}}}}, "'#/z' points at nothing"),  # found through a reference
    ({"title": "t", "not": {"$ref": "#/title"}}, "no schema"),
    ({"$schema": "http://json-schema.org/draft-07/schema#", "definitions": {"a": {"$id": "#a"}},
      "not": {"$ref": "#b"}}, "'#b' points at nothing"),
    ({"$ref": "#"}, "leads back to itself"),
    ({"$defs": {"a": {"$ref": "#/$defs/a"}}, "properties": {"x": {"$ref": "#/$defs/a"}}}, "leads back to itself"),
    ({"properties": {"x": {"anyOf": [{"type": "null"}, {"allOf": [{"$ref": "#/properties/x"}]}]}}},
     "leads back to itself"),
])
def test_a_schema_that_cannot_be_run_is_named_before_the_call(schema, why):
    assert why in schema_problem(schema)


@pytest.mark.parametrize("schema", [
    QUICK, {"$ref": "#/$defs/s", "$defs": {"s": QUICK}},
    {"$defs": {"n": {"$id": "urn:n", "$defs": {"m": {}}, "$ref": "#/$defs/m"}}},  # its "#" is the inner schema
    {"$id": "urn:a", "$ref": "#/$defs/s", "$defs": {"s": QUICK}},
    {"$ref": "#s", "$defs": {"s": {"$anchor": "s", "type": "object"}}},
    {"$schema": "http://json-schema.org/draft-07/schema#", "definitions": {"a": {"$id": "#a"}}, "$ref": "#a"},
    # A tree and a list: each reference goes one step into the value, so a check ends.
    {"type": "object", "properties": {"id": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#"}}}},
    {"$ref": "#/$defs/n", "$defs": {"n": {"properties": {"next": {"anyOf": [{"$ref": "#/$defs/n"}, {"type": "null"}]}}}}},
    # The same schema twice beside itself is no loop.
    {"allOf": [{"$ref": "#/$defs/s"}, {"$ref": "#/$defs/s"}], "$defs": {"s": QUICK}},
    {"$schema": "http://unknown.test/dialect", "$ref": "#/$defs/s", "$defs": {"s": QUICK}},
    True, {},
])
def test_a_schema_that_can_be_run_has_no_problem(schema):
    assert schema_problem(schema) is None


def test_a_reply_is_held_to_the_schema_as_written():
    assert schema_violation(QUICK, '{"a": "abc"}') is None
    assert schema_violation(QUICK, '{"a": "abcd"}') == "it fails the schema's properties/a/maxLength"
    assert schema_violation(QUICK, "{") == "not valid JSON"


def test_whatever_the_validator_raises_is_an_answer():
    assert answer({"replies": [[{"not": {"$ref": "#"}}, "{}"]]}) == {"failed": "RecursionError"}


# --- The process ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_check_past_its_limit_is_killed_while_the_event_loop_runs_on():
    checker, ticks = SchemaChecker(limit_s=0.3), 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticking = asyncio.create_task(tick())
    with pytest.raises(SchemaCheckFailed, match="did not finish within 0.3 s"):
        await checker.violation([(SLOW, SLOW_TEXT)], "t")
    ticking.cancel()
    assert ticks > 0
    [worker] = checker._started
    await worker.ended()
    assert worker._process.returncode == -signal.SIGKILL
    # The next check gets a new worker, not the killed one's pipe (its limit: the machine's, not the test's).
    checker._limit_s = 30
    assert await checker.violation([(QUICK, '{"a": "abcd"}')], "t") is not None
    await checker.close()


@pytest.mark.asyncio
async def test_a_worker_whose_gateway_is_gone_ends_itself():
    # Nobody is left to kill it: its own alarm must, though the regex engine never lets Python run a handler.
    worker = await _Worker.start(limit_s=0.05)
    with pytest.raises(ValueError):  # the pipe closed with no answer
        await worker.ask(json.dumps({"replies": [[SLOW, SLOW_TEXT]]}).encode() + b"\n")
    await worker.ended()
    assert worker._process.returncode == -signal.SIGALRM


@pytest.mark.asyncio
async def test_the_validator_never_fetches_a_reference():
    # Past the request's own check, the validator itself has nothing to fetch with.
    connections = []
    server = await asyncio.start_server(lambda reader, writer: connections.append(writer), "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/latest/meta-data"
    checker = SchemaChecker(limit_s=30)
    with pytest.raises(SchemaCheckFailed):
        await checker.violation([(_object({"type": "string"}, **{"not": {"$ref": url}}), '{"a": "x"}')], "t")
    await checker.close()
    server.close()
    assert connections == []


@pytest.mark.asyncio
async def test_one_caller_cannot_hold_every_worker():
    checker, ended = SchemaChecker(limit_s=30, workers=2), []
    await asyncio.gather(*(checker.violation([(QUICK, '{"a": "x"}')], who) for who in ("a", "b")))  # both started
    checker._limit_s = 1

    async def slow():
        with pytest.raises(SchemaCheckFailed):
            await checker.violation([(SLOW, SLOW_TEXT)], "greedy")
        ended.append("greedy")

    greedy = [asyncio.create_task(slow()) for _ in range(3)]
    await asyncio.sleep(0)  # each has asked
    await checker.violation([(QUICK, '{"a": "x"}')], "other")
    assert len(ended) <= 1  # with both workers taken it would have waited for two kills
    for task in greedy:
        task.cancel()
    await asyncio.gather(*greedy, return_exceptions=True)
    await checker.close()


@pytest.mark.asyncio
async def test_callers_whose_last_check_was_killed_wait_behind_everyone_else():
    """Several tenants with slow schemas used to hold every worker, one kill after another (WIRE-N2)."""
    checker, order = SchemaChecker(limit_s=30, workers=1), []
    await checker.violation([(QUICK, '{"a": "x"}')], "x")  # the worker has started
    checker._limit_s = 0.3
    for who in ("slow1", "slow2"):
        with pytest.raises(SchemaCheckFailed):
            await checker.violation([(SLOW, SLOW_TEXT)], who)
    checker._limit_s = 30

    async def check(who):
        await checker.violation([(QUICK, '{"a": "x"}')], who)
        order.append(who)

    async with checker._slots.one(slow=False):  # every worker is busy while the four arrive
        waiting = []
        for who in ("slow1", "slow2", "new", "other"):
            waiting.append(asyncio.create_task(check(who)))
            await asyncio.sleep(0)
    await asyncio.gather(*waiting)
    await checker.close()
    assert order == ["new", "other", "slow1", "slow2"]
    assert not checker._slow  # each has had a check that ended in time: they wait in turn again


@pytest.mark.asyncio
async def test_callers_known_to_be_slow_always_leave_a_worker_to_the_others():
    slots, entered = schema_check._Slots(2), []

    async def hold(who):
        async with slots.one(slow=True):
            entered.append(who)
            await asyncio.sleep(3600)

    slow = [asyncio.create_task(hold(who)) for who in "ab"]
    await asyncio.sleep(0)
    assert entered == ["a"]
    async with asyncio.timeout(5), slots.one(slow=False):
        pass
    slow[0].cancel()  # and its place is the next slow caller's
    await asyncio.sleep(0.01)
    assert entered == ["a", "b"]
    slow[1].cancel()
    await asyncio.gather(*slow, return_exceptions=True)
    assert (slots._free, slots._free_to_slow) == (2, 1)


@pytest.mark.asyncio
async def test_a_wait_that_was_given_up_leaves_its_place_to_the_next():
    slots, order = schema_check._Slots(1), []

    async def use(who, slow=False):
        async with slots.one(slow=slow):
            order.append(who)

    async with slots.one(slow=False):
        first, second, third = (asyncio.create_task(use(who, who == "third")) for who in ("first", "second", "third"))
        await asyncio.sleep(0)
        first.cancel()  # still waiting
        await asyncio.sleep(0)
    second.cancel()  # its place has come, and it has not run yet
    await asyncio.wait_for(asyncio.gather(first, second, third, return_exceptions=True), 5)
    assert order == ["third"] and slots._free == 1


@pytest.mark.asyncio
async def test_the_callers_known_to_be_slow_stay_bounded(monkeypatch):
    monkeypatch.setattr(schema_check, "_KNOWN_SLOW_CALLERS", 2)
    checker = SchemaChecker()
    for who in "abac":
        checker._note_slow(who)
    assert list(checker._slow) == ["a", "c"]


@pytest.mark.asyncio
async def test_a_schema_that_takes_for_ever_on_any_value_is_refused_before_the_call():
    # Each definition asks for the one before it twice: 2^60 steps, whatever the value.
    twice = {f"d{i}": {"anyOf": [{"$ref": f"#/$defs/d{i - 1}"}] * 2} for i in range(1, 61)}
    schema = {"$defs": {"d0": {"type": "string", "minLength": 1}, **twice}, "$ref": "#/$defs/d60"}
    fake = FakeAnthropic()
    adapter = _adapter(fake, schema_check_limit_s=0.3)
    error = await _error(adapter, _request(response_format=_format(schema)), stream=False)
    await adapter.close()
    assert (error.status, error.code, fake.requests) == (400, "invalid_value", [])


@pytest.mark.asyncio
async def test_a_wait_for_a_worker_ends_before_the_call_but_not_once_the_reply_is_paid_for(monkeypatch):
    monkeypatch.setattr(schema_check, "_WAIT_LIMIT_S", 0.05)
    checker = SchemaChecker(limit_s=30, workers=1)
    async with checker._slots.one(slow=False):  # someone else's check, for as long as this test wants
        with pytest.raises(SchemaCheckUnavailable, match="came free within"):
            await checker.schema_problem([QUICK], "t")
        paid = asyncio.create_task(checker.violation([(QUICK, '{"a": "x"}')], "t"))
        await asyncio.sleep(0.1)
        assert not paid.done()
    assert await paid is None  # the turn that was given up is free again
    assert await checker.schema_problem([QUICK], "t") is None
    await checker.close()


@pytest.mark.asyncio
async def test_with_every_worker_busy_nothing_is_sent(monkeypatch):
    monkeypatch.setattr(schema_check, "_WAIT_LIMIT_S", 0.05)
    fake = FakeAnthropic()
    adapter = _adapter(fake)
    slots = adapter._schemas._slots
    async with slots.one(slow=False), slots.one(slow=False):
        error = await _error(adapter, _request(response_format=_format(QUICK)), stream=False)
    assert (error.kind, error.status, error.code) == (FailureKind.HELD_BACK, 503, "schema_check_unavailable")
    assert fake.requests == []


@pytest.mark.asyncio
async def test_a_worker_that_dies_during_a_check_is_a_failed_check(monkeypatch):
    says_ready_and_leaves = (schema_check.sys.executable, "-c", "print('{\"ready\": true}')")
    monkeypatch.setattr(schema_check, "_COMMAND", says_ready_and_leaves)
    with pytest.raises(SchemaCheckFailed, match="without a verdict"):
        await SchemaChecker(limit_s=30).violation([(QUICK, "{}")], "t")


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [("/no/such/python",), (schema_check.sys.executable, "-c", "raise SystemExit(1)")])
async def test_a_worker_that_cannot_start_is_the_gateways_trouble(monkeypatch, command):
    monkeypatch.setattr(schema_check, "_COMMAND", command)
    with pytest.raises(SchemaCheckUnavailable):
        await SchemaChecker(limit_s=30).violation([(QUICK, "{}")], "t")


@pytest.mark.asyncio
async def test_the_worker_gets_none_of_the_gateways_secrets(monkeypatch):
    monkeypatch.setenv("INFERROUTE_ANTHROPIC_API_KEY", "sk-secret")
    given = {}
    start = asyncio.create_subprocess_exec

    async def spy(*command, **options):
        given.update(options)
        return await start(*command, **options)

    monkeypatch.setattr(schema_check.asyncio, "create_subprocess_exec", spy)
    checker = SchemaChecker(limit_s=30)
    await checker.schema_problem([QUICK], "t")
    await checker.close()
    assert set(given["env"]) <= {"LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"}


@pytest.mark.asyncio
async def test_a_schema_known_to_run_is_not_checked_again(monkeypatch):
    checker = SchemaChecker(limit_s=30)
    assert await checker.schema_problem([QUICK, {"type": "foo"}], "t") == (1, schema_problem({"type": "foo"}))
    assert await checker.schema_problem([QUICK], "t") is None
    asked = []

    async def ask(job, caller, wait_s):
        asked.append(job)
        return {"index": 0, "problem": "no"}

    monkeypatch.setattr(checker, "_ask", ask)
    assert await checker.schema_problem([QUICK], "t") is None
    assert await checker.schema_problem([QUICK, SLOW], "t") == (1, "no")  # only the new one, by its own index
    assert asked == [{"schemas": [SLOW]}]
    await checker.close()


@pytest.mark.asyncio
async def test_a_refused_schema_is_refused_again_and_never_sent():
    # Remembered as good, its second use would be a paid call whose reply cannot be checked.
    fake = FakeAnthropic(message(text("{}")))
    adapter = _adapter(fake, schema_check_limit_s=30)
    for _ in range(2):
        error = await _error(adapter, _request(tools=[_tool(_object({"type": "string", "pattern": "("}))]), stream=False)
        assert (error.status, error.param) == (400, "tools[0].function.parameters")
    await adapter.close()
    assert fake.requests == []


@pytest.mark.asyncio
async def test_the_schemas_known_to_run_stay_bounded_and_the_latest_are_kept(monkeypatch):
    monkeypatch.setattr(schema_check, "_KNOWN_SCHEMAS", 2)
    checker = SchemaChecker(limit_s=30)
    asked = []

    async def ask(job, caller, wait_s):
        asked.extend(job["schemas"])
        return {"problem": None}

    monkeypatch.setattr(checker, "_ask", ask)
    first, second, third = ({"title": title} for title in "abc")
    for schema in (first, second, first, third, first, second):  # third pushes second out, not the reused first
        await checker.schema_problem([schema], "t")
    assert asked == [first, second, third, second]
    assert len(checker._known) == 2


@pytest.mark.asyncio
async def test_closing_the_adapter_ends_its_workers():
    adapter = _adapter(FakeAnthropic(message(text('{"a": "x"}'))), schema_check_limit_s=30)
    await adapter.complete(_request(response_format=_format(QUICK)))
    workers = list(adapter._schemas._started)
    assert workers and all(worker.alive for worker in workers)
    await adapter.close()
    assert not any(worker.alive for worker in workers)


# --- What the caller gets ---------------------------------------------


async def _error(adapter, request, stream: bool) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        if stream:
            async for _ in adapter.stream(request):
                pass
        else:
            await adapter.complete(request)
    return failed.value


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["text", "tool"])
async def test_a_reply_that_could_not_be_checked_in_time_is_refused_and_billed(stream, kind):
    if kind == "text":
        fake, fields = FakeAnthropic(message(text(SLOW_TEXT))), {"response_format": _format(SLOW)}
    else:
        fake = FakeAnthropic(message(tool_use("toolu_1", "f", json.loads(SLOW_TEXT)), stop_reason="tool_use"))
        fields = {"tools": [_tool(SLOW)]}
    adapter = _adapter(fake, schema_check_limit_s=30)
    await adapter._schemas.schema_problem([SLOW], "")  # known to run, with all the time a loaded machine needs
    adapter._schemas._limit_s = 0.3
    error = await _error(adapter, _request(**fields), stream)
    await adapter.close()
    assert (error.code, error.provider_answered, error.billed.usage.output_tokens) == ("schema_check_failed", True, 30)
    told = from_routing_failure(error)
    assert (told.status, told.code, told.billed) == (502, "schema_check_failed", "yes")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_schema_that_cannot_be_run_is_refused_before_the_call(stream):
    fake = FakeAnthropic()
    adapter = _adapter(fake, schema_check_limit_s=30)
    error = await _error(adapter, _request(tools=[_tool(QUICK), _tool(_object({"type": "string", "pattern": "("}))]),
                         stream)
    await adapter.close()
    assert (error.kind, error.status, error.param) == (FailureKind.UNSUPPORTED, 400, "tools[1].function.parameters")
    assert fake.requests == []


@pytest.mark.asyncio
async def test_with_no_worker_to_be_had_nothing_is_sent(monkeypatch):
    monkeypatch.setattr(schema_check, "_COMMAND", ("/no/such/python",))
    fake = FakeAnthropic()
    error = await _error(_adapter(fake), _request(response_format=_format(QUICK)), stream=False)
    assert (error.kind, error.status, error.code) == (FailureKind.HELD_BACK, 503, "schema_check_unavailable")
    assert fake.requests == []


@pytest.mark.asyncio
async def test_a_call_cut_off_while_its_reply_is_checked_is_booked_at_its_price(monkeypatch):
    adapter = _adapter(FakeAnthropic(message(text('{"a": "x"}'))), schema_check_limit_s=30)
    checking = asyncio.Event()

    async def never(replies, caller):
        checking.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(adapter._schemas, "violation", never)
    with collect_billable_attempts() as attempts:
        call = asyncio.create_task(adapter.complete(_request(response_format=_format(QUICK))))
        await checking.wait()
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
    await adapter.close()
    assert [attempt.billed.usage.output_tokens for attempt in attempts] == [30]


@pytest.mark.parametrize("schema", [
    {"type": "object", "$defs": []},
    {"type": "object", "properties": []},
])
def test_a_malformed_schema_is_the_callers_400_not_a_crash(schema):
    with pytest.raises(ProviderError) as refused:
        _adapter(FakeAnthropic()).build_params(_request(response_format=_format(schema)))
    assert refused.value.kind == FailureKind.UNSUPPORTED


def test_a_schema_nested_too_deep_is_the_callers_400():
    schema: dict = {"type": "string"}
    for _ in range(3000):
        schema = {"type": "array", "items": schema}
    request = _request()
    request.response_format = _request(response_format=_format(QUICK)).response_format
    request.response_format.json_schema.schema_ = schema
    with pytest.raises(ProviderError) as refused:
        _adapter(FakeAnthropic()).build_params(request)
    assert refused.value.kind == FailureKind.UNSUPPORTED
