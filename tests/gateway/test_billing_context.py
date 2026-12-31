"""Each provider attempt of a request is billed once, or not at all: by its row, or by what a crash would leave.

These tests run a BillingContext on a real attempt journal. `a_crash_would_bill()` is what the next process
would find open on disk and bill at its bound; row_id_for_reply() and row_id_for_failure() give the ids the
request's usage rows carry. usage_log keeps one row per id, so an id given twice is a row that is lost.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from app.adapters.errors import ProviderError
from app.gateway import attempt_journal
from app.gateway.attempt_journal import AttemptJournal, open_attempts
from app.gateway.billing_context import (
    BillingContext,
    billing_scope,
    current_billing,
    journaled,
    report_gateway_embedding,
    report_gateway_reply,
)
from app.gateway.models import InferRouteUsage
from tests.gateway.app_harness import reply

CLAUDE, GPT = SimpleNamespace(provider_id="anthropic"), SimpleNamespace(provider_id="openai")


@pytest.fixture
def journal(tmp_path):
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    yield journal
    journal.close()


@pytest.fixture
def billing(journal):
    return BillingContext("t_1", "key_1", "req_1", "tr_1", "auto", {"campaign": "q4"}, journal=journal)


def a_crash_would_bill(billing: BillingContext) -> list[str]:
    billing.journal.flush()
    return [attempt["row_id"] for attempt in open_attempts(billing.journal.path)]


async def attempted(billing: BillingContext, provider, outcome, model: str = "claude-sonnet-5-5"):
    """One attempt at `provider` through journaled(), as the failover chain makes it; the error, or the reply."""
    async def action(_):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    with billing_scope(billing):
        try:
            return await journaled(action, model_for=lambda _: model, request=None)(provider)
        except Exception as error:
            assert error is outcome  # the caller sees the provider's error, not one of the bookkeeping's
            return error


def unanswered(provider: str = "anthropic") -> ProviderError:
    return ProviderError.no_answer(provider, "no answer", model="claude-sonnet-5-5")


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    ProviderError.unavailable("anthropic", "connection refused"), RuntimeError("a fault of the gateway's own")],
    ids=["the provider was never reached", "an error nobody foresaw"])
async def test_an_attempt_that_failed_with_nothing_to_bill_is_closed_at_once(billing, error):
    # Left open, it would be billed at its bound if this process died within the request's other attempts.
    await attempted(billing, CLAUDE, error)
    assert a_crash_would_bill(billing) == []
    assert billing.row_id_for_failure(error, "anthropic") is None


@pytest.mark.asyncio
async def test_an_attempt_the_provider_may_bill_stays_open_until_its_row_is_written(billing):
    error = await attempted(billing, CLAUDE, unanswered())
    [attempt] = billing.attempts
    assert a_crash_would_bill(billing) == [attempt.row_id]
    assert billing.row_id_for_failure(error, "anthropic") == attempt.row_id
    assert billing.row_id_for_failure(error, "anthropic") is None  # one row, one id
    billing.end_unbilled_failures()
    assert a_crash_would_bill(billing) == [attempt.row_id]  # its row closes it (usage_writer), not the sweep


@pytest.mark.asyncio
async def test_the_reply_s_row_has_the_id_of_the_attempt_that_answered(billing):
    await attempted(billing, CLAUDE, ProviderError.unavailable("anthropic", "refused"))
    await attempted(billing, GPT, reply())
    failed, answered = billing.attempts
    assert a_crash_would_bill(billing) == [answered.row_id]
    billing.end_unbilled_failures()
    assert a_crash_would_bill(billing) == [answered.row_id]  # the sweep leaves an answered call open for its row
    assert billing.row_id_for_reply() == answered.row_id
    assert billing.row_id_for_reply() is None


@pytest.mark.asyncio
async def test_a_reply_never_takes_the_id_of_an_attempt_that_got_no_answer(billing):
    await attempted(billing, CLAUDE, unanswered())
    assert billing.row_id_for_reply() is None  # a cached reply, say: no attempt of this request answered


@pytest.mark.asyncio
async def test_a_failure_never_takes_the_id_of_the_attempt_that_answered(billing):
    await attempted(billing, CLAUDE, reply())
    assert billing.row_id_for_failure(unanswered(), "anthropic") is None


@pytest.mark.asyncio
async def test_a_reply_lost_before_it_was_served_has_one_row_and_a_crash_would_bill_nothing_more(billing):
    """A cancel in the cache write: its row had an id of its own, so the next start billed the call again."""
    lost = ProviderError.unusable_reply("openai", "cancelled", code="cancelled_after_reply", billed=reply())
    with billing_scope(billing):  # the chat's retrieval, booked with the id of its own attempt
        embedding = await billing.begin("openai", "text-embedding-3-small", 0.1)
    embedding.answered = embedding.billed = True
    await attempted(billing, CLAUDE, ProviderError.unavailable("anthropic", "refused"))
    await attempted(billing, GPT, reply())
    answered = billing.attempts[-1]
    assert billing.row_id_for_failure(lost, "openai") == answered.row_id
    assert billing.row_id_for_failure(lost, "openai") is billing.row_id_for_reply() is None  # one row, one id
    billing.journal.end(embedding.row_id)
    billing.journal.end(answered.row_id)  # as the writer does, once the row is kept
    billing.end_unbilled_failures()
    assert a_crash_would_bill(billing) == []


@pytest.mark.asyncio
async def test_each_of_two_unanswered_attempts_at_one_provider_gets_its_own_row(billing):
    first = await attempted(billing, CLAUDE, unanswered())
    second = await attempted(billing, CLAUDE, unanswered())
    ids = [attempt.row_id for attempt in billing.attempts]
    assert [billing.failed_attempt(error, "anthropic").row_id for error in (first, second)] == ids
    assert [billing.row_id_for_failure(error, "anthropic") for error in (first, second)] == ids


@pytest.mark.asyncio
async def test_a_cancelled_attempt_is_found_by_its_provider(billing):
    # Its error is made by the adapter after the cancel, so the attempt never saw it.
    with billing_scope(billing):
        at_claude = await billing.begin("anthropic", "claude-sonnet-5-5", 0.1)
        at_openai = await billing.begin("openai", "gpt-4o", 0.2)
    assert billing.row_id_for_failure(unanswered("anthropic"), "anthropic") == at_claude.row_id
    assert billing.row_id_for_failure(unanswered("groq"), "groq") is None
    billing.end_unbilled_failures()  # the one at OpenAI was cancelled before it went out: nothing to bill
    assert a_crash_would_bill(billing) == [at_claude.row_id]
    assert billing.row_id_for_failure(unanswered("openai"), "openai") is None
    assert at_openai.row_id not in a_crash_would_bill(billing)


@pytest.mark.asyncio
async def test_the_attempt_line_says_who_pays_and_how_much_at_most(journal):
    asked = []

    def bound_for(request, provider, model):
        asked.append((request, provider.provider_id, model))
        return 0.42

    billing = BillingContext("t_1", "key_1", "req_1", "tr_1", "auto", {"campaign": "q4"}, journal=journal,
                             bound_for=bound_for, held_usd=lambda: 0.5)

    async def action(_):
        journal.flush()
        [line] = open_attempts(journal.path)
        return line

    with billing_scope(billing):
        line = await journaled(action, model_for=lambda _: "claude-sonnet-5-5", request="the request")(CLAUDE)
    assert {k: v for k, v in line.items() if k not in ("row_id", "created_at")} == {
        "tenant_id": "t_1", "key_id": "key_1", "request_id": "req_1", "trace_id": "tr_1", "requested_model": "auto",
        "metadata": {"campaign": "q4"}, "provider": "anthropic", "model": "claude-sonnet-5-5", "bound_usd": 0.42,
        "held_usd": 0.5}
    assert asked == [("the request", "anthropic", "claude-sonnet-5-5")]


@pytest.mark.asyncio
async def test_a_bound_that_cannot_be_worked_out_does_not_fail_the_call(journal):
    def broken(*_):
        raise KeyError("no such price")

    billing = BillingContext("t_1", None, "req_1", "", None, {}, journal=journal, bound_for=broken)
    assert (await attempted(billing, CLAUDE, reply())).content == "ok"
    assert billing.attempts[0].bound_usd is None


@pytest.mark.asyncio
async def test_a_disk_that_refuses_the_attempt_line_does_not_stop_the_call(tmp_path, caplog):
    (tmp_path / "a-file").write_text("")
    journal = AttemptJournal(tmp_path / "a-file" / "outbox.jsonl")  # its folder cannot be made
    billing = BillingContext("t_1", None, "req_1", "", None, {}, journal=journal)
    assert (await attempted(billing, CLAUDE, reply())).content == "ok"
    assert "Could not write the attempt line for request req_1" in caplog.text


@pytest.mark.asyncio
async def test_a_call_outside_a_request_is_made_as_it_is():
    async def action(provider):
        return provider.provider_id, current_billing()

    with billing_scope(BillingContext("t_1", None, "req_1", "", None, {})):
        pass  # over: the next call is not this request's
    assert await journaled(action, model_for=lambda _: "m", request=None)(CLAUDE) == ("anthropic", None)


@pytest.mark.asyncio
async def test_the_gateway_s_own_call_is_priced_by_what_was_billed_and_a_reply_with_no_usage_is_not():
    calls = []

    async def record(call):
        calls.append(call)

    with billing_scope(BillingContext("t_1", None, "req_1", "", None, {}, record_internal=record)):
        await report_gateway_reply("shadow", SimpleNamespace(usage=None, model="gpt-4o", provider="openai"))
        assert calls == []
        await report_gateway_reply("shadow", SimpleNamespace(
            usage=InferRouteUsage(input_tokens=1_000_000, output_tokens=0), model="claude-sonnet-5-5", provider=None))
        await report_gateway_reply("shadow", SimpleNamespace(
            usage=InferRouteUsage(input_tokens=5, output_tokens=0), model=None, provider="vllm"))
    priced, unknown = calls
    assert priced.provider == "unknown" and priced.model == "claude-sonnet-5-5" and priced.cost.usd > 0
    assert (unknown.provider, unknown.model, unknown.cost.usd) == ("vllm", "", None)


@pytest.mark.asyncio
async def test_an_embedding_s_row_has_its_tokens_as_input_only():
    calls = []

    async def record(call):
        calls.append(call)

    with billing_scope(BillingContext("t_1", None, "req_1", "", None, {}, record_internal=record)):
        await report_gateway_embedding("semantic_cache", provider="openai", model="text-embedding-3-small",
                                       text="hello", tokens=7, bytes_per_token=4)
    assert [(call.usage.input_tokens, call.usage.output_tokens) for call in calls] == [(7, 0)]


@pytest.mark.asyncio
async def test_a_call_the_gateway_makes_outside_any_request_is_no_error(caplog):
    # A health probe's, say: counted, with nobody to bill. An error line for each would bury the real ones.
    await report_gateway_reply("shadow", reply())
    with billing_scope(BillingContext("t_1", None, "req_1", "", None, {})):
        await report_gateway_reply("shadow", reply())
    assert [record for record in caplog.records if record.levelname == "ERROR"] == []


@pytest.mark.asyncio
async def test_an_embedding_whose_provider_counted_nothing_is_billed_at_its_text_s_bound():
    calls = []

    async def record(call):
        calls.append(call)

    billing = BillingContext("t_1", None, "req_1", "tr_1", None, {}, record_internal=record)
    with billing_scope(billing):
        await report_gateway_embedding("semantic_cache", provider="openai", model="text-embedding-3-small",
                                       text="x" * 41, tokens=None, bytes_per_token=4.0)
    [call] = calls
    assert (call.usage.input_tokens, call.cost.status) == (11, "estimated")


@pytest.mark.asyncio
async def test_a_call_cancelled_while_its_attempt_line_is_written_was_never_made(billing, monkeypatch):
    disk, writing = threading.Event(), threading.Event()
    real_write = attempt_journal.write_lines

    def slow(*args, **kwargs):
        writing.set()
        assert disk.wait(30)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(attempt_journal, "write_lines", slow)
    beginning = asyncio.create_task(billing.begin("anthropic", "claude-sonnet-5-5", 0.5))
    try:
        await asyncio.to_thread(writing.wait, 30)
        beginning.cancel()
        with pytest.raises(asyncio.CancelledError):
            await beginning
    finally:
        disk.set()
    assert a_crash_would_bill(billing) == []  # the line did reach the disk, and no provider saw the call
