"""A model at a provider account is not called again until its Retry-After has passed (WIRE-R6).

Before: a first provider that said "wait 60 s" was asked first by each of
the next ten requests, and a pinned Claude call that got a 429 was sent
again at once, with the same key, through the account's second entry.
"""
import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.gateway.errors import from_routing_failure
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.resilience.attempts_trail import collect_attempts
from app.resilience.retry_after import MAX_MODELS, MAX_TENANTS_PER_MODEL, RetryAfterBook
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import TENANT_HEADER, RoutingService
from tests.fake_clock import FakeClock

SONNET, HAIKU = "claude-sonnet-5-5", "claude-haiku-5-5"


def _limited(retry_after_s: float | None = 60) -> ProviderError:
    return ProviderError("p", FailureKind.RATE_LIMITED, 429, "slow down", retry_after_s=retry_after_s)


def _overloaded(retry_after_s: float | None = 60) -> ProviderError:
    return ProviderError.from_status("p", 529, "Overloaded", retry_after_s=retry_after_s)


class Upstream:
    """An adapter that raises `error` while it is set, and counts the models it was asked for."""

    def __init__(self, error: ProviderError | None = None):
        self.error, self.asked = error, []

    async def complete(self, request, extra_headers=None):
        self.asked.append(request.model)
        if self.error is not None:
            raise self.error
        return InferRouteResponse(content="ok", model=request.model, provider="p",
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))


def _claude_twice(first: Upstream, second: Upstream, *, one_account: bool = True) -> tuple[RoutingService, FakeClock]:
    """anthropic and anthropic-cheap as app/main.py registers them: both serve every claude-* name."""
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("anthropic", first, "", default_model=SONNET, model_patterns=("claude-*",))
    registry.register("anthropic-cheap", second, "", default_model=HAIKU, model_patterns=("claude-*",),
                      shares_account_of="anthropic" if one_account else "")
    service = RoutingService(registry)
    clock = FakeClock()
    service._failover_chain._retry_after._clock = clock
    return service, clock


async def _ask(service: RoutingService, model: str = SONNET, tenant: str = "a") -> tuple[int, list[str], str | None]:
    """The status a caller gets, what routing did at each provider, and the Retry-After."""
    request = InferRouteRequest(model=model, messages=[{"role": "user", "content": "hi"}])
    with collect_attempts() as attempts:
        try:
            await service.route(request, {TENANT_HEADER: tenant})
            return 200, [a["outcome"] for a in attempts], None
        except Exception as failure:
            error = from_routing_failure(failure)
            assert error.billed == "no"
            return error.status, [a["outcome"] for a in attempts], error.headers.get("Retry-After")


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status, outcome", [(_limited(), 429, "rate_limited"),
                                                    (_overloaded(), 503, "overloaded")])
async def test_the_same_key_is_not_asked_again_by_another_entry_nor_by_the_next_requests(error, status, outcome):
    first, second = Upstream(error), Upstream()
    service, clock = _claude_twice(first, second)
    assert await _ask(service) == (status, [outcome, "retry_after"], "60")
    clock.advance(10)
    for _ in range(3):
        assert await _ask(service) == (status, ["retry_after", "retry_after"], "50")
    assert (first.asked, second.asked) == ([SONNET], [])
    assert (await _ask(service, HAIKU))[0] == 200  # another model has a limit of its own
    first.error = None
    clock.advance(50)
    assert (await _ask(service))[0] == 200


@pytest.mark.asyncio
async def test_a_429_that_gives_no_wait_skips_the_accounts_other_entry_for_this_request_only():
    first, second = Upstream(_limited(None)), Upstream()
    service, _ = _claude_twice(first, second)
    for _ in range(2):
        status, outcomes, _ = await _ask(service)
        assert (status, outcomes) == (429, ["rate_limited", "retry_after"])
    assert (first.asked, second.asked) == ([SONNET] * 2, [])


@pytest.mark.asyncio
async def test_an_entry_with_an_account_of_its_own_still_takes_over():
    first, second = Upstream(_limited()), Upstream()
    service, _ = _claude_twice(first, second, one_account=False)
    assert await _ask(service) == (200, ["rate_limited", "success"], None)
    assert await _ask(service) == (200, ["retry_after", "success"], None)
    assert len(first.asked) == 1


@pytest.mark.asyncio
async def test_a_providers_other_failures_ask_for_no_wait():
    first, second = Upstream(ProviderError.from_status("p", 500, "boom", retry_after_s=60)), Upstream()
    service, _ = _claude_twice(first, second)
    for _ in range(2):
        assert await _ask(service) == (200, ["provider_error", "success"], None)


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status, outcome", [(_limited(), 429, "rate_limited"),
                                                    (_overloaded(), 503, "overloaded")])
async def test_one_tenants_wait_holds_back_the_others_only_once_a_second_tenant_is_told_too(error, status, outcome):
    """A 429 for one tenant's oversized prompt refused the model to every tenant for up to a minute."""
    first = Upstream(error)
    service, clock = _claude_twice(first, Upstream())
    assert (await _ask(service, tenant="a"))[1] == [outcome, "retry_after"]
    first.error = None
    assert (await _ask(service, tenant="b"))[0] == 200
    assert (await _ask(service, tenant="a"))[1] == ["retry_after", "retry_after"]  # its own wait stands
    first.error = error
    clock.advance(10)
    assert (await _ask(service, tenant="b"))[1] == [outcome, "retry_after"]
    asked = len(first.asked)
    assert await _ask(service, tenant="c") == (status, ["retry_after", "retry_after"], "50")
    assert len(first.asked) == asked


def test_everyone_waits_for_as_long_as_two_tenants_were_told_to():
    book = RetryAfterBook(60, clock=FakeClock())
    book.note("a", "m", _limited(3600), "oversized")
    book.note("a", "m", _limited(5), "b")
    assert [book.seconds_left("a", "m", tenant) for tenant in ("oversized", "b", "c", None)] == [60, 5, 5, 5]
    book.note("a", "m", _limited(20), "c")
    assert [book.seconds_left("a", "m", tenant) for tenant in ("oversized", "b", "d")] == [60, 20, 20]
    assert book.seconds_left("a", "another", "oversized") == 0


def test_a_wait_given_to_a_call_of_no_tenant_is_everyones():
    book = RetryAfterBook(60, clock=FakeClock())
    book.note("a", "m", _limited(30))
    assert book.seconds_left("a", "m", "b") == 30


def test_the_tenants_kept_apart_are_bounded_and_the_wait_they_share_stands():
    book = RetryAfterBook(60, clock=FakeClock())
    book.note("a", "m", _limited(1), "soon")
    for n in range(MAX_TENANTS_PER_MODEL):
        book.note("a", "m", _limited(30), f"t{n}")
    assert len(book._waits["a", "m"]) == MAX_TENANTS_PER_MODEL and "soon" not in book._waits["a", "m"]
    assert book.seconds_left("a", "m", "soon") == 30


def test_a_long_wait_is_capped_and_a_shorter_one_does_not_cut_it():
    clock = FakeClock()
    book = RetryAfterBook(60, clock=clock)
    book.note("a", "m", _limited(86_400))
    book.note("a", "m", _limited(5))
    assert book.refusal("a", "a", "m").retry_after_s == 60
    clock.advance(59)
    book.note("a", "m", _overloaded(5))  # asked again later: this one ends later
    refusal = book.refusal("a", "a", "m")
    assert (refusal.status, refusal.code, refusal.retry_after_s) == (503, "provider_overloaded", 5)
    clock.advance(5)
    assert book.refusal("a", "a", "m") is None and book._waits == {}


def test_the_waits_kept_are_bounded_and_the_first_to_end_goes():
    book = RetryAfterBook(60, clock=FakeClock())
    book.note("a", "soon", _limited(1))
    for n in range(MAX_MODELS):
        book.note("a", f"claude-made-up-{n}", _limited(30))
    assert len(book._waits) == MAX_MODELS
    assert book.refusal("a", "a", "soon") is None and book.refusal("a", "a", "claude-made-up-0") is not None


def test_the_model_dropped_past_the_bound_is_the_one_whose_last_wait_ends_first():
    book = RetryAfterBook(60, clock=FakeClock())
    book.note("a", "m", _limited(1), "short")
    book.note("a", "m", _limited(50), "long")
    for n in range(MAX_MODELS):
        book.note("a", f"claude-made-up-{n}", _limited(30))
    assert len(book._waits) == MAX_MODELS and book.seconds_left("a", "m", "long") == 50


def test_the_gateway_registers_its_two_claude_entries_on_one_account(monkeypatch, caplog):
    from fastapi.testclient import TestClient

    from app.core.config import settings
    from app.main import app

    for name in ("openai_api_key", "groq_api_key"):
        monkeypatch.setattr(settings, name, "")
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-test")
    monkeypatch.setattr(settings, "anthropic_cheap_model", HAIKU)
    monkeypatch.setattr(settings, "health_check_interval_s", 3600.0)
    monkeypatch.setattr(settings, "upstream_read_timeouts", "anthropic/claude-opus-*=600")
    with TestClient(app):
        providers = {p.provider_id: p for p in app.state.registry.get_all()}
    assert {name: p.account for name, p in providers.items()} == {
        "anthropic": "anthropic", "anthropic-cheap": "anthropic", "vllm": "vllm"}
    assert not any(providers[name].limit_counts_cache_reads for name in ("anthropic", "anthropic-cheap"))
    unlimited = [r.getMessage() for r in caplog.records if "No rate limit is set" in r.getMessage()]
    assert len(unlimited) == 1 and "the anthropic account" in unlimited[0]  # hosted; vLLM is the operator's own
    [past] = [r.getMessage() for r in caplog.records if "is not below the request deadline" in r.getMessage()]
    assert "anthropic/claude-opus-*" in past
