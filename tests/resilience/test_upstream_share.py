"""Each tenant's share of a provider account's rate limit (X-UPSTREAM-RATELIMIT)."""
import pytest

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StreamEnd, StreamStart
from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.resilience.failover import ProvidersExhausted
from app.resilience.upstream_share import (
    WEIGHT_HEADER,
    AccountPlace,
    AccountShare,
    Place,
    ShareRefusal,
    UpstreamShare,
    account_shares,
    parse_upstream_limits,
    plan_weight,
    warn_of_unshared_accounts,
)
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import TENANT_HEADER, RoutingService


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _let_through(share: UpstreamShare, tenant: str, calls: int, weight: float = 1.0) -> int:
    return sum(isinstance(share.take(tenant, weight), Place) for _ in range(calls))


def test_a_lone_tenant_has_the_whole_pool_and_a_newcomer_is_still_served():
    share = UpstreamShare(10, clock=Clock())
    assert _let_through(share, "a", 20) == 8  # the pool: four fifths of the account
    assert isinstance(share.take("b", 1.0), Place)  # the fifth kept for a tenant that has not called


def test_a_tenant_over_its_share_may_not_take_an_active_tenants_unused_one():
    share = UpstreamShare(10, clock=Clock())
    assert isinstance(share.take("b", 1.0), Place)
    assert _let_through(share, "a", 20) == 4  # its half of the pool of 8
    assert _let_through(share, "b", 20) == 3  # the rest of its own half
    assert isinstance(share.take("c", 1.0), Place)  # the fifth kept back still serves a newcomer


def test_shares_follow_the_plans_weights():
    share = UpstreamShare(100, clock=Clock())
    assert isinstance(share.take("big", 3.0), Place)
    assert isinstance(share.take("small", 1.0), Place)
    assert _let_through(share, "small", 100) == 19  # a quarter of the pool of 80, one already used
    assert _let_through(share, "big", 100, weight=3.0) == 59  # three quarters, one already used


def test_the_account_is_never_asked_for_more_than_its_limit():
    share = UpstreamShare(10, clock=Clock())
    let = sum(_let_through(share, tenant, 5) for tenant in "abcdefgh")
    assert let == 10


def test_a_refusal_says_when_room_frees_and_the_window_slides():
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    assert _let_through(share, "a", 4) == 4
    clock.now += 20
    wait = share.take("a", 1.0)
    assert wait == 40  # its first call leaves the window 60 s after it went out
    clock.now += 40
    assert isinstance(share.take("a", 1.0), Place)


def test_a_refusal_just_before_room_frees_waits_one_second():
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    assert _let_through(share, "a", 4) == 4
    clock.now += 59.5
    assert share.take("a", 1.0) == 1


def test_a_call_that_leaves_the_window_frees_its_place_while_later_ones_keep_theirs():
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    assert _let_through(share, "a", 2) == 2
    clock.now += 30
    assert _let_through(share, "a", 5) == 2
    clock.now += 30
    assert _let_through(share, "a", 5) == 2  # the first two are a minute old


def test_a_call_given_back_frees_its_place_at_once():
    """A call that never reached the provider (a full pool, no connection) used none of the account."""
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    places = [share.take("a", 1.0) for _ in range(4)]
    clock.now += 1
    assert not isinstance(share.take("a", 1.0), Place)
    share.give_back(places[2])
    assert isinstance(share.take("a", 1.0), Place)
    assert not isinstance(share.take("a", 1.0), Place)


def test_giving_back_a_place_that_left_the_window_changes_nothing():
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    old = share.take("a", 1.0)
    clock.now += 61
    assert _let_through(share, "a", 4) == 4
    share.give_back(old)
    assert _let_through(share, "a", 1) == 0  # still four of its share's four in the window


def test_plan_weight_and_the_setting():
    assert plan_weight(Limits(requests_per_minute=60), 600) == 60
    assert plan_weight(Limits(), 600) == 600
    assert parse_upstream_limits(" anthropic=4000, openai=50 ,") == {"anthropic": 4000, "openai": 50}
    assert parse_upstream_limits("openai=1") == {"openai": 1}
    for bad in ("anthropic", "anthropic=0", "=5", "anthropic=lots", "anthropic=\u00b2"):
        with pytest.raises(ValueError, match="number_a_minute"):
            parse_upstream_limits(bad)


# -- input tokens (WIRE-R7) --------------------------------------------------------


def _waits(share: UpstreamShare, tenant: str, amount: float) -> float:
    refused = share.take(tenant, 1.0, amount)
    assert isinstance(refused, float)
    return refused


def test_one_tenants_large_calls_stay_inside_its_share_of_the_tokens():
    share = UpstreamShare(1_000, clock=Clock())
    assert isinstance(share.take("b", 1.0, 10), Place)
    assert isinstance(share.take("a", 1.0, 300), Place)
    assert isinstance(share.take("a", 1.0, 100), Place)  # 400: its half of the pool of 800
    assert _waits(share, "a", 50) == 60  # b's unused share is held for it
    assert isinstance(share.take("b", 1.0, 390), Place)


def test_a_call_larger_than_the_pool_waits_for_a_nearly_idle_account_and_not_for_ever():
    clock = Clock()
    share = UpstreamShare(1_000, clock=clock)
    assert isinstance(share.take("b", 1.0, 250), Place)
    clock.now += 10
    assert _waits(share, "a", 5_000) == 50  # b's call leaves the window then
    clock.now += 50
    place = share.take("a", 1.0, 5_000)
    assert isinstance(place, Place) and place.call.amount == 800


def test_the_smallest_limit_lets_one_call_a_minute_through_whatever_its_size():
    clock = Clock()
    share = UpstreamShare(1, clock=clock)
    assert isinstance(share.take("a", 1.0, 5_000), Place)
    assert _waits(share, "a", 5_000) == 60
    clock.now += 60
    assert isinstance(share.take("a", 1.0, 5_000), Place)
    with pytest.raises(ValueError, match="at least 1"):
        UpstreamShare(0)


def test_what_the_provider_counted_replaces_the_bound_the_call_was_let_through_at():
    clock = Clock()
    share = UpstreamShare(1_000, clock=clock)
    place = share.take("a", 1.0, 800)  # a token per byte
    assert _waits(share, "a", 100) == 60
    share.settle(place, 200)
    assert isinstance(share.take("a", 1.0, 600), Place)
    clock.now += 61
    share.settle(place, 900)  # long gone from the window
    assert isinstance(share.take("a", 1.0, 800), Place)


def test_a_refusal_waits_until_enough_has_left_the_window():
    clock = Clock()
    share = UpstreamShare(1_000, clock=clock)
    for _ in range(4):
        assert isinstance(share.take("a", 1.0, 200), Place)
        clock.now += 10
    assert _waits(share, "a", 100) == 20  # the oldest frees enough
    assert _waits(share, "a", 400) == 30  # two free exactly what it needs
    assert _waits(share, "a", 500) == 40  # three must go


def test_a_call_needs_a_place_in_both_limits_and_a_refusal_keeps_neither():
    account = AccountShare(5, 1_000, clock=Clock())
    first = account.take("a", 1.0, lambda: 700)
    assert isinstance(first, AccountPlace)
    for _ in range(6):  # each refused for the tokens: its place among the requests goes back
        refused = account.take("a", 1.0, lambda: 700)
        assert isinstance(refused, ShareRefusal) and refused.limit == "input tokens a minute"
    account.settle(first, 10)
    for _ in range(3):
        assert isinstance(account.take("a", 1.0, lambda: 10), AccountPlace)
    refused = account.take("a", 1.0, lambda: 10)
    assert isinstance(refused, ShareRefusal) and refused.limit == "requests a minute"
    account.give_back(first)
    assert isinstance(account.take("a", 1.0, lambda: 10), AccountPlace)


def test_the_prompt_is_measured_only_where_tokens_are_limited():
    def never() -> int:
        raise AssertionError("the prompt was measured")

    assert isinstance(AccountShare(5).take("a", 1.0, never), AccountPlace)


def test_the_accounts_come_from_both_settings():
    shares = account_shares("anthropic=5", "anthropic=1000,openai=9")
    assert set(shares) == {"anthropic", "openai"}
    with pytest.raises(ValueError, match="INFERROUTE_UPSTREAM_INPUT_TOKENS_PER_MINUTE"):
        account_shares("", "openai")


def test_startup_names_the_hosted_accounts_without_a_limit_and_the_limits_without_a_provider(caplog):
    with caplog.at_level("WARNING", logger="inferroute"):
        warn_of_unshared_accounts(["anthropic", "antropic"], hosted={"anthropic", "openai"},
                                  known={"anthropic", "anthropic-cheap", "openai", "vllm"})
    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 2
    assert "openai" in lines[0] and "INFERROUTE_UPSTREAM_INPUT_TOKENS_PER_MINUTE" in lines[0]
    assert "'antropic'" in lines[1]


class Counts:
    """An adapter whose replies say what the provider counted."""

    def __init__(self, usage: InferRouteUsage, error: Exception | None = None):
        self.reply = InferRouteResponse(content="ok", model="m", provider="p", usage=usage)
        self.error = error

    async def complete(self, request, extra_headers=None):
        if self.error is not None:
            raise self.error
        return self.reply

    async def stream(self, request, extra_headers=None):
        yield StreamStart("s", "m")
        yield StreamEnd(self.reply)


def _service(monkeypatch, adapter, limit: int = 10_000, **options) -> RoutingService:
    monkeypatch.setattr(settings, "upstream_input_tokens_per_minute", f"p={limit}")
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("p", adapter, "", default_model="m", **options)
    registry.register("p-cheap", adapter, "", default_model="n", shares_account_of="p", **options)
    return RoutingService(registry)


def _asking(model: str, length: int) -> InferRouteRequest:
    return InferRouteRequest(model=model, messages=[{"role": "user", "content": "x" * length}])


def _tokens_used(service: RoutingService) -> float:
    return service._upstream_shares["p"]._tokens._used()


@pytest.mark.asyncio
@pytest.mark.parametrize("counts_cache_reads, cached, counted", [(True, 800, 900), (False, 800, 100), (False, 900, 0)])
async def test_a_reply_counts_at_the_providers_own_count(monkeypatch, counts_cache_reads, cached, counted):
    usage = InferRouteUsage(input_tokens=900, output_tokens=5, cache_read_tokens=cached)
    # Room to spare: this is about what a call counts at, whatever allowance the budget hold adds to its prompt.
    service = _service(monkeypatch, Counts(usage), limit=100_000, limit_counts_cache_reads=counts_cache_reads)
    await service.route(_asking("m", 6_000), {TENANT_HEADER: "a"})
    assert _tokens_used(service) == counted
    await service.route(_asking("n", 6_000), {TENANT_HEADER: "a"})  # the account's other entry: the same limit
    assert _tokens_used(service) == 2 * counted

    opened = await service.open_stream(_asking("m", 6_000), {TENANT_HEADER: "a"})
    assert _tokens_used(service) > 6_000  # while it runs, at the budget hold's size
    async for _ in opened:
        pass
    await opened.aclose()
    assert _tokens_used(service) == 3 * counted


@pytest.mark.asyncio
async def test_a_call_that_names_no_weight_counts_as_the_lightest_plan(monkeypatch):
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "p=10")
    service = _service(monkeypatch, Counts(InferRouteUsage(input_tokens=1, output_tokens=1)))
    await service.route(_asking("m", 1), {TENANT_HEADER: "names none"})
    served = 0
    with pytest.raises(ProvidersExhausted):
        while True:
            await service.route(_asking("m", 1), {TENANT_HEADER: "names one", WEIGHT_HEADER: "1"})
            served += 1
    assert served == 4  # half of the pool of 8


def test_the_router_warns_of_hosted_accounts_only(monkeypatch, caplog):
    """A server of one's own (a flat price) has no account whose limit the tenants could use up."""
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("p", None, "", default_model="m")
    registry.register("vllm", None, "", default_model="n", flat_price=True)
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "elsewhere=5")
    with caplog.at_level("WARNING", logger="inferroute"):
        RoutingService(registry).warn_of_unshared_accounts()
    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 2 and "for the p account" in lines[0] and "'elsewhere'" in lines[1]


@pytest.mark.asyncio
async def test_a_reply_that_reports_no_input_keeps_the_calls_bound(monkeypatch):
    """Counted as zero, every call to a server that leaves usage out was free, and the limit limited nothing."""
    service = _service(monkeypatch, Counts(InferRouteUsage(input_tokens=0, output_tokens=0)))
    await service.route(_asking("m", 3_000), {TENANT_HEADER: "a"})
    assert (bound := _tokens_used(service)) > 3_000
    opened = await service.open_stream(_asking("m", 3_000), {TENANT_HEADER: "a"})
    async for _ in opened:
        pass
    await opened.aclose()
    assert _tokens_used(service) == 2 * bound


@pytest.mark.asyncio
async def test_a_stream_that_counts_its_input_as_it_starts_frees_the_rest_at_once(monkeypatch):
    class CountsFirst(Counts):
        async def stream(self, request, extra_headers=None):
            yield StreamStart("s", "m", usage=self.reply.usage)
            yield StreamEnd(self.reply.model_copy(update={"usage": InferRouteUsage(input_tokens=0, output_tokens=0)}))

    monkeypatch.setattr(settings, "upstream_output_tokens_per_minute", "p=10000")
    service = _service(monkeypatch, CountsFirst(InferRouteUsage(input_tokens=900, output_tokens=0)))
    asking = _asking("m", 6_000).model_copy(update={"max_completion_tokens": 100})
    opened = await service.open_stream(asking, {TENANT_HEADER: "a"})
    assert _tokens_used(service) == 900  # and not one event read yet
    assert service._upstream_shares["p"]._output._used() == 100  # its output is still to come: the most it may be
    async for _ in opened:
        pass
    await opened.aclose()
    assert _tokens_used(service) == 900  # an end that reports nothing does not undo the count


@pytest.mark.asyncio
async def test_a_tenants_large_prompts_are_held_back_and_a_call_never_sent_uses_nothing(monkeypatch):
    unanswered = ProviderError.no_answer("p", "timed out", model="m")
    service = _service(monkeypatch, Counts(InferRouteUsage(input_tokens=1, output_tokens=1), unanswered))
    with pytest.raises(ProviderError):
        await service.route(_asking("m", 6_000), {TENANT_HEADER: "a"})
    with pytest.raises(ProvidersExhausted) as refused:  # 6,000 of its pool of 8,000 may still be running
        await service.route(_asking("m", 6_000), {TENANT_HEADER: "a"})
    [held] = refused.value.held_back
    assert (held.status, held.code) == (429, "upstream_share_exhausted") and "input tokens a minute" in held.message

    service = _service(monkeypatch, Counts(InferRouteUsage(input_tokens=1, output_tokens=1),
                                           ProviderError.pool_full("p")))
    for _ in range(3):
        with pytest.raises(ProvidersExhausted) as refused:
            await service.route(_asking("m", 6_000), {TENANT_HEADER: "a"})
        assert refused.value.held_back[0].code == "gateway_overloaded"
    assert _tokens_used(service) == 0


# -- output tokens -----------------------------------------------------------------


def test_the_output_tokens_are_a_limit_of_their_own_and_a_refusal_keeps_no_place():
    account = account_shares("p=5", "p=1000", "p=500")["p"]
    first = account.take("a", 1.0, lambda: 10, lambda: 300)
    assert isinstance(first, AccountPlace)
    for _ in range(6):
        refused = account.take("a", 1.0, lambda: 10, lambda: 300)
        assert isinstance(refused, ShareRefusal) and refused.limit == "output tokens a minute"
    account.settle(first, 10)  # its input only: the answer still runs
    assert isinstance(account.take("a", 1.0, lambda: 10, lambda: 300), ShareRefusal)
    account.settle(first, output_tokens=20)
    assert isinstance(account.take("a", 1.0, lambda: 10, lambda: 300), AccountPlace)
    with pytest.raises(ValueError, match="INFERROUTE_UPSTREAM_OUTPUT_TOKENS_PER_MINUTE"):
        account_shares("", "", "openai")


@pytest.mark.asyncio
async def test_one_tenants_long_answers_leave_the_accounts_output_tokens_to_the_others(monkeypatch):
    monkeypatch.setattr(settings, "upstream_output_tokens_per_minute", "p=10000")
    service = _service(monkeypatch, Counts(InferRouteUsage(input_tokens=5, output_tokens=3_000)), limit=10_000_000)

    async def ask(tenant: str, cap: int = 3_500) -> str:
        request = _asking("m", 10).model_copy(update={"max_completion_tokens": cap})
        try:
            await service.route(request, {TENANT_HEADER: tenant})
        except ProvidersExhausted as refused:
            return refused.held_back[0].message
        return "ok"

    assert [await ask("a"), await ask("a")] == ["ok", "ok"]  # 6,000 of the 8,000 that tenants share, as counted
    assert "output tokens a minute" in await ask("a")
    assert await ask("b", cap=2_000) == "ok"

    share = service._upstream_shares["p"]._output
    before = share._used()
    opened = await service.open_stream(_asking("m", 10).model_copy(update={"max_completion_tokens": 100}),
                                       {TENANT_HEADER: "c"})
    assert share._used() == before + 100  # while it runs, the most it may write
    async for _ in opened:
        pass
    await opened.aclose()
    assert share._used() == before + 3_000
