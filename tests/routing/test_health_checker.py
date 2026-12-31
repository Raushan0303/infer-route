import asyncio
from unittest.mock import AsyncMock

import pytest
from prometheus_client import REGISTRY

from app.adapters.base import UNSURE
from app.routing.health_checker import HealthChecker
from app.routing.provider_registry import ProviderRegistry, routable


@pytest.mark.asyncio
async def test_unhealthy_provider_removed_from_rotation():
    mock_adapter_1 = AsyncMock()
    mock_adapter_1.health_check.return_value = True

    mock_adapter_2 = AsyncMock()
    mock_adapter_2.health_check.return_value = False

    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("provider_a", mock_adapter_1, "http://a", weight=1.0)
    registry.register("provider_b", mock_adapter_2, "http://b", weight=1.0)

    for provider in registry.get_all():
        healthy = await provider.adapter.health_check()
        if healthy:
            registry.mark_healthy(provider.provider_id)
        else:
            registry.mark_unhealthy(provider.provider_id)

    statuses = {p.provider_id: p.status for p in registry.get_all()}
    assert statuses["provider_b"] == "UNHEALTHY"
    assert statuses["provider_a"] == "HEALTHY"

    selected = await registry.select()
    assert selected.provider_id == "provider_a"


@pytest.mark.asyncio
async def test_recovered_provider_re_added_to_rotation():
    mock_adapter = AsyncMock()

    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("provider_a", mock_adapter, "http://a", weight=1.0)

    registry.mark_unhealthy("provider_a")
    assert await registry.select() is None

    mock_adapter.health_check.return_value = True
    registry.mark_healthy("provider_a")
    selected = await registry.select()
    assert selected is not None
    assert selected.provider_id == "provider_a"


# -- HealthChecker: N failed probes in a row, not one ---------------------------

HANG = "hang"


class ScriptedProbe:
    """An adapter whose health_check gives the scripted answers in turn, the last one repeating.

    An answer may be a value to return, an exception to raise, or HANG.
    """

    def __init__(self, *answers):
        self.answers = list(answers)

    async def health_check(self):
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if answer == HANG:
            await asyncio.Event().wait()
        if isinstance(answer, Exception):
            raise answer
        return answer


def checked(*providers, threshold=3, timeout_s=1.0):
    registry = ProviderRegistry(strategy_name="round_robin")
    for provider_id, adapter in providers:
        registry.register(provider_id, adapter, base_url="")
    return registry, HealthChecker(registry, failure_threshold=threshold, timeout_s=timeout_s)


def status_of(registry, provider_id):
    return next(p.status for p in registry.get_all() if p.provider_id == provider_id)


def healthy_gauge(provider_id):
    return REGISTRY.get_sample_value("inferroute_provider_healthy", {"provider": provider_id})


@pytest.mark.asyncio
async def test_one_failed_probe_leaves_the_provider_in_routing():
    registry, checker = checked(("hc_one", ScriptedProbe(True, False)))
    await checker.check_once()  # seen working first: a provider never seen working leaves on one failure
    await checker.check_once()
    assert status_of(registry, "hc_one") == "HEALTHY"
    assert checker.consecutive_failures("hc_one") == 1
    assert (await registry.select()).provider_id == "hc_one"


@pytest.mark.asyncio
async def test_the_provider_leaves_routing_after_n_failed_probes_in_a_row():
    registry, checker = checked(("hc_down", ScriptedProbe(True, False)), threshold=3)
    await checker.check_once()  # seen working first
    for _ in range(2):
        await checker.check_once()
    assert status_of(registry, "hc_down") == "HEALTHY"
    await checker.check_once()
    assert status_of(registry, "hc_down") == "UNHEALTHY"
    assert healthy_gauge("hc_down") == 0
    assert await registry.select() is None


@pytest.mark.asyncio
async def test_one_good_probe_brings_it_back_and_starts_the_count_again():
    registry, checker = checked(("hc_back", ScriptedProbe(False, False, False, True, False, False)), threshold=3)
    for _ in range(3):
        await checker.check_once()
    assert status_of(registry, "hc_back") == "UNHEALTHY"
    await checker.check_once()
    assert status_of(registry, "hc_back") == "HEALTHY"
    assert checker.consecutive_failures("hc_back") == 0
    assert healthy_gauge("hc_back") == 1
    for _ in range(2):  # two more failures: the old three do not count
        await checker.check_once()
    assert status_of(registry, "hc_back") == "HEALTHY"


@pytest.mark.asyncio
async def test_failures_with_successes_between_them_never_add_up():
    registry, checker = checked(("hc_flaky", ScriptedProbe(False, False, True, False, False, True, False, False)),
                                threshold=3)
    for _ in range(8):
        await checker.check_once()
    assert status_of(registry, "hc_flaky") == "HEALTHY"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [RuntimeError("connection reset"), 0, "yes"])
async def test_an_error_or_an_answer_other_than_true_is_a_failed_probe(answer):
    registry, checker = checked(("hc_bad", ScriptedProbe(answer)), threshold=1)
    await checker.check_once()
    assert status_of(registry, "hc_bad") == "UNHEALTHY"


@pytest.mark.asyncio
async def test_a_probe_with_no_result_leaves_the_provider_as_it_was():
    """None: the probe never got to ask (no connection came free). It proves nothing, either way (WIRE-R4)."""
    registry, checker = checked(("hc_none", ScriptedProbe(True, False, None, None, None, False, None, False, None)),
                                threshold=3)
    seen = []
    for _ in range(9):
        await checker.check_once()
        seen.append((status_of(registry, "hc_none"), checker.consecutive_failures("hc_none")))
    healthy, down = "HEALTHY", "UNHEALTHY"
    assert seen == [(healthy, 0), (healthy, 1), (healthy, 1), (healthy, 1), (healthy, 1), (healthy, 2),
                    (healthy, 2), (down, 3), (down, 3)]


@pytest.mark.asyncio
async def test_a_hanging_probe_fails_on_its_timeout_and_holds_up_no_other_provider():
    registry, checker = checked(("hc_hang", ScriptedProbe(HANG)), ("hc_fine", ScriptedProbe(True)),
                                threshold=1, timeout_s=0.05)
    await asyncio.wait_for(checker.check_once(), 5)
    assert status_of(registry, "hc_hang") == "UNHEALTHY"
    assert status_of(registry, "hc_fine") == "HEALTHY"


@pytest.mark.asyncio
async def test_probes_run_at_the_same_time():
    # Each probe succeeds only once the other has started: one after another,
    # the first would wait for a probe that never starts, and time out.
    started = {"hc_a": asyncio.Event(), "hc_b": asyncio.Event()}

    class Rendezvous:
        def __init__(self, me, other):
            self.me, self.other = me, other

        async def health_check(self):
            started[self.me].set()
            await started[self.other].wait()
            return True

    registry, checker = checked(("hc_a", Rendezvous("hc_a", "hc_b")), ("hc_b", Rendezvous("hc_b", "hc_a")),
                                threshold=1, timeout_s=2.0)
    await checker.check_once()
    assert status_of(registry, "hc_a") == status_of(registry, "hc_b") == "HEALTHY"


@pytest.mark.asyncio
async def test_a_round_that_raises_does_not_end_health_checking():
    registry, checker = checked(("hc_loop", ScriptedProbe(True)))
    checker._interval = 0
    rounds = []
    second_round = asyncio.Event()

    async def round_with_a_bug():
        rounds.append(len(rounds))
        if len(rounds) == 1:
            raise RuntimeError("a bug in the first round")
        second_round.set()

    checker.check_once = round_with_a_bug
    await checker.start()
    try:
        await asyncio.wait_for(second_round.wait(), 5)
    finally:
        await checker.stop()
    assert len(rounds) >= 2


def test_a_threshold_below_one_is_refused():
    with pytest.raises(ValueError):
        HealthChecker(ProviderRegistry(strategy_name="round_robin"), failure_threshold=0)


# -- Before the first probe (RR-12) ---------------------------------------------


@pytest.mark.asyncio
async def test_start_returns_with_every_provider_probed():
    registry, checker = checked(("hc_never_up", ScriptedProbe(False)), ("hc_up", ScriptedProbe(True)), threshold=3)
    checker._interval = 3600  # only the round start() runs
    await checker.start()
    try:
        assert status_of(registry, "hc_never_up") == "UNHEALTHY"
        assert status_of(registry, "hc_up") == "HEALTHY"
        assert [p.provider_id for p in routable(registry.get_all())] == ["hc_up"]
    finally:
        await checker.stop()


@pytest.mark.asyncio
async def test_a_provider_never_seen_working_leaves_routing_on_its_first_failed_probe():
    registry, checker = checked(("hc_first", ScriptedProbe(False, True)), threshold=3)
    await checker.check_once()
    assert status_of(registry, "hc_first") == "UNHEALTHY"
    assert healthy_gauge("hc_first") == 0
    await checker.check_once()  # and comes in on its first passing one
    assert status_of(registry, "hc_first") == "HEALTHY"


# -- What a failing probe does not show (ROUTE-N1) ------------------------------


@pytest.mark.asyncio
async def test_a_provider_that_serves_calls_stays_in_routing_while_its_probe_fails():
    registry, checker = checked(("hc_serves", ScriptedProbe(True, False)), threshold=3)
    await checker.check_once()
    for _ in range(5):
        registry.note_served("hc_serves", default_model=True)
        await checker.check_once()
    assert status_of(registry, "hc_serves") == "HEALTHY"
    assert healthy_gauge("hc_serves") == 1


@pytest.mark.asyncio
async def test_a_call_served_before_the_last_round_no_longer_speaks_for_the_provider():
    """It did for a minute: a provider that hung after one good call kept its place 80 s, where it was 30."""
    registry, checker = checked(("hc_quiet", ScriptedProbe(True, False)), threshold=3)
    await checker.check_once()
    registry.note_served("hc_quiet", default_model=True)
    seen = []
    for _ in range(4):
        await checker.check_once()
        seen.append((status_of(registry, "hc_quiet"), checker.consecutive_failures("hc_quiet")))
    assert seen == [("HEALTHY", 0), ("HEALTHY", 1), ("HEALTHY", 2), ("UNHEALTHY", 3)]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, asked", [(UNSURE, ["hc_last"]), (False, []), (HANG, []), (RuntimeError("refused"), [])])
async def test_an_unhealthy_provider_is_a_last_resort_only_when_its_probe_was_answered(answer, asked):
    registry, checker = checked(("hc_last", ScriptedProbe(answer)), timeout_s=0.05)
    await checker.check_once()
    assert status_of(registry, "hc_last") == "UNHEALTHY"
    assert [p.provider_id for p in routable(registry.get_all())] == asked


@pytest.mark.asyncio
async def test_a_call_served_brings_a_provider_back_though_its_probe_still_fails():
    registry, checker = checked(("hc_proved", ScriptedProbe(False)))
    await checker.check_once()
    assert status_of(registry, "hc_proved") == "UNHEALTHY"
    registry.note_served("hc_proved", default_model=True)
    await checker.check_once()
    assert status_of(registry, "hc_proved") == "HEALTHY"
