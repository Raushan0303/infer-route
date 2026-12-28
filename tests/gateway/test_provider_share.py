"""A provider that hangs keeps its share of the gateway's places, not all of them (ROUTE-B1).

No breaker opens before the first read timeout, 120 s. Until then calls to a
provider that took them and never answered filled the gateway, and tenants of
a healthy provider got 503 gateway_overloaded.
"""
import asyncio

import pytest
from prometheus_client import REGISTRY

from app.core.config import settings
from tests.gateway.app_harness import SONNET, FakeAdapter, reply, until

GPT = ("gpt-4.1", ("gpt-*",))
PLACES = 40


class Hangs(FakeAdapter):
    """Takes calls and answers none until `answer` is set."""

    def __init__(self):
        super().__init__(reply())
        self.answer = asyncio.Event()
        self.calls = 0

    async def complete(self, request, extra_headers=None):
        self.calls += 1
        await self.answer.wait()
        return await super().complete(request, extra_headers)

    async def stream(self, request, extra_headers=None):
        self.calls += 1
        await self.answer.wait()
        async for event in super().stream(request, extra_headers):
            yield event


@pytest.fixture
def places(monkeypatch):
    monkeypatch.setattr(settings, "gateway_max_in_flight", PLACES)
    monkeypatch.setattr(settings, "tenant_in_flight_share", 0.25)


def _refusals_counted() -> float:
    return REGISTRY.get_sample_value("inferroute_gateway_overloaded_total", {"cause": "provider_share"}) or 0.0


async def _busy(harness, hangs: Hangs, calls: int, *, model: str = SONNET[0], **options) -> list[asyncio.Task]:
    """`calls` calls of tenants with ten each, once each is with the provider or refused."""
    keys = [await harness.issue(f"{model}-{i}") for i in range(-(-calls // 10))]
    before = hangs.calls
    tasks = [asyncio.create_task(harness.chat(keys[i // 10], model=model, **options)) for i in range(calls)]
    await until(lambda: hangs.calls - before + sum(task.done() for task in tasks) == calls)
    return tasks


def _refused(tasks: list[asyncio.Task]) -> list[tuple]:
    answers = [task.result() for task in tasks if task.done()]
    return [(r.status_code, r.json()["error"]["code"], r.headers["Retry-After"]) for r in answers]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_the_tenants_of_a_healthy_provider_are_served_while_another_provider_hangs(harness, places, stream):
    harness.keys_mode()
    hangs, healthy = Hangs(), FakeAdapter(reply())
    harness.providers(anthropic=(*SONNET, hangs), openai=(*GPT, healthy))
    before = _refusals_counted()
    busy = await _busy(harness, hangs, 36, stream=stream)
    assert hangs.calls == PLACES * 3 // 4
    assert _refused(busy) == [(503, "gateway_overloaded", "1")] * 6 and _refusals_counted() - before == 6  # and at once
    quiet = await harness.issue("quiet")
    answers = await asyncio.gather(*(harness.chat(quiet, model=GPT[0]) for _ in range(8)))
    assert [r.status_code for r in answers] == [200] * 8
    hangs.answer.set()
    assert [r.status_code for r in await asyncio.gather(*busy)].count(200) == PLACES * 3 // 4
    assert (await harness.chat(quiet, model=SONNET[0])).status_code == 200  # the places came back


@pytest.mark.asyncio
async def test_a_call_that_another_provider_can_take_goes_there_when_the_first_has_its_share(harness, places):
    harness.keys_mode()
    hangs, healthy = Hangs(), FakeAdapter(reply())
    shared = ("shared-model", ("shared-*",))
    service = harness.providers(anthropic=(*SONNET, hangs), openai=(*shared, healthy))
    service._registry.get_all()[0].model_patterns = ("claude-*", "shared-*")
    busy = await _busy(harness, hangs, PLACES * 3 // 4)
    key = await harness.issue("quiet")
    answers = [await harness.chat(key, model="shared-model") for _ in range(4)]  # round robin asks each first
    assert [r.status_code for r in answers] == [200] * 4 and hangs.calls == PLACES * 3 // 4
    hangs.answer.set()
    await asyncio.gather(*busy)


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["none", "one that is down", "one on the same account"])
async def test_a_provider_no_other_can_stand_beside_has_every_place(harness, places, other):
    harness.keys_mode()
    hangs = Hangs()
    service = harness.providers(anthropic=(*SONNET, hangs), **({} if other == "none" else
                                                              {"vllm": ("default", ("llama*",), FakeAdapter())}))
    if other == "one that is down":  # vLLM is registered whether or not anybody runs one
        service._registry.mark_unhealthy("vllm")
    elif other == "one on the same account":
        service._registry.get_all()[1].shares_account_of = "anthropic"
    busy = await _busy(harness, hangs, 38)
    assert hangs.calls == 38 and _refused(busy) == []
    hangs.answer.set()
    assert {r.status_code for r in await asyncio.gather(*busy)} == {200}


@pytest.mark.asyncio
async def test_two_entries_on_one_account_have_one_share_and_the_operators_number_is_kept(harness, places, monkeypatch):
    harness.keys_mode()
    hangs, healthy = Hangs(), FakeAdapter(reply())
    providers = dict(anthropic=(*SONNET, hangs), haiku=("other-model", ("other-*",), hangs), openai=(*GPT, healthy))
    service = harness.providers(**providers)
    service._registry.get_all()[1].shares_account_of = "anthropic"
    busy = await _busy(harness, hangs, 20) + await _busy(harness, hangs, 16, model="other-model")
    assert hangs.calls == PLACES * 3 // 4 and len(_refused(busy)) == 6
    hangs.answer.set()
    await asyncio.gather(*busy)

    monkeypatch.setattr(settings, "upstream_max_connections", "anthropic=38")
    hangs = Hangs()
    harness.providers(anthropic=(*SONNET, hangs), openai=(*GPT, healthy))
    busy = await _busy(harness, hangs, 36)
    assert hangs.calls == 36
    hangs.answer.set()
    await asyncio.gather(*busy)
