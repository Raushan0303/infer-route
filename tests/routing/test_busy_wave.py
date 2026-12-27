"""One short "busy" answer from a replica stays one refusal (SK3-ROUTE-1).

A replica that answers "busy" comes last for a cooldown. While that held however full the others were, they
took its whole share, were pushed over their own limits one after another, and the refusals went round all
the replicas for as long as anybody watched: 32 in two minutes from a single 429, at 60% load.
"""
import asyncio
import random

import pytest

from app.adapters.errors import ProviderError
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.resilience.breakers import TENANT_HEADER
from app.routing.replicas import Replica, ReplicaPool, VLLMReplicaAdapter
from tests.virtual_time import run_in_virtual_time

LIMIT = 10  # calls a replica runs at once; one more is refused
RUN_S = 120


def _request(app: str) -> InferRouteRequest:
    return InferRouteRequest(model="auto", messages=[InferRouteMessage(role="system", content=app),
                                                     InferRouteMessage(role="user", content="q")])


class Server:
    """A replica that runs LIMIT calls of 1 to 3 s at once, and refuses the next, or one when told to."""

    def __init__(self, chance: random.Random, status: int, wait_s: float | None):
        self._chance, self._status, self._wait_s = chance, status, wait_s
        self.running = 0
        self.refuses_one = False

    async def complete(self, request, extra_headers=None):
        if self.running >= LIMIT or self.refuses_one:
            self.refuses_one = False
            raise ProviderError.from_status("vllm", self._status, "busy", retry_after_s=self._wait_s)
        self.running += 1
        try:
            await asyncio.sleep(self._chance.uniform(1, 3))
        finally:
            self.running -= 1
        return InferRouteResponse(id="r", model="m", content="ok", provider="vllm", latency_ms=1.0,
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))


async def _refusals(replicas: int, clients: int, status: int, wait_s: float | None) -> list[float]:
    """When calls were refused, in seconds from the start. One replica refuses one call at 10 s, with room for it.

    Each client asks again as soon as it is answered, and 1 s after a refusal.
    """
    chance = random.Random(1)
    servers = [Server(chance, status, wait_s) for _ in range(replicas)]
    time = asyncio.get_running_loop().time
    started = time()
    adapter = VLLMReplicaAdapter(ReplicaPool([Replica(f"r{i}", s) for i, s in enumerate(servers)], clock=time))
    refused: list[float] = []

    async def client(number: int) -> None:
        await asyncio.sleep(chance.uniform(0, 3))
        while time() - started < RUN_S:
            try:
                await adapter.complete(_request(f"app {number}"), {TENANT_HEADER: f"t{number}"})
            except ProviderError:
                refused.append(time() - started)
                await asyncio.sleep(1)

    async def one_refusal() -> None:
        await asyncio.sleep(10)
        servers[-1].refuses_one = True

    await asyncio.gather(one_refusal(), *(client(number) for number in range(clients)))
    return refused


@pytest.mark.parametrize("status, wait_s", [(429, None), (429, 1), (503, None), (503, 5)])
@pytest.mark.parametrize("replicas, clients", [(3, 18), (3, 21), (3, 24), (4, 28), (2, 12)])
def test_one_busy_answer_does_not_spread(replicas, clients, status, wait_s):
    refused = run_in_virtual_time(_refusals(replicas, clients, status, wait_s))
    assert refused[0] < 15  # the one that was planted
    assert len(refused) <= 5
    assert not [when for when in refused if when > RUN_S / 2]  # and it has died out
