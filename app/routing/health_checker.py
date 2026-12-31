"""Background probes that decide which providers routing may use.

One failed probe proves little: a dropped connection, a slow second, a
deploy on the provider's side. Marking a provider unhealthy on one failure
once took routing away from a working provider for nine minutes. So a
provider leaves routing only after `failure_threshold` probes in a row have
failed, and it comes back on the first probe that succeeds.

That benefit of the doubt is for a provider seen working. One no probe has
passed yet leaves routing on its first failed probe, and start() runs the
first round before it returns, so the gateway serves with each provider's
health known (RR-12). Before, every provider was routable from the start,
and one that was never up (vLLM with no server behind it) took the first
requests for three rounds, 20 to 30 s.

Probes run concurrently, each with its own timeout: a provider whose probe
hangs fails its probe, and can no longer hold up every other provider's
check (the probes used to run one after another, without a timeout).

A probe answers True (it works), False (it does not) or None: no result,
since the probe never got to ask (no connection of the gateway's own came
free, say) or was told "overloaded". No result proves nothing, so it leaves
the provider, and its count of failed probes, as they were.

A probe asks for the models list, never for a paid call, and the list can
fail while calls are answered. So a call that succeeded since the round
before counts for more than the probe that failed: the provider stays, or
comes back, and its breaker judges its calls. No older call does: a provider
that hangs would keep its place, and each call it gets, for longer. And a
probe that was answered with an error (UNSURE) is a failed one, which leaves
the provider a last resort, for when no healthy one can take the call; one
that was not answered leaves it none
(routable(), app/routing/provider_registry.py).
"""
import asyncio
import logging
import time

import anyio

from app.adapters.base import UNSURE, Verdict
from app.core.constants import DEFAULT_HEALTH_CHECK_INTERVAL, DEFAULT_HEALTH_CHECK_TIMEOUT
from app.observability.metrics import provider_healthy
from app.routing.provider_registry import ProviderRegistry
from app.routing.strategies import ProviderHealth

logger = logging.getLogger("inferroute")

DEFAULT_FAILURE_THRESHOLD = 3


class HealthChecker:

    def __init__(
        self,
        registry: ProviderRegistry,
        interval: float = DEFAULT_HEALTH_CHECK_INTERVAL,
        *,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        timeout_s: float = DEFAULT_HEALTH_CHECK_TIMEOUT,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        self._registry = registry
        self._interval = interval
        self._failure_threshold = failure_threshold
        self._timeout_s = timeout_s
        self._failures: dict[str, int] = {}  # provider id -> failed probes in a row
        self._seen_working: set[str] = set()  # providers a probe has passed for
        self._round_before = time.monotonic()  # when the last round but one began: a call served since is news
        self._last_round = self._round_before
        self._running = False
        self._task: asyncio.Task | None = None

    def consecutive_failures(self, provider_id: str) -> int:
        return self._failures.get(provider_id, 0)

    async def start(self):
        """The first round, then the rest in the background. Returns once every provider has been probed.

        The first round takes at most `timeout_s`: the probes run at the same time.
        """
        self._running = True
        await self._round()
        self._task = asyncio.create_task(self._loop())
        logger.info("Health checker started (interval=%ss, a provider leaves routing after %d failed probes "
                    "in a row)", self._interval, self._failure_threshold)

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Health checker stopped")

    async def check_once(self) -> None:
        """Probe every provider once, all at the same time, and record what each probe showed."""
        self._round_before, self._last_round = self._last_round, time.monotonic()
        providers = self._registry.get_all()
        results = await asyncio.gather(*(self._probe(p) for p in providers))
        for provider, healthy in zip(providers, results):
            self._record(provider, healthy)

    async def _loop(self):
        while self._running:
            await asyncio.sleep(self._interval)
            await self._round()

    async def _round(self) -> None:
        try:
            await self.check_once()
        except Exception:  # a bug in one round must not end health checking for good
            logger.exception("Health check round failed")

    async def _probe(self, provider: ProviderHealth) -> Verdict:
        try:
            # An anyio deadline, which a probe of several servers can read and
            # stay inside (VLLMReplicaAdapter.health_check).
            with anyio.fail_after(self._timeout_s):
                answer = await provider.adapter.health_check()
            return answer if answer is None or answer is UNSURE else answer is True
        except TimeoutError:
            logger.debug("Health check for %s timed out after %ss", provider.provider_id, self._timeout_s)
        except Exception as e:
            logger.debug("Health check failed for %s: %s", provider.provider_id, e)
        return False

    def _served_since(self, provider: ProviderHealth, verdict: Verdict) -> bool:
        """Whether a call to it succeeded since the round before this one began: one to the model the probe asks after.

        A hosted provider whose probe was not answered: one to any of its
        models. What hangs there is the list, and the provider is up
        (ROUTE-B3). On a server of ours it may be the default model's.
        """
        served_at = provider.proved_at if verdict is False and not provider.flat_price else provider.last_served_at
        return served_at is not None and served_at >= self._round_before

    def _record(self, provider: ProviderHealth, verdict: Verdict) -> None:
        provider_id = provider.provider_id
        if verdict is None:
            logger.info("Health check for %s gave no result; it stays as it was", provider_id)
            return
        provider.last_check_time = time.time()
        healthy = verdict is True
        if not healthy and self._served_since(provider, verdict):
            logger.info("Health check failed for %s, which has served a call since the check before: it stays in "
                        "routing", provider_id)
            healthy = True
        if healthy:
            self._failures[provider_id] = 0
            self._seen_working.add(provider_id)
            self._registry.mark_healthy(provider_id)
            provider_healthy.labels(provider=provider_id).set(1)
            return
        failures = self._failures[provider_id] = self._failures.get(provider_id, 0) + 1
        if failures >= self._failure_threshold or provider_id not in self._seen_working:
            self._registry.mark_unhealthy(provider_id, may_serve=verdict is UNSURE)
            provider_healthy.labels(provider=provider_id).set(0)
        else:
            logger.info("Health check failed for %s (%d of %d in a row before it leaves routing)",
                        provider_id, failures, self._failure_threshold)
