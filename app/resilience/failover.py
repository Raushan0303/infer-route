import logging
from collections.abc import Callable, Mapping
from typing import Any

import anyio

from app.adapters.errors import OPEN_FILES, FailureKind, ProviderError
from app.resilience.breakers import BreakerBoard, Gate, is_one_replicas
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.retry_budget import RetryBudget
from app.resilience.billable_attempts import report_billable_attempt
from app.resilience.attempts_trail import BREAKER_OPEN, RETRY_AFTER, outcome_of, record_attempt
from app.resilience.retry_after import RetryAfterBook, asks_to_wait
from app.core.config import settings
from app.observability.attempts import count_held_back
from app.observability.metrics import failover_total, gateway_overloaded_total

logger = logging.getLogger("inferroute")


class NoProviderAvailable(RuntimeError):
    """No provider was tried: every breaker is open.

    retry_after_s: when one may be tried again (the soonest breaker test),
    for the 503's Retry-After; None when not known.
    """

    def __init__(self, message: str, *, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ProvidersExhausted(RuntimeError):
    """Every provider tried failed. `errors` holds one failure per attempt, in order."""

    def __init__(self, tried: list[str], errors: list[Exception]):
        super().__init__(f"All providers exhausted. Tried: {tried}. Last error: {errors[-1]}")
        self.tried = tried
        self.errors = errors

    @property
    def upstream_errors(self) -> list[Exception]:
        """Failures of calls that were made (UNSUPPORTED and HELD_BACK ones never left the gateway)."""
        return [e for e in self.errors if _kind(e) not in _NOT_SENT]

    @property
    def held_back(self) -> list[ProviderError]:
        """The calls the gateway kept back (a full pool, no attempt left, a used-up share, a Retry-After not over)."""
        return [e for e in self.errors if isinstance(e, ProviderError) and e.kind == FailureKind.HELD_BACK]

    @property
    def all_rate_limited(self) -> bool:
        made = self.upstream_errors
        return bool(made) and all(_kind(e) == FailureKind.RATE_LIMITED for e in made)

    @property
    def caller_error(self) -> ProviderError | None:
        """The refusal to pass on when every call made was refused as a bad request, else None.

        Only an auto request gets here (a pinned one stops at the first
        refusal). A 404 says a provider lacks the model the gateway chose for
        it, so a refusal about the request itself is the better answer.
        """
        made = self.upstream_errors
        if not made or any(_kind(e) != FailureKind.CALLER for e in made):
            return None
        return next((e for e in reversed(made) if e.status != 404), made[-1])


# Failures found before anything was sent: the provider proved nothing.
_NOT_SENT = frozenset({FailureKind.UNSUPPORTED, FailureKind.HELD_BACK})


def _attempts_full(provider_id: str) -> ProviderError:
    gateway_overloaded_total.labels(cause="attempts_in_flight").inc()
    return ProviderError.held_back(provider_id, 503, "the gateway is at its limit of attempts in flight",
                                   code="gateway_overloaded", retry_after_s=1)


def _kind(error: Exception) -> FailureKind:
    # Anything that is not a ProviderError (a bug, a fake raising RuntimeError)
    # counts against the provider, as every failure did before.
    return error.kind if isinstance(error, ProviderError) else FailureKind.PROVIDER


class FailoverChain:

    def __init__(self, circuit_breakers: Mapping[str, CircuitBreaker] | BreakerBoard, retry_budget: RetryBudget,
                 retry_after: RetryAfterBook | None = None):
        self._breakers = (circuit_breakers if isinstance(circuit_breakers, BreakerBoard)
                          else BreakerBoard(circuit_breakers))
        self._retry_budget = retry_budget
        self._retry_after = retry_after or RetryAfterBook(settings.upstream_retry_after_max_s)

    async def execute(self, providers: list, action, *, caller_errors_fail_over: bool = False,
                      model_for: Callable[[Any], str | None] | None = None, tenant: str | None = None,
                      max_attempts: int | None = None, goes_on: Callable[[Any, Gate], None] | None = None):
        """The first success of `action` over `providers`, in order.

        caller_errors_fail_over: the gateway chose the provider and its model
        (an "auto" request), so a 400 or 404 may be about that choice (a model
        the server lacks, a feature that model refuses) rather than about the
        request, and the next provider is tried. For a pinned model every
        candidate serves the same model, and the first such answer is final.

        An attempt the provider billed, or may have billed (ProviderError
        .billable: an answer that must not be used, or none at all), is final
        too: it is raised as it is, and reported to the request that made it
        (app/resilience/billable_attempts.py), which pays for it.

        model_for: the model an attempt at a provider runs on, None for the
        provider's default; each model has its own breaker. tenant: whose
        call it is: a failure counts on that tenant's own breaker, and opens
        the shared one only with other tenants' (app/resilience/breakers.py).

        max_attempts: the most calls to send (a tenant routing config's
        retry_attempts), None for no limit. A provider passed over for an open
        breaker, or an attempt the gateway kept back, sent nothing and does
        not count: cutting the list instead left a config with its first
        target's breaker open refusing calls while a later target was
        healthy, for the whole cooldown. Nor does one passed over because its
        model has asked for no more calls yet (app/resilience/retry_after.py).

        goes_on: for an `action` whose success is a reply that has only begun
        (a stream). It is given that and the attempt's Gate, which hears from
        whoever reads the stream how it ended: the start alone is no success
        (ROUTE-C1).
        """
        tried: list[str] = []
        errors: list[Exception] = []
        refused_for_tenant = False
        breaker_waits: list[float] = []  # each refusing breaker's time to its next test
        sent = 0  # attempts that reached, or may have reached, a provider
        busy: set[tuple[str, str | None]] = set()  # the (account, model) pairs that asked this request to wait

        for index, provider in enumerate(providers):
            provider_id = provider.provider_id
            deployment_model = model_for(provider) if model_for else None
            # The model the attempt asks for, for the trail: None above means the provider's default.
            asked_for = deployment_model or getattr(provider, "default_model", None)
            account = getattr(provider, "account", provider_id)
            if (account, asked_for) in busy:
                # Another entry of the account that has just said "wait": the
                # same key asking the same service again gets the same answer.
                record_attempt(provider_id, asked_for, RETRY_AFTER)
                continue
            waiting = self._retry_after.refusal(provider_id, account, asked_for, tenant)
            if waiting is not None:
                errors.append(waiting)
                count_held_back(waiting)
                record_attempt(provider_id, asked_for, RETRY_AFTER)
                continue
            gate = self._breakers.gate(provider_id, deployment_model, tenant)

            if not await gate.admit():
                logger.debug("Skipping %s — circuit breaker OPEN", provider_id)
                refused_for_tenant = refused_for_tenant or gate.refused_for_tenant
                breaker_waits.append(gate.seconds_until_admitted())
                record_attempt(provider_id, asked_for, BREAKER_OPEN)
                continue

            if not await self._retry_budget.acquire():
                logger.warning("Attempts in flight at their limit — cannot try %s", provider_id)
                await gate.no_verdict()  # admitted, never made
                errors.append(_attempts_full(provider_id))
                record_attempt(provider_id, asked_for, outcome_of(errors[-1]))
                break
            tried.append(provider_id)

            try:
                result = await action(provider)
                failure = None
            except Exception as e:
                failure = e
            except BaseException:
                # Cancelled (shutdown, a caller's deadline): the attempt says
                # nothing about the provider, and a half-open breaker's test
                # slot must not go with it (RR-1).
                await gate.no_verdict()
                raise
            finally:
                # Also on cancellation (a caller's timeout): a slot that is
                # never released shrinks the budget until routing stops.
                # Shielded, so a cancel cannot land in the release itself.
                with anyio.CancelScope(shield=True):
                    await self._retry_budget.release()

            record_attempt(provider_id, asked_for, outcome_of(failure))
            if failure is None:
                # The reply is in hand: the provider has billed it (a stream's
                # has started, and holds a connection). Recording the verdict
                # is the gateway's bookkeeping, so a cancel (the call's
                # deadline, a client that left) must not land in it and drop
                # the reply. Shielded, the cancel reaches the caller's next
                # wait instead, where a reply is accounted for (the cache
                # write reports it as billed) or, with none left, the reply is
                # served (SK-P6-1).
                with anyio.CancelScope(shield=True):
                    if goes_on is None:
                        await gate.succeeded()
                    else:
                        await gate.started()
                        goes_on(result, gate)
                return result

            kind = _kind(failure)
            if kind in _NOT_SENT:
                # Nothing was sent: the breaker has nothing to learn, and gets
                # its test slot back. A full connection pool, or a provider's
                # full share, is the gateway's load, not the provider's failure (PERF-01).
                await gate.no_verdict()
                if isinstance(failure, ProviderError) and failure.code == "gateway_overloaded":
                    gateway_overloaded_total.labels(cause=failure.full).inc()
            elif kind != FailureKind.PROVIDER:
                # A 4xx about the request, or a 429. The provider is up, so its
                # breaker is not charged; whether the model answers, a test
                # call refused at the door does not show (ROUTE-N3).
                await gate.refused()
                if kind == FailureKind.CALLER and not caller_errors_fail_over:
                    raise failure  # every candidate serves this model: each would refuse it
            elif getattr(failure, "provider_answered", False):
                await gate.succeeded()  # with a reply it must not hand over: the model works
            elif is_one_replicas(failure):
                # One replica of several failed, and answers to a breaker of its
                # own: what it says about the provider is nothing (WIRE-R5).
                await gate.no_verdict()
            else:
                await gate.failed()
            errors.append(failure)
            if asks_to_wait(failure) and not is_one_replicas(failure):
                # One replica's wait is kept by its pool, and holds nobody
                # back from the others (app/routing/replicas.py).
                busy.add((account, asked_for))
                self._retry_after.note(account, asked_for, failure, tenant)
            if kind not in _NOT_SENT:
                sent += 1
            if getattr(failure, "billable", False):
                # The provider billed this attempt (an answer that must not be
                # used), or may still be running it and bill it (it never
                # answered): another provider would bill again for the same
                # request. The caller gets this failure (a 502 or 504) and
                # decides whether to pay for asking again.
                report_billable_attempt(failure)
                logger.warning("Provider %s got the request and billed it, or may have, without a usable "
                               "answer: %s. Not failing over.", provider_id, failure)
                raise failure
            if kind in _NOT_SENT and getattr(failure, "full", None) == OPEN_FILES:
                break  # the gateway's own trouble: it can open no connection to the next provider either
            if max_attempts is not None and sent >= max_attempts:
                break  # as many calls as the caller allows: the next provider is not tried
            if index + 1 < len(providers):
                # Label with the next provider in order (the old label used
                # len(tried), which skipped providers shifted).
                failover_total.labels(
                    from_provider=provider_id,
                    to_provider=providers[index + 1].provider_id,
                ).inc()
                logger.warning("Provider %s failed: %s. Failing over to next.", provider_id, failure)

        if errors:
            raise ProvidersExhausted(tried, errors)
        retry_after_s = min(breaker_waits, default=None)
        if refused_for_tenant:
            raise NoProviderAvailable("No providers available (all circuit breakers open; for this tenant's calls, "
                                      "after its own calls failed or timed out repeatedly)", retry_after_s=retry_after_s)
        raise NoProviderAvailable("No providers available (all circuit breakers open)", retry_after_s=retry_after_s)
