import logging
from app.adapters.errors import FailureKind, ProviderError
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.retry_budget import RetryBudget
from app.resilience.billable_attempts import report_billable_attempt
from app.observability.metrics import failover_total

logger = logging.getLogger("inferroute")


class NoProviderAvailable(RuntimeError):
    """No provider was tried: none healthy, every breaker open, or no retry budget left."""


class ProvidersExhausted(RuntimeError):
    """Every provider tried failed. `errors` holds one failure per attempt, in order."""

    def __init__(self, tried: list[str], errors: list[Exception]):
        super().__init__(f"All providers exhausted. Tried: {tried}. Last error: {errors[-1]}")
        self.tried = tried
        self.errors = errors

    @property
    def upstream_errors(self) -> list[Exception]:
        """Failures of calls that were made (UNSUPPORTED ones never left the gateway)."""
        return [e for e in self.errors if _kind(e) != FailureKind.UNSUPPORTED]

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


def _kind(error: Exception) -> FailureKind:
    # Anything that is not a ProviderError (a bug, a fake raising RuntimeError)
    # counts against the provider, as every failure did before.
    return error.kind if isinstance(error, ProviderError) else FailureKind.PROVIDER


class FailoverChain:

    def __init__(self, circuit_breakers: dict[str, CircuitBreaker], retry_budget: RetryBudget):
        self._breakers = circuit_breakers
        self._retry_budget = retry_budget

    async def execute(self, providers: list, action, *, caller_errors_fail_over: bool = False):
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
        """
        tried: list[str] = []
        errors: list[Exception] = []

        for index, provider in enumerate(providers):
            provider_id = provider.provider_id
            breaker = self._breakers.get(provider_id)

            admission = await breaker.admit() if breaker else None
            if breaker and admission is None:
                logger.debug("Skipping %s — circuit breaker OPEN", provider_id)
                continue

            if not await self._retry_budget.acquire():
                logger.warning("Retry budget exhausted — cannot try %s", provider_id)
                if breaker and admission is not None:
                    await breaker.record_no_verdict(admission)  # admitted, never made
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
                if breaker and admission is not None:
                    await breaker.record_no_verdict(admission)
                raise
            finally:
                # Also on cancellation (a caller's timeout): a slot that is
                # never released shrinks the budget until routing stops.
                await self._retry_budget.release()

            if failure is None:
                if breaker:
                    await breaker.record_success()
                return result

            kind = _kind(failure)
            if kind == FailureKind.UNSUPPORTED:
                if breaker and admission is not None:  # nothing was sent: the breaker has nothing to learn, and gets its test slot back
                    await breaker.record_no_verdict(admission)
            elif kind != FailureKind.PROVIDER or getattr(failure, "provider_answered", False):
                # The provider answered: a 4xx about the request, a 429 or a
                # reply it must not hand over proves it is up, so its breaker
                # is not charged.
                if breaker:
                    await breaker.record_success()
                if kind == FailureKind.CALLER and not caller_errors_fail_over:
                    raise failure  # every candidate serves this model: each would refuse it
            elif breaker:
                await breaker.record_failure()
            errors.append(failure)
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
        raise NoProviderAvailable("No providers available (all circuit breakers open)")
