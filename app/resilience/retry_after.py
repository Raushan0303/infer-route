"""How long each model at each provider account asked not to be called: its Retry-After, kept (WIRE-R6).

A 429 or an "overloaded" answer says when to come back. Nothing remembered
it: with a first provider that said "wait 60 s", the next ten requests still
went there first, each paying a round trip before it failed over, and each
keeping the account throttled. Now no call goes to that model on that
account until the wait has passed.

- Per account, not per provider entry: two entries may use one key
  (anthropic and anthropic-cheap, app/main.py), and the second would be told
  the same thing. FailoverChain also never tries a second entry of the
  account for the model within the same request, wait or no wait.
- Shared once two tenants have been told to wait. One tenant's answer may be
  about its own prompts alone (one request larger than the account's tokens a
  minute, say), so until another tenant is given one too it holds back that
  tenant only. A wait the whole account is under costs one
  more refused call, which nobody pays for, and then holds for everyone,
  until the time at least two tenants were given.
- Capped (INFERROUTE_UPSTREAM_RETRY_AFTER_MAX_S): one odd header must not
  shut a provider for a day.
- Per server for a provider with replicas (app/routing/replicas.py): one
  replica's wait is its own, and the provider's only when none is left.
- In this process only, as the breakers are.
"""
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from app.adapters.errors import FailureKind, ProviderError

MAX_MODELS = 1024  # model names come from callers: past it, the model whose waits end first goes
MAX_TENANTS_PER_MODEL = 64  # told to wait apart; past it, the tenant whose wait ends first goes, and may ask again

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


def asks_to_wait(error: BaseException) -> bool:
    """The provider answered that it takes no more of this now: rate limited, or overloaded."""
    return isinstance(error, ProviderError) and (
        error.kind == FailureKind.RATE_LIMITED or (error.kind == FailureKind.PROVIDER and error.overloaded))


@dataclass(frozen=True)
class _Wait:
    until: float
    rate_limited: bool  # else overloaded


_Told = dict[str | None, _Wait]  # by the tenant whose call was told to wait, None for a call of no tenant


class RetryAfterBook:
    """The waits in force, by (account, model), and by whose call was given them."""

    def __init__(self, max_wait_s: float, *, clock: Callable[[], float] = time.monotonic):
        self._max_wait_s = max_wait_s
        self._clock = clock
        self._waits: dict[tuple[str, str | None], _Told] = {}

    def note(self, account: str, model: str | None, error: BaseException, tenant: str | None = None) -> None:
        """Keep the wait `error` asks of `tenant`, when it asks for one. The longest a tenant was given stands."""
        if not isinstance(error, ProviderError) or not asks_to_wait(error) or not error.retry_after_s:
            return
        until = self._clock() + min(error.retry_after_s, self._max_wait_s)
        told = self._in_force(account, model)
        if tenant in told and told[tenant].until >= until:
            return
        told[tenant] = _Wait(until, error.kind == FailureKind.RATE_LIMITED)
        _drop_first_to_end(told, MAX_TENANTS_PER_MODEL, lambda wait: wait.until)
        self._waits[account, model] = told
        _drop_first_to_end(self._waits, MAX_MODELS, lambda waits: max(wait.until for wait in waits.values()))

    def refusal(self, provider_id: str, account: str, model: str | None,
                tenant: str | None = None) -> ProviderError | None:
        """What a call of `tenant` gets while it must wait (the provider's own answer, unasked), or None."""
        wait = self._wait_of(account, model, tenant)
        if wait is None:
            return None
        left_s = wait.until - self._clock()
        if wait.rate_limited:
            held = ProviderError.held_back(provider_id, 429, "the provider is rate-limiting this model and asked for "
                                           "no more calls yet", code="rate_limit_exceeded", retry_after_s=left_s)
            held.tenants_own_wait = tenant is not None and set(self._in_force(account, model)) == {tenant}
            return held
        return ProviderError.held_back(provider_id, 503, "the provider is overloaded and asked for no more calls to "
                                       "this model yet", code="provider_overloaded", retry_after_s=left_s)

    def seconds_left(self, account: str, model: str | None, tenant: str | None = None) -> float:
        """How long a call of `tenant` must still wait: 0 when it need not."""
        wait = self._wait_of(account, model, tenant)
        return wait.until - self._clock() if wait is not None else 0.0

    def _wait_of(self, account: str, model: str | None, tenant: str | None) -> _Wait | None:
        """The longest of the tenant's own wait, one given to a call of no tenant, and one two tenants were given."""
        told = self._in_force(account, model)
        waits = [told[whose] for whose in {tenant, None} if whose in told]
        waits += sorted(told.values(), key=lambda wait: wait.until)[-2:-1]  # the longest but one: two have it
        return max(waits, key=lambda wait: wait.until, default=None)

    def _in_force(self, account: str, model: str | None) -> _Told:
        """The waits given for `model` that have not passed; those that have are forgotten."""
        now = self._clock()
        told = {whose: wait for whose, wait in self._waits.get((account, model), {}).items() if wait.until > now}
        if told:
            self._waits[account, model] = told
        else:
            self._waits.pop((account, model), None)
        return told


def _drop_first_to_end(table: dict[_Key, _Value], bound: int, ends: Callable[[_Value], float]) -> None:
    if len(table) > bound:
        del table[min(table, key=lambda key: ends(table[key]))]
