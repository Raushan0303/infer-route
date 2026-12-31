"""Read timeouts per provider and per model (package 6, RR-3).

The read timeout is the longest wait for the next byte of an answer. One
fixed value (120 s) used to cover every call. A reasoning model asked for a
plain reply sends nothing until it is done, so it timed out on calls that
were going well, and each time the caller got a 504 that may still bill.

INFERROUTE_UPSTREAM_READ_TIMEOUTS sets them, comma-separated:

    anthropic=180,openai=300,openai/o3*=900,openai/gpt-5*=600

"provider=seconds" covers that provider's calls; "provider/model=seconds"
covers its calls for a model name matching the glob, and the first matching
one listed wins. Anything not listed has INFERROUTE_UPSTREAM_READ_TIMEOUT_S.
The request deadline (app/gateway/call_deadline.py) bounds a whole call
whatever its read timeout, so a long one here never holds a call past it.

A plain call the deadline cuts off counts on no breaker: a model that thinks
for minutes and a server that hangs are equally silent until then, and only
the read timeout says how long a silence is a failure. So a read timeout at
or over the deadline never tells of a hung provider, and startup says so
(warn_of_read_timeouts_past).

A provider that sends signs of life and nothing else is given twice its read
timeout (app/adapters/silence.py), so with one above half the deadline a plain
call that stalls so is cut off by the deadline too.
"""
import fnmatch
import logging
import math
from dataclasses import dataclass

logger = logging.getLogger("inferroute")


@dataclass(frozen=True)
class ReadTimeouts:
    """One provider's read timeouts: its own, and those of the model globs listed for it."""

    default_s: float
    by_model: tuple[tuple[str, float], ...] = ()

    def for_model(self, model: str) -> float:
        """The read timeout of a call for `model`: the first glob it matches, else the provider's."""
        for pattern, seconds in self.by_model:
            if fnmatch.fnmatchcase(model, pattern):
                return seconds
        return self.default_s


def parse_read_timeouts(setting: str) -> dict[str, tuple[float | None, tuple[tuple[str, float], ...]]]:
    """The setting as {provider: (its own timeout or None, ((model glob, seconds), ...))}.

    A malformed entry is a ValueError naming it, so a mistake stops the
    gateway at startup rather than leaving the default in place unnoticed.
    """
    parsed: dict[str, tuple[float | None, list[tuple[str, float]]]] = {}
    for entry in (part.strip() for part in setting.split(",")):
        if not entry:
            continue
        target, sep, value = entry.partition("=")
        provider, _, model = target.strip().partition("/")
        provider, model = provider.strip(), model.strip()
        seconds = _seconds(value) if sep else None
        if not provider or seconds is None or ("/" in target and not model):
            raise ValueError(f"INFERROUTE_UPSTREAM_READ_TIMEOUTS: {entry!r} is not provider=seconds or "
                             "provider/model=seconds, with seconds a positive number")
        own, models = parsed.setdefault(provider, (None, []))
        if model:
            models.append((model, seconds))
        else:
            parsed[provider] = (seconds, models)
    return {provider: (own, tuple(models)) for provider, (own, models) in parsed.items()}


def read_timeouts_for(provider_id: str, setting: str, default_s: float) -> ReadTimeouts:
    """The read timeouts of `provider_id`'s calls, from the setting, with `default_s` for anything not listed."""
    own, by_model = parse_read_timeouts(setting).get(provider_id, (None, ()))
    return ReadTimeouts(default_s=own if own is not None else default_s, by_model=by_model)


def warn_of_read_timeouts_past(deadline_s: float, setting: str, default_s: float) -> None:
    """At startup: each read timeout a call's own deadline always comes before, so that no breaker hears of a hang."""
    listed = {"every provider not listed": default_s}
    for provider, (own, by_model) in parse_read_timeouts(setting).items():
        if own is not None:
            listed[provider] = own
        listed.update({f"{provider}/{pattern}": seconds for pattern, seconds in by_model})
    for whose, seconds in listed.items():
        if seconds >= deadline_s:
            logger.warning("The read timeout of %s (%g s) is not below the request deadline (%g s): a provider that "
                           "hangs there is cut off by the deadline, which opens no circuit breaker. Raise "
                           "INFERROUTE_REQUEST_DEADLINE_S above it, or lower the read timeout",
                           whose, seconds, deadline_s)


def _seconds(value: str) -> float | None:
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None
