"""One deadline for each write a key lets in, counted from the moment the key was checked (N1).

Why it exists: deleting a tenant forgets its keys on the instance that runs
the DELETE only. Another instance keeps a cached lookup for up to
key_cache_ttl_s, and a write it admits in that time may still be running
after it. The DELETE's reply tells the operator when a second DELETE removes
what such writes stored (repeat_after_s, app/gateway/tenant_deletion.py), and
that promise needs a time by which every one of them has ended.

Per-operation timeouts gave no such time. httpx's read timeout applies to
each read, so an embedding server that sends a byte every 2 s keeps a call
going for as long as it likes; the auth middleware checks the key on the
headers, and nothing bounded how long the body may take to arrive after
that; and each Postgres statement had its own 30 s, with no bound on the
wait for a pooled connection. So each write route runs its phases under one
absolute deadline, admitted_at + settings.tenant_write_deadline_s, where
admitted_at is taken before the key is checked (and the cached lookup it
may use was taken before that, app/auth/authenticator.py _lookup):

- read_body(): the body. Past the deadline, a 408 (the body did not arrive
  in time; a client's retry is the remedy, and 408 is not a 5xx).
- run(): the embedding call and the store write. Past the deadline, a 504.

When the deadline passes, the task is cancelled where it waits. A store write
runs in one transaction, so a cancelled one never sends its COMMIT and
Postgres rolls it back: nothing is committed after the deadline but that the
write was tried, which counts (app/core/tenant_storage.py counted()). What can
still land is a COMMIT already sent just before it, which Postgres applies
in the milliseconds after; tenant_deletion.COMMIT_MARGIN_S covers that.
Both answers carry Retry-After, and meshloop retries both.
"""
import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from fastapi import Request

from app.core.config import settings
from app.gateway.errors import GatewayError

T = TypeVar("T")

# Retry-After for each overrun. A body that did not arrive is worth sending
# again at once; a store or embedding provider too slow for the deadline
# needs a moment before the retry has a better chance.
BODY_RETRY_AFTER_S = 1
WORK_RETRY_AFTER_S = 5


def mark_admitted(request: Request) -> None:
    """Record when this request's key is about to be checked: its writes' deadline counts from here.

    Taken before the check, not after: a key lookup served from the cache is
    used only before its entry expires, so the deadline then ends at most
    tenant_write_deadline_s after that expiry, never later.
    """
    request.state.admitted_at = asyncio.get_running_loop().time()


class WriteDeadline:
    """The deadline of one request's write, on the event loop's clock (what asyncio.timeout_at reads)."""

    def __init__(self, when: float, seconds: float):
        self.when = when
        self.seconds = seconds

    @classmethod
    def of(cls, request: Request) -> "WriteDeadline":
        loop_now = asyncio.get_running_loop().time()
        # A request that did not pass the auth middleware (a route called
        # directly) has no admission time: its deadline counts from now.
        admitted_at = getattr(request.state, "admitted_at", loop_now)
        seconds = settings.tenant_write_deadline_s
        return cls(admitted_at + seconds, seconds)

    async def read_body(self, read: Callable[[], Awaitable[T]]) -> T:
        """`read()`'s result, or a 408 when the body has not arrived by the deadline."""
        return await self._within(read, self._body_overrun)

    async def run(self, work: Callable[[], Awaitable[T]]) -> T:
        """`work()`'s result, or a 504 when it has not finished by the deadline (cancelled, so it rolls back)."""
        return await self._within(work, self._work_overrun)

    async def _within(self, work: Callable[[], Awaitable[T]], overrun: Callable[[], GatewayError]) -> T:
        # A deadline already past is refused here, before `work` starts: a
        # coroutine that never suspends would finish under timeout_at before
        # its cancellation had a chance to run, and so would store late.
        if asyncio.get_running_loop().time() >= self.when:
            raise overrun()
        timeout = asyncio.timeout_at(self.when)
        try:
            async with timeout:
                return await work()
        except TimeoutError:
            if not timeout.expired():
                raise  # a TimeoutError of the work's own, not the deadline's
            raise overrun() from None

    def _body_overrun(self) -> GatewayError:
        return GatewayError(
            408, f"The request body did not arrive within {self.seconds:g} s of the key being checked "
                 "(the gateway's write deadline); nothing was stored. Send the request again",
            code="request_timeout", headers={"Retry-After": str(BODY_RETRY_AFTER_S)})

    def _work_overrun(self) -> GatewayError:
        return GatewayError(
            504, f"The write did not finish within {self.seconds:g} s of the key being checked (the gateway's "
                 "write deadline), and was abandoned. Retry it",
            error_type="server_error", code="write_deadline_exceeded",
            headers={"Retry-After": str(WORK_RETRY_AFTER_S)})
