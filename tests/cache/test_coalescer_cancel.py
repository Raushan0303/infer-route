"""A cancelled coalescing leader does not strand its followers (RR-11).

The leader settled the shared result only on success or an ordinary error.
A cancel (shutdown, a deadline) is neither, so its followers waited on a
result that never came. Now they are released, and each makes its own call:
none of them was billed for the leader's, and its own request still wants
an answer.
"""
import asyncio
import gc

import pytest

from app.cache.coalescer import RequestCoalescer


@pytest.mark.asyncio
async def test_followers_of_a_cancelled_leader_make_their_own_call():
    coalescer = RequestCoalescer()
    leader_started = asyncio.Event()
    calls = []

    async def leader_call():
        calls.append("leader")
        leader_started.set()
        await asyncio.Event().wait()  # cancelled before it answers

    async def follower_call():
        calls.append("follower")
        await asyncio.sleep(0.05)  # an upstream call takes a while: the other followers join it
        return "follower's own answer"

    leader = asyncio.ensure_future(coalescer.join("k", leader_call))
    await leader_started.wait()
    followers = [asyncio.ensure_future(coalescer.join("k", follower_call)) for _ in range(3)]
    await asyncio.sleep(0)  # the followers are waiting on the leader's call

    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader
    results = await asyncio.wait_for(asyncio.gather(*followers), 2)

    # One follower made the call again, and the other two shared it.
    assert calls == ["leader", "follower"]
    assert sorted(is_leader for _, is_leader in results) == [False, False, True]
    assert {answer for answer, _ in results} == {"follower's own answer"}
    assert coalescer.in_flight_count == 0


@pytest.mark.asyncio
async def test_a_follower_is_not_told_it_was_cancelled_itself():
    coalescer = RequestCoalescer()
    started = asyncio.Event()

    async def hangs():
        started.set()
        await asyncio.Event().wait()

    async def answers():
        return "ok"

    leader = asyncio.ensure_future(coalescer.join("k", hangs))
    await started.wait()
    follower = asyncio.ensure_future(coalescer.join("k", answers))
    await asyncio.sleep(0)
    leader.cancel()
    assert await asyncio.wait_for(follower, 2) == ("ok", True)
    assert not follower.cancelled()


@pytest.mark.asyncio
async def test_a_leader_cancelled_after_its_result_came_leaves_the_result_to_its_followers():
    # The leader's call answered, and the leader was cancelled while it cached
    # the answer. Its followers used to be told to call again, so the
    # provider ran (and billed) the same request twice (SK-P2-3).
    coalescer = RequestCoalescer()
    caching = asyncio.Event()
    calls = []

    async def call():
        calls.append("call")
        return "the answer"

    async def cache_slowly(result):
        caching.set()
        await asyncio.Event().wait()  # a slow Redis; the cancel lands here

    leader = asyncio.ensure_future(coalescer.join("k", call, then=cache_slowly))
    await caching.wait()
    late = asyncio.ensure_future(coalescer.join("k", call))  # arrives while the leader caches
    await asyncio.sleep(0)
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    assert await asyncio.wait_for(late, 2) == ("the answer", False)
    assert calls == ["call"]
    assert coalescer.in_flight_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_a_leader_that_ends_alone_leaves_no_never_retrieved_error_in_the_log(cancelled):
    """Nobody waits on the shared result of most calls: asyncio would log each failed one as an unhandled error."""
    reported = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: reported.append(context["message"]))
    started = asyncio.Event()

    async def call():
        started.set()
        if cancelled:
            await asyncio.Event().wait()
        raise RuntimeError("upstream failed")

    leader = asyncio.ensure_future(RequestCoalescer().join("k", call))
    await started.wait()
    if cancelled:
        leader.cancel()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await leader
    del leader
    await asyncio.sleep(0)  # the loop lets go of a cancelled task one pass later
    gc.collect()  # asyncio reports when the future is thrown away
    assert reported == []


@pytest.mark.asyncio
@pytest.mark.parametrize("own", [True, False])
async def test_a_failure_that_is_the_leaders_own_is_not_its_followers_answer(own):
    coalescer = RequestCoalescer()
    refuse = asyncio.Event()

    async def refused():
        await refuse.wait()
        raise PermissionError("this key's budget")

    async def answers():
        return "ok"

    leader = asyncio.ensure_future(coalescer.join("k", refused, leaders_own=lambda e: own))
    await asyncio.sleep(0)
    follower = asyncio.ensure_future(coalescer.join("k", answers))
    await asyncio.sleep(0)
    refuse.set()
    results = await asyncio.wait_for(asyncio.gather(leader, follower, return_exceptions=True), 2)
    assert isinstance(results[0], PermissionError)
    if own:
        assert results[1] == ("ok", True)
    else:
        assert isinstance(results[1], PermissionError)  # a provider's failure is everyone's
    assert coalescer.in_flight_count == 0


@pytest.mark.asyncio
async def test_a_follower_that_left_logs_no_error_when_the_shared_call_fails_later():
    """From Python 3.14 asyncio.shield logged it as an unhandled error, one per follower that had gone (PERF-R6)."""
    reported = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: reported.append(context["message"]))
    coalescer = RequestCoalescer()
    fail = asyncio.Event()

    async def call():
        await fail.wait()
        raise RuntimeError("upstream failed")

    leader = asyncio.ensure_future(coalescer.join("k", call))
    await asyncio.sleep(0)
    left, stayed = (asyncio.ensure_future(coalescer.join("k", call)) for _ in range(2))
    await asyncio.sleep(0)
    left.cancel()  # its client hung up
    with pytest.raises(asyncio.CancelledError):
        await left
    assert not leader.done() and not stayed.done()  # the others still wait for the call

    fail.set()
    results = await asyncio.wait_for(asyncio.gather(leader, stayed, return_exceptions=True), 2)
    assert [str(error) for error in results] == ["upstream failed"] * 2
    del leader, left, stayed, results
    await asyncio.sleep(0)
    gc.collect()
    assert reported == []
