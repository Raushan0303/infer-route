import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock
from app.experiments.shadow_traffic import RESULTS_KEPT, ShadowTrafficManager


@pytest.mark.asyncio
async def test_shadow_traffic_non_blocking():
    """The shadow call is still running when maybe_shadow returns: the user's reply never waits for it."""
    shadow_mgr = ShadowTrafficManager()
    shadow_mgr._percentage = 1.0  # always shadow

    mock_adapter = AsyncMock()
    release = asyncio.Event()  # the shadow provider answers only once the test lets it

    async def held_complete(request):
        await release.wait()
        return MagicMock(content="shadow result", usage=MagicMock(input_tokens=10, output_tokens=20))

    mock_adapter.complete = held_complete

    mock_request = MagicMock()

    # A maybe_shadow that awaited the call would wait here for ever: the call cannot finish until after it.
    await asyncio.wait_for(shadow_mgr.maybe_shadow(mock_request, mock_adapter), timeout=5)
    assert shadow_mgr.get_results() == []

    release.set()
    for _ in range(100):  # the background call finishes within a few turns of the loop
        if shadow_mgr.get_results():
            break
        await asyncio.sleep(0)
    results = shadow_mgr.get_results()
    assert len(results) == 1
    assert results[0]["content"] == "shadow result"


@pytest.mark.asyncio
async def test_shadow_traffic_failure_logged_not_raised():
    shadow_mgr = ShadowTrafficManager()
    shadow_mgr._percentage = 1.0

    mock_adapter = AsyncMock()
    mock_adapter.complete.side_effect = RuntimeError("shadow provider down")

    mock_request = MagicMock()

    # Should not raise
    await shadow_mgr.maybe_shadow(mock_request, mock_adapter)
    await asyncio.sleep(0.2)

    results = shadow_mgr.get_results()
    assert len(results) == 1
    assert results[0]["error"] is not None
    assert "shadow provider down" in results[0]["error"]


@pytest.mark.asyncio
async def test_shadow_traffic_sampled():
    shadow_mgr = ShadowTrafficManager()
    shadow_mgr._percentage = 0.0  # never shadow

    mock_adapter = AsyncMock()
    mock_request = MagicMock()

    await shadow_mgr.maybe_shadow(mock_request, mock_adapter)
    await asyncio.sleep(0.1)

    assert len(shadow_mgr.get_results()) == 0


@pytest.mark.asyncio
async def test_only_the_newest_replies_are_kept():
    """Each result holds a whole reply, and calls that ask for it make one in ten of them: a list grew until the end."""
    shadow_mgr = ShadowTrafficManager()
    shadow_mgr._percentage = 1.0
    answered = 0

    async def complete(request):
        nonlocal answered
        answered += 1
        return MagicMock(content=str(answered), usage=MagicMock(input_tokens=1, output_tokens=1))

    adapter = MagicMock(complete=complete)
    for _ in range(RESULTS_KEPT + 5):
        await shadow_mgr.maybe_shadow(MagicMock(), adapter)
    for _ in range(100):
        if len(shadow_mgr.get_results()) == RESULTS_KEPT and answered == RESULTS_KEPT + 5:
            break
        await asyncio.sleep(0)
    kept = [result["content"] for result in shadow_mgr.get_results()]
    assert kept == [str(n) for n in range(6, RESULTS_KEPT + 6)]
