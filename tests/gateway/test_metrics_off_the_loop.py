"""/metrics is rendered in a worker thread, not in the event loop (PERF-12, OBS-04).

Rendering a large registry takes seconds; inside the event loop every
tenant's requests would wait for it on every scrape.
"""
import asyncio

import pytest

import app.main


@pytest.mark.asyncio
async def test_the_scrape_renders_outside_the_event_loop(harness, monkeypatch):
    harness.open_mode()
    rendered_in = []

    def render() -> bytes:
        try:
            asyncio.get_running_loop()
            rendered_in.append("event loop")
        except RuntimeError:
            rendered_in.append("worker thread")
        return b"# metrics\n"

    monkeypatch.setattr(app.main, "generate_latest", render)
    r = await harness.request("GET", "/metrics")
    assert r.status_code == 200 and r.text == "# metrics\n"
    assert rendered_in == ["worker thread"]
