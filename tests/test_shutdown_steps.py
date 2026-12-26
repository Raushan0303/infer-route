"""The lifespan's shutdown is bounded: a step that hangs is abandoned, and the steps after it still run (OP-06)."""
import asyncio
import time

import pytest

from app import main
from app.core.config import settings


@pytest.mark.asyncio
async def test_a_step_that_hangs_is_cut_off_and_the_rest_still_run(monkeypatch, caplog):
    monkeypatch.setattr(settings, "shutdown_step_timeout_s", 0.05)
    ran = []

    async def hangs():
        await asyncio.Event().wait()  # a client whose close never returns

    started = time.monotonic()
    await asyncio.wait_for(main._shutdown([("Redis", hangs), ("usage outbox replay", lambda: ran.append("rows"))]),
                           5)
    assert ran == ["rows"] and time.monotonic() - started < 1
    assert any("'Redis' took more than" in r.getMessage() for r in caplog.records)
