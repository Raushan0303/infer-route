"""The judgements behind the published figures (benchmarks/gateway_figures.py, benchmarks/load.py), without a gateway."""
import asyncio
from pathlib import Path

import pytest

from benchmarks import load
from benchmarks.gateway_figures import KEEPS_UP_BELOW_MS, RATES, STREAMS, Figures, Streams, on_time, sustained
from benchmarks.slow_provider import MODEL, SlowProvider


@pytest.mark.parametrize("answers,added_p95_ms,keeps_up", [
    ({"200": 500}, KEEPS_UP_BELOW_MS - 1, True),
    ({"200": 500}, KEEPS_UP_BELOW_MS, False),  # every call answered, and the callers wait
    ({"200": 499, "503 gateway_overloaded": 1}, 5.0, False),  # fast because it refuses
    ({"0 ConnectError": 500}, 5.0, False),
])
def test_a_process_keeps_up_when_it_answers_every_call_and_soon(answers, added_p95_ms, keeps_up):
    assert sustained({"answers": answers, "added_p95_ms": added_p95_ms}) is keeps_up


@pytest.mark.parametrize("fails,keeps_up_with,measured", [
    ({}, RATES[-1], len(RATES)),
    ({RATES[1]: 1}, RATES[-1], len(RATES) + 1),  # a hiccup: the second time it kept up
    ({RATES[1]: 2}, RATES[0], 3),  # it does not keep up, and more would only take longer
])
def test_the_first_rate_that_fails_twice_ends_the_curve(fails, keeps_up_with, measured, monkeypatch):
    left = dict(fails)

    async def step(self, a_second: float, reply_s: float) -> dict:
        left[a_second] = left.get(a_second, 0) - 1
        return {"calls_a_second": a_second, "answers": {"200": 1}, "added_p95_ms": 9999.0 if left[a_second] >= 0 else 5.0}

    monkeypatch.setattr(Figures, "step", step)
    figures = asyncio.run(Figures(None, Path(), None, None).calls_a_second())  # type: ignore[arg-type]
    assert (figures["one_process_keeps_up_with"], len(figures["steps"])) == (keeps_up_with, measured)


def test_a_step_that_is_measured_again_asks_new_questions(monkeypatch):
    """Else the exact cache would answer it, and every rate would pass the second time."""
    asked: list[str] = []

    class Through:
        async def ask(self, prompt: str) -> load.Answer:
            asked.append(prompt)
            return load.Answer(200, None, 1.0)

    monkeypatch.setattr("benchmarks.gateway_figures.STEP_S", 0.01)
    monkeypatch.setattr(Figures, "_cpu", lambda self: 0.0)
    figures = Figures(None, Path(), None, Through())  # type: ignore[arg-type]
    for _ in range(2):
        asyncio.run(figures.step(1000, 1.0))
    assert len(set(asked)) == len(asked) == 20


def test_calls_go_on_arriving_while_none_is_answered():
    """Else a slow gateway would be asked less, and look as if it kept up."""
    async def scenario() -> list[load.Answer]:
        all_in = asyncio.Event()

        async def ask(number: int) -> load.Answer:
            if number == 19:
                all_in.set()
            await all_in.wait()
            return load.Answer(200, None, 0.0)

        return await asyncio.wait_for(load.arriving(ask, 1000, 20), 30)

    assert load.outcomes(asyncio.run(scenario())) == {"200": 20}


def test_what_was_refused_is_told_apart_from_what_was_answered():
    answers = [load.Answer(200, None, 0.1), load.Answer(503, "limits_unavailable", 0.1), load.Answer(0, "ConnectError", 0.1)]
    assert load.outcomes(answers) == {"200": 1, "503 limits_unavailable": 1, "0 ConnectError": 1}


@pytest.mark.parametrize("whole,first_p95_ms,late_p95_ms,keeps_up", [
    (100, KEEPS_UP_BELOW_MS - 1, KEEPS_UP_BELOW_MS - 1, True),
    (100, 5.0, KEEPS_UP_BELOW_MS, False),
    (100, KEEPS_UP_BELOW_MS, 5.0, False),  # smooth once it has begun, and callers wait for it to begin
    (99, 5.0, 5.0, False)])
def test_a_process_keeps_up_with_its_streams_when_each_comes_whole_and_on_time(whole, first_p95_ms, late_p95_ms,
                                                                               keeps_up):
    assert on_time({"streams": 100, "whole": whole, "first_chunk_p95_ms": first_p95_ms,
                    "chunk_late_p95_ms": late_p95_ms}) is keeps_up


def test_the_first_number_of_streams_that_fails_twice_ends_the_curve(monkeypatch):
    async def step(self, path: str, streams: int) -> dict:
        return {"streams": streams, "whole": streams, "first_chunk_p95_ms": 5.0,
                "chunk_late_p95_ms": 5.0 if streams < STREAMS[2] else 9999.0}

    monkeypatch.setattr(Streams, "step", step)
    curve = asyncio.run(Streams(None, "", Path()).curve("claude"))  # type: ignore[arg-type]
    assert (curve["one_process_keeps_up_with"], len(curve["steps"])) == (STREAMS[1], 4)


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "whole"])
def test_a_written_reply_is_read_whole_and_a_late_piece_shows(stream):
    """The provider's stream read straight, with nobody between: what the figures compare a gateway's with."""
    with SlowProvider() as provider:
        port = int(provider.url.split(":")[2].split("/")[0])
        reply = asyncio.run(load.write(port, "", MODEL, pieces=20, gap_ms=5, stream=stream, number="1"))
    assert (reply.status, reply.whole) == (200, True)
    assert len(reply.late_s) == (20 if stream else 0) and min(reply.late_s, default=0) == 0
    assert reply.first_piece_s < 0.095 if stream else reply.first_piece_s >= 0.095
