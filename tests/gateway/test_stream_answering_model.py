"""A stream names the model that answered, also when a server-side fallback took over part-way (G9).

Chunks carry the model the reply started with: it is the only one known when
the first chunk goes out. A model that declines part-way hands the rest of
the reply to its fallback, so from the finish chunk on, every chunk names the
model that answered, as x_routing.model and the usage row do.
"""
import json

import pytest

from app.adapters.stream_events import StreamEnd, StreamStart, TextDelta
from tests.gateway.app_harness import reply


def _chunks(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


@pytest.mark.asyncio
async def test_after_a_fallback_part_way_the_closing_chunks_name_the_model_that_answered(harness):
    answered = reply(content="Part one. Part two.", model="claude-opus-5", fallback_from="claude-opus-5-5")
    harness.sonnet([StreamStart("msg_1", "claude-opus-5-5", usage=answered.usage),
                    TextDelta("Part one. "), TextDelta("Part two."), StreamEnd(answered)])
    harness.open_mode()
    r = await harness.chat(model="claude-opus-5-5", stream=True, stream_options={"include_usage": True})
    assert r.status_code == 200
    chunks = _chunks(r)
    finish = next(c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"])
    assert chunks[0]["model"] == "claude-opus-5-5"  # all that was known when the reply started
    assert finish["model"] == "claude-opus-5" and chunks[-1]["model"] == "claude-opus-5"
    assert chunks[-1]["x_routing"]["model"] == "claude-opus-5"


@pytest.mark.asyncio
async def test_without_a_fallback_every_chunk_names_the_same_model(harness):
    harness.sonnet()
    harness.open_mode()
    r = await harness.chat(stream=True)
    assert {c["model"] for c in _chunks(r)} == {"claude-sonnet-5-5"}
