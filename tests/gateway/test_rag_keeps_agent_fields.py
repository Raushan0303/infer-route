"""RAG augmentation adds context to the last user message and changes nothing else."""
import pytest

from app.gateway.models import InferRouteRequest
from app.gateway.routes import _build_rag_transform
from app.rag.fencing import PREAMBLE


class FakeRAG:
    async def query(self, tenant_id, namespace, text, top_k=3):
        return [{"content": "Refunds take 5 days.", "doc_id": "d1", "score": 0.9, "source": "policy.md"}]


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]


@pytest.mark.asyncio
async def test_tool_turns_tools_and_settings_survive_augmentation():
    original = InferRouteRequest.model_validate({
        "model": "claude-sonnet-5-5", "tools": TOOLS, "tool_choice": "auto", "reasoning_effort": "low",
        "namespace": "docs",
        "messages": [
            {"role": "user", "content": "order 7?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "shipped"},
            {"role": "user", "content": "refund time?"},
        ],
    })
    transform, meta = _build_rag_transform(FakeRAG(), "t", "docs")
    augmented = await transform(original)
    assert augmented.messages[1].tool_calls == original.messages[1].tool_calls
    assert augmented.messages[2].tool_call_id == "c1"
    assert augmented.tools == original.tools and augmented.reasoning_effort == "low"
    assert augmented.messages[-1].content.startswith(PREAMBLE) and "Refunds take 5 days." in augmented.messages[-1].content
    assert original.messages[-1].content == "refund time?"  # the cache key's request is untouched


@pytest.mark.asyncio
async def test_images_in_the_last_message_are_kept():
    original = InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "is this refundable?"},
        {"type": "image_url", "image_url": {"url": "https://x.test/receipt.png"}}]}]})
    transform, _ = _build_rag_transform(FakeRAG(), "t", "docs")
    augmented = await transform(original)
    parts = augmented.messages[-1].content
    assert parts[0].text.startswith(PREAMBLE) and parts[-1].image_url.url == "https://x.test/receipt.png"


# -- a tool loop (G4) -----------------------------------------------------------
#
# On turn 2 of a tool loop the last message is a tool result, not the user's
# question. The context retrieved for that question has to reach the model
# again, in the same words, or the model loses the documents it based its
# tool call on, and the changed history restarts Claude's prompt cache.

QUESTION = {"role": "user", "content": "refund time for order 7?"}
CALL = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{\"order\": 7}"}}]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "order 7 shipped on Monday"}


def tool_loop(*messages) -> InferRouteRequest:
    return InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "tools": TOOLS, "namespace": "docs", "messages": list(messages)})


@pytest.mark.asyncio
async def test_the_question_keeps_its_context_on_every_turn_of_a_tool_loop():
    transform, _ = _build_rag_transform(FakeRAG(), "t", "docs")
    turn_1 = await transform(tool_loop(QUESTION))
    turn_2 = await transform(tool_loop(QUESTION, CALL, RESULT))
    assert turn_2.messages[0].content == turn_1.messages[0].content  # byte for byte: the history never changes
    assert turn_2.messages[0].content.startswith(PREAMBLE) and "Refunds take 5 days." in turn_2.messages[0].content
    assert turn_2.messages[2].content == "order 7 shipped on Monday"  # the tool result is not touched


@pytest.mark.asyncio
async def test_context_is_reported_only_when_it_was_sent():
    class Retrieved(FakeRAG):
        async def query(self, tenant_id, namespace, text, top_k=3):
            return []

    transform, meta = _build_rag_transform(Retrieved(), "t", "docs")
    await transform(tool_loop(QUESTION, CALL, RESULT))
    assert meta["retrieved"] == 0 and meta["sources"] == []

    transform, meta = _build_rag_transform(FakeRAG(), "t", "docs")
    sent = await transform(tool_loop(QUESTION, CALL, RESULT))
    assert meta["retrieved"] == 1 and sent.messages[0].content.startswith(PREAMBLE)


# -- with Claude's thinking carried (G1) ----------------------------------------

REASONING = [{"type": "reasoning.text", "text": "t", "signature": "sig", "format": "anthropic-claude-v1",
              "text_offset": 0, "tool_call_offset": 0}]


@pytest.mark.asyncio
async def test_a_tool_loop_keeps_the_thinking_written_since_the_question():
    transform, _ = _build_rag_transform(FakeRAG(), "t", "docs")
    sent = await transform(tool_loop(QUESTION, {**CALL, "reasoning_details": REASONING}, RESULT))
    assert sent.messages[1].reasoning_details[0].signature == "sig"


@pytest.mark.asyncio
async def test_a_new_question_leaves_the_earlier_thinking_to_the_adapter():
    # Whether the thinking after the earlier question still fits depends on
    # how that question was sent when it was written, which the reasoning
    # itself records (question_digest): the Claude adapter decides
    # (tests/adapters/test_anthropic_thinking.py). The transform keeps it.
    answer = {"role": "assistant", "content": "5 days.", "reasoning_details": REASONING}
    original = tool_loop(QUESTION, answer, {"role": "user", "content": "and for order 8?"})
    transform, _ = _build_rag_transform(FakeRAG(), "t", "docs")
    sent = await transform(original)
    assert sent.messages[1].reasoning_details == original.messages[1].reasoning_details
    assert sent.messages[2].content.startswith(PREAMBLE)
