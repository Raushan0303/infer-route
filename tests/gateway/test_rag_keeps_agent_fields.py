"""RAG augmentation adds context to the last user message and changes nothing else."""
import pytest

from app.gateway.models import InferRouteRequest
from app.gateway.routes import _build_rag_transform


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
    assert augmented.messages[-1].content.startswith("Context:\nRefunds take 5 days.")
    assert original.messages[-1].content == "refund time?"  # the cache key's request is untouched


@pytest.mark.asyncio
async def test_images_in_the_last_message_are_kept():
    original = InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "is this refundable?"},
        {"type": "image_url", "image_url": {"url": "https://x.test/receipt.png"}}]}]})
    transform, _ = _build_rag_transform(FakeRAG(), "t", "docs")
    augmented = await transform(original)
    parts = augmented.messages[-1].content
    assert parts[0].text.startswith("Context:") and parts[-1].image_url.url == "https://x.test/receipt.png"
