"""RAG in a tool loop, through the real app: every turn sends the question with the same context (G4).

meshloop's turn 2 ends with a tool result. Before, the gateway still ran
retrieval (a paid embedding on a cold cache), sent the question bare, and
reported in x_rag the context it had thrown away.
"""
import json

import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.gateway.models import ToolCall
from app.rag.fencing import PREAMBLE
from app.rag.rag_service import RetrievedDocuments
from tests.adapters.anthropic_fake import FakeAnthropic, message, text, tool_use
from tests.gateway.app_harness import reply

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
QUESTION = {"role": "user", "content": "refund time for order 7?"}


class Retrieval:
    """A RAG service with one document, answered as from its cache (no embedding call)."""

    def __init__(self):
        self.queries: list[str] = []

    async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
        self.queries.append(query)
        return RetrievedDocuments([{"doc_id": "refunds", "score": 0.9, "source": "policy.md",
                                    "content": "Refunds take 5 days."}], embedding_call=None)


@pytest.mark.asyncio
async def test_turn_two_of_a_tool_loop_sends_the_question_with_the_same_context(harness):
    call = ToolCall.model_validate(
        {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{\"order\": 7}"}})
    adapter = harness.sonnet(reply(content=None, tool_calls=[call], finish_reason="tool_calls"),
                             reply(content="5 days"))
    retrieval = Retrieval()
    harness.set_state(rag_service=retrieval)
    harness.open_mode()

    first = await harness.chat(messages=[QUESTION], tools=TOOLS, namespace="docs")
    assert first.status_code == 200
    assistant = first.json()["choices"][0]["message"]
    turn_2 = [QUESTION, assistant, {"role": "tool", "tool_call_id": "c1", "content": "shipped Monday"}]
    second = await harness.chat(messages=turn_2, tools=TOOLS, namespace="docs")

    assert second.status_code == 200
    sent_1, sent_2 = (request.messages[0].content for request in adapter.requests)
    assert sent_1.startswith(PREAMBLE) and "Refunds take 5 days." in sent_1
    assert sent_2 == sent_1  # the same bytes on every turn: the model keeps its documents, Claude its cache
    assert retrieval.queries == ["refund time for order 7?"] * 2
    assert second.json()["x_rag"]["sources"] == [{"doc_id": "refunds", "score": 0.9, "source": "policy.md"}]
    assert json.loads(adapter.requests[1].messages[1].tool_calls[0].function.arguments) == {"order": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize("results", [1, 2, 3])
async def test_the_question_is_found_behind_any_number_of_tool_results(harness, results):
    adapter, retrieval = harness.sonnet(), Retrieval()
    harness.set_state(rag_service=retrieval)
    harness.open_mode()
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
             for i in range(results)]
    history = [QUESTION, {"role": "assistant", "content": None, "tool_calls": calls},
               *({"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in calls)]
    assert (await harness.chat(messages=history, tools=TOOLS, namespace="docs")).status_code == 200
    assert retrieval.queries == ["refund time for order 7?"]
    assert adapter.requests[0].messages[0].content.startswith(PREAMBLE)


# -- with Claude's thinking carried (G1 + G4) -----------------------------------

class ChangingRetrieval:
    """No RAG cache (no Redis, or its TTL passed): each turn retrieves again, and a document came in between."""

    def __init__(self, *turns: list[str]):
        self._turns = list(turns)

    async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
        contents = self._turns.pop(0) if len(self._turns) > 1 else self._turns[0]
        return RetrievedDocuments([{"doc_id": f"d{i}", "score": 0.9, "source": "faq.md", "content": c}
                                   for i, c in enumerate(contents)], embedding_call=None)


def _claude(harness, *replies) -> FakeAnthropic:
    fake = FakeAnthropic(*replies)
    adapter = AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test",
                               http_client=fake.http_client())
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    harness.open_mode()
    return fake


def _thought(signature: str) -> dict:
    return {"type": "thinking", "thinking": "", "signature": signature}


def _assistant_blocks(body: dict) -> list[list[str]]:
    return [[b["type"] for b in m["content"]] for m in body["messages"] if m["role"] == "assistant"]


@pytest.mark.asyncio
async def test_thinking_written_with_context_that_has_since_changed_is_left_out_and_the_loop_goes_on(harness):
    # Claude refuses a thinking block whose question went out differently
    # (a 400 that ends a meshloop run): turn 2 sends the turn without it, and
    # turn 3 the same history again, with the thinking written since.
    fake = _claude(harness,
                   message(_thought("SIG1"), tool_use("toolu_1", "lookup", {"id": 7}), stop_reason="tool_use"),
                   message(_thought("SIG2"), tool_use("toolu_2", "policy", {"id": 7}), stop_reason="tool_use"),
                   message(text("Final sale, so no.")))
    harness.set_state(rag_service=ChangingRetrieval(["Refunds take 5 days."],
                                                    ["Order 7 is final sale.", "Refunds take 5 days."]))
    history = [QUESTION]
    for _turn in range(3):
        r = await harness.chat(messages=history, tools=TOOLS, namespace="docs")
        assert r.status_code == 200
        answer = r.json()["choices"][0]["message"]
        history += [answer, *({"role": "tool", "tool_call_id": c["id"], "content": "ok"}
                              for c in answer.get("tool_calls") or [])]

    first, second, third = fake.bodies
    assert first["messages"][0]["content"] != second["messages"][0]["content"]  # the context changed
    assert _assistant_blocks(second) == [["tool_use"]]
    assert _assistant_blocks(third) == [["tool_use"], ["thinking", "tool_use"]]
    assert third["messages"][0]["content"] == second["messages"][0]["content"]


@pytest.mark.asyncio
async def test_when_no_context_is_found_a_new_question_keeps_the_earlier_thinking(harness):
    fake = _claude(harness, message(_thought("SIG1"), text("5 days.")), message(text("Same for order 8.")))
    harness.set_state(rag_service=ChangingRetrieval([]))
    first = await harness.chat(messages=[QUESTION], namespace="docs")
    answer = first.json()["choices"][0]["message"]
    second = await harness.chat(messages=[QUESTION, answer, {"role": "user", "content": "and order 8?"}],
                                namespace="docs")
    assert second.status_code == 200
    assert _assistant_blocks(fake.last_body) == [["thinking", "text"]]
