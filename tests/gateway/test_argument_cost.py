"""What the JSON in a tool call's arguments may cost, through the app and the real Claude adapter (SEC-N1)."""
import json

import pytest

from app.adapters import anthropic
from app.core.config import settings
from tests.adapters.anthropic_fake import FakeAnthropic


def replaying(arguments: str) -> list[dict]:
    return [{"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]


@pytest.mark.asyncio
async def test_arguments_past_the_json_limits_are_refused_before_the_claude_adapter_parses_them(harness, monkeypatch):
    fake, parsed = FakeAnthropic(), []
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), anthropic.AnthropicAdapter(
        base_url="https://api.anthropic.test/v1", api_key="k", http_client=fake.http_client())))
    harness.keys_mode()
    key = await harness.issue("acme")
    monkeypatch.setattr(settings, "max_json_values", 200)
    monkeypatch.setattr(settings, "max_json_depth", 12)
    parse = anthropic.AnthropicAdapter._tool_input
    monkeypatch.setattr(anthropic.AnthropicAdapter, "_tool_input",
                        lambda self, call, param: parsed.append(param) or parse(self, call, param))

    for arguments, code in ((json.dumps({f"k{i}": i for i in range(100)}), "too_much_json"),
                            ('{"a":' * 13 + "1" + "}" * 13, "json_too_deep")):
        refused = await harness.chat(key, max_tokens=10, messages=replaying(arguments))
        assert refused.status_code == 400, refused.text
        error = refused.json()["error"]
        assert (error["code"], error["param"]) == (code, "messages[1].tool_calls[0].function.arguments")
        assert refused.headers["x-inferroute-billed"] == "no"
    assert parsed == fake.requests == []

    allowed = {f"k{i}": i for i in range(50)}
    assert (await harness.chat(key, max_tokens=10, messages=replaying(json.dumps(allowed)))).status_code == 200
    assert json.loads(fake.requests[0].content)["messages"][1]["content"][0]["input"] == allowed
