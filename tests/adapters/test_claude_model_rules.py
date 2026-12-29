"""What each Claude model in the catalog accepts, as a person read it in the reference, and what the adapter thinks.

Claude Opus 5.6 and Sonnet 5.6 were listed and priced, and the adapter's tables did not name them: their
names begin with "claude-opus-5" and "claude-sonnet-5", so they got those older models' rules, and
reasoning_effort "none" to either was a 400 (WIRE-C1). A model added to the catalog now fails the first test
here until it has a row of its own. To write one: read the model's section of the claude-api reference
(shared/model-migration.md), "Thinking & Effort" and shared/error-codes.md, and write what they say by hand,
not what the adapter answers. Where they say nothing, write the rule of the newest model of its line they do
describe, and say so in the row.
"""
from typing import NamedTuple

import pytest

from app.adapters.anthropic import (
    AnthropicAdapter,
    accepts_effort,
    accepts_forced_tool_choice,
    accepts_mid_conversation_system,
    accepts_prefill,
    accepts_sampling,
    checks_history,
    offers_server_fallback,
    server_fallback_targets,
    thinking_off,
)
from app.adapters.errors import FailureKind, ProviderError
from app.gateway.models import InferRouteRequest
from app.routing.model_catalog import MODEL_SPECS

EFFORTS = ("low", "medium", "high", "xhigh", "max")
DISABLED = ({"type": "disabled"}, None)  # how "do not think" is asked: the `thinking` parameter, the effort
BETWEEN_TOOLS = ({"type": "between_tools"}, None)
CANNOT_STOP = (None, "low")
ONLY_WHEN_ASKED = (None, None)


class Accepts(NamedTuple):
    forced_tool: bool  # tool_choice "any" or a named tool
    system_turns: bool  # a role "system" message after the first turn
    thinking_off: tuple[dict | None, str | None]
    fallbacks: tuple[str, ...]  # who may answer, and bill, for a declined request; none: `fallbacks` is not sent
    efforts: tuple[str, ...] = EFFORTS
    prefill: bool = False  # a last message from the assistant
    sampling: bool = False  # temperature and top_p, on API version 2023-06-01
    checks_history: bool = False  # preserved thinking: a block may be refused once the conversation before it changed


# Read in the claude-api reference (its model table is dated 10 Dec 2026) on 29 Dec 2026.
OPUS_LINE = ("claude-opus-4-8", "claude-opus-5")
OLD = {"prefill": True, "sampling": True}
# "Claude Haiku 4.5 doesn't run this check"; "Claude Fable 5, Claude Opus 5 and earlier models, which don't run the check".
CHECKS = {"checks_history": True}
REVIEWED = {
    # Migrating to Claude Opus 5.6 / Sonnet 5.6; error-codes.md lines 133, 136 and 199.
    "claude-opus-5-6": Accepts(False, True, CANNOT_STOP, ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8"),
                               **CHECKS),
    "claude-sonnet-5-6": Accepts(False, True, CANNOT_STOP, ("claude-sonnet-5-5", "claude-sonnet-5"), **CHECKS),
    "claude-opus-5-5": Accepts(False, True, CANNOT_STOP, OPUS_LINE, **CHECKS),
    "claude-sonnet-5-5": Accepts(False, True, BETWEEN_TOOLS, ("claude-sonnet-5",), **CHECKS),
    "claude-haiku-5-5": Accepts(True, True, DISABLED, (), **CHECKS),  # "no server-side fallback for this model"
    "claude-fable-5-2": Accepts(False, True, CANNOT_STOP, ("claude-fable-5-1", *OPUS_LINE), **CHECKS),
    "claude-mythos-5-2": Accepts(False, True, CANNOT_STOP, ("claude-fable-5-1", *OPUS_LINE), **CHECKS),
    "claude-fable-5-1": Accepts(False, True, CANNOT_STOP, OPUS_LINE, **CHECKS),
    "claude-mythos-5-1": Accepts(False, True, CANNOT_STOP, OPUS_LINE, **CHECKS),
    "claude-fable-5": Accepts(True, True, CANNOT_STOP, ()),  # takes fallbacks; not among those told to send them
    "claude-mythos-5": Accepts(True, True, CANNOT_STOP, ()),  # runs no classifiers
    "claude-opus-5": Accepts(True, True, DISABLED, OPUS_LINE),
    "claude-sonnet-5": Accepts(True, False, DISABLED, ()),
    "claude-opus-4-8": Accepts(True, True, ONLY_WHEN_ASKED, ()),
    "claude-opus-4-7": Accepts(True, False, ONLY_WHEN_ASKED, ()),
    "claude-opus-4-6": Accepts(True, False, ONLY_WHEN_ASKED, (), ("low", "medium", "high", "max"), sampling=True),
    "claude-sonnet-4-6": Accepts(True, False, ONLY_WHEN_ASKED, (), ("low", "medium", "high", "max"), sampling=True),
    "claude-opus-4-5": Accepts(True, False, ONLY_WHEN_ASKED, (), ("low", "medium", "high"), **OLD),
    "claude-haiku-4-5": Accepts(True, False, ONLY_WHEN_ASKED, (), (), **OLD),
    # Retired. The reference says only that `effort` came with Claude Opus 4.5.
    "claude-sonnet-4-20250514": Accepts(True, False, ONLY_WHEN_ASKED, (), (), **OLD),
    "claude-3-5-haiku-20241022": Accepts(True, False, ONLY_WHEN_ASKED, (), (), **OLD),
}


def rules(model: str) -> Accepts:
    """What the adapter's tables say of `model`."""
    assert offers_server_fallback(model) == bool(server_fallback_targets(model))
    return Accepts(accepts_forced_tool_choice(model), accepts_mid_conversation_system(model), thinking_off(model),
                   server_fallback_targets(model), tuple(e for e in EFFORTS if accepts_effort(model, e)),
                   accepts_prefill(model), accepts_sampling(model, api_version="2023-06-01"), checks_history(model))


def test_every_claude_model_in_the_catalog_has_a_reviewed_row():
    assert set(REVIEWED) == {name for name in MODEL_SPECS if name.startswith("claude-")}


@pytest.mark.parametrize("model", REVIEWED)
def test_the_adapter_knows_what_the_model_accepts(model):
    assert rules(model) == REVIEWED[model]


@pytest.mark.parametrize("model", [m for m in REVIEWED if not m.startswith(("claude-3", "claude-haiku-4",
                                                                            "claude-sonnet-4", "claude-opus-4"))])
def test_a_later_version_takes_none_of_an_earlier_ones_rules(model):
    # What claude-opus-5-6 was to claude-opus-5. An unread model gets no table's rule, and "do not think" is
    # asked outright: a model that cannot stop thinking says so, where sending nothing would think in silence.
    # (The 3.x and 4.x lines take no new models.)
    assert rules(f"{model}-9") == Accepts(True, False, DISABLED, (), **CHECKS)


@pytest.mark.parametrize("model", [m for m in REVIEWED if "-20" not in m])
@pytest.mark.parametrize("suffix", ["-20261201", "-fast", "-latest"])
def test_a_dated_or_named_form_of_a_model_keeps_its_rules(model, suffix):
    assert rules(model + suffix) == REVIEWED[model]


def _params(**fields) -> dict:
    request = InferRouteRequest.model_validate({"messages": [{"role": "user", "content": "hi"}], **fields})
    return AnthropicAdapter("http://127.0.0.1:1", "k").build_params(request)[0]


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_the_5_6_models_are_asked_only_for_what_they_take(model):
    params = _params(model=model, reasoning_effort="none")
    assert "thinking" not in params and params["output_config"] == {"effort": "low"}
    assert params["fallbacks"] == "default"
    with pytest.raises(ProviderError) as refused:
        _params(model=model, tool_choice="required", tools=[{"type": "function", "function": {"name": "ls"}}])
    assert (refused.value.kind, refused.value.param) == (FailureKind.UNSUPPORTED, "tool_choice")


LATER_SYSTEM = [{"role": "user", "content": "hi"}, {"role": "system", "content": "Be terse."}]


@pytest.mark.parametrize("model", [model for model, accepts in REVIEWED.items() if accepts.fallbacks])
def test_a_fallback_that_takes_no_system_message_is_not_offered_a_request_with_one(model):
    # Claude Sonnet 5.6's section: "Name claude-sonnet-5-5 if the request has role: "system" messages, which
    # claude-sonnet-5 doesn't support." For Sonnet 5.5, whose only target is Sonnet 5, it says nothing.
    params = _params(model=model, messages=LATER_SYSTEM)
    assert params["messages"][-1] == LATER_SYSTEM[-1]
    named = [{"model": "claude-sonnet-5-5"}] if model == "claude-sonnet-5-6" else "default"
    assert (params["fallbacks"], params["betas"]) == (named, ["server-side-fallback-2026-07-01"])


def test_a_system_message_that_went_into_a_user_turn_leaves_the_choice_to_claude():
    turns = [*LATER_SYSTEM, {"role": "user", "content": "and now?"}]  # it may not stand between two user turns
    for messages in (turns, [LATER_SYSTEM[1], LATER_SYSTEM[0]]):
        params = _params(model="claude-sonnet-5-6", messages=messages)
        assert {turn["role"] for turn in params["messages"]} == {"user"} and params["fallbacks"] == "default"


@pytest.mark.parametrize("model, effort", [("claude-haiku-4-5", "low"), ("claude-opus-4-5", "max"),
                                           ("claude-sonnet-4-6", "xhigh")])
def test_an_effort_the_model_would_refuse_is_refused_before_the_call(model, effort):
    with pytest.raises(ProviderError, match=f"{model} does not support reasoning_effort {effort}") as refused:
        _params(model=model, reasoning_effort=effort)
    assert (refused.value.kind, refused.value.status, refused.value.param) == (
        FailureKind.UNSUPPORTED, 400, "reasoning_effort")
    assert "output_config" not in _params(model=model)
