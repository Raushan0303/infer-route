"""Every request field, against the caches' keys: what a provider is sent decides the key (MONEY-N1, PERF-04).

The rule: change anything in a request, and if a provider would now be sent
something else, the exact key and the semantic partition change too. The
exceptions are listed (LEFT_OUT, a Claude cache mark), each with its reason.
An assistant turn's `refusal` broke it: the text went to the model and not
into the key, so two different conversations shared one cached answer.

The requests here set every field the wire models have, so a new field is
tried as soon as it exists, and test_every_field_is_in_the_key_or_left_out
fails until someone decides which it is.
"""
import copy
import typing

import pytest
from pydantic import BaseModel, ValidationError

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import build_payload
from app.cache.exact_cache import ANSWER_FIELDS, LEFT_OUT, request_hash
from app.cache.semantic_cache import semantic_eligible, semantic_partition
from app.gateway.models import InferRouteRequest

MARK = {"type": "ephemeral", "ttl": "1h"}
TOOL = {"type": "function", "cache_control": MARK, "function": {
    "name": "search", "description": "find it", "strict": True,
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"],
                   "additionalProperties": False}}}
SCHEMA = {"type": "json_schema", "json_schema": {
    "name": "out", "description": "the answer", "strict": True,
    "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"],
               "additionalProperties": False}}}
THINKING = [
    {"type": "reasoning.text", "format": "anthropic-claude-v1", "index": 0, "id": "r0", "text": "hm", "signature": "sig",
     "text_offset": 0, "tool_call_offset": 0, "question_digest": "d"},
    {"type": "reasoning.encrypted", "format": "anthropic-claude-v1", "index": 1, "data": "blob"},
    {"type": "reasoning.summary", "summary": "short"},
    {"type": "fallback", "format": "anthropic-claude-v1", "from_model": "a", "to_model": "b"},
]
AGENT_TURNS = [
    {"role": "system", "name": "rules", "content": [{"type": "text", "text": "Be brief.", "cache_control": MARK}]},
    {"role": "user", "name": "ann", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "https://x.test/a.png", "detail": "low"}}]},
    {"role": "assistant", "content": "Looking.", "refusal": "not that part", "annotations": [{"type": "cite"}],
     "reasoning_details": THINKING,
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "x"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "found"},
    {"role": "user", "content": "And now?"},
]
CHAT_TURNS = [
    {"role": "system", "name": "rules", "content": "Be brief."},
    {"role": "user", "name": "ann", "content": "May I?"},
    {"role": "assistant", "content": "Partly.", "refusal": "not that part"},
    {"role": "user", "name": "ann", "content": "Why not?"},
]
SETTINGS = {
    "max_tokens": 50, "max_completion_tokens": 50, "temperature": 0.5, "top_p": 0.9, "stop": ["END"], "seed": 7,
    "frequency_penalty": 0.1, "presence_penalty": 0.1, "reasoning_effort": "low", "n": 1, "user": "u", "logprobs": False,
    "stream": False, "stream_options": {"include_usage": True, "include_obfuscation": False}, "metadata": {"run": "r"},
    "namespace": "faq", "prompt_cache": "1h", "store": False, "service_tier": "default", "safety_identifier": "s",
    "prompt_cache_key": "k", "prompt_cache_retention": "24h", "verbosity": "low", "logit_bias": {"5": 1},
    "prediction": {"type": "content", "content": "draft"}, "web_search_options": {"search_context_size": "low"},
    "modalities": ["text"],
}
AGENT = {"model": "m-1", "messages": AGENT_TURNS, "tools": [TOOL], "tool_choice": "auto", "parallel_tool_calls": True,
         "response_format": SCHEMA, **SETTINGS}
CHAT = {"model": "m-1", "messages": CHAT_TURNS, "response_format": {"type": "text"}, **SETTINGS}
# What Claude has no parameter for: its adapter refuses the call, so nothing is sent to compare.
_NOT_CLAUDES = ("seed", "frequency_penalty", "presence_penalty", "verbosity", "logit_bias", "web_search_options",
                "temperature", "top_p", "n")
# Only null is accepted in these, so no request can set them.
_ALWAYS_NULL = {"audio", "function_call", "top_logprobs"}


def _paths(value, at=()):
    """Every place in a JSON body, containers included: ("messages", 0, "content"), ..."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, item in items:
        yield (*at, key)
        yield from _paths(item, (*at, key))


def _other_values(value):
    """Values to put in place of `value`; the models refuse those that do not fit the field."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, (int, float)):
        return [value + 1, value / 2]
    if isinstance(value, str):
        return [value + "x", "high", "auto", "required", "user", "assistant", "5m", "in_memory", "none"]
    return []


def _changed(body: dict):
    """(path, request) for every valid request one change away from `body`: a value replaced, or a part removed."""
    for path in _paths(body):
        changes = []
        here = body
        for step in path:
            here = here[step]
        for other in _other_values(here):
            if other != here:
                changes.append(lambda parent, key, other=other: parent.__setitem__(key, other))
        changes.append(lambda parent, key: parent.__delitem__(key))
        for change in changes:
            changed = copy.deepcopy(body)
            parent = changed
            for step in path[:-1]:
                parent = parent[step]
            change(parent, path[-1])
            for twin in ({"max_tokens", "max_completion_tokens"} & {path[0]}):
                changed["max_tokens"] = changed["max_completion_tokens"] = changed.get(twin)  # they must agree
            try:
                yield path, InferRouteRequest.model_validate(changed)
            except ValidationError:
                continue


def _sent(request: InferRouteRequest) -> dict:
    """What OpenAI is sent, the widest payload of the OpenAI-compatible providers, and what stays for the gateway."""
    return build_payload(request, request.model, openai_fields=True) | {"namespace": request.namespace}


def _exempt(path) -> bool:
    return path[0] in LEFT_OUT or "cache_control" in path


@pytest.mark.parametrize("body", [AGENT, CHAT], ids=["agent", "chat"])
def test_whatever_changes_what_openai_is_sent_changes_the_exact_key(body):
    request = InferRouteRequest.model_validate(body)
    sent, key = _sent(request), request_hash(request)
    tried = [(path, changed) for path, changed in _changed(body) if _sent(changed) != sent and not _exempt(path)]
    assert len(tried) > 40
    assert [path for path, changed in tried if request_hash(changed) == key] == []
    assert any(path[-1] == "refusal" for path, _ in tried)


def test_whatever_changes_what_claude_is_sent_changes_the_exact_key():
    adapter = AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test")
    body = {name: value for name, value in AGENT.items() if name not in _NOT_CLAUDES} | {"model": "claude-sonnet-5-5"}
    request = InferRouteRequest.model_validate(body)
    sent, key = adapter.build_params(request)[0], request_hash(request)
    tried = []
    for path, changed in _changed(body):
        if _exempt(path) or path == ("model",):  # another model may refuse the settings of this one
            continue
        try:
            differs = adapter.build_params(changed)[0] != sent
        except Exception:  # refused before the call: nothing is sent, and nothing is cached
            continue
        if differs:
            tried.append((path, request_hash(changed)))
    assert len(tried) > 20
    assert [path for path, changed_key in tried if changed_key == key] == []


def test_whatever_changes_but_the_question_changes_the_semantic_partition():
    request = InferRouteRequest.model_validate(CHAT)
    assert semantic_eligible(request)
    sent, partition = _sent(request), semantic_partition(request)
    question = ("messages", len(CHAT_TURNS) - 1, "content")
    tried = [(path, changed) for path, changed in _changed(CHAT)
             if _sent(changed) != sent and not _exempt(path) and semantic_eligible(changed)]
    same = {path for path, changed in tried if semantic_partition(changed) == partition}
    assert same == {question}  # only the last user turn is compared by its meaning
    # Every turn before it counts, its role too: the case where one end user got another's answer.
    assert {path for path, _ in tried} >= {("messages", i, part) for i in (0, 1) for part in ("role", "content")}


def test_every_field_is_in_the_key_or_left_out_for_a_reason():
    assert ANSWER_FIELDS | set(LEFT_OUT) == set(InferRouteRequest.model_fields)
    assert not ANSWER_FIELDS & set(LEFT_OUT)
    assert all(LEFT_OUT.values())


def _models_in(value):
    if isinstance(value, BaseModel):
        yield value
        for name in type(value).model_fields:
            yield from _models_in(getattr(value, name))
    elif isinstance(value, list):
        for item in value:
            yield from _models_in(item)


def _reachable_models(annotation, seen: set):
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if annotation not in seen:
            seen.add(annotation)
            for field in annotation.model_fields.values():
                _reachable_models(field.annotation, seen)
    for part in typing.get_args(annotation):
        _reachable_models(part, seen)
    return seen


def test_the_requests_tried_here_set_every_field_the_wire_models_have():
    named_tool = InferRouteRequest.model_validate(
        AGENT | {"tool_choice": {"type": "function", "function": {"name": "search"}}})
    json_object = InferRouteRequest.model_validate(AGENT | {"response_format": {"type": "json_object"}})
    set_here: dict[type, set] = {}
    for request in (InferRouteRequest.model_validate(AGENT), InferRouteRequest.model_validate(CHAT), named_tool,
                    json_object):
        for model in _models_in(request):
            set_here.setdefault(type(model), set()).update(
                name for name in type(model).model_fields if getattr(model, name) is not None)
    missing = {model.__name__: set(model.model_fields) - set_here.get(model, set()) - _ALWAYS_NULL
               for model in _reachable_models(InferRouteRequest, set())}
    assert {name: fields for name, fields in missing.items() if fields} == {}


def test_what_costs_or_labels_a_call_does_not_split_the_cache():
    key = request_hash(InferRouteRequest.model_validate(AGENT))
    unmarked = copy.deepcopy(AGENT)
    del unmarked["tools"][0]["cache_control"], unmarked["messages"][0]["content"][0]["cache_control"]
    assert request_hash(InferRouteRequest.model_validate(unmarked)) == key
    for name in LEFT_OUT:
        without = {field: value for field, value in AGENT.items() if field != name}
        assert request_hash(InferRouteRequest.model_validate(without)) == key, name


def test_a_request_without_a_refusal_keeps_the_key_it_had():
    """An upgrade must not empty the cache: only a request that has a refusal gets a new key (both are 35e04e5's)."""
    request = InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert request_hash(request) == "c8a6d973212f9550d01a75bd49904c4960da29cfa19230aa434e7ff36d70c6e4"
    everything_else = copy.deepcopy(AGENT)
    del everything_else["messages"][2]["refusal"]
    assert (request_hash(InferRouteRequest.model_validate(everything_else))
            == "77249716bd1277d6dc434ccba321de5ad16ee5e88e801b9e186f64a46aac666f")
