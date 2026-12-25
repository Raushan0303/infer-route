"""Anthropic adapter: OpenAI chat-completions in, Claude Messages API out, on the official SDK.

The translation is two pure steps, so each can be tested without a network:
build_params() turns an InferRouteRequest into Messages API parameters, and
translate_reply() turns the final Message back into an InferRouteResponse.

The SDK client runs with max_retries=0: InferRoute's FailoverChain owns
retries, and a second retry loop underneath it would multiply attempts.
The one request sent again here is one the server never read: it closed a
kept connection as the request arrived (_message_stream). Calls stream
internally and wait for get_final_message(), so a long reply never trips an
HTTP read timeout while the model is still writing.
stream() is the same call read event by event: StreamTranslator turns the
Messages API events into provider-neutral ones, and the reply at its end
comes from translate_reply(), exactly as complete() would return it.
"""
import asyncio
import contextlib
import copy
import json
import re
import time
from collections.abc import AsyncIterator
from contextvars import ContextVar

import anthropic
import httpx2
import jsonschema
# The API version this SDK release sends in `anthropic-version`. Private, but
# it is the exact value on the wire, and it decides which fields exist.
from anthropic._constants import ANTHROPIC_API_VERSION as SDK_API_VERSION
from anthropic.lib.streaming import BetaAsyncMessageStream

from app.adapters.base import upstream_headers
from app.adapters.errors import ProviderError, ProviderUnreachable, parse_retry_after, redact, status_for_error_type
from app.adapters.exchange import Exchange, note_resent, observe_answer_bytes
from app.resilience.billable_attempts import report_cancelled_attempt
from app.adapters.stream_events import (
    RefusalDelta,
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
)
from app.gateway.models import (
    FunctionCall,
    ImagePart,
    InferRouteMessage,
    InferRouteRequest,
    InferRouteResponse,
    InferRouteUsage,
    ModelUsage,
    NamedToolChoice,
    TextPart,
    ToolCall,
)

# Sampling parameters (temperature/top_p/top_k): on API version 2026-10-21 and
# later they are a 400 on every model, even at their defaults
# (claude-api skill, shared/api-version-migration.md, change 1). On
# 2023-06-01 only these older families accept them: Opus 4.7+ and the 5.x
# family reject them, Sonnet 5.5 / Haiku 5.5 reject non-default values.
SAMPLING_REMOVED_IN = "2026-10-21"
_SAMPLING_FAMILIES = (
    "claude-3", "claude-haiku-4-5", "claude-sonnet-4-",
    "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2", "claude-opus-4-5", "claude-opus-4-6",
)


def accepts_sampling(model: str, api_version: str = SDK_API_VERSION) -> bool:
    if api_version >= SAMPLING_REMOVED_IN:
        return False
    return model.startswith(_SAMPLING_FAMILIES)


# Server-side refusal fallbacks (shared/model-migration.md): recommended for
# every caller of these models. Claude Haiku 5.5 has none ("don't add the
# fallbacks parameter to its requests"), so it is not listed.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_FAMILIES = (
    "claude-opus-5", "claude-sonnet-5-5",
    "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
)


def offers_server_fallback(model: str) -> bool:
    return model.startswith(_FALLBACK_FAMILIES)


# Where "fallbacks": "default" can send a declined request, so what else may
# bill for it (shared/model-migration.md: the permitted targets are Claude
# Opus 4.8 and Claude Opus 5; Claude Sonnet 5.5 falls back to Claude Sonnet 5).
_FALLBACK_TARGETS = ("claude-opus-4-8", "claude-opus-5")
_SONNET_5_5_FALLBACK_TARGETS = ("claude-sonnet-5",)


def server_fallback_targets(model: str) -> tuple[str, ...]:
    if not offers_server_fallback(model):
        return ()
    if model.startswith("claude-sonnet-5-5"):
        return _SONNET_5_5_FALLBACK_TARGETS
    return _FALLBACK_TARGETS


# Message shapes that only some models accept (claude-api skill). A request
# a model would refuse is caught here, before a paid call, as UNSUPPORTED:
# another provider may take it, and a pinned caller gets a 400 saying why.

# A role "system" message inside `messages` (shared/prompt-caching.md,
# "Mid-conversation system messages"). Not Claude Sonnet 5, nor older models.
_MID_CONVERSATION_SYSTEM_FAMILIES = (
    "claude-opus-5", "claude-opus-4-8", "claude-fable-5", "claude-mythos-5",
    "claude-sonnet-5-5", "claude-haiku-5-5",
)
# A trailing assistant message, read as a prefill to continue from. Opus 4.6+,
# Sonnet 4.6+, the 5.x family and Haiku 5.5 return a 400 for one
# (shared/error-codes.md: "end messages with a user turn").
_PREFILL_FAMILIES = (
    "claude-3", "claude-haiku-4-5", "claude-sonnet-4-0", "claude-sonnet-4-2", "claude-sonnet-4-5",
    "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2", "claude-opus-4-5",
)
# tool_choice "any" / "tool" (shared/error-codes.md: 'tool_choice: type "tool"
# and "any" are not supported for this model.').
_NO_FORCED_TOOL_FAMILIES = (
    "claude-opus-5-5", "claude-sonnet-5-5",
    "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
)


def accepts_mid_conversation_system(model: str) -> bool:
    return model.startswith(_MID_CONVERSATION_SYSTEM_FAMILIES)


def accepts_prefill(model: str) -> bool:
    return model.startswith(_PREFILL_FAMILIES)


def accepts_forced_tool_choice(model: str) -> bool:
    return not model.startswith(_NO_FORCED_TOOL_FAMILIES)


# The documented fallback for an operator instruction a model cannot take as
# a mid-conversation system message: text in the user turn.
_SYSTEM_REMINDER = "<system-reminder>\n{}\n</system-reminder>"


# Claude stop_reason -> OpenAI finish_reason. model_context_window_exceeded is
# "the output was cut off", which is what "length" tells the caller. Anything
# not listed (pause_turn, server_timeout, ...) becomes "stop", with the raw
# value kept in x_routing.stop_reason. schema_enforcement_failed never gets
# here: translate_reply() refuses that reply.
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

# Stop reasons that cut the reply off at a token limit, possibly inside its last block.
_CUT_OFF = frozenset({"max_tokens", "model_context_window_exceeded"})

# OpenAI reasoning_effort values Claude has an equivalent for.
_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})

_DATA_URL = re.compile(r"data:(?P<media>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)", re.DOTALL)
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})

# Failures while the reply was awaited: the request had gone out, so Claude
# may have run it, and billed it (ProviderError.no_answer). The SDK raises
# them as APITimeoutError or APIConnectionError, with the httpx2 error as the
# cause; a connect, write or pool failure comes before anything was sent.
# Two exceptions, told apart by the connection's history (Exchange): a kept
# connection the server closed as the request arrived, without reading it
# (Exchange.closed_unread), and an answer whose head is not HTTP (unreadable,
# not still running).
_UNANSWERED = (httpx2.ReadTimeout, httpx2.ReadError, httpx2.RemoteProtocolError)
_CLOSED = (httpx2.ReadError, httpx2.RemoteProtocolError)  # the connection closed under the request

# The call's Exchange, for the request hook to attach to the request the SDK
# builds: the SDK takes no request extensions of its own.
_EXCHANGE: ContextVar[Exchange | None] = ContextVar("inferroute_anthropic_exchange", default=None)


def _caused_by(exc: BaseException, kinds: tuple[type[BaseException], ...]) -> bool:
    cause = exc.__cause__
    while cause is not None:
        if isinstance(cause, kinds):
            return True
        cause = cause.__cause__
    return False


def _went_unanswered(exc: BaseException) -> bool:
    return _caused_by(exc, _UNANSWERED)


async def _attach_exchange(request: httpx2.Request) -> None:
    """Request hook: the request reports its steps to the call's Exchange, when there is one."""
    exchange = _EXCHANGE.get()
    if exchange is not None:
        request.extensions.update(exchange.extensions)


def _traced(client: httpx2.AsyncClient) -> httpx2.AsyncClient:
    """`client`, every request it sends reporting its steps to the current call's Exchange (a hook added in place).

    Its connections also report each byte of an answer head (observe_answer_bytes).
    """
    hooks = client.event_hooks
    if _attach_exchange not in hooks["request"]:
        client.event_hooks = {**hooks, "request": [*hooks["request"], _attach_exchange]}
    return observe_answer_bytes(client)


def _sdk_base_url(base_url: str) -> str:
    # The SDK appends /v1/messages itself; the old raw-HTTP adapter was
    # configured with ".../v1" and posted to "/messages".
    base_url = base_url.rstrip("/")
    return base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url


def _place_system_messages(turns: list[dict], *, native: bool) -> list[dict]:
    """Later system messages put where Claude accepts them.

    A role "system" message in `messages` must follow a user turn and be the
    last message or come right before an assistant turn, and only some models
    take one at all (shared/prompt-caching.md, "Mid-conversation system
    messages"). Where it cannot stand, its text goes into a user turn as a
    <system-reminder> block, the documented fallback: at the end of the user
    turn it follows, else into the next user turn after its tool results
    (tool_result blocks must come first), else into a user turn of its own.
    """
    placed: list[dict] = []
    waiting: list[str] = []  # reminders with no user turn before them, for the next one
    for index, turn in enumerate(turns):
        if turn["role"] != "system":
            if waiting and turn["role"] == "user":
                _add_reminders(turn, waiting, at_end=False)
            elif waiting:
                placed.append({"role": "user", "content": _reminder_blocks(waiting)})
            waiting = []
            placed.append(turn)
            continue
        previous = placed[-1]["role"] if placed else None
        following = next((t["role"] for t in turns[index + 1:] if t["role"] != "system"), None)
        if previous == "system":
            placed[-1]["content"] += "\n\n" + turn["content"]  # consecutive system messages, one block
        elif native and previous == "user" and following in (None, "assistant"):
            placed.append(turn)
        elif previous == "user":
            _add_reminders(placed[-1], [turn["content"]], at_end=True)
        else:
            waiting.append(turn["content"])
    if waiting:
        placed.append({"role": "user", "content": _reminder_blocks(waiting)})
    return placed


def _reminder_blocks(texts: list[str]) -> list[dict]:
    return [{"type": "text", "text": _SYSTEM_REMINDER.format(text)} for text in texts]


def _add_reminders(turn: dict, texts: list[str], *, at_end: bool) -> None:
    content = turn["content"]
    blocks = list(content) if isinstance(content, list) else [{"type": "text", "text": content}]
    position = len(blocks) if at_end else _after_tool_results(blocks)
    blocks[position:position] = _reminder_blocks(texts)
    turn["content"] = blocks


def _after_tool_results(blocks: list[dict]) -> int:
    """The position just after a user turn's leading tool_result blocks."""
    for position, block in enumerate(blocks):
        if block.get("type") != "tool_result":
            return position
    return len(blocks)


class AnthropicAdapter:

    def __init__(
        self,
        base_url: str,
        api_key: str,
        max_connections: int = 100,
        connect_timeout: int = 10,
        read_timeout: int = 120,
        provider_id: str = "anthropic",
        model: str = "claude-sonnet-5-5",
        model_mapping: dict | None = None,
        *,
        http_client: httpx2.AsyncClient | None = None,
        prompt_caching: bool = True,
        refusal_fallbacks: bool = True,
        default_max_tokens: int = 16000,
    ):
        self._provider_id = provider_id
        self._model = model
        self._model_mapping = model_mapping or {}
        self._api_key = api_key
        self._prompt_caching = prompt_caching
        self._refusal_fallbacks = refusal_fallbacks
        self._default_max_tokens = default_max_tokens
        timeout = anthropic.Timeout(read_timeout, connect=connect_timeout, write=30, pool=5)
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            base_url=_sdk_base_url(base_url),
            max_retries=0,
            timeout=timeout,
            http_client=_traced(http_client or anthropic.DefaultAsyncHttpxClient(
                timeout=timeout, limits=httpx2.Limits(max_connections=max_connections),
            )),
            # The gateway propagates its own traceparent; the SDK's spans would
            # replace it with theirs and add a second, unexported trace.
            open_telemetry=False,
        )

    @property
    def default_model(self) -> str:
        return self._model

    # Two hints for budget reservations (app/budget/estimate.py): the most
    # one call to this adapter can bill for.

    @property
    def default_max_tokens(self) -> int:
        """The output cap sent when a request sets none."""
        return self._default_max_tokens

    def server_fallback_models(self, requested: str) -> tuple[str, ...]:
        """Models that may also bill for `requested`: a declined attempt bills, then its fallback does."""
        if not self._refusal_fallbacks:
            return ()
        return server_fallback_targets(self.resolve_model(requested))

    def resolve_model(self, requested: str) -> str:
        """Gateway aliases ("auto", "default") become this provider's configured model.

        An explicit claude-* name passes through unchanged: a pinned request is
        served by exactly the model it names, or fails.
        """
        if requested in self._model_mapping:
            return self._model_mapping[requested]
        if requested.startswith("claude-"):
            return requested
        return self._model

    # ------------------------------------------------------------------
    # Request translation
    # ------------------------------------------------------------------

    def build_params(self, request: InferRouteRequest) -> tuple[dict, list[str]]:
        """Messages API parameters for `request`, plus the request fields left out.

        Raises ProviderError (UNSUPPORTED, 400) for a field that would change
        the answer but has no Claude equivalent.
        """
        model = self.resolve_model(request.model)
        system, messages = self._translate_messages(request.messages, model)
        params: dict = {
            "model": model,
            "max_tokens": request.output_cap or self._default_max_tokens,
            "messages": messages,
        }
        if system:
            params["system"] = system
        if request.stop:
            params["stop_sequences"] = request.stop
        if request.user:
            params["metadata"] = {"user_id": request.user}
        self._add_tools(params, request, model)
        output_config = self._output_config(request)
        if output_config:
            params["output_config"] = output_config
        self._reject_unsupported(request)
        dropped = self._add_sampling(params, request, model)
        if any(m.name for m in request.messages):
            dropped.append("messages.name")
        if self._prompt_caching:
            # Automatic caching: the API places the breakpoint on the last
            # cacheable block, so every agent turn reuses the previous prefix.
            params["cache_control"] = {"type": "ephemeral"}
        if self._refusal_fallbacks and offers_server_fallback(model):
            params["fallbacks"] = "default"
            params["betas"] = [FALLBACK_BETA]
        return params, dropped

    def _translate_messages(self, messages: list[InferRouteMessage], model: str) -> tuple[str, list[dict]]:
        system_parts: list[str] = []
        translated: list[dict] = []
        leading = True  # system/developer messages before the first turn become `system`
        tool_results: list[dict] | None = None  # the open user message of tool_result blocks

        for index, message in enumerate(messages):
            if message.role in ("system", "developer"):
                if leading:
                    system_parts.append(message.text)
                elif message.text:
                    # A later system message keeps its place for now;
                    # _place_system_messages() decides how Claude gets it. It
                    # does not close the open tool results: a system message
                    # between two tool messages must not split their user turn.
                    translated.append({"role": "system", "content": message.text})
                continue
            leading = False

            if message.role == "tool":
                block = {"type": "tool_result", "tool_use_id": message.tool_call_id}
                if message.text:
                    block["content"] = message.text
                if tool_results is None:
                    # Consecutive tool messages answer one assistant turn:
                    # Claude wants all their results in one user message.
                    tool_results = []
                    translated.append({"role": "user", "content": tool_results})
                tool_results.append(block)
                continue
            tool_results = None

            if message.role == "assistant":
                blocks = self._assistant_blocks(message, index)
                if blocks:  # an empty assistant turn is a 400 upstream and carries nothing
                    translated.append({"role": "assistant", "content": blocks})
            else:
                translated.append({"role": "user", "content": self._user_content(message, index)})
        turns = _place_system_messages(translated, native=accepts_mid_conversation_system(model))
        self._check_turns(turns, model)
        return "\n\n".join(p for p in system_parts if p), turns

    def _check_turns(self, turns: list[dict], model: str) -> None:
        """Refuse conversation shapes Claude returns a 400 for (OpenAI takes all of them)."""
        if not turns:
            raise ProviderError.unsupported(
                self._provider_id, "Claude models need a user message; this conversation has only system messages",
                param="messages")
        if turns[0]["role"] != "user":
            raise ProviderError.unsupported(
                self._provider_id, "Claude models need the conversation to start with a user message, "
                "after any system messages", param="messages")
        if turns[-1]["role"] == "assistant" and not accepts_prefill(model):
            raise ProviderError.unsupported(
                self._provider_id, f"the conversation ends with an assistant message, which {model} reads as a "
                "prefill and refuses; end it with a user message", param="messages")

    def _user_content(self, message: InferRouteMessage, index: int) -> str | list[dict]:
        if isinstance(message.content, str):
            content: str | list[dict] = message.content
            has_text = bool(content.strip())
        else:
            content = []
            for part_index, part in enumerate(message.content or []):
                if isinstance(part, TextPart):
                    if part.text.strip():  # Claude refuses a text block with no visible text
                        content.append({"type": "text", "text": part.text})
                elif isinstance(part, ImagePart):
                    content.append(self._image_block(part.image_url.url, f"messages[{index}].content[{part_index}]"))
            has_text = bool(content)
        if not has_text:
            raise ProviderError.unsupported(
                self._provider_id, "Claude models refuse a user message with no content",
                param=f"messages[{index}].content", code="invalid_value")
        return content

    def _image_block(self, url: str, param: str) -> dict:
        match = _DATA_URL.fullmatch(url)
        if match:
            if match["media"] not in _IMAGE_TYPES:
                raise ProviderError.unsupported(
                    self._provider_id, f"image type {match['media']} is not supported; use jpeg, png, gif or webp",
                    param=param)
            return {"type": "image", "source": {"type": "base64", "media_type": match["media"], "data": match["data"]}}
        if url.startswith(("https://", "http://")):
            return {"type": "image", "source": {"type": "url", "url": url}}
        raise ProviderError.unsupported(self._provider_id, "image_url must be an http(s) URL or a base64 data URL",
                                   param=param)

    def _assistant_blocks(self, message: InferRouteMessage, index: int) -> list[dict]:
        blocks: list[dict] = []
        if message.text:
            blocks.append({"type": "text", "text": message.text})
        for call_index, call in enumerate(message.tool_calls or []):
            blocks.append({
                "type": "tool_use",
                "id": call.id,
                "name": call.function.name,
                "input": self._tool_input(call, f"messages[{index}].tool_calls[{call_index}].function.arguments"),
            })
        return blocks

    def _tool_input(self, call: ToolCall, param: str) -> dict:
        raw = call.function.arguments.strip()
        if not raw:
            return {}
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            raise ProviderError.unsupported(self._provider_id, "tool call arguments are not valid JSON",
                                       param=param, code="invalid_value") from None
        if not isinstance(value, dict):
            raise ProviderError.unsupported(self._provider_id, "tool call arguments must be a JSON object",
                                       param=param, code="invalid_value")
        return value

    def _add_tools(self, params: dict, request: InferRouteRequest, model: str) -> None:
        if not request.tools:
            return
        tools = []
        for tool in request.tools:
            schema = tool.function.parameters or {"type": "object", "properties": {}}
            spec: dict = {
                "name": tool.function.name,
                # A strict tool's input is enforced like an output schema, so
                # it needs the same rewrite (see _enforceable_schema).
                "input_schema": self._enforceable_schema(schema, f"tools[{len(tools)}].function.parameters")
                if tool.function.strict else schema,
            }
            if tool.function.description:
                spec["description"] = tool.function.description
            if tool.function.strict is not None:
                spec["strict"] = tool.function.strict
            tools.append(spec)
        params["tools"] = tools

        choice = request.tool_choice
        if choice == "none":
            params["tool_choice"] = {"type": "none"}
            return
        forced = choice == "required" or isinstance(choice, NamedToolChoice)
        if forced and not accepts_forced_tool_choice(model):
            # Never rewritten to "auto": that would let the model skip the call
            # the caller demanded. Another provider may honour it.
            raise ProviderError.unsupported(
                self._provider_id, f"{model} does not support forcing a tool call (tool_choice required or a "
                "named function); use tool_choice auto, or a model that supports it", param="tool_choice")
        if choice == "required":
            tool_choice: dict = {"type": "any"}
        elif isinstance(choice, NamedToolChoice):
            tool_choice = {"type": "tool", "name": choice.function.name}
        else:
            tool_choice = {"type": "auto"}
        if request.parallel_tool_calls is False:
            tool_choice["disable_parallel_tool_use"] = True
        if choice is not None or request.parallel_tool_calls is False:
            params["tool_choice"] = tool_choice

    def _output_config(self, request: InferRouteRequest) -> dict:
        config: dict = {}
        response_format = request.response_format
        if response_format is not None and response_format.type == "json_object":
            # Claude's structured outputs need a schema; "any JSON object" has no
            # honest equivalent, and prompting for JSON would be a silent rewrite.
            raise ProviderError.unsupported(
                self._provider_id, "response_format json_object is not supported for Claude models; "
                "send json_schema with a schema", param="response_format")
        if response_format is not None and response_format.type == "json_schema":
            schema = response_format.json_schema.schema_
            if not schema:
                raise ProviderError.unsupported(self._provider_id, "json_schema needs a schema",
                                           param="response_format.json_schema.schema",
                                           code="missing_required_parameter")
            config["format"] = {"type": "json_schema",
                                "schema": self._enforceable_schema(schema, "response_format.json_schema.schema")}
        if request.reasoning_effort is not None:
            if request.reasoning_effort not in _EFFORTS:
                raise ProviderError.unsupported(
                    self._provider_id, f"reasoning_effort {request.reasoning_effort!r} has no Claude equivalent; "
                    "use low, medium, high, xhigh or max", param="reasoning_effort")
            config["effort"] = request.reasoning_effort
        return config

    def _enforceable_schema(self, schema: dict, param: str) -> dict:
        """`schema` rewritten into the JSON Schema subset Claude enforces.

        Claude enforces every output schema and strict tool schema with a
        grammar, and refuses what the grammar cannot express: objects without
        additionalProperties false, minLength, minimum and the like
        (shared/tool-use-concepts.md, JSON Schema limitations). OpenAI takes
        those keywords. The SDK's transform_schema() makes the schema
        enforceable and moves each keyword it drops into a description, so
        the model still reads it; for a strict schema, check_strict_reply()
        then holds the reply to the schema as written, as the SDK does.
        """
        try:
            return anthropic.transform_schema(copy.deepcopy(schema))
        except (TypeError, ValueError) as exc:
            raise ProviderError.unsupported(self._provider_id, f"this JSON schema cannot be used with Claude "
                                            f"models: {exc}", param=param, code="invalid_value") from None

    def check_strict_reply(self, reply: InferRouteResponse, request: InferRouteRequest) -> None:
        """Raise when a finished reply breaks a strict schema the caller sent.

        The grammar enforces only the rewritten schema, so a keyword moved
        into a description (minLength, maximum, ...) is checked here. A strict
        schema is a promise that the reply matches it; a reply that does not
        is refused as an unusable answer, never handed on.
        """
        if reply.finish_reason not in ("stop", "tool_calls"):
            return  # a cut-off or declined reply already tells the caller not to trust it
        violation = None
        response_format = request.response_format
        if reply.content is not None and response_format is not None and response_format.type == "json_schema" \
                and response_format.json_schema.strict and response_format.json_schema.schema_:
            violation = _schema_violation(response_format.json_schema.schema_, reply.content)
        strict_tools = {tool.function.name: tool.function.parameters or {"type": "object"}
                        for tool in request.tools or () if tool.function.strict}
        calls = [call for call in reply.tool_calls or () if call.function.name in strict_tools]
        for call in calls:
            violation = violation or _schema_violation(strict_tools[call.function.name], call.function.arguments)
        if violation is not None:
            raise ProviderError.unusable_reply(
                self._provider_id, f"the reply broke the strict JSON schema it was asked for ({violation}) "
                "and was discarded", code="schema_validation_failed", billed=reply)

    def _reject_unsupported(self, request: InferRouteRequest) -> None:
        for field in ("seed", "frequency_penalty", "presence_penalty"):
            if getattr(request, field) is not None:
                raise ProviderError.unsupported(self._provider_id, f"{field} is not supported for Claude models",
                                           param=field)

    def _add_sampling(self, params: dict, request: InferRouteRequest, model: str) -> list[str]:
        sampling = {name: getattr(request, name) for name in ("temperature", "top_p")
                    if getattr(request, name) is not None}
        if not sampling:
            return []
        if accepts_sampling(model):
            # The SDK's typed parameters no longer include sampling fields.
            params["extra_body"] = sampling
            return []
        # The model would 400 on them: leave them out and say so in x_routing.
        return sorted(sampling)

    # ------------------------------------------------------------------
    # Calls
    # ------------------------------------------------------------------

    async def complete(self, request: InferRouteRequest, extra_headers: dict = None) -> InferRouteResponse:
        start = time.monotonic()
        params, dropped = self.build_params(request)
        try:
            async with self._message_stream(params, extra_headers) as stream:
                message = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise self._provider_error(exc, params["model"]) from None
        latency_ms = (time.monotonic() - start) * 1000
        reply = translate_reply(message, self._provider_id, latency_ms, requested_model=params["model"],
                                dropped_params=dropped)
        self.check_strict_reply(reply, request)
        return reply

    async def stream(self, request: InferRouteRequest, extra_headers: dict = None) -> AsyncIterator[StreamEvent]:
        """The reply as provider-neutral stream events (app/adapters/stream_events.py).

        The same call as complete(), read event by event: text is passed on as
        it arrives, and the last event carries the reply translate_reply()
        makes of the final message, so a stream and a plain call agree on
        usage, cost, the answering model, the finish reason and the text (a
        stream that cannot end with the reply's text ends with an error:
        StreamTranslator).
        """
        start = time.monotonic()
        params, dropped = self.build_params(request)
        translator = StreamTranslator(self._provider_id)
        try:
            async with self._message_stream(params, extra_headers) as stream:
                async for event in stream:
                    for translated in translator.feed(event):
                        yield translated
                message = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise self._provider_error(exc, params["model"]) from None
        except ValueError:
            # The SDK's accumulator raises ValueError on tool input it cannot parse.
            raise ProviderError.unavailable(self._provider_id, "unreadable reply from Anthropic") from None
        if message.stop_reason is None:
            raise ProviderError.unavailable(self._provider_id, "the stream ended before the reply finished")
        reply = translate_reply(message, self._provider_id, (time.monotonic() - start) * 1000,
                                requested_model=params["model"], dropped_params=dropped)
        # Before the held tool calls go out: a reply that breaks a strict
        # schema ends the stream with an error instead.
        self.check_strict_reply(reply, request)
        for translated in translator.finish(reply):
            yield translated

    @contextlib.asynccontextmanager
    async def _message_stream(self, params: dict,
                              extra_headers: dict | None) -> AsyncIterator[BetaAsyncMessageStream]:
        """The SDK's message stream for `params`, entered once the response headers are in.

        When the server closed a kept connection as the request arrived,
        without reading it (Exchange.closed_unread), the request goes out
        once more: nothing ran, so sending it again cannot bill twice. Doing
        it here means the caller never sees the race, and no breaker is
        blamed for an idle connection. A close that came later may have
        followed a run: it is not sent again. A failure to open the stream
        comes out as a ProviderError; a failure while the stream is read, as
        the SDK raised it.
        """
        headers = upstream_headers(extra_headers)
        resent = False
        while True:
            exchange = Exchange()
            manager = self._client.beta.messages.stream(**params, extra_headers=headers)
            token = _EXCHANGE.set(exchange)
            try:
                stream = await manager.__aenter__()
                break
            except anthropic.APIConnectionError as exc:
                if not (_caused_by(exc, _CLOSED) and exchange.closed_unread):
                    raise self._provider_error(exc, params["model"], exchange) from None
                if resent:
                    raise ProviderUnreachable(self._provider_id, "Anthropic closed the connection twice "
                                              "before reading the request") from None
                resent = True
                note_resent(self._provider_id)
            except asyncio.CancelledError:
                if exchange.sent_at is not None:  # it went out: Claude may run it, and bill it
                    report_cancelled_attempt(self._provider_id, params["model"])
                raise
            finally:
                _EXCHANGE.reset(token)
        try:
            yield stream
        except asyncio.CancelledError:
            # The answer's head was in. Once a stream has been handed to the
            # gateway's stream accounting, nobody collects this any more, and
            # that accounting books the call.
            report_cancelled_attempt(self._provider_id, params["model"])
            raise
        finally:
            await manager.__aexit__(None, None, None)

    def _provider_error(self, exc: anthropic.AnthropicError, model: str,
                        exchange: Exchange | None = None) -> ProviderError:
        if isinstance(exc, anthropic.APIStatusError):
            status = exc.status_code
            if status < 400:
                # An error event inside a 200 stream: its type carries the status.
                status = status_for_error_type(exc.type)
            message = redact(exc.api_message or str(exc), self._api_key)
            retry_after = parse_retry_after(exc.response.headers.get("retry-after")) if status == 429 else None
            return ProviderError.from_status(self._provider_id, status, message, error_type=exc.type,
                                             code=exc.error_code, retry_after_s=retry_after)
        if isinstance(exc, anthropic.APIConnectionError) and _went_unanswered(exc):
            if isinstance(exc, anthropic.APITimeoutError):
                return ProviderError.no_answer(self._provider_id, "timed out waiting for Anthropic", model=model)
            if exchange is not None and exchange.unreadable:
                # The answer came and is not HTTP: Claude is not still on the
                # request, and it is as unreadable as any other reply we cannot parse.
                return ProviderError.unavailable(self._provider_id, "unreadable reply from Anthropic")
            return ProviderError.no_answer(self._provider_id, "the connection to Anthropic dropped while waiting "
                                           "for its reply", model=model, status=502)
        if isinstance(exc, anthropic.APITimeoutError):
            return ProviderError.unavailable(self._provider_id, "timed out waiting for Anthropic", status=504)
        if isinstance(exc, anthropic.APIConnectionError):
            return ProviderError.unavailable(self._provider_id, "could not reach Anthropic")
        return ProviderError.unavailable(self._provider_id, "unreadable reply from Anthropic")

    async def health_check(self) -> bool:
        # The Models API is free; a health check must never send a billed message.
        try:
            await self._client.models.list(limit=1)
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.close()


# ----------------------------------------------------------------------
# Reply translation
# ----------------------------------------------------------------------


def _schema_violation(schema: dict, text: str) -> str | None:
    """Which rule of `schema` the JSON document `text` breaks, or None when it matches.

    Named by its place in the schema ("properties/answer/maxLength"), which
    the caller wrote. Never by the reply's own text: jsonschema's message
    quotes the value, and a key can be the model's (additionalProperties), so
    an error would hand out part of an answer that is discarded.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return "not valid JSON"
    try:
        validator = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)(schema)
        error = jsonschema.exceptions.best_match(validator.iter_errors(value))
    except jsonschema.exceptions.SchemaError:
        return None  # a schema the validator cannot read: the grammar's check is all there is
    if error is None:
        return None
    rule = "/".join(str(part) for part in error.absolute_schema_path) or error.validator
    return f"it fails the schema's {rule}"


def _usage(model: str, entry, inference_geo: str | None = None) -> ModelUsage:
    cache_read = getattr(entry, "cache_read_input_tokens", None) or 0
    cache_write = getattr(entry, "cache_creation_input_tokens", None) or 0
    return ModelUsage(
        model=model,
        # Claude's input_tokens excludes cached tokens; OpenAI's prompt_tokens
        # includes them, and that is what callers budget on.
        input_tokens=(entry.input_tokens or 0) + cache_read + cache_write,
        output_tokens=entry.output_tokens or 0,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        # Where the call ran: US-only inference is billed at a premium. Only
        # the top-level usage says; it covers every attempt of the request.
        inference_geo=inference_geo or getattr(entry, "inference_geo", None),
    )


def _billed_usage(message, requested_model: str) -> list[ModelUsage] | None:
    """Per-model usage when a server-side fallback answered, else None.

    After a fallback, top-level usage covers only the attempt that produced the
    reply; usage.iterations lists every attempt, each billed at its own model's
    rates (shared/model-migration.md, "Billing").
    """
    iterations = getattr(message.usage, "iterations", None) or []
    if not any(entry.type == "fallback_message" for entry in iterations):
        return None
    geo = getattr(message.usage, "inference_geo", None)
    return [
        _usage(getattr(entry, "model", None) or requested_model, entry, geo)
        for entry in iterations
        if entry.type in ("message", "fallback_message")
    ]


def _sum_usage(parts: list[ModelUsage]) -> InferRouteUsage:
    return InferRouteUsage(
        input_tokens=sum(p.input_tokens for p in parts),
        output_tokens=sum(p.output_tokens for p in parts),
        cache_read_tokens=sum(p.cache_read_tokens for p in parts),
        cache_write_tokens=sum(p.cache_write_tokens for p in parts),
        inference_geo=parts[0].inference_geo if parts else None,
    )


def _without_cut_off_tool_call(blocks: list, stop_reason: str | None) -> list:
    """`blocks` less a tool_use block that the token limit cut off.

    Its input is what a tolerant partial-JSON parse recovered: it parses, but
    it is not the call the model meant, so it must not run (shared/
    tool-use-concepts.md: check stop_reason max_tokens when a tool_use block
    is present). Only the last block can be cut off; every block before it
    closed first. A block the API flags incomplete (content_block_stop
    .incomplete) the SDK has already left out of content; this also covers
    one it does not flag.
    """
    if stop_reason in _CUT_OFF and blocks and blocks[-1].type == "tool_use":
        return blocks[:-1]
    return blocks


def translate_reply(message, provider_id: str, latency_ms: float, *, requested_model: str,
                    dropped_params: list[str] | None = None) -> InferRouteResponse:
    stop_reason = message.stop_reason
    billed = _billed_usage(message, requested_model)
    usage = _sum_usage(billed) if billed else InferRouteUsage(**_usage(message.model, message.usage).model_dump(
        exclude={"model"}))
    if stop_reason == "schema_enforcement_failed":
        # The output broke the requested schema (response_format json_schema
        # or a strict tool). The API's instruction: discard the response and
        # do not run its tool calls. So it is no answer at all, but a billed one.
        raise ProviderError.unusable_reply(
            provider_id, "the reply did not match the requested JSON schema and was discarded",
            code="schema_enforcement_failed",
            billed=InferRouteResponse(id=message.id, model=message.model, usage=usage, provider=provider_id,
                                      latency_ms=latency_ms, stop_reason=stop_reason, billed_usage=billed))
    blocks = _without_cut_off_tool_call(list(message.content or []), stop_reason)
    # Blocks before the last fallback block belong to a model that declined.
    # Its text stays (the fallback model continues from it), but its tool
    # calls were never completed and must not run.
    last_fallback = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
    text = "".join(b.text for b in blocks if b.type == "text")
    tool_calls = [
        ToolCall(id=b.id, function=FunctionCall(name=b.name, arguments=json.dumps(b.input)))
        for i, b in enumerate(blocks) if b.type == "tool_use" and i > last_fallback
    ]

    finish_reason = _FINISH_REASONS.get(stop_reason or "end_turn", "stop")
    refusal = refusal_category = None
    if finish_reason == "content_filter":
        # A declined reply's partial output is discarded, never acted on.
        details = getattr(message, "stop_details", None)
        refusal = getattr(details, "explanation", None) or "The model declined to answer."
        refusal_category = getattr(details, "category", None)
        text, tool_calls = "", []

    fallback_from = next((b.from_.model for b in blocks if b.type == "fallback"), None)
    if billed and fallback_from is None:
        fallback_from = requested_model  # a sticky fallback turn carries no block

    return InferRouteResponse(
        id=message.id,
        content=text or None,
        model=message.model,
        usage=usage,
        provider=provider_id,
        latency_ms=latency_ms,
        tool_calls=tool_calls or None,
        finish_reason=finish_reason,
        stop_reason=stop_reason,
        refusal=refusal,
        refusal_category=refusal_category,
        billed_usage=billed,
        fallback_from=fallback_from,
        dropped_params=dropped_params or [],
    )


# ----------------------------------------------------------------------
# Stream translation
# ----------------------------------------------------------------------


class StreamTranslator:
    """Messages API stream events in, provider-neutral stream events out.

    Text goes out as it arrives, and the text a stream sends is the reply's
    text: what complete() returns for the same events, and what the gateway
    logs and bills. A block that closes with `incomplete: true` is left out
    of the reply ("because the response stopped or a fallback model took
    over before the block was complete", anthropic 2.25.0), but what was sent
    of it cannot be taken back. Until the reply catches up with the client,
    each piece of text is checked against what the client already has: text
    given back (the API flags it `replayed` when the next block continues
    the withdrawn one) is not sent twice, and only what is new goes out. A
    reply that goes another way (a fallback model started over), or that
    ends without the withdrawn text, ends the stream with an error instead
    (code streamed_text_withdrawn): the client would otherwise finish with a
    reply that is not the model's, and send it back as its history. A
    refusal is the one reply allowed to differ: it ends with a refusal delta
    and finish_reason content_filter, which tells the caller not to act on
    what it read.

    Tool calls are held until the message ends, because only then is it
    known which of them may run: a later fallback block voids the tool_use
    blocks before it, a refusal voids all of them, an incomplete block is
    dropped, and an OpenAI stream cannot take back a tool call it has sent.
    Callers act on tool calls only after the finish reason anyway, so
    holding them costs no time.
    """

    def __init__(self, provider_id: str) -> None:
        self._provider_id = provider_id
        self._tool_at: dict[int, str] = {}  # block index -> id of the tool_use block open there
        self._pieces: dict[str, list[str]] = {}  # tool_use id -> its input JSON, as the model wrote it
        self._open_text = ""  # the text of the block open now, as the reply has it
        # Text the client has and the reply does not, since a block the client
        # saw part of was withdrawn. "" while the two agree, as they almost always do.
        self._ahead = ""
        self._sent: list[str] = []  # every piece of text sent

    def feed(self, event) -> list[StreamEvent]:
        """The events one SDK stream event becomes. The SDK's derived events (text, input_json, ...) are skipped.

        Raises ProviderError when the reply leaves out text already sent and does not give it back.
        """
        if event.type == "message_start":
            message = event.message
            usage = InferRouteUsage(**_usage(message.model, message.usage).model_dump(exclude={"model"}))
            return [StreamStart(response_id=message.id, model=message.model, usage=usage)]
        if event.type == "content_block_start":
            return self._open_block(event.index, event.content_block)
        if event.type == "content_block_delta":
            return self._delta(event)
        if event.type == "content_block_stop" and getattr(event, "incomplete", False):
            # Left out of the reply: the client is now ahead of it by what it has of the block.
            self._ahead, self._open_text = self._open_text + self._ahead, ""
        return []

    def _open_block(self, index: int, block) -> list[StreamEvent]:
        self._open_text = ""
        # A block after an incomplete one reuses its index, so the index is
        # remapped on every start.
        if block.type == "tool_use":
            self._tool_at[index] = block.id
            self._pieces[block.id] = []
            return []
        self._tool_at.pop(index, None)
        # A text block may start with text of its own; the reply keeps it.
        return self._text(block.text) if block.type == "text" and block.text else []

    def _delta(self, event) -> list[StreamEvent]:
        delta = event.delta
        if delta.type == "text_delta":
            return self._text(delta.text) if delta.text else []
        if delta.type == "input_json_delta":
            tool_id = self._tool_at.get(event.index)
            if tool_id is not None and delta.partial_json:
                self._pieces[tool_id].append(delta.partial_json)
        # thinking, signature and citation deltas have no chat-completions field
        return []

    def _text(self, text: str) -> list[StreamEvent]:
        """The part of the reply's next piece of text that the client does not have yet."""
        self._open_text += text
        if self._ahead.startswith(text):
            self._ahead = self._ahead[len(text):]  # given back: the client has it already
            return []
        if not text.startswith(self._ahead):
            raise self._withdrawn()  # the reply went another way: what the client has is not in it
        new, self._ahead = text[len(self._ahead):], ""
        self._sent.append(new)
        return [TextDelta(new)]

    def _withdrawn(self, billed: InferRouteResponse | None = None) -> ProviderError:
        """`billed`: the finished reply, when the stream got that far (its usage is the call's cost)."""
        return ProviderError.unusable_reply(
            self._provider_id,
            "the reply left out text this stream had already sent (a block the provider marked incomplete, "
            "as when a fallback model takes over part-way), and a stream cannot take text back: discard the "
            "text received, and retry, or send the request without stream to get the reply whole",
            code="streamed_text_withdrawn", billed=billed)

    def finish(self, reply: InferRouteResponse) -> list[StreamEvent]:
        """The held tool calls that may run, the refusal if any, and the reply.

        Raises ProviderError instead when the text sent is not the reply's.
        """
        if reply.finish_reason != "content_filter" and "".join(self._sent) != (reply.content or ""):
            raise self._withdrawn(billed=reply)
        events: list[StreamEvent] = []
        for index, call in enumerate(reply.tool_calls or []):
            events.append(ToolCallDelta(index=index, id=call.id, name=call.function.name))
            events.extend(ToolCallDelta(index=index, arguments=piece)
                          for piece in self._argument_pieces(call))
        if reply.refusal:
            events.append(RefusalDelta(reply.refusal))
        events.append(StreamEnd(reply))
        return events

    def _argument_pieces(self, call: ToolCall) -> list[str]:
        """The model's own pieces when they spell the final input, else the input in one piece."""
        pieces = self._pieces.get(call.id, [])
        try:
            if pieces and json.loads("".join(pieces)) == json.loads(call.function.arguments):
                return pieces
        except json.JSONDecodeError:
            pass
        return [call.function.arguments]
