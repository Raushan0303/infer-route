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
import hashlib
import hmac
import json
import logging
import re
import time
import traceback
from collections.abc import AsyncIterator, Iterable
from contextvars import ContextVar

import anthropic
import anyio
import httpx2
# The API version this SDK release sends in `anthropic-version`. Private, but
# it is the exact value on the wire, and it decides which fields exist.
from anthropic._constants import ANTHROPIC_API_VERSION as SDK_API_VERSION
from anthropic.lib.streaming import BetaAsyncMessageStream

from app.adapters.base import Verdict, shows_up, upstream_headers
from app.adapters.errors import (
    OVERLOADED_STATUSES,
    UNWRITABLE_JSON,
    ProviderError,
    ProviderUnreachable,
    error_words,
    is_hosted_api,
    not_connected,
    parse_retry_after,
    redact,
    status_for_error_type,
)
from app.adapters.exchange import (
    Exchange,
    error_status_decides,
    head_decides,
    note_resent,
    note_unread,
    observe_answer_bytes,
)
from app.adapters.pool import DEFAULT_MAX_CONNECTIONS, PROBE_CONNECTIONS, PROBE_POOL_WAIT_S
from app.adapters.schema_check import DEFAULT_LIMIT_S, SchemaChecker, SchemaCheckFailed, SchemaCheckUnavailable
from app.adapters.silence import ClaudeEvents, WentSilent, silence_limit_s
from app.adapters.token_counts import token_count, total_count
from app.core.foreign_text import writable_text
from app.core.open_files import out_of_files
from app.core.per_object import once_per_object
from app.resilience.billable_attempts import report_billable_attempt, report_cancelled_attempt
from app.resilience.timeouts import ReadTimeouts
from app.adapters.stream_events import (
    ReasoningDelta,
    RefusalDelta,
    StillWriting,
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
)
from app.gateway.models import (
    CLAUDE_REASONING_FORMAT,
    CacheControl,
    FunctionCall,
    ImagePart,
    InferRouteMessage,
    InferRouteRequest,
    InferRouteResponse,
    InferRouteUsage,
    ModelUsage,
    NamedToolChoice,
    ReasoningDetail,
    TextPart,
    ToolCall,
)

logger = logging.getLogger("inferroute")

# Rules by model (claude-api skill). tests/adapters/test_claude_model_rules.py holds
# a reviewed row for every Claude model in the catalog, so a model added there
# fails that test until somebody has read what it accepts.
#
# Lines that take no new models (3.x, 4.x) are matched by prefix. The others are
# matched by name (_is_one_of): "claude-opus-5" once lent its rules to
# claude-opus-5-6, and every reasoning_effort "none" to it was a 400 (WIRE-C1).
_NEXT_VERSION = re.compile(r"-\d{1,2}(?!\d)")


def _is_one_of(model: str, names: Iterable[str]) -> bool:
    """Whether `model` is one of `names`, or a dated or suffixed form of one ("claude-opus-5-5-20260801").

    Never a later version of one: "claude-opus-5-6" is not "claude-opus-5".
    """
    return any(model == name or (model.startswith(name + "-") and not _NEXT_VERSION.match(model, len(name)))
               for name in names)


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
# every caller of these models. Each with its permitted fallback targets, so
# every model that "fallbacks": "default" could send a declined request to, and
# that may bill for it too. Each model's own section there names them: the 5.6
# and Fable 5.2 ones as "the permitted fallback targets", Fable 5.1's under
# "Fallbacks", Opus 5.5's as what to expect, Sonnet 5.5's as where "default"
# retries, and Opus 5's from the targets of the refusal section.
# Left out on purpose: Claude Haiku 5.5 has none ("don't add the fallbacks
# parameter to its requests"), Claude Mythos 5 declines nothing, and the
# reference does not ask for it on Claude Fable 5, Sonnet 5 or older models.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_TARGETS = {
    "claude-opus-5-6": ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8"),
    "claude-opus-5-5": ("claude-opus-4-8", "claude-opus-5"),
    "claude-opus-5": ("claude-opus-4-8", "claude-opus-5"),
    "claude-sonnet-5-6": ("claude-sonnet-5-5", "claude-sonnet-5"),
    "claude-sonnet-5-5": ("claude-sonnet-5",),
    "claude-fable-5-2": ("claude-fable-5-1", "claude-opus-4-8", "claude-opus-5"),
    "claude-mythos-5-2": ("claude-fable-5-1", "claude-opus-4-8", "claude-opus-5"),
    "claude-fable-5-1": ("claude-opus-4-8", "claude-opus-5"),
    "claude-mythos-5-1": ("claude-opus-4-8", "claude-opus-5"),
}


def server_fallback_targets(model: str) -> tuple[str, ...]:
    return next((targets for name, targets in _FALLBACK_TARGETS.items() if _is_one_of(model, (name,))), ())


def offers_server_fallback(model: str) -> bool:
    return bool(server_fallback_targets(model))


def server_fallbacks(model: str, turns: list[dict]) -> str | list[dict]:
    """The `fallbacks` parameter for `turns` sent to `model`, one that offers a fallback.

    "default" lets Claude choose by the reason for the decline. With a system
    message among the turns, a target that takes none is no fallback, so those
    that do are named: Claude Sonnet 5.5, not Sonnet 5, for a request to Sonnet
    5.6 (its section, "Safeguards and fallback"). Claude Sonnet 5.5's only
    target is Sonnet 5, and the reference has no advice for it: "default" stays.
    """
    targets = server_fallback_targets(model)
    able = [target for target in targets if accepts_mid_conversation_system(target)]
    if able and len(able) < len(targets) and any(turn["role"] == "system" for turn in turns):
        return [{"model": target} for target in able]
    return "default"


# Message shapes that only some models accept (claude-api skill). A request
# a model would refuse is caught here, before a paid call, as UNSUPPORTED:
# another provider may take it, and a pinned caller gets a 400 saying why.

# A role "system" message inside `messages` (shared/prompt-caching.md,
# "Mid-conversation system messages"). Not Claude Sonnet 5, nor older models.
_MID_CONVERSATION_SYSTEM_MODELS = (
    "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5",
    "claude-mythos-5-2", "claude-mythos-5-1", "claude-mythos-5",
    "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5",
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
_NO_FORCED_TOOL_MODELS = (
    "claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5",
    "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
)

# Preserved thinking's history-editing check (shared/model-migration.md,
# "thinking blocks are preserved only in the conversation that produced them"):
# these, and every Claude 4.x and older, do not run it, and their own blocks
# hold no record of the conversation. Each later model does (Claude Opus 5.6,
# Sonnet 5.6, Fable 5.2 and Mythos 5.2 for every account), so one nobody has
# listed yet counts as one that does.
_UNCHECKED_HISTORY_MODELS = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-mythos-5")


def accepts_mid_conversation_system(model: str) -> bool:
    return _is_one_of(model, _MID_CONVERSATION_SYSTEM_MODELS)


def checks_history(model: str) -> bool:
    """Whether `model` records the conversation in its thinking blocks, and may refuse one whose conversation changed."""
    return not (model.startswith(_THINKS_WHEN_ASKED_FAMILIES) or _is_one_of(model, _UNCHECKED_HISTORY_MODELS))


def accepts_prefill(model: str) -> bool:
    return model.startswith(_PREFILL_FAMILIES)


def accepts_forced_tool_choice(model: str) -> bool:
    return not _is_one_of(model, _NO_FORCED_TOOL_MODELS)


# The documented fallback for an operator instruction a model cannot take as
# a mid-conversation system message: text in the user turn.
_SYSTEM_REMINDER = "<system-reminder>\n{}\n</system-reminder>"


# Claude stop_reason -> OpenAI finish_reason. model_context_window_exceeded is
# "the output was cut off", which is what "length" tells the caller. So is
# anything not listed (pause_turn, server_timeout, one added next year): told
# as "stop" it read as a finished answer, and was cached as one (WIRE-N3). The
# raw value is x_routing.stop_reason. schema_enforcement_failed never gets here:
# translate_reply() refuses that reply.
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

# reasoning_effort "none" and "minimal" ask for no thinking; low to max go to
# output_config.effort as they are. How each model is asked not to think
# (claude-api reference, shared/error-codes.md and shared/model-migration.md):
_THINKING_OFF_EFFORTS = frozenset({"none", "minimal"})
# {"type": "between_tools"}: Claude Sonnet 5.5's lowest setting ("disabled" is a 400 there, and this one a 400
# on every other model).
_BETWEEN_TOOLS_MODELS = ("claude-sonnet-5-5",)
# Thinking cannot be turned off ("disabled" is a 400 at every effort): the lowest effort stands in.
_ALWAYS_THINKING_MODELS = (
    "claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6",
    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5",
    "claude-mythos-5-2", "claude-mythos-5-1", "claude-mythos-5",
)
# Claude 4.x and older think only when asked to: sending nothing turns it off.
_THINKS_WHEN_ASKED_FAMILIES = ("claude-3", "claude-haiku-4-", "claude-sonnet-4-", "claude-opus-4-")
_LOWEST_EFFORT = "low"


def thinking_off(model: str) -> tuple[dict | None, str | None]:
    """The `thinking` parameter and the effort that ask `model` not to think, as far as it can.

    Claude Opus 5, Sonnet 5 and Haiku 5.5 think by default and take
    {"type": "disabled"} (at effort high or below, so no effort is sent). A
    model none of the tables names gets it too: one that cannot stop
    thinking refuses it, where sending nothing would think and not say so.
    """
    if _is_one_of(model, _BETWEEN_TOOLS_MODELS):
        return {"type": "between_tools"}, None
    if _is_one_of(model, _ALWAYS_THINKING_MODELS):
        return None, _LOWEST_EFFORT
    if model.startswith(_THINKS_WHEN_ASKED_FAMILIES):
        return None, None
    return {"type": "disabled"}, None


# The efforts (output_config.effort) an older model takes; every later one takes all five, low to max. The
# parameter came with Claude Opus 4.5, "max" with the 4.6 models and "xhigh" with Claude Opus 4.7 (the reference's
# "Thinking & Effort" table); any other value is a 400.
_OLDER_MODELS_EFFORTS: dict[str, tuple[str, ...]] = {
    "claude-3": (), "claude-haiku-4-5": (),
    "claude-sonnet-4-0": (), "claude-sonnet-4-2": (), "claude-sonnet-4-5": (),
    "claude-opus-4-0": (), "claude-opus-4-1": (), "claude-opus-4-2": (),
    "claude-opus-4-5": ("low", "medium", "high"),
    "claude-opus-4-6": ("low", "medium", "high", "max"),
    "claude-sonnet-4-6": ("low", "medium", "high", "max"),
}


def accepts_effort(model: str, effort: str) -> bool:
    return all(effort in efforts for family, efforts in _OLDER_MODELS_EFFORTS.items() if model.startswith(family))


_DATA_URL = re.compile(r"data:(?P<media>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)", re.DOTALL)
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})

# Failures while the reply was awaited: the request had gone out, so Claude
# may have run it, and billed it (ProviderError.no_answer). The SDK raises
# them as APITimeoutError or APIConnectionError, with the httpx2 error as the
# cause; a connect, write or pool failure comes before anything was sent.
# Two exceptions, told apart by the connection's history (Exchange): a kept
# connection the server closed as the request arrived, without reading it
# (Exchange.closed_unread), and an answer whose head is not HTTP (unreadable,
# not still running). A 200 whose compression is broken (DecodingError) breaks
# off like a dropped one. An error status is none of these, whatever becomes of
# its body (error_status_decides).
_UNANSWERED = (httpx2.ReadTimeout, httpx2.ReadError, httpx2.RemoteProtocolError, httpx2.DecodingError)
_CLOSED = (httpx2.ReadError, httpx2.RemoteProtocolError)  # the connection closed under the request
_NOT_CONNECTED = (httpx2.ConnectError, httpx2.ConnectTimeout)  # no connection: the request never left

# The longest the SDK's stream may take to close once its reply is read or
# abandoned. The close runs shielded (_message_stream), so a cancel cannot
# drop a reply already in hand; this bounds what a stuck close can add.
_CLOSE_WAIT_S = 5.0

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
    return error_status_decides(observe_answer_bytes(client))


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


def _visible(text: str) -> bool:
    """Whether `text` may be a text block: Claude refuses one with nothing in it but blank space, in any role."""
    return bool(text.strip())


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


# OpenAI's service tiers, as Claude's (the SDK's service_tier: "auto" or
# "standard_only"). "default" is OpenAI's standard processing at standard
# rates: on Claude, standard capacity only, which the price table prices.
_SERVICE_TIERS = {"auto": "auto", "default": "standard_only"}

# OpenAI's own request fields Claude has no equivalent for (app/adapters/openai.py):
# those that would change the answer are refused, the rest left out and named.
_OPENAI_ANSWER_FIELDS = ("verbosity", "logit_bias", "web_search_options")
_OPENAI_NEUTRAL_FIELDS = ("prompt_cache_key", "prompt_cache_retention", "prediction")

# Prompt-cache breakpoints (shared/prompt-caching.md, "API reference" and
# "Automatic vs explicit breakpoints"): at most 4 per request, the top-level
# automatic one included; an entry with the longer lifetime must come before
# any shorter one.
_MAX_BREAKPOINTS = 4


def _gateway_mark(ttl: str) -> dict:
    """The gateway's own breakpoint at `ttl`: 5 minutes is the API's default, so it is sent bare."""
    return {"type": "ephemeral"} if ttl == "5m" else {"type": "ephemeral", "ttl": ttl}


def _dump_mark(mark: CacheControl) -> dict:
    """A client's breakpoint, as it sent it."""
    return mark.model_dump(exclude_none=True)


def _breakpoints(message: InferRouteMessage) -> list[tuple[int, CacheControl]]:
    """The breakpoints a client placed in `message`, with the index of the part each is on."""
    if not isinstance(message.content, list):
        return []
    return [(index, part.cache_control) for index, part in enumerate(message.content)
            if isinstance(part, TextPart) and part.cache_control is not None]


def _placed_breakpoints(params: dict, system: list[dict]) -> list[str]:
    """The lifetime of each breakpoint in the request, in the order Claude reads them: tools, system, messages."""
    blocks = [*(params.get("tools") or ()), *system]
    for turn in params["messages"]:
        if isinstance(turn["content"], list):
            blocks += turn["content"]
    return [block["cache_control"].get("ttl", "5m") for block in blocks if "cache_control" in block]


def _ends_on_a_breakpoint(turns: list[dict]) -> bool:
    content = turns[-1]["content"] if turns else None
    return isinstance(content, list) and bool(content) and "cache_control" in content[-1]


class AnthropicAdapter:

    def __init__(
        self,
        base_url: str,
        api_key: str,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        connect_timeout: float = 10,
        read_timeout: float = 120,
        provider_id: str = "anthropic",
        model: str = "claude-sonnet-5-5",
        model_mapping: dict | None = None,
        *,
        http_client: httpx2.AsyncClient | None = None,
        probe_http_client: httpx2.AsyncClient | None = None,
        prompt_caching: bool = True,
        refusal_fallbacks: bool = True,
        default_max_tokens: int = 16000,
        cache_per_tenant: bool = False,
        read_timeouts: ReadTimeouts | None = None,
        schema_check_limit_s: float = DEFAULT_LIMIT_S,
    ):
        self._provider_id = provider_id
        self._model = model
        self._model_mapping = model_mapping or {}
        self._api_key = api_key
        # Signs what a reply's thinking was written after (_Conversation). From the API key: it is long and random,
        # every process that calls this account has it, and Claude ties thinking to the account as well.
        self._thinking_key = hmac.new(api_key.encode(), b"inferroute thinking v1", hashlib.sha256).digest()
        self._prompt_caching = prompt_caching
        self._cache_per_tenant = cache_per_tenant
        self._refusal_fallbacks = refusal_fallbacks
        self._default_max_tokens = default_max_tokens
        # The longest wait for the next byte, per model when the setting names
        # one (app/resilience/timeouts.py); read_timeout for every other model.
        self._read_timeouts = read_timeouts or ReadTimeouts(default_s=read_timeout)
        self._connect_timeout = connect_timeout
        self._schemas = SchemaChecker(schema_check_limit_s)
        timeout = self._timeout("")

        def pooled(connections: int) -> httpx2.AsyncClient:
            return anthropic.DefaultAsyncHttpxClient(
                timeout=timeout, limits=httpx2.Limits(max_connections=connections))

        self._client = self._sdk_client(base_url, timeout, _traced(http_client or pooled(max_connections)))
        # Health probes have a small client of their own (as in app/adapters/openai.py). A test that gives
        # only http_client, a fake with no pool, has its probes there too.
        self._probe_client = self._sdk_client(
            base_url, self._timeout("", pool_wait_s=PROBE_POOL_WAIT_S),
            head_decides(probe_http_client or http_client or pooled(PROBE_CONNECTIONS)))

    def _sdk_client(self, base_url: str, timeout: anthropic.Timeout,
                    http_client: httpx2.AsyncClient) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key=self._api_key,
            base_url=_sdk_base_url(base_url),
            max_retries=0,
            timeout=timeout,
            http_client=http_client,
            # The gateway propagates its own traceparent; the SDK's spans would
            # replace it with theirs and add a second, unexported trace.
            open_telemetry=False,
        )

    @property
    def default_model(self) -> str:
        return self._model

    def _timeout(self, model: str, pool_wait_s: float = 5) -> anthropic.Timeout:
        """A call's timeouts: its model's read timeout, and the provider's others."""
        return anthropic.Timeout(self._read_timeouts.for_model(model), connect=self._connect_timeout, write=30,
                                 pool=pool_wait_s)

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
        thoughts: _Thoughts = {}
        system, messages = self._translate_messages(request.messages, model, thoughts)
        params: dict = {
            "model": model,
            "max_tokens": request.output_cap or self._default_max_tokens,
            "messages": messages,
        }
        if request.stop:
            params["stop_sequences"] = request.stop
        # safety_identifier is OpenAI's successor to `user`: both name the end user.
        user_id = request.safety_identifier or request.user
        if user_id:
            params["metadata"] = {"user_id": user_id}
        if request.service_tier is not None:
            params["service_tier"] = _SERVICE_TIERS[request.service_tier]
        self._add_tools(params, request, model)
        thinking, effort = self._thinking_and_effort(request, model)
        if thinking is not None:
            params["thinking"] = thinking
        output_config = self._output_config(request, effort)
        if output_config:
            params["output_config"] = output_config
        self._reject_unsupported(request)
        dropped = self._add_sampling(params, request, model)
        if any(m.name for m in request.messages):
            dropped.append("messages.name")
        dropped += [field for field in _OPENAI_NEUTRAL_FIELDS if getattr(request, field) is not None]
        self._add_cache_breakpoints(params, system, request)
        if thoughts and checks_history(model) and self._leave_out_stale_thinking(params, thoughts):
            dropped.append("messages.reasoning_details")
        if self._refusal_fallbacks and offers_server_fallback(model):
            params["fallbacks"] = server_fallbacks(model, messages)
            params["betas"] = [FALLBACK_BETA]
        return params, dropped

    def _leave_out_stale_thinking(self, params: dict, thoughts: "_Thoughts") -> bool:
        """Take out of `params` the thinking whose conversation has changed since; whether there was any.

        Claude binds a thinking block to everything before it (the system
        prompt, the tools, the messages), and its newest models refuse the
        whole request when that has changed: a clock in the system prompt, a
        tool added, old turns cut off, other RAG context on the question.
        Leaving the block out is allowed, also in a turn whose tool call still
        waits for its result (the reference's own "drop_block" does that). The
        decision depends on this request alone, so a block left out once is
        left out on every later turn too, as the check requires, and the
        thinking written since was written without it.
        """
        conversation = _Conversation(self._thinking_key, params)
        left_out = False
        for turn in params["messages"]:
            conversation.begin(turn["role"])
            blocks = _content_blocks(turn["content"])
            kept = []
            for block in blocks:
                _, note, question = thoughts.get(id(block), (block, None, None))
                if id(block) not in thoughts or conversation.fits(note, question):
                    conversation.add(block, note)
                    kept.append(block)
            if len(kept) < len(blocks):
                turn["content"], left_out = kept, True
        return left_out

    def _sign_thinking(self, reply: InferRouteResponse, params: dict) -> None:
        """Note on each piece of `reply`'s thinking what it was written after, for _leave_out_stale_thinking().

        A call to a model that does not check gets no note: what it wrote may go anywhere, also to a newer model
        that is sent the same conversation in another shape (_place_system_messages).
        """
        if not reply.reasoning_details or not checks_history(params["model"]):
            return
        thoughts: _Thoughts = {}
        try:
            turn = InferRouteMessage(role="assistant", content=reply.content, tool_calls=reply.tool_calls,
                                     reasoning_details=reply.reasoning_details)
            blocks = self._assistant_blocks(turn, 0, None, thoughts)  # as the client will send it back
            conversation = _Conversation(self._thinking_key, params)
            for sent in params["messages"]:
                conversation.begin(sent["role"])
                for block in _content_blocks(sent["content"]):
                    conversation.add(block)
            conversation.begin("assistant")
            notes = []
            for block in blocks:
                if id(block) in thoughts:
                    notes.append(conversation.note())
                conversation.add(block)
        except (ProviderError, *UNWRITABLE_JSON):
            return  # a turn that cannot be sent back needs no note, and the reply is good and paid for
        thinking = [detail for detail in _claude_details(reply.reasoning_details) if detail.type != "fallback"]
        for detail, note in zip(thinking, notes, strict=True):
            detail.question_digest = note

    def _translate_messages(self, messages: list[InferRouteMessage], model: str,
                            thoughts: "_Thoughts") -> tuple[list[dict], list[dict]]:
        """Claude's system blocks and turns for `messages`, with each thinking block among them noted in `thoughts`."""
        system_messages: list[tuple[int, InferRouteMessage]] = []
        translated: list[dict] = []
        leading = True  # system/developer messages before the first turn become `system`
        tool_results: list[dict] | None = None  # the open user message of tool_result blocks
        question: InferRouteMessage | None = None  # the last user message so far

        for index, message in enumerate(messages):
            if message.role in ("system", "developer"):
                if leading:
                    system_messages.append((index, message))
                    continue
                self._refuse_breakpoints(message, index, "on a system message after the first turn; place it "
                                         "on the user turn before it")
                if _visible(message.text):
                    # A later system message keeps its place for now;
                    # _place_system_messages() decides how Claude gets it. It
                    # does not close the open tool results: a system message
                    # between two tool messages must not split their user turn.
                    translated.append({"role": "system", "content": message.text})
                continue
            leading = False

            if message.role == "tool":
                block: dict = {"type": "tool_result", "tool_use_id": message.tool_call_id}
                if _visible(message.text):
                    block["content"] = message.text
                # A tool result is one block, so a breakpoint in it goes at its end.
                marks = _breakpoints(message)
                if marks:
                    block["cache_control"] = _dump_mark(marks[-1][1])
                if tool_results is None:
                    # Consecutive tool messages answer one assistant turn:
                    # Claude wants all their results in one user message.
                    tool_results = []
                    translated.append({"role": "user", "content": tool_results})
                tool_results.append(block)
                continue
            tool_results = None

            if message.role == "assistant":
                self._refuse_breakpoints(message, index, "on an assistant turn; place it on the user or tool turn "
                                         "after it")
                blocks = self._assistant_blocks(message, index, question, thoughts)
                # A turn that says nothing and calls nothing is a 400 upstream, and is left out. So is one of
                # thinking alone: it belongs to a reply that never came. Claude reads the user turns around it as one.
                if any(block["type"] in ("text", "tool_use") for block in blocks):
                    translated.append({"role": "assistant", "content": blocks})
            else:
                translated.append({"role": "user", "content": self._user_content(message, index)})
                question = message
        turns = _place_system_messages(translated, native=accepts_mid_conversation_system(model))
        self._check_turns(turns, model)
        return self._system_blocks(system_messages), turns

    def _system_blocks(self, messages: list[tuple[int, InferRouteMessage]]) -> list[dict]:
        """The leading system and developer messages as Claude's system text blocks, by index.

        Their text is joined as one prompt ("\n\n" between messages), and cut
        into another block only after a part that carries a client's
        breakpoint, so the breakpoint caches exactly the text before it.
        Without one, the whole prompt is a single block.
        """
        blocks: list[dict] = []
        pending = ""  # text since the last cut
        written = False  # text seen in an earlier message: the next one is set apart from it
        for index, message in messages:
            parts = message.content if isinstance(message.content, list) else [TextPart(type="text",
                                                                                         text=message.content or "")]
            if not _visible(message.text) and not _breakpoints(message):
                continue  # an empty message adds nothing to the prompt
            pending += "\n\n" if written else ""
            for part_index, part in enumerate(parts):
                if not isinstance(part, TextPart):
                    continue
                pending += part.text
                if part.cache_control is not None:
                    if not _visible(pending):
                        raise ProviderError.unsupported(
                            self._provider_id, "a cache breakpoint needs text before it in the system prompt",
                            param=f"messages[{index}].content[{part_index}].cache_control", code="invalid_value")
                    blocks.append({"type": "text", "text": pending, "cache_control": _dump_mark(part.cache_control)})
                    pending = ""
            written = True
        if _visible(pending):
            blocks.append({"type": "text", "text": pending})
        return blocks

    def _refuse_breakpoints(self, message: InferRouteMessage, index: int, where: str) -> None:
        marks = _breakpoints(message)
        if marks:
            raise ProviderError.unsupported(
                self._provider_id, f"Claude cannot take a cache breakpoint {where}",
                param=f"messages[{index}].content[{marks[0][0]}].cache_control")

    def _add_cache_breakpoints(self, params: dict, system: list[dict], request: InferRouteRequest) -> None:
        """`system` into params, with the gateway's cache breakpoints, after checking every breakpoint.

        The gateway's own (none with prompt_cache "off" or the operator's
        switch off), at the request's lifetime: one after the system prompt
        (or the last tool, without one), as Claude's guide advises for agent
        loops, so the shared prefix has a read point whatever the
        conversation does; and top-level automatic caching for the growing
        tail. A client that placed breakpoints chose where they go, so only
        the tail is added, and not even that when the client's last
        breakpoint is on the very last block (Claude refuses the pair when
        their lifetimes differ, and the automatic one would add nothing).
        """
        system = self._scoped_to_tenant(params, system, request)
        ttl = None if not self._prompt_caching or request.prompt_cache == "off" else request.prompt_cache or "5m"
        placed = bool(_placed_breakpoints(params, system))
        if ttl is not None and not placed:
            target = system[-1] if system else (params.get("tools") or [None])[-1]
            if target is not None:
                target["cache_control"] = _gateway_mark(ttl)
        if system:
            # One plain block goes as a string, as it always did.
            params["system"] = system if len(system) > 1 or "cache_control" in system[0] else system[0]["text"]
        automatic = ttl if ttl is not None and not _ends_on_a_breakpoint(params["messages"]) else None
        if automatic is not None:
            params["cache_control"] = _gateway_mark(automatic)
        self._check_breakpoints(_placed_breakpoints(params, system), automatic)

    def _scoped_to_tenant(self, params: dict, system: list[dict], request: InferRouteRequest) -> list[dict]:
        """`system` with the tenant's cache-scope block in front, when each tenant's cache is kept apart.

        Claude's prompt cache is per workspace, and every tenant shares the
        gateway's: a reply's cached_tokens told tenant B whether anyone had
        sent the same prefix in the last minutes (X-PROMPTCACHE-SIDECHANNEL).
        With INFERROUTE_ANTHROPIC_CACHE_PER_TENANT, every cached prefix holds
        the tenant's upstream ID (the request's `user`, which the gateway
        sets: routes._named_upstream) in a first system block, so no two
        tenants share an entry. Claude reads tools before system, so a
        breakpoint the client put on a tool, which would cache the tools
        alone, moves to that block: the same tools are cached, with the scope.
        Tenants then also stop sharing the saving on a common prefix.
        """
        if not self._cache_per_tenant or not request.user:
            return system
        scope: dict = {"type": "text", "text": f"Prompt-cache scope {request.user}; not part of the instructions."}
        moved = [tool.pop("cache_control") for tool in params.get("tools") or () if "cache_control" in tool]
        if moved:
            # One mark for all of them: the longest lifetime, which keeps 1-hour marks ahead of 5-minute ones.
            scope["cache_control"] = next((m for m in moved if m.get("ttl") == "1h"), moved[-1])
        return [scope, *system]

    def _check_breakpoints(self, lifetimes: list[str], automatic: str | None) -> None:
        """Refuse, before a paid call, the breakpoints Claude would refuse: more than 4, or 1h after 5m."""
        count = len(lifetimes) + (automatic is not None)
        if count > _MAX_BREAKPOINTS:
            raise ProviderError.unsupported(
                self._provider_id, f"Claude takes at most {_MAX_BREAKPOINTS} cache breakpoints per request, the "
                f"gateway's automatic one for the conversation tail included; this request has {count}. Place "
                "fewer, or send prompt_cache \"off\" to leave out the automatic one", param="cache_control")
        ordered = lifetimes + ([automatic] if automatic is not None else [])
        for position, lifetime in enumerate(ordered):
            if lifetime == "1h" and "5m" in ordered[:position]:
                automatic_one = automatic is not None and position == len(ordered) - 1
                raise ProviderError.unsupported(
                    self._provider_id, "a 1-hour cache breakpoint must come before every 5-minute one (Claude's "
                    "rule: longer lifetimes first)", param="prompt_cache" if automatic_one else "cache_control")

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
            has_text = _visible(message.content)
        else:
            content = []
            for part_index, part in enumerate(message.content or []):
                if isinstance(part, TextPart):
                    if _visible(part.text):
                        text_block: dict = {"type": "text", "text": part.text}
                        if part.cache_control is not None:
                            text_block["cache_control"] = _dump_mark(part.cache_control)
                        content.append(text_block)
                    elif part.cache_control is not None:
                        raise ProviderError.unsupported(
                            self._provider_id, "a cache breakpoint needs a text part with visible text",
                            param=f"messages[{index}].content[{part_index}].cache_control", code="invalid_value")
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

    def _assistant_blocks(self, message: InferRouteMessage, index: int, question: InferRouteMessage | None,
                          thoughts: "_Thoughts") -> list[dict]:
        """The turn's text and tool calls, with Claude's own blocks put back where they were.

        Text that is only blank space is left out (a model often writes a
        blank line before a tool call). The offsets below count it all the
        same: they are places in the text as the client has it.

        Each of Claude's blocks the client carried (reasoning_details) says how
        much of the text and how many tool calls came before it. Between two of
        them the text goes first, then the tool calls, as Claude writes them.
        Each thinking block goes into `thoughts` with the note it carries and
        `question`, the question the turn answers as it is sent now:
        _leave_out_stale_thinking() decides whether it still fits.
        """
        text, calls = message.text, message.tool_calls or []
        blocks: list[dict] = []
        text_at = call_at = 0
        for detail in _claude_details(message.reasoning_details):
            text_to = min(max(detail.text_offset or 0, text_at), len(text))
            call_to = min(max(detail.tool_call_offset or 0, call_at), len(calls))
            blocks += self._text_and_tool_use(text[text_at:text_to], calls, call_at, call_to, index)
            blocks.append(_claude_block(detail))
            if detail.type != "fallback":  # which is not thinking, and stays in place
                thoughts[id(blocks[-1])] = (blocks[-1], detail.question_digest, question)
            text_at, call_at = text_to, call_to
        blocks += self._text_and_tool_use(text[text_at:], calls, call_at, len(calls), index)
        return blocks

    def _text_and_tool_use(self, text: str, calls: list[ToolCall], first: int, end: int, index: int) -> list[dict]:
        blocks: list[dict] = [{"type": "text", "text": text}] if _visible(text) else []
        for call_index in range(first, end):
            call = calls[call_index]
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
            # Written once here, as the SDK writes it: Python reads what JSON cannot say (NaN, 1e999, "\ud800").
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        except json.JSONDecodeError:
            raise ProviderError.unsupported(self._provider_id, "tool call arguments are not valid JSON",
                                       param=param, code="invalid_value") from None
        except UNWRITABLE_JSON:
            raise ProviderError.unsupported(
                self._provider_id, "tool call arguments cannot be sent on as JSON: they hold NaN, Infinity, a number "
                "with too many digits or an unpaired surrogate, or nest too deep", param=param,
                code="invalid_value") from None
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
            if tool.cache_control is not None:
                spec["cache_control"] = _dump_mark(tool.cache_control)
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

    def _thinking_and_effort(self, request: InferRouteRequest, model: str) -> tuple[dict | None, str | None]:
        """The `thinking` parameter (None: the model's default) and output_config.effort for the request."""
        if request.reasoning_effort in _THINKING_OFF_EFFORTS:
            return thinking_off(model)
        if request.reasoning_effort is not None and not accepts_effort(model, request.reasoning_effort):
            raise ProviderError.unsupported(
                self._provider_id, f"{model} does not support reasoning_effort {request.reasoning_effort}",
                param="reasoning_effort")
        return None, request.reasoning_effort

    def _output_config(self, request: InferRouteRequest, effort: str | None) -> dict:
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
        if effort is not None:
            config["effort"] = effort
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
        except (AttributeError, RecursionError, TypeError, ValueError) as exc:
            # ("$defs" given as a list, a schema nested too deep, a part that is no schema, no type)
            raise ProviderError.unsupported(self._provider_id, f"this JSON schema cannot be used with Claude "
                                            f"models: {exc}", param=param, code="invalid_value") from None

    async def _check_strict_schemas(self, request: InferRouteRequest) -> None:
        """Refuse a strict schema the gateway could not hold the reply to, before the call is paid for.

        A bad pattern, a reference to nothing or an unknown type used to come
        out only when the reply was checked: after it was billed.
        """
        strict = _strict_schemas(request)
        if not strict:
            return
        params, schemas = list(strict), list(strict.values())
        try:
            problem = await self._schemas.schema_problem(schemas, caller=request.user or "")
        except SchemaCheckFailed as exc:
            raise self._bad_schema(params[0] if len(params) == 1 else None, str(exc)) from None
        except SchemaCheckUnavailable as exc:
            logger.error("Strict JSON schemas cannot be checked: %s", exc)
            raise ProviderError.held_back(self._provider_id, 503, "the gateway could not check the request's strict "
                                          "JSON schema", code="schema_check_unavailable", retry_after_s=1) from None
        if problem is not None:
            index, why = problem
            raise self._bad_schema(params[index], why)

    def _bad_schema(self, param: str | None, why: str) -> ProviderError:
        return ProviderError.unsupported(self._provider_id, f"a reply cannot be held to this strict JSON schema: {why}",
                                         param=param, code="invalid_value")

    async def check_strict_reply(self, reply: InferRouteResponse, request: InferRouteRequest) -> None:
        """Raise when a finished reply breaks a strict schema the caller sent, or cannot be held to it.

        The grammar enforces only the rewritten schema, so a keyword moved
        into a description (minLength, maximum, ...) is checked here. A strict
        schema is a promise that the reply matches it; a reply that does not,
        or that could not be checked in time, is refused as an unusable
        answer, never handed on. The provider billed it all the same.
        """
        if reply.finish_reason not in ("stop", "tool_calls"):
            return  # a cut-off or declined reply already tells the caller not to trust it
        replies = _strict_parts(reply, request)
        if not replies:
            return
        try:
            violation = await self._schemas.violation(replies, caller=request.user or "")
        except (SchemaCheckFailed, SchemaCheckUnavailable) as exc:
            raise self._unchecked(reply, str(exc)) from None
        except asyncio.CancelledError:
            # The call's deadline, or a shutdown, with the reply in hand: it is billed, so it is booked.
            report_billable_attempt(self._unchecked(reply, "the call was cut off first"))
            raise
        if violation is not None:
            raise ProviderError.unusable_reply(
                self._provider_id, f"the reply broke the strict JSON schema it was asked for ({violation}) "
                "and was discarded", code="schema_validation_failed", billed=reply)

    def _unchecked(self, reply: InferRouteResponse, why: str) -> ProviderError:
        return ProviderError.unusable_reply(
            self._provider_id, f"the reply could not be checked against the strict JSON schema it was asked for "
            f"({why}) and was discarded", code="schema_check_failed", billed=reply)

    def _reject_unsupported(self, request: InferRouteRequest) -> None:
        for field in ("seed", "frequency_penalty", "presence_penalty", *_OPENAI_ANSWER_FIELDS):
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

    async def _prepared(self, request: InferRouteRequest) -> tuple[dict, list[str]]:
        """build_params() for `request`, once its strict schemas are known to run. Nothing has been sent yet."""
        try:
            params, dropped = self.build_params(request)
        except UNWRITABLE_JSON:
            raise ProviderError.unwritable(self._provider_id) from None
        await self._check_strict_schemas(request)
        return params, dropped

    async def complete(self, request: InferRouteRequest, extra_headers: dict = None) -> InferRouteResponse:
        start = time.monotonic()
        params, dropped = await self._prepared(request)
        begun = False  # an event arrived: Claude is writing, and bills what it writes
        async with self._message_stream(params, extra_headers) as stream:
            try:
                async for _ in self._heard(stream, params):
                    begun = True
                reply = self._translated(await self._finished_message(stream, params["model"]),
                                         request, params, dropped, start)
            except Exception as exc:
                raise self._reading_failed(exc, params["model"], begun=begun) from None
        await self.check_strict_reply(reply, request)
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
        params, dropped = await self._prepared(request)
        translator = StreamTranslator(self._provider_id)
        begun = False
        async with self._message_stream(params, extra_headers) as stream:
            try:
                async for event in self._heard(stream, params):
                    begun = True
                    passed_on = translator.feed(event)
                    for translated in passed_on:
                        yield translated
                    if not passed_on and translator.started and event.type == "content_block_delta":
                        yield StillWriting()
                reply = self._translated(await self._finished_message(stream, params["model"]),
                                         request, params, dropped, start)
            except Exception as exc:
                # Once the gateway has the StreamStart, its stream accounting has the call as maybe billed, and
                # Claude's own error keeps its kind.
                raise self._reading_failed(exc, params["model"], begun=begun and not translator.started) from None
        # Before the held tool calls go out: a reply that breaks a strict
        # schema ends the stream with an error instead.
        await self.check_strict_reply(reply, request)
        for translated in translator.finish(reply):
            yield translated

    def _heard(self, stream: BetaAsyncMessageStream, params: dict) -> ClaudeEvents:
        """The stream's events, read for as long as Claude says something, or may be at work unseen (silence.py)."""
        checked = "format" in params.get("output_config", {}) or any(
            tool.get("strict") for tool in params.get("tools", ()))
        return ClaudeEvents(stream, silence_limit_s(self._read_timeouts, params["model"]), checked=checked)

    async def _finished_message(self, stream: BetaAsyncMessageStream, model: str):
        """The final message of a stream read to its end, once Claude said why it stopped.

        A stream can end cleanly in the middle of a reply (a proxy or load
        balancer that closes it properly). The stop reason comes last, so a
        message without one is not finished, whatever it holds: half a
        sentence, or a tool call whose arguments a tolerant parser closed.
        Claude billed what it wrote and never said how much, so it is an
        attempt of unknown cost, never an answer (WIRE-P2).
        """
        try:
            message = await stream.get_final_message()
        except AssertionError:
            message = None  # there was no message_start
        if message is None or message.stop_reason is None:
            raise ProviderError.no_answer(self._provider_id, "the reply ended before Claude had finished it",
                                          model=model, status=502)
        return message

    def _translated(self, message, request: InferRouteRequest, params: dict, dropped: list[str],
                    start: float) -> InferRouteResponse:
        reply = translate_reply(message, self._provider_id, (time.monotonic() - start) * 1000,
                                requested_model=params["model"], dropped_params=dropped,
                                adjusted_params=_adjusted_params(request, params))
        self._sign_thinking(reply, params)
        return reply

    def _reading_failed(self, exc: Exception, model: str, *, begun: bool) -> ProviderError:
        """Whatever went wrong while a 200's reply was read, with the right billing on it (WIRE-P7).

        Claude has the call from the first event on, and bills what it wrote.
        So an error that breaks the reply off is an attempt that may be
        billed. Which breaks Claude bills only a live check can show; saying
        "no" would send the call to another provider, and may pay for it
        twice. Only Claude's own error in place of a reply (`begun` is False)
        keeps its kind.

        The SDK's accumulator and translate_reply() trust the shape of the
        events. One that is not as documented makes them raise nearly
        anything (IndexError for a block that was never opened,
        AttributeError for a missing usage), so every exception counts.
        """
        if isinstance(exc, WentSilent):
            error = ProviderError.no_answer(self._provider_id, "Claude sent nothing but pings for too long", model=model)
        elif isinstance(exc, ProviderError):
            error = exc
        elif isinstance(exc, anthropic.AnthropicError):
            error = self._provider_error(exc, model)
        else:
            # The type and the place only: the text can quote the reply.
            place = traceback.extract_tb(exc.__traceback__)[-1]
            logger.warning("%s sent a reply that could not be read: %s at %s:%s", self._provider_id,
                           type(exc).__name__, place.filename, place.lineno)
            return ProviderError.no_answer(self._provider_id, "Claude's reply could not be read", model=model,
                                           status=502)
        if error.billable or not begun:
            return error
        logger.warning("%s broke off a reply it had begun: %s", self._provider_id, error)
        return ProviderError.no_answer(self._provider_id, "Claude broke off its reply part-way", model=model,
                                       status=504 if error.status == 504 else 502)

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
        the SDK raised it (_reading_failed makes it one).
        """
        headers = upstream_headers(extra_headers)
        resent = False
        while True:
            exchange = Exchange()
            manager = self._client.beta.messages.stream(**params, extra_headers=headers,
                                                        timeout=self._timeout(params["model"]))
            token = _EXCHANGE.set(exchange)
            try:
                stream = await manager.__aenter__()
                break
            except anthropic.APIConnectionError as exc:
                if not (_caused_by(exc, _CLOSED) and exchange.closed_unread):
                    raise self._provider_error(exc, params["model"], exchange) from None
                note_unread(exchange)  # the second time too: a call that fails over next is not billed for it
                if resent:
                    raise ProviderUnreachable(self._provider_id, "Anthropic closed the connection twice "
                                              "before reading the request") from None
                resent = True
                note_resent(self._provider_id)
            except anthropic.AnthropicError as exc:  # Claude refused it: an error status, before any reply
                raise self._provider_error(exc, params["model"]) from None
            except UNWRITABLE_JSON as exc:
                if exchange.sent_at is not None:
                    raise
                # The SDK could not write the request. As a failure of Claude's it would open the breaker for all.
                logger.warning("%s: a request could not be written as JSON: %s", self._provider_id, type(exc).__name__)
                raise ProviderError.unwritable(self._provider_id) from None
            except asyncio.CancelledError:
                if exchange.may_have_run:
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
            # Closing the response is the gateway's housekeeping, and the
            # reply may be in hand by now (complete() has the final message,
            # which Claude billed). Shielded, a cancel (the call's deadline,
            # a client that left) cannot land here and drop that reply
            # unreported: it reaches the caller's next wait instead, where a
            # reply is accounted for, or the reply is served (RC1-P6-1).
            # Bounded, so a close that hangs holds the call no longer.
            with anyio.move_on_after(_CLOSE_WAIT_S, shield=True) as closing:
                await manager.__aexit__(None, None, None)
            if closing.cancelled_caught:
                logger.warning("%s: closing the reply's stream took over %g s; left to the connection pool",
                               self._provider_id, _CLOSE_WAIT_S)

    def _provider_error(self, exc: anthropic.AnthropicError, model: str,
                        exchange: Exchange | None = None) -> ProviderError:
        if isinstance(exc, anthropic.APIStatusError):
            status = exc.status_code
            if status < 400:
                # An error event inside a 200 stream: its type carries the status.
                status = status_for_error_type(exc.type)
            said = error_words(exc.api_message)
            message = redact(said or str(exc), self._api_key)
            # Claude may say when to come back on a 429 and on an overload (529, 503).
            retry_after = parse_retry_after(exc.response.headers.get("retry-after")) \
                if status in (429, *OVERLOADED_STATUSES) else None
            return ProviderError.from_status(self._provider_id, status, message, error_type=exc.type,
                                             code=exc.error_code, retry_after_s=retry_after,
                                             hosted=bool(said) and is_hosted_api(exc.request.url))
        if isinstance(exc, anthropic.APIConnectionError) and _caused_by(exc, (httpx2.PoolTimeout,)):
            return ProviderError.pool_full(self._provider_id)  # no connection came free: nothing was sent
        if isinstance(exc, anthropic.APIConnectionError) and _caused_by(exc, _NOT_CONNECTED):
            # Refused, or no connection within the connect timeout: nothing
            # reached Anthropic, for anyone. A connect timeout used to be a 504
            # like a read timeout, which counts against the calling tenant
            # only, so a black-holed Anthropic never opened the shared breaker.
            return not_connected(self._provider_id, exc, "could not reach Anthropic")
        if isinstance(exc, anthropic.APIConnectionError) and _went_unanswered(exc):
            if isinstance(exc, anthropic.APITimeoutError):
                return ProviderError.no_answer(self._provider_id, "timed out waiting for Anthropic", model=model)
            if exchange is not None and exchange.unreadable:
                # The answer came and is not HTTP: Claude is not still on the
                # request, and it is as unreadable as any other reply we cannot parse.
                return ProviderError.unavailable(self._provider_id, "unreadable reply from Anthropic")
            what = ("Anthropic's answer could not be unpacked" if _caused_by(exc, (httpx2.DecodingError,))
                    else "the connection to Anthropic dropped while waiting for its reply")
            return ProviderError.no_answer(self._provider_id, what, model=model, status=502)
        if isinstance(exc, anthropic.APITimeoutError):
            return ProviderError.unavailable(self._provider_id, "timed out waiting for Anthropic", status=504)
        if isinstance(exc, anthropic.APIConnectionError):
            return ProviderError.unavailable(self._provider_id, "could not reach Anthropic")
        return ProviderError.unavailable(self._provider_id, "unreadable reply from Anthropic")

    async def health_check(self) -> Verdict:
        """Whether Claude's API is up: what its models list answered (shows_up), or None when the probe never went out."""
        # The Models API is free; a health check must never send a billed message.
        try:
            async with self._probe_client.models.with_streaming_response.list(limit=1):
                return True  # the head is enough: no body is read, a 200's or an error's (head_decides)
        except anthropic.APIStatusError as exc:
            return shows_up(exc.status_code)
        except Exception as exc:
            return None if _caused_by(exc, (httpx2.PoolTimeout,)) or out_of_files(exc) else False

    async def close(self) -> None:
        try:
            await self._schemas.close()
        finally:
            await self._client.close()
            await self._probe_client.close()


# ----------------------------------------------------------------------
# Reply translation
# ----------------------------------------------------------------------


def _strict_schemas(request: InferRouteRequest) -> dict[str, dict]:
    """The schemas the caller asked to have kept strictly, by the request field each came in."""
    schemas: dict[str, dict] = {}
    response_format = request.response_format
    if response_format is not None and response_format.type == "json_schema" \
            and response_format.json_schema.strict and response_format.json_schema.schema_:
        schemas["response_format.json_schema.schema"] = response_format.json_schema.schema_
    for index, tool in enumerate(request.tools or ()):
        if tool.function.strict and tool.function.parameters:
            schemas[f"tools[{index}].function.parameters"] = tool.function.parameters
    return schemas


def _strict_parts(reply: InferRouteResponse, request: InferRouteRequest) -> list[tuple[dict, str]]:
    """The parts of `reply` a strict schema covers, each with its schema."""
    parts: list[tuple[dict, str]] = []
    response_format = request.response_format
    if reply.content is not None and response_format is not None and response_format.type == "json_schema" \
            and response_format.json_schema.strict and response_format.json_schema.schema_:
        parts.append((response_format.json_schema.schema_, reply.content))
    strict_tools = {tool.function.name: tool.function.parameters or {"type": "object"}
                    for tool in request.tools or () if tool.function.strict}
    parts += [(strict_tools[call.function.name], call.function.arguments)
              for call in reply.tool_calls or () if call.function.name in strict_tools]
    return parts


def _adjusted_params(request: InferRouteRequest, params: dict) -> dict[str, str]:
    """Request fields sent as another value: reasoning_effort "none" on a model that cannot stop thinking."""
    sent = params.get("output_config", {}).get("effort")
    if sent is not None and sent != request.reasoning_effort:
        return {"reasoning_effort": sent}
    return {}


# Reasoning details <-> Claude's own content blocks. Every value goes back
# exactly as it came: Claude checks a thinking block's text and signature.

# The thinking blocks of a request being built, by id(): the block itself (held, so that no other gets its id), the
# note it carries (ReasoningDetail.question_digest), and the question it answers, as that is sent now.
_Thoughts = dict[int, tuple[dict, str | None, InferRouteMessage | None]]
_READ_STEP = 1024 * 1024  # letters of a long text that are digested at a time


@once_per_object  # each piece of old thinking of one turn asks for the same question
def question_digest(message: InferRouteMessage) -> str:
    """A fingerprint of a user message's content, exactly as it goes to Claude.

    The note on thinking before 2026-12-29. Clients still hold such notes, so they are still read.
    """
    return hashlib.sha256(message.model_dump_json(include={"content"}).encode()).hexdigest()[:32]


def _content_blocks(content: str | list[dict]) -> list[dict]:
    """A turn's content as blocks: a string is one text block to Claude."""
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _as_compared(block: dict) -> tuple[dict, str]:
    """A block or a tool as Claude compares it, and apart from it the text or the image it holds, which may be long.

    Neither a cache breakpoint nor blank space around a text block counts,
    and 1.0 is 1 (shared/preserved-thinking-migration/causes.md, "Keep list"):
    a client that trims the text, or reads a tool call's arguments and writes
    them anew, has changed nothing. Any other change of a number or a text
    counts. So does the space around a tool's result, of which the reference
    says both. Claude compares the bytes behind an image's address, not the
    address, so one that was signed again (its query) is the same image.
    """
    block = {key: _numbers_as_compared(value) for key, value in block.items() if key != "cache_control"}
    if block.get("type") == "text":
        return block, block.pop("text").strip()
    if block.get("type") == "tool_result":
        return block, block.pop("content", "")
    if block.get("type") == "image":
        if block["source"]["type"] == "url":
            return block, block.pop("source")["url"].partition("?")[0]
        return block, block["source"].pop("data")
    return block, ""


def _numbers_as_compared(value):
    if isinstance(value, dict):
        return {key: _numbers_as_compared(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_numbers_as_compared(inner) for inner in value]
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**63:  # the reference's differ stops there
        return int(value)
    return value


class _Conversation:
    """A request to Claude read block by block, for the note on each thinking block: what came before it.

    The note goes out with the reply and comes back with the next request:
    the gateway stores nothing. It is `<key>.<conversation>.<thought before>`:
    which key signed it, then two keyed digests (HMAC-SHA256), of the
    conversation up to the block and of the thinking block before it.
    Without the key nobody can test a guess at the prompt, or at what the
    gateway added to it, against a note; and each tenant (the user_id Claude
    is told) has a key of its own, so another tenant cannot either, by asking
    the gateway the same. A caller who sends another note than it got decides
    only about its own thinking: whether it is sent, or not.
    """

    def __init__(self, key: bytes, params: dict) -> None:
        self._key = hmac.new(key, params.get("metadata", {}).get("user_id", "").encode(), hashlib.sha256).digest()
        self._key_id = self._digest(b"key", 8)
        self._read = hmac.new(self._key, digestmod=hashlib.sha256)
        self._thought = ""  # the last thinking block so far: its signature, or its data
        self._thought_note: str | None = None  # and the note it carries
        for tool in sorted(params.get("tools") or (), key=lambda tool: tool["name"]):  # their order does not count
            self.add(tool)
        for block in _content_blocks(params.get("system") or []):
            self.add(block)

    def _digest(self, value: bytes, length: int) -> str:
        return hmac.digest(self._key, value, "sha256").hex()[:length]

    def begin(self, role: str) -> None:
        self._read.update(f"\n{role}\n".encode())

    def add(self, block: dict, note: str | None = None) -> None:
        if block.get("type") in ("thinking", "redacted_thinking"):  # checked, and not part of what is compared
            self._thought, self._thought_note = block.get("signature") or block.get("data") or "", note
            return
        compared, text = _as_compared(block)
        if compared == {"type": "text"} and not text:
            return  # Claude passes over a blank one
        self._read.update(json.dumps([compared, len(text)], sort_keys=True).encode() + b"\n")
        for start in range(0, len(text), _READ_STEP):  # not as JSON: 30 MB of it took four times as long
            self._read.update(text[start:start + _READ_STEP].encode("utf-8", "surrogatepass"))

    def note(self) -> str:
        """The note for a thinking block that comes next."""
        return f"{self._key_id}.{self._read.hexdigest()[:32]}.{self._digest(self._thought.encode(), 16)}"

    def fits(self, note: str | None, question: InferRouteMessage | None) -> bool:
        """Whether a thinking block that carries `note`, and answers `question`, may come next.

        One without a note, or signed with another key (the provider's API
        key was changed, or the thinking is another tenant's), says nothing
        that can be checked: it is sent as it came. Claude also ties each
        block to the thinking block before it, but takes a history whose
        first blocks are gone: only a block with one before it is held to
        that.
        """
        if note is None:
            return True
        if "." not in note:
            # An earlier release's: the digest of the question alone. That release leaves out thinking with a note
            # of this one, so what it wrote after such thinking (a deploy taken back) was written without it.
            return (question is not None and note == question_digest(question)
                    and "." not in (self._thought_note or ""))
        now = self.note()
        if note == now or not note.startswith(self._key_id + "."):
            return True
        return not self._thought and note.rpartition(".")[0] == now.rpartition(".")[0]


def _claude_details(details: list[ReasoningDetail] | None) -> list[ReasoningDetail]:
    """The details that hold one of Claude's blocks; another provider's reasoning cannot go to Claude."""
    return [detail for detail in details or () if detail.format == CLAUDE_REASONING_FORMAT and (
        (detail.type == "reasoning.text" and detail.signature is not None)
        or (detail.type == "reasoning.encrypted" and detail.data is not None)
        or (detail.type == "fallback" and detail.from_model and detail.to_model))]


def _claude_block(detail: ReasoningDetail) -> dict:
    if detail.type == "reasoning.text":
        return {"type": "thinking", "thinking": detail.text or "", "signature": detail.signature}
    if detail.type == "reasoning.encrypted":
        return {"type": "redacted_thinking", "data": detail.data}
    return {"type": "fallback", "from": {"model": detail.from_model}, "to": {"model": detail.to_model}}


def _detail(block) -> ReasoningDetail | None:
    """The reasoning detail for one of Claude's blocks that chat completions has no field for, else None."""
    if block.type == "thinking":
        return ReasoningDetail(type="reasoning.text", text=block.thinking, signature=block.signature,
                               format=CLAUDE_REASONING_FORMAT)
    if block.type == "redacted_thinking":
        return ReasoningDetail(type="reasoning.encrypted", data=block.data, format=CLAUDE_REASONING_FORMAT)
    if block.type == "fallback":
        return ReasoningDetail(type="fallback", from_model=block.from_.model, to_model=block.to.model,
                               format=CLAUDE_REASONING_FORMAT)
    return None


def _reasoning_details(blocks: list, last_fallback: int) -> list[ReasoningDetail] | None:
    """The blocks the client must send back with the turn, each with where it sat among the text and tool calls.

    After a fallback, the API asks for the thinking blocks before the last
    fallback block to be left out (as the tool calls there are), and for each
    fallback block to stay where it appeared (shared/model-migration.md,
    "Echoing fallback turns back").
    """
    details: list[ReasoningDetail] = []
    text_offset = tool_call_offset = 0
    for i, block in enumerate(blocks):
        if block.type == "text":
            text_offset += len(writable_text(block.text))  # as the client gets it
        elif block.type == "tool_use":
            if i > last_fallback:  # only those calls reach the client
                tool_call_offset += 1
        elif block.type == "fallback" or i > last_fallback:
            detail = _detail(block)
            if detail is not None:
                details.append(detail.model_copy(update={
                    "index": len(details), "text_offset": text_offset, "tool_call_offset": tool_call_offset}))
    return details or None


# What reading a usage that is not shaped as Claude's raises (a pydantic ValidationError is a ValueError).
_UNREADABLE_USAGE = (AttributeError, TypeError, ValueError)


def _usage(model: str, entry, inference_geo: str | None = None, service_tier: str | None = None) -> ModelUsage:
    """One model's usage. Raises ValueError for a count that is none, and AttributeError for a usage without them."""
    cache_read = token_count(getattr(entry, "cache_read_input_tokens", None))
    cache_write = token_count(getattr(entry, "cache_creation_input_tokens", None))
    # The writes by lifetime: 1-hour entries are billed at their own rate.
    by_ttl = getattr(entry, "cache_creation", None)
    cache_write_1h = token_count(getattr(by_ttl, "ephemeral_1h_input_tokens", None))
    return ModelUsage(
        model=model,
        # Claude's input_tokens excludes cached tokens; OpenAI's prompt_tokens
        # includes them, and that is what callers budget on.
        input_tokens=total_count(token_count(entry.input_tokens), cache_read, cache_write),
        output_tokens=token_count(entry.output_tokens),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cache_write_1h_tokens=cache_write_1h,
        # Where the call ran: US-only inference is billed at a premium. Only
        # the top-level usage says; it covers every attempt of the request.
        inference_geo=inference_geo or getattr(entry, "inference_geo", None),
        # The tier that served it ("standard", "priority"), likewise top-level only.
        service_tier=service_tier or getattr(entry, "service_tier", None),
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
    tier = getattr(message.usage, "service_tier", None)
    return [
        _usage(getattr(entry, "model", None) or requested_model, entry, geo, tier)
        for entry in iterations
        if entry.type in ("message", "fallback_message")
    ]


def _sum_usage(parts: list[ModelUsage]) -> InferRouteUsage:
    return InferRouteUsage(
        input_tokens=total_count(*(p.input_tokens for p in parts)),
        output_tokens=total_count(*(p.output_tokens for p in parts)),
        cache_read_tokens=sum(p.cache_read_tokens for p in parts),
        cache_write_tokens=sum(p.cache_write_tokens for p in parts),
        cache_write_1h_tokens=sum(p.cache_write_1h_tokens for p in parts),
        inference_geo=parts[0].inference_geo if parts else None,
        service_tier=parts[0].service_tier if parts else None,
    )


def _reported_usage(message, requested_model: str) -> tuple[InferRouteUsage, list[ModelUsage] | None]:
    """What the reply used in all, and by model when several billed for it (_billed_usage).

    A usage nobody can read is "not reported", as for OpenAI's replies: the
    call's cost is unknown. It used to raise, and the answer beside it, good
    and paid for, was lost.
    """
    try:
        billed = _billed_usage(message, requested_model)
        if billed:
            return _sum_usage(billed), billed
        return InferRouteUsage(**_usage(message.model, message.usage).model_dump(exclude={"model"})), None
    except _UNREADABLE_USAGE:
        return InferRouteUsage.not_reported(), None


def _without_cut_off_tool_call(blocks: list, finish_reason: str) -> list:
    """`blocks` less a tool_use block that the reply was cut off in (finish_reason "length").

    Its input is what a tolerant partial-JSON parse recovered: it parses, but
    it is not the call the model meant, so it must not run (shared/
    tool-use-concepts.md: check stop_reason max_tokens when a tool_use block
    is present). Only the last block can be cut off; every block before it
    closed first. A block the API flags incomplete (content_block_stop
    .incomplete) the SDK has already left out of content; this also covers
    one it does not flag.
    """
    if finish_reason == "length" and blocks and blocks[-1].type == "tool_use":
        return blocks[:-1]
    return blocks


def translate_reply(message, provider_id: str, latency_ms: float, *, requested_model: str,
                    dropped_params: list[str] | None = None,
                    adjusted_params: dict[str, str] | None = None) -> InferRouteResponse:
    """The InferRoute reply for Claude's final message."""
    stop_reason = message.stop_reason
    usage, billed = _reported_usage(message, requested_model)
    if stop_reason == "schema_enforcement_failed":
        # The output broke the requested schema (response_format json_schema
        # or a strict tool). The API's instruction: discard the response and
        # do not run its tool calls. So it is no answer at all, but a billed one.
        raise ProviderError.unusable_reply(
            provider_id, "the reply did not match the requested JSON schema and was discarded",
            code="schema_enforcement_failed",
            billed=InferRouteResponse(id=message.id, model=message.model, usage=usage, provider=provider_id,
                                      latency_ms=latency_ms, stop_reason=stop_reason, billed_usage=billed))
    finish_reason = _FINISH_REASONS.get(stop_reason or "end_turn", "length")
    blocks = _without_cut_off_tool_call(list(message.content or []), finish_reason)
    # Blocks before the last fallback block belong to a model that declined.
    # Its text stays (the fallback model continues from it), but its tool
    # calls were never completed and must not run.
    last_fallback = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
    text = "".join(b.text for b in blocks if b.type == "text")
    tool_calls = [
        ToolCall(id=b.id, function=FunctionCall(name=b.name, arguments=json.dumps(b.input)))
        for i, b in enumerate(blocks) if b.type == "tool_use" and i > last_fallback
    ]
    reasoning = _reasoning_details(blocks, last_fallback)

    refusal = refusal_category = None
    if finish_reason == "content_filter":
        # A declined reply's partial output is discarded, never acted on.
        details = getattr(message, "stop_details", None)
        refusal = getattr(details, "explanation", None) or "The model declined to answer."
        refusal_category = getattr(details, "category", None)
        text, tool_calls, reasoning = "", [], None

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
        unfinished=stop_reason is not None and stop_reason not in _FINISH_REASONS,
        refusal=refusal,
        refusal_category=refusal_category,
        billed_usage=billed,
        fallback_from=fallback_from,
        dropped_params=dropped_params or [],
        adjusted_params=adjusted_params or {},
        reasoning_details=reasoning,
    )


# ----------------------------------------------------------------------
# Stream translation
# ----------------------------------------------------------------------


def _usage_so_far(message) -> InferRouteUsage | None:
    """What Claude had counted when the reply began (its input), or None when that cannot be read."""
    try:
        return InferRouteUsage(**_usage(message.model, message.usage).model_dump(exclude={"model"}))
    except _UNREADABLE_USAGE:
        return None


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
        self.started = False  # message_start arrived, and with it the StreamStart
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
            self.started = True
            message = event.message
            return [StreamStart(response_id=message.id, model=message.model, usage=_usage_so_far(message))]
        if not self.started:
            return []  # the SDK leaves it out of the reply too, and a stream begins with its StreamStart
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
        # Thinking and signature deltas reach the client whole, from the reply
        # (finish); citation deltas have no chat-completions field.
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
        """The reasoning, the held tool calls that may run, the refusal if any, and the reply.

        Raises ProviderError instead when the text sent is not the reply's.
        """
        if reply.finish_reason != "content_filter" and writable_text("".join(self._sent)) != (reply.content or ""):
            raise self._withdrawn(billed=reply)
        events: list[StreamEvent] = []
        if reply.reasoning_details:
            # Whole, from the reply: only the finished reply says which blocks the client may send back.
            events.append(ReasoningDelta(reply.reasoning_details))
        for index, call in enumerate(reply.tool_calls or []):
            events.append(ToolCallDelta(index=index, id=call.id, name=call.function.name))
            events.extend(ToolCallDelta(index=index, arguments=piece)
                          for piece in self._argument_pieces(call))
        if reply.refusal:
            events.append(RefusalDelta(reply.refusal))
        events.append(StreamEnd(reply, usage_reported=reply.usage.reported))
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
