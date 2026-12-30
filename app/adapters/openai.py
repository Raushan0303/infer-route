"""Adapter for OpenAI-compatible chat-completions APIs (OpenAI, Groq, vLLM).

The client already speaks this API, so the request goes out as it came in:
the payload is built from an allow-list of OpenAI fields, which keeps
InferRoute's own fields (metadata, namespace) from ever reaching a provider.
The model name passes through unchanged unless it is one of this provider's
aliases ("auto", "default"): a request pinned to "gpt-4o" is never quietly
served by another model.

stream() reads the provider's chunks (ChunkReader) and yields the gateway's
neutral events (app/adapters/stream_events.py); the gateway writes the
chunks its client gets. Usage is asked for upstream
(stream_options.include_usage) whatever the client asked, since a stream
is billed by it; only a server that rejects stream_options is registered
with stream_usage=False, and its streams have an unknown cost.
"""
import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx
from pydantic import ValidationError

from app.adapters.base import Verdict, shows_up, upstream_headers
from app.adapters.errors import (
    UNWRITABLE_JSON,
    ProviderError,
    ProviderUnreachable,
    error_words,
    is_hosted_api,
    not_connected,
    parse_retry_after,
    redact,
)
from app.adapters.exchange import (
    Exchange,
    compression_cut_short,
    error_status_decides,
    note_resent,
    note_unread,
)
from app.adapters.pool import DEFAULT_MAX_CONNECTIONS, PROBE_CONNECTIONS, PROBE_POOL_WAIT_S
from app.adapters.silence import Silence, WentSilent, silence_limit_s
from app.adapters.split_pool import SplitTransport
from app.adapters.sse import sse_lines
from app.adapters.token_counts import is_count, token_count, total_count
from app.core.foreign_text import writable_text
from app.core.open_files import out_of_files
from app.resilience.billable_attempts import report_cancelled_attempt
from app.resilience.timeouts import ReadTimeouts
from app.adapters.stream_events import (
    AnnotationsDelta,
    RefusalDelta,
    StillWriting,
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
)
from app.gateway.models import (
    Annotation,
    FinishReason,
    FunctionCall,
    InferRouteRequest,
    InferRouteResponse,
    InferRouteUsage,
    ToolCall,
)

# Request fields forwarded unchanged when set. Anything else stays in the gateway.
# The output cap is not among them: build_payload() sends it under the one
# name the provider takes.
FORWARDED_FIELDS = (
    "temperature", "top_p", "stop", "seed",
    "frequency_penalty", "presence_penalty", "tools", "tool_choice", "parallel_tool_calls",
    "response_format", "reasoning_effort", "user", "n",
)
# A finish reason of the provider's own ("eos", ...) is told as "stop"; stop_reason keeps it as it came.
_FINISH_REASONS: dict[str | None, FinishReason] = {
    "stop": "stop", "length": "length", "tool_calls": "tool_calls", "content_filter": "content_filter"}

# OpenAI's own request fields: forwarded unchanged when OpenAI serves the call
# (openai_fields=True). Other servers that speak the API (Groq, vLLM) may
# not take them, so there each gets what its kind calls for:
#   answer-changing: refused (UNSUPPORTED), since without it the answer differs,
#                    unless its value asks for nothing (models.NOTHING_ASKED);
#   answer-neutral:  left out and named in dropped_params;
#   no-op:           left out, nothing to say: "auto" and "default" are the
#                    only tiers taken (models.PRICED_SERVICE_TIERS), and both
#                    are what such a server does anyway, as ["text"] is the
#                    only modalities value.
OPENAI_ANSWER_FIELDS = ("verbosity", "logit_bias", "web_search_options")
OPENAI_NEUTRAL_FIELDS = ("safety_identifier", "prompt_cache_key", "prompt_cache_retention", "prediction")
OPENAI_NOOP_FIELDS = ("service_tier", "modalities")
OPENAI_FIELDS = OPENAI_ANSWER_FIELDS + OPENAI_NEUTRAL_FIELDS + OPENAI_NOOP_FIELDS

# The two names of the output cap. OpenAI deprecated max_tokens and refuses it
# on its reasoning models (o1, o3, o4-mini, ...): "Use 'max_completion_tokens'
# instead". Self-hosted servers (vLLM, Ollama) and Groq read max_tokens.
OUTPUT_CAP_FIELDS = ("max_tokens", "max_completion_tokens")

# Failures while the reply was awaited: the request had gone out, so the
# provider may have run it, and billed it (ProviderError.no_answer). A
# connect, write or pool failure comes before that: nothing reached the model.
# Two exceptions, told apart by the connection's history (Exchange): a kept
# connection the server closed as the request arrived, without reading it
# (Exchange.closed_unread), and an answer whose head is not HTTP (unreadable,
# not still running). A 200 whose compression is broken (DecodingError, which
# httpx does not count among its transport errors) breaks off like a dropped one.
# So does a 200 whose body arrived whole and is not JSON: the provider took the call, whatever it wrote.
# An error status is none of these, whatever becomes of its body (error_status_decides).
_UNANSWERED = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError, httpx.DecodingError, WentSilent)
_CLOSED = (httpx.ReadError, httpx.RemoteProtocolError)  # the connection closed under the request

# How long a stream that has sent its finish reason and its usage may take to say [DONE]. The answer is whole by
# then; some servers leave the connection open after it, and the answer was lost to the read timeout (WIRE-W2).
DONE_WAIT_S = 2.0


def build_payload(request: InferRouteRequest, model: str, output_cap_field: str = "max_tokens",
                  default_output_cap: int | None = None, *, openai_fields: bool = False) -> dict:
    """The provider's request body. `default_output_cap` goes out when the caller sets no cap of its own.

    `openai_fields`: the provider is OpenAI, so its own fields go too, and
    its developer role. Elsewhere that role goes as system, the name it had
    before OpenAI renamed it: a self-hosted model's chat template may know no other.
    """
    payload: dict = {
        "model": model,
        "messages": [
            # annotations are reply metadata a client echoed back; they carry nothing for the model.
            # reasoning_details hold Claude's blocks, which only Claude reads.
            m.model_dump(mode="json", exclude_none=True, exclude={"annotations", "reasoning_details"})
            for m in request.messages
        ],
    }
    if not openai_fields:
        for message in payload["messages"]:
            if message["role"] == "developer":
                message["role"] = "system"
    for field in FORWARDED_FIELDS + (OPENAI_FIELDS if openai_fields else ()):
        value = getattr(request, field)
        if value is None:
            continue
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json", by_alias=True, exclude_none=True)
        elif isinstance(value, list):
            value = [v.model_dump(mode="json", by_alias=True, exclude_none=True) if hasattr(v, "model_dump")
                     else v for v in value]
        payload[field] = value
    output_cap = request.output_cap if request.output_cap is not None else default_output_cap
    if output_cap is not None:
        # A client may send either name; the provider gets exactly one.
        payload[output_cap_field] = output_cap
    return payload


def _tool_call(call: dict) -> ToolCall:
    # Read leniently: providers add their own fields (index, ...) to replies.
    function = call["function"]
    arguments = function.get("arguments")
    if not isinstance(arguments, str):  # some servers send the object itself
        arguments = json.dumps(arguments if arguments is not None else {})
    return ToolCall(id=call["id"], function=FunctionCall(name=function["name"], arguments=arguments))


def _reported_usage(usage: Any, service_tier: str | None = None, *, wrote: bool = False,
                    from_openai: bool = False) -> InferRouteUsage | None:
    """The usage a provider reported, or None when it reported none that can be read.

    Never an exception: the answer beside a broken usage field is good, and
    paid for. Not to know what it cost must not lose it (SK2-2). A usage
    without a single token is none: a server that does not count sends that.
    So is one without output tokens for a reply that has text (`wrote`).
    `service_tier` is the tier OpenAI says served it (None from other servers).
    `from_openai`: the reply is OpenAI's own, whose cached tokens are part of
    its prompt tokens, so more of them than of those is no count (MONEY-T1).
    """
    try:
        counted = _read_usage(usage, service_tier, from_openai)
    except _MALFORMED:
        return None
    if not counted.output_tokens and (wrote or not counted.input_tokens):
        return None
    return counted


def _read_usage(usage: Any, service_tier: str | None, from_openai: bool) -> InferRouteUsage:
    details = usage.get("prompt_tokens_details") or {}
    prompt = token_count(usage.get("prompt_tokens"))
    cache_read = token_count(details.get("cached_tokens"))
    cache_write = token_count(details.get("cache_write_tokens"))
    if cache_read + cache_write > prompt:
        if from_openai:
            raise ValueError("more cached tokens than prompt tokens")
        # This provider reports prompt_tokens without its cached tokens;
        # callers expect the inclusive count.
        prompt = total_count(prompt, cache_read, cache_write)
    return InferRouteUsage(
        input_tokens=prompt,
        output_tokens=token_count(usage.get("completion_tokens")),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        service_tier=service_tier,
    )


# What reading a reply that is not shaped as OpenAI's raises (a pydantic ValidationError is a ValueError).
_MALFORMED = (AttributeError, IndexError, KeyError, TypeError, ValueError)


def _without_usable_choice(provider_id: str, data: dict, model: str, latency_ms: float,
                           service_tier: str | None = None, *, from_openai: bool = False) -> ProviderError:
    """The failure for a 200 that holds no choice anyone could use: none at all, or a malformed one.

    With usage in it, the provider ran the call and says what it billed. That
    is a reply to pay for once: it used to be told as "not billed" and sent
    to the next provider, which billed again. Without usage nothing says it
    ran, and it is a failure like any other unreadable reply.
    """
    usage = _reported_usage(data.get("usage"), service_tier, from_openai=from_openai)
    if usage is None:
        return ProviderError.unavailable(provider_id, "the reply has no usable choice")
    return ProviderError.unusable_reply(
        provider_id, "its reply had no usable choice and was discarded", code="unusable_reply",
        billed=InferRouteResponse(model=_string(data.get("model")) or model, usage=usage, provider=provider_id,
                                  latency_ms=latency_ms))


def _completion_details(usage: object) -> dict | None:
    """The counts in OpenAI's completion_tokens_details, or None. They go into the reply as they are, so whatever
    is not a count is left out: a NaN there was a 500 for a good answer (SK3-2)."""
    details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    if not isinstance(details, dict):
        return None
    return {writable_text(name): value for name, value in details.items() if is_count(value)} or None


def _citations(annotations: object) -> list[Annotation]:
    """The web pages an answer cites (OpenAI's web search), in OpenAI's shape.

    They stand beside an answer that is good, and paid for, so one that is
    not shaped as OpenAI's is left out, never an error; so is another kind of
    annotation, which no client of chat completions reads.
    """
    citations = []
    for annotation in annotations if isinstance(annotations, list) else ():
        try:
            citations.append(Annotation.model_validate(annotation))
        except ValidationError:
            continue
    return citations


def _string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _finish_reason(value: object) -> str | None:
    """The provider's own finish reason. One that is not text still says that the reply finished."""
    return value if value is None or isinstance(value, str) else str(value)


def status_error(provider_id: str, resp: httpx.Response, api_key: str, *,
                 overflow_param: str = "messages") -> ProviderError:
    """The ProviderError for an OpenAI-style error response: its status, type, code and Retry-After kept.

    Shared with the embeddings client (app/rag/embeddings.py), so a 429 there
    is a 429 to the caller too, not a crash. A too-long request that names no
    param is blamed on `overflow_param`, the field that held the text. A
    redirect is not followed: whatever sent it did not run the call.
    """
    if resp.status_code < 400:
        return ProviderError.unavailable(provider_id, f"it answered with a redirect (HTTP {resp.status_code})")
    try:
        error = (resp.json() or {}).get("error") or {}
    except (ValueError, AttributeError, RecursionError):  # not JSON, not an object, or nested too deep to read
        error = {}
    if not isinstance(error, dict):
        error = {"message": error}
    said = error_words(error.get("message"))
    message = redact(said or f"HTTP {resp.status_code}", api_key)
    hosted = bool(said) and is_hosted_api(resp.request.url)
    return ProviderError.from_status(
        provider_id, resp.status_code, message,
        error_type=error.get("type"),
        code=error.get("code"),
        param=error.get("param"),
        retry_after_s=parse_retry_after(resp.headers.get("retry-after")),
        overflow_param=overflow_param,
        hosted=hosted,
    )


class OpenAIAdapter:

    def __init__(
        self,
        base_url: str,
        api_key: str,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        connect_timeout: float = 10,
        read_timeout: float = 120,
        provider_id: str = "openai",
        model_mapping: dict = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        stream_usage: bool = True,
        output_cap_field: str = "max_tokens",
        default_max_tokens: int | None = None,
        openai_fields: bool = False,
        read_timeouts: ReadTimeouts | None = None,
    ):
        if output_cap_field not in OUTPUT_CAP_FIELDS:
            raise ValueError(f"output_cap_field must be one of {OUTPUT_CAP_FIELDS}")
        self._provider_id = provider_id
        self._model_mapping = model_mapping or {}
        self._api_key = api_key
        self._output_cap_field = output_cap_field
        # The output cap sent when the caller sets none. The budget bound
        # (app/budget/estimate.py) reads it as this provider's output bound, so
        # the cap the provider enforces is the cap the hold was sized for.
        # None sends no cap: the provider's own default applies, and the bound
        # assumes the budget_assumed_output_tokens setting, which the provider
        # does not enforce.
        self._default_max_tokens = default_max_tokens
        # Ask for the usage chunk on streams. Off only for a server that
        # rejects stream_options; its streams then have an unknown cost.
        self._stream_usage = stream_usage
        # OpenAI itself: its own fields go out, and its reply's are read (OPENAI_FIELDS).
        self._openai_fields = openai_fields
        # The longest wait for the next byte, per model when the setting names
        # one (app/resilience/timeouts.py); read_timeout for every other model.
        self._read_timeouts = read_timeouts or ReadTimeouts(default_s=read_timeout)
        self._connect_timeout = connect_timeout
        headers = {"content-type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = error_status_decides(httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=self._timeout(""),
            transport=transport or SplitTransport(max_connections),
        ))
        # Health probes have a small client of their own. On the calls' pool a
        # probe waited behind them, so 100 long calls that were all going well
        # took a healthy provider out of routing (WIRE-R4).
        self._probe_client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=self._timeout("", pool_wait_s=PROBE_POOL_WAIT_S),
            limits=httpx.Limits(max_connections=PROBE_CONNECTIONS),
            transport=transport,
        )

    @property
    def default_model(self) -> str:
        return self._model_mapping.get("default") or self._model_mapping.get("auto", "")

    def _timeout(self, model: str, pool_wait_s: float = 5) -> httpx.Timeout:
        """A call's timeouts: its model's read timeout, and the provider's others."""
        return httpx.Timeout(connect=self._connect_timeout, read=self._read_timeouts.for_model(model), write=30,
                             pool=pool_wait_s)

    @property
    def default_max_tokens(self) -> int | None:
        """The output cap sent when the caller sets none (None: none is sent)."""
        return self._default_max_tokens

    @property
    def sends_prediction(self) -> bool:
        """Whether a request's `prediction` goes out, and can bill (app/budget/estimate.py)."""
        return self._openai_fields

    @property
    def searches_the_web(self) -> bool:
        """Whether `web_search_options` goes out, and each search bills a fee of its own (app/budget/estimate.py)."""
        return self._openai_fields

    def payload_for(self, request: InferRouteRequest) -> dict:
        """The body sent for `request`: its model resolved, its output cap under this provider's name.

        Raises ProviderError (UNSUPPORTED) for an OpenAI field that would
        change the answer, on a provider that is not OpenAI.
        """
        if not self._openai_fields:
            for field in OPENAI_ANSWER_FIELDS:
                if request.asks_for(field):
                    raise ProviderError.unsupported(self._provider_id, f"{field} is OpenAI's own field, and "
                                                    f"{self._provider_id} does not take it", param=field)
        return build_payload(request, self.resolve_model(request.model), self._output_cap_field,
                             self._default_max_tokens, openai_fields=self._openai_fields)

    def _dropped_params(self, request: InferRouteRequest) -> list[str]:
        """OpenAI's answer-neutral fields this provider was not sent, for x_routing.dropped_params."""
        if self._openai_fields:
            return []
        return [field for field in OPENAI_NEUTRAL_FIELDS if getattr(request, field) is not None]

    def resolve_model(self, requested: str) -> str:
        """Aliases map to this provider's model; every other name passes through unchanged."""
        return self._model_mapping.get(requested, requested)

    async def complete(self, request: InferRouteRequest, extra_headers: dict = None) -> InferRouteResponse:
        start = time.monotonic()
        model = self.resolve_model(request.model)
        payload = self.payload_for(request)
        resp = await self._send(payload, extra_headers, model, stream=False)
        if resp.status_code >= 300:
            raise self._status_error(resp)
        reply = self._translate_reply(self._read_json(resp, model), model, (time.monotonic() - start) * 1000)
        reply.dropped_params = self._dropped_params(request)
        return reply

    async def _send(self, payload: dict, extra_headers: dict | None, model: str, *, stream: bool) -> httpx.Response:
        """The provider's response to POST /chat/completions; a failure to get one, as a ProviderError.

        stream=True returns once the headers are in, with the body still to
        read. When the server closed a kept connection as the request
        arrived, without reading it (Exchange.closed_unread), the request
        goes out once more: nothing ran, so sending it again cannot bill
        twice. Doing it here means the caller never sees the race, and no
        breaker or replica is blamed for an idle connection. A close that
        came later may have followed a run: it is not sent again.
        """
        headers = upstream_headers(extra_headers)
        resent = False
        while True:
            exchange = Exchange()
            try:
                request = self._client.build_request("POST", "/chat/completions", json=payload, headers=headers,
                                                     extensions=exchange.extensions, timeout=self._timeout(model))
                resp = await self._client.send(request, stream=True)
                if not stream:  # else the headers only: the caller reads the body, and closes it
                    await self._read_whole(resp, model)
                return resp
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                raise not_connected(self._provider_id, e) from None
            except _UNANSWERED as e:
                if not (isinstance(e, _CLOSED) and exchange.closed_unread):
                    raise self._unanswered(e, model, exchange) from None
                note_unread(exchange)  # the second time too: a call that fails over next is not billed for it
                if resent:
                    raise ProviderUnreachable(self._provider_id, "the provider closed the connection twice "
                                              "before reading the request") from None
                resent = True
                note_resent(self._provider_id)
            except httpx.PoolTimeout:  # no connection came free: nothing was sent
                raise ProviderError.pool_full(self._provider_id) from None
            except httpx.TimeoutException:
                raise ProviderError.unavailable(self._provider_id, "timed out waiting for the provider",
                                                status=504) from None
            except httpx.TransportError:
                raise ProviderError.unavailable(self._provider_id, "could not reach the provider") from None
            except UNWRITABLE_JSON:
                if exchange.sent_at is not None:
                    raise
                raise ProviderError.unwritable(self._provider_id) from None  # httpx could not write the request
            except OSError as e:  # a module that httpx imports with its first connection is a file too
                if exchange.sent_at is not None or not out_of_files(e):
                    raise
                raise ProviderError.no_file_left(self._provider_id) from None
            except asyncio.CancelledError:
                if exchange.may_have_run:
                    report_cancelled_attempt(self._provider_id, model)
                raise

    async def _read_whole(self, resp: httpx.Response, model: str) -> None:
        """A plain reply's body, as aread() reads it. Some servers write blank lines while the model works (silence.py)."""
        silence = Silence(silence_limit_s(self._read_timeouts, model))
        body = []
        try:
            async for part in resp.aiter_bytes():
                body.append(part)
                silence.heard(bool(part.strip()))
        except BaseException:
            await resp.aclose()
            raise
        resp._content = b"".join(body)  # what json() and text go by

    def _unanswered(self, error: Exception, model: str, exchange: Exchange) -> ProviderError:
        if exchange.unreadable:
            # The answer came and is not HTTP: the provider is not still on
            # the request, and no 200 says that it took it.
            return ProviderError.unavailable(self._provider_id, "unreadable reply from the provider")
        return self._no_answer(error, model)

    def _no_answer(self, error: Exception, model: str) -> ProviderError:
        if isinstance(error, (httpx.ReadTimeout, WentSilent)):
            return ProviderError.no_answer(self._provider_id, "timed out waiting for the provider", model=model)
        what = ("the provider's answer could not be unpacked" if isinstance(error, httpx.DecodingError)
                else "the connection dropped before the provider answered")
        return ProviderError.no_answer(self._provider_id, what, model=model, status=502)

    def _read_json(self, resp, model: str) -> dict:
        try:
            data = resp.json()
        except (ValueError, RecursionError):
            data = None
        if data is None and compression_cut_short(resp):
            raise self._no_answer(httpx.DecodingError("cut short"), model)
        if not isinstance(data, dict):  # a 200, so the call was taken: it may be billed (MONEY-S1)
            raise ProviderError.no_answer(self._provider_id, "unreadable reply from the provider", model=model,
                                          status=502)
        return data

    def _status_error(self, resp) -> ProviderError:
        return status_error(self._provider_id, resp, self._api_key)

    def _translate_reply(self, data: dict, model: str, latency_ms: float) -> InferRouteResponse:
        """The provider's 200 as a reply, or the ProviderError for one with no choice anyone could use."""
        try:
            return self._read_choice(data, model, latency_ms)
        except _MALFORMED:
            service_tier = _string(data.get("service_tier")) if self._openai_fields else None
            failure = _without_usable_choice(self._provider_id, data, model, latency_ms, service_tier,
                                             from_openai=self._openai_fields)
            if failure.billed is None and _reported_usage(data.get("usage")) is not None:
                # It counted tokens, so it ran; more of them cached than sent cannot be, so what it bills is not
                # known. Told as "not billed", the call went to the next provider and was paid for twice.
                failure = ProviderError.no_answer(self._provider_id, "the reply has no usable choice, and a token "
                                                  "count that cannot be", model=model, status=502)
            raise failure from None

    def _read_choice(self, data: dict, model: str, latency_ms: float) -> InferRouteResponse:
        choice = data["choices"][0]
        message, raw_finish = choice["message"], _finish_reason(choice.get("finish_reason"))
        if raw_finish is None and not any(message.get(part) for part in ("content", "refusal", "tool_calls")):
            # Nothing said, and no word that it finished. With an answer in it a missing finish reason is taken
            # as "stop": the body arrived whole, and some servers never send one. (A stream is not: it can end early.)
            raise ValueError("the choice holds no answer")
        tool_calls = [_tool_call(call) for call in message.get("tool_calls") or []]
        service_tier = _string(data.get("service_tier")) if self._openai_fields else None
        usage = _reported_usage(data.get("usage"), service_tier,
                                wrote=bool(message.get("content") or message.get("refusal") or tool_calls),
                                from_openai=self._openai_fields)
        return InferRouteResponse(
            id=str(data.get("id") or ""),
            content=message.get("content"),
            model=_string(data.get("model")) or model,
            usage=usage or InferRouteUsage.not_reported(),
            provider=self._provider_id,
            latency_ms=latency_ms,
            tool_calls=tool_calls or None,
            finish_reason=_FINISH_REASONS.get(raw_finish, "stop"),
            stop_reason=raw_finish,
            refusal=message.get("refusal"),
            annotations=_citations(message.get("annotations")) or None,
            system_fingerprint=_string(data.get("system_fingerprint")) if self._openai_fields else None,
            service_tier=service_tier,
            completion_tokens_details=_completion_details(data.get("usage")) if self._openai_fields else None,
        )

    async def stream(self, request: InferRouteRequest, extra_headers: dict = None) -> AsyncIterator[StreamEvent]:
        """The reply as provider-neutral stream events (app/adapters/stream_events.py).

        Usage is always requested (stream_options.include_usage), whatever the
        client asked for: a stream the gateway cannot meter cannot be billed.
        The client's own stream_options decide only what the client is sent.
        """
        start = time.monotonic()
        model = self.resolve_model(request.model)
        payload = {**self.payload_for(request), "stream": True}
        if self._stream_usage:
            payload["stream_options"] = {"include_usage": True}
        reader = ChunkReader(self._provider_id, model, self._api_key, openai_fields=self._openai_fields)
        resp = await self._send(payload, extra_headers, model, stream=True)
        # The headers are in, so a failure from here on is an answer
        # breaking off, never a request the server left unread.
        try:
            if resp.status_code >= 300:  # its body is read by now (error_status_decides)
                raise self._status_error(resp)
            lines = sse_lines(resp.aiter_bytes())
            silence = Silence(silence_limit_s(self._read_timeouts, model))
            async for line in lines:
                said = reader.said
                events = reader.feed(line)
                for event in events:
                    yield event
                silence.heard(reader.said > said)
                if reader.said > said and not events:
                    yield StillWriting()  # reasoning, say, which has no place in the reply
                if reader.done or reader.whole:
                    break
            if not reader.done:
                for event in await self._last_lines(lines, reader):
                    yield event
        except _UNANSWERED as e:
            if not reader.started:  # once it has, the gateway's stream accounting has the call
                raise self._no_answer(e, model) from None
            if not reader.finished:  # else the whole answer is in hand, and only its usage may be missing
                raise self._broke_off(e) from None
        except httpx.TransportError as e:
            raise self._broke_off(e) from None
        except asyncio.CancelledError:
            if not reader.started:  # the headers are in, so the provider has the request
                report_cancelled_attempt(self._provider_id, model)
            raise
        finally:
            await resp.aclose()
        end = reader.end((time.monotonic() - start) * 1000)
        end.reply.dropped_params = self._dropped_params(request)
        if end.reply.annotations:
            # All in one delta: the official SDK's stream helper cannot join a second list of them to the first
            # (their entries have no "index"), and ended the caller's stream part-way through a paid answer.
            yield AnnotationsDelta(end.reply.annotations)
        yield end

    @staticmethod
    async def _last_lines(lines: AsyncIterator[str], reader: "ChunkReader") -> list[StreamEvent]:
        """What a stream still says once its answer is whole: [DONE], nearly always at once. DONE_WAIT_S at most."""
        events: list[StreamEvent] = []
        with anyio.move_on_after(DONE_WAIT_S):
            async for line in lines:
                events += reader.feed(line)
                if reader.done:
                    break
        return events

    def _broke_off(self, error: Exception) -> ProviderError:
        if isinstance(error, (httpx.TimeoutException, WentSilent)):
            return ProviderError.unavailable(self._provider_id, "timed out waiting for the provider", status=504)
        return ProviderError.unavailable(self._provider_id, "the provider's stream broke off")

    async def health_check(self) -> Verdict:
        """Whether the provider is up: what its models list answered (shows_up), or None when the probe never went out."""
        try:
            async with self._probe_client.stream("GET", "/models") as response:  # the head: the status is the verdict
                return await self._shows_up(response)
        except httpx.PoolTimeout:
            return None
        except Exception as e:
            return None if out_of_files(e) else False

    async def _shows_up(self, response: httpx.Response) -> Verdict:
        return shows_up(response.status_code)

    async def close(self) -> None:
        await self._client.aclose()
        await self._probe_client.aclose()


# ----------------------------------------------------------------------
# Stream reading
# ----------------------------------------------------------------------


class _CallParts:
    """One tool call as it streams in."""

    def __init__(self, index: int, call_id: str, name: str):
        self.index = index
        self.id = call_id
        self.name = name
        self.arguments: list[str] = []


class _BadChunk(ValueError):
    """A chunk nobody can use; `str()` says why."""


def _says_something(chunk: dict) -> bool:
    """Whether a chunk brings any of the reply: reasoning too, which has no event of its own, and the usage,
    which some servers count up in every chunk while the model works."""
    return bool(chunk.get("usage")) or any(
        choice.get("finish_reason") or any(value for field, value in (choice.get("delta") or {}).items()
                                           if field != "role")
        for choice in chunk.get("choices") or [] if isinstance(choice, dict))


class ChunkReader:
    """An OpenAI-compatible SSE stream in, provider-neutral stream events out.

    Read leniently, like replies: providers add fields of their own (Groq
    reports usage under x_groq) and some send tool arguments as an object.
    These providers have no fallback that could void a tool call, so tool
    calls are passed on as they arrive.
    """

    def __init__(self, provider_id: str, model: str, api_key: str = "", *, openai_fields: bool = False):
        self._provider_id = provider_id
        self._model = model
        self._api_key = api_key
        # OpenAI's own reply fields, read only from OpenAI (see OpenAIAdapter).
        self._openai_fields = openai_fields
        self._system_fingerprint: str | None = None
        self._service_tier: str | None = None
        self._id = ""
        self._started = False
        self._text: list[str] = []
        self._refusal: list[str] = []
        self._annotations: list[Annotation] = []
        self._calls: list[_CallParts] = []  # in order of arrival
        self._call_at: dict[object, _CallParts] = {}  # the provider's index -> the call it means now
        self._finish_reason: str | None = None
        self._usage: dict | None = None
        self.done = False  # [DONE] arrived
        self.said = 0  # chunks that held something: a comment, or a chunk with an empty delta, is a sign of life only

    @property
    def started(self) -> bool:
        """The reply has begun: its first chunk arrived."""
        return self._started

    @property
    def finished(self) -> bool:
        """The finish reason arrived: nothing more of the answer is to come."""
        return self._finish_reason is not None

    @property
    def whole(self) -> bool:
        """The answer has finished, and so has its count: a server may leave out the [DONE] that follows."""
        return self.finished and self._usage is not None

    def feed(self, line: str) -> list[StreamEvent]:
        """The events one line of the stream becomes."""
        if not line.startswith("data:"):
            return []  # blank lines, comments, event: and id: fields carry nothing here
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            self.done = True
            return []
        if not data:
            return []
        began = self._started
        try:
            return self._read_chunk(self._parse(data))
        except (*_MALFORMED, RecursionError) as error:
            what = str(error) if isinstance(error, _BadChunk) else "unreadable chunk in the provider's stream"
            if began:  # the gateway's stream accounting has the call
                raise ProviderError.unavailable(self._provider_id, what) from None
            # Nothing of it was passed on, so nothing else books it: a 200 that may be billed (MONEY-S1).
            raise ProviderError.no_answer(self._provider_id, what, model=self._model, status=502) from None

    def _read_chunk(self, chunk: dict) -> list[StreamEvent]:
        if not self._started or _says_something(chunk):
            self.said += 1
        events = self._start(chunk)
        if self._openai_fields:  # every chunk repeats them; keep the first
            self._system_fingerprint = self._system_fingerprint or _string(chunk.get("system_fingerprint"))
            self._service_tier = self._service_tier or _string(chunk.get("service_tier"))
        usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage")
        if isinstance(usage, dict):
            self._usage = usage
        for choice in chunk.get("choices") or []:
            if isinstance(choice, dict) and choice.get("index", 0) == 0:  # n is always 1
                events.extend(self._choice(choice))
        return events

    def end(self, latency_ms: float) -> StreamEnd:
        """The whole reply, once the stream is over. Raises if it never finished."""
        if not self._started:
            # A 200, then nothing: the provider took the request, as when the connection drops here.
            raise ProviderError.no_answer(self._provider_id, "the stream ended before the reply started",
                                          model=self._model, status=502)
        if self._finish_reason is None:
            if self.done and self._usage is not None:
                # It said it was done, and what it bills. (Usage alone may be a count still running.)
                raise _without_usable_choice(self._provider_id, {"usage": self._usage}, self._model, latency_ms,
                                             self._service_tier, from_openai=self._openai_fields)
            raise ProviderError.unavailable(self._provider_id, "the stream ended before the reply finished")
        raw_finish = self._finish_reason
        usage = _reported_usage(self._usage, self._service_tier,
                                wrote=bool(self._text or self._refusal or self._calls),
                                from_openai=self._openai_fields)
        reply = InferRouteResponse(
            id=self._id,
            content="".join(self._text) or None,
            model=self._model,
            usage=usage or InferRouteUsage(input_tokens=0, output_tokens=0),  # usage_reported says which
            provider=self._provider_id,
            latency_ms=latency_ms,
            tool_calls=[ToolCall(id=c.id, function=FunctionCall(name=c.name, arguments="".join(c.arguments)))
                        for c in self._calls] or None,
            finish_reason=_FINISH_REASONS.get(raw_finish, "stop"),
            stop_reason=raw_finish,
            refusal="".join(self._refusal) or None,
            annotations=self._annotations or None,
            system_fingerprint=self._system_fingerprint,
            service_tier=self._service_tier,
            completion_tokens_details=_completion_details(self._usage) if self._openai_fields else None,
        )
        return StreamEnd(reply, usage_reported=usage is not None)

    def _parse(self, data: str) -> dict:
        chunk = json.loads(data)
        if not isinstance(chunk, dict):
            raise ValueError("not an object")
        if chunk.get("error"):
            raise self._stream_error(chunk["error"])
        return chunk

    def _start(self, chunk: dict) -> list[StreamEvent]:
        if self._started:
            return []
        self._started = True
        self._id = str(chunk.get("id") or "")
        self._model = _string(chunk.get("model")) or self._model
        return [StreamStart(response_id=self._id, model=self._model)]

    def _choice(self, choice: dict) -> list[StreamEvent]:
        delta = choice.get("delta") or {}
        events: list[StreamEvent] = []
        content = delta.get("content")
        if isinstance(content, str) and content:
            self._text.append(content)
            events.append(TextDelta(content))
        refusal = delta.get("refusal")
        if isinstance(refusal, str) and refusal:
            self._refusal.append(refusal)
            events.append(RefusalDelta(refusal))
        self._annotations += _citations(delta.get("annotations"))  # stream() sends them, once, when all are in
        for call in delta.get("tool_calls") or []:
            events.extend(self._tool_call(call))
        if choice.get("finish_reason"):
            self._finish_reason = _finish_reason(choice["finish_reason"])
        return events

    def _tool_call(self, call: object) -> list[StreamEvent]:
        if not isinstance(call, dict):
            raise _BadChunk("malformed tool call in the provider's stream")
        function = call.get("function") or {}
        index, call_id, name = call.get("index"), _string(call.get("id")), _string(function.get("name"))
        events: list[StreamEvent] = []
        parts = self._continued(index, call_id, name)
        if parts is None:
            if not call_id or not name:
                # The client needs both to run the call and answer it.
                raise _BadChunk("the provider streamed a tool call without an id or name")
            parts = _CallParts(len(self._calls), call_id, name)
            self._calls.append(parts)
            events.append(ToolCallDelta(index=parts.index, id=parts.id, name=parts.name))
        self._call_at[index] = parts
        arguments = function.get("arguments")
        if arguments is not None and not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        if arguments:
            parts.arguments.append(arguments)
            events.append(ToolCallDelta(index=parts.index, arguments=arguments))
        return events

    def _continued(self, index: object, call_id: object, name: object) -> _CallParts | None:
        """The call a piece goes on with, or None when the piece begins a new one (WIRE-P5).

        By index, as OpenAI sends them. Some servers send every call at index
        0, or none at all: there a new id with a function name begins a new
        call, which used to be written onto the end of the one before it, and
        a known id goes back to its call. A new id alone does neither: some
        servers make one up for every piece.
        """
        parts = self._call_at.get(index)
        if parts is None and index is None and self._calls:
            parts = self._calls[-1]
        if parts is None or not call_id or call_id == parts.id:
            return parts
        known = next((call for call in self._calls if call.id == call_id), None)
        return known or (None if name else parts)

    def _stream_error(self, error: object) -> ProviderError:
        """An error chunk inside a 200 stream. It has no HTTP status, so its type stands in for one."""
        if not isinstance(error, dict):
            error = {"message": error}
        message = redact(error_words(error.get("message")) or "the provider's stream reported an error",
                         self._api_key)
        error_type, code = error.get("type"), error.get("code")
        status = 429 if error_type == "rate_limit_error" or code == "rate_limit_exceeded" else 502
        return ProviderError.from_status(self._provider_id, status, message, error_type=error_type, code=code)
