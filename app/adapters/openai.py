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

import httpx

from app.adapters.base import upstream_headers
from app.adapters.errors import ProviderError, ProviderUnreachable, parse_retry_after, redact
from app.adapters.exchange import Exchange, note_resent, note_unread, observe_answer_bytes
from app.resilience.billable_attempts import report_cancelled_attempt
from app.resilience.timeouts import ReadTimeouts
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
_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter"})

# OpenAI's own request fields: forwarded unchanged when OpenAI serves the call
# (openai_fields=True). Other servers that speak the API (Groq, vLLM) may
# not take them, so there each gets what its kind calls for:
#   answer-changing: refused (UNSUPPORTED), since without it the answer differs;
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
# not still running).
_UNANSWERED = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError)
_CLOSED = (httpx.ReadError, httpx.RemoteProtocolError)  # the connection closed under the request


def build_payload(request: InferRouteRequest, model: str, output_cap_field: str = "max_tokens",
                  default_output_cap: int | None = None, *, openai_fields: bool = False) -> dict:
    """The provider's request body. `default_output_cap` goes out when the caller sets no cap of its own.

    `openai_fields`: the provider is OpenAI, so its own fields go too.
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


def _usage(data: dict, service_tier: str | None = None) -> InferRouteUsage:
    """The reply's usage; `service_tier` is the tier OpenAI says served it (None from other servers)."""
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    prompt = usage.get("prompt_tokens") or 0
    cache_read = details.get("cached_tokens") or 0
    cache_write = details.get("cache_write_tokens") or 0
    if cache_read + cache_write > prompt:
        # This provider reports prompt_tokens without its cached tokens;
        # callers expect the inclusive count.
        prompt += cache_read + cache_write
    return InferRouteUsage(
        input_tokens=prompt,
        output_tokens=usage.get("completion_tokens") or 0,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        service_tier=service_tier,
    )


def _completion_details(usage: object) -> dict | None:
    details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    return details if isinstance(details, dict) else None


def _string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def status_error(provider_id: str, resp: httpx.Response, api_key: str, *,
                 overflow_param: str = "messages") -> ProviderError:
    """The ProviderError for an OpenAI-style error response: its status, type, code and Retry-After kept.

    Shared with the embeddings client (app/rag/embeddings.py), so a 429 there
    is a 429 to the caller too, not a crash. A too-long request that names no
    param is blamed on `overflow_param`, the field that held the text.
    """
    try:
        error = (resp.json() or {}).get("error") or {}
    except (json.JSONDecodeError, ValueError, AttributeError):
        error = {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    message = redact(str(error.get("message") or f"HTTP {resp.status_code}"), api_key)
    code = error.get("code")
    return ProviderError.from_status(
        provider_id, resp.status_code, message,
        error_type=error.get("type"),
        code=str(code) if code is not None else None,
        param=error.get("param"),
        retry_after_s=parse_retry_after(resp.headers.get("retry-after")),
        overflow_param=overflow_param,
    )


class OpenAIAdapter:

    def __init__(
        self,
        base_url: str,
        api_key: str,
        max_connections: int = 100,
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
        self._client = observe_answer_bytes(httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=self._timeout(""),
            limits=httpx.Limits(max_connections=max_connections),
            transport=transport,
        ))

    @property
    def default_model(self) -> str:
        return self._model_mapping.get("default") or self._model_mapping.get("auto", "")

    def _timeout(self, model: str) -> httpx.Timeout:
        """A call's timeouts: its model's read timeout, and the provider's others."""
        return httpx.Timeout(connect=self._connect_timeout, read=self._read_timeouts.for_model(model), write=30,
                             pool=5)

    @property
    def default_max_tokens(self) -> int | None:
        """The output cap sent when the caller sets none (None: none is sent)."""
        return self._default_max_tokens

    def payload_for(self, request: InferRouteRequest) -> dict:
        """The body sent for `request`: its model resolved, its output cap under this provider's name.

        Raises ProviderError (UNSUPPORTED) for an OpenAI field that would
        change the answer, on a provider that is not OpenAI.
        """
        if not self._openai_fields:
            for field in OPENAI_ANSWER_FIELDS:
                if getattr(request, field) is not None:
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
        if resp.status_code >= 400:
            raise self._status_error(resp)
        data = self._read_json(resp)
        reply = self._translate_reply(data, model, (time.monotonic() - start) * 1000)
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
                if stream:  # the headers only: the caller reads the body, and closes it
                    request = self._client.build_request("POST", "/chat/completions", json=payload,
                                                         headers=headers, extensions=exchange.extensions,
                                                         timeout=self._timeout(model))
                    return await self._client.send(request, stream=True)
                return await self._client.post("/chat/completions", json=payload, headers=headers,
                                               extensions=exchange.extensions, timeout=self._timeout(model))
            except (httpx.ConnectError, httpx.ConnectTimeout):
                raise ProviderUnreachable(self._provider_id) from None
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
            except asyncio.CancelledError:
                if exchange.sent_at is not None:  # it went out: the provider may run it, and bill it
                    report_cancelled_attempt(self._provider_id, model)
                raise

    def _unanswered(self, error: Exception, model: str, exchange: Exchange) -> ProviderError:
        if exchange.unreadable:
            # The answer came and is not HTTP: the provider is not still on
            # the request, and it is as unreadable as a reply that is not JSON.
            return ProviderError.unavailable(self._provider_id, "unreadable reply from the provider")
        return self._no_answer(error, model)

    def _no_answer(self, error: Exception, model: str) -> ProviderError:
        if isinstance(error, httpx.ReadTimeout):
            return ProviderError.no_answer(self._provider_id, "timed out waiting for the provider", model=model)
        return ProviderError.no_answer(self._provider_id, "the connection dropped before the provider answered",
                                       model=model, status=502)

    def _read_json(self, resp) -> dict:
        try:
            data = resp.json()
        except (json.JSONDecodeError, ValueError):
            raise ProviderError.unavailable(self._provider_id, "unreadable reply from the provider") from None
        if not isinstance(data, dict) or not data.get("choices"):
            raise ProviderError.unavailable(self._provider_id, "reply has no choices")
        return data

    def _status_error(self, resp) -> ProviderError:
        return status_error(self._provider_id, resp, self._api_key)

    def _translate_reply(self, data: dict, model: str, latency_ms: float) -> InferRouteResponse:
        choice = data["choices"][0]
        message = choice.get("message") or {}
        raw_finish = choice.get("finish_reason")
        try:
            tool_calls = [_tool_call(call) for call in message.get("tool_calls") or []]
        except (KeyError, TypeError, ValueError):
            raise ProviderError.unavailable(self._provider_id, "reply has malformed tool_calls") from None
        service_tier = _string(data.get("service_tier")) if self._openai_fields else None
        return InferRouteResponse(
            id=data.get("id", ""),
            content=message.get("content"),
            model=data.get("model") or model,
            usage=_usage(data, service_tier),
            provider=self._provider_id,
            latency_ms=latency_ms,
            tool_calls=tool_calls or None,
            finish_reason=raw_finish if raw_finish in _FINISH_REASONS else "stop",
            stop_reason=raw_finish,
            refusal=message.get("refusal"),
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
            if resp.status_code >= 400:
                await resp.aread()
                raise self._status_error(resp)
            async for line in resp.aiter_lines():
                for event in reader.feed(line):
                    yield event
                if reader.done:
                    break
        except _UNANSWERED as e:
            if not reader.started:  # once it has, the gateway's stream accounting has the call
                raise self._no_answer(e, model) from None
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
        yield end

    def _broke_off(self, error: Exception) -> ProviderError:
        if isinstance(error, httpx.TimeoutException):
            return ProviderError.unavailable(self._provider_id, "timed out waiting for the provider", status=504)
        return ProviderError.unavailable(self._provider_id, "the provider's stream broke off")

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get("/models")
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()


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
        self._calls: dict[object, _CallParts] = {}  # the provider's index -> the call, in order of arrival
        self._finish_reason: str | None = None
        self._usage: dict | None = None
        self.done = False  # [DONE] arrived

    @property
    def started(self) -> bool:
        """The reply has begun: its first chunk arrived."""
        return self._started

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
        chunk = self._parse(data)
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
            raise ProviderError.unavailable(self._provider_id, "the stream ended before the reply started")
        if self._finish_reason is None:
            raise ProviderError.unavailable(self._provider_id, "the stream ended before the reply finished")
        raw_finish = self._finish_reason
        reply = InferRouteResponse(
            id=self._id,
            content="".join(self._text) or None,
            model=self._model,
            usage=_usage({"usage": self._usage}, self._service_tier),
            provider=self._provider_id,
            latency_ms=latency_ms,
            tool_calls=[ToolCall(id=c.id, function=FunctionCall(name=c.name, arguments="".join(c.arguments)))
                        for c in self._calls.values()] or None,
            finish_reason=raw_finish if raw_finish in _FINISH_REASONS else "stop",
            stop_reason=raw_finish,
            refusal="".join(self._refusal) or None,
            system_fingerprint=self._system_fingerprint,
            service_tier=self._service_tier,
            completion_tokens_details=_completion_details(self._usage) if self._openai_fields else None,
        )
        return StreamEnd(reply, usage_reported=self._usage is not None)

    def _parse(self, data: str) -> dict:
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            raise ProviderError.unavailable(self._provider_id, "unreadable chunk in the provider's stream") from None
        if not isinstance(chunk, dict):
            raise ProviderError.unavailable(self._provider_id, "unreadable chunk in the provider's stream")
        if chunk.get("error"):
            raise self._stream_error(chunk["error"])
        return chunk

    def _start(self, chunk: dict) -> list[StreamEvent]:
        if self._started:
            return []
        self._started = True
        self._id = str(chunk.get("id") or "")
        self._model = chunk.get("model") or self._model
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
        for call in delta.get("tool_calls") or []:
            events.extend(self._tool_call(call))
        if choice.get("finish_reason"):
            self._finish_reason = choice["finish_reason"]
        return events

    def _tool_call(self, call: object) -> list[StreamEvent]:
        if not isinstance(call, dict):
            raise ProviderError.unavailable(self._provider_id, "malformed tool call in the provider's stream")
        function = call.get("function") or {}
        key = call.get("index", 0)
        events: list[StreamEvent] = []
        parts = self._calls.get(key)
        if parts is None:
            if not call.get("id") or not function.get("name"):
                # The client needs both to run the call and answer it.
                raise ProviderError.unavailable(self._provider_id,
                                                "the provider streamed a tool call without an id or name")
            parts = self._calls[key] = _CallParts(len(self._calls), call["id"], function["name"])
            events.append(ToolCallDelta(index=parts.index, id=parts.id, name=parts.name))
        arguments = function.get("arguments")
        if arguments is not None and not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        if arguments:
            parts.arguments.append(arguments)
            events.append(ToolCallDelta(index=parts.index, arguments=arguments))
        return events

    def _stream_error(self, error: object) -> ProviderError:
        """An error chunk inside a 200 stream. It has no HTTP status, so its type stands in for one."""
        if not isinstance(error, dict):
            error = {"message": str(error)}
        message = redact(str(error.get("message") or "the provider's stream reported an error"), self._api_key)
        error_type, code = error.get("type"), error.get("code")
        status = 429 if error_type == "rate_limit_error" or code == "rate_limit_exceeded" else 502
        return ProviderError.from_status(self._provider_id, status, message, error_type=error_type,
                                         code=str(code) if code is not None else None)
