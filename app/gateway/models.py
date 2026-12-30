"""Wire models for POST /v1/chat/completions.

The request is the OpenAI chat-completions shape, accepted in full, so an
agent's tool turns, structured outputs and sampling settings survive the trip
through the gateway. Two rules decide what happens to a field:

- A field that would change the answer but cannot be honoured is rejected with
  a 400 naming it (unknown fields included). A dropped field would quietly
  change what the caller gets back.
- OpenAI's own fields (service_tier, safety_identifier, verbosity, ...) go to
  OpenAI as they came. A provider without one refuses it if it would change
  the answer, and otherwise leaves it out and names it in dropped_params
  (app/adapters/openai.py OPENAI_FIELDS).
- service_tier changes the price, so only a tier the price table prices is
  taken: "auto" and "default". Any other is a 400.
- store is accepted so stock OpenAI clients work, and is never forwarded.
- A value that asks for nothing is no reason for a 400 (NOTHING_ASKED: a
  penalty of 0, an empty logit_bias, ...; null for any field): stock clients
  and chat UIs send one with every call.
- What a client copied from a reply into the assistant turn it replays
  (parsed, reasoning_content, a tool call's index) is accepted and dropped.

InferRoute's own fields (metadata, namespace) stay in the gateway; adapters
build upstream payloads from an allow-list, never from a dump of the request.
"""
import json
import re
import time
import unicodedata
from collections.abc import Iterator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from app.core.config import settings
from app.core.foreign_text import MAX_NAME_CHARS, shortened, writable_text
from app.gateway.schema_refs import remote_reference


class UnsupportedValue(ValueError):
    """A request field InferRoute understands but cannot honour.

    Raised inside validators; the route turns it into a 400 that names the
    field (`param`) and says why (`code`).
    """

    def __init__(self, param: str, message: str, code: str = "unsupported_value"):
        super().__init__(message)
        self.param = param
        self.code = code


class _Strict(BaseModel):
    # Unknown fields are a 400, not a silent drop: they might change the answer.
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Message content
# --------------------------------------------------------------------------


class CacheControl(_Strict):
    """A Claude prompt-cache breakpoint (Anthropic's cache_control): the prefix up to here is cached.

    ttl is the entry's lifetime: "5m" (the default) or "1h", whose writes cost
    more (app/routing/pricing.py). Only the Claude adapter reads it.
    """

    type: Literal["ephemeral"]
    ttl: Literal["5m", "1h"] | None = None


class TextPart(_Strict):
    type: Literal["text"]
    text: str
    # A client-placed Claude cache breakpoint (the convention OpenRouter and
    # LiteLLM use), read by the Claude adapter alone. Never dumped
    # (exclude=True), so it reaches no OpenAI-compatible provider, splits no
    # response cache and changes no question digest: it changes what the call
    # costs, never the answer.
    cache_control: CacheControl | None = Field(default=None, exclude=True)


class ImageURL(_Strict):
    url: str  # an https:// URL or a data: URL with base64 bytes
    detail: Literal["auto", "low", "high"] | None = None


class ImagePart(_Strict):
    type: Literal["image_url"]
    image_url: ImageURL


def _refuse_long_part_type(value: Any) -> Any:
    """`value`, or the 400 for a part whose type is far too long to be one.

    Pydantic refuses any unknown type, and copies it three times to say so:
    a 27 MiB one, with an emoji, took 600 MiB (EDGE-U1).
    """
    kind = value.get("type") if isinstance(value, dict) else None
    if isinstance(kind, str) and len(kind) > MAX_NAME_CHARS:
        raise UnsupportedValue("type", f"a content part's type is 'text' or 'image_url', not {shortened(kind)!r}",
                               code="invalid_value")
    return value


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type"), BeforeValidator(_refuse_long_part_type)]


def _without(value: Any, *echoed: str) -> Any:
    """`value` less the fields a client copied from a reply: its library's or the server's own, never asked for."""
    if not isinstance(value, dict):
        return value
    return {name: item for name, item in value.items() if name not in echoed}


class FunctionCall(_Strict):
    name: str
    arguments: str  # a JSON string, exactly as OpenAI sends it

    @model_validator(mode="before")
    @classmethod
    def _drop_echoed_fields(cls, value: Any) -> Any:
        return _without(value, "parsed_arguments")  # the OpenAI SDK's parse() helper adds it


class ToolCall(_Strict):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall

    @model_validator(mode="before")
    @classmethod
    def _drop_echoed_fields(cls, value: Any) -> Any:
        return _without(value, "index")  # a streamed piece's place, kept by a client that joined the pieces


# The `format` of a reasoning detail that holds one of Claude's own content
# blocks (OpenRouter's name for it): the only kind sent back to Claude.
CLAUDE_REASONING_FORMAT = "anthropic-claude-v1"


class ReasoningDetail(_Strict):
    """One piece of a reply's reasoning, in OpenRouter's reasoning_details shape.

    The client carries these between turns; the gateway keeps nothing. A
    Claude turn's thinking must come back unmodified and in its original
    place among the turn's text and tool calls (preserved thinking), so each
    of Claude's blocks carries where it sat: text_offset, the characters of
    the message's content before it, and tool_call_offset, the tool calls
    before it. Kinds:
      reasoning.text       a thinking block: its text (empty when Claude omits
                           it) and the signature that lets Claude check it
      reasoning.encrypted  a redacted_thinking block: opaque data
      fallback             where a server-side fallback model took over
      reasoning.summary    another provider's summary: accepted, never sent to Claude

    question_digest is a keyed digest of all that Claude had read when it
    wrote the block: the system prompt, the tools and the conversation, with
    any RAG context the gateway put on it. Claude binds thinking to that, so
    once any of it is sent differently the block would be refused, and is
    left out (app/adapters/anthropic.py, _Conversation). The name is from
    when it covered the question alone: under a new one, a release before
    this would refuse the whole request for a field it does not know.
    """

    type: Literal["reasoning.text", "reasoning.encrypted", "reasoning.summary", "fallback"]
    format: str | None = None
    index: int | None = None  # its position in reasoning_details
    id: str | None = None
    text: str | None = None
    signature: str | None = None
    data: str | None = None
    summary: str | None = None
    from_model: str | None = None  # fallback: the model that declined
    to_model: str | None = None  # fallback: the model that took over
    text_offset: int | None = Field(default=None, ge=0)
    tool_call_offset: int | None = Field(default=None, ge=0)
    question_digest: str | None = None


Role = Literal["system", "developer", "user", "assistant", "tool"]


class InferRouteMessage(_Strict):
    role: Role
    content: str | list[ContentPart] | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    # Fields OpenAI clients echo back when they replay an assistant reply.
    refusal: str | None = None
    annotations: list[Any] | None = None  # citations metadata; never forwarded
    audio: None = None  # audio replies are not supported; a non-null value is a 400
    function_call: None = None  # the legacy function-calling API is not supported
    # The reasoning of the reply this message replays, exactly as the gateway returned it.
    reasoning_details: list[ReasoningDetail] | None = None

    @model_validator(mode="before")
    @classmethod
    def _drop_echoed_fields(cls, value: Any) -> Any:
        """An assistant turn less what a reply had and a request has no place for.

        `parsed` is the OpenAI SDK's copy of the content; `reasoning_content`
        and `reasoning` are the thinking self-hosted servers and Groq put in a
        reply, which they ask not to be sent back. Nothing the model said is lost.
        """
        if isinstance(value, dict) and value.get("role") == "assistant":
            return _without(value, "parsed", "reasoning_content", "reasoning")
        return value

    @model_validator(mode="after")
    def _check_role_rules(self) -> "InferRouteMessage":
        if self.tool_calls and self.role != "assistant":
            raise UnsupportedValue("tool_calls", "only assistant messages may carry tool_calls")
        if self.reasoning_details and self.role != "assistant":
            raise UnsupportedValue("reasoning_details", "only assistant messages may carry reasoning_details")
        if self.role == "tool":
            if not self.tool_call_id:
                raise UnsupportedValue("tool_call_id", "a tool message needs the tool_call_id it answers",
                                       code="missing_required_parameter")
            if self.has_images:
                raise UnsupportedValue("content", "tool messages carry text only")
        if self.role in ("system", "developer") and self.has_images:
            raise UnsupportedValue("content", f"{self.role} messages carry text only")
        if self.role == "user" and self.content is None:
            raise UnsupportedValue("content", "a user message needs content", code="missing_required_parameter")
        return self

    @property
    def text(self) -> str:
        """The message's text: the string, or its text parts joined; "" when there is none."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text for part in self.content if isinstance(part, TextPart))

    @property
    def has_images(self) -> bool:
        return isinstance(self.content, list) and any(isinstance(p, ImagePart) for p in self.content)


# --------------------------------------------------------------------------
# Tools and output formats
# --------------------------------------------------------------------------


def _schema_chars(schema: dict[str, Any], param: str) -> int:
    """The length of `schema` as compact JSON."""
    try:
        return len(json.dumps(schema, separators=(",", ":"), ensure_ascii=False))
    except RecursionError:
        raise UnsupportedValue(param, "the schema nests too deep", code="invalid_value") from None


def _refuse_remote_reference(schema: dict[str, Any], param: str) -> None:
    """A schema that is enforced may refer only to itself: nobody fetches a URL a caller wrote (schema_refs.py)."""
    ref = remote_reference(schema)
    if ref is not None:
        raise UnsupportedValue(param, f"the schema refers to {ref[:200]!r}; a $ref may only point inside the schema "
                                      "(#/$defs/...), since nothing is fetched", code="invalid_value")


class FunctionDefinition(_Strict):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class Tool(_Strict):
    type: Literal["function"]
    function: FunctionDefinition
    cache_control: CacheControl | None = Field(default=None, exclude=True)  # as on TextPart


class NamedFunction(_Strict):
    name: str


class NamedToolChoice(_Strict):
    type: Literal["function"]
    function: NamedFunction


ToolChoice = Literal["auto", "none", "required"] | NamedToolChoice


class JSONSchemaSpec(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    description: str | None = None
    # "schema" shadows a BaseModel attribute, hence the alias. Dump with
    # by_alias=True to get the wire name back.
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    strict: bool | None = None


class TextFormat(_Strict):
    type: Literal["text"]


class JSONObjectFormat(_Strict):
    type: Literal["json_object"]


class JSONSchemaFormat(_Strict):
    type: Literal["json_schema"]
    json_schema: JSONSchemaSpec


ResponseFormat = Annotated[TextFormat | JSONObjectFormat | JSONSchemaFormat, Field(discriminator="type")]

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class StreamOptions(_Strict):
    # True: the stream ends with a chunk carrying usage (and InferRoute's
    # cost_usd and x_routing), as OpenAI does.
    include_usage: bool | None = None
    # OpenAI pads chunks against length side channels; accepted, not applied.
    include_obfuscation: bool | None = None

# The service tiers a call may ask for: the ones billed at the standard rates
# the price table holds (app/routing/pricing.py STANDARD_SERVICE_TIERS). "auto"
# leaves the tier to the provider; its reply says which ran, and a tier with
# no price there makes the cost unknown.
PRICED_SERVICE_TIERS = ("auto", "default")

# OpenAI's limits on `metadata`, so metadata that works there works here.
MAX_METADATA_KEYS = 16
MAX_METADATA_KEY_CHARS = 64
MAX_METADATA_VALUE_CHARS = 512
# usage_log.requested_model is VARCHAR(256).
MAX_MODEL_CHARS = 256
# `user` and `safety_identifier`: an end user's id, never megabytes (SEC-G15).
MAX_END_USER_ID_CHARS = 256
# The output cap: far past any model's, and a number the budget can still do sums with.
MAX_OUTPUT_CAP = 2**31 - 1
# Fields that hold JSON of the caller's own making, nested as deep as it likes.
_FREE_FORM_FIELDS = ("tools", "response_format", "prediction", "web_search_options")
# A RAG namespace: a short name, not free text. It keys the RAG store and its
# cache, and an unchecked one let a caller send megabytes of it per request.
NAMESPACE_SHAPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")


def first_control_character(text: str) -> str | None:
    """The first control character (tab, newline, NUL, ...) or lone surrogate in `text`, or None.

    Model names and metadata go into usage_log, the billing record, and
    Postgres stores neither NUL nor a lone surrogate (in text or jsonb): a
    row holding one would be refused after the call was billed. No model
    name or attribution value needs a control character, so all are refused
    before the call.
    """
    return next((c for c in text if unicodedata.category(c) in ("Cc", "Cs")), None)


def _refuse_control_characters(text: str, what: str, param: str) -> None:
    char = first_control_character(text)
    if char is not None:
        raise UnsupportedValue(param, f"{what} contains U+{ord(char):04X}; control characters and unpaired "
                                      "surrogates are not allowed", code="invalid_value")


def check_metadata(value: dict, param: str = "metadata") -> dict[str, str]:
    """String keys to string values, at most 16 pairs, short keys, bounded values, no control characters."""
    if not isinstance(value, dict):
        raise UnsupportedValue(param, "metadata must be an object of string keys and string values",
                               code="invalid_value")
    if len(value) > MAX_METADATA_KEYS:
        raise UnsupportedValue(param, f"metadata holds at most {MAX_METADATA_KEYS} keys", code="invalid_value")
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise UnsupportedValue(param, "metadata keys must be non-empty strings", code="invalid_value")
        if len(key) > MAX_METADATA_KEY_CHARS:
            raise UnsupportedValue(param, f"metadata key {key[:MAX_METADATA_KEY_CHARS]!r}... is longer than "
                                          f"{MAX_METADATA_KEY_CHARS} characters", code="invalid_value")
        _refuse_control_characters(key, f"metadata key {key!r}", param)
        if not isinstance(item, str):
            raise UnsupportedValue(param, f"metadata value for {key!r} must be a string", code="invalid_value")
        if len(item) > MAX_METADATA_VALUE_CHARS:
            raise UnsupportedValue(param, f"metadata value for {key!r} is longer than "
                                          f"{MAX_METADATA_VALUE_CHARS} characters", code="invalid_value")
        _refuse_control_characters(item, f"metadata value for {key!r}", param)
    return value


def check_namespace(value: Any, param: str = "namespace") -> str:
    """A RAG namespace: 1-64 of A-Z, a-z, 0-9, '.', '_', ':' or '-', starting with a letter or digit."""
    if not isinstance(value, str) or not NAMESPACE_SHAPE.fullmatch(value):
        raise UnsupportedValue(param, "namespace must be 1-64 characters of A-Z, a-z, 0-9, '.', '_', ':' or '-', "
                                      "starting with a letter or digit", code="invalid_value")
    return value


# --------------------------------------------------------------------------
# The request
# --------------------------------------------------------------------------


# Fields some provider has no parameter for, each with the value that asks for what a model does anyway (OpenAI's
# own default). Such a provider is not sent the field, and refuses any other value (InferRouteRequest.asks_for).
# A seed has none: 0 is a seed like any other.
NOTHING_ASKED: dict[str, Any] = {
    "frequency_penalty": 0, "presence_penalty": 0, "logit_bias": {}, "verbosity": "medium"}


class InferRouteRequest(_Strict):
    messages: list[InferRouteMessage]
    model: str

    # Output length: OpenAI has two names for one setting.
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_CAP)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_CAP)

    # Sampling. None means "not set": providers use their own defaults.
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    stop: list[str] | None = None
    seed: int | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)

    tools: list[Tool] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None
    reasoning_effort: ReasoningEffort | None = None
    # Accepted as OpenAI's API takes it, and never sent on: providers are told
    # the tenant's upstream ID instead (routes._named_upstream, SEC-G12).
    user: str | None = Field(default=None, max_length=MAX_END_USER_ID_CHARS)

    n: int | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None

    stream: bool = False
    stream_options: StreamOptions | None = None

    # InferRoute's own fields: used by the gateway, never sent upstream.
    # metadata attributes the call in usage_log (campaign, run_id, ...).
    metadata: dict[str, Any] | None = None
    namespace: str | None = None
    # The lifetime of the Claude cache breakpoints the gateway adds (after the
    # system prompt, and automatic caching for the tail), or "off" for none.
    # None is the default, "5m". Calls OpenAI-compatible providers serve ignore it.
    prompt_cache: Literal["5m", "1h", "off"] | None = None

    # Accepted so stock clients work, never forwarded: it would keep the
    # tenant's completions in the gateway's own OpenAI account.
    store: bool | None = None

    # OpenAI's own fields, sent only when OpenAI serves the call (OPENAI_FIELDS
    # in app/adapters/openai.py says what other providers do with each).
    service_tier: str | None = None
    safety_identifier: str | None = Field(default=None, max_length=MAX_END_USER_ID_CHARS)
    prompt_cache_key: str | None = None
    prompt_cache_retention: Literal["in_memory", "24h"] | None = None
    verbosity: Literal["low", "medium", "high"] | None = None
    logit_bias: dict[str, int] | None = None
    prediction: dict[str, Any] | None = None
    web_search_options: dict[str, Any] | None = None
    modalities: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _null_sets_nothing(cls, body: Any) -> Any:
        """The body less the unknown fields that are null (`functions`, `audio`): null cannot change an answer."""
        if not isinstance(body, dict):
            return body
        return {field: value for field, value in body.items() if value is not None or field in cls.model_fields}

    @field_validator("model")
    @classmethod
    def _canonical_model(cls, value: str) -> str:
        # Routing ignores surrounding whitespace, so the model the gateway
        # keeps (in usage_log, the cache key, x_routing) does too: a name
        # padded past its column must not cost the call its usage row.
        model = value.strip()
        # Its length first: the other check goes letter by letter, and over 28 million of them held every other
        # call for more than a second, for a 400 that costs its sender nothing (GATE-SK1).
        if len(model) > MAX_MODEL_CHARS:
            raise UnsupportedValue("", f"model is longer than {MAX_MODEL_CHARS} characters", code="invalid_value")
        _refuse_control_characters(model, "model", param="")
        return model

    @field_validator("stream", mode="before")
    @classmethod
    def _null_is_not_streaming(cls, value: Any) -> Any:
        return False if value is None else value  # OpenAI's API takes null for its default

    @field_validator("service_tier")
    @classmethod
    def _priced_service_tier(cls, value: str | None) -> str | None:
        # The tier sets the price (OpenAI's "flex" is half the standard rate),
        # so a tier the price table has no rates for would be billed wrong.
        if value is not None and value not in PRICED_SERVICE_TIERS:
            raise UnsupportedValue("", f"service_tier {value[:64]!r} is not supported: the gateway has no price for "
                                       f"it, so it could not bill the call. Use one of {list(PRICED_SERVICE_TIERS)}")
        return value

    @field_validator("modalities")
    @classmethod
    def _text_only(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and value != ["text"]:
            raise UnsupportedValue("", "only text replies are supported: modalities must be [\"text\"]")
        return value

    @field_validator("stop", mode="before")
    @classmethod
    def _stop_as_list(cls, value: Any) -> Any:
        # OpenAI accepts one string or a list; everything downstream sees a list.
        return [value] if isinstance(value, str) else value

    @field_validator("namespace")
    @classmethod
    def _check_namespace(cls, value: str | None) -> str | None:
        # An empty namespace means no retrieval, as before.
        return value if not value else check_namespace(value, param="")

    @field_validator("metadata")
    @classmethod
    def _check_metadata(cls, value: dict[str, Any] | None) -> dict[str, str] | None:
        # param "": the error is about this field itself, which pydantic's loc already names.
        return None if value is None else check_metadata(value, param="")

    @model_validator(mode="after")
    def _check_cross_field_rules(self) -> "InferRouteRequest":
        if not self.messages:
            raise UnsupportedValue("messages", "messages must not be empty", code="missing_required_parameter")
        if (self.max_tokens is not None and self.max_completion_tokens is not None
                and self.max_tokens != self.max_completion_tokens):
            raise UnsupportedValue("max_completion_tokens",
                                   "max_tokens and max_completion_tokens disagree; send one of them",
                                   code="invalid_value")
        if self.n not in (None, 1):
            raise UnsupportedValue("n", "InferRoute returns one choice per request; n must be 1")
        if self.logprobs or self.top_logprobs:
            raise UnsupportedValue("logprobs", "logprobs are not supported")
        self._check_tool_choice()
        self._check_enforced_schemas()
        self._refuse_deep_nesting()
        self._refuse_non_finite_numbers()
        return self

    def _refuse_deep_nesting(self) -> None:
        """Refuse JSON the gateway could take and never write again: pydantic stops at about 255 levels.

        The cache key, the budget bound and every payload are written from
        this model, so such a request used to be a 500 on its first use.
        """
        places: dict[str, Any] = {field: True for field in _FREE_FORM_FIELDS if getattr(self, field) is not None}
        if any(message.annotations for message in self.messages):
            places["messages"] = {"__all__": {"annotations"}}
        for field, place in places.items():
            try:
                self.model_dump(mode="json", include={field: place})
            except ValueError:
                raise UnsupportedValue(field, f"{field} nests too deep", code="invalid_value") from None

    def _refuse_non_finite_numbers(self) -> None:
        """Refuse NaN, Infinity and 1e999: Python reads all three from a body, and JSON has none of them.

        No provider can be sent one. Claude's SDK raised on it, which counted
        as a failure of Claude's, so a handful of such requests from one
        tenant took Claude away from all of them; elsewhere it went out as
        null, a schema the caller did not write.
        """
        for param, value in self._free_form_json():
            try:
                json.dumps(value, allow_nan=False)
            except ValueError:
                raise UnsupportedValue(param, f"{param} holds NaN, Infinity or a number too large for JSON",
                                       code="invalid_value") from None

    def _free_form_json(self) -> Iterator[tuple[str, Any]]:
        """The JSON of the caller's own making that can go to a provider, after the field it came in."""
        for index, tool in enumerate(self.tools or ()):
            if tool.function.parameters:
                yield f"tools[{index}].function.parameters", tool.function.parameters
        if isinstance(self.response_format, JSONSchemaFormat) and self.response_format.json_schema.schema_:
            yield "response_format.json_schema.schema", self.response_format.json_schema.schema_
        for field in ("prediction", "web_search_options"):
            if getattr(self, field):
                yield field, getattr(self, field)

    def asks_for(self, field: str) -> bool:
        """Whether `field` is set to something that can change the answer: not unset, nor its NOTHING_ASKED value."""
        value = getattr(self, field)
        return value is not None and value != NOTHING_ASKED.get(field)

    @property
    def searches_the_web(self) -> bool:
        """Whether the call asks for a web search. A provider that does not search refuses the field, and is skipped."""
        return self.web_search_options is not None

    def _enforced_schemas(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Each schema a provider or the gateway holds the reply to, after the field it came in.

        Not a tool's without `strict`: the model only reads that one, and it goes out as written.
        """
        if isinstance(self.response_format, JSONSchemaFormat) and self.response_format.json_schema.schema_:
            yield "response_format.json_schema.schema", self.response_format.json_schema.schema_
        for index, tool in enumerate(self.tools or ()):
            if tool.function.strict and tool.function.parameters:
                yield f"tools[{index}].function.parameters", tool.function.parameters

    def _check_enforced_schemas(self) -> None:
        """Bound the schemas' size in all, then refuse a reference that leaves one.

        The size first, for whatever walks a schema does so on the event
        loop: this check for references, and the rewrite for Claude, which
        takes over a second at 10 MB.
        """
        left = settings.json_schema_max_chars
        for param, schema in self._enforced_schemas():
            left -= _schema_chars(schema, param)
            if left < 0:
                raise UnsupportedValue(param, "the request's JSON schemas (response_format's, and those of strict "
                                              f"tools) hold more than {settings.json_schema_max_chars} characters "
                                              "in all", code="invalid_value")
            _refuse_remote_reference(schema, param)

    def _check_tool_choice(self) -> None:
        choice = self.tool_choice
        tool_names = {tool.function.name for tool in self.tools or []}
        if choice == "required" and not tool_names:
            raise UnsupportedValue("tool_choice", "tool_choice 'required' needs at least one tool",
                                   code="invalid_value")
        if isinstance(choice, NamedToolChoice) and choice.function.name not in tool_names:
            raise UnsupportedValue("tool_choice",
                                   f"tool_choice names {shortened(choice.function.name)!r}, which is not in tools",
                                   code="invalid_value")

    @property
    def output_cap(self) -> int | None:
        """The caller's output-token limit, whichever name it came under."""
        return self.max_completion_tokens or self.max_tokens

    @property
    def has_images(self) -> bool:
        return any(m.has_images for m in self.messages)

    @property
    def has_tool_turns(self) -> bool:
        """True when the conversation already contains tool calls or tool results."""
        return any(m.role == "tool" or m.tool_calls for m in self.messages)

    @property
    def wants_structured_output(self) -> bool:
        return self.response_format is not None and self.response_format.type != "text"

    @property
    def may_write_one_hour_cache(self) -> bool:
        """True when a Claude call for this request may write 1-hour cache entries, billed at their own rate."""
        if self.prompt_cache == "1h":
            return True
        placed = [tool.cache_control for tool in self.tools or ()]
        for message in self.messages:
            if isinstance(message.content, list):
                placed += [part.cache_control for part in message.content if isinstance(part, TextPart)]
        return any(mark is not None and mark.ttl == "1h" for mark in placed)


# --------------------------------------------------------------------------
# What adapters return
# --------------------------------------------------------------------------

FinishReason = Literal["stop", "length", "tool_calls", "content_filter"]

# The service tier of a call whose usage nobody can read (InferRouteUsage.not_reported).
USAGE_NOT_REPORTED = "not_reported"


class InferRouteUsage(BaseModel):
    # input_tokens is INCLUSIVE: uncached input + cache reads + cache writes,
    # the same meaning as OpenAI's prompt_tokens.
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # The part of cache_write_tokens written to 1-hour entries (Claude), billed
    # at their own rate; the rest are 5-minute writes.
    cache_write_1h_tokens: int = 0
    # Where the provider ran the call, when it says ("global", "us"): some
    # regions are billed at a premium (app/routing/pricing.py).
    inference_geo: str | None = None
    # The service tier that served the call, when the provider says (OpenAI's
    # "default", Claude's "standard"): the price table prices only standard ones.
    service_tier: str | None = None

    @classmethod
    def not_reported(cls) -> "InferRouteUsage":
        """The usage of a finished reply whose provider sent none that can be read.

        Its zeros are not counts. A tier the price table has no rates for
        makes the call's cost unknown, never $0.
        """
        return cls(input_tokens=0, output_tokens=0, service_tier=USAGE_NOT_REPORTED)

    @property
    def reported(self) -> bool:
        return self.service_tier != USAGE_NOT_REPORTED


class ModelUsage(InferRouteUsage):
    """Usage of one model within a reply that more than one model worked on."""

    model: str


class UrlCitation(BaseModel):
    """A web page that `content[start_index:end_index]` cites."""

    start_index: int
    end_index: int
    title: str
    url: str

    @field_validator("title", "url")
    @classmethod
    def _can_be_written(cls, text: str) -> str:
        return writable_text(text)  # here, not with the reply's: a stream sends it before there is a reply


class Annotation(BaseModel):
    """OpenAI's message annotation: its web search writes one per citation."""

    type: Literal["url_citation"]
    url_citation: UrlCitation


class InferRouteResponse(BaseModel):
    id: str = ""
    content: str | None = None
    model: str  # the model that actually answered
    usage: InferRouteUsage
    provider: str
    latency_ms: float = 0.0
    tool_calls: list[ToolCall] | None = None
    finish_reason: FinishReason = "stop"
    stop_reason: str | None = None  # the provider's own value, kept when it maps loosely
    # It stopped for a reason of the provider's that says neither "done" nor "the cap was reached": never cached,
    # since the next call may get the whole answer. For the gateway alone, so it is written nowhere.
    unfinished: bool = Field(default=False, exclude=True)
    refusal: str | None = None
    refusal_category: str | None = None
    # Set when several models billed for one reply (a server-side fallback):
    # each entry is priced at its own model's rates.
    billed_usage: list[ModelUsage] | None = None
    fallback_from: str | None = None  # the model that declined, when a fallback answered
    # Request fields the provider could not take and the adapter left out.
    dropped_params: list[str] = Field(default_factory=list)
    # Request fields sent as another value, by name, with the value sent
    # (reasoning_effort "none" on a model that always thinks went as "low").
    adjusted_params: dict[str, str] = Field(default_factory=dict)
    # The reply's reasoning (Claude's thinking blocks), for the client to send back.
    reasoning_details: list[ReasoningDetail] | None = None
    # The pages an answer cites (OpenAI's web search): kept with a cached reply, so a hit names its sources too.
    annotations: list[Annotation] | None = None
    # OpenAI's own reply fields, passed on as OpenAI sent them.
    system_fingerprint: str | None = None
    service_tier: str | None = None
    completion_tokens_details: dict[str, Any] | None = None
    # The gateway's own tier label (cheap | standard | premium) for the provider
    # and model that answered, set by routing; not OpenAI's service_tier. It
    # is stored with a cached reply, so a hit reports the tier that answered.
    routing_tier: str | None = None

    @model_validator(mode="after")
    def _every_text_can_be_written(self) -> "InferRouteResponse":
        """Half of a letter in a provider's reply was a 500 as the reply was written: the answer paid for, and lost."""
        _make_writable(self)
        return self


def _make_writable(model: BaseModel) -> None:
    """Every text in `model`, and in the models it holds, as UTF-8 can carry it (writable_text)."""
    for name, value in model.__dict__.items():
        if isinstance(value, str):
            model.__dict__[name] = writable_text(value)
        for held in value if isinstance(value, list) else (value,):
            if isinstance(held, BaseModel):
                _make_writable(held)


class OpenAIChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    # The time of the reply. A plain default would be evaluated once, at import.
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[dict]
    usage: dict


def message_text(message: object) -> str:
    """The text of any message-like object: an InferRouteMessage, or a test double with .content."""
    if isinstance(message, InferRouteMessage):
        return message.text
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else ""
