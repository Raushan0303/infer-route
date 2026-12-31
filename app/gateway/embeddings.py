"""POST /v1/embeddings in OpenAI's wire format: what a request may ask for, and the reply it gets.

The route (app/gateway/routes.py) meters the call; this module decides
everything else, with chat's rules:

- The model the request names is the model that embeds. A name no provider
  here serves is a 404 model_not_found, as on chat: vectors from another
  model would quietly corrupt the caller's vector store.
- `dimensions` goes to a model that can shorten its vectors, up to their
  full size; on any other model it is a 400, never ignored.
- A key with a model allowlist may embed with the models it lists, and with
  the configured model (which every key used before the field was read, and
  which RAG uses for every key); any other is a 403 model_not_allowed, as on
  chat.
- An unknown field is a 400 that names it.
- The reply is OpenAI's list with `usage`, plus InferRoute's `cost_usd` and
  `x_routing`, as on chat. `encoding_format: "base64"` (which the OpenAI SDK
  asks for unless told otherwise) is little-endian float32, as OpenAI sends it.

ObservedEmbeddings is the provider call itself, seen and accounted for as a
chat attempt is. /v1/embeddings, RAG and a chat's retrieval all embed through it.
"""
import asyncio
import base64
import json
import math
import struct
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.adapters.errors import ProviderError
from app.auth.authenticator import Principal
from app.gateway.errors import GatewayError
from app.gateway.models import InferRouteUsage
from app.observability import genai
from app.observability.attempts import observed
from app.observability.metrics import gateway_overloaded_total
from app.rag.embeddings import VECTORS_PER_STEP, EmbeddingCall
from app.resilience.in_flight import backend_answered, backend_full, enter_backend
from app.routing.pricing import CallCost

# The provider behind every embedding: its usage rows, metrics and errors name it.
EMBEDDING_PROVIDER = "openai"

_BACKEND = "embeddings"  # as the gateway's places are shared out (app/resilience/in_flight.py)

EncodingFormat = Literal["float", "base64"]
_ENCODING_FORMATS: tuple[EncodingFormat, ...] = ("float", "base64")

# One thing to embed: a text, or a text the caller has already cut into token ids.
EmbeddingInput = str | list[int]

# The request fields OpenAI's embeddings API takes.
_FIELDS = frozenset({"input", "model", "dimensions", "encoding_format", "user"})


@dataclass(frozen=True)
class EmbeddingModel:
    """One embedding model OpenAI serves: its vector size, and whether `dimensions` can shorten it."""

    dimensions: int
    shortens: bool


# Source: OpenAI's embeddings guide (text-embedding-3-small makes 1,536
# numbers and text-embedding-3-large 3,072, and both take `dimensions`;
# ada-002 makes 1,536 and does not). Every model here is priced in
# EMBEDDING_PRICES (app/routing/pricing.py).
EMBEDDING_MODELS: dict[str, EmbeddingModel] = {
    "text-embedding-3-small": EmbeddingModel(dimensions=1536, shortens=True),
    "text-embedding-3-large": EmbeddingModel(dimensions=3072, shortens=True),
    "text-embedding-ada-002": EmbeddingModel(dimensions=1536, shortens=False),
}


@dataclass(frozen=True)
class EmbeddingRequest:
    """What the caller asked for, checked: every field has a value the provider will honour."""

    model: str
    dimensions: int | None
    encoding_format: EncodingFormat
    user: str | None


def read_embedding_request(body: dict, *, configured_model: str) -> EmbeddingRequest:
    """The request's model and options, or the 400/404 that says what is wrong. `input` is checked apart.

    A request that names no model gets `configured_model` (the gateway's RAG
    embedding model), as every request did before the field was read.
    """
    unknown = sorted(set(body) - _FIELDS)
    if unknown:
        raise GatewayError(400, f"Unrecognized request argument supplied: {unknown[0]}",
                           code="unsupported_parameter", param=unknown[0])
    model = _model(body.get("model"), configured_model)
    return EmbeddingRequest(
        model=model,
        dimensions=_dimensions(body.get("dimensions"), model),
        encoding_format=_encoding_format(body.get("encoding_format")),
        user=_user(body.get("user")),
    )


def token_inputs(value: object, *, max_inputs: int, max_tokens: int) -> list[EmbeddingInput] | None:
    """`input` as a list of token arrays when it is one (or several), or the 400 that says what is wrong.

    None when it is not tokens at all, but text: the route reads that, with
    the limits RAG's texts have. LangChain, among others, cuts a text into
    tokens itself and sends only the ids.
    """
    if not isinstance(value, list) or not value or isinstance(value[0], str):
        return None
    one_array = not isinstance(value[0], list)
    arrays = [value] if one_array else value
    if len(arrays) > max_inputs:
        raise GatewayError(400, f"input has {len(arrays)} items; at most {max_inputs} are taken per request",
                           code="invalid_value", param="input")
    for index, tokens in enumerate(arrays):
        where = "input" if one_array else f"input[{index}]"
        if not isinstance(tokens, list) or not tokens or not all(_is_token(t) for t in tokens):
            raise GatewayError(400, f"{where} must be text or a non-empty list of token ids (whole numbers from 0), "
                                    "and one request holds one kind or the other", code="invalid_value", param=where)
        if len(tokens) > max_tokens:
            raise GatewayError(400, f"{where} has more than {max_tokens} tokens", code="invalid_value", param=where)
    return arrays


def _is_token(value: object) -> bool:
    # bool is an int in Python, and True would go out as a token.
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def input_tokens_bound(given: EmbeddingInput, *, bytes_per_token: float) -> int:
    """The most tokens the provider can bill for `given`: an array is its own exact count."""
    if isinstance(given, str):
        return math.ceil(len(given.encode()) / bytes_per_token)
    return len(given)


def check_embedding_model_allowed(principal: Principal, model: str, *, configured_model: str) -> None:
    """The 403 for a model the key's allowlist does not name; the configured model always passes.

    An allowlist was written for chat models ("claude-*"). Before the request's
    model was read, every key embedded with the configured model, and RAG
    still does, so refusing it would break keys that worked. Another model
    costs up to 6.5x as much (text-embedding-3-large), so the key must list it.
    """
    if model == configured_model or not principal.allowed_models or principal.may_use_model(model):
        return
    raise GatewayError(403, f"This API key may not use the model {model[:256]!r}. It may use: "
                            f"{', '.join(principal.allowed_models)} (and {configured_model} for embeddings)",
                       error_type="permission_error", code="model_not_allowed", param="model")


def _model(value: object, configured_model: str) -> str:
    if value is None:
        return configured_model
    if not isinstance(value, str):
        raise GatewayError(400, "model must be a string", code="invalid_value", param="model")
    model = value.strip()
    if model not in EMBEDDING_MODELS and model != configured_model:
        served = ", ".join(sorted(EMBEDDING_MODELS))
        raise GatewayError(404, f"The embedding model {model[:256]!r} is not served here. Models served: {served}",
                           code="model_not_found", param="model")
    return model


def _dimensions(value: object, model: str) -> int | None:
    if value is None:
        return None
    spec = EMBEDDING_MODELS.get(model)
    if spec is None or not spec.shortens:
        raise GatewayError(400, f"{model} does not take dimensions: its vectors have one fixed size",
                           code="unsupported_value", param="dimensions")
    # bool is an int in Python, and True would go out as 1.
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= spec.dimensions:
        raise GatewayError(400, f"dimensions must be an integer from 1 to {spec.dimensions} for {model}",
                           code="invalid_value", param="dimensions")
    return value


def _encoding_format(value: object) -> EncodingFormat:
    if value is None:
        return "float"
    for known in _ENCODING_FORMATS:
        if value == known:
            return known
    raise GatewayError(400, "encoding_format must be 'float' or 'base64'", code="invalid_value",
                       param="encoding_format")


def _user(value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise GatewayError(400, "user must be a string", code="invalid_value", param="user")
    return value


def _encoded(vector: Sequence[float], encoding_format: EncodingFormat) -> str:
    """The vector as JSON."""
    if encoding_format == "base64":
        # OpenAI's base64 is the vector's float32 values, little-endian: what the
        # SDKs decode (numpy.frombuffer(..., dtype="float32")).
        return f'"{base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")}"'
    # The digits that make a float32 again: always 9, or 7 where they do (0.1, not 0.100000001).
    digits = 7 if all(struct.pack("f", float(f"{x:.7g}")) == struct.pack("f", x) for x in vector) else 9
    written = ",".join([f"%.{digits}g"] * len(vector)) % tuple(vector)
    if "n" in written:
        raise ValueError("NaN and Infinity cannot be written as JSON")
    return f"[{written}]"


async def embeddings_reply(vectors: Sequence[Sequence[float]], request: EmbeddingRequest, *, prompt_tokens: int,
                           cost: CallCost) -> AsyncIterator[bytes]:
    """OpenAI's embeddings list as JSON, with InferRoute's cost_usd and x_routing, a piece at a time.

    `prompt_tokens` is what the call was charged for: the provider's own
    count, or the bound when it gave none (cost status "estimated").

    Written here and not by FastAPI, which walks a returned dict number by
    number and then writes it in one go: 4.6 s of the event loop for the
    largest reply (SEC-R1), and 80 MiB of text. A vector at a time, sent
    before the next is written, with the loop let go now and then.
    """
    head = '{"object":"list","data":['
    for index, vector in enumerate(vectors):
        yield (f'{head}{{"object":"embedding","index":{index},'
               f'"embedding":{_encoded(vector, request.encoding_format)}}}').encode()
        head = ","
        if index % VECTORS_PER_STEP == 0:
            await asyncio.sleep(0)
    after = _json({
        "model": request.model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
        "cost_usd": cost.usd,
        "x_routing": {"provider": "openai", "model": request.model, "cost_status": cost.status},
    })
    yield b"]," + after[1:]


def _json(value: Any) -> bytes:
    """`value` as FastAPI's own replies write it."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class EmbeddingsClient(Protocol):
    """What makes the call: app/rag/embeddings.py RAGEmbeddingService."""

    @property
    def model(self) -> str: ...

    async def embed_with_usage(self, texts: list[str], *, model: str | None = None, dimensions: int | None = None,
                               user: str | None = None) -> tuple[Sequence[Sequence[float]], int | None]: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class _Provider:
    """The provider as the attempt observer names it."""

    provider_id: str


@dataclass(frozen=True)
class _Embedded:
    """One answered call: what the observer puts on its span (model, usage), and the vectors."""

    vectors: Sequence[Sequence[float]]
    tokens: int | None
    model: str

    @property
    def usage(self) -> InferRouteUsage | None:
        return None if self.tokens is None else InferRouteUsage(input_tokens=self.tokens, output_tokens=0)


_answered: ContextVar[list[EmbeddingCall] | None] = ContextVar("inferroute_answered_embeddings", default=None)


@contextmanager
def answered_embeddings() -> Iterator[list[EmbeddingCall]]:
    """The embedding calls made inside this block that were answered, so billed, whatever became of the work after."""
    calls: list[EmbeddingCall] = []
    token = _answered.set(calls)
    try:
        yield calls
    finally:
        _answered.reset(token)


class ObservedEmbeddings:
    """The embeddings client, each of its calls observed as a provider attempt (app/observability/attempts.py).

    Without it an embeddings endpoint that failed every call moved no metric:
    the provider error alert could not see it, no line said why, and the
    access line named no provider. A call the provider answers from here on
    counts in inferroute_provider_attempts_total, gets its span, and a
    failure its WARNING line.
    """

    def __init__(self, client: EmbeddingsClient):
        self._client = client

    @property
    def model(self) -> str:
        return self._client.model

    async def embed_with_usage(self, texts: list[str], *, model: str | None = None, dimensions: int | None = None,
                               user: str | None = None) -> tuple[Sequence[Sequence[float]], int | None]:
        """Raises ProviderError.share_full, with nothing sent, when the API has all the calls one backend may have now."""
        asked = model or self._client.model
        if backend_full(_BACKEND):
            gateway_overloaded_total.labels(cause="provider_share").inc()
            raise ProviderError.share_full(EMBEDDING_PROVIDER)
        leave = enter_backend(_BACKEND)

        async def call(_provider: _Provider) -> _Embedded:
            vectors, tokens = await self._client.embed_with_usage(texts, model=asked, dimensions=dimensions, user=user)
            return _Embedded(vectors, tokens, asked)

        try:
            answered = await observed(call, model_for=lambda _provider: asked,
                                      operation=genai.EMBEDDINGS)(_Provider(EMBEDDING_PROVIDER))
        except ProviderError as error:
            if error.from_provider:
                backend_answered(_BACKEND)
            raise
        finally:
            leave()
        backend_answered(_BACKEND)
        collected = _answered.get()
        if collected is not None:
            collected.append(EmbeddingCall(answered.tokens))
        return answered.vectors, answered.tokens

    async def close(self) -> None:
        await self._client.close()
