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
"""
import base64
import struct
from dataclasses import dataclass
from typing import Literal

from app.auth.authenticator import Principal
from app.gateway.errors import GatewayError
from app.routing.pricing import CallCost

EncodingFormat = Literal["float", "base64"]
_ENCODING_FORMATS: tuple[EncodingFormat, ...] = ("float", "base64")

# The request fields OpenAI's embeddings API takes. Token-array inputs are
# not among the inputs taken here (_embedding_inputs in routes.py).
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


def _encoded(vector: list[float], encoding_format: EncodingFormat) -> list[float] | str:
    if encoding_format == "float":
        return vector
    # OpenAI's base64 is the vector's float32 values, little-endian: what the
    # SDKs decode (numpy.frombuffer(..., dtype="float32")).
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def embeddings_reply(vectors: list[list[float]], request: EmbeddingRequest, *, prompt_tokens: int,
                     cost: CallCost) -> dict:
    """OpenAI's embeddings list, with InferRoute's cost_usd and x_routing.

    `prompt_tokens` is what the call was charged for: the provider's own
    count, or the bound when it gave none (cost status "estimated").
    """
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": index, "embedding": _encoded(vector, request.encoding_format)}
                 for index, vector in enumerate(vectors)],
        "model": request.model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
        "cost_usd": cost.usd,
        "x_routing": {"provider": "openai", "model": request.model, "cost_status": cost.status},
    }
