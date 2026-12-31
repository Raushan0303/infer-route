"""The input tokens a request most likely used, for a stream that ended before its provider counted them.

Every OpenAI-compatible stream reports usage in its last chunk, so one that
breaks off never says what its prompt cost, and the provider bills it all the
same (app/gateway/routes.py _StreamAccounting).

An estimate, not a bound. The budget's bound (app/budget/estimate.py) counts
a token a byte, wide framing, and each image at the most any image can bill:
right for a hold, which is given back, but this figure is charged. So nothing
here is taken from the bound: what a hold covers may grow without a tenant
being charged more.
"""
import json
import math
from dataclasses import dataclass
from typing import Any

from app.gateway.models import ImagePart, InferRouteMessage, InferRouteRequest
from app.routing.model_catalog import context_window
from app.routing.pricing import family_of

# OpenAI's own rule of thumb for English, in UTF-8 bytes.
_BYTES_PER_TOKEN = 4
# As OpenAI's cookbook counts a chat: three tokens mark a message off and one
# is its role; three more open the reply.
_TOKENS_PER_MESSAGE = 4
_TOKENS_PER_REPLY = 3


@dataclass(frozen=True)
class _ImageTokens:
    """OpenAI's price of an image: its base alone at detail "low", plus so many tokens a 512-px tile otherwise."""

    base: int
    per_tile: int


# An image's size is not known here (its URL may be a link), so one is taken
# for the common 1024 x 1024, which OpenAI scales to 768 x 768: four tiles.
_TYPICAL_TILES = 4
# The figures app/routing/model_catalog.py quotes from OpenAI's guide. A model
# whose own were not read there is estimated as gpt-4o, the lower of the two:
# where nothing is known, the tenant is not charged the dearer guess.
_GPT_4O = _ImageTokens(base=85, per_tile=170)
_IMAGE_TOKENS = {"gpt-4o": _GPT_4O, "gpt-4o-mini": _ImageTokens(base=2833, per_tile=5667)}


def estimated_input_tokens(request: InferRouteRequest, model: str) -> int:
    """What `model` most likely counted for `request`; never more than its context window, where that is known."""
    text = math.ceil(_text_bytes(request) / _BYTES_PER_TOKEN)
    framing = _TOKENS_PER_MESSAGE * len(request.messages) + _TOKENS_PER_REPLY
    tokens = text + framing + sum(_image_tokens(image, model) for image in _images(request))
    window = context_window(model)
    return min(tokens, window) if window else tokens


def _text_bytes(request: InferRouteRequest) -> int:
    """The text an OpenAI-compatible model reads: the messages, the tools it may call, the schema it must follow."""
    size = sum(len(text.encode()) for message in request.messages for text in _message_texts(message))
    if request.tools:
        size += _json_bytes([tool.model_dump(mode="json", exclude_none=True) for tool in request.tools])
    if request.response_format is not None and request.response_format.type == "json_schema":
        size += _json_bytes(request.response_format.model_dump(mode="json", by_alias=True, exclude_none=True))
    return size


def _message_texts(message: InferRouteMessage) -> list[str]:
    """No reasoning_details: only Claude is sent them, and Claude counts its input as the reply starts."""
    calls = [text for call in message.tool_calls or () for text in (call.function.name, call.function.arguments)]
    return [message.text, message.name or "", message.refusal or "", *calls]


def _json_bytes(value: Any) -> int:
    # A schema is free-form, and may hold a lone surrogate, which has no UTF-8 of its own.
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(errors="surrogatepass"))


def _images(request: InferRouteRequest) -> list[ImagePart]:
    return [part for message in request.messages if isinstance(message.content, list)
            for part in message.content if isinstance(part, ImagePart)]


def _image_tokens(image: ImagePart, model: str) -> int:
    figures = _IMAGE_TOKENS.get(family_of(model), _GPT_4O)
    tiles = 0 if image.image_url.detail == "low" else _TYPICAL_TILES
    return figures.base + tiles * figures.per_tile
