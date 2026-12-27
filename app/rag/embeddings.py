import logging
import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from app.adapters.errors import ProviderError, ProviderUnreachable
from app.adapters.openai import status_error
from app.adapters.token_counts import token_count
from app.core.config import settings
from app.gateway.models import InferRouteResponse, InferRouteUsage

logger = logging.getLogger("inferroute")

# The provider behind every embedding: its usage rows and errors name it.
_PROVIDER = "openai"


@dataclass(frozen=True)
class EmbeddingCall:
    """One call to the embeddings API on the gateway's own key: the provider bills it."""
    tokens: int | None  # what it billed; None when the provider did not say


class RAGEmbeddingService:

    def __init__(self, base_url: str = "https://api.openai.com/v1", api_key: str = "", *,
                 transport: httpx.AsyncBaseTransport | None = None):
        self._base_url = base_url
        self._api_key = api_key
        self._model = settings.rag_embedding_model
        self._dim = settings.rag_embedding_dim
        self._transport = transport  # None: the network; a test passes httpx.MockTransport
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=httpx.Timeout(connect=5.0, read=30.0, write=5.0, pool=5.0),
                transport=self._transport,
            )
        return self._client

    async def embed(self, text: str) -> list[float]:
        client = self._get_client()
        resp = await client.post(
            "/embeddings",
            json={"input": text, "model": self._model},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["data"][0]["embedding"]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        embeddings, _ = await self.embed_with_usage(texts)
        return embeddings

    @property
    def model(self) -> str:
        return self._model

    async def embed_with_usage(self, texts: Sequence[str | list[int]], *, model: str | None = None, dimensions: int | None = None,
                               user: str | None = None) -> tuple[list[list[float]], int | None]:
        """The embeddings, in input order, and the tokens the provider billed (None when it does not say).

        Each of `texts` is a text, or its token ids (/v1/embeddings takes both).
        `model` defaults to the RAG model: RAG's stored vectors are all of it.
        A failure is a ProviderError, so the caller gets the status it stands
        for: a 429 with its Retry-After, the caller's own 400, a 502 for an outage.
        """
        body: dict = {"input": list(texts), "model": model or self._model}
        if dimensions is not None:
            body["dimensions"] = dimensions
        if user is not None:
            body["user"] = user
        data = await self._post_embeddings(body)
        tokens = _billed_tokens(data)
        embeddings = _vectors(data, len(texts))
        if embeddings is None:
            raise _unusable(data, tokens, body["model"])
        return embeddings, tokens

    async def _post_embeddings(self, body: dict) -> dict:
        """The embeddings API's JSON reply to `body`; any failure to get one, as a ProviderError."""
        try:
            resp = await self._get_client().post("/embeddings", json=body)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise ProviderUnreachable(_PROVIDER) from None
        except httpx.ReadTimeout:
            # The request went out and no answer came: the API may have run it, and bill it
            # (X-InferRoute-Billed: maybe, so a client does not pay twice by retrying on the status).
            raise ProviderError.no_answer(_PROVIDER, "timed out waiting for the embeddings API",
                                          model=body.get("model")) from None
        except (httpx.ReadError, httpx.RemoteProtocolError):
            raise ProviderError.no_answer(_PROVIDER, "the connection to the embeddings API dropped before it "
                                          "answered", model=body.get("model"), status=502) from None
        except httpx.TimeoutException:
            raise ProviderError.unavailable(_PROVIDER, "timed out waiting for the embeddings API", status=504) from None
        except httpx.TransportError:
            raise ProviderError.unavailable(_PROVIDER, "could not reach the embeddings API") from None
        if resp.status_code >= 400:
            raise status_error(_PROVIDER, resp, self._api_key, overflow_param="input")
        try:
            data = resp.json()
        except (ValueError, RecursionError):  # not JSON, or nested past what the stack holds
            raise ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API") from None
        if not isinstance(data, dict):
            raise ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API")
        return data

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


def _billed_tokens(data: dict) -> int | None:
    """The tokens the reply says it billed; None when it says nothing that is a count, which charges the bound.

    Never an exception: the vectors beside a broken `usage` are good, and
    paid for (GATE-SK2). Zero is none: every input has a token.
    """
    usage = data.get("usage")
    try:
        return token_count(usage.get("prompt_tokens") if isinstance(usage, dict) else None) or None
    except ValueError:
        return None


def _vectors(data: dict, count: int) -> list[list[float]] | None:
    """The reply's `count` vectors in input order, or None when it does not hold one for each input."""
    try:
        entries = sorted(data["data"], key=lambda entry: entry["index"])
        vectors = [entry["embedding"] for entry in entries]
    except (KeyError, TypeError):
        return None
    if [entry["index"] for entry in entries] != list(range(count)) or not all(map(_is_vector, vectors)):
        return None
    return vectors


def _is_vector(value: object) -> bool:
    """A list of numbers that fit float32, which a vector is made of. In C: a reply can hold six million of them."""
    if not isinstance(value, list) or not value:
        return False
    try:
        return math.isfinite(sum(array("f", value)))  # one NaN or Infinity in it makes the sum one
    except (TypeError, OverflowError):
        return False


def _unusable(data: dict, tokens: int | None, model: str) -> ProviderError:
    """The failure for a 200 without a vector for each input.

    The provider ran the call when it says what it billed, or sent vectors at
    all: a reply to pay for once, and to say `yes` about, so that no client
    pays again without deciding to. Otherwise nothing says it ran.
    """
    if tokens is None and not data.get("data"):
        return ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API")
    usage = InferRouteUsage.not_reported() if tokens is None else InferRouteUsage(input_tokens=tokens, output_tokens=0)
    return ProviderError.unusable_reply(
        _PROVIDER, "its reply did not hold a usable vector for each input", code="unusable_reply",
        billed=InferRouteResponse(model=model, usage=usage, provider=_PROVIDER))
