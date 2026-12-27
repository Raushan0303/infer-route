import logging
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from app.adapters.errors import ProviderError, ProviderUnreachable
from app.adapters.openai import status_error
from app.core.config import settings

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
        try:
            embeddings = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
        except (KeyError, TypeError):
            raise ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API") from None
        tokens = (data.get("usage") or {}).get("prompt_tokens")
        return embeddings, tokens if isinstance(tokens, int) else None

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
        except ValueError:
            raise ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API") from None
        if not isinstance(data, dict):
            raise ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API")
        return data

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None
