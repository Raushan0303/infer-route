import logging
from dataclasses import dataclass

import httpx

from app.core.config import settings

logger = logging.getLogger("inferroute")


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

    async def embed_with_usage(self, texts: list[str]) -> tuple[list[list[float]], int | None]:
        """The embeddings, in input order, and the tokens the provider billed (None when it does not say)."""
        client = self._get_client()
        resp = await client.post(
            "/embeddings",
            json={"input": texts, "model": self._model},
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
        tokens = (data.get("usage") or {}).get("prompt_tokens")
        return embeddings, tokens if isinstance(tokens, int) else None

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None
