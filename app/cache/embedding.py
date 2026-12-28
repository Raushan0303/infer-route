import asyncio
import logging
import httpx
from app.core.config import settings
from app.gateway.billing_context import report_gateway_embedding

logger = logging.getLogger("inferroute")


class EmbeddingService:
    """The semantic cache's embeddings. A request waits on embed() before its call, so each is bounded."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model: str = None,
        dim: int = None,
        timeout_s: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._model = model or settings.cache_embedding_model
        self._dim = dim or settings.cache_embedding_dim
        self._timeout_s = timeout_s
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(timeout_s),
            # One for every call in flight, as app/rag/embeddings.py has.
            limits=httpx.Limits(max_connections=settings.gateway_max_in_flight, max_keepalive_connections=20),
            transport=transport,
        )

    async def embed(self, text: str) -> list[float]:
        # httpx bounds each phase (connect, every read); this bounds the whole
        # call, so a server that answers byte by byte cannot hold a request.
        async with asyncio.timeout(self._timeout_s):
            resp = await self._client.post(
                "/embeddings",
                json={"input": text, "model": self._model},
            )
        resp.raise_for_status()
        data = resp.json()
        embedding = data["data"][0]["embedding"]
        # A paid call the gateway makes for itself: its row, attributed to the request's tenant (MON-08).
        tokens = (data.get("usage") or {}).get("prompt_tokens")
        await report_gateway_embedding("semantic_cache", provider="openai", model=self._model, text=text,
                                       tokens=tokens if isinstance(tokens, int) else None,
                                       bytes_per_token=settings.budget_bytes_per_token)
        return embedding

    @property
    def dim(self) -> int:
        return self._dim

    async def close(self):
        await self._client.aclose()
