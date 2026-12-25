import time
import httpx
from app.gateway.models import (
    InferRouteRequest,
    InferRouteResponse,
    InferRouteUsage,
)


# Current Claude models reject sampling parameters (temperature/top_p/top_k):
# removed on Opus 4.7+ and the 5.x family, non-default values rejected on
# Sonnet 5.5 / Haiku 5.5. Only these older families still accept them.
_SAMPLING_FAMILIES = (
    "claude-3", "claude-haiku-4-5", "claude-sonnet-4-",
    "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2", "claude-opus-4-5", "claude-opus-4-6",
)


def accepts_sampling(model: str) -> bool:
    return model.startswith(_SAMPLING_FAMILIES)


class AnthropicAdapter:

    def __init__(
        self,
        base_url: str,
        api_key: str,
        max_connections: int = 100,
        connect_timeout: int = 10,
        read_timeout: int = 120,
        provider_id: str = "anthropic",
        model: str = "claude-sonnet-5-5",
        model_mapping: dict | None = None,
    ):
        self._provider_id = provider_id
        self._model = model
        self._model_mapping = model_mapping or {}
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            timeout=httpx.Timeout(connect=connect_timeout, read=read_timeout, write=30, pool=5),
            limits=httpx.Limits(max_connections=max_connections),
        )

    def resolve_model(self, requested: str) -> str:
        """Gateway aliases ("auto", "gpt-4o", ...) are not Anthropic model names.

        An explicit claude-* name passes through; anything else becomes this
        provider's configured model.
        """
        if requested in self._model_mapping:
            return self._model_mapping[requested]
        if requested.startswith("claude-"):
            return requested
        return self._model

    def _payload(self, request: InferRouteRequest) -> dict:
        system_prompt = ""
        messages = []
        for m in request.messages:
            if m.role == "system":
                system_prompt = m.content
            else:
                messages.append({"role": m.role, "content": m.content})
        model = self.resolve_model(request.model)
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": request.max_tokens or 4096,
        }
        if accepts_sampling(model):
            payload["temperature"] = request.temperature
        if system_prompt:
            payload["system"] = system_prompt
        if request.stop:
            payload["stop_sequences"] = request.stop
        return payload

    async def complete(self, request: InferRouteRequest, extra_headers: dict = None) -> InferRouteResponse:
        start = time.monotonic()
        payload = self._payload(request)

        resp = await self._client.post("/messages", json=payload, headers=extra_headers)
        resp.raise_for_status()
        data = resp.json()

        latency_ms = (time.monotonic() - start) * 1000

        content = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                content += block.get("text", "")

        return InferRouteResponse(
            id=data.get("id", ""),
            content=content,
            model=data.get("model", payload["model"]),
            usage=InferRouteUsage(
                input_tokens=data["usage"]["input_tokens"],
                output_tokens=data["usage"]["output_tokens"],
            ),
            provider=self._provider_id,
            latency_ms=latency_ms,
        )

    async def stream_complete(self, request: InferRouteRequest, extra_headers: dict = None):
        """Yield SSE chunks from Anthropic. Converts to OpenAI-compatible SSE format."""
        payload = {**self._payload(request), "stream": True}

        async with self._client.stream("POST", "/messages", json=payload, headers=extra_headers) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    yield line

    async def health_check(self) -> bool:
        # The Models API is free; the old check sent a billed message every
        # health-check interval, to a model that has since been retired.
        try:
            resp = await self._client.get("/models", params={"limit": 1})
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
