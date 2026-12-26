"""vLLM (and Ollama) speak the OpenAI chat-completions API; only the defaults differ."""
from app.adapters.openai import OpenAIAdapter


class VLLMAdapter(OpenAIAdapter):

    def __init__(
        self,
        base_url: str,
        api_key: str = "",  # self-hosted servers usually run without a key
        max_connections: int = 100,
        connect_timeout: float = 10,
        read_timeout: float = 120,
        provider_id: str = "vllm",
        model_mapping: dict = None,
        **kwargs,
    ):
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            max_connections=max_connections,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            provider_id=provider_id,
            model_mapping=model_mapping,
            **kwargs,
        )

    async def health_check(self) -> bool:
        """Up only when the server lists the model "auto" requests are sent to.

        A server that is up without that model loaded answers every call with
        a 404 (Ollama: "model not found, try pulling it first"); reporting it
        down keeps routing off it until the model is there.
        """
        try:
            response = await self._client.get("/models")
            if response.status_code != 200:
                return False
            if not self.default_model:
                return True
            data = response.json().get("data")
            listed = {entry.get("id") for entry in data if isinstance(entry, dict)} if isinstance(data, list) else set()
        except Exception:
            return False
        # Ollama lists a model with its tag; "name" means "name:latest" there.
        return self.default_model in listed or f"{self.default_model}:latest" in listed
