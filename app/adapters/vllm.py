"""vLLM (and Ollama) speak the OpenAI chat-completions API; only the defaults differ."""
import httpx

from app.adapters.base import Verdict, shows_up
from app.adapters.openai import OpenAIAdapter
from app.adapters.pool import DEFAULT_MAX_CONNECTIONS


class VLLMAdapter(OpenAIAdapter):

    def __init__(
        self,
        base_url: str,
        api_key: str = "",  # self-hosted servers usually run without a key
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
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

    def _shows_up(self, response: httpx.Response) -> Verdict:
        """Up only when the server lists the model "auto" requests are sent to.

        A server that is up without that model loaded answers every call with
        a 404 (Ollama: "model not found, try pulling it first"); reporting it
        down keeps routing off it until the model is there. A 503 is a proxy
        with no server behind it: down too, where a hosted API's is an overload.
        """
        if response.status_code in (503, 529):
            return False
        if response.status_code != 200:
            return shows_up(response.status_code)
        if not self.default_model:
            return True
        data = response.json().get("data")
        listed = {entry.get("id") for entry in data if isinstance(entry, dict)} if isinstance(data, list) else set()
        # Ollama lists a model with its tag; "name" means "name:latest" there.
        return self.default_model in listed or f"{self.default_model}:latest" in listed
