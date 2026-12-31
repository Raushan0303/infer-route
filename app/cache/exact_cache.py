import json
import hashlib
import random
import logging
from app.gateway.models import InferRouteRequest, InferRouteResponse
from app.core.config import settings
from app.core.constants import CACHE_KEY_PREFIX_EXACT
from app.core.per_object import once_per_object
from app.auth.tenant_data import delete_keys_matching

logger = logging.getLogger("inferroute")


# Every request field that can change the answer is part of the key, so an
# agent never gets a reply produced for different tools, a different output
# format or different sampling. A field of the request is either here or in
# LEFT_OUT, with why (tests/cache/test_cache_keys.py fails on one in neither).
ANSWER_FIELDS = frozenset({
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop",
    "seed", "frequency_penalty", "presence_penalty", "tools", "tool_choice", "parallel_tool_calls",
    "response_format", "reasoning_effort", "n", "namespace",
    # OpenAI's own (G8); left out of the key when unset, so keys made before they existed stay valid.
    "verbosity", "logit_bias", "web_search_options",
})
_KEYED_ONLY_WHEN_SET = ("verbosity", "logit_bias", "web_search_options")

# The fields that split no cache, and why the same answer serves both requests.
LEFT_OUT = {
    "user": "never sent: providers get the tenant's upstream ID",
    "safety_identifier": "names the end user to the provider's abuse checks, not to the model",
    "metadata": "stays in the gateway (usage_log)",
    "store": "never sent",
    "stream": "how the answer arrives; streams skip the caches",
    "stream_options": "how a stream is framed",
    "service_tier": "which capacity runs the call, not what it says",
    "prompt_cache": "what the provider's prompt cache keeps, and costs",
    "prompt_cache_key": "as prompt_cache",
    "prompt_cache_retention": "as prompt_cache",
    "prediction": "a draft of the answer that makes the same answer faster",
    "modalities": 'only ["text"] is accepted, which is what unset means',
    "logprobs": "only unset or false is accepted",
    "top_logprobs": "only unset or 0 is accepted",
}


def canonical_fields(request: InferRouteRequest) -> dict:
    """What the model is asked, as plain JSON values: the part of a request a cached answer belongs to."""
    fields = request.model_dump(mode="json", by_alias=True, include=set(ANSWER_FIELDS))
    for name in _KEYED_ONLY_WHEN_SET:
        if fields.get(name) is None:
            fields.pop(name, None)
    for message in fields["messages"]:
        message.pop("annotations", None)  # reply metadata: no provider is sent it
        # Both are sent (a refusal is text the model reads). Absent when
        # unset, so keys made before they were in the key stay valid.
        for name in ("refusal", "reasoning_details"):
            if message.get(name) is None:
                message.pop(name, None)
    return fields


def canonical_json(request: InferRouteRequest) -> str:
    return json.dumps(canonical_fields(request), sort_keys=True, separators=(",", ":"))


@once_per_object  # the lookup, the coalescer and the store ask for the same request
def request_hash(request: InferRouteRequest) -> str:
    return hashlib.sha256(canonical_json(request).encode()).hexdigest()


def apply_ttl_jitter(ttl: int, jitter: float) -> int:
    delta = ttl * jitter
    return max(1, int(ttl + random.uniform(-delta, delta)))


class ExactMatchCache:

    def __init__(self, redis):
        self._redis = redis
        self._ttl = settings.cache_ttl_seconds
        self._jitter = settings.cache_ttl_jitter

    def _key(self, tenant_id: str, request: InferRouteRequest) -> str:
        return f"{CACHE_KEY_PREFIX_EXACT}:{tenant_id}:{request_hash(request)}"

    async def get(self, tenant_id: str, request: InferRouteRequest) -> InferRouteResponse | None:
        try:
            key = self._key(tenant_id, request)
            data = await self._redis.get(key)
            if data is None:
                return None
            return InferRouteResponse(**json.loads(data))
        except Exception as e:
            logger.debug("Exact cache miss (Redis error): %s", e)
            return None

    async def set(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse):
        try:
            key = self._key(tenant_id, request)
            ttl = apply_ttl_jitter(self._ttl, self._jitter)
            await self._redis.setex(key, ttl, response.model_dump_json())
        except Exception as e:
            logger.debug("Exact cache write failed (Redis error): %s", e)

    async def forget_tenant(self, tenant_id: str) -> int:
        """Delete every reply cached for `tenant_id` (a deleted tenant): how many went."""
        return await delete_keys_matching(self._redis, f"{CACHE_KEY_PREFIX_EXACT}:{tenant_id}:*")

    async def close(self):
        pass
