import json
import hashlib
import random
import logging
from app.gateway.models import InferRouteRequest, InferRouteResponse
from app.core.config import settings
from app.core.constants import CACHE_KEY_PREFIX_EXACT
from app.auth.tenant_data import delete_keys_matching

logger = logging.getLogger("inferroute")


# Every request field that can change the answer is part of the key, so an
# agent never gets a reply produced for different tools, a different output
# format or different sampling. Fields that cannot change it (user, metadata,
# stream, store, ...) stay out, so they do not split the cache.
ANSWER_FIELDS = frozenset({
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop",
    "seed", "frequency_penalty", "presence_penalty", "tools", "tool_choice", "parallel_tool_calls",
    "response_format", "reasoning_effort", "n", "namespace",
    # OpenAI's own (G8); left out of the key when unset, so keys made before they existed stay valid.
    "verbosity", "logit_bias", "web_search_options",
})
_KEYED_ONLY_WHEN_SET = ("verbosity", "logit_bias", "web_search_options")


def canonical_json(request: InferRouteRequest) -> str:
    fields = request.model_dump(mode="json", by_alias=True, include=set(ANSWER_FIELDS))
    for name in _KEYED_ONLY_WHEN_SET:
        if fields.get(name) is None:
            fields.pop(name, None)
    # Message fields that are reply metadata, not input to the model.
    for message in fields["messages"]:
        message.pop("annotations", None)
        message.pop("refusal", None)
        if message.get("reasoning_details") is None:
            message.pop("reasoning_details", None)  # absent, as before the field existed: keys stay valid
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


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
