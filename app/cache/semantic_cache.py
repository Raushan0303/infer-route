import json
import hashlib
import operator
import time
import uuid
import math
import random
import logging
from app.gateway.models import InferRouteRequest, InferRouteResponse, message_text
from app.core.config import settings
from app.core.constants import CACHE_KEY_PREFIX_SEMANTIC
from app.auth.tenant_data import delete_keys_matching

logger = logging.getLogger("inferroute")


def _python_dot(a: list[float], b: list[float]) -> float:
    return sum(map(operator.mul, a, b))


# math.sumprod (Python 3.12+) runs the dot product in C. The gateway also
# supports 3.11 (README, CI), which has no sumprod: there the same sum runs in Python.
_dot = getattr(math, "sumprod", _python_dot)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    norm_a = math.sqrt(_dot(a, a))
    norm_b = math.sqrt(_dot(b, b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return _dot(a, b) / (norm_a * norm_b)


def xfetch_expired(created_at: float, ttl: int) -> bool:
    age = time.time() - created_at
    if age >= ttl:
        return True
    beta = 1.0
    probability = 1 - math.exp(-(max(age, 0) + beta) / ttl)
    return random.random() < probability


def extract_prompt_text(request: InferRouteRequest) -> str:
    return " ".join(message_text(m) for m in request.messages)


def semantic_eligible(request: InferRouteRequest) -> bool:
    """Whether a "similar enough" earlier answer may stand in for this one.

    Similar text is not a similar request when the reply is a tool call, must
    match a schema, or depends on an image the embedding never saw: those
    are served only by the exact cache.
    """
    return not (request.tools or request.has_tool_turns or request.wants_structured_output
                or request.has_images)


def semantic_partition(request: InferRouteRequest) -> str:
    """Everything but the prompt that must match: the model and every answer-changing setting."""
    settings_part = request.model_dump(
        mode="json", by_alias=True,
        include={"model", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop", "seed",
                 "frequency_penalty", "presence_penalty", "reasoning_effort", "n",
                 "verbosity", "logit_bias", "web_search_options"},
    )
    for name in ("verbosity", "logit_bias", "web_search_options"):  # OpenAI's (G8): only when set,
        if settings_part.get(name) is None:  # so partitions made before they existed stay valid
            settings_part.pop(name, None)
    encoded = json.dumps(settings_part, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


class SemanticCache:

    def __init__(self, redis, embedding_service):
        self._redis = redis
        self._embedding = embedding_service
        self._threshold = settings.cache_similarity_threshold
        self._ttl = settings.cache_ttl_seconds

    # The partition (model + settings fingerprint) is part of every key: an
    # answer from one model is never served for a request to another.
    def _index_key(self, tenant_id: str, namespace: str = None, partition: str = "") -> str:
        ns = namespace or "_default"
        return f"{CACHE_KEY_PREFIX_SEMANTIC}:index:{tenant_id}:{ns}:{partition}"

    def _entry_key(self, tenant_id: str, entry_id: str, namespace: str = None, partition: str = "") -> str:
        ns = namespace or "_default"
        return f"{CACHE_KEY_PREFIX_SEMANTIC}:{tenant_id}:{ns}:{partition}:{entry_id}"

    async def forget_tenant(self, tenant_id: str) -> int:
        """Delete every entry and index of `tenant_id` (a deleted tenant): how many keys went."""
        return (await delete_keys_matching(self._redis, f"{CACHE_KEY_PREFIX_SEMANTIC}:{tenant_id}:*")
                + await delete_keys_matching(self._redis, f"{CACHE_KEY_PREFIX_SEMANTIC}:index:{tenant_id}:*"))

    async def get(self, tenant_id: str, request: InferRouteRequest) -> InferRouteResponse | None:
        if not semantic_eligible(request):
            return None
        try:
            partition = semantic_partition(request)
            namespace = request.namespace
            index_key = self._index_key(tenant_id, namespace, partition)
            entry_ids = list(await self._redis.smembers(index_key))
            if not entry_ids:
                return None

            # One round trip for all entries (was one GET per entry).
            raws = await self._redis.mget(
                [self._entry_key(tenant_id, eid, namespace, partition) for eid in entry_ids]
            )
            stale = [eid for eid, raw in zip(entry_ids, raws) if raw is None]
            if stale:
                await self._redis.srem(index_key, *stale)
            if len(stale) == len(entry_ids):
                return None

            # Embedded only now, with something stored to compare it with: an
            # embedding call (up to its timeout when the endpoint is slow) used
            # to come first, for every eligible request (X-SEMEMBED).
            query_embedding = await self._embedding.embed(extract_prompt_text(request))
            query_norm = math.sqrt(_dot(query_embedding, query_embedding))
            if query_norm == 0:
                return None

            best_similarity = 0.0
            best_response = None
            best_id = None
            for entry_id, raw in zip(entry_ids, raws):
                if raw is None:
                    continue
                entry = json.loads(raw)
                emb = entry["embedding"]
                norm = entry.get("norm") or math.sqrt(_dot(emb, emb))
                if norm == 0:
                    continue
                sim = _dot(query_embedding, emb) / (query_norm * norm)
                if sim > best_similarity:
                    best_similarity, best_response, best_id = sim, entry, entry_id

            # XFetch early expiry is decided once, for the entry we would
            # serve — not rolled for every scanned entry (that randomly
            # evicted entries on every lookup). An early-expired match is a
            # miss for THIS caller, who refreshes it upstream.
            if (best_response is not None and best_similarity >= self._threshold
                    and xfetch_expired(best_response["created_at"], self._ttl)):
                await self._redis.delete(self._entry_key(tenant_id, best_id, namespace, partition))
                await self._redis.srem(index_key, best_id)
                return None

            if best_response is not None and best_similarity >= self._threshold:
                logger.debug(
                    "Semantic cache hit: similarity=%.4f threshold=%.2f",
                    best_similarity, self._threshold,
                )
                return InferRouteResponse(**best_response["response"])
            return None
        except Exception as e:
            logger.debug("Semantic cache miss (error): %s", e)
            return None

    async def set(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse):
        if not semantic_eligible(request):
            return
        try:
            partition = semantic_partition(request)
            prompt_text = extract_prompt_text(request)
            embedding = await self._embedding.embed(prompt_text)

            namespace = request.namespace
            entry_id = str(uuid.uuid4())
            entry_key = self._entry_key(tenant_id, entry_id, namespace, partition)
            index_key = self._index_key(tenant_id, namespace, partition)

            entry = {
                "embedding": embedding,
                "norm": math.sqrt(_dot(embedding, embedding)),
                "response": response.model_dump(),
                "created_at": time.time(),
                "prompt": prompt_text,
            }

            ttl_with_jitter = int(self._ttl * (1 + random.uniform(-0.1, 0.1)))
            await self._redis.setex(entry_key, max(1, ttl_with_jitter), json.dumps(entry))
            await self._redis.sadd(index_key, entry_id)
            await self._redis.expire(index_key, max(1, ttl_with_jitter + 60))
        except Exception as e:
            logger.debug("Semantic cache write failed: %s", e)

    async def close(self):
        pass
