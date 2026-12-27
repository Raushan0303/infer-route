"""The semantic cache: the answer to one question, served to a question that means the same.

Off unless a tenant's plan turns it on (CachePolicy.semantic), because
"similar" is a guess: an embedding can put two questions with different
answers close together. Only the last user turn is compared that way.
Everything else the model was sent must match exactly, and is hashed into the
partition: the messages before that turn with their roles, every setting that
changes an answer, the namespace, and the embedding model. All the messages
used to be joined into one text, roles dropped, so under a long shared system
prompt any two short questions were "similar" and one got the other's answer
(PERF-04, SEC-N3).

A partition keeps at most cache_semantic_max_entries answers. A lookup reads
their vectors in one round trip, scores them in a thread, and reads only the
reply it serves, so its cost is bounded whatever a tenant stores (PERF-05).
"""
import asyncio
import base64
import hashlib
import json
import logging
import math
import operator
import struct
import time
import uuid

from app.auth.tenant_data import delete_keys_matching
from app.cache.exact_cache import apply_ttl_jitter, canonical_fields
from app.core.config import settings
from app.core.constants import CACHE_KEY_PREFIX_SEMANTIC
from app.gateway.models import InferRouteRequest, InferRouteResponse, message_text

logger = logging.getLogger("inferroute")

# How long an index outlives its newest entry: one that went first would leave the entry unreachable.
_INDEX_MARGIN_S = 60


def _python_dot(a, b) -> float:
    return sum(map(operator.mul, a, b))


# math.sumprod (Python 3.12+) runs the dot product in C. The gateway also
# supports 3.11 (README, CI), which has no sumprod: there the same sum runs in Python.
_dot = getattr(math, "sumprod", _python_dot)


def unit_vector(vector: list[float]) -> list[float] | None:
    """`vector` at length 1, so the dot product of two is their cosine similarity.

    None when it has no direction to compare: a zero vector, or one with a NaN
    or an infinity in it, which an embedding server may return.
    """
    length = math.sqrt(_dot(vector, vector))
    return [x / length for x in vector] if math.isfinite(length) and length > 0 else None


def pack_vector(vector: list[float]) -> str:
    """32-bit floats as base64: 8 KB for 1,536 numbers, where JSON takes about 30."""
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def unpack_vector(packed: str) -> tuple[float, ...]:
    raw = base64.b64decode(packed)
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def most_similar(question: list[float], packed: dict[str, str]) -> tuple[str, float] | None:
    """The id in `packed` whose unit vector is closest to `question`, and their cosine similarity.

    A vector of another length cannot be compared, and is passed over: one,
    from an embedding server that changed its size under the same model name,
    used to end every lookup of its partition (CACHE-SK9). None when no
    vector is left.
    """
    vectors = {entry_id: unpack_vector(vector) for entry_id, vector in packed.items()}
    scores = {entry_id: _dot(question, vector) for entry_id, vector in vectors.items()
              if len(vector) == len(question)}
    if not scores:
        return None
    best = max(scores, key=scores.__getitem__)
    return best, scores[best]


def question_text(request: InferRouteRequest) -> str:
    """What is embedded: the last turn's text, and nothing before it."""
    return message_text(request.messages[-1])


def semantic_eligible(request: InferRouteRequest) -> bool:
    """Whether a "similar enough" earlier answer may stand in for this one.

    Similar text is not a similar request when the reply is a tool call, must
    match a schema, or depends on an image the embedding never saw; and there
    is no question to compare when the conversation does not end with the
    user's turn. A long turn is skipped too: two long texts that differ in
    the one fact that matters look the same to an embedding. All of these are
    served only by the exact cache.
    """
    if request.tools or request.has_tool_turns or request.wants_structured_output or request.has_images:
        return False
    if request.messages[-1].role != "user":
        return False
    return 0 < len(question_text(request)) <= settings.cache_semantic_max_chars


def semantic_partition(request: InferRouteRequest) -> str:
    """A hash of all that must match exactly: everything the exact cache's key holds but the last turn's text."""
    fields = canonical_fields(request)
    fields["messages"][-1]["content"] = None
    fields["embedding_model"] = settings.cache_embedding_model  # two models' vectors cannot be compared
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]


class QuestionEmbedding:
    """One request's question, embedded at most once: the lookup's paid call serves the write too."""

    def __init__(self, text: str, embedding_service):
        self._text = text
        self._service = embedding_service
        self._asked = False
        self._vector: list[float] | None = None

    async def vector(self) -> list[float] | None:
        """The unit vector. None when it has none, or the one call failed: that is not paid for again."""
        if not self._asked:
            self._asked = True
            self._vector = unit_vector(await self._service.embed(self._text))
        return self._vector


class SemanticCache:

    def __init__(self, redis, embedding_service):
        self._redis = redis
        self._embedding = embedding_service
        self._threshold = settings.cache_similarity_threshold
        self._ttl = settings.cache_ttl_seconds
        self._jitter = settings.cache_ttl_jitter
        self._max_entries = settings.cache_semantic_max_entries

    # The partition is part of every key: an answer from another model, or in
    # another conversation, is never even compared with this request.
    def _index_key(self, tenant_id: str, namespace: str | None = None, partition: str = "") -> str:
        return f"{CACHE_KEY_PREFIX_SEMANTIC}:index:{tenant_id}:{namespace or '_default'}:{partition}"

    def _reply_key(self, tenant_id: str, namespace: str | None, partition: str, entry_id: str) -> str:
        return f"{CACHE_KEY_PREFIX_SEMANTIC}:{tenant_id}:{namespace or '_default'}:{partition}:{entry_id}"

    def _vector_key(self, tenant_id: str, namespace: str | None, partition: str, entry_id: str) -> str:
        return self._reply_key(tenant_id, namespace, partition, entry_id) + ":vector"

    async def forget_tenant(self, tenant_id: str) -> int:
        """Delete every entry and index of `tenant_id` (a deleted tenant): how many keys went."""
        return (await delete_keys_matching(self._redis, f"{CACHE_KEY_PREFIX_SEMANTIC}:{tenant_id}:*")
                + await delete_keys_matching(self._redis, f"{CACHE_KEY_PREFIX_SEMANTIC}:index:{tenant_id}:*"))

    def embedding_of(self, request: InferRouteRequest) -> QuestionEmbedding:
        """What get() and set() share for one request, so its question is embedded once."""
        return QuestionEmbedding(question_text(request), self._embedding)

    async def get(self, tenant_id: str, request: InferRouteRequest,
                  question: QuestionEmbedding | None = None) -> InferRouteResponse | None:
        if not semantic_eligible(request):
            return None
        try:
            where = (tenant_id, request.namespace, semantic_partition(request))
            vectors = await self._stored_vectors(*where)
            if not vectors:
                return None
            # Embedded only now, with something stored to compare it with: an
            # embedding call (up to its timeout when the endpoint is slow) used
            # to come first, for every eligible request (X-SEMEMBED).
            asked = await (question or self.embedding_of(request)).vector()
            if asked is None:
                return None
            # In a thread: scoring a full partition is milliseconds of work that
            # every other request in the process used to wait for.
            closest = await asyncio.to_thread(most_similar, asked, vectors)
            if closest is None:
                return None
            entry_id, similarity = closest
            if not similarity >= self._threshold:  # not "<": a NaN is on neither side, and must not be served
                return None
            reply = await self._redis.get(self._reply_key(*where, entry_id))
            if reply is None:
                return None  # it expired, or was evicted, since the vectors were read
            logger.debug("Semantic cache hit: similarity=%.4f threshold=%.2f", similarity, self._threshold)
            return InferRouteResponse(**json.loads(reply))
        except Exception as e:
            logger.debug("Semantic cache miss (error): %s", e)
            return None

    async def _stored_vectors(self, tenant_id: str, namespace: str | None, partition: str) -> dict[str, str]:
        """The partition's packed vectors by entry id, in one MGET. Ids whose entry expired leave the index."""
        index_key = self._index_key(tenant_id, namespace, partition)
        entry_ids = list(await self._redis.smembers(index_key))
        if not entry_ids:
            return {}
        packed = await self._redis.mget([self._vector_key(tenant_id, namespace, partition, entry_id)
                                         for entry_id in entry_ids])
        found = dict(zip(entry_ids, packed, strict=True))
        expired = [entry_id for entry_id, vector in found.items() if vector is None]
        if expired:
            await self._redis.srem(index_key, *expired)
        return {entry_id: vector for entry_id, vector in found.items() if vector is not None}

    async def set(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse,
                  question: QuestionEmbedding | None = None) -> None:
        if not semantic_eligible(request):
            return
        try:
            vector = await (question or self.embedding_of(request)).vector()
            if vector is None:
                return
            where = (tenant_id, request.namespace, semantic_partition(request))
            entry_id = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"  # sorts by age, for _evict_past_cap
            ttl = apply_ttl_jitter(self._ttl, self._jitter)
            await self._redis.setex(self._reply_key(*where, entry_id), ttl, response.model_dump_json())
            await self._redis.setex(self._vector_key(*where, entry_id), ttl, pack_vector(vector))
            index_key = self._index_key(*where)
            await self._redis.sadd(index_key, entry_id)
            await self._redis.expire(index_key, ttl + _INDEX_MARGIN_S)
            await self._evict_past_cap(*where)
        except Exception as e:
            logger.debug("Semantic cache write failed: %s", e)

    async def _evict_past_cap(self, tenant_id: str, namespace: str | None, partition: str) -> None:
        """Delete the partition's oldest entries past the cap. Two writers may both do it: the second finds them gone."""
        index_key = self._index_key(tenant_id, namespace, partition)
        newest_first = sorted(await self._redis.smembers(index_key), reverse=True)
        evicted = newest_first[self._max_entries:]
        if not evicted:
            return
        await self._redis.srem(index_key, *evicted)
        await self._redis.delete(*(key(tenant_id, namespace, partition, entry_id) for entry_id in evicted
                                   for key in (self._reply_key, self._vector_key)))

    async def close(self):
        pass
