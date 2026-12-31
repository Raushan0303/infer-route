import asyncio
import hashlib
import logging
from typing import TYPE_CHECKING

import anyio

from app.adapters.errors import ProviderError
from app.gateway.errors import refused_by_own_limits
from app.gateway.models import InferRouteRequest, InferRouteResponse
from app.cache.exact_cache import ExactMatchCache, request_hash
from app.cache.semantic_cache import QuestionEmbedding, SemanticCache, semantic_eligible
from app.cache.coalescer import RequestCoalescer
from app.cache.policy import NOTHING_CACHED, CachePolicy
from app.rag.degraded import SearchWatch, watching_searches
from app.observability.metrics import (
    cache_hit_total,
    cache_miss_total,
    coalesced_requests_total,
)
from app.resilience.billable_attempts import report_billable_attempt

if TYPE_CHECKING:
    from app.rag.versions import DocumentVersions
    from app.routing.config_registry import RoutingConfig
    from app.routing.routing_service import RouteInputs

logger = logging.getLogger("inferroute")

# The longest a paid reply waits to be cached. More than a connect and a command may take (0.5 s and 1 s by default), so
# a Redis that hangs still counts on its breaker; a stop's time for the books (app/serve.py ENDING_S) is longer.
CACHE_WRITE_S = 2.0


def route_choice(preferred_provider: str | None, config: "RoutingConfig | None") -> str:
    """What chooses the model or its provider besides the request itself, for the cache keys. "": nothing does.

    The tenant's routing config (X-Config-Id), hashed whole, so an edited one
    starts afresh; else the provider of the caller's A/B variant (a config
    overrides it). Without this, "auto" under one config was answered with
    the model another config had chosen (CACHE-SK2).
    """
    if config is not None:
        return f"config:{hashlib.sha256(config.to_json().encode()).hexdigest()}"
    return f"provider:{preferred_provider}" if preferred_provider else ""


class CachePipeline:

    def __init__(
        self,
        exact_cache: ExactMatchCache,
        semantic_cache: SemanticCache | None,
        coalescer: RequestCoalescer,
        routing_service,
        document_versions: "DocumentVersions | None" = None,  # None: no RAG documents behind the answers
    ):
        self._exact = exact_cache
        self._semantic = semantic_cache  # None: no embedding endpoint configured
        self._coalescer = coalescer
        self._routing = routing_service
        self._documents = document_versions
        # Semantic writes in flight. Each may embed the question, a network
        # call, so it runs after the reply has gone rather than in front of it.
        self._semantic_writes: set[asyncio.Task] = set()

    async def drain(self) -> None:
        """Until the semantic writes in flight are done. For shutdown and tests."""
        await asyncio.gather(*self._semantic_writes, return_exceptions=True)

    async def forget_tenant(self, tenant_id: str) -> int:
        """Delete every reply cached for `tenant_id`, exact and semantic: how many keys went.

        The semantic writes in flight finish first, so none lands after the purge.
        """
        await self.drain()
        deleted = await self._exact.forget_tenant(tenant_id)
        if self._semantic is not None:
            deleted += await self._semantic.forget_tenant(tenant_id)
        return deleted

    def _question(self, request: InferRouteRequest, policy: CachePolicy) -> QuestionEmbedding | None:
        """The question the semantic cache compares; None when it has no part in this request."""
        if self._semantic is None or not policy.semantic or not semantic_eligible(request):
            return None
        return self._semantic.embedding_of(request)

    async def _keyed(self, tenant_id: str, request: InferRouteRequest, policy: CachePolicy,
                     route: str) -> tuple[InferRouteRequest, CachePolicy]:
        """`request` as the caches key it, and what it may use of them.

        Its namespace also carries what an answer depends on and the request
        does not say: "faq@<documents' version>|<route_choice>" (no namespace
        has an "@" or a "|"). So an answer from before an upsert, or from
        another routing config, is never found. With neither, the request is
        keyed as it is.

        The version is read before the call: an answer made while the
        documents change is kept under the old one. When it cannot be read,
        nothing cached can be trusted, or stored.
        """
        if not (policy.read or policy.write):
            return request, policy
        depends_on = ""
        if self._documents is not None and request.namespace:
            version = await self._documents.current(tenant_id, request.namespace)
            if version is None:
                return request, NOTHING_CACHED
            depends_on = f"@{version}"
        if route:
            depends_on += f"|{route}"
        if not depends_on:
            return request, policy
        return request.model_copy(update={"namespace": f"{request.namespace or ''}{depends_on}"}), policy

    def _store_semantic(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse,
                        question: QuestionEmbedding | None) -> None:
        if self._semantic is None or question is None:
            return
        task = asyncio.get_running_loop().create_task(self._semantic.set(tenant_id, request, response, question))
        self._semantic_writes.add(task)
        task.add_done_callback(self._semantic_writes.discard)

    async def _keep(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse,
                    policy: CachePolicy, question: QuestionEmbedding | None) -> None:
        """Cache a reply that has just come from the provider. Neither the reply nor its bill is lost here.

        The provider has billed the reply, so the write does not hold it for
        longer than CACHE_WRITE_S, and the call's deadline or a stop of the
        gateway does not land in it (as in FailoverChain): the reply is
        served, a moment late. Only the server's own cancel does, and that
        caller will never get it. It used to give its whole hold back and leave no row
        (SK-P2-3); now it is handed to the request's accounting as a billed
        reply that was not used (app/resilience/billable_attempts.py), and
        charged its true cost with an attempt:unusable row.
        """
        # A declined reply is not an answer to reuse: the next attempt may
        # be served (a server-side fallback, a different provider). Nor is
        # half of one, which it would repeat until the entry expires.
        if not policy.write or response.finish_reason == "content_filter" or response.unfinished:
            return
        try:
            with anyio.move_on_after(CACHE_WRITE_S, shield=True):
                await self._exact.set(tenant_id, request, response)
        except asyncio.CancelledError:
            report_billable_attempt(ProviderError.unusable_reply(
                response.provider, "the request was cancelled after its reply arrived",
                code="cancelled_after_reply", billed=response))
            raise
        self._store_semantic(tenant_id, request, response, question)

    async def process(
        self,
        tenant_id: str,
        request: InferRouteRequest,
        transform: callable = None,
        extra_headers: dict = None,
        preferred_provider: str = None,
        policy: CachePolicy = CachePolicy(),
        inputs: "RouteInputs | None" = None,  # what the route worked out once, passed on to routing as it is
    ) -> tuple[InferRouteResponse, str]:
        route = route_choice(preferred_provider, inputs.config if inputs is not None else None)
        keyed, policy = await self._keyed(tenant_id, request, policy, route)  # for the caches; `request` goes upstream
        question = self._question(keyed, policy)
        if policy.read:
            # 1. Try exact-match cache
            cached = await self._exact.get(tenant_id, keyed)
            if cached is not None:
                cache_hit_total.labels(cache_type="exact").inc()
                logger.debug("Exact cache hit for tenant=%s", tenant_id)
                return cached, "exact"

            # 2. Try semantic cache
            if self._semantic is not None and question is not None:
                cached = await self._semantic.get(tenant_id, keyed, question)
            if cached is not None:
                cache_hit_total.labels(cache_type="semantic").inc()
                logger.debug("Semantic cache hit for tenant=%s", tenant_id)
                return cached, "semantic"

        search = SearchWatch()  # of the documents behind the answer, once they are searched

        async def call_upstream() -> InferRouteResponse:
            nonlocal search
            # Apply transform (e.g. RAG augmentation) before routing.
            # Cache keys are derived from the original request, so the
            # transform only affects the upstream LLM call, not caching.
            route_request = request
            if transform is not None:
                with watching_searches() as search:
                    route_request = await transform(request)
            return await self._routing.route(
                route_request, extra_headers=extra_headers, preferred_provider=preferred_provider, inputs=inputs,
            )

        async def keep(response: InferRouteResponse) -> None:
            if search.degraded:
                return  # made without documents Postgres will have again: for this caller only (CACHE-SK10)
            await self._keep(tenant_id, keyed, response, policy, question)

        if not policy.read:
            # A caller that refuses cached answers does not share another
            # caller's in-flight call either.
            response = await call_upstream()
            await keep(response)
            cache_miss_total.inc()
            return response, "upstream"

        # 3. Coalesce + call upstream. The waiting callers may have another key than the first, with a
        # budget and a quota of its own: its refusal, once retrieval has made the call larger, is not theirs.
        coalesce_key = f"{tenant_id}:{request_hash(keyed)}"
        response, is_leader = await self._coalescer.join(coalesce_key, call_upstream, then=keep,
                                                          leaders_own=refused_by_own_limits)
        if not is_leader:
            coalesced_requests_total.inc()
            return response, "coalesced"

        cache_miss_total.inc()
        return response, "upstream"
