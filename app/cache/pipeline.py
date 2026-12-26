import asyncio
import logging
from typing import TYPE_CHECKING

from app.adapters.errors import ProviderError
from app.gateway.models import InferRouteRequest, InferRouteResponse
from app.cache.exact_cache import ExactMatchCache, request_hash
from app.cache.semantic_cache import SemanticCache
from app.cache.coalescer import RequestCoalescer
from app.cache.policy import CachePolicy
from app.observability.metrics import (
    cache_hit_total,
    cache_miss_total,
    coalesced_requests_total,
)
from app.resilience.billable_attempts import report_billable_attempt

if TYPE_CHECKING:
    from app.routing.routing_service import RouteInputs

logger = logging.getLogger("inferroute")


class CachePipeline:

    def __init__(
        self,
        exact_cache: ExactMatchCache,
        semantic_cache: SemanticCache | None,
        coalescer: RequestCoalescer,
        routing_service,
    ):
        self._exact = exact_cache
        self._semantic = semantic_cache  # None: no embedding endpoint configured
        self._coalescer = coalescer
        self._routing = routing_service
        # Semantic writes in flight. Each embeds the prompt, a network call,
        # so it runs after the reply has gone rather than in front of it.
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

    def _store_semantic(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse) -> None:
        if self._semantic is None:
            return
        task = asyncio.get_running_loop().create_task(self._semantic.set(tenant_id, request, response))
        self._semantic_writes.add(task)
        task.add_done_callback(self._semantic_writes.discard)

    async def _keep(self, tenant_id: str, request: InferRouteRequest, response: InferRouteResponse,
                    policy: CachePolicy) -> None:
        """Cache a reply that has just come from the provider. A cancel landing here does not lose its bill.

        The provider has billed the reply, and the cancelled caller will never
        get it. It used to give its whole hold back and leave no row
        (SK-P2-3); now it is handed to the request's accounting as a billed
        reply that was not used (app/resilience/billable_attempts.py), and
        charged its true cost with an attempt:unusable row.
        """
        # A declined reply is not an answer to reuse: the next attempt may
        # be served (a server-side fallback, a different provider).
        if not policy.write or response.finish_reason == "content_filter":
            return
        try:
            await self._exact.set(tenant_id, request, response)
        except asyncio.CancelledError:
            report_billable_attempt(ProviderError.unusable_reply(
                response.provider, "the request was cancelled after its reply arrived",
                code="cancelled_after_reply", billed=response))
            raise
        self._store_semantic(tenant_id, request, response)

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
        if policy.read:
            # 1. Try exact-match cache
            cached = await self._exact.get(tenant_id, request)
            if cached is not None:
                cache_hit_total.labels(cache_type="exact").inc()
                logger.debug("Exact cache hit for tenant=%s", tenant_id)
                return cached, "exact"

            # 2. Try semantic cache
            cached = await self._semantic.get(tenant_id, request) if self._semantic is not None else None
            if cached is not None:
                cache_hit_total.labels(cache_type="semantic").inc()
                logger.debug("Semantic cache hit for tenant=%s", tenant_id)
                return cached, "semantic"

        async def call_upstream() -> InferRouteResponse:
            # Apply transform (e.g. RAG augmentation) before routing.
            # Cache keys are derived from the original request, so the
            # transform only affects the upstream LLM call, not caching.
            route_request = request
            if transform is not None:
                route_request = await transform(request)
            return await self._routing.route(
                route_request, extra_headers=extra_headers, preferred_provider=preferred_provider, inputs=inputs,
            )

        async def keep(response: InferRouteResponse) -> None:
            await self._keep(tenant_id, request, response, policy)

        if not policy.read:
            # A caller that refuses cached answers does not share another
            # caller's in-flight call either.
            response = await call_upstream()
            await keep(response)
            cache_miss_total.inc()
            return response, "upstream"

        # 3. Coalesce + call upstream
        # Requests pinned to different providers (A/B variants) must not share
        # one upstream call.
        coalesce_key = f"{tenant_id}:{preferred_provider or ''}:{request_hash(request)}"
        response, is_leader = await self._coalescer.join(coalesce_key, call_upstream, then=keep)
        if not is_leader:
            coalesced_requests_total.inc()
            return response, "coalesced"

        cache_miss_total.inc()
        return response, "upstream"
