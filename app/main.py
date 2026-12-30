from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from contextlib import asynccontextmanager
import asyncio
import inspect
import logging
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.auth.setup import (
    build_authenticator,
    build_key_registry,
    check_auth_settings,
    warn_of_keys_only_in_the_key_file,
)
from app.budget.ledger import BudgetLedger
from app.budget.rebuild import REBUILD_QUERY_TIMEOUT_S, NightlyReconcile, WaitingRows, tokens_in_log
from app.budget.startup import check_ledger_redis
from app.core.redis_store import RedisBreakers
from app.core.redis_store import redis_client as _breaker_redis_client
from app.gateway.admin import admin_router
from app.gateway.embeddings import ObservedEmbeddings
from app.gateway.body import BodiesInFlight
from app.gateway.catalog import catalog_router
from app.gateway import usage_writer
from app.gateway.readiness import Readiness, postgres_ride_out, standard_checks
from app.gateway.routes import router as gateway_router
from app.gateway.usage_writer import check_usage_outbox, start_usage_replay, stop_usage_replay, usage_outbox_waiting
from app.gateway.usage_export import usage_export_router
from app.gateway.usage_retention import UsageRetention
from app.gateway.usage import usage_router
from app.gateway.billing_signal import BilledHeaderMiddleware
from app.gateway.streaming import drain_finishing_streams
from app.gateway.errors import GatewayError, add_framework_error_handlers, gateway_error_handler
from app.gateway.in_flight import InFlightLimitMiddleware
from app.gateway.middleware import (
    AuthMiddleware,
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    RequestIdMiddleware,
    StopMiddleware,
    TraceContextMiddleware,
    TracingMiddleware,
    cors_options,
)
from app.core import open_files
from app.core.config import settings
from app.adapters.openai import OpenAIAdapter
from app.adapters.anthropic import AnthropicAdapter
from app.adapters.pool import max_connections_for
from app.routing.pricing import prices_for
from app.resilience.timeouts import read_timeouts_for, warn_of_read_timeouts_past
from app.adapters.vllm import VLLMAdapter
from app.routing.replicas import Replica, ReplicaPool, VLLMReplicaAdapter
from app.routing.provider_registry import ProviderRegistry
from app.routing.health_checker import HealthChecker
from app.routing.routing_service import RoutingService
from app.routing.complexity_classifier import ComplexityClassifier
from app.cache.exact_cache import ExactMatchCache
from app.cache.semantic_cache import SemanticCache
from app.cache.coalescer import RequestCoalescer
from app.cache.embedding import EmbeddingService
from app.cache.pipeline import CachePipeline
from app.ratelimit.token_bucket import TokenBucketRateLimiter
from app.ratelimit.quota import QuotaEnforcer
from app.resilience.circuit_breaker import CircuitBreaker
from app.experiments.ab_router import ABRouter
from app.experiments.shadow_traffic import ShadowTrafficManager
from app.experiments.drift_detector import DriftDetector
from app.evals.feedback import FeedbackStore
from app.rag.embeddings import RAGEmbeddingService
from app.rag.store import OtherEmbeddingModels, VectorStore
from app.rag.retriever import HybridRetriever
from app.rag.rag_service import RAGService
from app.rag.versions import DocumentVersions
from app.mcp.registry import MCPRegistry
from app.mcp.gateway import MCPGateway
from app.observability.access_log import AccessLogMiddleware
from app.observability import log_writer
from app.observability.build import VERSION
from app.observability.logs import configure_logging, start_outside_request
from app.observability.memory_gauge import register_memory_limit_gauge
from app.observability.metrics import event_loop_delay
from app.observability.outbox_gauge import register_outbox_gauge
from app.observability.tracing import TracingContext
from app.core.database import SchemaBehind, db
from app.core.loop_lateness import observe_delay
from app.core.open_calls import OpenCalls

from prometheus_client import generate_latest
from fastapi import Response

logger = logging.getLogger("inferroute")


def _globs(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _timeouts(provider_id: str) -> dict:
    """An adapter's timeout options: connect, and its read timeouts per model (app/resilience/timeouts.py); its pool too."""
    return {
        "max_connections": max_connections_for(provider_id, settings.upstream_max_connections,
                                               settings.gateway_max_in_flight),
        "connect_timeout": settings.upstream_connect_timeout_s,
        "read_timeout": settings.upstream_read_timeout_s,
        "read_timeouts": read_timeouts_for(provider_id, settings.upstream_read_timeouts,
                                           settings.upstream_read_timeout_s),
    }


def _classifier_adapter() -> OpenAIAdapter | None:
    """The LLM complexity classifier for "auto" requests: Groq when it has a key (fast and cheap), else None.

    It runs in front of every "auto" call the heuristic cannot settle, so its
    timeouts are short: past them the heuristic's guess is used (PERF-11).
    """
    if not settings.groq_api_key:
        return None
    return OpenAIAdapter(
        base_url=settings.groq_base_url,
        api_key=settings.groq_api_key,
        provider_id="groq",
        model_mapping={
            "classifier": "llama-3.3-70b-versatile",
        },
        connect_timeout=settings.classifier_timeout_s,
        read_timeout=settings.classifier_timeout_s,
    )


def _aliases(model: str) -> dict[str, str]:
    # Only the gateway's own aliases are mapped; every other name passes
    # through unchanged, so a pinned request gets exactly the model it names.
    return {"auto": model, "default": model}


def _list_prices(model: str) -> tuple[float, float]:
    """Rates the router uses to compare providers by cost (billing prices each reply separately)."""
    prices = prices_for(model)
    if prices is None:
        logger.warning("No list price for %s: its replies will report cost_usd null", model)
        return 0.0, 0.0
    return prices


def _semantic_cache_embeddings() -> EmbeddingService | None:
    """The semantic cache's embedding endpoint, or None for no semantic cache.

    It is called only for a tenant whose plan sets semantic_cache.
    With neither an OpenAI key nor INFERROUTE_CACHE_EMBEDDING_BASE_URL there
    is nothing to embed with: a call to api.openai.com without a key fails
    every time, after a round trip (or, where egress is blocked, a connect
    timeout) in front of every eligible request.
    """
    timeout_s = settings.cache_embedding_timeout_s
    if settings.cache_embedding_base_url:
        # Another endpoint gets its own key: OpenAI's must not leave for it.
        return EmbeddingService(base_url=settings.cache_embedding_base_url,
                                api_key=settings.cache_embedding_api_key, timeout_s=timeout_s)
    if settings.openai_api_key:
        return EmbeddingService(base_url="https://api.openai.com/v1", api_key=settings.openai_api_key,
                                timeout_s=timeout_s)
    logger.info("Semantic cache off: set INFERROUTE_OPENAI_API_KEY or INFERROUTE_CACHE_EMBEDDING_BASE_URL to "
                "embed prompts (the exact cache stays on)")
    return None


def _redis_client(url: str | None = None, *, name: str = "cache", breakers: RedisBreakers | None = None):
    """A client for `url` (default: the gateway's Redis) whose callers wait for a free connection, never fail for want of one.

    redis-py's default pool raises at once for a connection past its size
    (100). The rate limiter and the quota failed open on any Redis error, so
    a burst of more than 100 checks at once let every request through: a
    probe sent 1,000 at a 100-token bucket and all 1,000 passed. Here a caller
    past INFERROUTE_REDIS_MAX_CONNECTIONS waits up to INFERROUTE_REDIS_POOL_TIMEOUT_S
    for a connection. Each client also has short timeouts and a breaker
    (app/core/redis_store.py), shared with every client of the same Redis
    server built with `breakers` (the lifespan passes one for all); `name`
    labels it.
    """
    return _breaker_redis_client(url or settings.redis_url, name=name, breakers=breakers)


_LOAD_RETRY_MAX_S = 600.0


async def _load_from_postgres(what: str, load: Callable[[], Awaitable[int]], retry_s: float) -> None:
    """Run `load` until it succeeds: Postgres may be away at start, and come back later.

    Each failure doubles the wait, up to 10 minutes: a load that fails by
    its own weight (a statement timeout on a large table) ran again every
    30 s for ever, each run a sort of the whole table.
    """
    delay_s = retry_s
    while True:
        try:
            loaded = await load()
        except Exception as e:
            logger.warning("%s not loaded from Postgres yet, retried in %.0f s (%s: %s)", what, delay_s,
                           type(e).__name__, e)
            await asyncio.sleep(delay_s)
            delay_s = min(delay_s * 2, max(retry_s, _LOAD_RETRY_MAX_S))
            continue
        logger.info("%s: %d loaded from Postgres", what, loaded)
        return


async def _cancel(tasks: list[asyncio.Task]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _refuse_other_embedding_models(vector_store: VectorStore) -> None:
    """Refuse to start when rag_documents holds vectors of another model (X-RAG-EMBED-MODEL).

    Dense search compares a query only with vectors of the configured model,
    so changing the model hid every stored document from it, in silence (the
    keyword half still matched, so the loss was hard to see). With
    INFERROUTE_RAG_OTHER_EMBEDDING_MODELS=hide the start goes on, with them
    hidden and a warning.
    """
    try:
        others = await vector_store.other_embedding_models()
    except Exception as e:
        logger.warning("Could not check which embedding models made the stored RAG documents (%s: %s)",
                       type(e).__name__, e)
        return
    if not others:
        return
    found = ", ".join(f"{count} by {model}" for model, count in sorted(others.items()))
    message = (f"rag_documents holds vectors made by models other than INFERROUTE_RAG_EMBEDDING_MODEL="
               f"{settings.rag_embedding_model} ({found}): dense search cannot compare them with its queries")
    if settings.rag_other_embedding_models == "refuse":
        raise OtherEmbeddingModels(message + ". Set the model they were made with, or re-embed or delete them, "
                                   "or set INFERROUTE_RAG_OTHER_EMBEDDING_MODELS=hide to start with them hidden")
    logger.warning("%s: they are left out of dense search until they are re-embedded", message)


async def _log_usage_outbox() -> None:
    """Where the usage rows wait while Postgres is away, and how many wait now (OP-04): a lost volume shows here first."""
    try:
        path, waiting = await asyncio.to_thread(usage_outbox_waiting)
    except OSError as e:
        logger.warning("Usage outbox could not be read: %s", e)
        return
    logger.info("Usage outbox %s: %d rows waiting for Postgres", path, waiting.rows)


# One for the process: every quota that is rebuilt waits for the same rows.
_waiting_rows = WaitingRows(lambda: usage_writer._outbox.pending(), lambda: usage_writer._replay_pass())


async def _tokens_on_record(tenant_id: str, key_id: str | None, since: datetime) -> int:
    """The tokens usage_log has since a time, this instance's waiting rows included: what a lost quota is rebuilt from."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + REBUILD_QUERY_TIMEOUT_S  # for both: the rebuild is on a request's path
    async with asyncio.timeout_at(deadline):
        await _waiting_rows.written()
    return await tokens_in_log(tenant_id, key_id, since, within_s=deadline - loop.time())


def _limits_redis_client(breakers: RedisBreakers | None = None):
    """The ledger's Redis: USD budgets, token quotas and rate buckets, apart from the caches (PERF-06)."""
    return _redis_client(settings.ledger_redis_url or settings.redis_url, name="ledger", breakers=breakers)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # First, so every line from here on goes out as the settings say, uvicorn's
    # too (a startup refusal's included).
    configure_logging(settings.log_level, settings.log_format)
    open_files.begin(settings)
    open_calls.begin()
    # Before anything else: refuse unsafe settings (app/auth/setup.py). The
    # address this checks is INFERROUTE_GATEWAY_HOST, the one server.py binds
    # (and checks itself, before binding). A process started as
    # `uvicorn app.main:app --host ...` binds an address the lifespan never
    # sees, so open mode also refuses, per request, every request that did
    # not come from this machine (app/gateway/middleware.py open_mode_refusal).
    check_auth_settings(settings)
    # Then that what a call costs can be kept (app/gateway/usage_writer.py).
    await asyncio.to_thread(check_usage_outbox, settings.auth_mode)

    # Every counter that limits a tenant lives here, on a client of its own:
    # a burst of cache traffic cannot take the connections a cap is checked
    # with. Checked before anything starts: keys mode refuses a Redis that
    # may evict or forget them (app/budget/startup.py).
    # One breaker per Redis server, shared by every client of it (the limits,
    # the caches, the classifier's cache): a hung Redis costs a request at most
    # INFERROUTE_REDIS_BREAKER_FAILURES timeouts in all (SK-P21-2).
    redis_breakers = RedisBreakers()
    limits_redis = _limits_redis_client(redis_breakers)
    app.state.limits_redis = limits_redis
    if settings.budget_enabled or settings.quota_enabled:
        try:
            await check_ledger_redis(limits_redis, auth_mode=settings.auth_mode,
                                     shares_main_redis=not settings.ledger_redis_url,
                                     skip_config_check=settings.ledger_redis_skip_config_check)
        except BaseException:
            await limits_redis.aclose()
            raise

    # Build classifier adapter (use Groq if available — fast + cheap)
    classifier_adapter = _classifier_adapter()

    # Redis client for classifier cache
    redis_client = _redis_client(name="classifier", breakers=redis_breakers)

    classifier = ComplexityClassifier(
        classifier_adapter=classifier_adapter,
        redis_client=redis_client,
    )

    from app.routing.strategies import IntelligenceAware
    strategy = IntelligenceAware(classifier=classifier)

    registry = ProviderRegistry(strategy=strategy)

    if settings.openai_api_key:
        registry.register(
            provider_id="openai",
            adapter=OpenAIAdapter(
                base_url="https://api.openai.com/v1",
                api_key=settings.openai_api_key,
                provider_id="openai",
                model_mapping=_aliases(settings.openai_default_model),
                # Every OpenAI chat model takes this name; its reasoning models refuse max_tokens.
                output_cap_field="max_completion_tokens",
                # The budget bound's output cap, enforced upstream (MON-10).
                default_max_tokens=settings.budget_assumed_output_tokens,
                openai_fields=True,  # OpenAI itself: its own fields go out (G8)
                **_timeouts("openai"),
            ),
            base_url="https://api.openai.com/v1",
            weight=1.0,
            # gpt-4o-mini list price per 1M tokens. It is the CHEAPEST hosted
            # model registered here, so it is the "cheap" tier.
            cost_per_1m_input=0.15,
            cost_per_1m_output=0.60,
            tier="cheap",
            default_model=settings.openai_default_model,
            model_patterns=_globs(settings.openai_models),
        )

    if settings.groq_api_key:
        registry.register(
            provider_id="groq",
            adapter=OpenAIAdapter(
                base_url=settings.groq_base_url,
                api_key=settings.groq_api_key,
                provider_id="groq",
                model_mapping=_aliases(settings.groq_default_model),
                default_max_tokens=settings.budget_assumed_output_tokens,  # as for OpenAI
                **_timeouts("groq"),
            ),
            base_url=settings.groq_base_url,
            weight=1.0,
            # llama-3.3-70b-versatile on Groq: $0.59 in / $0.79 out per 1M.
            # ~4x gpt-4o-mini on input, so it is NOT the cheap tier.
            cost_per_1m_input=0.59,
            cost_per_1m_output=0.79,
            tier="standard",
            default_model=settings.groq_default_model,
            model_patterns=_globs(settings.groq_models),
            accepts_images=False,  # llama-3.3-70b reads text only
        )

    if settings.anthropic_api_key:
        anthropic_options: dict[str, Any] = dict(
            prompt_caching=settings.anthropic_prompt_caching,
            cache_per_tenant=settings.keeps_claude_caches_apart,
            refusal_fallbacks=settings.anthropic_refusal_fallbacks,
            default_max_tokens=settings.anthropic_default_max_tokens,
            schema_check_limit_s=settings.strict_schema_check_limit_s,
        )
        in_price, out_price = _list_prices(settings.anthropic_model)
        registry.register(
            provider_id="anthropic",
            adapter=AnthropicAdapter(
                base_url="https://api.anthropic.com/v1",
                api_key=settings.anthropic_api_key,
                provider_id="anthropic",
                model=settings.anthropic_model,
                **anthropic_options,
                **_timeouts("anthropic"),
            ),
            base_url="https://api.anthropic.com/v1",
            weight=1.0,
            cost_per_1m_input=in_price,
            cost_per_1m_output=out_price,
            tier="premium",
            default_model=settings.anthropic_model,
            model_patterns=("claude-*",),
            limit_counts_cache_reads=False,  # Anthropic's input-token limits leave cache reads out
        )
        # Optional second Anthropic model as the cheap tier, so the router can
        # choose between two Claude models with one key (e.g. Haiku vs Sonnet).
        if settings.anthropic_cheap_model:
            in_price, out_price = _list_prices(settings.anthropic_cheap_model)
            registry.register(
                provider_id="anthropic-cheap",
                adapter=AnthropicAdapter(
                    base_url="https://api.anthropic.com/v1",
                    api_key=settings.anthropic_api_key,
                    provider_id="anthropic-cheap",
                    model=settings.anthropic_cheap_model,
                    **anthropic_options,
                    **_timeouts("anthropic-cheap"),
                ),
                base_url="https://api.anthropic.com/v1",
                weight=1.0,
                cost_per_1m_input=in_price,
                cost_per_1m_output=out_price,
                tier="cheap",
                default_model=settings.anthropic_cheap_model,
                model_patterns=("claude-*",),
                shares_account_of="anthropic",  # the same key: its limits and Retry-After are one
                limit_counts_cache_reads=False,
            )

    vllm_model_mapping = _aliases(settings.vllm_default_model)
    replica_urls = [u.strip() for u in settings.vllm_replica_urls.split(",") if u.strip()]
    if replica_urls:
        # Several vLLM replicas behind one provider (app/routing/replicas.py).
        vllm_adapter = VLLMReplicaAdapter(
            ReplicaPool(
                replicas=[
                    Replica(replica_id=url, adapter=VLLMAdapter(
                        base_url=url, provider_id="vllm", model_mapping=vllm_model_mapping, **_timeouts("vllm")))
                    for url in replica_urls
                ],
                policy=settings.vllm_routing_policy,
                prefix_chars=settings.prefix_chars,
                bounded_load_eps=settings.bounded_load_eps,
            ),
            provider_id="vllm",
        )
        logger.info("vLLM: %d replicas, policy=%s", len(replica_urls), settings.vllm_routing_policy)
    else:
        vllm_adapter = VLLMAdapter(
            base_url=settings.vllm_base_url,
            provider_id="vllm",
            model_mapping=vllm_model_mapping,
            **_timeouts("vllm"),
        )

    registry.register(
        provider_id="vllm",
        adapter=vllm_adapter,
        base_url=replica_urls[0] if replica_urls else settings.vllm_base_url,
        weight=1.0,
        cost_per_1m_input=0.0,
        cost_per_1m_output=0.0,
        tier="cheap",
        default_model=settings.vllm_default_model,
        model_patterns=_globs(settings.vllm_models),
        flat_price=True,  # self-hosted: the registered rate covers every model and cached token
        accepts_images=False,
    )

    health_checker = HealthChecker(
        registry,
        interval=settings.health_check_interval_s,
        failure_threshold=settings.health_check_failure_threshold,
        timeout_s=settings.health_check_timeout_s,
    )
    await health_checker.start()

    routing_service = RoutingService(registry)

    # Circuit breakers per provider. Each keeps its own state gauge current.
    for provider in registry.get_all():
        breaker = CircuitBreaker(provider_id=provider.provider_id)
        routing_service.register_circuit_breaker(provider.provider_id, breaker)

    routing_service.warn_of_unshared_accounts()
    warn_of_read_timeouts_past(settings.request_deadline_s, settings.upstream_read_timeouts,
                               settings.upstream_read_timeout_s)

    app.state.routing_service = routing_service
    app.state.health_checker = health_checker
    app.state.registry = registry

    # Caches, RAG and routing configs; limits are on limits_redis.
    redis_client = _redis_client(breakers=redis_breakers)

    if settings.rate_limit_enabled:
        app.state.rate_limiter = TokenBucketRateLimiter(limits_redis)
    else:
        app.state.rate_limiter = None

    if settings.quota_enabled:
        app.state.quota_enforcer = QuotaEnforcer(limits_redis, token_log=_tokens_on_record)
    else:
        app.state.quota_enforcer = None

    # USD budgets: reserve-then-settle in Redis (app/budget/ledger.py), rebuilt
    # from usage_log when Redis lost them, and reconciled with it each night.
    app.state.budget_ledger = (
        BudgetLedger(limits_redis, reservation_ttl_s=settings.budget_reservation_ttl_s,
                     timeout_s=settings.budget_store_timeout_s, spend_log=usage_writer.spent_on_record)
        if settings.budget_enabled else None
    )
    reconcile = None
    if app.state.budget_ledger is not None and settings.budget_reconcile_enabled:
        reconcile = NightlyReconcile(app.state.budget_ledger, limits_redis,
                                     hour_utc=settings.budget_reconcile_hour_utc,
                                     settle_margin_s=settings.budget_reservation_ttl_s)
        reconcile.start()

    # Cache pipeline
    document_versions = DocumentVersions(redis_client)  # one: an upsert outdates the RAG and the reply caches
    if settings.cache_enabled:
        embedding_service = _semantic_cache_embeddings()
        exact_cache = ExactMatchCache(redis_client)
        semantic_cache = SemanticCache(redis_client, embedding_service) if embedding_service else None
        coalescer = RequestCoalescer()

        app.state.cache_pipeline = CachePipeline(
            exact_cache=exact_cache,
            semantic_cache=semantic_cache,
            coalescer=coalescer,
            routing_service=routing_service,
            document_versions=document_versions,
        )
        app.state.redis = redis_client
        app.state.embedding_service = embedding_service
    else:
        app.state.cache_pipeline = None

    # Experiments + evals
    if settings.experiments_enabled:
        app.state.ab_router = ABRouter()
    else:
        app.state.ab_router = None

    if settings.shadow_traffic_enabled:
        app.state.shadow_traffic = ShadowTrafficManager()
    else:
        app.state.shadow_traffic = None

    # Before the writer starts, which counts the outbox's rows too.
    await _log_usage_outbox()
    # Postgres initialization
    try:
        await db.init()
        app.state.db = db
        logger.info("Postgres initialized")
    except SchemaBehind:
        raise  # INFERROUTE_MIGRATE_ON_START is off and the schema lacks what this build needs: never serve on it
    except Exception as e:
        logger.warning("Postgres init failed (running with in-memory fallback): %s", e)
        app.state.db = None
    # Usage rows kept on disk while Postgres was away, and the calls an
    # earlier process died in, written in the background: startup does not
    # wait, and with Postgres away now it tries again until it answers.
    start_usage_replay()
    # usage_log rows past their retention go in the background, every hour
    # (Postgres may come up later, so this starts either way).
    usage_retention = app.state.usage_retention = UsageRetention(db, settings.usage_retention_days)
    usage_retention.start()
    # What persists in Postgres and is needed in memory too, loaded in the
    # background (and again until Postgres answers): startup does not wait.
    loaders: list[asyncio.Task] = []

    # API keys: the registry (JSON file or Postgres) and the authenticator the
    # auth middleware uses. The registry exists in open mode too, so keys can
    # be issued before switching to keys mode.
    app.state.key_registry = build_key_registry(settings, db)
    app.state.auth = build_authenticator(settings, app.state.key_registry)
    logger.info("Auth mode %s, key store %s", settings.auth_mode, settings.key_store)
    # What GET /v1/health/ready asks before it says this instance may take traffic.
    app.state.readiness = Readiness(
        standard_checks(settings, db=db, limits_redis=limits_redis, key_registry=app.state.key_registry),
        timeout_s=settings.ready_check_timeout_s, ride_out=postgres_ride_out(settings, app.state.key_registry))
    app.state.readiness_watch = start_outside_request(app.state.readiness.watch())
    app.state.loop_watch = start_outside_request(observe_delay(event_loop_delay.observe))
    app.state.files_watch = start_outside_request(open_files.watch())
    if settings.auth_mode == "keys":  # so that no valid key is held back as unknown, its first use here included
        loaders.append(start_outside_request(_load_from_postgres(
            "API key hashes", app.state.auth.learn_known_keys, db.reconnect_backoff_s)))
    loaders.append(start_outside_request(warn_of_keys_only_in_the_key_file(app.state.key_registry)))

    # Config-based routing (Portkey-style per-tenant configs)
    from app.routing.config_registry import ConfigRegistry
    config_registry = ConfigRegistry(redis_client=redis_client if settings.cache_enabled else None)
    routing_service._config_registry = config_registry
    app.state.config_registry = config_registry
    logger.info("Config registry initialized (Redis-cached routing configs)")

    app.state.feedback_store = FeedbackStore()

    # Quota enforcement
    if settings.quota_enabled and limits_redis:
        quota_enforcer = QuotaEnforcer(limits_redis, token_log=_tokens_on_record)
        app.state.quota_enforcer = quota_enforcer
        logger.info("Quota enforcement enabled: daily=%d monthly=%d", settings.quota_daily_token_limit, settings.quota_monthly_token_limit)
    else:
        app.state.quota_enforcer = None

    drift_detector = None
    if settings.drift_detection_enabled:
        drift_detector = DriftDetector(
            threshold=settings.drift_threshold,
            interval=settings.drift_detection_interval,
        )
        await drift_detector.start()
    app.state.drift_detector = drift_detector

    # RAG service
    rag_embedding = None
    rag_service = None
    if settings.rag_enabled:
        rag_embedding = ObservedEmbeddings(RAGEmbeddingService(  # /v1/embeddings', RAG's and a chat's retrieval's
            base_url="https://api.openai.com/v1",
            api_key=settings.openai_api_key,
        ))
        vector_store = VectorStore(embedding_model=rag_embedding.model)
        if app.state.db is not None:
            await _refuse_other_embedding_models(vector_store)
        loaders.append(start_outside_request(_load_from_postgres(
            "RAG documents for keyword search", vector_store.warm, db.reconnect_backoff_s)))
        retriever = HybridRetriever(vector_store, rag_embedding)
        rag_service = RAGService(vector_store, retriever, redis_client, document_versions)
        app.state.rag_embedding = rag_embedding
        app.state.rag_service = rag_service
    else:
        app.state.rag_embedding = None
        app.state.rag_service = None

    # MCP gateway
    mcp_gateway = None
    if settings.mcp_enabled:
        mcp_registry = MCPRegistry(db)
        loaders.append(start_outside_request(_load_from_postgres(
            "MCP registrations", mcp_registry.load, db.reconnect_backoff_s)))
        mcp_gateway = MCPGateway(mcp_registry)
        app.state.mcp_registry = mcp_registry
        app.state.mcp_gateway = mcp_gateway
    else:
        app.state.mcp_registry = None
        app.state.mcp_gateway = None

    # Tracing: OpenTelemetry, and Langfuse as the LLM backend
    if settings.tracing_enabled:
        tracing_ctx = TracingContext()
        app.state.tracing_ctx = tracing_ctx
        logger.info("Tracing enabled: service=%s", settings.tracing_service)
    else:
        app.state.tracing_ctx = None

    yield

    tracing_ctx = getattr(app.state, "tracing_ctx", None)
    redis = getattr(app.state, "redis", None)
    cache_pipeline = getattr(app.state, "cache_pipeline", None)
    embedding_service = getattr(app.state, "embedding_service", None)
    # Every step runs even when one before it fails: a skipped close leaks
    # connections, a skipped flush loses the last spans.
    await _shutdown([
        # First, both: they still need their provider client, the ledger and the usage store to settle.
        # The entrypoint waited for the calls already (app/serve.py): these are the ones the server cancelled.
        ("books of the calls cut off", open_calls.finished),
        ("streams finishing after their clients left",
         lambda: drain_finishing_streams(settings.finishing_streams_grace_s)),
        ("drift detector", drift_detector and drift_detector.stop),
        ("MCP gateway", mcp_gateway and mcp_gateway.close),
        ("RAG embeddings", rag_embedding and rag_embedding.close),
        ("health checker", health_checker.stop),
        ("readiness watch", lambda: _cancel([app.state.readiness_watch])),  # before the stores it asks close
        ("event loop watch", lambda: _cancel([app.state.loop_watch])),
        ("open files watch", lambda: _cancel([app.state.files_watch])),
        ("provider clients", app.state.routing_service.close),
        ("tracing flush", tracing_ctx and tracing_ctx.flush),
        ("budget reconcile", reconcile.stop if reconcile else None),  # before the ledger Redis closes
        # Holds and settles Redis did not answer for: one last try while it is still open.
        ("late budget settles", app.state.budget_ledger and app.state.budget_ledger.late_closes.stop),
        ("late quota settles", app.state.quota_enforcer and app.state.quota_enforcer.late_closes.stop),
        # Tokens this instance counted itself while Redis was away: their rows are written first, so Postgres is open too.
        ("outage token use", app.state.quota_enforcer and app.state.quota_enforcer.outage_use.stop),
        ("semantic cache writes", cache_pipeline and cache_pipeline.drain),  # before Redis closes
        ("Redis", redis and redis.aclose),
        ("ledger Redis", limits_redis.aclose),
        ("semantic cache embeddings", embedding_service and embedding_service.close),
        ("Postgres loaders", lambda: _cancel(loaders)),  # before the pool they read through closes
        ("usage outbox replay", stop_usage_replay),  # before the pool it writes through closes
        ("usage retention", usage_retention.stop),
        ("Postgres", db.close),
    ], limits_s={
        # Its own grace, and time after it to settle the streams it cut off: a provider bills those.
        "streams finishing after their clients left":
            settings.finishing_streams_grace_s + settings.shutdown_step_timeout_s,
    })
    # The server's own last lines come after this, and then the signal, which ends the process on the spot.
    log_writer.writer.end()


async def _shutdown(steps: list[tuple[str, Callable[[], object] | Any]], *,
                    limits_s: Mapping[str, float] | None = None) -> None:
    """Run each shutdown step in order. A step that fails, or outlasts its limit, is logged, and the rest still run.

    A step is a callable, or anything falsy when its part is off (`detector and detector.stop`).
    Bounded (OP-06): a client whose close hangs (a Postgres or Redis that
    stopped answering) held the process until the container's SIGKILL, and
    every step after it (the last usage rows' write among them) never ran.
    The limit is shutdown_step_timeout_s, or the step's own in `limits_s`.
    A synchronous step (the tracing flush) cannot be cut off here.
    """
    for what, step in steps:
        if not step:
            continue
        limit_s = (limits_s or {}).get(what, settings.shutdown_step_timeout_s)
        try:
            result = step()
            if inspect.isawaitable(result):
                async with asyncio.timeout(limit_s):
                    await result
        except TimeoutError:
            logger.warning("Shutdown step %r took more than %.0f s, abandoned, continuing", what, limit_s)
        except Exception as e:
            logger.warning("Shutdown step %r failed, continuing: %s: %s", what, type(e).__name__, e)


app = FastAPI(
    title="InferRoute",
    description="Production-grade LLM inference control plane",
    version=VERSION,
    lifespan=lifespan,
    # TracingMiddleware records each request's span, with its LLM fields, in
    # the trace X-Trace-Id names. FastAPI's own spans (on whenever a tracer
    # provider is set) would be a second server span around it, in a trace of
    # their own whenever the caller sends no traceparent.
    telemetry={"tracing": False},
)

# The calls being served, which the entrypoint ends when a stop's time for them is over (app/serve.py).
open_calls = app.state.open_calls = OpenCalls()

app.add_exception_handler(GatewayError, gateway_error_handler)
add_framework_error_handlers(app)  # FastAPI's own errors in OpenAI's shape too

# Starlette runs the LAST registered middleware FIRST (outermost). Register
# innermost → outermost so a request flows access-log → request-id → CORS → trace-context
# → stop → body-size → auth → in-flight → rate_limit → tracing → route. auth must run before
# rate_limit and tracing because both read request.state.tenant_id
# (tests/gateway/test_tenant_isolation.py). CORS sits outside auth so a
# browser can read a 401 or 429. request-id is outermost but for the access log, so every response,
# a crash's 500 included, carries X-Request-Id; trace-context sits outside
# auth and rate limiting so their 401s and 429s carry X-Trace-Id too.
app.add_middleware(TracingMiddleware)
app.add_middleware(RateLimitMiddleware)
# Inside auth, which names the tenant, and before any route reads a body.
bodies_in_flight = BodiesInFlight()
app.add_middleware(InFlightLimitMiddleware, bodies=bodies_in_flight)
app.add_middleware(AuthMiddleware)
app.add_middleware(BodySizeLimitMiddleware, bodies=bodies_in_flight)
# Outside everything that waits, and inside the layers that put their headers on every reply.
app.add_middleware(StopMiddleware, open_calls=open_calls)
app.add_middleware(TraceContextMiddleware)
app.add_middleware(CORSMiddleware, **cors_options(settings.cors_allow_origins))
app.add_middleware(RequestIdMiddleware)
# Outside request-id, so a crash's 500 says too whether a provider may have charged for the call.
app.add_middleware(BilledHeaderMiddleware)
# Outside even request-id: it sees every response (a crash's 500 included), and
# binds the request's state for every log line written while it is served.
app.add_middleware(AccessLogMiddleware)
app.include_router(gateway_router)
app.include_router(catalog_router)
app.include_router(usage_router)
app.include_router(admin_router)
app.include_router(usage_export_router)


# The outbox's depth, measured on disk at each scrape. Read through the routes
# module at each scrape, so it is the outbox the routes write to.
register_outbox_gauge(lambda: usage_writer._outbox)
register_memory_limit_gauge()
log_writer.register_log_gauge()


# A plain def, so FastAPI runs it in its thread pool: rendering every series
# takes a while on a big registry, and inside the event loop every tenant's
# requests would wait for it on each scrape.
@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type="text/plain; version=0.0.4; charset=utf-8")
