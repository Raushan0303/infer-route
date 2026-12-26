from prometheus_client import Counter, Histogram, Gauge

from app.core.constants import (
    METRIC_REQUEST_TOTAL,
    METRIC_REQUEST_DURATION,
    METRIC_PROVIDER_IN_FLIGHT,
    METRIC_CACHE_HIT_TOTAL,
    METRIC_CACHE_MISS_TOTAL,
    METRIC_COALESCED_REQUESTS_TOTAL,
    METRIC_RATE_LIMIT_REJECTED,
    METRIC_CIRCUIT_BREAKER_STATE,
    METRIC_FAILOVER_TOTAL,
    METRIC_QUOTA_EXCEEDED,
    METRIC_AB_VARIANT_TOTAL,
    METRIC_SHADOW_TRAFFIC_TOTAL,
    METRIC_DRIFT_ALERT_TOTAL,
    METRIC_FEEDBACK_TOTAL,
    METRIC_RAG_QUERY_TOTAL,
    METRIC_RAG_QUERY_DURATION,
    METRIC_RAG_AUGMENTED_TOTAL,
    METRIC_RAG_CONTEXT_TOKENS,
    METRIC_MCP_TOOL_INVOKE_TOTAL,
    METRIC_MCP_REPLICA_HEALTH,
    METRIC_PROVIDER_HEALTHY,
    METRIC_TIME_TO_FIRST_TOKEN,
    METRIC_INPUT_TOKENS,
    METRIC_OUTPUT_TOKENS,
    METRIC_CACHE_READ_TOKENS,
    METRIC_CACHE_WRITE_TOKENS,
    METRIC_COST_USD,
    METRIC_COST_UNKNOWN,
)

request_total = Counter(
    METRIC_REQUEST_TOTAL,
    "Total requests processed",
    ["provider", "status", "tenant_id"],
)

request_duration = Histogram(
    METRIC_REQUEST_DURATION,
    "Request duration in seconds",
    ["provider"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0],
)

# Every response, failures included, by why it failed (app/observability/access_log.py).
# Labels are the gateway's own: the route's template, the status, a cause from
# a fixed list, and the provider last tried ("none" when none was).
http_responses_total = Counter(
    "inferroute_http_responses_total",
    "Responses by route, status, cause (none, invalid_request, authentication, rate_limited, quota, budget, "
    "provider_error, provider_timeout, provider_rate_limited, unusable_reply, no_provider, internal, ...) "
    "and the provider last tried",
    ["route", "status_code", "cause", "provider"],
)

http_request_duration = Histogram(
    "inferroute_http_request_duration_seconds",
    "Time from a request's arrival to its last byte, for every outcome",
    ["route", "cause"],
    buckets=[0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0],
)

# One per call to a provider (app/observability/attempts.py): failover shows as
# several attempts for one request. model_family is from a fixed list.
provider_attempts_total = Counter(
    "inferroute_provider_attempts_total",
    "Calls to a provider, by outcome (success, caller_error, rate_limited, provider_error, unanswered, "
    "unusable_reply, unsupported, gateway_error, cancelled)",
    ["provider", "model_family", "outcome"],
)

provider_attempt_duration = Histogram(
    "inferroute_provider_attempt_duration_seconds",
    "Time a provider took to answer one call (a stream: to its first event), failures included",
    ["provider", "outcome"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0],
)

provider_in_flight = Gauge(
    METRIC_PROVIDER_IN_FLIGHT,
    "In-flight requests per provider",
    ["provider"],
)

cache_hit_total = Counter(
    METRIC_CACHE_HIT_TOTAL,
    "Cache hits by type",
    ["cache_type"],
)

cache_miss_total = Counter(
    METRIC_CACHE_MISS_TOTAL,
    "Cache misses",
)

coalesced_requests_total = Counter(
    METRIC_COALESCED_REQUESTS_TOTAL,
    "Requests coalesced into existing in-flight calls",
)

rate_limit_rejected_total = Counter(
    METRIC_RATE_LIMIT_REJECTED,
    "Rate-limited requests rejected",
    ["tenant_id"],
)

tenant_concurrency_rejected_total = Counter(
    "inferroute_tenant_concurrency_rejected_total",
    "Requests refused because their tenant already had its plan's calls in flight (429 tenant_concurrency_limit)",
    ["tenant_id"],
)

gateway_overloaded_total = Counter(
    "inferroute_gateway_overloaded_total",
    "Calls refused because the gateway itself was full (503 gateway_overloaded), by the limit that was reached",
    ["cause"],  # "calls_in_flight", "attempts_in_flight" or "connection_pool"
)

gateway_calls_in_flight = Gauge(
    "inferroute_gateway_calls_in_flight",
    "Calls to a model route in flight in this process, every tenant's together",
)

upstream_share_refused_total = Counter(
    "inferroute_upstream_share_refused_total",
    "Calls held back because their tenant had used its share of the provider account's rate limit "
    "and none was left to borrow (429 upstream_share_exhausted)",
    ["provider"],
)

circuit_breaker_state = Gauge(
    METRIC_CIRCUIT_BREAKER_STATE,
    "Circuit breaker state (0=closed, 1=open, 2=half_open)",
    ["provider"],
)

failover_total = Counter(
    METRIC_FAILOVER_TOTAL,
    "Failover events",
    ["from_provider", "to_provider"],
)

unanswered_attempts_total = Counter(
    "inferroute_unanswered_attempts_total",
    "Attempts a provider got and never answered (a read timeout, a dropped connection): billed, at an unknown cost",
    ["provider"],
)

limit_checks_failed_open_total = Counter(
    "inferroute_limit_checks_failed_open_total",
    "Rate-limit and token-quota checks let through uncounted because Redis could not be asked "
    "(down, hung, or refused the check): alert on any rise",
    ["limit"],  # "rate" (requests per minute) or "quota" (tokens per day and month)
)

limit_checks_without_store_total = Counter(
    "inferroute_limit_checks_without_store_total",
    "Limit checks Redis could not answer, by what the plan chose for an outage: counted in this process, "
    "or refused with a 503 limits_unavailable",
    ["limit", "outcome"],  # limit: rate, quota or budget; outcome: counted_locally or refused
)

redis_breaker_open = Gauge(
    "inferroute_redis_breaker_open",
    "1 while a Redis client's breaker is open (Redis failed several times in a row and is not asked), else 0",
    ["client"],  # ledger, cache or classifier
)

budget_ledger_drift_usd = Gauge(
    "inferroute_budget_ledger_drift_usd",
    "At the last reconcile, the ledger's spend against usage_log's over every scope: ledger_below_log is "
    "what the ledger missed (raised to the log), ledger_above_log what it holds beyond the log (charged "
    "bounds of unknown costs, rows still in the outbox)",
    ["direction"],
)

budget_ledger_rebuilds_total = Counter(
    "inferroute_budget_ledger_rebuilds_total",
    "Ledger scopes whose spend was rebuilt from usage_log, by why: missing (Redis lost it) or reconcile "
    "(the nightly check found the ledger below the log)",
    ["reason"],
)

budget_reconcile_last_success = Gauge(
    "inferroute_budget_reconcile_last_success_timestamp_seconds",
    "When the nightly ledger reconcile last finished (unix seconds): alert when it is more than a day old",
)

requests_resent_total = Counter(
    "inferroute_requests_resent_total",
    "Requests sent once more because the provider closed a kept connection without reading them (an idle "
    "close that crossed the request): free, since nothing ran",
    ["provider"],
)

unusable_replies_total = Counter(
    "inferroute_unusable_replies_total",
    "Replies a provider finished and billed that the caller did not get (they broke a strict schema, or "
    "left out text a stream had sent): charged at their reported usage",
    ["provider", "code"],
)

quota_exceeded_total = Counter(
    METRIC_QUOTA_EXCEEDED,
    "Quota-exceeded rejections",
    ["tenant_id"],
)

ab_variant_total = Counter(
    METRIC_AB_VARIANT_TOTAL,
    "A/B variant assignments",
    ["variant"],
)

shadow_traffic_total = Counter(
    METRIC_SHADOW_TRAFFIC_TOTAL,
    "Shadow traffic calls",
    ["target_provider"],
)

drift_alert_total = Counter(
    METRIC_DRIFT_ALERT_TOTAL,
    "Drift detection alerts fired",
)

auth_failures_total = Counter(
    "inferroute_auth_failures_total",
    "Requests refused at authentication, by reason (invalid_api_key, missing_api_key, throttled, ...)",
    ["reason"],
)

usage_rows_spooled_total = Counter(
    "inferroute_usage_rows_spooled_total",
    "Usage rows kept in the local outbox because Postgres could not take them",
)

usage_rows_replayed_total = Counter(
    "inferroute_usage_rows_replayed_total",
    "Usage rows written to Postgres from the local outbox",
)

usage_rows_dropped_total = Counter(
    "inferroute_usage_rows_dropped_total",
    "Usage rows lost: Postgres rejected them as invalid, or it was away and the outbox could not keep them",
)

usage_rows_sanitized_total = Counter(
    "inferroute_usage_rows_sanitized_total",
    "Usage rows Postgres refused as written, stored with their text made storable (usage_log.sanitized)",
)

# Every usage row goes to the outbox first and is written in batches
# (app/gateway/routes.py UsageWriter), so the outbox holds the rows not yet
# in usage_log: a few hundred milliseconds' worth, or more while Postgres is away.
usage_rows_written_total = Counter(
    "inferroute_usage_rows_written_total",
    "Usage rows written to usage_log (from the outbox, or straight in when the disk refused them)",
)
usage_outbox_rows = Gauge(
    "inferroute_usage_outbox_rows",
    "Usage rows waiting in the outbox for usage_log, after the writer's last pass",
)
usage_outbox_oldest_row_age_seconds = Gauge(
    "inferroute_usage_outbox_oldest_row_age_seconds",
    "Age of the oldest usage row waiting in the outbox, after the writer's last pass (0: none waits)",
)
usage_attempts_interrupted_total = Counter(
    "inferroute_usage_attempts_interrupted_total",
    "Provider calls a process died during, billed from their attempt line as attempt:interrupted rows",
)

feedback_total = Counter(
    METRIC_FEEDBACK_TOTAL,
    "Feedback submissions",
    ["thumbs"],
)

# No namespace label on the RAG metrics: the caller names the namespace, and
# each new label value would be a series kept until restart (SEC-G3).
rag_query_total = Counter(
    METRIC_RAG_QUERY_TOTAL,
    "RAG queries",
    ["tenant_id"],
)

rag_query_duration = Histogram(
    METRIC_RAG_QUERY_DURATION,
    "RAG query latency (seconds)",
)

rag_augmented_total = Counter(
    METRIC_RAG_AUGMENTED_TOTAL,
    "RAG-augmented chat completions",
    ["tenant_id"],
)

rag_documents_forgotten_total = Counter(
    "inferroute_rag_documents_forgotten_total",
    "RAG documents that left this process's memory because their tenant passed its memory cap "
    "(Postgres keeps them; keyword search here no longer finds them)",
    ["tenant_id"],
)

rag_context_tokens = Histogram(
    METRIC_RAG_CONTEXT_TOKENS,
    "Context tokens injected by RAG",
)

# tool_name is a registered tool's (the operator's list), or "unknown" for a
# name no replica serves: the caller writes it in the URL (SEC-G3).
mcp_tool_invoke_total = Counter(
    METRIC_MCP_TOOL_INVOKE_TOTAL,
    "MCP tool invocations",
    ["tool_name", "status"],
)

mcp_replica_health = Gauge(
    METRIC_MCP_REPLICA_HEALTH,
    "MCP replica health (1=healthy, 0=unhealthy)",
    ["tool_name", "replica_id"],
)

provider_healthy = Gauge(
    METRIC_PROVIDER_HEALTHY,
    "Provider health as routing sees it (1=healthy, 0=unhealthy)",
    ["provider"],
)

time_to_first_token = Histogram(
    METRIC_TIME_TO_FIRST_TOKEN,
    "Seconds from a streamed request's arrival to its first content chunk",
    ["provider"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)

# Billed usage. tenant_id is the opaque tenant id (never a name or a key);
# model is the model that billed, so a server-side fallback counts each
# model's own share. input_tokens includes cache reads and writes, as
# prompt_tokens does; the cache counters say how much of it was cached.
input_tokens_total = Counter(METRIC_INPUT_TOKENS, "Billed input tokens, cached ones included",
                             ["tenant_id", "model"])
output_tokens_total = Counter(METRIC_OUTPUT_TOKENS, "Billed output tokens", ["tenant_id", "model"])
cache_read_tokens_total = Counter(METRIC_CACHE_READ_TOKENS, "Billed input tokens read from the prompt cache",
                                  ["tenant_id", "model"])
cache_write_tokens_total = Counter(METRIC_CACHE_WRITE_TOKENS, "Billed input tokens written to the prompt cache",
                                   ["tenant_id", "model"])
cost_usd_total = Counter(METRIC_COST_USD, "Cost of billed calls in USD, at list prices", ["tenant_id", "model"])
# cost_usd_total under-counts by these: calls billed at a price nobody knows.
cost_unknown_total = Counter(METRIC_COST_UNKNOWN, "Billed calls whose cost is unknown", ["tenant_id", "model"])
# The gateway's own paid calls, by what they were for (classifier,
# semantic_cache, shadow). Each also leaves a usage row, purpose
# gateway_internal, attributed to the tenant whose request caused it; not in
# cost_usd_total, which is what tenants are billed.
gateway_cost_usd_total = Counter("inferroute_gateway_cost_usd_total",
                                 "Cost of the gateway's own paid calls in USD, at list prices", ["purpose"])
gateway_cost_unknown_total = Counter("inferroute_gateway_cost_unknown_total",
                                     "The gateway's own paid calls whose cost is unknown", ["purpose"])
