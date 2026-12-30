from prometheus_client import Counter, Histogram, Gauge, disable_created_metrics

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

# The time each series began, one more line of /metrics for each: nothing reads them, and Prometheus finds a restart
# by the count itself. They were a third of the lines that tenants add (RUN-R4-4).
disable_created_metrics()

# How long a call may take, in seconds: up to request_deadline_s (300) by default, and stream_max_s or
# request_deadline_max_s (1800) at most. The last bucket was 120, so every slow plan call fell past it and
# its p95 read as 120 (RUN-O8).
_CALL_SECONDS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0]

request_total = Counter(
    METRIC_REQUEST_TOTAL,
    "Total requests processed",
    ["provider", "status", "tenant_id"],
)

request_duration = Histogram(
    METRIC_REQUEST_DURATION,
    "Request duration in seconds",
    ["provider"],
    buckets=_CALL_SECONDS,
)

build_info = Gauge(
    "inferroute_build_info",
    "1, labelled with the build this process runs (app/observability/build.py): join a series with it by instance "
    "to tell the old build from the new one during a deploy",
    ["version", "commit"],
)

trace_spans_exported_total = Counter(
    "inferroute_trace_spans_exported_total",
    "Spans for the OTLP collector, by outcome: exported, failed (it refused them or did not answer) or dropped (the "
    "queue was full while it did not). The last two are lost",
    ["outcome"],
)
for _outcome in ("exported", "failed", "dropped"):  # all from the start, so that the first failure is a rise
    trace_spans_exported_total.labels(outcome=_outcome)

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
    buckets=[0.05, *_CALL_SECONDS],
)

# One per call to a provider (app/observability/attempts.py): failover shows as
# several attempts for one request. model_family is from a fixed list.
provider_attempts_total = Counter(
    "inferroute_provider_attempts_total",
    "Calls to a provider, by outcome (success, caller_error, rate_limited, provider_error, unanswered, "
    "unusable_reply, unsupported, gateway_error, cancelled)",
    ["provider", "model_family", "outcome"],
)

# Apart from the attempts: a call held back is none, and most of what a provider's limit costs is these (RUN-N1).
provider_held_back_total = Counter(
    "inferroute_provider_held_back_total",
    "Calls meant for a provider and never sent, by why: rate_limited or overloaded (it asked for no more calls yet), "
    "share_used_up (the tenant's share of the account's limit), unhealthy (its health check fails and the few calls "
    "it gets are under way) or gateway_busy (no connection, or no check of its "
    "JSON schema, came free)",
    ["provider", "cause"],
)

# Whose calls a provider refused as the caller's mistake: one tenant's is its own bug, many tenants' at
# once is ours (the account's credit, a retired model). ProviderRefusesCallers (ops/prometheus/alerts.yml).
provider_caller_errors_total = Counter(
    "inferroute_provider_caller_errors_total",
    "Calls a provider refused as the caller's mistake (a 400, 404, 413 or 422), by the tenant that made them",
    ["provider", "tenant_id"],
)

provider_attempt_duration = Histogram(
    "inferroute_provider_attempt_duration_seconds",
    "Time a provider took to answer one call (a stream: to its first event), failures included",
    ["provider", "outcome"],
    buckets=_CALL_SECONDS,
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
    # "calls_in_flight", "attempts_in_flight", "provider_share" (any one backend), "connection_pool",
    # "postgres_connections", "body_bytes" or "open_files"
    ["cause"],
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

# Package 6 (PAY-ONCE): how calls end when their deadline passes or their client leaves.
request_deadline_exceeded_total = Counter(
    "inferroute_request_deadline_exceeded_total",
    "Calls whose deadline passed; billed says whether a provider may bill the attempt that was cut off",
    ["billed"],
)
client_disconnects_total = Counter(
    "inferroute_client_disconnects_total",
    "Clients that left before their call ended: cancelled (nothing had gone out) or finished (billed exactly)",
    ["outcome"],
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

# Both limit counters are exported at 0 from the start, for each label value
# the code writes. A labelled series is otherwise made by its first inc(), and
# a series Prometheus first scrapes at 4 and that stays at 4 has an increase()
# of 0: a short Redis outage's checks were let through and no alert fired.
for _limit in ("rate", "quota"):
    limit_checks_failed_open_total.labels(limit=_limit)
for _limit, _outcome in (("rate", "counted_locally"), ("rate", "refused"), ("quota", "counted_locally"),
                         ("quota", "refused"), ("budget", "refused")):
    limit_checks_without_store_total.labels(limit=_limit, outcome=_outcome)

budget_settle_failures_total = Counter(
    "inferroute_budget_settle_failures_total",
    "Calls whose cost could not be settled in the budget ledger at once because Redis could not be asked: a "
    "capped tenant's hold is settled once Redis answers (charged in full if this process stops first), an uncapped "
    "tenant's spend is missing from the ledger until the nightly reconcile (usage_log has the call either way)",
)

redis_breaker_open = Gauge(
    "inferroute_redis_breaker_open",
    "1 while a Redis client's breaker is open (Redis failed several times in a row and is not asked), else 0",
    ["client"],  # ledger, cache or classifier
)

redis_late_loop_timeouts_total = Counter(
    "inferroute_redis_late_loop_timeouts_total",
    "Redis commands that timed out while this process's event loop was late, so not counted against Redis: the "
    "instance has more work than one CPU can do",
)

event_loop_delay = Histogram(
    "inferroute_event_loop_delay_seconds",
    "What 50 turns of this process's event loop took, measured twice a second: about what each call on the instance "
    "waited for the CPU (milliseconds: there is room; a quarter of a second or more: it has more work than one CPU can do)",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

# Set by each readiness check: every 15 s by the gateway itself, and whenever a load balancer asks
# (app/gateway/readiness.py). Dependencies: postgres, schema, usage_rows, redis, key_store.
dependency_up = Gauge(
    "inferroute_dependency_up",
    "1 when the dependency answered the last readiness check, 0 when it failed or timed out",
    ["dependency"],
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
    "When the nightly ledger reconcile last finished on any instance (unix seconds), as this instance last read "
    "it from the ledger Redis; before the first one, when the first instance began waiting for one; 0 where the "
    "reconcile is off. Alert on the newest over every instance being more than a day old",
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
usage_attempts_interrupted_total = Counter(
    "inferroute_usage_attempts_interrupted_total",
    "Provider calls a process died during, billed from their attempt line as attempt:interrupted rows",
)

feedback_total = Counter(
    METRIC_FEEDBACK_TOTAL,
    "Feedback submissions",
    ["thumbs"],
)

storage_refused_total = Counter(
    "inferroute_storage_refused_total",
    "Requests refused because the tenant holds as much as it may in Postgres, or has written as much as it may "
    "lately, by store (rag, feedback, usage_metadata)",
    ["store", "tenant_id"],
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
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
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
