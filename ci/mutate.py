"""Mutation testing on the code that decides who is billed, refused or served: plant one bug at a time and check
that a test fails (Q-03).

    python ci/mutate.py                    # every mutant of every target; exit 1 below the bar
    python ci/mutate.py --list             # the mutants, without running them
    python ci/mutate.py --only app/budget/hold.py --workers 4 --report mutation.json
    python ci/mutate.py --shard 2/12       # the second of twelve parts of about the same size (the nightly jobs)

A mutant is one small change to one target module: a comparison flipped (< to <=, == to !=), + to -,
and to or, a `not` dropped, an if's condition negated, a number moved by one, True to False, min to
max, a call statement removed, or an operator flipped inside a Lua script the module sends to Redis (the
ledger, the quota and the rate buckets keep their counts in Lua). Each mutant runs the target's tests
(TARGETS) in a copy of the tree, one copy per worker, the closest files first (_calls), stopping at the
first failure. A mutant some test fails on is killed; one every test passes is a survivor: a bug the suite would let through.

The bar: at least 90% of the mutants killed, and every survivor listed in tests/mutation/equivalent.json
with why it is equivalent (it changes nothing a caller or a bill can see). A survivor not listed fails the
run either way, so new money code without a test that pins it fails the nightly job. A --shard is held to the
bar by itself. A run that plants nothing has checked nothing, and fails. Logging and metric
calls are not mutated: what they record is checked by the observability suites, not these. A call is
quiet only by its receiver (a logger, or a metric the module imports from app.observability.metrics), never
by its method's name: a `self._local.observe(...)` or a `self._redis.set(...)` is money code and is mutated.

Services: the tests that need Postgres run where INFERROUTE_TEST_POSTGRES_DSN is set (each test makes its
own database, so workers do not collide). Each worker gets a database of its own on the Redis
INFERROUTE_TEST_REDIS_URL names, the ones after the number in the URL, so two runs at once on one server
do not collide when their URLs name numbers far enough apart. The suites that FLUSHALL or pause the whole
server are left out (INFERROUTE_TEST_REDIS_FLUSHABLE is unset for the workers).
"""
from __future__ import annotations

import argparse
import ast
import bisect
import concurrent.futures
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
EQUIVALENT = ROOT / "tests" / "mutation" / "equivalent.json"
BAR = 0.90

_MONEY_GATEWAY = [
    "tests/gateway/test_budget_routes.py", "tests/gateway/test_true_charges.py", "tests/gateway/test_web_search_cost.py",
    "tests/gateway/test_tenant_limits.py", "tests/gateway/test_unanswered_attempts.py",
    "tests/gateway/test_unusable_replies.py", "tests/gateway/test_usage_counters.py",
    "tests/gateway/test_fair_share.py", "tests/gateway/test_stream_lifecycle.py",
]
_TENANCY_GATEWAY = [
    "tests/gateway/test_keys_mode.py", "tests/gateway/test_route_access.py", "tests/gateway/test_tenant_walls.py",
    "tests/gateway/test_tenant_isolation.py", "tests/gateway/test_open_mode_callers.py",
    "tests/gateway/test_admin_api.py", "tests/gateway/test_admin_plane.py", "tests/gateway/test_tenant_deletion.py",
    "tests/gateway/test_usage_endpoint.py",
]
_CACHES = ["tests/cache", "tests/rag/test_document_versions.py", "tests/rag/test_degraded_search.py",
           "tests/gateway/test_tenant_walls.py", "tests/gateway/test_cancelled_attempts.py",
           "tests/gateway/test_tenant_deletion.py"]
def _gateway(*names: str) -> list[str]:
    return [f"tests/gateway/test_{name}.py" for name in names]


_MCP = ["tests/mcp/test_endings.py", "tests/mcp/test_connection.py", "tests/mcp/test_gateway.py", *_gateway("stop_ends_calls"),
        "tests/mcp/test_fair_tools.py", "tests/mcp/test_what_a_call_leaves.py", "tests/mcp/test_tenant_edges.py",
        *_gateway("mcp_fair_share", "mcp_grants", "mcp_registrations_kept", "busy_is_not_hung", "no_file_left")]


# The usage rows: what each attempt is written as, the file that keeps a row Postgres did not take, and the
# writer between the two. A row lost, doubled or priced wrong is a bill that is wrong.
_USAGE_ROWS = _gateway("usage_outbox", "outbox_durability", "outbox_line_versions", "outbox_passes", "outbox_rollout",
                       "usage_writer", "usage_log", "usage_row_deadline", "write_deadline", "usage_log_postgres",
                       "attempt_journal", "embedding_attempts", "see_failures", "usage_retention", "charged_amount")
# Which provider is asked, for how long, how often, and who is refused when one fails.
_FAILOVER = ["tests/resilience",
             *_gateway("auto_failover", "fair_share", "billed_signal", "retry_hints_and_attempts", "held_back_calls",
                       "normalized_errors", "unanswered_attempts", "unusable_replies", "cancelled_attempts",
                       "stream_lifecycle", "call_deadline"),
             "tests/routing/test_how_a_stream_ended.py", "tests/routing/test_busy_wave.py",
             "tests/routing/test_replicas.py", "tests/chaos/test_error_table.py"]
# What a call holds, settles and writes down, and who is refused before anything is spent.
_ROUTES = _gateway("routes_money", "routes", "charged_amount", "caller_chosen_names", "budget_routes", "web_search_cost", "embedding_metering",
                   "feedback_bounds", "rag_inputs", "rag_tool_loop", "true_charges", "openai_stream_billing",
                   "unanswered_attempts", "unusable_replies", "tenant_limits", "unreported_usage_quota",
                   "quota_hold_on_cancel", "gateway_internal_usage", "snapshot_pricing", "cost_reporting",
                   "usage_counters", "spend_reconciles", "rag_upsert", "rag_chat", "keys_mode", "mcp_grants",
                   "mcp_fair_share", "vectors_held", "backend_share", "strict_bodies", "semantic_cache_opt_in", "reply_ids",
                   "auto_tiers", "tenant_routing_configs",
                   "chat_contract", "billed_signal", "attribution", "retry_hints_and_attempts", "operator_surfaces",
                   "trace_correlation", "admin_api", "tenant_walls", "mcp_registrations_kept", "health_ready",
                   "openai_embeddings", "unusable_embeddings", "streaming", "fair_share", "see_failures",
                   "cancelled_attempts", "embedding_attempts", "body_cost", "llm_span", "trace_content", "stop_ends_calls",
                   "storage_limit_postgres", "rag_held", "reply_held") + [
                       "tests/ratelimit/test_outage_modes.py", "tests/experiments/test_ab_routing_e2e.py",
                       "tests/chaos/test_error_table.py"]
# Each target module, and the tests that pin it, the closest first (a run stops at its first failure).
TARGETS: dict[str, list[str]] = {
    "app/budget/estimate.py": ["tests/budget/test_estimate.py", "tests/budget/test_true_bound.py", "tests/budget",
                               *_MONEY_GATEWAY],
    "app/budget/hold.py": ["tests/budget/test_hold.py", "tests/budget/test_hold_clamp.py", "tests/budget",
                           *_MONEY_GATEWAY],
    "app/budget/ledger.py": ["tests/budget/test_ledger.py", "tests/budget", *_MONEY_GATEWAY, "tests/chaos"],
    "app/budget/rebuild.py": ["tests/budget/test_ledger_rebuild.py", "tests/budget/test_rebuild_postgres.py",
                              "tests/budget", "tests/observability/test_operator_signals.py",
                              "tests/gateway/test_usage_export_postgres.py"],
    "app/budget/late_closes.py": ["tests/budget/test_late_closes.py", "tests/budget/test_lost_replies.py",
                                  "tests/ratelimit/test_quota_lost_replies.py"],
    "app/budget/shared_runs.py": ["tests/budget/test_shared_runs.py", "tests/budget/test_ledger_rebuild.py",
                                  "tests/ratelimit/test_quota_rebuild.py"],
    "app/budget/reset.py": ["tests/budget/test_reset.py", "tests/budget/test_ledger_reset_command.py",
                            "tests/ratelimit/test_outage_use_and_rebuild.py"],
    # What every call is billed at. The table is pinned to a reviewed copy (tests/routing/reviewed_prices.py).
    "app/routing/pricing.py": ["tests/routing/test_reviewed_prices.py", "tests/routing/test_cost_arithmetic.py",
                               "tests/routing/test_pricing.py", "tests/routing/test_price_coverage.py", "tests/budget", *_MONEY_GATEWAY],
    # Who gets a call with tools, a schema or an image, and how much one is held for. Pinned the same way
    # (tests/routing/reviewed_models.py).
    "app/routing/model_catalog.py": ["tests/routing/test_reviewed_models.py", "tests/routing/test_model_catalog.py",
                                     *_gateway("models_endpoint", "auto_capabilities"), "tests/budget/test_estimate.py"],
    "app/ratelimit/quota.py": ["tests/ratelimit/test_quota_edges.py", "tests/ratelimit", *_MONEY_GATEWAY,
                               "tests/chaos"],
    "app/ratelimit/token_bucket.py": ["tests/ratelimit", "tests/gateway/test_tenant_limits.py", "tests/chaos"],
    "app/ratelimit/outage.py": ["tests/ratelimit", "tests/gateway/test_redis_outage.py", "tests/chaos"],
    "app/gateway/tenancy.py": ["tests/gateway/test_tenant_ids_are_stable.py", "tests/gateway/test_upstream_identity.py",
                               *_TENANCY_GATEWAY, "tests/auth"],
    "app/gateway/access.py": [*_TENANCY_GATEWAY, "tests/auth"],
    "app/auth/authenticator.py": ["tests/auth", *_TENANCY_GATEWAY],
    # A key's expiry and revocation, the model allowlist match, and a plan's limits over the defaults.
    "app/auth/keys.py": ["tests/auth/test_keys.py", "tests/auth", *_TENANCY_GATEWAY,
                         "tests/gateway/test_tenant_limits.py", "tests/gateway/test_budget_routes.py",
                         "tests/gateway/test_semantic_cache_opt_in.py"],
    # The caches: a wrong key, partition or lifetime serves somebody the answer to another question.
    "app/cache/exact_cache.py": _CACHES,
    "app/cache/semantic_cache.py": _CACHES,
    "app/cache/pipeline.py": _CACHES,
    "app/cache/policy.py": _CACHES,
    "app/cache/coalescer.py": _CACHES,
    "app/cache/embedding.py": [*_CACHES, "tests/gateway/test_gateway_internal_usage.py"],
    "app/rag/versions.py": ["tests/rag/test_document_versions.py", *_CACHES],
    # The write-ahead lines that bill a call whose process died during it.
    "app/gateway/attempt_journal.py": ["tests/gateway/test_attempt_journal_sync.py", "tests/gateway/test_outbox_not_writable.py",
                                       "tests/gateway/test_attempt_journal_files.py",
                                       "tests/gateway/test_attempt_journal.py", "tests/gateway/test_group_commit.py"],
    "app/gateway/group_commit.py": ["tests/gateway/test_group_commit_flush.py", "tests/gateway/test_group_commit.py",
                                    "tests/gateway/test_attempt_journal_files.py",
                                    "tests/gateway/test_attempt_journal.py"],
    "app/gateway/usage_row.py": [*_gateway("usage_row", "usage_row_columns", "outbox_line_versions", "snapshot_pricing",
                                           "true_charges", "cost_reporting", "attribution", "usage_counters", "spend_reconciles"),
                                 *_USAGE_ROWS, *_gateway("usage_endpoint", "usage_export_postgres")],
    "app/gateway/usage_outbox.py": [*_gateway("outbox_depth", "outbox_not_writable", "no_file_left", "usage_writer_failures"), *_USAGE_ROWS, "tests/budget/test_waiting_rows.py",
                                    "tests/budget/test_rebuild_postgres.py",
                                    "tests/observability/test_operator_signals.py"],
    # Where the rows go when the process can open no more files, and the lines that are the only record of one.
    "app/core/open_files.py": ["tests/core/test_open_files.py", "tests/gateway/test_no_file_left.py"],
    "app/observability/log_writer.py": ["tests/observability/test_log_writer.py"],
    "app/observability/outbox_gauge.py": [*_gateway("outbox_not_writable"), "tests/observability/test_operator_signals.py"],
    "app/gateway/usage_writer.py": [*_gateway("usage_writer_failures", "outbox_not_writable", "usage_writer"), *_USAGE_ROWS, *_gateway("spend_reconciles"),
                                    "tests/budget/test_rebuild_postgres.py",
                                    "tests/observability/test_operator_signals.py", "tests/test_lifespan.py"],
    # Which attempts are written ahead, and who pays for the calls the gateway makes for itself.
    "app/gateway/billing_context.py": _gateway("billing_context", "gateway_internal_usage", "unanswered_attempts",
                                               "unusable_replies", "embedding_attempts", "group_commit",
                                               "embedding_metering", "attempt_journal", "cancelled_attempts",
                                               "charged_amount", "spend_reconciles", "true_charges", "auto_tiers"),
    "app/gateway/streaming.py": [*_gateway("stream_wire", "streaming", "citations", "stream_lifecycle", "stream_withdrawn_text",
                                           "thinking_round_trip", "stream_answering_model", "openai_stream_billing",
                                           "refusal_text_is_held", "text_check", "unreported_usage_quota", "fair_share", "cancelled_attempts",
                                           "usage_row_deadline", "unanswered_attempts", "billed_signal", "llm_span",
                                           "call_deadline", "stop_ends_calls"),
                                 "tests/adapters/test_replies_that_cannot_be_written.py",
                                 "tests/observability/test_given_up_calls.py", "tests/chaos/test_error_table.py"],
    "app/resilience/failover.py": ["tests/resilience/test_failover_answers.py", "tests/resilience/test_failover.py",
                                   "tests/resilience/test_failover_kinds.py", "tests/gateway/test_no_file_left.py",
                                   *_FAILOVER],
    "app/resilience/breakers.py": ["tests/resilience/test_breaker_slots_and_waits.py",
                                   "tests/resilience/test_streams_on_the_breaker.py",
                                   "tests/resilience/test_stalled_streams.py",
                                   "tests/resilience/test_refused_tests.py",
                                   "tests/resilience/test_fair_breakers.py", *_FAILOVER],
    "app/resilience/circuit_breaker.py": ["tests/resilience/test_circuit_breaker.py",
                                          "tests/resilience/test_breaker_slots_and_waits.py",
                                          "tests/resilience/test_streams_on_the_breaker.py",
                                          "tests/resilience/test_stalled_streams.py",
                                          "tests/resilience/test_one_tenants_tests.py",
                                          "tests/resilience/test_refused_tests.py",
                                          "tests/resilience/test_shared_breakers.py", *_FAILOVER],
    # The wire: what a provider is asked, and the tokens, finish and error its answer is read as.
    "app/adapters/openai.py": ["tests/adapters/test_openai_wire.py", "tests/adapters/test_openai_adapter.py",
                               "tests/adapters/test_openai_stream.py",
                               "tests/adapters/test_openai_unusable_replies.py",
                               *_gateway("openai_stream_billing", "openai_embeddings", "cancelled_attempts", "citations", "web_search_cost"),
                               "tests/adapters",
                               *_gateway("openai_fields", "values_that_ask_for_nothing", "normalized_errors",
                                         "unusable_embeddings", "no_file_left")],
    "app/adapters/anthropic.py": ["tests/adapters/test_anthropic_wire.py", "tests/adapters/test_anthropic_adapter.py",
                                  "tests/adapters/test_anthropic_stream.py",
                                  "tests/adapters/test_claude_model_rules.py",
                                  "tests/adapters/test_translation.py", "tests/adapters/test_anthropic_thinking.py",
                                  "tests/adapters/test_thinking_after_an_edit.py",
                                  "tests/adapters/test_anthropic_cache_breakpoints.py",
                                  "tests/adapters/test_anthropic_cache_scope.py", "tests/adapters",
                                  *_gateway("thinking_round_trip", "cancelled_attempts", "cost_reporting", "true_charges",
                                            "values_that_ask_for_nothing")],
    # How long a provider that only shows signs of life is waited for: too short cuts a model that thinks.
    "app/adapters/silence.py": ["tests/adapters/test_silence.py"],
    # Who is served when a process is full, and what a failure of Redis means then.
    "app/adapters/pool.py": ["tests/adapters/test_probe_and_pool.py", "tests/adapters/test_split_pool.py"],
    "app/adapters/split_pool.py": ["tests/adapters/test_split_pool.py", "tests/adapters/test_probe_and_pool.py"],
    "app/resilience/in_flight.py": _gateway("busy_is_not_hung", "backend_share", "fair_share", "tenant_limits",
                                            "operator_surfaces", "held_back_calls", "provider_share"),
    "app/resilience/upstream_share.py": ["tests/resilience/test_upstream_share.py", "tests/gateway/test_fair_share.py",
                                         "tests/chaos/test_error_table.py"],
    "app/core/redis_store.py": ["tests/core/test_redis_store.py", "tests/core/test_late_loop.py",
                                "tests/gateway/test_redis_outage.py", "tests/gateway/test_no_file_left.py",
                                "tests/chaos/test_outage_table.py"],
    "app/core/loop_lateness.py": ["tests/core/test_late_loop.py"],
    # Who may hold Postgres's few connections: a tenant that takes them all stops everyone's writes.
    "app/core/connection_share.py": ["tests/core/test_connection_share.py", *_gateway("rag_share_postgres")],
    # What a tenant may store of the disk that every tenant's bill is on, and its documents themselves.
    "app/core/tenant_storage.py": ["tests/core/test_tenant_storage.py", "tests/rag/test_storage_limit_postgres.py",
                                   *_gateway("failed_writes_postgres", "storage_limit_postgres")],
    "app/rag/store.py": ["tests/rag/test_stored_bytes.py", "tests/rag/test_store.py", "tests/rag/test_store_memory_cap.py",
                         "tests/rag/test_document_versions.py", "tests/rag/test_documents_by_bytes.py",
                         "tests/rag/test_degraded_search.py", "tests/rag/test_rag_service.py", "tests/rag/test_retriever.py",
                         *_gateway("rag_inputs", "tenant_deletion", "rag_held"), "tests/rag/test_store_state_postgres.py",
                         "tests/rag/test_storage_limit_postgres.py", "tests/rag/test_store_postgres.py",
                         *_gateway("failed_writes_postgres", "storage_limit_postgres")],
    "app/gateway/attribution.py": _gateway("attribution", "usage_log"),
    # What a tenant is told it used, and what it has left.
    "app/gateway/usage.py": _gateway("usage_endpoint", "usage_reads_postgres", "usage_export", "usage_export_postgres"),
    # The schema, how it changes under a gateway that runs, and the pool.
    "app/core/database.py": ["tests/core/test_schema.py", "tests/core/test_database_backoff.py",
                             "tests/core/test_schema_versions_postgres.py", "tests/core/test_migration_postgres.py",
                             "tests/core/test_usage_id_postgres.py", "tests/core/test_connection_share.py",
                             "tests/rag/test_store_postgres.py", "tests/rag/test_storage_limit_postgres.py",
                             *_gateway("usage_log", "usage_log_postgres", "health_ready", "no_file_left")],
    # The request path. What an attempt that failed cost is read from how far its exchange got.
    "app/adapters/exchange.py": ["tests/adapters/test_exchange.py", "tests/adapters/test_kept_connection_partial_head.py",
                                 "tests/adapters/test_status_decides.py", "tests/adapters/test_kept_connections.py",
                                 *_gateway("unanswered_attempts", "openai_embeddings", "embedding_attempts"),
                                 "tests/adapters/test_probe_and_pool.py", "tests/adapters/test_split_pool.py",
                                 "tests/adapters/test_anthropic_adapter.py"],
    # Who is refused before a route runs: by address, key, path, size, time and rate.
    "app/gateway/middleware.py": [*_gateway("middleware", "open_mode_callers", "body_limit", "body_held", "cors",
                                            "trusted_proxies", "keys_mode", "operator_surfaces", "tenant_limits",
                                            "trace_correlation", "internal_errors", "body_cost", "see_failures",
                                            "write_deadline", "route_access", "redis_outage", "stop_ends_calls",
                                            "reply_held", "llm_span")],
    # What a reply and a search's documents count for, and for how long.
    "app/gateway/reply.py": _gateway("reply_held"),
    "app/rag/counted.py": _gateway("rag_held", "rag_chat"),
    # Which providers may be asked, in what order, and what a call takes of their limits.
    "app/routing/routing_service.py": ["tests/routing/test_routing_service.py",
                                       "tests/routing/test_how_a_stream_ended.py",
                                       *_gateway("auto_tiers", "auto_capabilities", "auto_failover",
                                                 "tenant_routing_configs"),
                                       "tests/routing/test_probe_against_calls.py",
                                       "tests/routing/test_model_pinning.py",
                                       "tests/resilience/test_upstream_share.py",
                                       "tests/resilience/test_shared_breakers.py",
                                       *_gateway("fair_share", "held_back_calls", "provider_share", "backend_share", "stream_lifecycle",
                                                 "streaming", "busy_is_not_hung"),
                                       "tests/chaos/test_error_table.py"],
    "app/gateway/routes.py": _ROUTES,
    # How long a call may wait, and what one that a deadline, its client or a stop ended may have cost.
    "app/gateway/call_deadline.py": _gateway("call_deadline", "stop_ends_calls", "cancelled_attempts", "embedding_attempts",
                                             "billed_signal", "unanswered_attempts", "stream_lifecycle"),
    "app/core/open_calls.py": [*_gateway("stop_ends_calls"), "tests/test_entrypoint.py", "tests/test_stop_of_a_process.py"],
    "app/routing/replicas.py": ["tests/routing/test_replicas.py", "tests/routing/test_how_a_stream_ended.py",
                                "tests/routing/test_busy_wave.py",
                                "tests/adapters/test_status_decides.py"],
    "app/gateway/embeddings.py": _gateway("openai_embeddings", "embedding_attempts", "embedding_metering",
                                          "unusable_embeddings", "routes_money", "gateway_internal_usage", "loop_held", "vectors_held",
                                          "backend_share", "busy_is_not_hung"),
    "app/gateway/errors.py": [*_gateway("error_replies", "normalized_errors", "provider_error_text",
                                        "errors_repeat_little", "strict_bodies", "openai_fields", "web_search_cost", "chat_contract", "billed_signal",
                                        "retry_hints_and_attempts", "budget_routes", "held_back_calls", "routes",
                                        "tenant_routing_configs", "see_failures", "stop_ends_calls", "storage_limit_postgres"),
                              "tests/chaos/test_error_table.py"],
    # What a log line may say of a request or a provider's answer: a mistake here shows one tenant's text to all.
    "app/observability/log_words.py": ["tests/observability/test_foreign_text_is_told.py",
                                       *_gateway("no_request_text_in_logs", "normalized_errors")],
    # Whether a tool may have run. A mistake here runs it twice, or refuses a call another replica could take.
    "app/mcp/connection.py": _MCP,
    "app/mcp/gateway.py": _MCP,
    "app/mcp/registry.py": ["tests/mcp/test_fair_tools.py", "tests/mcp/test_registry.py",
                            "tests/mcp/test_registry_load.py", "tests/mcp/test_registry_postgres.py", *_MCP],
}

# Functions of a target that nothing in app/ calls: tests use them to set a scope up or read it back, and
# the request path does not run them. A planted bug there changes nothing a caller or a bill sees, so they
# are not mutated; check_uncalled() fails the run the day app/ calls one, and its mutants count again.
UNCALLED: dict[str, dict[str, str]] = {
    "app/ratelimit/quota.py": {
        "QuotaEnforcer.check": "reserve() replaced it on the request path (MON-11); tests read a scope with it",
        "QuotaEnforcer.consume": "reserve() and settle() replaced it; tests fill a scope's counters with it",
    },
}

# Calls whose statement is not removed and whose arguments are not mutated: what they record is the
# observability suites' to check. A call is quiet by what it is called on, the first name of its chain
# (`logger` in logger.warning(...), the metric in metric.labels(...).inc()): a method name alone says
# nothing, since `observe` and `set` are also the outage counters' and Redis's.
_LOGGERS = frozenset({"logger", "logging", "log"})
_METRICS_MODULE = "app.observability.metrics"
_COMPARE = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">", ast.Eq: "!=", ast.NotEq: "==",
            ast.In: "not in", ast.NotIn: "in", ast.Is: "is not", ast.IsNot: "is"}
_COMPARE_TEXT = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
                 ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not"}
_BINOP = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/"), ast.Div: ("/", "*"),
          ast.FloorDiv: ("//", "/")}
_AUG = {ast.Add: ("+=", "-="), ast.Sub: ("-=", "+=")}
# Operators inside Lua source, and what each becomes. Longest first, so ">=" is never read as ">".
_LUA = [(" >= ", " > "), (" <= ", " < "), (" > ", " >= "), (" < ", " <= "), (" == ", " ~= "), (" ~= ", " == "),
        (" + ", " - "), (" - ", " + "), (" and ", " or "), (" or ", " and ")]


@dataclass(frozen=True)
class Mutant:
    path: str
    scope: str  # the enclosing function or class, dotted ("BudgetLedger.reserve"), or "<module>"
    kind: str
    original: str
    replacement: str
    nth: int  # this (scope, kind, original, replacement) is the nth such change in its scope
    line: int
    start: int  # character offsets into the file's text
    end: int

    @property
    def id(self) -> str:
        """Stable across edits elsewhere in the file: no line number in it."""
        return f"{self.path}::{self.scope}::{self.kind}::{self.original!r}->{self.replacement!r}#{self.nth}"

    def apply(self, source: str) -> str:
        return source[:self.start] + self.replacement + source[self.end:]


def _metric_names(module: ast.Module) -> set[str]:
    """The names a module binds to app.observability.metrics or to what it holds (`from ... import counter`)."""
    names: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom) and node.module == _METRICS_MODULE:
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module == _METRICS_MODULE.rsplit(".", 1)[0]:
            names.update(alias.asname or alias.name for alias in node.names if alias.name == "metrics")
        elif isinstance(node, ast.Import):
            names.update(alias.asname for alias in node.names if alias.name == _METRICS_MODULE and alias.asname)
    return names


def _first_name(func: ast.AST) -> str | None:
    """The name a call chain starts from: `metric` in metric.labels(a=1).inc, None for self._x or f().y."""
    node = func
    while isinstance(node, (ast.Attribute, ast.Call)):
        node = node.value if isinstance(node, ast.Attribute) else node.func
    return node.id if isinstance(node, ast.Name) else None


class _Finder(ast.NodeVisitor):
    """Every mutant of one module's source."""

    def __init__(self, path: str, source: str):
        self.path = path
        self.source = source
        self.lines = source.splitlines(keepends=True)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))
        self.scope: list[str] = []
        self.found: list[tuple[str, str, str, str, int, int, int]] = []
        self._quiet_depth = 0
        self._textual: set[int] = set()  # the BinOps that join text
        self._no_mutate = {number for number, line in enumerate(self.lines, 1) if "pragma: no mutate" in line}
        self._quiet_names = _LOGGERS | _metric_names(ast.parse(source))

    def quiet(self, func: ast.AST) -> bool:
        """A call on a logger, or on a metric: `logger.warning`, `metric.labels(...).inc`, `logging.getLogger`."""
        return isinstance(func, ast.Attribute) and _first_name(func) in self._quiet_names

    def offset(self, line: int, col: int) -> int:
        # ast columns are UTF-8 byte offsets within the line.
        return self.starts[line - 1] + len(self.lines[line - 1].encode()[:col].decode(errors="ignore"))

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (self.offset(node.lineno, node.col_offset),  # type: ignore[attr-defined]
                self.offset(node.end_lineno, node.end_col_offset))  # type: ignore[attr-defined]

    def add(self, kind: str, start: int, end: int, replacement: str, line: int) -> None:
        if self._quiet_depth or line in self._no_mutate:
            return
        original = self.source[start:end]
        if original == replacement:
            return
        scope = ".".join(self.scope) or "<module>"
        self.found.append((scope, kind, original, replacement, line, start, end))

    def _between(self, left: ast.AST, right: ast.AST, token: str) -> tuple[int, int] | None:
        """The span of `token` between two nodes' text (an operator ast does not place)."""
        _, after_left = self.span(left)
        before_right, _ = self.span(right)
        gap = self.source[after_left:before_right]
        match = re.search(r"(?<![<>=!])" + re.escape(token) + r"(?![<>=])" if token[0] in "<>=!" else
                          r"\b" + re.escape(token) + r"\b" if token[0].isalpha() else re.escape(token), gap)
        if match is None:
            return None
        return after_left + match.start(), after_left + match.end()

    # -- scopes and the parts never mutated --------------------------------------------------------

    def _scoped(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(node.name)
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]  # the docstring
        for statement in body:  # not the decorators, defaults or annotations
            self.visit(statement)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped  # type: ignore[assignment]

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)  # not the annotation

    def visit_arg(self, node: ast.arg) -> None:
        return  # annotations

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        return  # messages

    def visit_Call(self, node: ast.Call) -> None:
        if self.quiet(node.func):
            self._quiet_depth += 1
            self.generic_visit(node)
            self._quiet_depth -= 1
            return
        if isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
            start, end = self.span(node.func)
            self.add("min-max", start, end, "max" if node.func.id == "min" else "min", node.lineno)
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        return  # the error raised is checked by the tests of the path that raises it, not its arguments

    # -- the mutations ---------------------------------------------------------------------------------

    def visit_Compare(self, node: ast.Compare) -> None:
        left: ast.AST = node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            where = self._between(left, right, _COMPARE_TEXT[type(op)])
            if where is not None:
                self.add("compare", *where, _COMPARE[type(op)], node.lineno)
            left = right
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        swap = _BINOP.get(type(node.op))
        textual = id(node) in self._textual or any(
            isinstance(side, (ast.JoinedStr, ast.List, ast.Tuple)) or
            (isinstance(side, ast.Constant) and isinstance(side.value, (str, bytes))) for side in (node.left, node.right))
        if textual:  # text joined in parts ("a" + b + c): every part of it is text
            self._textual.update(id(inner) for inner in ast.walk(node) if isinstance(inner, ast.BinOp))
        if swap and not textual:
            where = self._between(node.left, node.right, swap[0])
            if where is not None:
                self.add("arithmetic", *where, swap[1], node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        swap = _AUG.get(type(node.op))
        if swap:
            where = self._between(node.target, node.value, swap[0])
            if where is not None:
                self.add("arithmetic", *where, swap[1], node.lineno)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        token, other = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
        where = self._between(node.values[0], node.values[1], token)
        if where is not None:
            self.add("boolean", *where, other, node.lineno)
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if isinstance(node.op, ast.Not):
            start, _ = self.span(node)
            operand_start, _ = self.span(node.operand)
            self.add("drop-not", start, operand_start, "", node.lineno)
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        start, end = self.span(node.test)
        self.add("negate-if", start, end, f"not ({self.source[start:end]})", node.lineno)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        value = node.value
        start, end = self.span(node)
        if isinstance(value, bool):
            self.add("constant", start, end, str(not value), node.lineno)
        elif isinstance(value, int):
            self.add("constant", start, end, str(value + 1), node.lineno)
        elif isinstance(value, float):
            self.add("constant", start, end, repr(value * 2 if value else 1.0), node.lineno)
        elif isinstance(value, str) and "redis.call" in value:
            self._lua(node, value, start)

    def _lua(self, node: ast.Constant, script: str, start: int) -> None:
        """Operators inside a Lua script: each occurrence, one mutant. Its text in the file is the literal's."""
        literal = self.source[start:self.span(node)[1]]
        taken: set[int] = set()
        for token, other in _LUA:
            for match in re.finditer(re.escape(token), literal):
                if any(position in taken for position in range(match.start(), match.end())):
                    continue
                line_start = literal.rfind("\n", 0, match.start()) + 1
                if "--" in literal[line_start:match.start()]:
                    continue  # inside a Lua comment
                taken.update(range(match.start(), match.end()))
                line = node.lineno + literal[:match.start()].count("\n")
                self.add("lua", start + match.start(), start + match.end(), other, line)

    def visit_Expr(self, node: ast.Expr) -> None:
        call = node.value.value if isinstance(node.value, ast.Await) else node.value
        if isinstance(call, ast.Call) and not self.quiet(call.func):
            start, end = self.span(node)
            self.add("drop-call", start, end, "pass", node.lineno)
        self.generic_visit(node)


def check_uncalled() -> None:
    """Fail when app/ calls a function UNCALLED says nothing calls: its mutants must count again.

    A call is `<receiver>.<method>(...)` whose receiver's text names the owner ("quota" for
    QuotaEnforcer), so that rate_limiter.check() is not taken for QuotaEnforcer.check().
    """
    for scopes in UNCALLED.values():
        for scope in scopes:
            owner, method = scope.split(".")
            hint = re.sub(r"(Enforcer|Ledger|Limiter)$", "", owner).lower()
            for module in sorted((ROOT / "app").rglob("*.py")):
                for node in ast.walk(ast.parse(module.read_text())):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                            and node.func.attr == method and hint in ast.unparse(node.func.value).lower():
                        raise SystemExit(f"{module.relative_to(ROOT)}:{node.lineno} calls {scope}, which "
                                         f"UNCALLED in ci/mutate.py says nothing in app/ calls: remove it there")


def _uncalled(path: str, scope: str) -> bool:
    return any(scope == name or scope.startswith(name + ".") for name in UNCALLED.get(path, {}))


def mutants_of(path: str, among: set[str] | None = None) -> list[Mutant]:
    """The mutants of the module at `path`; with `among`, only those of these ids (each costs a parse of the module)."""
    source = (ROOT / path).read_text()
    finder = _Finder(path, source)
    module = ast.parse(source)
    finder.visit(module)
    # Where each statement of the module ends: only the one that holds a mutant is parsed again.
    ends = [0, *(finder.span(statement)[1] for statement in module.body)]
    seen: Counter[tuple[str, str, str, str]] = Counter()
    out = []
    for scope, kind, original, replacement, line, start, end in sorted(finder.found, key=lambda f: f[5]):
        if _uncalled(path, scope):
            continue
        key = (scope, kind, original, replacement)
        seen[key] += 1
        mutant = Mutant(path, scope, kind, original, replacement, seen[key], line, start, end)
        if among is not None and mutant.id not in among:
            continue
        try:
            at = bisect.bisect_right(ends, start)
            ast.parse(source[ends[at - 1]:start] + replacement + source[end:ends[at]])
        except SyntaxError:
            continue
        out.append(mutant)
    return out


def shard(paths: list[str], spec: str) -> list[str]:
    """Part K of N ("K/N") of `paths`, whole modules, the parts about equal in mutants.

    Every module is in exactly one part, whatever is added to TARGETS: the nightly job names only K and N.
    """
    try:
        k, n = (int(part) for part in spec.split("/"))
    except ValueError:
        raise SystemExit(f"--shard {spec!r}: give K/N, such as 2/6") from None
    if not 1 <= k <= n:
        raise SystemExit(f"--shard {spec!r}: K goes from 1 to N")
    parts: list[list[str]] = [[] for _ in range(n)]
    sizes = [0] * n
    size_of = {path: len(mutants_of(path)) for path in paths}
    for path in sorted(paths, key=lambda path: (-size_of[path], path)):  # the biggest first, each to the smallest part
        smallest = sizes.index(min(sizes))
        parts[smallest].append(path)
        sizes[smallest] += size_of[path]
    return parts[k - 1]


# --- running ------------------------------------------------------------------------------------------

def _copy_tree(into: Path) -> Path:
    if into.exists():
        shutil.rmtree(into)  # a run that was stopped may have left a mutant in it
    ignore = shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.pyc", ".mypy_cache", ".ruff_cache",
                                    "node_modules", ".pytest_cache")
    shutil.copytree(ROOT, into, ignore=ignore, symlinks=True)
    return into


def _worker_env(worker: int) -> dict[str, str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "INFERROUTE_TEST_REQUIRE_SERVICES": "0"}
    env.pop("INFERROUTE_TEST_REDIS_FLUSHABLE", None)
    url = env.get("INFERROUTE_TEST_REDIS_URL")
    if url:  # a database of its own per worker: the suites delete their keys by pattern, in their database
        parts = urlsplit(url)
        first = int(parts.path.strip("/") or 0) + 1
        env["INFERROUTE_TEST_REDIS_URL"] = urlunsplit(parts._replace(path=f"/{first + worker}"))
    return env


_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)


def _pytest(tree: Path, tests: list[str], env: dict[str, str], timeout_s: float) -> tuple[str, float, str]:
    """(outcome, seconds, the test that failed): which test killed a mutant goes in the report, so a kill
    by a test that has nothing to do with the planted bug (a flaky one) shows."""
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-rfE", "-p", "no:cacheprovider", "--no-header",
               "-o", "addopts=--strict-markers", *tests]
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return "timeout", time.monotonic() - started, ""
    elapsed = time.monotonic() - started
    if result.returncode == 0:
        return "survived", elapsed, ""
    if result.returncode == 5:
        return "no-tests", elapsed, ""
    failed = _FAILED.search(result.stdout)
    return "killed", elapsed, failed.group(1) if failed else f"pytest exit {result.returncode}"


def _calls(tests: list[str]) -> list[list[str]]:
    """The pytest calls for a target's tests: the files before its first folder, then the rest without them.

    Named together with their folder, the files run in the folder's order, not first: a mutant that the
    closest file kills in a second then waited for the whole folder before it, up to the timeout.
    """
    folder = next((at for at, test in enumerate(tests) if not test.endswith(".py")), 0)
    closest = tests[:folder]
    return [closest, [*tests[folder:], *(f"--ignore={test}" for test in closest)]] if closest else [tests]


def _run_tests(tree: Path, tests: list[str], env: dict[str, str], timeout_s: float) -> tuple[str, float, str]:
    """_pytest() over each of _calls(), until one fails; `timeout_s` is for all of them together."""
    outcomes, elapsed = set(), 0.0
    for call in _calls(tests):
        outcome, seconds, killed_by = _pytest(tree, call, env, timeout_s - elapsed)
        elapsed += seconds
        if outcome in ("killed", "timeout"):
            return outcome, elapsed, killed_by
        outcomes.add(outcome)
    return "survived" if "survived" in outcomes else "no-tests", elapsed, ""


@dataclass
class Result:
    id: str
    path: str
    line: int
    kind: str
    original: str
    replacement: str
    outcome: str  # killed, timeout, survived, equivalent, no-tests
    seconds: float
    killed_by: str = ""  # the first test that failed


def run(mutants: list[Mutant], workers: int, workdir: Path) -> list[Result]:
    trees: queue.Queue[tuple[int, Path]] = queue.Queue()
    for worker in range(workers):
        trees.put((worker, _copy_tree(workdir / f"tree-{worker}")))
    baseline: dict[str, float] = {}
    worker, tree = trees.get()
    for path in sorted({m.path for m in mutants}):
        outcome, seconds, failed = _run_tests(tree, TARGETS[path], _worker_env(worker), timeout_s=900)
        if outcome != "survived":
            raise SystemExit(f"the tests of {path} do not pass on the unchanged tree ({outcome} by "
                             f"{failed or 'no named test'}); fix that first")
        baseline[path] = seconds
        print(f"baseline {path}: {seconds:.1f} s", flush=True)
    trees.put((worker, tree))

    def one(mutant: Mutant) -> Result:
        worker, tree = trees.get()
        target = tree / mutant.path
        original = target.read_text()
        try:
            target.write_text(mutant.apply(original))
            outcome, seconds, killed_by = _run_tests(tree, TARGETS[mutant.path], _worker_env(worker),
                                                      timeout_s=max(60.0, baseline[mutant.path] * 3))
        finally:
            target.write_text(original)
            trees.put((worker, tree))
        return Result(mutant.id, mutant.path, mutant.line, mutant.kind, mutant.original, mutant.replacement,
                      outcome, round(seconds, 2), killed_by)

    results: list[Result] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for done, result in enumerate(pool.map(one, mutants), 1):
            results.append(result)
            if result.outcome == "survived":
                print(f"[{done}/{len(mutants)}] SURVIVED {result.path}:{result.line} {result.kind} "
                      f"{result.original!r} -> {result.replacement!r}", flush=True)
            elif done % 25 == 0:
                print(f"[{done}/{len(mutants)}]", flush=True)
    return results


def load_equivalent() -> dict[str, str]:
    if not EQUIVALENT.exists():
        return {}
    return {entry["id"]: entry["why"] for entry in json.loads(EQUIVALENT.read_text())}


def verdict(results: list[Result], equivalent: dict[str, str]) -> tuple[bool, str]:
    for result in results:
        if result.outcome == "survived" and result.id in equivalent:
            result.outcome = "equivalent"
    counts = Counter(result.outcome for result in results)
    killed = counts["killed"] + counts["timeout"]
    total = len(results)
    score = killed / total if total else 0.0  # nothing planted, nothing checked
    unlisted = [r for r in results if r.outcome == "survived"]
    lines = [f"{total} mutants: {killed} killed ({counts['timeout']} by a timeout), {counts['equivalent']} "
             f"equivalent (tests/mutation/equivalent.json), {len(unlisted)} survived unlisted, "
             f"{counts['no-tests']} with no tests. Killed: {score:.1%} (bar {BAR:.0%})."]
    for path in sorted({r.path for r in results}):
        mine = [r for r in results if r.path == path]
        dead = sum(r.outcome in ("killed", "timeout") for r in mine)
        lines.append(f"  {path}: {dead}/{len(mine)} killed ({dead / len(mine):.0%})")
    for r in unlisted:
        lines.append(f"  SURVIVOR {r.path}:{r.line} {r.kind} {r.original!r} -> {r.replacement!r}\n    id: {r.id}")
    return score >= BAR and not unlisted and not counts["no-tests"], "\n".join(lines)


def _module(result: dict) -> str:
    return result["id"].split("::")[0]


def _still_to_kill(mutants: list[Mutant], earlier: list[dict], report: Path, *, modules: list[str]) -> list[Mutant]:
    """The mutants of `modules` that no test had killed in an earlier report.

    None left is a pass, so a report that cannot say so is refused: one that
    is empty or has nothing about a module asked for, and one with a survivor
    that is no longer in the code. That mutant's line changed, and what is
    planted there now has never been run.
    """
    not_run = sorted(set(modules) - {_module(result) for result in earlier})
    if not modules or not_run:
        raise SystemExit(f"nothing was checked: {report} has no result for {', '.join(not_run) or 'any module'}")
    alive = {result["id"] for result in earlier
             if result["outcome"] in ("survived", "no-tests") and _module(result) in modules}
    gone = sorted(alive - {mutant.id for mutant in mutants})
    if gone:
        raise SystemExit(f"{len(gone)} mutants that survived in {report} are no longer in the code; run their "
                         f"modules in full: {', '.join(gone)}")
    return [mutant for mutant in mutants if mutant.id in alive]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", action="append", help="a target module (repeatable); default: every target")
    parser.add_argument("--shard", metavar="K/N", help="only part K of N of the target modules")
    parser.add_argument("--list", action="store_true", help="print the mutants and exit")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--report", type=Path, help="write every result here as JSON")
    parser.add_argument("--workdir", type=Path, help="where the worker trees go (default: a temporary folder)")
    parser.add_argument("--again", type=Path, metavar="REPORT",
                        help="run only the mutants no test killed in an earlier --report (after adding tests)")
    args = parser.parse_args(argv)
    check_uncalled()
    paths = args.only or list(TARGETS)
    unknown = [p for p in paths if p not in TARGETS]
    if unknown:
        parser.error(f"not a target: {', '.join(unknown)} (targets: {', '.join(TARGETS)})")
    if args.shard:
        paths = shard(paths, args.shard)
    earlier = json.loads(args.again.read_text()) if args.again else []
    if args.again and not (args.only or args.shard):
        paths = sorted({_module(result) for result in earlier})
    mutants = [m for path in paths if path in TARGETS for m in mutants_of(path)]
    if args.again:
        mutants = _still_to_kill(mutants, earlier, args.again, modules=paths)
        if not mutants:
            print(f"Nothing left to run: no mutant survived in {args.again}.")
            return 0
    if args.list:
        for m in mutants:
            print(f"{m.path}:{m.line} {m.kind} {m.original!r} -> {m.replacement!r}")
        print(f"{len(mutants)} mutants")
        return 0
    if not mutants:
        raise SystemExit("no mutants to run, so nothing was checked: a --shard with no module in it (fewer modules "
                         "than parts)")
    with tempfile.TemporaryDirectory(prefix="inferroute-mutants-") as scratch:
        workdir = args.workdir or Path(scratch)
        workdir.mkdir(parents=True, exist_ok=True)
        results = run(mutants, args.workers, workdir)
    ok, summary = verdict(results, load_equivalent())
    if args.report:
        args.report.write_text(json.dumps([asdict(r) for r in results], indent=1))
    print(summary)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
