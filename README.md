# InferRoute

**An intelligence-aware LLM routing gateway — one OpenAI-compatible API in front of OpenAI, Anthropic, Groq, and vLLM, with dynamic routing, two-tier caching, circuit breakers, and per-tenant rate limiting.**

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688.svg)
![Redis](https://img.shields.io/badge/Redis-stack-red.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

[Live Architecture Walkthrough →](https://uiagent-sigma.vercel.app/architecture) · [AgentMesh (sister project)](https://github.com/Raushan0303/agent-mesh)

> **Status:** the gateway is built and tested; v1.1 (replica load balancing and prefix-aware routing across vLLM replicas) is in progress. `"auto"` sends each prompt to a cheap, standard or premium model by its complexity; any other model name is served exactly as named. Tenants have their own `ir_` keys, rate limits, token quotas and USD budgets, checked before a provider is called, and every response says what it cost (`cost_usd`, `null` when no price is known). It is built for agents to run through: a contract suite runs real [meshloop](#use-it-from-meshloop) agents against the real app. What was measured, and what is an estimate or out of date: [Measured results](#measured-results). To work on it: [CONTRIBUTING.md](CONTRIBUTING.md).

### Three design decisions worth knowing before reading the code

1. **InferRoute owns pricing; the caller owns its run's budget.** A price table (`app/routing/pricing.py`) holds each model's USD rates per 1M tokens for input, output, cache reads and cache writes (they differ: GPT-4o charges 4x more for output than input). InferRoute computes `cost_usd` per call from the provider's real token counts, at the rates of the model that actually answered, and returns it in the response, or `null` when it has no price (never a guess). Callers (like AgentMesh and its meshloop agents) never keep a pricing table that goes stale when a provider changes rates. A tenant's own USD cap is enforced by InferRoute too ([Budgets](#budgets-402)).
2. **The router is application-agnostic by rule.** If a piece of code needs to know what an "agent" or a "workflow" is, it doesn't belong in InferRoute — it would work identically for a Temporal-orchestrated agent, a raw `curl` script, or a Jupyter notebook. This is what keeps the gateway reusable across projects.
3. **LLM-level tracing is a pluggable backend, not a Jaeger side-effect.** Distributed tracing (OpenTelemetry → Jaeger) shows the request path across services; Langfuse shows the LLM call itself — tokens, cost, routing decision, and the prompt and completion for tenants the deployer opts in (`TRACE_CONTENT_TENANTS`) — as a first-class `TracingBackend`, so another tool can take its place without touching call sites.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture Overview](#architecture-overview)
- [Folder Structure](#folder-structure)
- [How It Connects to AgentMesh](#how-it-connects-to-agentmesh)
- [Key Engineering Decisions](#key-engineering-decisions)
- [API Reference](#api-reference)
- [Use it from meshloop](#use-it-from-meshloop)
- [Test Results](#test-results)
- [Glossary](#glossary)
- [Tech Stack](#tech-stack)

---

## Quick Start

### Prerequisites

- Docker (for Redis + Postgres + Prometheus + Grafana)
- Python 3.11+
- `make venv` (creates `.venv` with the locked versions, `requirements-dev.lock` and `requirements-lint.lock`), or for a deployment `pip install --require-hashes -r requirements.lock`

### Two secrets first

auth_mode "keys" (the default) refuses to start with the development tenant secret, and without an admin token no key can be issued (the admin surfaces are off). Put both in `.env` or the environment:

```bash
# Derives every tenant's opaque ID. Set it BEFORE issuing keys and never change it:
# budgets, quotas and usage are keyed by the IDs it derives, so a new secret
# starts every tenant afresh (a capped tenant's spend so far stops counting).
export INFERROUTE_TENANT_ID_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
# Guards key management and the other admin surfaces. At least 32 characters.
export INFERROUTE_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
```

### Passwords for the development stores

`docker-compose.yml` is for one machine: it publishes Redis, Postgres, Prometheus and Grafana on 127.0.0.1 only, and takes their passwords from the environment, with no default. Every compose command reads the whole file, so `docker compose up`, `down` and `stop` (and `make infra`, `make stop`, `make clean`) all stop, naming the variable, until each is set; a stack started from the earlier file cannot be stopped with this one until then. Put them in `.env` (compose reads it too) or the environment, and point the gateway at the stores with the same passwords:

```bash
export REDIS_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export POSTGRES_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export GRAFANA_ADMIN_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export INFERROUTE_REDIS_URL="redis://:${REDIS_PASSWORD}@localhost:6379/0"
export INFERROUTE_POSTGRES_DSN="postgresql://postgres:${POSTGRES_PASSWORD}@localhost:5432/inferroute"
```

Postgres and Grafana read their password when their data is first created: a `postgres_data` volume made by an earlier compose file keeps the password `postgres` until you change it (`ALTER USER postgres PASSWORD '...'`) or drop the volume (`make clean`, which deletes its data). This file is not a production deployment.

### One-command setup (using Makefile)

```bash
# Terminal 1: infrastructure
make infra

# Terminal 2: gateway (python server.py, the development server: checks the settings, binds INFERROUTE_GATEWAY_HOST,
# 127.0.0.1 by default, and reloads on every file change)
make gateway
```

### Manual setup

```bash
# Terminal 1: infrastructure
docker compose up -d

# Terminal 2: gateway
source .venv/bin/activate
python server.py
```

### Production: the entrypoint and the image

`server.py` is for development only: it reloads on every file change and, on shutdown, waits for open requests with no time limit. Production runs `python -m app.serve` (`make serve`), which is the `Dockerfile`'s command:

- one uvicorn process with no reloader. Scale by running more containers: metrics, circuit breakers and caches live in one process, so `WEB_CONCURRENCY` other than 1 is refused at start;
- on SIGTERM, `/v1/health/live`, `/v1/health/ready` and `/v1/health` answer 503 `{"status": "shutting_down"}` at once while requests are still served for `INFERROUTE_SHUTDOWN_DRAIN_S` (5 s), so a load balancer moves away; then the listener closes and requests in flight get `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S` (30 s) to finish; then the gateway ends those still running, each with a reply that says whether it was billed (`gateway_stopping`, `gateway_stopped_maybe_billed` in the [error table](#errors); up to 5 s); then streams whose clients left get `INFERROUTE_FINISHING_STREAMS_GRACE_S` (10 s) to end. So a deploy ends a call that would run over about 35 s more, while one may run 300 s: [OPERATIONS.md](OPERATIONS.md#deploy-and-sizing) says what to set when that is too short. Give the container a stop grace period longer than all of it together, with room for the last steps (`docker run --stop-timeout 75`, compose `stop_grace_period: 75s`, Kubernetes `terminationGracePeriodSeconds: 75`): Docker's default of 10 s ends the drain with SIGKILL.

```bash
docker build -t inferroute .
docker run --stop-timeout 75 -p 8070:8070 --env-file <your settings> -v inferroute-data:/var/lib/inferroute inferroute
```

The image is `python:3.14.6-slim-trixie` (pass `--build-arg PYTHON_IMAGE=...@sha256:...` to pin its digest too). It installs `requirements.lock` alone with `--require-hashes` and wheels only (no test or lint tools), copies in `app/` and nothing else (`.dockerignore` keeps `.env`, key stores and virtualenvs out of the build), runs as user 10001, binds `0.0.0.0:8070` (so auth_mode `open` refuses to start in it), keeps its keys in Postgres (`INFERROUTE_KEY_STORE=postgres`: the JSON key store is refused off loopback), and keeps the usage outbox in `/var/lib/inferroute`, which that user owns: mount a volume there that user 10001 can write (a new named volume is; a bind mount or a cluster volume needs `chown` or `fsGroup: 10001`), or it does not start. Its `HEALTHCHECK` runs `python -m app.serve --health`, which asks `/v1/health/live`. `--build-arg BUILD_COMMIT=$(git rev-parse HEAD)` names the commit on `inferroute_build_info` and the traces. `make smoke-image` builds the image and proves it starts, answers a call and drains (CI's `image` job), and `ops/deploy/compose.yml` runs it on one host with its stores, a nightly backup and the alerts (`make smoke-deploy` starts all of that and proves it, nightly in CI). Deploying, sizing, upgrades, backups, alerts and what to do when something breaks: [OPERATIONS.md](OPERATIONS.md). The settings it needs are those of keys mode (`INFERROUTE_TENANT_ID_SECRET`, `INFERROUTE_ADMIN_TOKEN`, the stores and provider keys), passed in the environment.

### Send a request

```bash
# Health (no key needed: the status only; the admin token also gets each check, providers, MCP and migration details).
# /v1/health/live: the process answers. /v1/health/ready and /v1/health: 503 while Postgres, the ledger Redis
# or the key store is down, or once shutdown has begun.
curl http://localhost:8070/v1/health/ready

# Every other call needs an API key (auth_mode "keys" is the default).
# The CLI asks for the admin token, which must match INFERROUTE_ADMIN_TOKEN
# in the gateway's settings, and prints the new key once.
python -m app.admin keys create --tenant me --name "local dev"
export INFERROUTE_API_KEY=ir_...

# Chat completion (OpenAI-compatible)
curl -X POST http://localhost:8070/v1/chat/completions \
  -H "Authorization: Bearer $INFERROUTE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "model": "auto"
  }'
```

For a quick local try without keys, start the gateway with `INFERROUTE_AUTH_MODE=open`: any bearer string is then accepted (it names the tenant), from this machine only. A request is refused (403 `open_mode_loopback_only`) when it reached a non-loopback interface, came from another address, carries proxy headers (`X-Forwarded-For`, `Forwarded`, ...: a tunnel or reverse proxy), names a host outside `INFERROUTE_OPEN_MODE_ALLOWED_HOSTS` (a DNS-rebinding page), or comes from a web page whose `Origin` `INFERROUTE_CORS_ALLOW_ORIGINS` does not list.

### Run tests

```bash
# Full suite (the tests that need Redis or a throwaway Postgres, named by INFERROUTE_TEST_*, skip without them;
# tests/contract runs the meshloop commit CI pins: `make meshloop` installs it, and an older one stops the suite
# with one message)
make test
# or: .venv/bin/python -m pytest tests/ -v
# With the services (TEST_ENV names an env file that sets the INFERROUTE_TEST_* variables), a missing one fails:
make test-services TEST_ENV=path/to/test-services.env
# Everything CI runs (the lock check, actionlint, ruff, mypy, then the suite with every service and meshloop):
make ci TEST_ENV=path/to/test-services.env
# Every row of the error and outage tables below, each thing broken on purpose (tests/chaos; in make test too):
make test-chaos TEST_ENV=path/to/test-services.env
# What CI runs each night (.github/workflows/nightly.yml): two gateway processes on one Redis and one Postgres,
# the previous commit against today's schema, the load tests, and mutation testing on the money, tenancy, cache,
# streaming, failover and adapter code and on the request path (90% killed):
make test-nightly TEST_ENV=path/to/test-services.env
# The load tests alone: full pools, 400 calls in flight, a disk that stops, CPU per call against benchmarks/results/cpu_per_call.json
make test-load TEST_ENV=path/to/test-services.env
make mutate TEST_ENV=path/to/test-services.env
# Credentials in the tracked files or the history, and known holes in the lock files (pipx and the network):
make secret-scan
make audit
# After a change to the wire made on purpose: record the golden replies meshloop's tests replay again
make golden

# By category
make test-routing     # routing tests
make test-cache       # cache tests
make test-resilience  # circuit breaker + failover tests
make test-ratelimit   # rate limiting tests
make test-rag         # RAG tests
make test-mcp         # MCP gateway tests
```

### View in Grafana / Prometheus

Open http://localhost:3000 (Grafana), where the InferRoute dashboard (`ops/grafana/dashboards/inferroute.json`) is provisioned with its data source, or http://localhost:9090 (Prometheus), which loads the alert rules in `ops/prometheus/alerts.yml` and sends them to Alertmanager (http://localhost:9093; its receiver is a placeholder to fill in, see [OPERATIONS.md](OPERATIONS.md#alerts)).

`/metrics` carries every tenant's spend, so the Prometheus container scrapes it with a bearer token (a container is not a local caller, so open mode needs it too). Give the gateway one and the scrape the same value:

```bash
export INFERROUTE_METRICS_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
mkdir -p .inferroute/prometheus
printf %s "$INFERROUTE_METRICS_TOKEN" > .inferroute/prometheus/metrics_token   # gitignored; read on every scrape
```

---

## Architecture Overview

```
Client (AgentMesh / curl / any app)
    │
    ▼
FastAPI Gateway ─────────────────── app/gateway/routes.py
    │ POST /v1/chat/completions
    │ Middleware (outermost first): request id → CORS → trace context
    │   → metrics → auth (ir_ key → tenant) → rate_limit → tracing
    │ Then: validate (400) → model allowlist (403) → token quota (429)
    │   → USD budget hold (402), all before any provider is called
    │
    ▼
Cache Pipeline ──────────────────── app/cache/pipeline.py
    ├── Exact-match cache (Redis string)     → <1ms for identical queries
    ├── Semantic cache (Redis + embeddings)  → off unless the tenant's plan opts in
    └── Request coalescer                    → dedup concurrent identical calls
    │
    │ [cache miss → continue]
    ▼
Complexity Classifier ───────────── app/routing/complexity_classifier.py
    ├── Heuristic (regex + rules)            → instant, no LLM call
    └── LLM fallback (cached in Redis)       → for ambiguous prompts
    │
    ▼
Routing Service ─────────────────── app/routing/routing_service.py
    ├── A named model is pinned (app/routing/model_pinning.py):
    │     only providers serving exactly that model, else 404
    │
    ├── "auto", Mode 1: Config-based (a tenant routing config, X-Config-Id)
    │     Only the config's targets, each asked for its own model
    │     DynamicRouter weighted score: 0.35 latency + 0.25 load
    │       + 0.20 cost + 0.20 weight; then the fallback targets
    │     Returns ordered list, best target first; the healthy ones, if there are any
    │
    └── "auto", Mode 2: Strategy-based (the default)
          IntelligenceAware: complexity tier → provider, failover
          by the tier order, then by price
          (strategies.py also has round-robin, least-connections,
           weighted, latency- and cost-aware)
    │
    ▼
Failover Chain ──────────────────── app/resilience/failover.py
    ├── For each provider in ordered list:
    │     Check the circuit breaker of this model at this provider, and
    │       the tenant's own one for its failures there (skip if OPEN)
    │     Skip it while its Retry-After has not passed
    │     Take the tenant's share of the provider account's rate limit
    │     Acquire an attempt slot
    │     Call provider adapter
    │     If success → return
    │     If the request itself was refused (400/404/413/422):
    │       pinned model → that error, no failover (the same model
    │       elsewhere would refuse it too); "auto" → next provider
    │       (another model may take it), the error if all refuse
    │     If failure → next provider (a reply that cannot be used, or
    │       an account out of credit, does not trip the breaker; nor does
    │       a full connection pool, which sent nothing)
    │
    └── All providers failed → 502 (all rate-limited → 429 with
        Retry-After; all overloaded, or overloaded and rate-limited →
        503 with Retry-After; every breaker open, or none answers its health check → 503)
    │
    ▼
Provider Adapters ───────────────── app/adapters/
    ├── OpenAI adapter     (GPT-4o, GPT-4o-mini, etc.; also Groq)
    ├── Anthropic adapter  (official SDK: Claude Sonnet 5.5, Haiku 5.5,
    │                       Opus 5.5, ...; prompt caching on by default)
    └── vLLM adapter       (self-hosted, OpenAI-compatible)
    │
    ▼
Response ────────────────────────── app/gateway/openai_format.py
    Returns: OpenAI chat.completion + usage (cache tokens included)
      + cost_usd + x_routing (the model that answered, cache status, ...)
    Settles the budget hold at the true cost; counts the token quota
    Caches result in exact + semantic cache
    Records trace (OpenTelemetry + Langfuse)
    Records usage in Postgres (usage_log table, with metadata)
```

<details>
<summary><b>Architecture diagram (Mermaid — rendered on GitHub)</b></summary>

```mermaid
graph TB
    Client["Client<br/>POST /v1/chat/completions"]

    subgraph Gateway["FastAPI Gateway :8070"]
        MW["Middleware<br/>request id → CORS → trace → metrics → auth → rate_limit → tracing"]
        Routes["routes.py"]
    end

    subgraph Cache["Cache Pipeline"]
        Exact["Exact Cache<br/>Redis string<br/>&lt;1ms"]
        Semantic["Semantic Cache<br/>Redis + embeddings<br/>plan opt-in"]
        Coalesce["Request Coalescer<br/>dedup concurrent"]
    end

    subgraph Classifier["Complexity Classifier"]
        Heuristic["Heuristic<br/>regex + rules<br/>instant"]
        LLMClass["LLM Fallback<br/>cached in Redis"]
    end

    subgraph Router["Routing Service"]
        Dynamic["DynamicRouter<br/>weighted score: latency, load, cost, weight"]
        Strategy["Strategy Fallback<br/>round-robin / weighted"]
    end

    subgraph Failover["Failover Chain"]
        CB["Circuit Breakers<br/>per model and provider"]
        RB["Retry Budget<br/>bounded concurrency"]
    end

    subgraph Adapters["Provider Adapters"]
        OpenAI["OpenAI<br/>GPT-4o, mini"]
        Anthropic["Anthropic<br/>Claude, official SDK"]
        VLLM["vLLM<br/>self-hosted"]
    end

    subgraph Obs["Observability"]
        OTel["OpenTelemetry<br/>→ Jaeger"]
        Langfuse["Langfuse<br/>LLM traces"]
        Prom["Prometheus<br/>→ Grafana"]
    end

    subgraph Store["Storage"]
        RedisDB[("Redis<br/>cache + rate limit")]
        PG[("Postgres<br/>usage_log + RAG")]
    end

    Client --> MW --> Routes
    Routes --> Exact
    Exact -->|"miss"| Semantic
    Semantic -->|"miss"| Coalesce
    Coalesce -->|"miss"| Classifier
    Heuristic -->|"ambiguous"| LLMClass
    Classifier --> Router
    Dynamic --> Failover
    Strategy --> Failover
    CB --> OpenAI
    CB --> Anthropic
    CB --> VLLM
    Routes --> OTel
    Routes --> Langfuse
    Routes --> Prom
    Exact --> RedisDB
    Semantic --> RedisDB
    LLMClass --> RedisDB
```

</details>

### The seven layers

| Layer | What it is | Owner | Key files |
|---|---|---|---|
| **Gateway** | FastAPI HTTP API, OpenAI-compatible | Platform | `app/gateway/` |
| **Auth & budgets** | `ir_` API keys, tenants and their plans, USD budgets | Platform | `app/auth/`, `app/budget/`, `app/admin/` |
| **Cache** | Exact + semantic + coalescing | Platform | `app/cache/` |
| **Routing** | Model pinning, complexity classification, dynamic scoring, pricing | Platform | `app/routing/` |
| **Resilience** | Circuit breakers, failover, retry budget | Platform | `app/resilience/` |
| **Rate Limiting** | Token bucket + token quotas | Platform | `app/ratelimit/` |
| **Observability** | OTel + Langfuse + Prometheus | Platform | `app/observability/` |

---

## Folder Structure

```
infer-route/
├── app/
│   ├── main.py                          # FastAPI app + lifespan (wires all components)
│   ├── serve.py                         # The production entrypoint: python -m app.serve (the image's CMD)
│   │
│   ├── gateway/                         # ── HTTP Gateway ──
│   │   ├── routes.py                    #   POST /v1/chat/completions, /v1/rag/*, /v1/mcp/*, /v1/health/*
│   │   ├── readiness.py                 #   What /v1/health/ready asks: Postgres, the ledger Redis, the key store
│   │   ├── models.py                    #   The request (OpenAI's shape, strict) and what adapters return
│   │   ├── openai_format.py             #   The response body: usage, cost_usd, x_routing
│   │   ├── streaming.py                 #   "stream": true as OpenAI SSE chunks
│   │   ├── errors.py                    #   OpenAI-shaped errors with statuses a client can act on
│   │   ├── catalog.py                   #   GET /v1/models
│   │   ├── usage.py                     #   GET /v1/usage
│   │   ├── admin.py                     #   /v1/admin/*: keys and tenant plans
│   │   ├── access.py                    #   Who may read or change what (tenant, admin)
│   │   ├── attribution.py               #   Call metadata and X-Request-Id
│   │   ├── tenancy.py                   #   Opaque HMAC tenant IDs
│   │   └── middleware.py                #   request id, trace context, auth, rate_limit, tracing, metrics
│   │
│   ├── auth/                            # ── API keys ──
│   │   ├── authenticator.py             #   Authorization header → tenant and its limits ("keys" / "open")
│   │   ├── keys.py                      #   ir_ keys, key records, limits
│   │   ├── registry.py                  #   Issue, look up, revoke; tenant plans
│   │   └── store.py                     #   JSON file or Postgres key store
│   │
│   ├── budget/                          # ── USD budgets ──
│   │   ├── estimate.py                  #   Upper bound of what a call can cost
│   │   ├── hold.py                      #   Reserve before the call, settle at the true cost after
│   │   ├── ledger.py                    #   Spend per tenant/key and period in Redis (atomic Lua)
│   │   ├── late_closes.py               #   Closes the holds Redis did not answer for, once it answers
│   │   ├── rebuild.py                   #   usage_log, the record a lost counter is rebuilt from
│   │   └── reset.py                     #   An operator sets the counters to usage_log plus running calls
│   │
│   ├── admin/cli.py                     # python -m app.admin: keys, tenant plans and ledger resets from a shell
│   │
│   ├── routing/                         # ── Routing Engine ──
│   │   ├── routing_service.py           #   Main entry: pinned model, config-based or strategy-based routing
│   │   ├── model_pinning.py             #   "auto" vs a named model vs "provider/model"
│   │   ├── model_catalog.py             #   Context windows and capabilities behind /v1/models
│   │   ├── pricing.py                   #   USD per 1M tokens per model: input, output, cache read/write
│   │   ├── dynamic_router.py            #   Weighted score for tenant routing configs
│   │   ├── complexity_classifier.py     #   Heuristic-first, LLM-fallback complexity classification
│   │   ├── strategies.py                #   IntelligenceAware (default), round-robin, weighted, ...
│   │   ├── provider_registry.py         #   Provider registration + health tracking
│   │   ├── config_registry.py           #   Per-tenant routing configs (Portkey-style)
│   │   ├── health_checker.py            #   Background health polling
│   │   ├── replicas.py                  #   vLLM replica routing (prefix-aware, bounded load)
│   │   └── cost.py                      #   Per-call cost from list prices (benchmarks use it)
│   │
│   ├── cache/                           # ── Two-Tier Cache ──
│   │   ├── pipeline.py                  #   Cache pipeline: exact → semantic → coalesce
│   │   ├── exact_cache.py               #   Exact-match cache (Redis string, O(1))
│   │   ├── semantic_cache.py            #   Semantic cache (embedding cosine similarity; plan opt-in)
│   │   ├── coalescer.py                 #   Request coalescer (dedup concurrent identical calls)
│   │   ├── policy.py                    #   Cache-Control: no-store / no-cache per request
│   │   └── embedding.py                 #   Embedding service for semantic cache
│   │
│   ├── resilience/                      # ── Fault Tolerance ──
│   │   ├── circuit_breaker.py           #   Circuit breaker (CLOSED → OPEN → HALF_OPEN), per model (breakers.py)
│   │   ├── failover.py                  #   FailoverChain — tries providers in order, skips OPEN breakers
│   │   ├── retry_after.py               #   Skips a model at a provider account until its Retry-After has passed
│   │   └── retry_budget.py              #   Attempts in flight, a backstop under the in-flight caps (in_flight.py)
│   │
│   ├── ratelimit/                       # ── Rate Limiting ──
│   │   ├── token_bucket.py              #   Redis Lua token bucket (atomic, per-tenant and per-key)
│   │   ├── quota.py                     #   Per-tenant token quota enforcement
│   │   └── fair_queue.py                #   Weighted fair queue (not wired into the request path)
│   │
│   ├── adapters/                        # ── Provider Adapters ──
│   │   ├── base.py                      #   Base adapter interface
│   │   ├── openai.py                    #   OpenAI adapter (also Groq)
│   │   ├── anthropic.py                 #   Anthropic adapter (official anthropic SDK)
│   │   ├── vllm.py                      #   vLLM adapter (self-hosted, OpenAI-compatible)
│   │   ├── errors.py                    #   ProviderError: whose fault a failure was
│   │   ├── split_pool.py                #   One provider's connections in small pools
│   │   └── stream_events.py             #   Provider-neutral stream events
│   │
│   ├── rag/                             # ── RAG (shared with AgentMesh) ──
│   │   ├── rag_service.py               #   Query + upsert + cache
│   │   ├── retriever.py                 #   Hybrid retriever (BM25 + dense + RRF)
│   │   ├── store.py                     #   pgvector vector store
│   │   └── embeddings.py                #   Embedding service
│   │
│   ├── mcp/                             # ── MCP Tool Gateway ──
│   │   ├── gateway.py                   #   Invoke external MCP tools with circuit breakers
│   │   ├── connection.py                #   One connection to a tool server, its answer's size limited
│   │   └── registry.py                  #   Tool registration + discovery
│   │
│   ├── experiments/                     # ── A/B Testing ──
│   │   ├── ab_router.py                 #   Hash-based A/B routing
│   │   ├── shadow_traffic.py            #   Shadow traffic (call challenger without affecting user)
│   │   └── drift_detector.py            #   Async drift detection between champion and challenger
│   │
│   ├── evals/                           # ── Evaluation ──
│   │   ├── feedback.py                  #   Thumbs up/down storage + stats
│   │   └── side_by_side.py              #   Side-by-side comparison of two providers
│   │
│   ├── observability/                   # ── Observability ──
│   │   ├── tracing.py                   #   W3C traceparent propagation + TracingContext
│   │   ├── trace_context.py             #   The trace every request joins (X-Trace-Id)
│   │   ├── tracing_backend.py           #   Pluggable LLM backend (Langfuse)
│   │   ├── usage_metrics.py             #   Billed tokens and cost as Prometheus counters
│   │   └── metrics.py                   #   Prometheus metrics (request_total, duration, cache hits)
│   │
│   └── core/                            # ── Shared Config ──
│       ├── config.py                    #   Settings via pydantic-settings (INFERROUTE_ prefix)
│       ├── constants.py                 #   Redis key prefixes, circuit breaker states
│       ├── tenant_storage.py            #   What a tenant has stored in Postgres, and its limit
│       └── database.py                  #   asyncpg pool + usage_log persistence
│
├── tests/                               # Tests, by module
│   ├── gateway/                         #   routes, wire contract, streaming, errors, usage, admin
│   ├── adapters/                        #   OpenAI and Anthropic translation, streaming, errors
│   ├── routing/                         #   pinning, pricing, catalog, strategies, replicas, health
│   ├── auth/                            #   keys, JSON and Postgres stores, authenticator, throttle, CLI
│   ├── cache/                           #   exact, semantic, coalescer, pipeline, agent safety
│   ├── budget/                          #   estimate, ledger, hold
│   ├── evals/                           #   feedback, side-by-side, routing quality
│   ├── observability/                   #   tracing, W3C propagation, Langfuse, the no-network guard
│   ├── contract/                        #   real meshloop agents through the real app
│   ├── ratelimit/                       #   token bucket, quotas checked before the call, fair queue module
│   ├── resilience/                      #   circuit breaker, failover, retry budget
│   ├── experiments/                     #   A/B router, shadow, drift
│   ├── mcp/                             #   gateway, registry
│   ├── rag/                             #   store, retriever, service
│   ├── core/                            #   database backoff, migration, schema
│   └── test_lifespan.py                 #   app/main.py wiring with provider keys, shutdown
│
├── Dockerfile                           # The production image (python -m app.serve, non-root, hashed lock)
├── docker-compose.yml                   # Redis + Postgres + Prometheus + Alertmanager + Grafana (development)
├── OPERATIONS.md                        # Deploy, sizing, upgrade, rollback, backups, failure modes, alerts, rotation
├── ops/                                 # Alert rules and their tests, Alertmanager, the Grafana dashboard, backups, a one-host deployment, the image's smoke test
├── server.py                            # The development server (reloads on file changes)
├── Makefile                             # make infra, make gateway, make test, etc.
└── requirements.txt
```

---

## How It Connects to AgentMesh

InferRoute is the inference layer underneath [AgentMesh](https://github.com/Raushan0303/agent-mesh). They are two repos that form one platform:

```
AgentMesh (agent orchestration)
    │
    │  calls LLM via InferRoute's OpenAI-compatible API
    │  POST http://localhost:8070/v1/chat/completions
    │
    ▼
InferRoute (inference serving)
    │  routes to cheapest capable provider
    │  caches repeated queries
    │  enforces rate limits + circuit breakers
    │  returns cost_usd per call
    │
    ▼
OpenAI / Anthropic / vLLM
```

**What they share:**
- **pgvector RAG backend** — both repos talk to the same Postgres + pgvector instance for vector search
- **Redis** — InferRoute uses it for caching + rate limiting; AgentMesh uses it for semantic cache + Pub/Sub
- **MCP tool layer** — both repos can invoke the same registered MCP tools

**What they don't share:**
- AgentMesh owns agent logic (LangGraph, Temporal, tool registry, evals)
- InferRoute owns inference logic (routing, caching, rate limiting, failover)

**Why they're separate:**
AgentMesh optimizes for **correctness** (did the agent do the right thing?). InferRoute optimizes for **efficiency** (did we serve the request cheaply and fast?). Mixing them would mean mixing two different optimization targets in the same codebase. See [the origin story blog post](https://github.com/Raushan0303/agent-mesh/blob/main/blog/00-why-i-built-this.md) for the full reasoning.

For the agent SDK's side of the connection (meshloop, in the AgentMesh repo), see [Use it from meshloop](#use-it-from-meshloop).

---

## Key Engineering Decisions

### 1. Why heuristic-first complexity classification?

The complexity classifier has two tiers:

1. **Heuristic** (regex + rules) — instant, no LLM call. Catches obvious cases: greetings, basic math, yes/no questions → "simple". Code generation, system design → "complex". Everything else → "medium", which goes to the tier `INFERROUTE_ROUTING_MEDIUM_TIER` names (`cheap` by default: the eval found the cheap model as good on GSM8K and MMLU), then up towards premium.
2. **LLM fallback** (cached in Redis for 1 hour) — for ambiguous prompts the heuristic can't classify confidently. The LLM classifier returns `{"complexity": "simple|medium|complex", "confidence": 0.0-1.0}`. If confidence < 0.7, we fall back to "medium".

**Why not just use the LLM classifier for everything?** Because it costs money and adds latency. The heuristic settles the obvious prompts; the LLM classifier fires only for the ones it can't handle (the share has not been measured on real traffic). And those LLM classifications are cached — the same prompt never gets classified twice.

**Measured (estimate, not billed spend):** `python -m benchmarks.routing_cost` runs 60 labeled prompts through the real classifier and strategy and prices them at list prices: routed = 66.8% cheaper than all-GPT-4o, but 5.5× the cost of all-gpt-4o-mini. Input tokens ≈ chars/4, output length assumed per class, answer quality not measured; the heuristic classifier sent 12 of 20 complex prompts to the medium tier. Prices are per 1M tokens, priced by the model that served the call (`app/routing/pricing.py`).

### 2. Why two cache tiers (exact + semantic)?

| Cache | What it catches | Latency | Hit rate |
|---|---|---|---|
| **Exact-match** | Identical requests | <1 ms for the lookup, 2.6 ms (p50) through the whole gateway | not measured |
| **Semantic** (off by default) | A last question that means the same (cosine similarity ≥ 0.95), everything before it identical | a scan of at most 200 entries, + embedding call; to be measured again | not measured |

The exact cache is a simple Redis string lookup — O(1), sub-millisecond. It catches the case where two users ask the exact same question.

The semantic cache compares meaning: "What's the weather?" can be answered with the reply to "What's the weather like?". Similar is a guess, so it is off, and a tenant has it only when its plan opts in. Only the last user turn is embedded. The rest must match exactly: the messages before it and their roles, the settings that change an answer, the namespace, the RAG documents and the embedding model. A question longer than 2,000 characters skips it. A partition keeps its newest 200 answers. How often a real embedding model puts two different questions above 0.95 (two that differ in one number, say) has not been measured: that is the risk a plan accepts by opting in.

**A repeated request gets the stored reply at any temperature.** A request identical to an earlier one of the same tenant is answered from the cache for `INFERROUTE_CACHE_TTL_SECONDS` (an hour, give or take 10%), at `temperature: 1` too. To get a new answer each time (samples, retries of a bad reply), send `Cache-Control: no-cache`, or `no-store` to also keep the reply out of the cache. A stream is never served from the cache.

**A tenant at its limit gets no cached replies either.** The token quota and the USD budget are held before the caches are looked at, at the most the call could cost, and given back when a cache answers. So a cached reply costs nothing, but a tenant whose limit has no room for the call is refused it (429 `quota_exceeded`, 402 `budget_exceeded`). That is on the strict side on purpose: whether a call is let in does not depend on what happens to be cached.

**New documents, new answers.** Each tenant and namespace has a version, replaced on every `/v1/rag/upsert` and `/v1/rag/delete`. It is in the keys of the RAG cache and of every chat with that `namespace`, so an answer made from the old documents is not served once the upsert, or the deletion, has replied. When Redis cannot be read, such a chat skips the caches. Old answers can still be served in two cases, until they expire (after about an hour, or 30 minutes for `/v1/rag/query`) or until the next upsert to that namespace: Redis could not be told of the upsert, so another instance may still use them; or the gateway was killed after storing the documents and before replying.

**Several instances, new documents.** The keyword index is each instance's own, filled at its start and by the upserts it takes. A document that another instance took is found by its meaning (dense search in Postgres) and not by its keywords until the restart, or until the tenant's documents are loaded again (below). So a new document that only its exact words would find, a part number say, can be missing from an answer, and that answer is shared through the cache. When instances cannot find the same documents at all (Postgres did not take a document, `persisted: false`, or there is no embedding service), each uses only its own cached answers for that namespace, until it finds the documents in Postgres. While an instance cannot reach Postgres it searches what it has in memory, by keywords only for the documents Postgres has, and neither that result nor the chat reply made from it is cached.

**Deleted documents.** `POST /v1/rag/delete` takes them out of Postgres, and out of the memory and caches of the instance that got the call. Another instance may still hold a deleted document in memory: before it answers with one it asks Postgres whether it is there, and leaves it out when not, so an answer can hold fewer than `top_k`. A document that instance took while Postgres was away (`persisted: false`) was never there. So a deletion also leaves its time for the namespace in Postgres, and such a document taken before that is forgotten, the namespace's others of that kind too: send documents answered with `persisted: false` again. An instance can still use a deleted document while it cannot reach Postgres. Without pgvector every instance has documents of its own, and a deletion reaches only the one that got the call.

**How much a tenant may store.** Its documents may take 1 GiB of Postgres (`INFERROUTE_RAG_STORAGE_MAX_BYTES_PER_TENANT`, or `rag_storage_bytes` on its plan): texts, metadata, vectors and index entries, as estimated, which is some 110,000 short documents with vectors of 1,536 numbers. A document sent again counts for the difference. An upsert that would pass the limit is a 403 `storage_full`, before its embeddings are paid for; deletions always go through, and so do upserts that make a document no larger (large metadata is judged by its size before Postgres packs it, so close to the limit one can be refused). A tenant may also write that much within an hour, replaced documents included, since Postgres keeps the room of a replaced row for a while: past it, a 429 `storage_write_limit` with `Retry-After`. An upsert that fails part way counts for what it had already sent to Postgres, which keeps the room of those rows as well. `/v1/usage` shows what it holds.

**How much memory the documents take.** Each instance keeps the text and the keyword index of the newest documents: up to 2,000 and 64 MiB a tenant, and 128 MiB for all tenants together (`INFERROUTE_RAG_MEMORY_MAX_BYTES`). Vectors stay in Postgres. When the 128 MiB are full, the oldest documents of the tenants that used theirs longest ago leave. Such a tenant is answered as before: its next search loads its documents back from Postgres, which takes a moment longer (up to about a second for 2,000 long ones). When more tenants search at the same time than fit, each search may load again, and still finds all of them: raise the setting, with the container's memory. A document that is in memory only (`persisted: false`) leaves last, and is then gone; so is every one of them at a restart.

**Request coalescing:** If two users ask the same question at the same time (cache miss for both), only one upstream call is made. The second request awaits the first's result via `asyncio.Future`. This cuts duplicate concurrent calls to one per instance: instances do not share the calls they have under way.

**Scope and opt-out:** every cache entry is keyed by tenant, so one tenant never gets another's answer. An answer is also reused only under the routing config (`X-Config-Id`) it was made under, as that config is now, and only within one A/B variant's provider. Requests with tools, tool turns, a JSON schema or images skip the semantic cache (similar text is not a similar request there) and use only the exact one. A cached reply costs nothing and says so: `cost_usd` is `0.0` and `x_routing.cache_status` is `"exact"`, `"semantic"` or `"coalesced"`. A request sent with `Cache-Control: no-store` neither reads, shares nor writes the cache; `no-cache` gets a fresh answer that may then be cached.

### 3. Why dynamic scoring instead of static round-robin?

Round-robin treats all providers as equal. They're not. A provider that's currently slow (high latency) or overloaded (high in-flight count) should get fewer requests. A provider that's cheap should get more (for simple queries).

The `DynamicRouter` scores each provider a tenant's routing config lists (the request names the config with `X-Config-Id`; `app/routing/dynamic_router.py`), each signal normalized to 0..1:

```
score = 0.35 × latency_score + 0.25 × load_score + 0.20 × cost_score + 0.20 × weight_score
```

- **Latency** — EWMA of recent response times against the config's latency budget (else 2 s). Fast providers score higher.
- **Load** — current in-flight request count, against 50. Unloaded providers score higher.
- **Cost** — price per 1M tokens, against the config's cost ceiling. Cheap providers score higher.
- **Weight** — manual override for business preferences (e.g., "prefer OpenAI 2x over Anthropic").

The providers are ordered by score, then the config's fallback targets in their order (health-checked like the rest), and the failover chain sends at most the config's `retry_attempts` calls, in that order. If the top provider's circuit breaker is OPEN, it's skipped (without using up an attempt) and the next provider is tried. Each target is asked for the model it names. A config never sends the request anywhere it does not list: with none of its targets healthy, those whose models list answered with an error are asked all the same, and when none did, or all their breakers are open, the answer is a 503 `no_provider_available`; with none of its targets on this gateway (no targets, or only providers or models it does not have) a 422 `routing_config_unusable`; no shadow copy is sent; and a pinned model goes only to the listed providers that serve it (404 `model_not_found` when none does). A config the tenant does not have is a 404 `routing_config_not_found`; one that cannot be read (Postgres down) is a 503 `routing_config_unavailable`, never default routing. Each process keeps a copy for at most 5 minutes, read only while Redis cannot answer. Without a routing config, `"auto"` requests go through the IntelligenceAware strategy (complexity tier → provider, failing over by tier and then price), and a named model is served only by the providers that serve that exact model.

### 4. Why per-provider circuit breakers?

Without circuit breakers, if OpenAI goes down, every request to OpenAI times out (30s each), then fails over to Anthropic. With 100 concurrent requests, that's 100 × 30s = 50 minutes of wasted time waiting for timeouts.

With circuit breakers, after 5 consecutive failures, or half of at least 10 calls in the last minute, OpenAI's breaker goes OPEN (with calls of at least two tenants among them: below). All subsequent requests skip OpenAI instantly (no timeout wait) and go straight to Anthropic. The breaker goes HALF_OPEN after the cooldown (15 seconds by default, `INFERROUTE_CIRCUIT_BREAKER_COOLDOWN_SECONDS`) — up to 3 test requests are out at once (`INFERROUTE_CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS`), at most 2 of them one tenant's. The first to succeed closes the breaker. One that fails gives its place to the next call, and its tenant waits a cooldown (15 seconds) before it may test again; only when tests of two tenants have failed does the breaker open again, for twice as long (up to 5 minutes). One that the provider refuses (a 400, 404, 413, 422 or 429) is no verdict: it shows that the front door works, not that the model answers. Its place is free again at once, and its tenant leaves the last place to the others for 15 seconds. With nothing but refused calls the breaker stays half-open and lets them through, and the first call the model answers closes it. So a tenant whose own calls fail cannot keep a provider that works shut for the others. The cost: every other call is refused (503, `Retry-After: 1`) until one of the 3 is done, so when all are long plain calls, everybody waits for the shortest of them (a stream that says something is waited for a few seconds only: below); and a provider that still hangs gets 3 more calls it may bill, not 1.

The breaker is per deployment: one model at one provider, so Opus overloaded does not refuse Sonnet. Every failure, a timeout included, counts in two places:

- **The tenant's own breaker** for that deployment. Its own calls alone open it, and it refuses that tenant only.
- **The shared breaker.** One tenant can never open it: the failures in a row must come from at least two tenants, no tenant counts for more than 3 of the 5, and by rate everyone but the worst tenant must have made at least 5 of the calls and fail at the rate too. So one tenant's prompts that make a server answer 500, or run past the read timeout, do not close the provider to the others, and a provider that takes calls and never answers is closed to everyone once a second tenant's calls have run into its read timeout. A call that its own deadline cuts off sooner (`X-Request-Timeout`, or `INFERROUTE_REQUEST_DEADLINE_S` with a longer read timeout) counts on neither: until then a hung server and a model that thinks for minutes look the same. (A server that hangs altogether fails its health probes too, and leaves routing after three in a row.) Startup warns about a read timeout that is not below the request deadline. (With one above half of it, a plain call that only gets signs of life, below, meets the deadline first.)

A stream is one call, and counts by how it ends: whole, or broken off (the connection dropped, an error event, a timeout). One whose client left, or that the gateway's own limits ended, counts for what it had shown by then: as gone well when it had run for longer than the ones that broke, and as nothing when it was younger. So an autocomplete whose users leave most replies does not shut a provider that breaks off a few. Most broken streams end sooner than whole ones, so a stream that still runs counts as gone well once it has run for longer than the ones that broke; a provider whose replies take minutes, a few of which break off early, stays open. A break counts when it comes: a provider that breaks its streams off after two minutes is noticed two minutes later. A replica's own breaker counts streams the same way.

A test call that is a stream closes the breaker once the provider still says something past the age at which the failed calls ended, 5 seconds at most (at once, when those had no reply at all). To be open is not enough: a provider whose streams begin and then stall stays shut, and is sent as few of them as of plain calls that hang (13 to 20 of 7,200 in the second half hour, simulated, also when up to half of the other calls are refused with a 400 or a 429). Thinking and a tool's input count as saying something, though the caller does not see them; pings and comments do not. Time in which a slow client does not read counts for the provider, since nobody asks it for more. The 5 seconds double with each opening in a row, as the cooldown does, up to the age at which the failed streams fell silent (those begun since the trouble did): a provider that breaks every reply off after 30 seconds passes a test of 5. The price: a provider that is well again, but whose model is quiet at first, is back for everybody at that model's first word past the 5 seconds or at the end of a reply, not after 5 seconds. Ten test streams whose clients left sooner close the breaker too, when no test call failed meanwhile. Ten left after 5 seconds of silence or more look like a stall, and close it only after five minutes without a failed test call (this needs `INFERROUTE_FINISH_AFTER_CLIENT_LEAVES=false`: otherwise the gateway reads them on).

A provider that is only partly sick is not handled well, since plain calls and streams share one breaker: when streams stall and plain calls work, each good plain call lets the streams in again, and the stalled ones shut it for both. With half of each, 947 to 991 of about 3,650 stalled streams were still sent in half an hour, and about 2,600 of 3,600 plain calls that would have worked were refused (simulated).

A provider can also be silent while bytes arrive: a stalled Claude goes on sending pings, and some servers send comments, empty chunks or blank lines. A call that hears nothing else for twice the read timeout (240 s by default) ends as one that ran into the read timeout: 504, billed `maybe`, not sent again, counted on the breakers. A Claude at work out of sight is given longer, 15 minutes: inside a thinking block, while it writes a tool's input, and, once the reply has begun, when it must match a schema (`response_format`, strict tools). A plain call meets its deadline (300 s) before that, which counts on no breaker.

A tenant calling alone is stopped by its own breaker. The gauge and `/v1/health` then show the provider open, unless somebody's calls are still answered. A full connection pool sent nothing and counts against no breaker; nor does a bug of the gateway's while it reads a reply that arrived. These numbers are reasoned, not tuned on real traffic.

A 429 opens no breaker, since the provider answered (and closes none that is being tested: above); an "overloaded" counts as a failure. After either, when it names a `Retry-After`, that model on that provider account gets no more calls of that tenant until the wait has passed, or 60 s if it is longer (`INFERROUTE_UPSTREAM_RETRY_AFTER_MAX_S`), and of no tenant once a second one has been told to wait: one tenant's 429 may be about its own oversized prompt. Entries that use the same key (the two Claude ones) wait together. Other providers are tried meanwhile; with none, the caller gets the 429 or 503 with the time left, and nothing is sent.

**Result:** failover from a down provider happens in <1ms instead of 30s.

### Which providers can stand in for Claude today?

For a request that names a Claude model: **none**. Every Claude call goes to Anthropic's own API with the one `ANTHROPIC_API_KEY`. There is no adapter for Claude on Amazon Bedrock or Google Vertex AI, and `INFERROUTE_ANTHROPIC_CHEAP_MODEL` adds a second default model on the same key, not a second home. While Anthropic is down, or that account is out of its rate limit, a `claude-*` request fails with a 502, 503, 504 or 429: the gateway never swaps in another model for one that was named. An agent that must keep running needs a fallback of its own, or `"auto"`.

For `"auto"`, another provider answers, with **its own model**, when it is configured and healthy:

| Provider | Its model | Tools | Strict JSON schema | Images |
|---|---|---|---|---|
| OpenAI | `gpt-4o-mini` | yes | yes | yes |
| Groq | `llama-3.3-70b-versatile` | yes | not known: tried only when no provider is known to take it | no |
| vLLM | the model you serve | not known: tried only when no provider is known to take them | not known | no |

These are the default models; the rest of a request that only Claude takes (its thinking blocks, for example) is not part of the table. Two more limits: a timeout or a connection dropped with the request sent is not tried elsewhere, since the first call may be billed; and a call with `X-Config-Id` stays with the providers its config lists. Claude's refusal fallbacks are other Claude models at Anthropic: they answer a refusal, not an outage.

### 5. Why Redis Lua for token bucket rate limiting?

Rate limiting must be atomic. If two requests arrive at the same time and both read "tokens remaining = 1", both will consume it, and the bucket goes to -1. That's a race condition.

The token bucket implementation uses a Redis Lua script that does the read-check-write in a single atomic operation. Redis executes Lua scripts atomically — no other command can interleave. This guarantees correctness under concurrent access.

**Per-tenant isolation:** Each tenant has its own bucket (`ratelimit:bucket:{tenant_id}`), sized by its plan's `requests_per_minute` (else 100 requests, refilling at 10 per second). A key with its own `requests_per_minute` gets a second bucket. Tenant A hitting their limit doesn't affect Tenant B. (A weighted fair queue for concurrency, `app/ratelimit/fair_queue.py`, exists but is not wired into the request path.)

### 6. Why split input/output token pricing?

Most providers charge different rates for input vs. output tokens. GPT-4o charges $2.50 per 1M input tokens but $10.00 per 1M output tokens — 4x more. If you average them, you're wrong on every call that's input-heavy or output-heavy. Prompt caching adds two more rates: Claude Sonnet 5.5 bills a cache read at $0.10 per 1M (a twentieth of its $2.00 input rate) and a 5-minute cache write at $2.50.

`app/routing/pricing.py` keeps those four rates per model, plus a long-context tier where the model has one (Haiku 5.5 above 100K prompt tokens), keyed by the model that actually answered (a dated snapshot is priced only when `SNAPSHOTS` lists it, at its family's rates or its own; any other is unpriced). After a call completes, it computes:

```python
uncached = prompt_tokens - cache_read_tokens - cache_write_tokens
cost_usd = (uncached * input + cache_read_tokens * cache_read
            + cache_write_tokens * cache_write + completion_tokens * output) / 1_000_000
```

When a server-side fallback answered, each attempt is billed at its own model's rates. A model with no price in the table gets `cost_usd: null` (and `x_routing.cost_status: "unknown"`, and the response header `X-InferRoute-Cost-Status: unknown`), never another model's rate. This `cost_usd` is returned in every response and persisted to the `usage_log` table. Callers (like AgentMesh and meshloop's `budget_usd`) use it to enforce per-run cost ceilings — "stop the run if total cost exceeds $5" — without maintaining their own pricing table.

---

## Measured results

Every number below has a script; results are saved under `benchmarks/results/`. **The figures marked old** were measured before the work of December 2026. `make figures TEST_ENV=<file naming the test services>` measures the gateway's own again, in one command with the limits, a USD cap and the exact cache on; its result names the machine, the date and the commit (`benchmarks/results/gateway_figures.json`).

| What | Result | Reproduce |
|---|---|---|
| Noisy-neighbor rate limiting | quiet tenant 429s: 96% → 0% after the middleware-order fix | `python -m benchmarks.tenant_spillover --label after` (Redis on :6390) |
| Exact cache hit (old) | 0.30 ms p50, 1.1 ms p99 (local Redis) | `python -m benchmarks.cache_latency` |
| Semantic cache hit, excl. embedding call (old: another storage format, no cap on entries) | 3.9 / 33 / 327 ms p50 at 10 / 100 / 1000 entries | `python -m benchmarks.cache_latency` |
| Complexity routing cost (estimate) | 66.8% cheaper than all-GPT-4o; 5.5× all-gpt-4o-mini | `python -m benchmarks.routing_cost` |
| A/B provider swaps | logged per swap with the stats behind it | `GET /v1/experiments/swaps` |
| Replica failover (kill test) | one of 3 replicas refusing connections: 200/200 requests served, every policy | `pytest tests/routing/test_replicas.py` |
| Prefix-aware routing | **simulated only**: KV-cache hit rate 43.5% (round-robin) → 67.1% (prefix-aware), p50 TTFT 211 → 80 ms. Real vLLM numbers pending a GPU run | `python -m benchmarks.prefix_routing --simulate` / `--urls ...` |
| Routing quality (accuracy + cost) | n=500 (GSM8K+MMLU): Haiku 5.5 95.2% vs Sonnet 5.5 95.6% (paired diff not significant) at 7.6% of the cost. The heuristic router sent 98.6% to Sonnet and **saved 0%**: "medium" prompts went to the standard tier, then premium, and the Claude pair has no standard tier. "medium" now goes to `INFERROUTE_ROUTING_MEDIUM_TIER` (cheap); the rerun that measures it is `benchmarks/rerun_routing_quality.sh` (paid, about $1.5, capped at $2.50), not yet run. | `python -m benchmarks.routing_quality` |
| Gateway overhead, production settings | added p50 / p95 against a 50 ms stub: 12 / 16 ms with 1 call at a time, 10 / 15 ms with 8, 33 / 75 ms with 32 sent back to back. Limits, budget and exact cache on; Apple M4 Pro, 2026-12-29, stub, stores and callers on the same machine. One at a time is slower than 8, most likely because the laptop slows down a processor that is mostly idle (a call also costs more CPU then: see the result file) | `make figures` |
| Exact cache hit through the whole gateway | 2.6 ms p50, 3.9 ms p95 (same run) | `make figures` |
| Calls a second, one process | 200 with replies that take 1 s: every call answered, and a p95 of the added wait of 14 ms (the limit set for it is 100 ms). At 250 a second every call was answered too, with a p95 of 262 to 294 ms (same run; [Sizing](OPERATIONS.md)) | `make figures` |
| Live streams, one process | 50 chunks a second each, every reply whole, the first chunk and the delay of a later one under 100 ms at p95: 360 at once on the OpenAI path, 200 on Claude's. With 300 on Claude's every reply was whole as well, but the first chunk took 103 and 142 ms at p95 in two runs. Of 400 sent at once to one provider, 360 were served whole and 40 got a 503: that is all one provider may hold while another can serve. A chunk costs 126 and 123 µs of CPU with 50 streams, 48 and 68 with 300 | `make figures` |
| A reply of 2,000 chunks | CPU in the gateway: 14 ms whole and 250 ms streamed on the OpenAI path; 214 and 206 ms on Claude's, which the gateway always streams from the provider | `make figures` |

### Replica routing (new in v1.1)

Several vLLM replicas can sit behind the `vllm` provider (`INFERROUTE_VLLM_REPLICA_URLS`, comma-separated). `INFERROUTE_VLLM_ROUTING_POLICY` picks how a request chooses a replica (`app/routing/replicas.py`):

- `round_robin`: next replica in turn (baseline).
- `least_outstanding`: fewest requests in flight.
- `prefix_aware` (default): requests that share a prompt prefix go to the same replica, so it can reuse its KV cache for that prefix. Consistent hashing with bounded loads: a replica above `(1 + eps) ×` the average load passes the request to the next replica on the ring (`INFERROUTE_BOUNDED_LOAD_EPS`, default 0.25).

A replica that refuses a connection, or cannot be connected to in time, is skipped for a cooldown and the request goes to another replica. A replica that answers with an error or runs past the read timeout counts on a breaker of its own, and that call is not sent to another replica; a stream counts by how it ends. One that answers 429 or 503 with a `Retry-After` is skipped until the wait has passed, while the others serve. After any "busy" answer, with a time or without, the other replicas come first for a cooldown (10 s) while they have room, so a caller that tries again a second later is not sent back to the busy one. Streams are never retried after the first chunk.

The health check probes every replica at once, each with 80% of the check's own time limit, so one that hangs or whose host has vanished cannot use up the others' time. The provider is healthy while any replica passes; a replica that failed its probe gets no calls until it passes one. The provider's own breaker is charged only for a failure that left no replica to serve with. With none taking calls, the answer is a 429 or 503 with the time left when a replica has asked for a wait, else a 502 `upstream_error`; once the provider's breaker is open it is a 503 `no_provider_available`. All are billed `no`.

A provider's health check is its models list, which is free and can fail while calls work. So one whose list answers with an error is still asked when no healthy provider can take the call, with 4 calls at a time until one succeeds, and its breakers, which count real calls, refuse it if its calls fail or time out too. It is never tried after a healthy one: its error would take the place of that one's answer. One that does not answer at all gets no call until it does, since each call would hold a place in the gateway until the read timeout. Either stays in routing while calls to its default model succeed. A hosted provider whose list does not answer at all stays while calls to any of its models succeed; a vLLM server does not, since its default model may be what is gone.

## API Reference

Base URL: `http://localhost:8070`. Every path except `/v1/health`, `/v1/health/live` and `/v1/health/ready` needs `Authorization: Bearer <key>` (see [Auth and keys](#auth-and-keys)); `/metrics` takes the metrics token or the admin token. In keys mode the API schema and its viewers (`/openapi.json`, `/docs`, `/redoc`) need the admin token, since they list the admin routes; in open mode they stay open to local callers. Request bodies are capped per endpoint (chat 32 MiB, embeddings and RAG 8 MiB, everything else 1 MiB): a larger one is a 413 `request_too_large` before it is read.

### Core endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | Chat completion in OpenAI's wire format; `"stream": true` streams it as server-sent events |
| `GET` | `/v1/models` | Every model this gateway serves by name, with prices, limits and capabilities |
| `GET` | `/v1/models/{model}` | One model's entry (404 `model_not_found` for any other name) |
| `GET` | `/v1/usage` | A tenant's tokens and USD over a date range, grouped; its live budget and token quota |
| `POST` | `/v1/embeddings` | Generate embeddings in OpenAI's shape, metered like chat: token quota, USD budget, usage row. The `model` named is the one used (`text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002`, or the configured one; unset: the configured one; any other: 404 `model_not_found`); `dimensions` is forwarded where the model can shorten its vectors, else a 400; `encoding_format` `float` or `base64`; `user` is forwarded. The reply carries `usage` and `cost_usd`; the provider's 429 is a 429 with its `Retry-After` |
| `GET` | `/v1/health/live` | Liveness for anyone: 200 `{"status": "ok"}` while the process answers, 503 `shutting_down` once the production entrypoint has had SIGTERM. Asks no dependency: the image's `HEALTHCHECK` and a liveness probe |
| `GET` | `/v1/health/ready` | Readiness for anyone: 200 `ok`, or 503 `not_ready` while Postgres, the ledger Redis (when a limit is on) or the key store (keys mode) fails its check, `starting`, or `shutting_down`. The admin token (or open mode's local callers) also gets `checks`, each `ok` or `down: <error type>`. A load balancer's probe |
| `GET` | `/v1/health` | Readiness as `/v1/health/ready` answers it (status and code); with the admin token (or open mode's local callers) also `checks`, provider health, breaker states, MCP replicas and `db.migration` |
| `GET` | `/metrics` | Prometheus scrape. Keys mode: `INFERROUTE_METRICS_TOKEN` or the admin token as the bearer, never a tenant key (the metrics carry every tenant's spend). Open mode: local callers, anyone else (the Prometheus container too) the same tokens |

### Admin endpoints

The bearer is the admin token (`INFERROUTE_ADMIN_TOKEN`, the break-glass token: every endpoint), the read-only admin token (`INFERROUTE_ADMIN_READONLY_TOKEN`: every `GET`), or a provisioning token (`irp_...`: what its scopes allow, for tenants whose names start with its `tenant_prefix`). The "Who" column says which. Every change is written to the audit log in the same transaction as the change.

| Method | Path | Who | Description |
|---|---|---|---|
| `POST` | `/v1/admin/keys` | `keys:create` | Issue a key: `{"tenant", "name", "limits"?, "allowed_models"?, "expires_at"?, "scopes"?}`. `scopes` from `chat`, `embeddings`, `rag`, `mcp` (none: all of them); `expires_at` an ISO-8601 time with a zone. The response is the only time the key is shown |
| `GET` | `/v1/admin/keys?tenant=` | `read` | List key records, never a key or its hash (`include_revoked=true` adds revoked ones) |
| `POST` | `/v1/admin/keys/{key_id}/revoke` | `keys:revoke` | Revoke a key; this instance refuses it at once |
| `POST` | `/v1/admin/keys/{key_id}/rotate` | `keys:create` and `keys:revoke` | A new key with the old one's tenant, name, limits, models and scopes; the old key keeps working `INFERROUTE_KEY_ROTATION_GRACE_S` (24 h), or less with `{"grace_s": N}` (0: at once) |
| `POST` | `/v1/admin/tenants` | `tenants:create` | Create a tenant on the gateway's default limits: `{"tenant"}`; 409 `tenant_exists` if it exists, 409 `tenant_deleted` if a tenant of that name was deleted (a deleted name is never reused) |
| `GET` | `/v1/admin/tenants` | `read` | List tenant plans |
| `GET` | `/v1/admin/tenants/{tenant}` | `read` | One tenant's plan, and the limits in effect (gateway defaults filled in) |
| `PUT` | `/v1/admin/tenants/{tenant}` | admin | Set a tenant's plan: `{"limits": {...}}` replaces it |
| `DELETE` | `/v1/admin/tenants/{tenant}` | admin | Delete the tenant: its keys, plan, RAG documents, routing configs, feedback and cached replies. Its `usage_log` rows stay as the billing record until `INFERROUTE_USAGE_RETENTION_DAYS` (400). Needs Postgres reachable (503 `tenant_data_unavailable`, nothing deleted); a 503 `cache_purge_failed` means send it again. The name is retired (`retired` in the reply): no tenant, key or plan is made under it again; a name that never held anything is left free. Other instances may serve a cached key for `key_cache_ttl_s`, and each write they let in (a RAG upsert, feedback, a routing config) ends, or is rolled back, within `INFERROUTE_TENANT_WRITE_DEADLINE_S` (90 s) of its key check: send the DELETE again after `repeat_after_s` (the reply says: the two plus 5 s, 125 s by default) to remove what they wrote. A reply that a chat or a RAG query caches meanwhile is not removed by it; no key can read it, and it expires with its cache |
| `POST` | `/v1/admin/provisioning-tokens` | admin | Issue a provisioning token: `{"name", "tenant_prefix", "scopes", "expires_at"?}`, scopes from `tenants:create`, `keys:create`, `keys:revoke`, `read`. Shown once |
| `GET` | `/v1/admin/provisioning-tokens` | admin, read-only admin | List them (`include_revoked=true` adds revoked ones) |
| `POST` | `/v1/admin/provisioning-tokens/{token_id}/revoke` | admin | Revoke one |
| `GET` | `/v1/admin/audit?tenant=&limit=` | admin, read-only admin | The audit log, newest first: who (`admin`, `provisioner:<token_id>`, `cli`), what, which tenant and key, the request id |
| `GET` | `/v1/admin/usage/export?tenant=&period=YYYY-MM&format=json\|csv` | admin, read-only admin | One tenant's bill for one calendar month (UTC), built from usage_log alone: a row per model billed, with its unit prices, price version, region and purpose, and the totals. A row that came in after its month was closed is billed in the next open month and says which month it belongs to |
| `GET` | `/v1/admin/usage/periods` | admin, read-only admin | The closed months, when and by whom each was closed, its row count and cost |
| `POST` | `/v1/admin/usage/periods/{period}/close` | admin | Close a month that is over (409 `period_not_over` otherwise): its rows become read-only and later rows for it go to the next open month. Closing it again changes nothing |

### RAG endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/rag/query` | Query the RAG store (hybrid retrieval); the query's embedding is metered at what the provider billed. A query the RAG cache answers makes no embedding call, so it is free and leaves no usage row; a result of over 256 KiB is not cached. What a search finds, and its reply, count in the tenant's memory in flight until the reply has been read; with no room for them, the answer is a 429 `tenant_concurrency_limit` or a 503 `gateway_overloaded`, and `X-InferRoute-Billed: yes` when the query was embedded |
| `POST` | `/v1/rag/upsert` | Insert/update documents in the RAG store; their embeddings are metered. Past what the tenant may store, a 403 `storage_full` or a 429 `storage_write_limit`, with nothing stored; `X-InferRoute-Billed` says whether the embeddings were paid for. `persisted` says whether Postgres has them (false: Postgres was away, or a write failed in it and the batch was rolled back whole, so this instance's memory only, until a restart or until memory is full; `count` is then how many of them it had room for). What Postgres can never store, a NUL character (`\u0000`) or a lone surrogate in an id, a text or the metadata, is a 400 `invalid_value` that names the document (`documents[3].metadata`), before anything is embedded, and nothing of the batch is stored. So is metadata of over 40 KB as compact JSON, with each number at the digits Postgres gives it back in: `1e308` is 309, and `1e-300` is 302. A tenant's upserts are written one at a time. When Postgres is only busy, and no connection comes free, the answer is a 503 `gateway_overloaded` that stores nothing. While an existing table still has its old id-only key, reusing an id another tenant or namespace holds is a 503 `rag_store_migrating` (`Retry-After: 60`) that stores nothing of the batch. The body, the embedding call and the store write share one deadline, `INFERROUTE_TENANT_WRITE_DEADLINE_S` (90 s) from the key check: a body still arriving then is a 408 `request_timeout` (`Retry-After: 1`), an embedding call or store write still running is a 504 `write_deadline_exceeded` (`Retry-After: 5`), and the write is rolled back. `/v1/feedback` and `POST /v1/routing/configs` have the same deadline |
| `POST` | `/v1/rag/delete` | Delete the caller's own documents in one namespace: `{"namespace": "faq", "ids": ["a", "b"]}` (up to 2,048), or `{"namespace": "faq", "all": true}` for every one. `count` is how many were there; an id that is not is no error. Without `namespace` it is `default`, as for an upsert. An id with a NUL character is a 400 that names it. A 503 `rag_store_unavailable` when Postgres did not answer: the documents may still be there, send it again |

### MCP endpoints

MCP tools are off unless `INFERROUTE_MCP_ENABLED=true`; while off, these routes answer 404 `mcp_disabled`. A tenant may list and call only the tools its plan grants: `limits.mcp_tools` (names or globs) set with `PUT /v1/admin/tenants/{tenant}`, or `INFERROUTE_MCP_DEFAULT_TOOLS` for a plan that names none (empty: no tool until granted). A key's own `limits.mcp_tools` can only narrow its plan's. Each `tools/call` tells the tool server who called: the tenant's opaque upstream ID in the request's `_meta` under `inferroute/tenant`.

A tool call follows the rules of a chat:

- It takes a place among its tenant's calls in flight, with its chats and embeddings, and past the limit is a 429 `tenant_concurrency_limit`.
- It ends at its deadline: `X-Request-Timeout`, else `INFERROUTE_REQUEST_DEADLINE_S` (300 s). A replica has `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S` (10 s) of that to connect and finish the MCP handshake; past it, the next replica is asked.
- An error the tool server answered the call with (a JSON-RPC error, at any HTTP status) is a 422 with the tool's own message, and counts against nobody. So is another HTTP 4xx, such as a proxy's 413 for these arguments. A call nothing answered, or that ended in another HTTP error, counts on a circuit breaker of that tenant's own (`INFERROUTE_MCP_CIRCUIT_BREAKER_THRESHOLD`, 3 in a row), and on the one all tenants share only together with other tenants' failures. A deadline the caller made shorter than the gateway's own counts on neither.
- A call that was sent and not answered is not sent to another replica, since the tool may have run: a 502 or 504 `tool_may_have_run`. Any other end is the same: an HTTP 5xx or a page in place of an answer, a 202, broken JSON, or a failure of the `tools/list` that follows a result. Only a replica that could not be reached passes its call on, or one whose HTTP reply to every `tools/call` it was sent says that no tool got it: a 401, 404 or 429, or a 503 with a `Retry-After`, without a JSON-RPC error; a 404 for a session the server lost; a 307 or 308 that leads nowhere; `HEADER_MISMATCH`, when the SDK's second try is turned away too. (A 307 or 308 on the same host is followed.)
- A result over `INFERROUTE_MCP_MAX_RESULT_BYTES` (4 MiB), or with more JSON keys and values than a chat may hold (`INFERROUTE_MAX_JSON_VALUES`, 100,000) or deeper than `INFERROUTE_MAX_JSON_DEPTH`, is not read to its end: a 422. So is one that comes compressed, which the gateway asks tool servers not to do. The tool has run. In an event stream the limits are each event's, so what a tool reports of its progress is not counted with its result; what the server itself asks in its streams (a ping) is counted together, for the whole call.
- A result counts with the bodies of the calls in flight, at what it takes in memory: about four times its size for plain text, up to 16 times with an emoji in it, and at most about 30 MiB for JSON of small values. When the tenant's 128 MiB have no room for it, or it would leave the tenant with more than three times what is still free of the gateway's 320, it is dropped: a 429 or 503 `tool_may_have_run`. A result alone always fits.

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/mcp/tools` | List the MCP tools the caller may call (the admin token: all of them); replica endpoints only for the admin token |
| `POST` | `/v1/mcp/servers/register` | Register an MCP server: `tools/list` discovers its tools (admin token) |
| `POST` | `/v1/mcp/tools/{name}/register` | Register a replica for one tool (admin token) |
| `POST` | `/v1/mcp/tools/{name}/invoke` | `tools/call` with `{"payload": {...arguments}}` (or the arguments as the body; a lone surrogate in them is a 400), on the replicas whose last call worked first, the least busy of them before the others; a replica that failed is tried again, and its circuit breaker alone holds it back. A tool nobody registered, or one the caller's plan does not grant, is a 404 `tool_not_found` |

### Routing config endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/routing/configs` | List routing configs for a tenant |
| `POST` | `/v1/routing/configs` | Create/update a routing config (admin token) |
| `GET` | `/v1/routing/configs/{id}` | Get a specific routing config |
| `DELETE` | `/v1/routing/configs/{id}` | Delete a routing config (admin token) |

A request uses a config by naming it in the `X-Config-Id` header. A `POST` body names its `targets` (and `fallback_targets`) as `{"provider", "model", "tier", "weight"}`, at most 16 each, and `retry_attempts` (1-10, default 3: the most calls one request sends); a field the gateway cannot honour is a 400 naming it.

### Experiment endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/experiments/stats` | A/B experiment stats + drift detection (admin token: the experiment pools every tenant's calls) |
| `GET` | `/v1/experiments/swaps` | Every provider swap, with the stats behind it (admin token) |
| `POST` | `/v1/experiments/promote` | Promote the challenger (admin token) |
| `POST` | `/v1/feedback` | Submit thumbs up/down feedback, kept with the caller's tenant (a tenant key). A tenant's may take 256 MiB of Postgres (`INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT`); past that, a 403 `storage_full`, and a 429 `storage_write_limit` when it wrote that much within an hour, writes that failed included. A NUL character in the comment is a 400 |
| `GET` | `/v1/feedback/stats` | Feedback aggregate stats: the caller's own tenant's; the admin token gets every tenant's, or one it names with `?tenant=` |

### POST /v1/chat/completions

#### Request

The OpenAI chat-completions body, so stock OpenAI clients and SDKs work unchanged:

```bash
curl -X POST http://localhost:8070/v1/chat/completions \
  -H "Authorization: Bearer $INFERROUTE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-5-5",
    "messages": [{"role": "user", "content": "Explain TCP in one sentence."}],
    "max_tokens": 200,
    "metadata": {"campaign": "launch", "run_id": "run-42"}
  }'
```

| Field | What InferRoute does with it |
|---|---|
| `model` (required) | `"auto"` (also `"default"` or `""`) lets the router choose by complexity tier, read from the prompt (of one over 65,536 characters, from its first and last 32,768). Any other name **pins** the request: exactly that model answers, failing over only among providers that serve it, else 404 `model_not_found`. `"provider/model"` picks the provider too (`"anthropic/claude-haiku-5-5"`; `"openai/auto"` means that provider's default model). With `"auto"`, a request with tools or a `json_schema` goes only to models known to support them (a model the catalog does not describe, such as a self-hosted one, only when none is). |
| `messages` (required) | Roles `system`, `developer`, `user`, `assistant`, `tool` (`developer` is sent as `system` to every provider but OpenAI). Content is a string or `text` / `image_url` parts. An assistant turn may carry `tool_calls` with `content: null`, and the `reasoning_details` of the reply it replays (send them back as they came); a `tool` message needs the `tool_call_id` it answers. Tool-call ids round-trip unchanged. What a client copied from a reply into the turn it replays (`parsed`, `reasoning_content`, `reasoning`, a tool call's `index`, a function's `parsed_arguments`) is accepted and dropped. |
| `max_tokens` or `max_completion_tokens` | The output cap (send one, or both with the same value). Unset on Claude: 16000 (`INFERROUTE_ANTHROPIC_DEFAULT_MAX_TOKENS`); on OpenAI and Groq: 16384 (`INFERROUTE_BUDGET_ASSUMED_OUTPUT_TOKENS`), the output the budget bound holds. A model that can write less than that (OpenAI's older ones, such as `gpt-4-turbo` and `gpt-3.5-turbo`) answers a call without a cap with a 400: the gateway does not know their limits, so set `max_tokens` for them. |
| `tools`, `tool_choice`, `parallel_tool_calls` | Function tools, translated for each provider. |
| `response_format` | `text`, `json_object` or `json_schema` (Claude takes `json_schema` only). **Who holds a reply to a strict schema:** on Claude the gateway checks it, and one that does not match is a 502. On OpenAI, Groq and vLLM the schema is passed on and the gateway checks nothing, so it is as strict as that server: one that ignores it answers 200 with whatever it wrote, and nothing in the reply says so. Validate it yourself there. A `$ref` in the schema may only point inside it (`#/$defs/...`): any other is a 400, and nothing is ever fetched. The same holds for a tool with `strict: true`. The schemas of one request (this one, and those of its strict tools) may hold `INFERROUTE_JSON_SCHEMA_MAX_CHARS` (262,144) characters in all, else a 400. |
| `reasoning_effort` | Passed to OpenAI; on Claude, `low` to `max` become its effort setting, and `none` or `minimal` turn thinking off where the model can (`thinking: between_tools` on Claude Sonnet 5.5, `disabled` on Claude Opus 5, Sonnet 5 and Haiku 5.5, and on a Claude model the gateway does not know, which answers with a 400 if it cannot stop thinking). Claude Opus 5.6 and 5.5, Sonnet 5.6, Fable and Mythos always think: they get effort `low`, and `x_routing.adjusted_params` says so. An effort an older model does not have (any on Haiku 4.5; `xhigh` or `max` on Opus 4.5; `xhigh` on Opus 4.6 and Sonnet 4.6) is a 400 naming the field, found before any call. |
| `temperature`, `top_p` | Forwarded where the model takes them. Current Claude models take neither: they are left out and named in `x_routing.dropped_params`. |
| `stop`, `seed`, `frequency_penalty`, `presence_penalty` | Forwarded where supported (`stop` becomes Claude's `stop_sequences`). A provider that cannot take one is skipped; if none can, the answer is a 400 naming the field. A penalty of 0 asks for nothing: Claude, which takes no penalties, is not sent it. |
| `user` | Accepted (at most 256 characters) and not sent on: every provider is told the tenant's opaque upstream ID instead, as `user` (OpenAI-compatible providers, and `/v1/embeddings`) and as Claude's `metadata.user_id`, so a provider can act on one tenant rather than the gateway's whole account. |
| `stream`, `stream_options` | See [Streaming](#streaming). `stream: null` is `false`, as at OpenAI. |
| `metadata` | InferRoute's own: what the call was for, up to 16 string pairs (keys up to 64 characters, values up to 512). Stored with the call's usage row and groupable in `/v1/usage`; never sent to a provider. Also accepted as an `X-InferRoute-Metadata` header holding a JSON object; when both name a key, the body wins. The first 1,024 bytes of each call's are free; past them, a tenant's calls may carry as much again for each call its rate admits, a day's worth at once (844 MiB a day at the default rate, counted in each process). Then a call with more is a 429 `metadata_limit` with `Retry-After`. |
| `namespace` | InferRoute's own: put context retrieved from this RAG namespace in front of the last user message, fenced as data: each document in its own `<document>` tags inside one `<documents>` block, after a line telling the model the block is reference data and not the user, and before "The user's message:". A document cannot close the block (the tag names are escaped in its text). 1-64 characters of `A-Z`, `a-z`, `0-9`, `.`, `_`, `:` or `-`, starting with a letter or digit (else a 400 `invalid_value`; the same on `/v1/rag/*`). Never sent to a provider. |
| `service_tier` | `auto` or `default`, the tiers the price table prices: forwarded to OpenAI as sent; on Claude `auto` stays `auto` and `default` becomes `standard_only`. Any other tier (`flex`, `priority`, `scale`, ...) is a 400 `unsupported_value`. A reply served at a tier other than the standard one has `cost_status: "unknown"`. |
| `prompt_cache_key`, `prompt_cache_retention`, `prediction` | Forwarded when OpenAI serves the call. Elsewhere they do not change the answer, so they are left out and named in `x_routing.dropped_params`. |
| `safety_identifier` | Accepted (at most 256 characters) and not sent on, like `user`: the tenant's upstream ID stands in for both. |
| `verbosity`, `logit_bias`, `web_search_options` | Forwarded when OpenAI serves the call; they change the answer, so another provider is skipped, and if none can take them the answer is a 400 naming the field. An empty `logit_bias` and `verbosity: "medium"` (OpenAI's default) ask for nothing: another provider is not sent them, and serves the call. OpenAI charges a fee for each web search, which the gateway has no price for: a call with `web_search_options` has `cost_usd: null` and `cost_status: "unknown"`, and a tenant with a USD cap is refused it (400 `model_price_unknown`). The pages a web search cites come back as OpenAI sends them: `message.annotations` (a list of `url_citation`), and the same from the cache. A stream sends them all in one `delta.annotations`, just before its finish chunk; one that breaks off sends none. An annotation of any other kind, or not in that shape, is left out. Claude has no equivalent here: the gateway does not offer Claude's own web search or citations, so a Claude reply never has `annotations`. |
| `modalities` | Only `["text"]`; anything else is a 400. |
| `prompt_cache` | InferRoute's own, for Claude: the lifetime of the cache breakpoints the gateway places, `5m` (the default), `1h`, or `off`. By default one breakpoint goes after the system prompt (after the last tool when there is none) and Claude's automatic one on the conversation's end, both 5 minutes. 1-hour writes are billed at twice the input rate, 5-minute ones at 1.25x. Never sent to OpenAI. |
| `cache_control` on a `text` part or a tool | Claude's own breakpoint (`{"type": "ephemeral"}`, optional `"ttl": "5m"` or `"1h"`), placed where the client puts it on a system, developer or user part, a tool result, or a tool; it replaces the gateway's system-prompt breakpoint. At most 4 in all, 1-hour ones before 5-minute ones, none on assistant turns or on a system message after the first turn (each a 400 naming it). Never sent to OpenAI. |
| `store` | Accepted so stock clients work; never forwarded. |

Any other field is a 400 naming it (`unsupported_parameter`), unless it is null at the top level of the body, and so are `n` other than 1, `logprobs: true`, a `top_logprobs` above 0, and a `tool_choice` naming a tool that is not in `tools`: a field dropped in silence would quietly change the answer.

Out of scope for now, each refused with a 400 and never ignored:

- File, PDF and audio parts in a message, and images inside a tool result.
- Custom (free-form) tools, and `tool_choice` with `allowed_tools`.

Also not here: OpenAI's Responses API (`/v1/responses` is a 404), and the `reasoning_content` a self-hosted server or Groq puts in a reply, which is not returned to the caller.

**Repeated requests:** a non-streaming request identical to one this tenant sent, with the same `X-Config-Id` config, within the cache's lifetime (`INFERROUTE_CACHE_TTL_SECONDS`, an hour) gets the stored reply, at any `temperature`, for free (`x_routing.cache_status: "exact"`). Send `Cache-Control: no-cache` for a new answer, or `no-store` to also store nothing.

Request headers InferRoute reads: `Authorization`; `Cache-Control` (`no-store`: no cached reply, no sharing of an identical call in flight, nothing stored; `no-cache`: a fresh answer, which may then be cached); `X-InferRoute-Metadata`; `X-Config-Id`; `traceparent` and `tracestate` (W3C trace context, the only headers passed on to providers).

#### Response

```json
{
  "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
  "object": "chat.completion",
  "created": 1798154064,
  "model": "claude-sonnet-5-5",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "TCP delivers bytes reliably and in order."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 1242,
    "completion_tokens": 87,
    "total_tokens": 1329,
    "prompt_tokens_details": {
      "cached_tokens": 1200,
      "cache_write_tokens": 0
    }
  },
  "cost_usd": 0.001074,
  "x_routing": {
    "provider": "anthropic",
    "model": "claude-sonnet-5-5",
    "requested_model": "claude-sonnet-5-5",
    "complexity": null,
    "tier": null,
    "cache_status": "upstream",
    "strategy": "intelligence_aware",
    "latency_ms": 812.4,
    "ab_variant": null,
    "cost_status": "priced",
    "stop_reason": "end_turn",
    "dropped_params": [],
    "attempts": [
      {"provider": "anthropic", "model": "claude-sonnet-5-5", "outcome": "success"}
    ]
  }
}
```

Response headers: `X-Request-Id` on every response, errors included (the same id is the usage row's `request_id`); `X-Trace-Id` and `X-Span-Id`; `X-RateLimit-Remaining`; `Retry-After` on a 429, on every 503, and on a 502 when a provider tried gave a wait; `X-InferRoute-Billed` on every error (see [Errors](#errors)), with `x-should-retry: false` when it is `maybe` or `yes`.

Request headers the gateway reads besides the key: `X-Request-Timeout` (seconds) sets this call's deadline, every failover attempt included, up to `INFERROUTE_REQUEST_DEADLINE_MAX_S` (1800); unset, it is `INFERROUTE_REQUEST_DEADLINE_S` (300). A plain call that takes minutes (a long plan) asks for more, or streams. A value that is not a number of seconds in that range is a 400 `invalid_value` naming the header. Set the client's own timeout longer than the deadline, so the gateway's 504, which says whether the call may be billed, reaches it.

- `choices[0].message`: `content` is a string, or `null` for a reply that is only tool calls; `tool_calls` as OpenAI sends them; `refusal` when the model declined; `reasoning_details` when Claude thought (OpenRouter's shape: `reasoning.text` items with the thinking and its `signature`, `reasoning.encrypted` for redacted thinking). Send them back unchanged with the assistant turn: Claude checks them, and they keep its reasoning and its prompt cache across a tool loop. The gateway stores none of it. Claude ties its thinking to everything before it, so when the system prompt, the tools or an earlier message has changed since, the gateway leaves that thinking out for the models that check this, and `x_routing.dropped_params` names `messages.reasoning_details`; an agent that only adds messages keeps all of it.
- `finish_reason`: `stop`, `length` (cut off by the output cap or the context window, or stopped by Claude for a reason the gateway does not know, which is not cached), `tool_calls`, or `content_filter` (a refusal). The provider's own value is `x_routing.stop_reason`.
- `usage.prompt_tokens` counts every prompt token, cached or not, as OpenAI's does. `prompt_tokens_details.cached_tokens` are cache reads; `cache_write_tokens` (InferRoute's addition) are cache writes, which Claude bills. Above: 42 uncached + 1200 cached.
- When OpenAI answers: `system_fingerprint`, `service_tier` and `usage.completion_tokens_details` as OpenAI sent them (a stream carries `completion_tokens_details` in its usage chunk).
- `cost_usd`: what the call cost, at the rates of the model that answered: 42 × $2.00 + 1200 × $0.10 (cache read) + 87 × $10.00 per 1M = $0.001074 on Claude Sonnet 5.5. `null` when InferRoute has no price for that model or for the web search it was asked for, or the provider sent no `usage` that can be read (`cost_status: "unknown"`; more cached tokens than prompt tokens from OpenAI count as that). A stream without such a `usage` gives a cost worked out from the text it sent (`"estimated"`, with `usage: null`), and a capped tenant is charged the call's bound; `0.0` for a reply served from the cache (`"not_billed"`).
- `x_routing` (InferRoute's addition):
  - `model`: the model that actually answered. It can differ from `requested_model`: the dated snapshot a provider reports (`gpt-4o-mini-2024-07-18`), the router's pick for `"auto"`, or a Claude server-side fallback, when `fallback_from` names the model that declined.
  - `complexity`, `tier`: for `"auto"` only, the classifier's verdict (`null` under a routing config, which is not classified) and the tier of the provider and model that answered.
  - `attempts`: each provider routing considered, in order, with the model asked for and the `outcome`: `success`, `provider_error`, `overloaded`, `rate_limited`, `refused` (a 4xx about the request), `unanswered`, `unusable_reply`, `unsupported`, `held_back` (the gateway kept it back), `retry_after` (skipped: the provider has asked for no more calls yet), `breaker_open` (skipped: nothing sent) or `gateway_error`. Empty for a cache hit. An error routing reached carries the same list as `x_routing.attempts` beside `error`. The provider's own error text is never in it.
  - `cache_status`: `upstream` (the cache missed and a provider answered), `exact`, `semantic`, `coalesced` (an identical call in flight was shared), `miss` (the response cache is off), `bypass` (streams skip the cache).
  - `cost_status`: `priced`, `estimated` (a stream whose provider sent no token count that can be read), `unknown` or `not_billed`.
  - `stop_reason` (the provider's own), `dropped_params`, `adjusted_params` when a field was sent as another value (`{"reasoning_effort": "low"}`), and `refusal_category` when the model refused.

#### Errors

OpenAI's error shape on every endpoint (an unknown path or method included), with a top-level `detail` holding the same message:

```json
{
  "error": {
    "message": "The model 'mistral-large-2' does not exist or is not served by this gateway",
    "type": "invalid_request_error",
    "param": "model",
    "code": "model_not_found"
  },
  "detail": "The model 'mistral-large-2' does not exist or is not served by this gateway"
}
```

What a provider said is passed on in one case: a 400, 413 or 422 about the request itself, from a hosted API (`api.anthropic.com`, `api.openai.com`, `api.groq.com`). The message is then `"anthropic refused the request: ..."` with the provider's words, on one line, at most 500 characters, with keys, account ids, email addresses and IP addresses replaced by `[redacted]`. A field path in it is that of the request as the provider got it, which for Claude is not always the path in yours (`messages.0` there may be your second message, since the system prompt travels apart).

Everything else gets a fixed message ("the provider refused the request as invalid", "the prompt is longer than the model's context window", ...), because the text can name internal hosts, org ids or keys: any error of a self-hosted server or a proxy, and a hosted API's 401, 403, 404, 429 and 5xx. The provider's `code`, `type` and `param` are in their fields either way, and the gateway's log has more under the response's `X-Request-Id`: the words of the provider's message that are in a fixed list, with "…" for the rest, since a message can quote the request. It is logged whole only for a tenant named in `INFERROUTE_TRACE_CONTENT_TENANTS`. An exception's text in a log line follows the same rule.

The status says whose fault a failure was, so a client knows whether a retry can help (meshloop and the OpenAI SDKs retry 408, 409, 429 and the 5xx statuses below, and give up on the rest). Every error also says whether a provider may have charged for the call, in `X-InferRoute-Billed`:

- `no`: no provider was charged. Asking again cannot pay twice.
- `maybe`: the request reached a provider and no answer came back (a timeout, a dropped connection, a 200 that is not JSON, a reply or stream that ends before it is finished, a provider error after the reply began, the deadline passing while the provider had it). It may still run the call and bill it. A chat's RAG retrieval is not the call: its embedding getting no answer is a 502 `upstream_error`, billed `no`.
- `yes`: a provider charged for the call and the reply was lost (it broke the caller's strict schema or could not be checked against it, it reported usage but held no answer, or the gateway failed after the reply arrived).

The status stays what it always was, so an older client keeps working; the code says the same thing (`upstream_timeout_maybe_billed`), and the error object has `"billed": "maybe"` or `"yes"` (a stream's error event has no header to carry it). A `maybe` or a `yes` also sends `x-should-retry: false`, which the OpenAI and Anthropic SDKs obey over the status, so a client does not pay for a call twice by retrying it on its own. meshloop's provider never retries a `maybe` or a `yes`: the run pauses or fails by its rules for an unknown side effect.

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_json`, `unsupported_parameter`, `invalid_value`, `missing_required_parameter`, `unsupported_value` | The request is malformed, or asks for something InferRoute cannot honour; `param` names the field |
| 400 | `unsupported_content` | No provider serving the model can read the input (an image for a text-only model) |
| 400 | `context_length_exceeded` (`param` `messages`) | The provider said the prompt is longer than the model's context window: OpenAI's own code, and Claude's and vLLM's refusals read the same way |
| 400 | `model_price_unknown` | The tenant has a USD cap and the model, or the web search asked for (`param` `web_search_options`), has no known price, so the cap cannot be enforced |
| 400 | `request_exceeds_quota` | The call's token bound (input plus output cap, at most the model's context window, twice where a Claude server-side fallback may also answer) is larger than the tenant's or key's whole daily or monthly token quota, so no reset makes room; `requested_tokens` gives the bound. Lower `max_tokens` or send less input. Where the bound counts a fallback attempt the message says so: the input and the output cap then both count twice. A lower `max_tokens` helps where the output cap is most of the bound (a short prompt, or no `max_tokens`, when each attempt counts the adapter's default cap of 16,000), less input where the prompt is. At the shipped 1,000,000-token day a prompt above about 484 KB without `max_tokens`, or about 500 KB with a small one (about 120,000 real tokens of English), is refused. Send less, or have the operator raise `INFERROUTE_QUOTA_DAILY_TOKEN_LIMIT` or turn `INFERROUTE_ANTHROPIC_REFUSAL_FALLBACKS` off |
| 400, 404, 413, 422 | the provider's | A provider refused the request itself: its status and message, with `error.provider`. A pinned request stops there; an `"auto"` request tries the next provider first, and gets this error only when every provider refused it |
| 400 | `unsupported_value`, `invalid_value` (`param` `tool_choice`, `messages`, `response_format`, ...) | A shape the chosen Claude model rejects, found before any call. `unsupported_value`: forced `tool_choice` on Sonnet 5.5-5.6, Opus 5.5-5.6, Fable/Mythos 5.1-5.2; a `reasoning_effort` the model does not have; a conversation that does not start with a user turn; an assistant prefill on a model without prefill. `invalid_value`: a JSON schema that cannot be enforced, that is too large, whose `$ref` points outside itself, at nothing or back to itself, or JSON nested too deep (about 250 levels); `NaN`, `Infinity` or `1e999` in a schema, `prediction` or `web_search_options` (refused for every model); replayed tool call arguments that cannot be sent on as JSON (the same numbers, an unpaired surrogate, a number of thousands of digits, very deep nesting) |
| 401 | `missing_api_key`, `invalid_api_key` | No key, an unknown key, or a revoked or expired one |
| 402 | `budget_exceeded` | The call might cost more than the tenant's or key's USD budget has left (see [Budgets](#budgets-402)) |
| 403 | `model_not_allowed` | The key's model allowlist does not include the model (a chat's, or the embedding model on `/v1/embeddings`) |
| 403 | `admin_not_a_tenant`, `admin_required`, `admin_disabled`, `other_tenant`, `open_mode_loopback_only` | An admin or operator token tried a model call; a tenant key called an admin endpoint; no admin token is configured; a tenant asked for another tenant's data (or a provisioning token for a tenant outside its prefix); open mode was reached from off the machine |
| 403 | `insufficient_scope` | A key's scopes do not include the route (`chat`, `embeddings`, `rag`, `mcp`; a chat with a `namespace` needs `rag` too), or an operator token called what it may not |
| 404 | `model_not_found` | No provider here serves the named model (or, under `X-Config-Id`, none the config lists does) |
| 404 | `tool_not_found`, `mcp_disabled` | No MCP tool of that name is registered or granted to the caller's plan; MCP tools are off on this gateway |
| 404 | `routing_config_not_found` | The tenant has no routing config by the `X-Config-Id` name |
| 422 | `routing_config_unusable` | The `X-Config-Id` config lists no target this gateway has (no targets, or only providers or models it does not have): an admin must fix it, so no `Retry-After` |
| 400 | `too_many_messages`, `too_many_tools`, `too_many_content_parts`, `too_many_tool_calls`, `too_many_reasoning_details` | The chat body holds more messages (`INFERROUTE_MAX_CHAT_MESSAGES`, 4,096) or tools (`INFERROUTE_MAX_CHAT_TOOLS`, 1,024), or more content parts, tool calls or reasoning details in all its messages (`INFERROUTE_MAX_CHAT_CONTENT_PARTS`, `_TOOL_CALLS`, `_REASONING_DETAILS`, 4,096 each), than a request may; checked before the body is validated |
| 400 | `too_much_json`, `json_too_deep`, `json_key_too_long`, `schemas_too_large` | The body holds more JSON keys and values than one request may (`INFERROUTE_MAX_JSON_VALUES`, 100,000; embeddings and RAG `INFERROUTE_MAX_JSON_VALUES_EMBEDDINGS`, 350,000; a text of any length counts as one, and the JSON in tool calls' `arguments` counts too), or more than 16 bytes per allowed value outside its strings; nests more than `INFERROUTE_MAX_JSON_DEPTH` (100) levels; has a field name longer than 4,096 bytes (not counting names inside tool calls' `arguments`); or a chat's `tools` and `response_format` are more than `INFERROUTE_MAX_CHAT_SCHEMA_BYTES` (1 MiB) of JSON together. `too_much_json`, `json_too_deep` and `json_key_too_long` are found before the JSON is parsed; `param` names the tool call when its arguments are the cause |
| 408 | `request_timeout` | The body had not arrived within `INFERROUTE_BODY_READ_TIMEOUT_S` (120 s); or a write's body (RAG upsert, feedback, routing config) had not arrived within `INFERROUTE_TENANT_WRITE_DEADLINE_S` (90 s) of the key check; nothing was stored. `Retry-After: 1` |
| 413 | `request_too_large` | The body is larger than the endpoint takes (chat 32 MiB, embeddings and RAG 8 MiB, others 1 MiB; `INFERROUTE_MAX_BODY_BYTES_*`) |
| 429 | `too_many_failed_authentications` | This address failed authentication `INFERROUTE_AUTH_FAILURE_LIMIT` times (20) within the window (60 s); until it ends, only `ir_` keys are checked from it. `Retry-After` gives the seconds |
| 429 | `too_many_unknown_keys` | This address's unknown `ir_` keys cost `INFERROUTE_UNKNOWN_KEY_LIMIT` (300) key-store lookups within `INFERROUTE_AUTH_FAILURE_WINDOW_S`; until the window ends a key this instance does not know is refused without a lookup, except that it reads the key store's list of keys again every 5 s first, so a real key is let in. `Retry-After` is at most 5 |
| 429 | `rate_limit_exceeded` | The tenant's (or key's) request rate; `Retry-After` gives the seconds to wait |
| 403 | `storage_full` | The tenant's RAG documents or feedback take as much of Postgres as they may; `limit_bytes`, `used_bytes` and `needed_bytes` are in the body. Nothing was stored. `X-InferRoute-Billed` is `no`, or `yes` when another upsert took the last room while this one was embedded. Do not retry: delete documents, or ask for a larger plan |
| 429 | `storage_write_limit` | The tenant wrote as much to its RAG store, or as much feedback, within an hour as it may hold; replaced documents count, and what writes that failed had sent. Nothing was stored; `X-InferRoute-Billed` as above; `Retry-After` gives the seconds |
| 429 | `metadata_limit` | The tenant's calls carried too much `metadata` lately (more than 1,024 bytes a call on average, at the rate of its plan or the default one); `Retry-After` gives the seconds, and a call with less goes through at once |
| 429 | `quota_exceeded` | The tenant's or key's daily or monthly token quota has no room left for the call's token bound; `Retry-After` is the seconds until the window short of room resets, or 15 when only the holds of calls still in flight are in the way (`held_by_calls_in_flight: true`: they settle to what they used within seconds). In the body, `retry_at` is that wait as a unix time (read it, or the header); `reset_at` is when the window resets |
| 429 | `rate_limit_exceeded` | Every provider for the request is rate-limited, or was and its wait is not over (then nothing is sent); `Retry-After` is the soonest wait one of them gave, or what is left of it |
| 429 | `tenant_concurrency_limit` | The tenant (or key) already has its plan's calls in flight (`max_in_flight`; unset, one per 20 requests a minute of its rate limit, at least 2 and at most half of `INFERROUTE_GATEWAY_MAX_IN_FLIGHT`: 30 for the default plan), on a model route or an MCP tool call; `Retry-After: 1`. A stream counts until it ends. Or the request bodies of the tenant's calls in flight leave no room for this one in `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT_PER_TENANT` (128 MiB); a body counts for what it takes in memory (twice its size for plain text, three times for an image sent as a data URL, up to six times for text with an emoji, and about 1 KB for each short message or 3 KB for each small tool), and the vectors a call asks for count too (768 bytes each and 5 a number: 2,048 documents are 17 MB, 2,048 inputs of `text-embedding-3-large` 33 MB), and so do the documents a search found, and a reply of over 64 KiB until you have read it. A GET whose reply is over 64 KiB, `/v1/usage` say, gets this too when that reply and those you have not read come to more than the limit. One call alone always fits |
| 429 | `upstream_share_exhausted` | The tenant has used its share of the provider account's rate limit (`INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE`, `INFERROUTE_UPSTREAM_INPUT_TOKENS_PER_MINUTE` or `INFERROUTE_UPSTREAM_OUTPUT_TOKENS_PER_MINUTE`, shared by plan rate limit among the tenants active in the last minute); `Retry-After` is when room frees up |
| 500 | `internal_error` | The gateway itself failed: a bug, or a component it depends on (the RAG store's Redis, say). The message is generic, since the exception's text can name internal hosts; its `X-Request-Id` finds the detail in the logs |
| 502 | `upstream_error`, `schema_validation_failed`, `schema_enforcement_failed`, `schema_check_failed`, `unusable_reply` | Every provider tried failed without running the call (5xx other than an overload, refused connections, an account out of credit, an answer that is not HTTP): billed `no`, unless a gateway bug cut an attempt off (`maybe`); `Retry-After` when one of them gave a wait. Or a reply broke the caller's strict schema, or Claude's own enforcement; or it could not be checked within `INFERROUTE_STRICT_SCHEMA_CHECK_LIMIT_S` (`schema_check_failed`: a pattern in the schema takes too long); or it reported usage and held no usable answer (`unusable_reply`): the provider billed that reply, so the caller is charged it, a usage row `attempt:unusable` records it, and it is not sent to another provider (billed `yes`). The message names the broken rule by its place in the schema, never the value |
| 502 | `upstream_disconnected_maybe_billed` | The connection to the provider dropped while its answer was awaited, or its answer could not be unpacked (its compression was broken or stopped early), or was a 200 that is not JSON, or the reply ended without saying it was finished (no stop reason), which is never passed off as an answer: billed `maybe`, charged and recorded as the 504 below |
| 503 | `provider_overloaded` | Every provider tried is overloaded (Claude's 529, a 503), or overloaded or rate-limited, or was and its wait is not over (then nothing is sent): `Retry-After` is the soonest wait one of them gave, else 1 |
| 503 | `no_provider_available`, `key_registry_unavailable`, `limits_unavailable`, `routing_config_unavailable` | Nothing could be tried: every circuit breaker for the request open (for a tenant whose own calls kept failing or timing out, its own breaker; `Retry-After`: the soonest breaker test), no provider for it that answers its health check (`Retry-After`: the check's interval), or one whose check fails and that has its few calls under way (`Retry-After`: 1), or a store the request depends on is down (`routing_config_unavailable`: the `X-Config-Id` config could not be read, so the request was not routed without it). `limits_unavailable`: a USD cap, a token quota (by default) or a rate limit (when the plan says so) could not be checked, so the call is refused rather than run unmetered; `Retry-After` gives the seconds until Redis is tried again |
| 502, 504 | `tool_may_have_run` | The tool server got an MCP tool call and gave no answer that could be used: the connection dropped, a proxy answered with an error of its own, or what the client library asks after a result failed (502), or the call's deadline passed or the gateway stopped (504). The tool may have run, so no other replica was asked, and `x-should-retry: false` tells the SDKs not to call it again. Billed `no`: a tool call is never charged |
| 429, 503 | `tool_may_have_run` | The tool ran, and its result was dropped: the tenant's calls in flight (429), or everyone's (503), hold as much memory as they may (`INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT_PER_TENANT`, `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT`). `x-should-retry: false`, and no `Retry-After`: calling it again runs it again |
| 503 | `tool_unavailable` | Every replica's circuit breaker for the MCP tool is open (after this tenant's own calls went unanswered, or several tenants' did); nothing was sent. `Retry-After` is the soonest test |
| 503 | `schema_check_unavailable` | The gateway could not start the process that checks strict schemas, or none came free within 5 s. Nothing was sent; `Retry-After: 1` |
| 503 | `gateway_overloaded` | The gateway itself is full: `INFERROUTE_GATEWAY_MAX_IN_FLIGHT` (512) calls in flight in this process, the last 32 of them kept for tenants with at most one call in flight, or the tenant's request bodies, counted as above, take more than three times what is still free of `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT` (320 MiB; a body that counts for 256 KiB or less is never refused for this, unless the tenant's unread replies alone take that much, nor is the only one), or a large reply to a GET and the tenant's other unread replies would take more than they leave free of it, or the provider, the MCP tool's server or the embeddings API already has all the calls one may have (`INFERROUTE_PROVIDER_IN_FLIGHT_SHARE`: 360 for a tenant with several calls in flight; fewer when it looks hung) and nothing else can take the call, or no connection to the provider came free in time, or none to Postgres for a write (RAG upsert, feedback, routing config: 5 s; an upsert waits longer), or the process has as many files and connections open as the operating system lets it. Nothing was sent to a model and nothing stored, though an upsert's embeddings are paid for by then; `Retry-After: 1`. Counted in `inferroute_gateway_overloaded_total` by cause |
| 503 | `gateway_stopping` | The gateway is stopping (a deploy, a restart) and ended the call, or its body's upload, before any provider or tool had it. Billed `no`, `Retry-After: 1`: send it again |
| 504 | `gateway_stopped_maybe_billed` | The gateway stopped while a provider had the call, `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S` after its drain. Billed `maybe`, charged and recorded as `upstream_timeout_maybe_billed`, with `x-should-retry: false` |
| 504 | `gateway_stopped` | The gateway stopped while the request waited for one of its own stores, so part of it may have been done (an upsert stored). `X-InferRoute-Billed` says what is known; `x-should-retry: false` |
| 504 | `write_deadline_exceeded` | A write (RAG upsert, feedback, routing config) had not finished its embedding call and store write within `INFERROUTE_TENANT_WRITE_DEADLINE_S` (90 s) of the key check. It was abandoned and its transaction rolled back (a COMMIT already sent in the last instant may still have landed; an upsert retried replaces by id). `Retry-After: 5` |
| 504 | `request_deadline_exceeded` | The call's deadline (`X-Request-Timeout`, else `INFERROUTE_REQUEST_DEADLINE_S`) passed with nothing sent, or with every request sent answered with an error status (a 503, a 429: not billed): billed `no`. While a request that went out may have been billed, the deadline's 504 is `upstream_timeout_maybe_billed` |
| 504 | `upstream_timeout_maybe_billed` | The provider took the request and did not answer before its read timeout, or sent nothing but signs of life (pings, comments) for twice as long, or did not answer before the call's deadline (a connection dropped while waiting is a 502). Billed `maybe`. It may still run the call and bill it, so the request is not sent to another provider. A capped tenant is charged the attempt's cost bound, a token quota counts the tokens the attempt held, and the attempt leaves a usage row with `cost_status: "unknown"`. A kept connection that the server closed as the request arrived (before any byte of answer, head included, and within 0.25 s of the request going out) never had its request read, so the request is sent again, once (`inferroute_requests_resent_total`). A later close may follow a run: it is a 502, charged and recorded the same way |

#### Outages

What a caller gets while something the gateway depends on is away, slow or failing. Each row has a test that takes the thing away under real requests (`tests/chaos/`):

| Outage | What a caller gets |
|---|---|
| Redis down | A tenant with a USD cap: 503 `limits_unavailable`, with `Retry-After` until Redis is tried again. A token quota refuses the same way (the default), unless the plan sets `"quota_on_outage": "local"`. A rate limit counts in each gateway process (the default), unless the plan sets `"rate_limit_on_outage": "closed"`, which refuses. Everything else is served |
| Redis hung | The same answers as Redis down, but slower at first: until the breaker opens, each Redis step a request takes (the rate limit, the token quota, a cache read or write, then the USD cap or the quota's settle after the reply) waits the 1 s command timeout. The breaker is one per Redis server, shared by the limits and the caches, and opens after 3 failures in a row wherever they happen, so a request waits about 3 s at most before its provider call. The time the gateway's own event loop was late is not Redis's: a connect, a reply and a USD hold get it on top of their timeout, up to 3 s. A timeout past that does not count when the loop was on time for less than half of it: then the process is short of CPU, not Redis (`inferroute_redis_late_loop_timeouts_total`). That one check still fails, and a cap refuses as above. Once Redis has answered nothing at all for two cooldowns (10 s) such timeouts count too, so on an overloaded instance the slow stretch lasts that long, or a few seconds longer. Then no request waits on that Redis until the 5 s cooldown ends; then one command at a time tries it again, for one more timeout (it can be the settle of a call that outlasted the cooldown). A ledger Redis of its own (`INFERROUTE_LEDGER_REDIS_URL`) has a breaker of its own; for one server under both settings, write the same host name in both URLs, or each name gets its own breaker |
| Redis flushed or restarted empty | A capped tenant's ledger, and a tenant's or key's token quota, are rebuilt from usage_log before the next call is checked, so the cap still holds: 402 `budget_exceeded` at the cap, with the charges usage_log records, and 429 `quota_exceeded` at the quota. With Postgres away too, a budget refuses (503) and a quota counts from what Redis has |
| Postgres down | Calls are served. Each usage row waits in the local outbox and is written once when Postgres is back. With the Postgres key store, a key Postgres vouched for in the last `INFERROUTE_KEY_CACHE_STALE_S` (10 minutes) keeps working on that instance for chat, embeddings and the model list, with the plan it had; any other key, and those keys' other calls, get 503 `key_registry_unavailable`. `/v1/health/ready` stays 200 for that long, less the 30 s key cache, while the outbox's disk has room |
| Postgres slow | Calls are served as usual: a reply does not wait for Postgres. Its usage row waits in the local outbox and is written once when Postgres takes it. One exception: the first call of a tenant or limited key whose token quota this Redis does not have whole (new to it, or lost) reads usage_log first. It waits at most 5 s, then is counted from what Redis has, and usage_log is asked again 30 s later |
| A provider erroring | 502 `upstream_error` once every provider for the request failed. After 5 failures in a row a tenant's own breaker for that provider opens, or, with failures of at least two tenants, the one everybody shares: 503 `no_provider_available`, with nothing sent to it, until its cooldown ends and a test call that works closes it again |
| A provider timing out | 504 `upstream_error` after the read timeout, or after twice that when it sends signs of life and nothing else. The request is not sent to another provider; a capped tenant is charged the attempt's bound, and it leaves a usage row with `cost_status` `unknown`. The timeouts count on the breakers as the errors above do. A stream that begins and then stalls ends as the row below says, after the same wait |
| A provider cutting a stream off | The stream ends with an error event (code `upstream_error`) and no `[DONE]`; it is not sent again. The call is charged (a capped tenant: its whole bound, however little of the reply came) and leaves a usage row |

#### Streaming

`"stream": true` answers `text/event-stream` in OpenAI's chunk format (shortened here):

```
data: {"id":"msg_01XF...","object":"chat.completion.chunk","created":1798154064,"model":"claude-sonnet-5-5","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":null}

data: {"id":"msg_01XF...",...,"choices":[{"index":0,"delta":{"content":"TCP delivers bytes in order."},"finish_reason":null}],"usage":null}

data: {"id":"msg_01XF...",...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}

data: {"id":"msg_01XF...",...,"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":9,"total_tokens":51,"prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":0}},"cost_usd":0.000174,"x_routing":{"provider":"anthropic","model":"claude-sonnet-5-5",...,"cache_status":"bypass",...,"time_to_first_token_ms":312.5}}

data: [DONE]
```

- Tool calls stream as `delta.tool_calls` pieces: the first for each call carries its `index`, `id`, `type` and function `name`; the rest carry more `arguments`.
- Claude's thinking arrives whole, as one `delta.reasoning_details` chunk before the tool calls, once the reply is finished.
- Chunks name the model the reply started with; from the finish chunk on, they name the model that answered (they differ when a Claude server-side fallback took over part-way).
- The usage chunk (`choices: []`, with `usage`, `cost_usd` and `x_routing`) is sent only with `"stream_options": {"include_usage": true}`, and then every other chunk has `"usage": null`, as OpenAI's do.
- A failure before the first chunk gets its normal status and error body. After it, the status line has already said 200, so the error arrives as `data: {"error": {...}}` and the stream ends without `[DONE]`. A provider that sends its finish reason and token count and then neither `[DONE]` nor the end of the stream is waited for 2 s; the answer is whole, so yours ends as usual. A stream cut off part-way says `stream_cut_off_maybe_billed`, with `"billed": "maybe"` in the error object; one the gateway ended because it was stopping says `gateway_stopped_maybe_billed`.
- While no chunk is ready (Claude thinking, a tool call being written), the stream sends an SSE comment, `: keep-alive`, every `INFERROUTE_STREAM_KEEPALIVE_S` (15 s), so a proxy that closes idle connections does not cut it. Every SSE client skips comment lines.
- The call's deadline holds until the stream's reply starts; from then the stream may run `INFERROUTE_STREAM_MAX_S` (1800 s) from the request's arrival, and is ended with `stream_cut_off_maybe_billed` past it.
- A client that leaves mid-stream no longer ends the provider's stream: the provider bills the whole reply anyway, so the gateway reads it to its end and bills the usage the provider reports (`INFERROUTE_FINISH_AFTER_CLIENT_LEAVES`). A plain call whose client leaves is finished the same way once its request has gone out to a provider, within its deadline; one not yet sent is cancelled, and nothing is billed.
- What a stream sends is the reply's text. If a Claude server-side fallback takes over part-way and its reply leaves out text already streamed (the declined block closes `incomplete`), the stream ends with an error event, code `streamed_text_withdrawn`, instead of finishing with text that is not the reply: discard what arrived, and retry, or send the request without `stream`.
- Streams skip the response cache, and are metered like any call: budget hold, token quota, usage row. A stream that breaks off before the provider reports its usage has an unknown cost, so a capped tenant is charged the whole reservation.

### GET /v1/models

OpenAI's model list, with what InferRoute knows besides. One entry:

```json
{
  "id": "claude-haiku-5-5",
  "object": "model",
  "created": 0,
  "owned_by": "anthropic",
  "provider": "anthropic",
  "providers": ["anthropic"],
  "pricing": {
    "currency": "USD",
    "unit": "per_million_tokens",
    "input": 0.1,
    "output": 0.5,
    "cache_read": 0.01,
    "cache_write": 0.125,
    "cache_write_ttl": "5m",
    "tiers": [
      {"above_prompt_tokens": 100000, "input": 0.5, "output": 2.5, "cache_read": 0.05, "cache_write": 0.625}
    ]
  },
  "context_window": 1000000,
  "max_output_tokens": 128000,
  "capabilities": {"tools": true, "json_schema": true, "vision": true, "streaming": true}
}
```

The listing holds each provider's default model and every model in the price table its name patterns match. Prices come from the same table that bills the calls, and a value nobody has published is `null`. A key with a model allowlist sees only the models it may call.

### Auth and keys

- **`auth_mode` "keys"** (the default). Every call sends `Authorization: Bearer ir_...` (`ir_` and 43 more characters). A key belongs to one tenant, and the registry keeps only its SHA-256 hash: in a JSON file by default, in Postgres with `INFERROUTE_KEY_STORE=postgres` (the production choice: the JSON file is refused unless the gateway binds a loopback address). A key may carry its own limits, a model allowlist, scopes and an expiry. Each instance reuses a lookup for `INFERROUTE_KEY_CACHE_TTL_S` (30 s): a revocation or rotation through the admin API applies at once on that instance, and on the others within 30 s, or, on an instance that cannot reach the key store, within `INFERROUTE_KEY_CACHE_STALE_S` (10 minutes: the time it goes on serving the keys it knows). An expiry applies on the second everywhere.
- **`auth_mode` "open"**, for local development. Any bearer string is accepted and names its own tenant. Served only to callers on this machine: a request that arrived on another interface, came from another address, carries proxy headers, names a foreign host, or comes from a web page not in `INFERROUTE_CORS_ALLOW_ORIGINS` gets a 403 `open_mode_loopback_only` that says which. The startup refuses open mode off loopback and with CORS `*`.
- **The tenant secret** (`INFERROUTE_TENANT_ID_SECRET`) turns tenant names into the opaque IDs that budgets, quotas, metrics and usage rows are keyed by. Keys mode refuses to start with the development default, and with one under 32 characters (`INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT=true` keeps a short one that keys were already issued under: OPERATIONS.md). Set it before issuing keys and never change it: a new secret starts every tenant afresh.
- **The admin token** (`INFERROUTE_ADMIN_TOKEN`, sent as the bearer) manages keys and tenant plans, in either mode. It is the break-glass token: keep it out of products' environments, and give a product (distribution-os) a provisioning token instead. It is not a tenant, so it cannot make model calls. When it is unset, the admin endpoints refuse every request; one shorter than 32 characters is refused at startup.
- **Provisioning tokens** (`irp_...`, issued by the admin: `POST /v1/admin/provisioning-tokens`) create tenants and keys, and revoke and rotate keys, for tenants whose names start with the token's `tenant_prefix` only. They never set a tenant's caps, delete a tenant or read a tenant's documents or usage, and they are not tenants. Only their hash is stored.
- **The read-only admin token** (`INFERROUTE_ADMIN_READONLY_TOKEN`, at least 32 characters, not the admin token, and only with the admin token set: without it every admin surface is off) reads what the admin reads (the admin `GET`s, every tenant's usage, feedback and routing configs, the A/B stats) and changes nothing.
- **The metrics token** (`INFERROUTE_METRICS_TOKEN`) is what a Prometheus scrape of `/metrics` sends (the admin token works too; a tenant key never does). Open mode lets a local caller scrape without it, but not the Prometheus container. See `prometheus.yml`.
- **Failed authentications are throttled** per client address: after `INFERROUTE_AUTH_FAILURE_LIMIT` (20) in `INFERROUTE_AUTH_FAILURE_WINDOW_S` (60 s), the address gets 429 `too_many_failed_authentications` for anything but an `ir_` key until the window ends, so the admin and metrics tokens cannot be guessed online, while real keys behind the same NAT keep working. `inferroute_auth_failures_total` counts the refusals by reason.
- **Made-up `ir_` keys are throttled too**, on a limit of their own: after `INFERROUTE_UNKNOWN_KEY_LIMIT` (300) key-store lookups for unknown keys from one address in the same window (each counted before it is made, so keys sent at once cannot slip past), a key this instance does not know gets a 429 `too_many_unknown_keys` without a lookup until the window ends. Each instance learns the hashes of the keys in the store when it starts, and again (at most every 5 s) before it refuses one, so a real key is not locked out by other people's junk behind the same address, also right after a deploy. A repeated unknown key is answered 401 from its cache entry and not counted again. A key it has seen exist keeps working, plan changes included, and unknown keys have a lookup cache of their own, so a flood never pushes a real key out. Calls of one key made at once share one lookup, so a burst of one key after a restart costs one lookup and one count, and is refused only when its address is already over the limit. The counts are per process.
- **Each tenant has an upstream ID** (`u_` and 32 hex characters, a keyed hash of its tenant ID with `INFERROUTE_UPSTREAM_ID_SECRET`, or the tenant secret when that is unset). Providers are told it on every call (Claude's `metadata.user_id`, OpenAI's `user`), and so are MCP tool servers, so the provider can act on one abusive tenant rather than suspend the gateway's account. It is never the tenant's name, its key or the tenant ID the gateway's metrics carry; a caller's own `user` and `safety_identifier` are not sent on.
- **Claude's prompt cache is split by tenant in keys mode** (default taken 2026-12-26, owner to confirm), and shared in open mode. Claude keeps one cache per workspace, and every tenant's calls use the gateway's, so in a shared cache a reply's `cached_tokens` (and its lower `cost_usd`) can tell one tenant that another sent the very same long prefix in the last few minutes; to learn anything it must guess that whole prefix exactly. Split, every Claude prompt opens with a short block (about 90 characters) naming the tenant's upstream ID, so no two tenants share a cache entry. The cost: a prefix that several tenants send is written to the cache once per tenant (a cache write costs 1.25x the input rate) instead of once for all. `INFERROUTE_ANTHROPIC_CACHE_PER_TENANT=false` shares it again: right where every tenant is your own. OpenAI caches long prefixes per organization in the same way, and this setting does not change that.

From a shell (the CLI asks for the admin token, or reads it from stdin with `--admin-token-stdin`; it never takes it as an argument, where `ps` and shell history would keep it):

```bash
python -m app.admin keys create --tenant acme --name "video-studio prod" --monthly-usd 50 --models "claude-*"
python -m app.admin keys list --tenant acme
python -m app.admin keys revoke key_0123456789abcdef
python -m app.admin keys rotate key_0123456789abcdef --grace-s 3600
python -m app.admin tenants set acme --monthly-usd 500 --rpm 600
python -m app.admin tenants list
python -m app.admin ledger reset acme --dry-run
```

Or over HTTP:

```bash
curl -X POST http://localhost:8070/v1/admin/keys \
  -H "Authorization: Bearer $INFERROUTE_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"tenant": "acme", "name": "video-studio prod", "limits": {"monthly_usd": 50}}'
```

```json
{
  "key": "ir_...",
  "note": "Store this key now: it is not kept and cannot be shown again.",
  "key_id": "key_3751354b44358768",
  "tenant": "acme",
  "name": "video-studio prod",
  "created_at": "2026-12-24T23:14:24.861088+00:00",
  "revoked_at": null,
  "limits": {"monthly_usd": 50.0},
  "allowed_models": [],
  "tenant_id": "t_b9c60d52b182614a"
}
```

**Limits** sit on a tenant's plan (shared by all its keys) or on one key: `requests_per_minute`, `daily_tokens`, `monthly_tokens`, `daily_usd`, `monthly_usd`, and what the rate limit and the token quota do while Redis is away: `rate_limit_on_outage` and `quota_on_outage`, `"local"` or `"closed"` (Budgets, below), and `mcp_tools`, the MCP tools it may call (names or globs; on a key it can only narrow the plan's; stored beside the other limits, so versions that predate it still read the key store). `rag_storage_bytes` is a plan's only: what its RAG documents may take of Postgres, and what may be written of them in an hour. A limit the plan leaves unset takes the gateway's default: 1M tokens a day and 10M a month (`INFERROUTE_QUOTA_*`), no USD cap unless `INFERROUTE_BUDGET_DEFAULT_*_USD` sets one, and a request bucket of 100 that refills at 10 per second, and 1 GiB of RAG documents. A key's own limits apply on top of its tenant's.

**The semantic cache** is switched on in the same place, on a plan only: `semantic_cache`, `true` or `false` (unset: off). `PUT /v1/admin/tenants/acme` with `{"limits": {"monthly_usd": 500, "semantic_cache": true}}`, or `python -m app.admin tenants set acme --monthly-usd 500 --semantic-cache` (`--rag-storage-bytes N` for the limit above). Both replace the whole plan, so a later change that leaves it out turns it off again. `tenants set` has no flag for `mcp_tools` and unsets it: use the `PUT` for a plan that has some.

### Budgets (402)

A tenant or key with a USD cap cannot spend past it, however many calls are in flight:

1. Before any provider is called, InferRoute reserves an upper bound of what the call can cost: its input at one token per UTF-8 byte of the request as JSON, every field that goes to a provider included (no byte-level tokenizer makes more, whatever the text: base64, CJK, emoji), capped at the model's context window, plus its output cap (`max_tokens`, else the cap InferRoute sends the provider) and, for OpenAI, the text of a `prediction` (what the answer does not use of it bills as output), priced at the dearest model that might answer, in the dearest region it might run in (Claude's `inference_geo: "us"` costs 1.1x), with a Claude server-side fallback counted as a second attempt. One Redis Lua script checks every cap the call falls under (tenant and key, month and day) and holds the amount in all of them, or in none. Context that RAG adds is covered by a second hold before the call, and is capped at `INFERROUTE_RAG_MAX_CONTEXT_BYTES` (64 KiB).
2. After the call, the hold settles at the true cost and gives the rest back. A call that runs past the end of a day or month is charged to the one it ends in, where its usage row is dated; the hold is given back in the one it was taken in. (Token quotas count such a call in the day and month it began in.) It is released in full when no provider ran the call: an error or a cancellation before the request reached one, or an error answer from the provider (a 4xx or 5xx, a 429 included). An attempt the provider billed, or may have, is charged instead: its bound when the request went out and no answer came (a read timeout, a connection dropped while the reply was awaited, a cancel while the provider had it), and the reply's true cost when a reply came that the caller must not or did not get (it broke the caller's strict schema, or the request was cancelled while the gateway cached it). A 200 whose answer cannot be used is charged as well, and not sent to another provider: at the usage it reports (no choices, a broken tool call), or at the bound when nothing says what it cost (a body that is not JSON or whose compression is broken, a stream that breaks before its first readable chunk, a Claude stream without its last event). A 200 that is a JSON object with neither a choice nor a token count is the one that costs nothing: there is no sign that a model ran, so the call goes to the next provider (or, with none, is a 502 billed `no`). A cancel that lands while the gateway settles the hold, after the reply is in hand, can cut the settle off: the settle is then run again in the background (step 3). A stream the client left part-way is charged an estimate from its request and the bytes it relayed, never nothing. A stream the provider broke off, or began and then left silent until it was given up, takes its whole bound from a cap, though the caller may have had one word of it: the provider never says what it cost ($0.08 for the call in the example below). Its hold counts against the cap while it waits, too. So a provider that stalls can empty a small cap in the two to four minutes before the first of its streams is given up and its breaker opens; after that hardly any are sent ("Why per-provider circuit breakers?", above).
3. A reserve or a settle Redis did not answer is closed again in the background once Redis answers, and only once: a refused call's hold is given back, a served call's is settled at its true cost. A hold whose settle never arrives (the instance crashed, or stopped before Redis was back) is charged in full when it expires (`INFERROUTE_BUDGET_RESERVATION_TTL_S`), not forgotten: the call may well have been billed, and forgetting it would let the next calls past the cap.
4. usage_log is the record of truth. When Redis has lost a tenant's ledger (a FLUSHALL, a restart without its append-only file, an evicted key), the next capped call rebuilds it from usage_log before it is checked: the spend becomes the larger of the two. A rollback (a restore from an older snapshot, a failover to a replica that lagged) leaves no key missing, so only the nightly reconcile below raises what it lost. Each night (`INFERROUTE_BUDGET_RECONCILE_HOUR_UTC`, 3) one instance compares every ledger with usage_log, raises any that is below it, and reports both directions in `inferroute_budget_ledger_drift_usd`. The ledger may be above the log on purpose: unknown costs are charged at their bound. Nothing lowers a ledger by itself: `python -m app.admin ledger reset <tenant>` sets a tenant's ledgers and token quotas to usage_log plus the holds of calls still running, and leaves an audit entry.

A call that does not fit is refused with a 402, which clients do not retry (nothing changes before the period resets):

```json
{
  "error": {
    "message": "Budget exceeded: this request can cost up to $0.080185, and the tenant's monthly budget of $0.05 has $0.049680 left ($0.000320 spent, $0.000000 held by calls in flight). It resets at 2027-01-01T00:00:00+00:00.",
    "type": "insufficient_quota",
    "param": null,
    "code": "budget_exceeded",
    "scope": "tenant",
    "period": "month",
    "cap_usd": 0.05,
    "spent_usd": 0.00032,
    "reserved_usd": 0.0,
    "requested_usd": 0.080185,
    "resets_at": 1798761600
  },
  "detail": "Budget exceeded: this request can cost up to $0.080185, ..."
}
```

That call asked Claude Sonnet 5.5 for up to 4,000 output tokens: $0.04, plus the same again for the server-side fallback to Claude Sonnet 5 that may also bill. Set `max_tokens`, because the bound is pessimistic on purpose. A capped tenant that names a model with no known price, or asks for a web search, gets 400 `model_price_unknown`, and while the budget store (Redis) is down, or its ledger must be rebuilt and Postgres is down too, it gets 503 `limits_unavailable` with a `Retry-After`. Uncapped tenants never wait on the store; their spend is still recorded.

**While Redis is away.** The ledger, the token quotas and the rate buckets live on a Redis of their own (`INFERROUTE_LEDGER_REDIS_URL`; unset, the main Redis, with a warning). In keys mode the gateway will not start unless that Redis has `appendonly yes` and `maxmemory-policy noeviction` (or `INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK=true`, for a managed Redis that hides `CONFIG`). Every Redis client waits at most 0.5 s to connect and 1 s for an answer, and after 3 failures in a row stops asking for 5 s. Meanwhile a USD cap refuses (503 `limits_unavailable`), a token quota refuses too unless the plan sets `"quota_on_outage": "local"`, and a rate limit counts in each gateway process unless the plan sets `"rate_limit_on_outage": "closed"`. A limit counted locally holds per process: with N processes, up to N times looser.

### GET /v1/usage

What a tenant used and spent, over any range of days:

```
GET /v1/usage?start=2026-12-01&end=2026-12-25&group_by=metadata.campaign
```

- `start`, `end`: UTC dates, both included; by default, this month so far. At most 366 days.
- `group_by`: `day` (the default), `model`, `provider`, `key`, or `metadata.<key>` for any metadata key the calls carried.
- A tenant's key sees only that tenant. The admin token names one with `tenant=<name>`.
- An answer lists at most 1,000 groups, in the order of their keys, the calls without the metadata key last. `has_more` is `true` when there are others: ask again with `after=<the last group's key>`. `totals` count every group, whichever page is asked for.
- A caller's reads run one at a time. One that has waited 5 s for the caller's earlier ones is a 429 `tenant_concurrency_limit` with `Retry-After: 1`.
- `usage_store` is `"unavailable"`, with `totals` and `groups` null, when Postgres is down, when it needs more than 10 s for the answer (ask for fewer days), or when other callers' reads left no place in time (5 s, and 10 s more for a read that takes over 1 s itself).
- `storage.rag` is what the tenant's RAG documents take of Postgres, and may take. `used_bytes` is `null` when Postgres did not answer.
- A budget's period can end above its cap by what was in flight at its start: a call counts in the day and month it ends in, and one begun before midnight was held against the period before.

```json
{
  "tenant_id": "t_b9c60d52b182614a",
  "tenant": "acme",
  "start": "2026-12-01",
  "end": "2026-12-25",
  "group_by": "metadata.campaign",
  "totals": {
    "requests": 12, "cache_hits": 3, "input_tokens": 48200, "output_tokens": 3900,
    "cache_read_tokens": 30000, "cache_write_tokens": 4000, "unpriced_requests": 0, "cost_usd": 0.0731
  },
  "groups": [
    {
      "key": "launch", "requests": 12, "cache_hits": 3, "input_tokens": 48200, "output_tokens": 3900,
      "cache_read_tokens": 30000, "cache_write_tokens": 4000, "unpriced_requests": 0, "cost_usd": 0.0731
    }
  ],
  "has_more": false,
  "budget": {
    "month": {"cap_usd": 50.0, "spent_usd": 0.0731, "reserved_usd": 0.0, "remaining_usd": 49.9269, "resets_at": 1798761600},
    "day": {"cap_usd": null, "spent_usd": 0.0102, "reserved_usd": 0.0, "remaining_usd": null, "resets_at": 1798156800}
  },
  "daily": {"used": 6800, "limit": 1000000, "remaining": 993200},
  "monthly": {"used": 52100, "limit": 10000000, "remaining": 9947900},
  "reset_at": 1798156799,
  "storage": {"rag": {"used_bytes": 20971520, "limit_bytes": 1073741824}}
}
```

Tokens count billed calls only: cache hits are counted in `cache_hits` and cost nothing. `cost_usd` sums the calls whose price was known, and `unpriced_requests` counts the others, so a non-zero count means the cost is a lower bound. `budget` is the live USD ledger; `daily`, `monthly` and `reset_at` are the token quota, which is reserved before each call (its input plus its output cap) and corrected to the tokens used after it, so concurrent calls cannot overrun it.

The rows live in Postgres. While it is down, or takes more than 10 s to sum the range, the reply still comes (200) with `"usage_store": "unavailable"` and `totals`, `groups` and `has_more` null; the budget and quota (Redis) are live as ever. No row is lost meanwhile: every row goes first to a local outbox (beside `INFERROUTE_USAGE_OUTBOX_PATH`, as `<path>.v3`, shared by the workers of one gateway, fsynced) with the time it was made, and a background writer puts it in usage_log in batches (`INFERROUTE_USAGE_BATCH_MAX_ROWS`, `INFERROUTE_USAGE_BATCH_MAX_WAIT_MS`), so a slow or absent Postgres never holds a reply; rows wait there until Postgres takes them again (`inferroute_usage_rows_spooled_total`, `_replayed_total`, `_written_total`, `_dropped_total`, and the `inferroute_usage_outbox_rows` gauge). A call that several models billed for (a server-side fallback) is a row per model, counted once in `requests`; the gateway's own calls (the classifier, the semantic cache's embeddings, shadow traffic) are rows with purpose `gateway_internal`, left out of a tenant's totals unless `INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS` is on. Costs are stored to 10 decimals in `cost_usd_exact`; an older table's `cost_usd` keeps its 6, and readers take `COALESCE(cost_usd_exact, cost_usd)`.

### Settings

Every setting is an environment variable with the `INFERROUTE_` prefix (or a line in `.env`), defined in `app/core/config.py`. The ones that shape the API:

| Area | Settings (default) |
|---|---|
| Serving | `GATEWAY_HOST` (`127.0.0.1`), `GATEWAY_PORT` (`8070`), `SHUTDOWN_DRAIN_S` (`5`: after SIGTERM, health is a 503 while requests are still served) and `GRACEFUL_SHUTDOWN_TIMEOUT_S` (`30`: then, for requests in flight; the gateway ends those still running after it), both for `python -m app.serve`, `CORS_ALLOW_ORIGINS` (empty: no browser origin may call), `TENANT_ID_SECRET` (keys mode refuses the default and fewer than 32 characters; set it once, before issuing keys), `TENANT_ID_SECRET_ALLOW_SHORT` (`false`: only for a deployment that already issued keys under a shorter one), `MAX_BODY_BYTES_CHAT` (32 MiB), `MAX_BODY_BYTES_EMBEDDINGS` (8 MiB), `MAX_BODY_BYTES_DEFAULT` (1 MiB), `MAX_JSON_VALUES` (`100000`), `MAX_JSON_VALUES_EMBEDDINGS` (`350000`), `MAX_JSON_DEPTH` (`100`), `MAX_CHAT_SCHEMA_BYTES` (1 MiB), `MAX_BODY_BYTES_IN_FLIGHT_PER_TENANT` (128 MiB) and `MAX_BODY_BYTES_IN_FLIGHT` (320 MiB per process, of which one tenant holds at most three times what is still free), both of memory, with embeddings, tool results, found documents and unread replies in them (raise the second with the instance's), `BODY_READ_TIMEOUT_S` (`120`: how long a body may take to arrive; and a client that takes nothing at all of a reply of over 64 KiB for that long, up to twice, loses its connection, unless the reply is an event stream), `TRUSTED_PROXIES` (empty: this machine, or `FORWARDED_ALLOW_IPS`; the load balancer's addresses or networks, whose `X-Forwarded-For` names the caller) |
| Auth | `AUTH_MODE` (`keys`), `ADMIN_TOKEN` (empty: admin endpoints off; at least 32 characters), `METRICS_TOKEN` (empty: only the admin token may scrape), `AUTH_FAILURE_LIMIT` (`20`) per `AUTH_FAILURE_WINDOW_S` (`60`), `UNKNOWN_KEY_LIMIT` (`300` per that window), `UPSTREAM_ID_SECRET` (empty: derived from the tenant secret), `OPEN_MODE_ALLOWED_HOSTS` (`localhost,127.0.0.1,::1`), `KEY_STORE` (`json`, refused off loopback; `postgres` in production), `KEY_STORE_PATH` (`.inferroute/keys.json`), `KEY_CACHE_TTL_S` (`30`), `KEY_CACHE_STALE_S` (`600`: how long a known key works while the key store is away), `TENANT_WRITE_DEADLINE_S` (`90`: the most a write a key lets in may take, body included), `ADMIN_READONLY_TOKEN` (empty: no read-only admin), `KEY_ROTATION_GRACE_S` (`86400`), `USAGE_RETENTION_DAYS` (`400`; `0` keeps every usage row; otherwise at least `62`) |
| Providers | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` (`claude-sonnet-5-5`, the premium tier), `ANTHROPIC_CHEAP_MODEL` (empty: no cheap Claude tier), `OPENAI_API_KEY`, `GROQ_API_KEY`, `VLLM_BASE_URL`, `VLLM_REPLICA_URLS`. A hosted provider is registered only when its key is set; vLLM always is. `ROUTING_MEDIUM_TIER` (`cheap`; or `standard`, `premium`): where `"auto"` sends a prompt the classifier calls medium |
| Models served | `OPENAI_DEFAULT_MODEL` (`gpt-4o-mini`) and `OPENAI_MODELS` (`gpt-*,chatgpt-*,o1*,o3*,o4*`), likewise `GROQ_*` and `VLLM_*`. Anthropic serves `claude-*` |
| Claude requests | `ANTHROPIC_PROMPT_CACHING` (`true`), `ANTHROPIC_CACHE_PER_TENANT` (unset: tenants share no cache entry in keys mode, and do in open mode), `ANTHROPIC_REFUSAL_FALLBACKS` (`true`: server-side fallbacks on the models that offer them), `ANTHROPIC_DEFAULT_MAX_TOKENS` (`16000`) |
| USD budgets | `BUDGET_ENABLED` (`true`), `BUDGET_DEFAULT_MONTHLY_USD` and `BUDGET_DEFAULT_DAILY_USD` (none), `BUDGET_RESERVATION_TTL_S` (`900`), `BUDGET_STORE_TIMEOUT_S` (`2.0`), `BUDGET_BYTES_PER_TOKEN` (`1.0`, and no more), `BUDGET_TOKENS_PER_IMAGE` (`5000`), `BUDGET_ASSUMED_OUTPUT_TOKENS` (`16384`), `LEDGER_REDIS_URL` (empty: `REDIS_URL`), `LEDGER_REDIS_SKIP_CONFIG_CHECK` (`false`), `BUDGET_RECONCILE_ENABLED` (`true`) at `BUDGET_RECONCILE_HOUR_UTC` (`3`) |
| Rate limits and quotas | `RATE_LIMIT_ENABLED` (`true`), `RATE_LIMIT_CAPACITY` (`100`), `RATE_LIMIT_REFILL_RATE` (`10.0` per second), `QUOTA_ENABLED` (`true`), `QUOTA_DAILY_TOKEN_LIMIT` (`1000000`), `QUOTA_MONTHLY_TOKEN_LIMIT` (`10000000`), `RATE_LIMIT_ON_STORE_OUTAGE` (`local`) and `QUOTA_ON_STORE_OUTAGE` (`closed`) for plans that choose neither |
| Cache | `CACHE_ENABLED` (`true`), `CACHE_TTL_SECONDS` (`3600`), `CACHE_SIMILARITY_THRESHOLD` (`0.95`), `CACHE_EMBEDDING_MODEL` (`text-embedding-3-small`). The semantic cache serves only tenants whose plan opts in; `CACHE_SEMANTIC_MAX_CHARS` (`2000`) is the longest question it takes, and `CACHE_SEMANTIC_MAX_ENTRIES` (`200`) the answers it keeps per partition. It embeds with OpenAI when `OPENAI_API_KEY` is set, or with `CACHE_EMBEDDING_BASE_URL` (and its own `CACHE_EMBEDDING_API_KEY`); with neither it is off and the exact cache stays on. An embedding waits at most `CACHE_EMBEDDING_TIMEOUT_S` (`2.0`), and the write after a reply runs in the background |
| Usage and RAG | `USAGE_OUTBOX_PATH` (`.inferroute/usage_outbox.jsonl`; keys mode does not start when it cannot write there), `USAGE_OUTBOX_MIN_FREE_BYTES` (256 MiB: with less disk free, an instance without Postgres, or whose rows wait, is not ready), `RAG_MAX_CONTEXT_BYTES` (64 KiB), `EMBEDDING_MAX_INPUTS` (`2048`), `EMBEDDING_MAX_INPUT_BYTES` (32 KiB), `RAG_MEMORY_MAX_BYTES` (128 MiB: all tenants' documents together in each process's memory), `RAG_MEMORY_MAX_DOCUMENTS_PER_TENANT` (`2000`) and `RAG_MEMORY_MAX_BYTES_PER_TENANT` (64 MiB; never more than nine tenths of the limit for all) of it for one tenant, `RAG_WARM_MAX_BYTES` (128 MiB: what the start loads of it; `0` loads none), `RAG_STORAGE_MAX_BYTES_PER_TENANT` (1 GiB: what one tenant's documents may take of Postgres, and what it may write of them in an hour, unless its plan says), `FEEDBACK_MAX_BYTES_PER_TENANT` (256 MiB of Postgres), `FEEDBACK_MEMORY_MAX_ENTRIES` (`1000`), `FEEDBACK_MAX_COMMENT_CHARS` (`2000`) |
| Timeouts and deadlines | `REQUEST_DEADLINE_S` (`300`: one call, every failover attempt included; a caller may ask for another with `X-Request-Timeout`) up to `REQUEST_DEADLINE_MAX_S` (`1800`), `STREAM_MAX_S` (`1800`), `STREAM_KEEPALIVE_S` (`15`; `0` sends none), `FINISH_AFTER_CLIENT_LEAVES` (`true`), `FINISHING_STREAMS_GRACE_S` (`10`: at shutdown, for streams finishing after their clients left), `UPSTREAM_CONNECT_TIMEOUT_S` (`10`), `UPSTREAM_READ_TIMEOUT_S` (`120`: the longest wait for the next byte of an answer; twice as long is the longest one for something said, not only a ping), `UPSTREAM_READ_TIMEOUTS` (empty; `openai=300,openai/o3*=900`: per provider, or per provider and model glob, the first matching glob first), `UPSTREAM_RETRY_AFTER_MAX_S` (`60`: the longest a provider's `Retry-After` keeps calls from it), `CLASSIFIER_TIMEOUT_S` (`2`: the `"auto"` classifier, past which the heuristic's guess is used), `STRICT_SCHEMA_CHECK_LIMIT_S` (`2`: one check of a strict JSON schema, or of a Claude reply against it) |
| Resilience | `CIRCUIT_BREAKER_FAILURE_THRESHOLD` (`5` in a row), `CIRCUIT_BREAKER_FAILURE_RATE` (`0.5`) of at least `CIRCUIT_BREAKER_MINIMUM_CALLS` (`10`) in `CIRCUIT_BREAKER_WINDOW_S` (`60`), `CIRCUIT_BREAKER_COOLDOWN_SECONDS` (`15`, doubling on each opening again up to `CIRCUIT_BREAKER_MAX_COOLDOWN_SECONDS`, `300`), `CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS` (`3` test calls at once after it; it opens again when those of two tenants fail), `HEALTH_CHECK_INTERVAL_S` (`10`), `HEALTH_CHECK_FAILURE_THRESHOLD` (`3`), `RETRY_BUDGET_MAX_CONCURRENT` (`512` attempts in flight) |
| Fair share | `GATEWAY_MAX_IN_FLIGHT` (`512` calls in flight per process; the last sixteenth of them is for tenants with at most one, which is none under 16), `TENANT_IN_FLIGHT_SHARE` (`0.5`: the most of them a tenant gets from its rate limit alone; a plan that sets a higher `max_in_flight` gets it, and the admin API's reply carries a `warnings` list that says what it leaves the others), `MAX_CHAT_MESSAGES` (`4096`), `MAX_CHAT_TOOLS` (`1024`), `MAX_CHAT_CONTENT_PARTS`, `MAX_CHAT_TOOL_CALLS`, `MAX_CHAT_REASONING_DETAILS` (`4096` each, over all messages), `UPSTREAM_REQUESTS_PER_MINUTE` (empty; `anthropic=4000,openai=5000`: each provider account's request limit as this process may use it), `UPSTREAM_INPUT_TOKENS_PER_MINUTE` (empty; `anthropic=2000000`: its input-token limit, the same way; a call counts at the budget hold's size until the provider has counted it, and keeps it when the reply reports no input tokens), `UPSTREAM_OUTPUT_TOKENS_PER_MINUTE` (empty; `anthropic=400000`: its output-token limit; a call counts at its `max_tokens`, or the default sent for it, until the answer is done, so send one near what you need). A call counts in the minute it was let through. Hosted accounts with neither are named in a warning at startup. `UPSTREAM_MAX_CONNECTIONS` (empty; `anthropic=800,vllm=64`: the connections a provider's calls may hold at once, for vLLM on each replica; one not listed has `GATEWAY_MAX_IN_FLIGHT`), `PROVIDER_IN_FLIGHT_SHARE` (`0.75`: the most of `GATEWAY_MAX_IN_FLIGHT` that calls to one backend may take: a chat provider's account, an MCP tool server or the embeddings API. One that looks hung, with many calls and no answer for a second, may take that share only of what the calls to the others leave, so however many hang, some places are left; a lone chat provider has them all, one listed in `UPSTREAM_MAX_CONNECTIONS` has that number instead, and `1` turns it off), `JSON_SCHEMA_MAX_CHARS` (`262144`: the JSON schemas one request asks to have kept, together). A tenant's in-flight limit is its plan's `max_in_flight` (`--max-in-flight`) |
| Stores | `REDIS_URL` (`redis://localhost:6379/0`), `REDIS_MAX_CONNECTIONS` (`100` per client) and `REDIS_POOL_TIMEOUT_S` (`5`: how long a caller past them waits for a free connection; after that the check is one Redis could not answer, as below), `REDIS_CONNECT_TIMEOUT_S` (`0.5`), `REDIS_SOCKET_TIMEOUT_S` (`1.0`; each and `BUDGET_STORE_TIMEOUT_S` plus up to 3 s in which this process was late itself), `REDIS_BREAKER_FAILURES` (`3`) and `REDIS_BREAKER_COOLDOWN_S` (`5`): the gateway stops asking a Redis server that failed that many times in a row, from any of its clients, for that long (`inferroute_redis_breaker_open`, one series per client); a check Redis could not answer is counted in `inferroute_limit_checks_without_store_total`. `POSTGRES_DSN`, `POSTGRES_POOL_MAX_SIZE` (`10` connections per process) |
| Off by default | `EXPERIMENTS_ENABLED` (an A/B test moves traffic to another model), `SHADOW_TRAFFIC_ENABLED` (every shadow call is billed), `MCP_ENABLED` (with it on, `MCP_DEFAULT_TOOLS`, empty, is what a plan that names no tools may call; `MCP_CIRCUIT_BREAKER_THRESHOLD` (`3`), `MCP_CIRCUIT_BREAKER_COOLDOWN` (`10`), `MCP_MAX_RESULT_BYTES` (4 MiB)) |
| Tracing | `TRACING_ENABLED` (`true`), `TRACING_SERVICE` (`langfuse`), `OTLP_EXPORTER_ENDPOINT` (empty turns OTLP export off), `TRACE_CONTENT_TENANTS` (empty: no prompt or answer text on any trace, nor in the log; tenant names, comma-separated, or `*`), `TRACE_SAMPLE_RATIO` (`1`: the share of the traces the gateway starts that are exported; one with a failure always is, and a caller's own trace follows its `traceparent`'s sampled flag), `LANGFUSE_*` |

---

## Use it from meshloop

[meshloop](https://github.com/Raushan0303/agent-mesh) (the agent SDK in the AgentMesh repo, `src/meshloop`) speaks the OpenAI wire format, so it runs through InferRoute with no adapter. Its `inferroute` preset calls `http://localhost:8070/v1` (`MESHLOOP_INFERROUTE_BASE_URL` moves it) with the key in `INFERROUTE_API_KEY`:

```python
from meshloop import Agent, tool


@tool
def read_file(path: str) -> str:
    """Read a text file from the project.

    Args:
        path: the file's path, relative to the project root.
    """
    with open(path) as f:
        return f.read()


agent = Agent("inferroute/claude-sonnet-5-5", tools=[read_file], budget_usd=0.50)
result = agent.run("What does plan.txt say?")
print(result.stop_reason, result.answer, result.cost_usd)
```

What the agent gets from the gateway:

- **The cost of each call.** `budget_usd` works from InferRoute's `cost_usd`, with no price table in the agent. For a model with no known price, `cost_usd` is `null`: a budgeted run then stops before its next step rather than spend blind, and an unbudgeted one carries on.
- **The model that answered**, in meshloop's event log (`ModelResponded.model`, from `x_routing.model`), even when it is not the one named: a snapshot, the router's pick for `"auto"`, a server-side fallback.
- **Usage with cache reads and writes**, summed in `result.usage`.
- **Statuses it can act on.** meshloop retries 408, 409, 429, 500, 502, 503 and 504 at most twice, waiting the `Retry-After` seconds, and ends the run at once on anything else: a 402 budget refusal, a 401 key problem, a 404 unknown model, a provider's 400.
- **Whether a failed call may have been paid for.** An error whose `X-InferRoute-Billed` is `maybe` or `yes` is not retried by meshloop (agent-mesh's m0/integration branch, which predates the header, already obeys `x-should-retry: false`; an older meshloop retries it by status): the call may have been billed, so the run pauses or fails by its rules for an unknown side effect, instead of paying up to three times. A `no` keeps the retry rule above. A plain call that takes minutes needs meshloop's own timeout above the gateway's deadline (300 s, or `X-Request-Timeout`), or a stream.
- **Finish reasons it maps**: `length` stops the run with `StopReason.MAX_TOKENS` (the partial answer kept); `content_filter` ends it as an error, never as an answer.

To attribute a run's calls (`/v1/usage?group_by=metadata.run_id`), or to keep an agent out of the response cache, build the provider yourself:

```python
import os

from meshloop import Agent, OpenAICompatible

provider = OpenAICompatible(
    base_url="http://localhost:8070/v1",
    api_key=os.environ["INFERROUTE_API_KEY"],
    extra_body={"metadata": {"campaign": "launch", "run_id": "run-42"}},  # into usage_log, never upstream
    headers={"Cache-Control": "no-store"},  # a fresh answer every turn, nothing cached
)
agent = Agent("claude-sonnet-5-5", provider=provider, tools=[read_file], budget_usd=0.50)
```

Pin a model for agents: with `"auto"`, each turn is routed on its own and may land on a different model. `tests/contract/test_meshloop_contract.py` runs real meshloop agents through the real app, with fakes only at the provider end, and skips where meshloop is not installed. One known gap is on meshloop's side: a 429 `quota_exceeded` whose `Retry-After` is hours away is still retried twice, at meshloop's 60-second cap, before the run fails (the suite marks that test xfail). A meshloop that reads neither `X-InferRoute-Billed` nor `x-should-retry` still retries a `maybe` 504 by status; the suite's test that it does not is an expected failure on such a meshloop, and runs as a plain test on one that reads either.

---

## Test Results

| Category | What they cover |
|---|---|
| **gateway** | The chat wire contract (with the OpenAI SDK as client), streaming and its accounting, errors and statuses, auto failover, budgets and quotas on the route (concurrent quota holds, RAG context), embeddings metering (a retrieval the RAG cache answers is free), keys mode, admin API, the operator-only surfaces (`/metrics`, health details, MCP endpoints), open mode's local-callers rule, body size limits, internal errors that name nothing, `/v1/models`, `/v1/usage`, the usage log and its outbox (each row written once), attempts a provider never answered (charged and logged, not failed over), replies that must not be used (charged once, not failed over), a stream whose provider withdraws text it sent, CORS, trace correlation, tenant isolation, raw API key never exported |
| **adapters** | OpenAI and Anthropic translation both ways, streaming, error classification, prompt caching, server-side fallbacks, no sampling params on current Claude models, system-message placement, forced tool choice, strict schemas (rewritten and checked), cut-off tool calls, `max_completion_tokens`, free health check; against a real local server, a kept connection the server closed unread (sent again, and counted), one it held and then dropped (not sent again: it may have run, also when the gateway's event loop was busy as the request went out) and an answer that is not HTTP; which closes count as unread, from the time they came |
| **auth** | Key format and hashing, JSON and Postgres key stores, the authenticator, the failed-auth throttle, the settings the gateway refuses to start with, the admin CLI |
| **routing** | Model pinning, pricing (regional premium, the dated-snapshot table), model catalog (image allowances), strategies, cost computation, health checker; replica policies, bounded load, ring stability, replica kill test |
| **cache** | Exact cache hit/miss, semantic cache cosine similarity (Python 3.11 too), the embedding timeout and background write, coalescer dedup, pipeline integration, what an agent must never be served from the cache |
| **budget** | The cost bound (images per model), an unanswered attempt's charge, the Redis ledger under concurrency, reserve / settle / release, expired holds charged in full |
| **evals** | Feedback storage, side-by-side comparison, routing-quality answer extraction, Wilson and paired-bootstrap intervals, MMLU sampling spread |
| **resilience** | Circuit breaker CLOSED→OPEN→HALF_OPEN, failover chain and failure kinds, retry budget |
| **observability** | W3C traceparent propagation, span creation, LLM trace attributes, Langfuse backend, the no-network guard, the gateway's own databases kept off developers' ports |
| **contract** | Real meshloop agents through the real app: tool runs, cache tokens and cost, pinning, how runs stop, errors and retries, a resumed run, the response cache, attribution; and a check that CI has meshloop |
| **ratelimit** | Token bucket atomicity, quotas checked before the call and scoped per key, fair queue module |
| **core** | Postgres reconnect backoff, the migration (no table rewrite, indexes built concurrently in the background, pgvector optional, retried off the request path, a start with nothing to add asks for no table lock), the schema |
| **experiments** | A/B router hash distribution and end-to-end routing, shadow traffic, drift detection |
| **mcp** | Tool registration, invocation, circuit breaker per tool replica and per tenant, deadlines, and the SDK's client against a real tool server on a loopback socket |
| **rag** | Vector store CRUD, documents keyed per tenant and namespace on a real Postgres (upserts that go in under the old key and the new; two batches of the same ids in opposite orders both go in), hybrid retrieval (BM25 + dense + RRF), RAG service caching and the embedding call each query made |
| **lifespan** | `app/main.py` with provider keys set: each provider's catalog, aliases and options, where pinned models route, and a shutdown that runs every step |
| **tooling** | The development compose file's rules, CI's tools (the mypy baseline, the lock check, ruff's settings), the flag that turns skips into failures, and the test Redis fixture |

The tests that need Redis at `INFERROUTE_TEST_REDIS_URL` skip without it (there is no default: name a throwaway database). Those that need a throwaway Postgres server skip without one: `INFERROUTE_TEST_POSTGRES_DSN` (with pgvector) and `INFERROUTE_TEST_POSTGRES_PLAIN_DSN` (without), see `tests/postgres_server.py`. `tests/contract` runs against the meshloop commit pinned in `.github/workflows/ci.yml`, which `make venv` and `make meshloop` install. With no meshloop it skips, except where `INFERROUTE_REQUIRE_MESHLOOP=1` (CI sets it). With an older one, one test fails and says what to run, and the rest skip. No test reaches the network: `tests/conftest.py` lets only loopback connect. It also points the gateway's own `INFERROUTE_POSTGRES_DSN` and `INFERROUTE_REDIS_URL` at a closed port, so a test run never writes to a developer's own databases. `tests/test_entrypoint.py` starts the gateway as a child process, outside that guard, so it builds the child's environment from nothing: no provider key, and every store and endpoint at a closed loopback port. The money suites (budget ledger, holds, quotas, the token bucket) run each Lua test twice: on fakeredis, and on the real Redis `INFERROUTE_TEST_REDIS_URL` names (tests/redis_server.py), whose budget, quota and rate-limit keys they delete; point it at a throwaway database. CI runs the whole suite on Python 3.11–3.14 with Redis and both Postgres servers, and with `INFERROUTE_TEST_REQUIRE_SERVICES=1`, so a test that skips fails; `make ci` runs the same steps on this machine.

---

## Glossary

**Intelligence-aware routing** — Classifying a prompt's complexity before routing it, for requests that name `"auto"`. Simple prompts go to cheap models (GPT-4o-mini, or Claude Haiku 5.5 when `INFERROUTE_ANTHROPIC_CHEAP_MODEL` sets it). Complex prompts go to the premium model (Claude Sonnet 5.5 by default), and the rest ("medium") to the tier `INFERROUTE_ROUTING_MEDIUM_TIER` names (cheap by default). The aim is to cut cost without cutting quality — a greeting doesn't need a premium model (the measured eval in [Measured results](#measured-results) shows how far the heuristic is from that today).

**Exact cache** — Redis string lookup keyed by the tenant and a hash of every request field that can change the answer (model, messages, tools, output format, sampling). O(1), sub-millisecond. Catches identical repeated queries.

**Semantic cache** — Redis + embedding cosine similarity. Serves the answer to one question for another that means the same ("What's the weather?" vs "What's the weather like?"). Off unless a tenant's plan opts in, because similar is a guess.

**Request coalescing** — If two clients send the same query at the same time (both cache misses), only one upstream call is made. The second client awaits the first's result. Cuts duplicate concurrent calls to one per gateway instance.

**Circuit breaker** — A reliability pattern that stops calling a failing provider after N consecutive failures (here also on a failure rate, per model at each provider). CLOSED (normal) → OPEN (fail fast, don't call) → HALF_OPEN (a few test calls to check recovery). Prevents cascading failures and eliminates timeout waits on down providers.

**Failover chain** — An ordered list of providers to try. If the first provider fails (or its circuit breaker is OPEN), the next provider is tried. Continues until one succeeds or all fail.

**Token bucket** — A rate limiting algorithm. The bucket has a capacity and a refill rate. Each request consumes tokens. If the bucket is empty, the request is rejected. Implemented as a Redis Lua script for atomicity.

**Model pinning** — A request that names a model (anything but `"auto"`) is served by exactly that model, failing over only among the providers that serve it, or fails with 404 `model_not_found`. An agent's turns never silently change model.

**Budget hold** — The most a call can cost, reserved against the tenant's caps before any provider is called and settled at the true cost after it: input at one token per byte (a ceiling for every byte-level tokenizer; Claude's is not public, so for Claude it is assumed, not measured), capped at the context window, and output at the cap the provider is sent. A call that does not fit gets a 402, so concurrent calls cannot spend past the cap.

**Weighted fair queue** — A concurrency limiter that gives each tenant a weighted share of concurrent request slots (`app/ratelimit/fair_queue.py`; not wired into the request path).

**Dynamic scoring** — Real-time provider scoring based on latency (EWMA), load (in-flight count), cost (per 1M tokens), and manual weight, for requests that name a tenant routing config. The highest-scoring provider is tried first.

**MCP (Model Context Protocol)** — A protocol for connecting AI models to external tools. InferRoute's MCP gateway is an MCP client (official `mcp` SDK, Streamable HTTP): it discovers tools with `tools/list` and invokes them with `tools/call`, adding per-replica circuit breakers and failover.

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| HTTP API | FastAPI + Uvicorn | Async, Pydantic-native, OpenAI-compatible |
| Cache | Redis (redis-stack) | Sub-ms exact cache; the semantic cache's vectors are scored in the gateway |
| Database | PostgreSQL 15 + pgvector | Usage logging, RAG vector store |
| Rate limiting | Redis Lua scripts | Atomic token bucket under concurrent access |
| Metrics | Prometheus + Grafana | Request rate, latency, cache hits, circuit breaker state |
| Tracing | OpenTelemetry + Jaeger | Distributed traces across InferRoute → provider |
| LLM tracing | Langfuse | Cost/tokens (and prompt/completion, for opted-in tenants) as first-class traces |
| Schema | Pydantic v2 | Request/response validation, settings management |
| DB driver | asyncpg | Fast async PostgreSQL access |
| Provider SDK | anthropic (official) | Claude Messages API: streaming, prompt caching, server-side fallbacks |
| Testing | pytest + pytest-asyncio | Fake providers, no network |

---

## License

MIT. See [LICENSE](LICENSE).
