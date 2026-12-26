from typing import Literal

from pydantic_settings import BaseSettings
from pydantic import BaseModel, Field, field_validator

# The shortest usage_log retention: this month's rows and all of last month's.
# The budget ledger's rebuild and nightly reconcile sum this month's rows to
# know a tenant's month-to-date spend, and a closed month is billed from its
# own. The start of last month is at most 61 days back (from Aug 31 to Jul 1).
MIN_USAGE_RETENTION_DAYS = 62


class ProviderConfig(BaseModel):
    name: str
    adapter_class: str
    base_url: str
    api_key: str = ""
    weight: float = 1.0
    health_check_interval: int = 10
    health_check_endpoint: str = "/v1/models"
    max_connections: int = 100
    connect_timeout: int = 10
    read_timeout: int = 120


class Settings(BaseSettings):
    # The address the gateway binds (app/serve.py, and server.py in
    # development). Loopback by default: serving the network is a deliberate
    # choice, and auth_mode "open" refuses it.
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8070
    # Shutdown under the production entrypoint (app/serve.py). On SIGTERM,
    # health answers 503 and requests are still served for shutdown_drain_s,
    # so a load balancer moves away before the listener closes; then requests
    # in flight get graceful_shutdown_timeout_s to finish before they are
    # cancelled (uvicorn's own default waits forever). A container's stop
    # grace period must be longer than the two together.
    shutdown_drain_s: int = Field(default=5, ge=0)
    graceful_shutdown_timeout_s: int = Field(default=30, ge=0)

    # HMAC secret for deriving opaque tenant IDs from tenant names and keys
    # (app/gateway/tenancy.py). Set a long random value per deployment BEFORE
    # issuing keys, and never change it: budgets, quotas and usage rows are
    # keyed by the IDs it derives, so a new secret starts every tenant afresh
    # (a capped tenant's month-to-date spend no longer counts). auth_mode
    # "keys" refuses to start with this default.
    tenant_id_secret: str = "dev-only-change-me"

    # --- Who may call (app/auth) ---
    # "keys": every call needs an ir_ key from the key registry.
    # "open": every caller is trusted, as before keys existed. For local
    # development only: refused unless the gateway listens on loopback.
    auth_mode: Literal["keys", "open"] = "keys"
    # Guards the admin surfaces: key management, A/B promote, MCP and
    # routing-config writes. Empty = those surfaces refuse every request.
    # At least 32 characters: a shorter one is refused at startup.
    admin_token: str = ""
    # The read-only admin: reads every admin surface and every tenant's usage,
    # feedback and routing configs, and changes nothing (app/auth/authenticator.py).
    # Empty = no read-only admin. At least 32 characters, and not the admin token.
    admin_readonly_token: str = ""
    # After a key rotation (POST /v1/admin/keys/{key_id}/rotate) the old key
    # keeps working this long, so its client can move to the new one.
    key_rotation_grace_s: float = Field(default=24 * 3600, ge=0)
    # usage_log is the billing record: a row older than this many days is
    # purged (app/gateway/usage_retention.py), a deleted tenant's rows too.
    # 0 = keep every row; otherwise at least MIN_USAGE_RETENTION_DAYS.
    usage_retention_days: int = Field(default=400, ge=0)

    @field_validator("request_deadline_max_s")
    @classmethod
    def _max_deadline_covers_the_default(cls, seconds: float, info) -> float:
        default = info.data.get("request_deadline_s")
        if default is not None and seconds < default:
            raise ValueError(f"request_deadline_max_s ({seconds}) is shorter than request_deadline_s ({default})")
        return seconds

    @field_validator("upstream_read_timeouts")
    @classmethod
    def _read_timeouts_parse(cls, value: str) -> str:
        from app.resilience.timeouts import parse_read_timeouts
        parse_read_timeouts(value)  # a malformed entry refuses to start, not a call later
        return value

    @field_validator("usage_retention_days")
    @classmethod
    def _keeps_the_months_spend_is_counted_from(cls, days: int) -> int:
        # A shorter window purges rows a monthly cap's spend is rebuilt from,
        # so after a Redis loss the tenant could spend past its cap.
        if 0 < days < MIN_USAGE_RETENTION_DAYS:
            raise ValueError(f"usage_retention_days is 0 (keep every row) or at least {MIN_USAGE_RETENTION_DAYS}: "
                             "this month's and last month's usage rows are what spend is counted and billed from")
        return days
    # The bearer a Prometheus scrape of GET /metrics sends in keys mode (the
    # admin token works too): the metrics carry every tenant's spend. Empty =
    # only the admin token. Open mode serves /metrics to its local callers.
    metrics_token: str = ""
    # Failed authentications one client address may make per window; past
    # that, until the window ends, it may offer only ir_ keys (429 otherwise),
    # so the admin and metrics tokens cannot be guessed at the gateway's speed.
    auth_failure_limit: int = 20
    auth_failure_window_s: float = 60.0
    # Open mode trusts every caller, so it serves only requests that provably
    # come from this machine: a Host header naming it (a DNS-rebinding page
    # sends its own name), no Origin outside cors_allow_origins (a web page
    # the developer visits), no proxy headers (a tunnel or reverse proxy in
    # front), and a loopback client address. Comma-separated host names.
    open_mode_allowed_hosts: str = "localhost,127.0.0.1,::1"
    key_store: Literal["json", "postgres"] = "json"  # postgres in production
    key_store_path: str = ".inferroute/keys.json"
    # Usage rows Postgres could not take wait here, and are written when it is
    # back (app/gateway/usage_outbox.py). Every worker of one gateway shares it.
    usage_outbox_path: str = ".inferroute/usage_outbox.jsonl"
    # How long one instance reuses a key lookup. A key revoked through another
    # instance keeps working here for up to this long.
    key_cache_ttl_s: float = 30.0
    # The most time a write that a tenant's key let in may take, counted from
    # the moment the key was checked: reading its body, its embedding call and
    # its store write together (app/gateway/write_deadline.py). Past it the
    # write is abandoned, nothing of it is committed, and the caller gets a
    # 408 or 504 to retry. A tenant deletion's repeat_after_s is built on it.
    tenant_write_deadline_s: float = Field(default=90.0, gt=0)
    # Browser origins allowed to call the gateway, comma-separated. "*" is
    # honoured only without credentials (a browser rejects the pair anyway).
    cors_allow_origins: str = ""
    # The largest request body each endpoint takes (BodySizeLimitMiddleware):
    # a body is held in memory, parsed and validated, so an unbounded one lets
    # a single caller exhaust the gateway. Chat carries images as data URLs
    # (Anthropic's own request limit is 32 MB).
    max_body_bytes_chat: int = 32 * 1024 * 1024
    max_body_bytes_embeddings: int = 8 * 1024 * 1024  # /v1/embeddings and /v1/rag/*
    max_body_bytes_default: int = 1024 * 1024

    # --- USD budgets (app/budget) ---
    budget_enabled: bool = True
    # Caps for tenants whose own policy sets none. None = uncapped.
    budget_default_monthly_usd: float | None = None
    budget_default_daily_usd: float | None = None
    # A reservation whose request never settles (a crashed instance) is
    # forgotten after this long. Longer than any request can run.
    budget_reservation_ttl_s: int = 900
    budget_store_timeout_s: float = 2.0
    # The input bound counts this many UTF-8 bytes per token. 1 is a true
    # upper bound: a byte-level tokenizer never makes more tokens than bytes,
    # and dense text (base64, CJK, emoji) runs well past one token per two
    # bytes, which the old default of 2 assumed. A value above 1 would make the
    # budget hold an under-estimate again, so it is refused at startup.
    budget_bytes_per_token: float = Field(default=1.0, gt=0, le=1.0)
    # The least one image is held at. Each model is held at the most one image
    # can bill on it (the catalog's max_image_tokens: gpt-4o-mini 48,169, and
    # a model the catalog lacks the same) when that is higher.
    budget_tokens_per_image: int = 5000
    # Output assumed when a request sets no max_tokens and its provider has no
    # default of its own (the Anthropic adapter has one).
    budget_assumed_output_tokens: int = 16384
    # The ledger's own Redis (app/budget/ledger.py): it also holds the token
    # quotas and the rate buckets, every counter that limits a tenant. Empty =
    # redis_url, beside the caches, with a warning at startup. Give it a Redis
    # with appendonly yes and maxmemory-policy noeviction: in keys mode the
    # gateway refuses to start on one without them (app/budget/startup.py).
    ledger_redis_url: str = ""
    # For a managed Redis that refuses CONFIG GET: the operator vouches for
    # its persistence and its eviction policy, and the check is skipped.
    ledger_redis_skip_config_check: bool = False
    # Once a night at this hour (UTC), one instance compares each tenant's and
    # key's ledger with usage_log and raises a ledger that is below it
    # (app/budget/rebuild.py). Off: no reconcile.
    budget_reconcile_enabled: bool = True
    budget_reconcile_hour_utc: int = Field(default=3, ge=0, le=23)

    # Several vLLM replicas behind the "vllm" provider (app/routing/replicas.py).
    # Empty = the single vllm_base_url, exactly as before.
    vllm_replica_urls: str = ""
    vllm_routing_policy: str = "prefix_aware"  # round_robin | least_outstanding | prefix_aware
    prefix_chars: int = 2048
    bounded_load_eps: float = 0.25

    redis_url: str = "redis://localhost:6379/0"
    # The gateway's Redis connections (app/main.py, _redis_client): at most this
    # many per client, and a caller past them waits up to the timeout for one
    # to come free. redis-py's own pool raised at once instead, and the rate
    # limit and the quota failed open on it.
    redis_max_connections: int = Field(default=100, gt=0)
    redis_pool_timeout_s: float = Field(default=5.0, gt=0)
    # Each Redis connect and each read waits at most this long (app/core/redis_store.py):
    # redis-py's default made each step of a request wait 5 s on a Redis that hangs.
    redis_connect_timeout_s: float = Field(default=0.5, gt=0)
    redis_socket_timeout_s: float = Field(default=1.0, gt=0)
    # After this many failures in a row a client stops asking Redis for the
    # cooldown, then lets one command through to test it.
    redis_breaker_failures: int = Field(default=3, gt=0)
    redis_breaker_cooldown_s: float = Field(default=5.0, gt=0)

    postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/inferroute"

    default_strategy: str = "intelligence_aware"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"     # premium tier
    anthropic_cheap_model: str = ""                # e.g. "claude-haiku-5-5"; empty = no cheap Anthropic tier
    openai_api_key: str = ""
    vllm_base_url: str = "http://localhost:11434/v1"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Anthropic request defaults (app/adapters/anthropic.py).
    anthropic_prompt_caching: bool = True       # request-level cache_control on every call
    anthropic_refusal_fallbacks: bool = True    # fallbacks: "default" on models that offer it
    anthropic_default_max_tokens: int = 16000   # when the caller sets no output limit

    # Model catalogs: the model each provider serves for "auto"/"default", and
    # comma-separated globs of the other names it serves exactly. A request
    # naming a model no catalog lists gets 404 model_not_found.
    openai_default_model: str = "gpt-4o-mini"
    openai_models: str = "gpt-*,chatgpt-*,o1*,o3*,o4*"
    groq_default_model: str = "llama-3.3-70b-versatile"
    groq_models: str = "llama-*,meta-llama/*,openai/gpt-oss-*,qwen/*,moonshotai/*,gemma2-*"
    vllm_default_model: str = "email-classifier:latest"
    vllm_models: str = ""

    ewma_alpha: float = 0.3

    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_ttl_jitter: float = 0.1
    cache_similarity_threshold: float = 0.95
    cache_embedding_model: str = "text-embedding-3-small"
    cache_embedding_dim: int = 1536
    # The semantic cache embeds each eligible prompt before the call. Empty
    # base URL = OpenAI's API, used only when the OpenAI key is set; with
    # neither there is no semantic cache (the exact cache stays on). Another
    # endpoint (a local embedding server) gets its own key, never OpenAI's.
    cache_embedding_base_url: str = ""
    cache_embedding_api_key: str = ""
    # The most an embedding may cost a request: a slow or unreachable endpoint
    # (egress blocked by a firewall) is a cache miss after this, not a stall.
    cache_embedding_timeout_s: float = 2.0

    rate_limit_enabled: bool = True
    rate_limit_capacity: int = 100
    rate_limit_refill_rate: float = 10.0
    rate_limit_cost_per_request: int = 1

    quota_enabled: bool = True
    quota_daily_token_limit: int = 1_000_000
    quota_monthly_token_limit: int = 10_000_000
    # While Redis cannot be asked: "local" counts in this process (a limit
    # then holds per process, so up to N times looser with N processes);
    # "closed" refuses with a 503 limits_unavailable and a Retry-After. A
    # plan's rate_limit_on_outage and quota_on_outage choose for its tenant.
    # USD budgets always refuse (app/ratelimit/outage.py).
    rate_limit_on_store_outage: Literal["local", "closed"] = "local"
    quota_on_store_outage: Literal["local", "closed"] = "closed"

    fair_queue_enabled: bool = True

    circuit_breaker_failure_threshold: int = 5
    circuit_breaker_cooldown_seconds: int = 15
    circuit_breaker_half_open_max_calls: int = 1
    # A half-open test call with no verdict for this long reopens the breaker,
    # for a new test after the cooldown. It bounds a lost test call (one that
    # ended on a path that records nothing), not the longest call: Claude's
    # calls stream, and their 120 s read timeout applies between chunks, so a
    # healthy long reply can outlast it. Then one more test call goes out after
    # the cooldown; the first is not cut off, and its success still closes the breaker.
    circuit_breaker_half_open_timeout_s: float = 150.0
    # Besides failure_threshold failures in a row, a breaker opens when at
    # least this share of the calls in the last window failed, once the
    # window holds circuit_breaker_minimum_calls calls: a provider failing
    # every other call never fails five in a row (RR-2). Each time it opens
    # again, without a whole window closed in between, its cooldown doubles,
    # up to the maximum.
    circuit_breaker_failure_rate: float = Field(default=0.5, gt=0, le=1)
    circuit_breaker_minimum_calls: int = Field(default=10, gt=0)
    circuit_breaker_window_s: float = Field(default=60.0, gt=0)
    circuit_breaker_max_cooldown_seconds: int = Field(default=300, gt=0)

    # Background provider probes (app/routing/health_checker.py). A provider
    # leaves routing only after this many failed probes in a row, and comes
    # back on the first probe that succeeds.
    health_check_interval_s: float = 10.0
    health_check_failure_threshold: int = 3
    health_check_timeout_s: float = 5.0

    # Attempts in flight to providers, in this process: a backstop under
    # gateway_max_in_flight (each request makes one attempt at a time), so it
    # used to be the only cap, at 50, and one tenant's calls took every slot.
    # Past it, a call is a 503 gateway_overloaded.
    retry_budget_max_concurrent: int = 512

    # --- How long a call may take (package 6, PAY-ONCE: app/gateway/call_deadline.py) ---
    # One call's deadline, every failover attempt included: a plain call's
    # whole reply, a stream until its reply starts. When it passes, the
    # attempt in flight is cancelled and the caller gets a 504 that says
    # whether the provider may bill it (X-InferRoute-Billed). A caller may
    # ask for another with the X-Request-Timeout header (seconds), up to
    # request_deadline_max_s: a plain call that takes minutes (a long plan)
    # asks for more, or streams.
    request_deadline_s: float = Field(default=300.0, gt=0)
    request_deadline_max_s: float = Field(default=1800.0, gt=0)
    # The longest a stream may run, from the request's arrival: its bytes keep
    # flowing, so it is not held to the deadline once its reply has started.
    stream_max_s: float = Field(default=1800.0, gt=0)
    # A stream that has sent nothing for this long gets an SSE comment line
    # (": keep-alive"), so a proxy that closes idle connections (often after
    # 60 s) does not cut it while the model thinks. Every SSE client ignores
    # comments. 0 = none.
    stream_keepalive_s: float = Field(default=15.0, ge=0)
    # A client that leaves after its request went out to a provider: the
    # provider bills the reply whether anyone reads it, so the call is
    # finished (a plain call within its deadline, a stream within
    # stream_max_s) and billed from the usage the provider reports. False
    # cancels it instead: the provider may stop writing sooner, and the call
    # is charged an estimate (a stream) or its bound (a plain call).
    finish_after_client_leaves: bool = True
    # At shutdown, how long the streams still finishing after their clients
    # left get to end (billed exactly) before the rest are ended (billed an
    # estimate). Plain calls need none: they are requests, which the server
    # lets finish before the app shuts down.
    finishing_streams_grace_s: float = Field(default=10.0, ge=0)
    # Each provider call's timeouts: to connect, and the longest wait for the
    # next byte of an answer. A reasoning model asked for a plain reply sends
    # nothing until it is done, so it may need a longer read timeout: set one
    # per provider or per provider and model (a glob), comma-separated, as
    # "openai=300,openai/o3*=900"; the first matching model entry wins, then
    # the provider's. The request deadline bounds every call anyway.
    upstream_connect_timeout_s: float = Field(default=10.0, gt=0)
    upstream_read_timeout_s: float = Field(default=120.0, gt=0)
    upstream_read_timeouts: str = ""
    # The LLM complexity classifier for "auto" requests: past this, the
    # heuristic's guess is used. It runs in front of the call (PERF-11).
    classifier_timeout_s: float = Field(default=2.0, gt=0)

    # --- Fair share (app/resilience/in_flight.py, app/resilience/upstream_share.py) ---
    # Calls to a model route (chat, embeddings, RAG) in flight in this
    # process, for every tenant together: overload protection only. Past it,
    # a 503 gateway_overloaded with Retry-After. Each tenant also has its
    # own in-flight limit, from its plan (Limits.max_in_flight), past which
    # it gets a 429 tenant_concurrency_limit.
    gateway_max_in_flight: int = Field(default=512, gt=0)
    # The most messages, tools, and content parts, tool calls and reasoning
    # details in all messages, one chat request may hold, checked before the
    # body is validated: validation time grows with the count, and a 32 MiB
    # body can hold millions of tiny messages (app/gateway/request_caps.py).
    max_chat_messages: int = Field(default=4096, gt=0)
    max_chat_content_parts: int = Field(default=4096, gt=0)
    max_chat_tools: int = Field(default=1024, gt=0)
    max_chat_tool_calls: int = Field(default=4096, gt=0)
    max_chat_reasoning_details: int = Field(default=4096, gt=0)
    # Each provider account's own request rate limit, as this process may
    # use it, comma-separated: "anthropic=4000,openai=5000" (requests a
    # minute). Each tenant gets a share weighted by its plan's rate limit,
    # and may borrow what other tenants leave unused. A provider not listed
    # is not shared out. Several gateway processes on one account: divide
    # the account's limit among them.
    upstream_requests_per_minute: str = ""

    # Off by default: an experiment silently moves traffic to another model.
    experiments_enabled: bool = False
    ab_split_percentage: float = 0.5
    ab_variant_a_provider: str = "openai"
    ab_variant_b_provider: str = "anthropic"

    shadow_traffic_enabled: bool = False  # off by default: every shadow call is billed
    shadow_traffic_percentage: float = 0.1
    shadow_target_provider: str = "vllm"

    drift_detection_enabled: bool = True
    drift_detection_interval: int = 300
    drift_threshold: float = 0.1

    eval_sample_rate: float = 0.1
    # Feedback (POST /v1/feedback): Postgres keeps every entry; this process
    # keeps only the newest ones in memory, for stats while Postgres is away.
    # A comment is a sentence or two, not a document.
    feedback_memory_max_entries: int = 1000
    feedback_max_comment_chars: int = 2000

    rag_enabled: bool = True
    rag_embedding_model: str = "text-embedding-3-small"
    rag_embedding_dim: int = 1536
    rag_top_k: int = 10
    rag_rerank_top_k: int = 5
    rag_cache_ttl: int = 1800
    # The most retrieved text one chat request gets (UTF-8 bytes; the rest of
    # the context is cut). Its cost is reserved on top of the request's bound.
    rag_max_context_bytes: int = 64 * 1024
    # Limits on text sent to the embedding model (/v1/embeddings, /v1/rag/*),
    # which the gateway's own key pays for. OpenAI takes at most 2048 inputs
    # and 8192 tokens per input; 32 KiB is about that many tokens.
    embedding_max_inputs: int = 2048
    embedding_max_input_bytes: int = 32 * 1024
    # What one tenant's documents may hold of this process's memory (the
    # keyword index, and dense search while Postgres is away). Past either
    # cap the tenant's oldest documents leave memory; Postgres keeps them.
    # Bytes are what each document's objects hold, sized one by one: its id,
    # text, keyword-index tokens, embedding and metadata (app/rag/store.py).
    rag_memory_max_documents_per_tenant: int = 2000
    rag_memory_max_bytes_per_tenant: int = 64 * 1024 * 1024

    mcp_enabled: bool = True
    mcp_health_check_interval: int = 30
    mcp_circuit_breaker_threshold: int = 3
    mcp_circuit_breaker_cooldown: int = 10

    # Log lines (app/observability/logs.py): JSON lines on stdout by default,
    # each with its request's ids; "text" reads better on a laptop. The level
    # is the gateway's own lines'; libraries say only what went wrong.
    log_format: Literal["json", "text"] = "json"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    tracing_enabled: bool = True
    tracing_service: str = "langfuse"
    otlp_exporter_endpoint: str = "http://localhost:4318/v1/traces"  # empty = no OTLP export
    # Tenants (registry names, comma-separated) whose prompt and answer text
    # go onto their traces, OpenTelemetry and Langfuse alike; "*" = every
    # caller, open mode included. Empty = none: a trace store has its own
    # access rules and retention, and every tenant's traces share it, so
    # message text is opt-in (as the OpenTelemetry GenAI conventions advise).
    trace_content_tenants: str = ""

    # Langfuse settings
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # LangSmith settings (alternative backend)
    langsmith_api_key: str = ""
    langsmith_project: str = "infer-route"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    class Config:
        env_file = ".env"
        env_prefix = "INFERROUTE_"


settings = Settings()
