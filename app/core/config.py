import difflib
import ipaddress
import logging
import os
from collections.abc import Mapping
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator

logger = logging.getLogger("inferroute")

# The shortest usage_log retention: this month's rows and all of last month's.
# The budget ledger's rebuild and nightly reconcile sum this month's rows to
# know a tenant's month-to-date spend, and a closed month is billed from its
# own. The start of last month is at most 61 days back (from Aug 31 to Jul 1).
MIN_USAGE_RETENTION_DAYS = 62


# The width of rag_documents.embedding (vector(1536), app/core/database.py):
# a vector of any other size cannot be stored or compared with it.
RAG_EMBEDDING_COLUMN_DIM = 1536
ENV_PREFIX = "INFERROUTE_"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix=ENV_PREFIX)

    # The address the gateway binds (app/serve.py, and server.py in
    # development). Loopback by default: serving the network is a deliberate
    # choice, and auth_mode "open" refuses it.
    gateway_host: str = "127.0.0.1"
    gateway_port: int = Field(default=8070, ge=1, le=65535)
    # The load balancers or reverse proxies in front of this gateway: addresses
    # and networks, comma-separated ("10.0.0.0/8,fd00::1"), whose
    # X-Forwarded-For names the caller (uvicorn's forwarded_allow_ips). Behind
    # one that is not listed every caller has its address, and shares one limit
    # on failed authentications. "*" believes the header from anyone who
    # connects, so only where nothing but the proxy can. Empty = uvicorn's own
    # default: FORWARDED_ALLOW_IPS, else this machine.
    trusted_proxies: str = ""
    # An INFERROUTE_ environment variable that names no setting (a typo, or a
    # setting since removed) stops the start: a misspelt cap would otherwise
    # leave every tenant uncapped in silence. "warn" logs it and starts.
    # (A .env file's unknown names are refused by pydantic-settings itself.)
    unknown_settings: Literal["refuse", "warn"] = "refuse"
    # The commit this build was made from, set by the image (Dockerfile, BUILD_COMMIT); empty in a
    # checkout. On inferroute_build_info, the traces and the operator's health (app/observability/build.py).
    build_commit: str = Field(default="", pattern=r"^[0-9A-Za-z._-]{0,64}$")
    # Shutdown under the production entrypoint (app/serve.py). On SIGTERM,
    # health answers 503 and requests are still served for shutdown_drain_s,
    # so a load balancer moves away before the listener closes; then requests
    # in flight get graceful_shutdown_timeout_s to finish before the gateway
    # ends them, each with a reply that says whether it was billed. A
    # container's stop grace period must be longer than all the steps of a
    # stop together (OPERATIONS.md, "Stop grace period").
    shutdown_drain_s: int = Field(default=5, ge=0)
    graceful_shutdown_timeout_s: int = Field(default=30, ge=0)
    # Each readiness probe (Postgres, the ledger Redis, the key store) counts
    # as down past this; they run at once, so GET /v1/health/ready answers
    # within about this long. A load balancer's probe timeout must be longer.
    ready_check_timeout_s: float = Field(default=2.0, gt=0)
    # Then the lifespan's shutdown closes each part (app/main.py _shutdown):
    # each step gets at most this long, so one client that hangs on close
    # cannot hold the process until the container's SIGKILL.
    shutdown_step_timeout_s: float = Field(default=10.0, gt=0)

    # HMAC secret for deriving opaque tenant IDs from tenant names and keys
    # (app/gateway/tenancy.py). Set a long random value per deployment BEFORE
    # issuing keys, and never change it: budgets, quotas and usage rows are
    # keyed by the IDs it derives, so a new secret starts every tenant afresh
    # (a capped tenant's month-to-date spend no longer counts). auth_mode
    # "keys" refuses to start with this default, and with a secret under 32
    # characters (an empty one above all: anyone could work out the IDs).
    tenant_id_secret: str = "dev-only-change-me"
    # For a deployment that issued keys under a shorter secret, before it was
    # refused: a new one would start its tenants afresh, so it keeps the old
    # one with this, and a warning at each start. Never for a new deployment.
    tenant_id_secret_allow_short: bool = False
    # HMAC secret for the ID each provider and MCP tool server is told for a
    # tenant (app/gateway/tenancy.py upstream_id_for). Empty = derived from
    # tenant_id_secret under a label of its own. Changing it gives every
    # tenant a new upstream ID; nothing the gateway counts depends on it.
    upstream_id_secret: str = ""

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

    @field_validator("tracing_service", mode="before")
    @classmethod
    def _langsmith_is_gone(cls, service: object) -> object:
        # Refused, not ignored: whoever chose it believes that traces are being kept, and none ever was.
        if service == "langsmith":
            raise ValueError("the LangSmith backend never sent anything to LangSmith and was removed: remove "
                             "INFERROUTE_TRACING_SERVICE (langfuse is the only one), and for no tracing at all "
                             "set INFERROUTE_TRACING_ENABLED=false as well")
        return service

    @field_validator("request_deadline_max_s")
    @classmethod
    def _max_deadline_covers_the_default(cls, seconds: float, info) -> float:
        default = info.data.get("request_deadline_s")
        if default is not None and seconds < default:
            raise ValueError(f"request_deadline_max_s ({seconds}) is shorter than request_deadline_s ({default})")
        return seconds

    @field_validator("trusted_proxies")
    @classmethod
    def _names_addresses(cls, value: str) -> str:
        # uvicorn takes an entry it cannot read as a literal host name, which then matches nobody, in silence.
        entries = [entry.strip() for entry in value.split(",") if entry.strip()]
        for entry in entries if entries != ["*"] else ():
            try:
                ipaddress.ip_network(entry)
            except ValueError as e:
                raise ValueError(f"trusted_proxies: {e}. Give addresses and networks, comma-separated, or \"*\" alone"
                                 ) from None
        return ",".join(entries)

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
    auth_failure_limit: int = Field(default=20, gt=0)
    auth_failure_window_s: float = Field(default=60.0, gt=0)
    # Unknown ir_ keys one client address may present per window of the same
    # length. Past that, until the window ends, a key this instance has not
    # seen exist is a 429 with no key-store lookup (SEC-G10). Keys are 256
    # random bits, so this guards the store's load, not against guessing.
    unknown_key_limit: int = Field(default=300, ge=1)
    # Open mode trusts every caller, so it serves only requests that provably
    # come from this machine: a Host header naming it (a DNS-rebinding page
    # sends its own name), no Origin outside cors_allow_origins (a web page
    # the developer visits), no proxy headers (a tunnel or reverse proxy in
    # front), and a loopback client address. Comma-separated host names.
    open_mode_allowed_hosts: str = "localhost,127.0.0.1,::1"
    key_store: Literal["json", "postgres"] = "json"  # postgres in production
    key_store_path: str = ".inferroute/keys.json"
    # Every usage row waits beside this path (fsynced) until it is in
    # usage_log: this build writes `<path>.v3` and drains `<path>` and `<path>.v2`, which
    # older builds write (app/gateway/routes.py _outbox); the attempt
    # journals sit beside them. Every worker of one gateway shares the
    # directory; it must be on a volume that outlives the container, or
    # rows waiting at a crash are lost with it.
    usage_outbox_path: str = ".inferroute/usage_outbox.jsonl"
    # While Postgres is away an instance stays ready (app/gateway/readiness.py)
    # as long as the outbox's volume has at least this much free; below it, rows
    # that wait make the instance not ready, Postgres or no Postgres. A row is
    # well under 2 KB: 256 MiB is more than 100,000 calls.
    usage_outbox_min_free_bytes: int = Field(default=256 * 1024 * 1024, ge=0)
    # Every usage row goes to the outbox first, and the writer moves them to
    # usage_log in batches, off the reply path (PERF-03): a pass starts once
    # this many rows have come in, or this long after the first, whichever
    # comes first. While Postgres is away a pass is tried again every
    # usage_writer_retry_s (sooner when a row comes in). At shutdown the last
    # pass gets usage_flush_timeout_s; what it leaves waits for the next start.
    usage_batch_max_rows: int = Field(default=200, ge=1)
    usage_batch_max_wait_ms: int = Field(default=250, ge=0)
    usage_writer_retry_s: float = Field(default=5.0, gt=0)
    usage_flush_timeout_s: float = Field(default=5.0, ge=0)
    # The gateway's own paid calls (the classifier, the semantic cache's
    # embeddings, shadow traffic) leave usage rows (purpose gateway_internal)
    # attributed to the tenant whose request caused them. Off: they are not
    # charged to the tenant's budget, nor counted in /v1/usage or a ledger
    # rebuild. On: they are, like the tenant's own calls.
    gateway_internal_counts_against_caps: bool = False
    # How long one instance reuses a key lookup. A key revoked through another
    # instance keeps working here for up to this long.
    key_cache_ttl_s: float = Field(default=30.0, ge=0)
    # While the key store cannot be asked (a Postgres failover), a key it
    # vouched for this recently goes on working on this instance for chat,
    # embeddings and the model list, with the plan it had then; every other
    # call, and every other key, is a 503. So a key revoked through an
    # instance that still reaches Postgres can work here for up to this long
    # when this one does not. It is also how long Postgres may be away before
    # GET /v1/health/ready says so. 0 = neither.
    key_cache_stale_s: float = Field(default=600.0, ge=0)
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
    max_body_bytes_chat: int = Field(default=32 * 1024 * 1024, gt=0)
    max_body_bytes_embeddings: int = Field(default=8 * 1024 * 1024, gt=0)  # /v1/embeddings and /v1/rag/*
    max_body_bytes_default: int = Field(default=1024 * 1024, gt=0)
    # The JSON keys and values one body may hold, and how deep it may nest
    # (app/gateway/body.py): each becomes a Python object, so 25 MiB of small
    # keys held the event loop for seconds and took 700 MiB, where 25 MiB of
    # text takes neither. Text of any length counts as one value. Embeddings
    # have room for OpenAI's 300,000 token ids a request.
    max_json_values: int = Field(default=100_000, gt=0)
    max_json_values_embeddings: int = Field(default=350_000, gt=0)  # /v1/embeddings and /v1/rag/*
    max_json_depth: int = Field(default=100, gt=0)
    # A chat request's tools and response_format together, as JSON.
    max_chat_schema_bytes: int = Field(default=1024 * 1024, gt=0)
    # How long a body may take to arrive, from when it is first read; then a
    # 408. 32 MiB in 120 s is 2.3 Mbit/s. (Writes have tenant_write_deadline_s
    # besides, for the body and the write together.) A client that takes nothing
    # at all for as long, while a reply waits for it, is let go of
    # (app/gateway/reply.py).
    body_read_timeout_s: float = Field(default=120.0, gt=0)
    # Memory that request bodies hold at once, in this process: each counts from
    # its first byte until its response has been sent. What counts is what a
    # body takes in Python, not its size on the wire: twice that for plain text,
    # three times for an image, up to six times for text with an emoji, about
    # 1 KB for a message however short (app/gateway/body.py).
    # Past its own share, which counts a body's announced size, a tenant gets a
    # 429 tenant_concurrency_limit; past three times what is still free of the
    # total, which counts what has come in, a 503 gateway_overloaded, so a few
    # tenants cannot take all of it. One body alone always fits, and one of up to
    # 256 KiB (as counted) is never refused for the total, unless its tenant's
    # unread replies alone hold more than that. The vectors a call
    # asks for count as well, 768 bytes each and 5 a number (app/rag/embeddings.py),
    # and a tool's result, the documents a search found, and a reply of over
    # 64 KiB until it has been read (app/gateway/reply.py).
    # In the 1.5 GiB an instance is advised, the total leaves room for the process
    # itself (about 200 MiB), the small bodies beside it (128 MiB at most), the
    # RAG documents (128 MiB) and
    # what one call takes for a moment while it is written for its provider
    # (about 250 MiB for 32 MiB of text with an emoji). Raise it with the memory.
    max_body_bytes_in_flight_per_tenant: int = Field(default=128 * 1024 * 1024, gt=0)
    max_body_bytes_in_flight: int = Field(default=320 * 1024 * 1024, gt=0)

    # --- USD budgets (app/budget) ---
    budget_enabled: bool = True
    # Caps for tenants whose own policy sets none. None = uncapped.
    budget_default_monthly_usd: float | None = Field(default=None, ge=0)
    budget_default_daily_usd: float | None = Field(default=None, ge=0)
    # A reservation whose request never settles (a crashed instance) is
    # forgotten after this long. Longer than any request can run.
    budget_reservation_ttl_s: int = Field(default=900, gt=0)
    budget_store_timeout_s: float = Field(default=2.0, gt=0)
    # The input bound counts this many UTF-8 bytes per token. 1 is a true
    # upper bound: a byte-level tokenizer never makes more tokens than bytes,
    # and dense text (base64, CJK, emoji) runs well past one token per two
    # bytes, which the old default of 2 assumed. A value above 1 would make the
    # budget hold an under-estimate again, so it is refused at startup.
    budget_bytes_per_token: float = Field(default=1.0, gt=0, le=1.0)
    # The least one image is held at. Each model is held at the most one image
    # can bill on it (the catalog's max_image_tokens: gpt-4o-mini 48,169, and
    # a model the catalog lacks the same) when that is higher.
    budget_tokens_per_image: int = Field(default=5000, gt=0)
    # Output assumed when a request sets no max_tokens and its provider has no
    # default of its own (the Anthropic adapter has one).
    budget_assumed_output_tokens: int = Field(default=16384, gt=0)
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
    vllm_routing_policy: Literal["round_robin", "least_outstanding", "prefix_aware"] = "prefix_aware"
    prefix_chars: int = Field(default=2048, gt=0)
    bounded_load_eps: float = Field(default=0.25, ge=0)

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
    # A connect gives up after postgres_connect_timeout_s (asyncpg's own default
    # is 60 s, so a host that drops packets held a start for a minute); one
    # statement after postgres_command_timeout_s (the index builds have their own).
    postgres_connect_timeout_s: float = Field(default=10.0, gt=0)
    postgres_command_timeout_s: float = Field(default=30.0, gt=0)
    # The most connections this process's Postgres pool opens. Usage rows, key
    # lookups, the admin API and RAG share it, and nothing a chat's reply waits
    # for is in it. The server needs room for this times the instances, and
    # about 20 more (OPERATIONS.md, Sizing).
    postgres_pool_max_size: int = Field(default=10, gt=0)
    # Startup applies the schema migrations this build needs (app/core/migrations.py).
    # Off: the one-off job `python -m app.migrate` applies them, and a start
    # that finds the schema behind this build refuses to serve.
    migrate_on_start: bool = True

    default_strategy: str = ""  # retired (RETIRED_SETTINGS)
    # The tier "auto" sends a prompt the classifier calls "medium" (most real
    # prompts). "cheap": the last eval (benchmarks/results/routing_quality.json,
    # n=500) found the cheap tier within 0.4 points of the premium one at 7.6%
    # of the cost, where "standard" (falling to premium) sent 98.6% to premium.
    routing_medium_tier: Literal["cheap", "standard", "premium"] = "cheap"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"     # premium tier
    anthropic_cheap_model: str = ""                # e.g. "claude-haiku-5-5"; empty = no cheap Anthropic tier
    openai_api_key: str = ""
    vllm_base_url: str = "http://localhost:11434/v1"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Anthropic request defaults (app/adapters/anthropic.py).
    anthropic_prompt_caching: bool = True       # request-level cache_control on every call
    # Each tenant's Claude cache entries its own: a scope block holding the
    # tenant's upstream ID opens every cached prefix (X-PROMPTCACHE-SIDECHANNEL).
    # Off: tenants share entries for identical prefixes, and a reply's cache
    # hits can tell one tenant that another sent the same prefix lately.
    # Unset = on in auth_mode "keys", where tenants are strangers to each
    # other, and off in "open". On costs a cache write of a shared prefix per
    # tenant, where one served them all (README, Auth and keys).
    anthropic_cache_per_tenant: bool | None = None

    @property
    def keeps_claude_caches_apart(self) -> bool:
        """anthropic_cache_per_tenant, or auth_mode's choice while it is unset."""
        if self.anthropic_cache_per_tenant is None:
            return self.auth_mode == "keys"
        return self.anthropic_cache_per_tenant

    anthropic_refusal_fallbacks: bool = True    # fallbacks: "default" on models that offer it
    anthropic_default_max_tokens: int = Field(default=16000, gt=0)  # when the caller sets no output limit

    # Model catalogs: the model each provider serves for "auto"/"default", and
    # comma-separated globs of the other names it serves exactly. A request
    # naming a model no catalog lists gets 404 model_not_found.
    openai_default_model: str = "gpt-4o-mini"
    openai_models: str = "gpt-*,chatgpt-*,o1*,o3*,o4*"
    groq_default_model: str = "llama-3.3-70b-versatile"
    groq_models: str = "llama-*,meta-llama/*,openai/gpt-oss-*,qwen/*,moonshotai/*,gemma2-*"
    vllm_default_model: str = "email-classifier:latest"
    vllm_models: str = ""

    ewma_alpha: float = Field(default=0.3, gt=0, le=1)

    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=3600, gt=0)
    cache_ttl_jitter: float = Field(default=0.1, ge=0, lt=1)
    cache_similarity_threshold: float = Field(default=0.95, gt=0, le=1)  # a cosine similarity
    cache_embedding_model: str = "text-embedding-3-small"
    cache_embedding_dim: int = Field(default=1536, gt=0)
    # The semantic cache embeds each eligible prompt before the call. Empty
    # base URL = OpenAI's API, used only when the OpenAI key is set; with
    # neither there is no semantic cache (the exact cache stays on). Another
    # endpoint (a local embedding server) gets its own key, never OpenAI's.
    cache_embedding_base_url: str = ""
    cache_embedding_api_key: str = ""
    # The most an embedding may cost a request: a slow or unreachable endpoint
    # (egress blocked by a firewall) is a cache miss after this, not a stall.
    cache_embedding_timeout_s: float = Field(default=2.0, gt=0)
    # The semantic cache answers only for a tenant whose plan sets
    # semantic_cache. It embeds the last user turn; a longer one than this is
    # skipped: a long text's embedding hardly moves when one fact in it does.
    cache_semantic_max_chars: int = Field(default=2000, gt=0)
    # The most answers kept per tenant and conversation so far (a partition);
    # past it the oldest go. A lookup reads and scores every one of them.
    cache_semantic_max_entries: int = Field(default=200, gt=0)

    rate_limit_enabled: bool = True
    rate_limit_capacity: int = Field(default=100, gt=0)
    rate_limit_refill_rate: float = Field(default=10.0, gt=0)
    rate_limit_cost_per_request: int = Field(default=1, gt=0)

    quota_enabled: bool = True
    quota_daily_token_limit: int = Field(default=1_000_000, gt=0)
    quota_monthly_token_limit: int = Field(default=10_000_000, gt=0)
    # While Redis cannot be asked: "local" counts in this process (a limit
    # then holds per process, so up to N times looser with N processes);
    # "closed" refuses with a 503 limits_unavailable and a Retry-After. A
    # plan's rate_limit_on_outage and quota_on_outage choose for its tenant.
    # USD budgets always refuse (app/ratelimit/outage.py).
    rate_limit_on_store_outage: Literal["local", "closed"] = "local"
    quota_on_store_outage: Literal["local", "closed"] = "closed"

    # Retired: no code reads it (RETIRED_SETTINGS). Kept so that an env file
    # that still sets it starts, with a warning.
    fair_queue_enabled: bool = True

    circuit_breaker_failure_threshold: int = Field(default=5, gt=0)
    circuit_breaker_cooldown_seconds: int = Field(default=15, gt=0)
    # Test calls out at once after a cooldown (one tenant never has them all, above 1): the first to succeed closes
    # the breaker, and every other call is refused meanwhile. One that fails gives its place to another call; the
    # breaker opens again when those of two tenants have failed. With 1 a finished outage goes on for as long as that
    # call takes; more also send a provider that still hangs more calls, which it may bill.
    circuit_breaker_half_open_max_calls: int = Field(default=3, gt=0)
    # A half-open test call with no verdict for this long reopens the breaker,
    # for a new test after the cooldown. It bounds a lost test call (one that
    # ended on a path that records nothing), not the longest call: Claude's
    # calls stream, and their 120 s read timeout applies between chunks, so a
    # healthy long reply can outlast it. Then one more test call goes out after
    # the cooldown; the first is not cut off, and its success still closes the breaker.
    circuit_breaker_half_open_timeout_s: float = Field(default=150.0, gt=0)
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
    health_check_interval_s: float = Field(default=10.0, gt=0)
    health_check_failure_threshold: int = Field(default=3, gt=0)
    health_check_timeout_s: float = Field(default=5.0, gt=0)

    # Attempts in flight to providers, in this process: a backstop under
    # gateway_max_in_flight (each request makes one attempt at a time), so it
    # used to be the only cap, at 50, and one tenant's calls took every slot.
    # Past it, a call is a 503 gateway_overloaded.
    retry_budget_max_concurrent: int = Field(default=512, gt=0)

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
    # The connections each provider's calls may hold at once, comma-separated:
    # "anthropic=800,vllm=64" (app/adapters/pool.py), for vLLM on each
    # replica. A provider not listed has gateway_max_in_flight, so every call let in finds one.
    upstream_max_connections: str = ""
    # The most of gateway_max_in_flight that calls to one backend (a chat provider's account, an MCP tool server, the
    # embeddings API) may take: one that hangs, until its breaker opens (upstream_read_timeout_s), otherwise fills the
    # gateway for the tenants of the others. One that looks hung may take this share only of what the calls to the
    # others leave, so that several that hang leave some too (app/resilience/in_flight.py). Past it a call goes
    # to its next provider, or gets a 503 gateway_overloaded at once. A lone chat provider may take every place, one in
    # upstream_max_connections has that number instead, and 1 turns this off.
    provider_in_flight_share: float = Field(default=0.75, gt=0, le=1)
    # A provider that answers 429 or "overloaded" with a Retry-After gets no
    # more calls of that tenant for that model on that account until it has
    # passed, for at most this long, and no tenant's once a second one has
    # been told to wait (app/resilience/retry_after.py).
    upstream_retry_after_max_s: float = Field(default=60.0, gt=0)
    # The LLM complexity classifier for "auto" requests: past this, the
    # heuristic's guess is used. It runs in front of the call (PERF-11).
    classifier_timeout_s: float = Field(default=2.0, gt=0)
    # The longest one check of a strict JSON schema may run, before a Claude
    # call (can the schema be run?) and after it (does the reply keep it?).
    # The caller wrote the schema, and a pattern in it can take for ever, so
    # past this its process is killed (app/adapters/schema_check.py). A
    # normal check takes about a millisecond.
    strict_schema_check_limit_s: float = Field(default=2.0, gt=0)

    # --- Fair share (app/resilience/in_flight.py, app/resilience/upstream_share.py) ---
    # Calls to a model route (chat, embeddings, RAG) in flight in this
    # process, for every tenant together: overload protection only. Past it,
    # a 503 gateway_overloaded with Retry-After. Each tenant also has its
    # own in-flight limit, from its plan (Limits.max_in_flight), past which
    # it gets a 429 tenant_concurrency_limit.
    gateway_max_in_flight: int = Field(default=512, gt=0)
    # The most of them a tenant gets from its rate limit alone: one plan of
    # 10,240 requests a minute used to be worth all 512. A plan that asks for
    # more by name (max_in_flight) gets it, with a warning in the admin API's reply.
    tenant_in_flight_share: float = Field(default=0.5, gt=0, le=1)
    # The most messages, tools, and content parts, tool calls and reasoning
    # details in all messages, one chat request may hold, checked before the
    # body is validated: validation time grows with the count, and a 32 MiB
    # body can hold millions of tiny messages (app/gateway/request_caps.py).
    max_chat_messages: int = Field(default=4096, gt=0)
    max_chat_content_parts: int = Field(default=4096, gt=0)
    max_chat_tools: int = Field(default=1024, gt=0)
    max_chat_tool_calls: int = Field(default=4096, gt=0)
    max_chat_reasoning_details: int = Field(default=4096, gt=0)
    # The most characters of JSON the schemas a reply is held to may have, all
    # of one request's together (response_format's, and those of strict tools).
    # They are walked, and rewritten for Claude, on the event loop: about 40 ms
    # at this size, over a second at 10 MB (app/gateway/models.py).
    json_schema_max_chars: int = Field(default=262_144, gt=0)
    # Each provider account's own request rate limit, as this process may
    # use it, comma-separated: "anthropic=4000,openai=5000" (requests a
    # minute). Each tenant gets a share weighted by its plan's rate limit,
    # and may borrow what other tenants leave unused. A provider not listed
    # is not shared out. Several gateway processes on one account: divide
    # the account's limit among them.
    upstream_requests_per_minute: str = ""
    # The same for the account's input tokens a minute, "anthropic=2000000".
    # A call counts at the budget hold's size (a token per byte, so about
    # four times too much for English text) until the provider has counted
    # it, then at that count.
    upstream_input_tokens_per_minute: str = ""
    # The same for its output tokens a minute, "anthropic=400000". A call counts
    # at the most its answer may have (its max_tokens, or the default sent for
    # it) until the answer is done, so where this is set clients should send a
    # max_tokens near what they need.
    upstream_output_tokens_per_minute: str = ""

    # Off by default: an experiment silently moves traffic to another model.
    experiments_enabled: bool = False
    ab_split_percentage: float = Field(default=0.5, ge=0, le=1)
    ab_variant_a_provider: str = "openai"
    ab_variant_b_provider: str = "anthropic"

    shadow_traffic_enabled: bool = False  # off by default: every shadow call is billed
    shadow_traffic_percentage: float = Field(default=0.1, ge=0, le=1)
    shadow_target_provider: str = "vllm"

    drift_detection_enabled: bool = True
    drift_detection_interval: int = Field(default=300, gt=0)
    drift_threshold: float = Field(default=0.1, gt=0)

    eval_sample_rate: float = 0.1  # retired (RETIRED_SETTINGS)
    # Feedback (POST /v1/feedback): Postgres keeps every entry, up to so many
    # bytes for one tenant (nothing deletes old ones); this process
    # keeps only the newest ones in memory, for stats while Postgres is away.
    # A comment is a sentence or two, not a document.
    feedback_memory_max_entries: int = Field(default=1000, gt=0)
    feedback_max_comment_chars: int = Field(default=2000, gt=0)
    # What one tenant's may take of Postgres, and what it may write of it in an hour (app/core/tenant_storage.py).
    feedback_max_bytes_per_tenant: int = Field(default=256 * 1024 * 1024, gt=0)

    rag_enabled: bool = True
    # Each stored document records the model its vector was made with, and
    # dense search compares a query only with vectors of this model. A store
    # that holds documents of another model (the setting was changed) refuses
    # the start, since their vectors cannot be compared with this model's:
    # set the model back, or re-embed or delete them. "hide" starts anyway,
    # with those documents left out of dense search (keyword search still
    # finds them) until they are re-embedded.
    # (A model name's characters only: it becomes the column's default, app/core/database.py.)
    rag_embedding_model: str = Field(default="text-embedding-3-small", max_length=128,
                                     pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
    rag_other_embedding_models: Literal["refuse", "hide"] = "refuse"
    rag_embedding_dim: int = RAG_EMBEDDING_COLUMN_DIM
    rag_top_k: int = Field(default=10, gt=0)
    rag_rerank_top_k: int = Field(default=5, gt=0)
    rag_cache_ttl: int = Field(default=1800, gt=0)
    # The most retrieved text one chat request gets (UTF-8 bytes; the rest of
    # the context is cut). Its cost is reserved on top of the request's bound.
    rag_max_context_bytes: int = Field(default=64 * 1024, gt=0)
    # Limits on text sent to the embedding model (/v1/embeddings, /v1/rag/*),
    # which the gateway's own key pays for. OpenAI takes at most 2048 inputs
    # and 8192 tokens per input; 32 KiB is about that many tokens.
    embedding_max_inputs: int = Field(default=2048, gt=0)
    embedding_max_input_bytes: int = Field(default=32 * 1024, gt=0)
    # What one tenant's documents may take of Postgres, whose disk every tenant shares, and what it may write of them
    # in an hour, for a plan that sets no rag_storage_bytes (app/core/tenant_storage.py). 1 GiB is some 110,000 short
    # documents with their vectors.
    rag_storage_max_bytes_per_tenant: int = Field(default=1024 ** 3, gt=0)
    # What all tenants' documents together may hold of this process's memory
    # (the keyword index). Past it the oldest leave, of the tenants that used
    # theirs longest ago first; a keyword search loads its tenant's back.
    # More tenants searching at once than fit here load theirs over and over.
    # 128 MiB is some 80,000 documents of 300 letters, and what the 1.5 GiB an
    # instance is advised has left beside the bodies in flight (above).
    rag_memory_max_bytes: int = Field(default=128 * 1024 * 1024, gt=0)
    # What one tenant's may hold of it, never more than nine tenths. Past either
    # cap the tenant's oldest documents leave memory; Postgres keeps them.
    # Bytes are what each document's objects hold, sized one by one: its id,
    # text, keyword-index tokens, embedding and metadata (app/rag/store.py).
    rag_memory_max_documents_per_tenant: int = Field(default=2000, gt=0)
    rag_memory_max_bytes_per_tenant: int = Field(default=64 * 1024 * 1024, gt=0)
    # What the start loads from Postgres into that memory, for all tenants
    # together (the newest documents first; 0 loads none, and each tenant's
    # are loaded when it first searches).
    rag_warm_max_bytes: int = Field(default=128 * 1024 * 1024, ge=0)

    @field_validator("rag_embedding_dim")
    @classmethod
    def _fits_the_vector_column(cls, dim: int) -> int:
        # The column is vector(1536): every upsert and query of another size fails.
        if dim != RAG_EMBEDDING_COLUMN_DIM:
            raise ValueError(f"rag_embedding_dim is {RAG_EMBEDDING_COLUMN_DIM}: rag_documents.embedding is "
                             f"vector({RAG_EMBEDDING_COLUMN_DIM}), and a vector of another size cannot be stored")
        return dim

    # MCP tools, off unless the operator turns them on. With them on, a tenant
    # may list and call only the tools its plan grants (the plan's limits
    # "mcp_tools", globs; a key's own "mcp_tools" can only narrow them), and
    # these globs, comma-separated, are the grant of a plan that sets none.
    # Empty = no tool until granted; "*" = every registered tool.
    mcp_enabled: bool = False
    mcp_default_tools: str = ""
    mcp_health_check_interval: int = 30  # retired (RETIRED_SETTINGS)
    mcp_circuit_breaker_threshold: int = Field(default=3, gt=0)
    mcp_circuit_breaker_cooldown: int = Field(default=10, gt=0)
    # The most bytes of a tool server's answer that are read: a larger one is
    # refused, since it is held in memory whole and read on the event loop.
    # It may hold max_json_values, as a chat's body, and counts in
    # max_body_bytes_in_flight at what it takes (app/mcp/connection.py).
    mcp_max_result_bytes: int = Field(default=4 * 1024 * 1024, gt=0)

    # Log lines (app/observability/logs.py): JSON lines on stdout by default,
    # each with its request's ids; "text" reads better on a laptop. The level
    # is the gateway's own lines'; libraries say only what went wrong.
    log_format: Literal["json", "text"] = "json"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    tracing_enabled: bool = True
    tracing_service: Literal["langfuse"] = "langfuse"
    otlp_exporter_endpoint: str = "http://localhost:4318/v1/traces"  # empty = no OTLP export
    # The share of the traces this gateway starts that go to the OTLP collector; one with a failed span
    # always goes (app/observability/trace_export.py). A caller's own trace follows the caller's
    # sampled flag instead. 1 = every trace, 0 = the failed ones only. Langfuse keeps every call of
    # both kinds (it has a sample rate of its own), except those a caller marked "not sampled".
    trace_sample_ratio: float = Field(default=1.0, ge=0, le=1)
    # Tenants (registry names, comma-separated) whose prompt and answer text
    # go onto their traces, OpenTelemetry and Langfuse alike; "*" = every
    # caller, open mode included. Empty = none: a trace store has its own
    # access rules and retention, and every tenant's traces share it, so
    # message text is opt-in (as the OpenTelemetry GenAI conventions advise).
    # The log follows it too, for error texts that may quote a request (app/observability/log_words.py).
    trace_content_tenants: str = ""

    # Langfuse settings
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # Retired: the LangSmith backend sent nothing (RETIRED_SETTINGS).
    langsmith_api_key: str = ""
    langsmith_project: str = ""
    langsmith_endpoint: str = ""


# Settings no code reads any more: an env file that still sets one starts,
# with a warning that it has no effect.
RETIRED_SETTINGS = {
    "fair_queue_enabled": "the fair queue was replaced by per-tenant in-flight limits (package 5)",
    **dict.fromkeys(("langsmith_api_key", "langsmith_project", "langsmith_endpoint"),
                    "the LangSmith backend never sent anything to LangSmith, and is gone"),
    "default_strategy": "\"auto\" is always routed by complexity (IntelligenceAware), or by a tenant's routing config",
    "eval_sample_rate": "nothing samples requests for evaluation",
    "mcp_health_check_interval": "MCP replicas are marked by their calls' failures, not by a probe",
}
# INFERROUTE_ names that are not settings: the test harness's (tests/, the
# Makefile, CI) and the benchmark script's (benchmarks/rerun_routing_quality.sh),
# which starts a gateway in its own environment.
_NOT_SETTINGS = ("INFERROUTE_TEST_", "INFERROUTE_REQUIRE_MESHLOOP", "INFERROUTE_BENCH_")
# A client's names for reaching the gateway (README's quick start, meshloop's
# inferroute preset): they share a shell, a compose env or a ConfigMap with
# the gateway, which must start beside them.
_CLIENT_NAMES = frozenset({"INFERROUTE_API_KEY", "INFERROUTE_BASE_URL"})


class UnknownSettings(RuntimeError):
    """An INFERROUTE_ environment variable names no setting."""


def unknown_setting_names(environ: Mapping[str, str]) -> list[str]:
    """The INFERROUTE_ names in `environ` that name no setting (environment names are case-insensitive)."""
    known = {ENV_PREFIX + name.upper() for name in Settings.model_fields}
    return sorted(name for name in environ
                  if name.upper().startswith(ENV_PREFIX) and name.upper() not in known
                  and not name.upper().startswith(_NOT_SETTINGS) and name.upper() not in _CLIENT_NAMES)


def check_setting_names(config: "Settings", environ: Mapping[str, str] | None = None) -> None:
    """Refuse (or, with unknown_settings "warn", log) INFERROUTE_ names that set nothing; warn about retired ones."""
    environ = os.environ if environ is None else environ
    unknown = unknown_setting_names(environ)
    if unknown:
        message = ("these environment variables name no setting, so they change nothing: "
                   + "; ".join(_with_suggestion(name) for name in unknown)
                   + ". Fix or remove them (INFERROUTE_UNKNOWN_SETTINGS=warn starts anyway)")
        if getattr(config, "unknown_settings", "refuse") == "refuse":
            raise UnknownSettings(message)
        logger.warning(message)
    for name, why in RETIRED_SETTINGS.items():
        if name in getattr(config, "model_fields_set", ()):
            logger.warning("%s%s is set but has no effect: %s. Remove it", ENV_PREFIX, name.upper(), why)


def _with_suggestion(name: str) -> str:
    known = [ENV_PREFIX + field.upper() for field in Settings.model_fields]
    close = difflib.get_close_matches(name.upper(), known, n=1, cutoff=0.8)
    return f"{name} (did you mean {close[0]}?)" if close else name


settings = Settings()
