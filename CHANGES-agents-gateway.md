# What changed on the agents-gateway branch, and why

InferRoute was a router for one prompt at a time. This branch makes it a gateway that meshloop agents run through, for products where many tenants share one gateway (distribution-os, Video Studio). Four builders did the work: the agent contract (A), keys and money (B), streaming and observability (C), and proof plus docs (D). Three reviewers then probed it (protocol, money and security, regressions and operability), and what they confirmed was fixed in section 14. The working tree differs from the index (your 12-15 Dec work) by exactly this.

Tests: 912 in all. Locally, 902 pass, 9 skip (4 need Redis on :6390, 5 a throwaway Postgres), and 1 is an expected failure that records a meshloop gap (see the end). With Redis and the two Postgres servers, 911 pass.

## 1. The chat endpoint speaks OpenAI's format, all of it

- **Requests.** The whole OpenAI chat-completions body is accepted: tools, `tool_choice`, tool turns (an assistant turn with `content: null` and `tool_calls`, then `role: tool` results), images, `response_format`, `reasoning_effort`, sampling settings, stream options. Before, a message was only role plus text, so an agent's tool turns could not get through at all.
- **Strict about what it cannot honour.** An unknown field, or one InferRoute cannot honour (`n` > 1, `logprobs`), is a 400 that names it. Before, unknown fields were dropped in silence. Why: a dropped field quietly changes the answer.
- **InferRoute's own fields stay inside.** `metadata` and `namespace` never reach a provider: adapters build each upstream body from an allow-list.
- **Responses.** OpenAI's `chat.completion`. `usage.prompt_tokens` counts every prompt token, cached ones too, and `prompt_tokens_details` holds cache reads and writes. `cost_usd` sits at the top, and `x_routing` says which model really answered, plus cache status, cost status, dropped params and any fallback. Why: these are exactly the fields meshloop reads for its cost books and its event log.

## 2. Claude through the official SDK

- `app/adapters/anthropic.py` uses the `anthropic` SDK, with the SDK's own retries off so InferRoute's failover decides.
- Prompt caching is on by default. Cache reads and writes are reported and billed at their own rates.
- Server-side refusal fallbacks (`fallbacks: "default"`) on the models that offer them. The reply names the model that answered, and each attempt is billed at its own model's rates.
- `temperature` and `top_p` are no longer sent to current Claude models, which reject them. They are listed in `x_routing.dropped_params` instead. The default output cap is 16000 tokens.
- Claude's stop reasons map to OpenAI's finish reasons: `max_tokens` becomes `length`, `tool_use` becomes `tool_calls`, `refusal` becomes `content_filter`.
- The OpenAI adapter forwards an allow-list of fields and reads cached tokens. The vLLM adapter is now the OpenAI adapter with different defaults.

## 3. The model you name is the model that answers

- `"auto"` lets the router choose. Any other name pins the request to exactly that model: failover happens only among providers that serve it, and a name nobody serves is a 404 `model_not_found`. `"provider/model"` picks the provider too.
- Each provider has a catalog: its default model and the name patterns it serves (`INFERROUTE_*_DEFAULT_MODEL`, `INFERROUTE_*_MODELS`).
- Why: an agent's turns must never change model behind its back.

## 4. Errors a client can act on

- Every failure is an OpenAI-shaped error, and its status says whose fault it was. For a pinned model, a provider's 400, 404, 413 or 422 comes back as itself, with no failover and no retry. For `"auto"` the gateway chose the provider, so such a refusal moves on to the next one, and the caller gets the 4xx only when every provider tried refused. Every provider rate-limited gives a 429 with `Retry-After` in seconds; every provider failed gives a 502; nothing could be tried gives a 503; a failure inside the gateway is a 500 `internal_error` that names nothing.
- Before, any provider error became a 502, so clients retried requests that could never succeed.
- Provider API keys are scrubbed from error messages.

## 5. Pricing that follows the model

- `app/routing/pricing.py` holds each model's USD rates per 1M tokens for input, output, cache reads and cache writes, plus long-context tiers. A dated snapshot is priced as its family.
- A model with no price gets `cost_usd: null` and `cost_status: "unknown"`, never another model's rate and never 0.
- Why: meshloop stops a budgeted run on an unknown cost instead of guessing.

## 6. Caches that are safe for agents

- The exact cache's key covers every field that can change the answer (tools, output format, sampling), and every entry belongs to one tenant.
- The semantic cache skips requests with tools, tool turns, a JSON schema or images: similar text is not a similar request there.
- `Cache-Control: no-store` or `no-cache` per request. A cached reply costs 0.0 and says so.

## 7. Keys, tenants and plans

- `auth_mode` "keys" is the default: every call needs an `ir_` key, and only its SHA-256 hash is stored (a JSON file, or Postgres in production). Open mode (any bearer string) remains for local development, for callers on this machine only (section 14), and `server.py` refuses to serve the network without keys.
- A key belongs to a tenant. A tenant's plan sets requests per minute, daily and monthly tokens, daily and monthly USD. A key can add limits of its own and a model allowlist (403 `model_not_allowed`).
- An admin token, an admin HTTP API (`/v1/admin/keys`, `/v1/admin/tenants`) and a CLI (`python -m app.admin`). A new key is shown once.
- CORS is off by default. Every response carries `X-Request-Id`.
- Why: several products and customers share one gateway, and each must be identified, limited and billed on its own.

## 8. USD budgets

- Before any provider is called, the gateway reserves an upper bound of what the call can cost. After the call it settles at the true cost. One Redis Lua script does the check-and-hold, so concurrent calls cannot overspend.
- A call that does not fit gets a 402 `budget_exceeded`. A capped tenant naming a model with no price gets a 400 `model_price_unknown`. If the budget store is down, a capped tenant gets a 503 rather than run unmetered.
- Why: a runaway agent loop must stop at the cap, not after the bill.

## 9. Token quotas, checked before the call

- The quota is checked before any provider is called and counted after. Before, it was checked after the call, so a reply that was already billed could be thrown away with a 429 and its spend never logged.
- `Retry-After` is a delay in seconds. A key can have a quota of its own.

## 10. Usage you can query

- `usage_log` gains `request_id`, `key_id`, `requested_model`, cache read and write tokens, `finish_reason` and `metadata`, added in place when the gateway starts. The exact cost goes to a new `cost_usd_exact` column with 10 decimals, since `cost_usd`'s 6 rounded a short Haiku call by 14%, and widening `cost_usd` in place would rewrite the whole table at startup.
- Call metadata comes from OpenAI's `metadata` field or an `X-InferRoute-Metadata` header.
- `GET /v1/usage` covers any date range, grouped by day, model, provider, key or `metadata.<key>`, and shows the live budget and quota. With Postgres down it still answers, with the budget and quota and `usage_store: "unavailable"`.

## 11. Streaming

- `"stream": true` streams OpenAI's chunk format, tool-call pieces included, with the usage chunk (`cost_usd`, `x_routing`) when `include_usage` asks for it, then `[DONE]`.
- A failure before the first byte keeps its HTTP status. After it, the failure arrives as an error event.
- A stream settles its budget, quota and usage row exactly once, however it ends: finished, failed, or the client gone.

## 12. Models list, metrics, traces, health

- `GET /v1/models` and `/v1/models/{model}`: OpenAI's list, plus prices from the same table that bills, context window, output limit and capabilities. A key sees only the models it may use.
- Prometheus gets billed tokens and cost per tenant and model, calls of unknown cost, time to first token and provider health. The circuit-breaker gauge now follows the breaker's state. The scrape needs the metrics token or the admin token (section 14).
- Every response carries `X-Trace-Id` and `X-Span-Id`, a crash's 500 included, and a caller's `traceparent` is honoured. Exported traces use the same id as the usage row.
- Health probes run concurrently, each with a timeout. A provider leaves routing only after 3 failed probes in a row, and comes back on the first success. Before, one failed probe took a working provider out of routing.

## 13. Proof and docs

- `tests/contract/test_meshloop_contract.py`: 23 tests that run real meshloop agents through the real app, with fakes only at the provider end (the Anthropic SDK over a mock transport, and OpenAI's HTTP). They cover tool runs on Claude and OpenAI with tool-call ids intact; cache tokens and cost to the cent; pinned, snapshot, "auto" and fallback models in meshloop's log; output-limit and refusal stops; unknown prices with and without a budget; 402, 400, 404, 401 and 429 handling; a resumed run whose log holds a tool turn; the response cache; metadata attribution.
- Each check was proven to bite: 14 bugs were put into InferRoute one at a time (each file restored byte for byte afterwards), and every one made a contract test fail.
- README: the API section is rewritten from what the code returns today (the examples were captured from the running app), and a "Use it from meshloop" section was added, whose snippets were run against the app. Stale claims were fixed: the middleware order, "all providers failed → 503", per-1K pricing, the scoring formula, the fair queue, the breaker cooldown, the test counts, and three unmeasured percentages.

## 14. After review: what the probes found, and the fix

Each finding was reproduced with its probe first, and each fix has a test that fails without it.

**The protocol**

- A Claude reply stopped with `schema_enforcement_failed` is never handed back as an answer: it is a 502 (`"auto"` fails over), so an agent never runs tool calls that broke their schema. A JSON schema (`response_format`, strict tools) is rewritten with `anthropic.transform_schema` into what Claude enforces, and the reply is checked against the caller's own schema.
- A tool call cut off by the output cap is dropped, in the plain and the stream path: the SDK had repaired it into valid JSON with fields missing. Earlier, complete calls are kept.
- Conversations are put in the shapes Claude accepts: a system message in mid-conversation goes where Claude takes one (a `<system-reminder>` in the next user turn on models that take none there), never between tool results. An assistant-first conversation, one with no turns, a trailing assistant turn on a model without prefill, empty content, and a forced `tool_choice` on the models that reject it are refused before the call (400 when pinned; `"auto"` moves on).
- OpenAI's out-of-credit and spend-limit 429s (type `insufficient_quota`, or a code such as `credit_balance_exhausted` or `project_spend_limit_exceeded`) are a provider failure: the breaker opens and `"auto"` fails over, instead of a 429 asking the caller to retry in 1 s.
- US-only inference (`usage.inference_geo: "us"`) costs 1.1x; a region with no known price is `cost_status: "unknown"`. The budget bound uses the dearest region.
- OpenAI gets `max_completion_tokens`, which its reasoning models need; vLLM keeps `max_tokens`. vLLM is healthy only while it lists the model `"auto"` sends it.

**Money and security**

- Retrieved RAG context is priced inside the budget hold, and capped per request (`INFERROUTE_RAG_MAX_CONTEXT_BYTES`, 64 KiB). One capped request had spent 12x its cap.
- `/v1/embeddings` and RAG upserts and queries are metered: budget, quota and usage rows, with caps on inputs per request and bytes per input.
- Token quotas reserve the call's token bound up front, so 30 concurrent calls cannot spend a 1,000-token plan 30 times.
- A reservation that expires, or a settle Redis refused, is charged rather than given back. A stream the client leaves is billed at an estimate (`cost_status: "estimated"`), never as free.
- The paid complexity classifier runs inside the budget hold: a tenant over its cap costs the gateway nothing.
- No usage row is lost to a Postgres outage: rows are spooled to a local outbox (`INFERROUTE_USAGE_OUTBOX_PATH`, fsynced JSON lines) and replayed in order once Postgres answers. A row Postgres rejects is logged as an error and counted (`inferroute_usage_rows_dropped_total`).
- `/metrics` needs `INFERROUTE_METRICS_TOKEN` or the admin token. `/v1/health` gives only its status without the admin token. `/v1/mcp/tools` shows replica endpoints (which can hold credentials) to the admin only.
- Open mode serves only callers it can prove are on this machine: not through a proxy or tunnel, not with a foreign `Host` (DNS rebinding), not from a web page whose `Origin` is not listed. It refuses to start with CORS `*`.
- Keys mode refuses to start with the development tenant secret, and every mode with an admin token under 32 characters. Failed authentication is throttled per address (20 per minute; IPv6 by /64; a well-formed `ir_` key is never throttled).
- Request bodies are capped (chat 32 MiB, embeddings and RAG 8 MiB, the rest 1 MiB): 413 `request_too_large`.
- A failure inside the gateway is a 500 `internal_error` whose detail is logged, not a 502 that named internal hosts and code.

**Operating it**

- The migration no longer rewrites a table or holds locks for long: the startup transaction makes only instant changes, such as new columns and new tables (`lock_timeout` 5 s, one advisory lock), indexes are built `CONCURRENTLY` in the background, and a migration that fails is retried in the background while requests are served. The upgrade's cost on a large `usage_log`: the new columns are instant, and the index builds take a while without blocking writes. pgvector is needed only by RAG.
- The semantic cache runs only with an embedding endpoint (the OpenAI key, or `INFERROUTE_CACHE_EMBEDDING_BASE_URL` with its own key), with a 2 s timeout, and writes in the background. Before, it posted every prompt to api.openai.com even without a key.
- Shutdown stops every part even when one fails, and no longer crashes with MCP off.
- The semantic cache works on Python 3.11 (`math.sumprod` is 3.12).
- `tests/test_lifespan.py` drives `app/main.py`'s real wiring. CI installs meshloop at a pinned commit and fails if it is missing.
- `make gateway` runs `python server.py`, which checks the settings. The README quick start sets both secrets.
- `X-RateLimit-Remaining` is left out when the limiter failed open, instead of reading 0.
- The Prometheus container in `docker-compose.yml` reads the metrics token from `.inferroute/prometheus/metrics_token` (see `prometheus.yml`).

## What an existing caller will notice (changed on purpose)

1. A call without an `ir_` key gets a 401. For local use, `INFERROUTE_AUTH_MODE=open`.
2. An unknown request field is a 400 instead of being ignored.
3. A named model is served by exactly that model, or fails with a 404. Only `"auto"` is routed freely.
4. A provider's 400, 404, 413 or 422 comes back as that status, not as a 502. With `"auto"`, the next provider is tried first.
5. `cost_usd` is `null`, not 0, when the price is unknown.
6. `temperature` and `top_p` are not sent to current Claude models.
7. No browser origin may call unless `INFERROUTE_CORS_ALLOW_ORIGINS` names it.
8. An exhausted token quota is refused before the call (429 `quota_exceeded`).
9. A capped tenant is refused with a 402 when a call might not fit. Uncapped tenants see no change.
10. `GET /v1/usage` has a new shape: `by_model`, `by_provider` and `today_requests` are gone (use `group_by`). With Postgres down it is a 200 with `usage_store: "unavailable"` and null totals, where it was a 200 with the old shape.
11. `POST /v1/routing/configs`, the MCP `register` endpoints and `POST /v1/experiments/promote` are admin-only: 403 `admin_disabled` until `INFERROUTE_ADMIN_TOKEN` is set.
12. `/metrics` needs the metrics token or the admin token, the docker-compose Prometheus too. In keys mode, `/v1/health` without the admin token returns only `status` and `service`.
13. Keys mode does not start with the default `INFERROUTE_TENANT_ID_SECRET`, and no mode starts with an admin token under 32 characters.
14. Open mode answers 403 `open_mode_loopback_only` to requests through a proxy or tunnel, with a Host outside `INFERROUTE_OPEN_MODE_ALLOWED_HOSTS`, or from an unlisted web origin, and does not start with CORS `*`.
15. Defaults: `GATEWAY_HOST` is `127.0.0.1` (was `0.0.0.0`), and `EXPERIMENTS_ENABLED` and `SHADOW_TRAFFIC_ENABLED` are off (were on), so running A/B tests and shadow traffic stop on upgrade until they are turned back on.
16. A failure inside the gateway is a 500 `internal_error`, not a 502 with the exception's text.
17. Bodies over the limit are a 413; repeated failed authentication from one address is a 429 `too_many_failed_authentications`.
18. The semantic cache is off without an embedding endpoint (an OpenAI key, or `INFERROUTE_CACHE_EMBEDDING_BASE_URL`).
19. OpenAI receives `max_completion_tokens` instead of `max_tokens`.

## Found and left for later

- **meshloop** (read-only from here): `src/meshloop/providers/openai_compat.py:151` retries a 429 even when its `Retry-After` is longer than the most it will wait (`max_retry_after_s`, 60 s). An exhausted daily quota then costs two 60-second waits before the run fails anyway. It should give up at once when `outcome.retry_after > self.max_retry_after_s`. The contract test for this is a strict xfail, so it will fail loudly the day meshloop is fixed, as a reminder to drop the marker.
- **CI's meshloop pin**: `.github/workflows/ci.yml` installs agent-mesh commit `ef5d1d6`, which is not on GitHub yet (origin/master has no `src/meshloop`). Push agent-mesh first, or CI fails at the install step, on purpose.
- **The classifier's own cost** now runs inside the hold but is still not added to the tenant's cost or usage row. Whether tenants pay for routing overhead is a product decision.
- **The outbox delivers at least once**: if the gateway dies in the middle of a replay, the rows already written are written again on the next start (`usage_log.request_id` has no unique index).
- **Tenant ids are derived from the secret**: keys mode refuses the default, but changing a real secret still starts every tenant afresh. Storing a stable id with each tenant would end that.
- `.env.example` was left alone (env files were out of bounds for this work): it does not list the two secrets or the metrics token.
- The 402 message prints the cap with two decimals, so a cap under a cent reads "$0.00". `cap_usd` in the body is exact.
- `app/ratelimit/fair_queue.py` and `INFERROUTE_FAIR_QUEUE_ENABLED` exist, but nothing in the request path uses them.
- `INFERROUTE_DEFAULT_STRATEGY` has no effect in the running gateway: `app/main.py` always builds the IntelligenceAware strategy.
