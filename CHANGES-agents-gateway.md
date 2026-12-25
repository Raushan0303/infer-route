# What changed on the agents-gateway branch, and why

InferRoute was a router for one prompt at a time. This branch makes it a gateway that meshloop agents run through, for products where many tenants share one gateway (distribution-os, Video Studio). Four builders did the work: the agent contract (A), keys and money (B), streaming and observability (C), and proof plus docs (D). Three reviewers then probed it (protocol, money and security, regressions and operability), and what they confirmed was fixed in section 14. A second review round fixed seven more findings and wrote down what the eighth would take (section 15). A third round found fourteen problems, most in the second round's own fixes, and section 16 fixes them. The working tree differs from the index (your 12-15 Dec work) by exactly this.

Tests: 1062 in all. Without the Postgres test servers, 1033 pass, 28 skip (they need a throwaway Postgres; the 4 Redis tests skip too when nothing answers on :6390), and 1 is an expected failure that records a meshloop gap (see the end). With Redis and the two Postgres servers, 1061 pass.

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

- `app/routing/pricing.py` holds each model's USD rates per 1M tokens for input, output, cache reads and cache writes, plus long-context tiers. A dated snapshot is priced only when the snapshot table lists it (section 15).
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

## 15. Second review: what it found, and the fix

Each finding was reproduced first, with its probe and then a test that failed (against the real Postgres or Redis where the finding is about them). Each fix keeps that test as its regression test, and each was taken out again to watch its tests fail, then put back byte for byte.

**RAG documents belong to one tenant (MS-12)**

- `rag_documents` was keyed by `id` alone, and clients choose the ids ("faq-1"), so one tenant's upsert could overwrite another tenant's document, which that tenant's next query then put into its prompt. The key is now `(tenant_id, namespace, id)`, and a read by id is scoped to the tenant and namespace.
- An existing table is re-keyed in the background after startup, without a long lock: the new unique index is built `CONCURRENTLY`, then the primary key moves onto it in one short transaction that only changes the catalog (`lock_timeout` 5 s; a busy table is retried at the next start). Corrected in section 16: as first shipped, no upsert reached Postgres until the key had moved, while the API said "upserted". Now upserts go in all along, and one that reuses an id another tenant or namespace holds under the old key is a 503 that stores nothing of its batch.

**A billed call always leaves its usage row (MS-04)**

- A NUL or another control character in `metadata` (the body field or `X-InferRoute-Metadata`), or in the model name, made Postgres refuse the usage row after the call was billed, so the spend vanished from the record. Such a request is now a 400 `invalid_value`, before any provider is called. The model name is stripped of surrounding whitespace (a tab-padded name was routed as the plain name but logged as sent), and a name over 256 characters is a 400.
- A row Postgres still refuses, such as a provider's own model name longer than its column, goes in once more with its text made storable (cut to the column; NUL and lone surrogates replaced), marked `usage_log.sanitized`, and counted in `inferroute_usage_rows_sanitized_total`. The tokens and the cost are the record, and a shortened label is worth more than a lost row. The outbox replay does the same.

**Each usage row is written once (OUTBOX-DUP)**

- Every row carries its own id, `usage_log.row_id`, made with the row and kept with it in the outbox. A unique index on it (`idx_usage_log_row_id`, built `CONCURRENTLY` in the background, first of the indexes) refuses a row written before, and the insert reads that refusal, and only that one, as "already written". So a replay cut off after its INSERT writes that row once. Before, a crash in the middle of a replay billed the rows already written a second time. (As first shipped this was `INSERT ... ON CONFLICT DO NOTHING`, which also hid a primary-key clash: section 16.)
- If a replay wrote a row twice before the index existed, the build finds the copy, deletes it (same `row_id`, later `id`) and builds again.
- The key is the row id, not the request id: one request can leave several rows (a RAG query's embedding, then the chat call).
- The outbox now keeps each row by field name. A line an earlier build kept (its 18 INSERT values) is still replayed, once (section 16).

**An attempt that got no answer is paid for, and not sent elsewhere (MS-11)**

- A read timeout, or a connection that dropped while the reply was awaited, was charged $0, logged nowhere, and failed over, so the next provider ran (and billed) the same call again. With the real adapters, 3 such requests made 6 billed attempts and left no usage row and no charge.
- Now such an attempt ends the request: a 504 for a timeout, a 502 for a dropped connection, with a message saying the request reached the provider and was not sent to another. A capped tenant is charged that attempt's own cost bound (at most its reservation; the whole reservation when the model has no price). The attempt leaves a usage row with 0 tokens, `cost_usd` NULL, `cost_status` `unknown` and `routing_decision` `attempt:unanswered`, and counts in `inferroute_unanswered_attempts_total{provider}`. A coalesced request that was handed another request's timeout is not charged for it. Token quotas count every token the attempt held (section 16; as first shipped they gave them back).
- Two cases are not such an attempt (section 16): a connection kept from an earlier call that the server closes before answering never had its request read, and is sent again once; an answer whose head is not HTTP is an unreadable reply, and fails over. Narrowed in section 17: only a close that comes as the request arrives (within 0.25 s of it going out) is sent again. A later one may follow a run, and stays such an attempt.
- Why no failover after a read timeout, though the body was sent (the decision the finding asked for): (1) meshloop's read timeout is 120 s, the same as the gateway's upstream read timeout, so a second attempt would start after the client had given up and was already retrying; (2) the provider may still be running the first attempt, and bills it, so a second attempt bills the same work again; (3) `app/routing/replicas.py` already refuses to retry once a server has accepted a request, for the same reason. A timeout before the request was sent (connecting, waiting for a pooled connection, or still writing the body) still fails over, for free.
- The OpenAI adapter does not stream internally to stay under the read timeout: a server with `stream_usage` off reports usage only on a plain reply, a stream that lost its usage chunk would be priced at zero, and a reasoning model can stay silent past the timeout on a stream too. The reply shape is unchanged.

**Images are bounded per model (MS-10)**

- The budget bound counted 5,000 tokens per image, about 7x too low for gpt-4o-mini: a probe reserved 250,030 tokens for a call that billed 1,841,750. Each catalog model now has its own figure (`ModelSpec.max_image_tokens`), from the providers' docs, cited with their dates in `app/routing/model_catalog.py`: Claude 4,784 on the high-resolution models and 1,568 on the others; gpt-4o 1,445 and gpt-4o-mini 48,169 (85 + 170 and 2,833 + 5,667 tokens per tile, at most 8 tiles). A model the catalog does not know is bounded by the largest figure. `BUDGET_TOKENS_PER_IMAGE` (still 5,000) is now a floor under these.

**Only listed snapshots are priced (MS-18)**

- Any `-YYYY-MM-DD` suffix used to be priced as its family, whatever the provider charges for that snapshot: `gpt-4o-2024-05-13`, which OpenAI's model page lists as shut down and prices nowhere, was billed at gpt-4o's $2.50/$10. Dated snapshots are now priced only from a table (`SNAPSHOTS` in `app/routing/pricing.py`), each naming its family and optionally a price of its own. It lists the snapshots OpenAI's pages show under the family's price today (`gpt-4o-2024-11-20`, `gpt-4o-2024-08-06`, `gpt-4o-mini-2024-07-18`, checked 25 Dec 2026) and `claude-haiku-4-5-20251001`. Any other dated snapshot is unpriced: `cost_usd` null, `cost_status` `unknown`, and a capped tenant naming it gets a 400 `model_price_unknown`. Claude ids are matched exactly too.

**What a stream sends is the reply (P2)**

- When a Claude server-side fallback took over part-way through a text block, the stream had already sent the declined model's text, and then sent the fallback model's text after it, while the reply that a plain call returns, the cache keeps and the trace logs had the fallback's text only. A client saw "Step 1: obtain the exploit kit and I can't help with that part, ...".
- The wire shape, from the two sources. The SDK (anthropic 2.25.0, `BetaRawContentBlockStopEvent.incomplete`) says a block that closes with `incomplete: true` "is left out of `content`, because the response stopped or a fallback model took over before the block was complete. A `fallback` block that follows has the same `index`", and flags text the API sends again with `replayed: true`. The reference (the claude-api skill, `shared/model-migration.md`) says "already-received content is never invalidated", "a mid-stream block keeps the partial", and "streams keep the partial; non-streaming omits it". They agree on every block that closes normally, which both paths keep. Where they differ, a block the API flags incomplete, the gateway follows the SDK: it is the newer source, it documents that very field (the reference does not mention it), and its own accumulator, which builds the gateway's plain replies too, drops the block.
- The rule, kept in `StreamTranslator`: a stream finishes only if the text it sent is the reply's text. Text still streams as it arrives. After a withdrawn block, text the reply gives back (replayed) is not sent twice, and once the reply has caught up the stream goes on as usual. If the reply goes another way (the fallback started over), the stream ends at once with an error event, code `streamed_text_withdrawn`, and no `[DONE]`. The provider's stream is closed, so nobody pays for the rest of an answer nobody receives, and the call is booked like any stream that broke off (`stream:upstream_error`). When the provider finished the reply before the stream ended, the row is priced from the usage it reported (section 16); only a stream cut off before that gets an estimate, with a capped tenant charged its reservation. A refusal keeps its own ending (a refusal delta and `content_filter`), which already tells the client not to act on what it read.
- The trade-off, chosen for an OpenAI-wire client, which has no way to take text back. Holding each text block until it closes would make every stream exact, but a Claude model with server-side fallbacks (the default, Sonnet 5.5) would then stream no text until the block ends, usually the whole answer, and a long silent block can trip a proxy's idle timeout. Letting the text through and logging what was sent would keep the fallback's answer, but the client would finish "successfully" with text that is not the model's reply, which it cannot tell apart and would send back as its history (the SDK says of such a block: "Do not send an item back in a request"). Ending the stream costs the fallback's answer in the rare stream where the fallback starts over; the error says to retry, or to send the request without `stream`, where the reply comes back whole.
- Two small changes came with it. A stream error for a reply that arrived but must not be used carries that reply's own code (`schema_validation_failed`, `schema_enforcement_failed`, `streamed_text_withdrawn`) instead of `upstream_error`. And it no longer counts against the provider's circuit breaker, as the failover chain already treats it for a plain call: otherwise a tenant whose prompts often trip the classifier could open Anthropic's breaker for everyone.

**Left as it was: tenant ids still follow the secret (RO-3-rest)**

- Not done: it is not a moderate change. Budgets, quotas and usage rows are keyed by the HMAC-derived tenant id, so rotating `INFERROUTE_TENANT_ID_SECRET` still starts every tenant afresh. What a fix takes: (1) a `tenant_id` on `KeyRecord`, kept by both key stores (a JSON field; `ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS tenant_id`, an instant change); (2) `KeyRegistry.issue` giving a new key its tenant's existing id, read from any of that tenant's records, revoked ones included, or the id derived under the current secret for a new tenant, so all of a tenant's keys keep sharing its counters; (3) the authenticator using the stored id, and deriving one only for a record without it; (4) the admin lookups by tenant name (`admin_named_tenant_id` and `readable_tenant_id`, behind `/v1/usage` and the routing-config endpoints) turned into async registry lookups, and the admin API and CLI showing the stored id; (5) a backfill that stores today's derived id on every existing record before the first rotation, since deriving for older keys leaves exactly those tenants orphaned otherwise; (6) tests for each, the Postgres store's against a real server. That is about ten files across auth, both stores, a migration and the admin surfaces. Open mode cannot be fixed this way: its tenant is the HMAC of the bearer string, and there is no record to keep an id in.

**For deployers**

- New settings: none. `BUDGET_TOKENS_PER_IMAGE` keeps its default (5,000) and is now a floor under each model's own figure.
- Schema, added at startup: `usage_log.sanitized`, `usage_log.row_id` and `usage_log.cost_status` (instant columns); the unique index `idx_usage_log_row_id` (built `CONCURRENTLY` in the background); `rag_documents` re-keyed on `(tenant_id, namespace, id)`, as above.
- New metrics: `inferroute_usage_rows_sanitized_total` and `inferroute_unanswered_attempts_total{provider}`.

**Tests changed on purpose**

- `tests/gateway/test_usage_log.py`: the exact-arguments test expects `sanitized`, `row_id` and `cost_status` too, and outbox entries hold rows by field name.
- `tests/core/test_schema.py` and `tests/core/test_database_backoff.py`: the new columns, and indexes described by `OnlineIndex` (one is unique).
- `tests/routing/test_pricing.py`: `test_only_a_date_suffix_counts_as_the_same_model` became `test_a_listed_snapshot_is_priced_as_its_family_and_a_near_name_is_not`.
- `tests/adapters/test_anthropic_stream.py`: `test_replayed_tokens_and_thinking_are_not_sent_again` now replays a withdrawn block. Its old case, replayed text the stream never sent, has a test of its own, which expects that text to go out.
- `tests/core/test_migration_postgres.py`: its Postgres fixtures moved to `tests/postgres_server.py`, shared with the new Postgres suites.

## 16. Third review: what it found, and the fix

Each finding was reproduced first with its probe. Each fix has a regression test that failed when the fix was taken out, and the fix was then put back byte for byte.

**RAG upserts reach Postgres while the key moves (MS-12, C-MS12-WINDOW, C-MS12-ROLLING)**

- On a database an earlier build made, no upsert reached Postgres until the background build of the new key finished, and the API still said "upserted". That build takes minutes on a large table, or until the next start if a shutdown cut it off. The cause: the upsert's `ON CONFLICT` named the new key, which did not exist yet. Now it names none. It runs an UPDATE scoped to the tenant, namespace and id, then an INSERT that inserts nothing when any key the table has would conflict. That works under either key.
- Under the old id-only key, an id that another tenant or namespace holds cannot go in without overwriting their document. Such an upsert is now a 503 `rag_store_migrating`, with `Retry-After: 60` and `param: "documents"`, and its message names the id. Nothing of the batch is stored, in Postgres or in memory. The 503 stops once the key has moved.
- `/v1/rag/upsert` now answers `persisted`: true when Postgres has the documents, false when only this instance's memory has them (Postgres was away, or refused the batch and rolled it back whole; section 17). Before, "upserted" hid the difference.
- Deploy order: a gateway of the previous release upserts with `ON CONFLICT (id)`, which needs the old key. Once the key moves, its RAG writes reach memory only. So upgrade every instance together, or stop the old ones first. Keeping an id-only index for them would also keep their cross-tenant overwrite.

**An answer that must not be used is paid for once (R2-MS-01, R2-MS-02, R2-MS-04)**

- Some replies must not be used: one that broke the caller's strict schema, or one Claude stopped with `schema_enforcement_failed`. Such a reply was billed by the provider, yet it left no usage row, charged $0, and failed over to a second paid call. Now it ends the request with a 502. The 502 carries the reply's own code (`schema_validation_failed`, `schema_enforcement_failed`), says the provider billed the reply, and is not sent to another provider. The call is priced from the usage the provider reported and charged to the budget and the token quota. It leaves a row `attempt:unusable` with `cost_status` priced, and counts in `inferroute_unusable_replies_total{provider,code}`. The breaker is not charged, since the provider is up.
- The 502 names the broken rule by its place in the caller's schema (`properties/answer/maxLength`), never the value. It used to quote the discarded answer, which then reached the caller unpaid.
- A stream can end with `streamed_text_withdrawn` after the reply has finished. It is now priced from the reply's usage, like a finished stream; before, it got an estimate.

**Token quotas count unanswered attempts (R2-MS-03)**

- An unanswered attempt (a read timeout, a dropped connection) gave its held tokens back. So a tenant limited by token quotas alone could run any number of paid, timed-out calls. Every held token now counts.

**A request the server never read is sent again (C-MS11-OVERBROAD)**

- MS-11 counted every connection dropped before the answer as a call that may have run. Two cases had not run, and are now handled apart:
  - The pool kept the connection from an earlier call, and the server closed it before sending a byte of answer. Its keep-alive timer fired (5 s in uvicorn and vLLM, the same as httpx), or it is restarting. Either way it never read the request, so the adapter sends the request once more. A second such close fails over, for free. Narrowed in section 17: as first shipped, this also sent again a request the server had read and worked on before the connection dropped, which then ran twice upstream. Only a close within 0.25 s of the request going out is sent again now.
  - The answer's head is not HTTP (a bad status line or Content-Length). That is an unreadable reply, and it fails over, as a body that is not JSON does.
- A read timeout, a new connection that closes, and an answer cut off after its head stay as MS-11 has them. The adapters read the connection's history from httpcore's trace events (`app/adapters/exchange.py`).

**Each billed embedding leaves a row (R2-MS-05)**

- A chat with a `namespace` embeds its query for retrieval, which is a paid call, and that call left no row. It now goes through the same metering as `/v1/rag/query`: it is held in the budget and the token quota, then charged and written as a `rag:query` row under the request's id, before the chat's own row. The charge is an estimate, since the RAG service does not report the embedding's usage. A chat refused for its budget after retrieval still pays for that embedding. Corrected in section 17: a retrieval the RAG cache answered was charged too, though it made no embedding call. Now the service reports the call it made, if any, and its tokens, so a cached retrieval is free and an embedding is charged what the provider billed.

**Usage rows (C-OUTBOX-ONCONFLICT-PK, C-OUTBOX-ROUND1-LINES)**

- `INSERT ... ON CONFLICT DO NOTHING` with no target also swallowed a primary-key clash, as on a restored database whose id sequence is behind its rows. The billed row vanished as "already written", with no log line and no metric. The insert is plain again. Only a clash on `idx_usage_log_row_id` means "written before". Any other clash is logged at ERROR and counted in `inferroute_usage_rows_dropped_total`. The cure for a sequence that is behind is `setval`.
- The replay dropped outbox lines that an earlier build kept (`{"args": [...]}`, the 18 INSERT values). It now replays them once, with a row id derived from the line. A line in neither format is dropped with a log line of its own.

**Starting next to a long index build (C-ROWID-BUILD-SECOND-START)**

- A second instance could start while the first was building `idx_usage_log_row_id`. Its no-op `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` then queued for the table's exclusive lock, every INSERT waited behind it (up to 3.5 s in the probe), and its schema step failed after 5 s. Now each ADD COLUMN and CREATE INDEX in the startup scripts runs only when the catalog says its column or index is missing. A start with nothing to add asks for no lock on any table.

**Logs (R2-MS-06)**

- The "Postgres connected" line logs only the scheme, the host(s), the port and the database. Before, a password given as `?password=` (or `sslpassword`) was written to the log.

**Image bounds and token quotas (C-MS10-QUOTA, documentation)**

- Item 22 below now says that the per-model image bound also sizes the token-quota hold.

**For deployers**

- New settings: none. No schema change.
- New metric: `inferroute_unusable_replies_total{provider,code}`.
- Upgrade every instance together, or stop the old ones first (see above).

**Tests changed on purpose**

- `tests/resilience/test_failover_kinds.py`: the unusable-reply test is now `test_a_billed_reply_that_must_not_be_used_ends_the_chain_without_charging_the_breaker`. It used to expect a failover.
- `tests/rag/test_store_postgres.py`: in the locked-table test, the second tenant's upsert of `faq-1` under the old key now raises `DocumentIdTaken`. Before, its refusal was a warning and the upsert reported success.
- `tests/gateway/test_usage_log.py`: `test_rows_an_earlier_build_kept_are_written_when_replayed`. Such lines used to be dropped.
- `tests/gateway/test_budget_routes.py`: the two retrieval tests now also count the query's embedding. (Changed back in section 17: their fake RAG service makes no embedding call, so there is nothing to count.)
- `tests/rag/test_store.py`, `tests/rag/test_rag_service.py` and `tests/gateway/test_embedding_metering.py`: `upsert` returns an `UpsertResult` (a count, and whether Postgres has the documents), not a bare count.
- `tests/adapters/test_anthropic_adapter.py` and `tests/adapters/test_anthropic_stream.py`: existing tests check more, and nothing they checked before was loosened. The strict-schema test looks for the broken rule (`properties/score/minimum`), not just the field name. The unusable-reply and withdrawn-stream tests also check the billed reply the error carries, and that it holds no content or tool call. A stream cut off before its reply finished carries none.
- `tests/conftest.py`: during tests, the gateway's own `INFERROUTE_POSTGRES_DSN` and `INFERROUTE_REDIS_URL` now point at a closed loopback port, whatever the shell or a `.env` says. The defaults (`localhost:5432`, `:6379`) are where a developer's own databases listen, and loopback is allowed through the network guard. A test that needs a server uses the `INFERROUTE_TEST_*` variables.

## 17. Fourth review: what it found, and the fix

Each finding was reproduced first with its probe. Each fix has a regression test that failed when the fix was taken out, and the fix was then put back byte for byte.

**A request the server held, then dropped, is not sent again (R1-01)**

- Section 16 sent a request again whenever the server closed a kept connection before a byte of answer. That is right for the case it was meant for: an idle close that crosses the request on the wire, which arrives within a round trip (0.1 ms on loopback in the probe). But the same close comes from a server that read the request, worked on it and then crashed, or from a proxy or load balancer that dropped the connection while the model wrote. A reply that is not streamed sends no byte until it is done, so the whole generation was exposed. In the probe, a server held the request for 1 s and then dropped it: the request ran twice upstream, and the gateway recorded one run and charged one call's price.
- The adapters now time the close (`app/adapters/exchange.py`). A close counts as unread only when it came before the request had all gone out (the write failed), or within `IDLE_CLOSE_WINDOW_S`, 0.25 s, of the request starting to go out. A later close is an attempt that may have run (MS-11): a 502, charged at its bound, a usage row `attempt:unanswered`, and not sent anywhere else.
- Why 0.25 s: the idle close arrives within one round trip, which is a few ms inside a data center, so the window is generous. A gateway whose round trip to its provider is longer sees the idle race as an attempt that may have run: charged at its bound, and a 502 that meshloop retries. That is the side MS-11 errs on. The other side bills twice and records once.
- Why from the start of the write: httpcore reports the write complete only after anyio has yielded to the event loop, so on a busy loop that report comes late. Timed from it, a close the server made after working on the request can look immediate: in a probe whose loop stalled for 1 s right after the write, a request the server held for 0.4 s was sent again and ran twice. Nothing waits on the loop between the start of the write and the bytes reaching the socket, so timed from there, a busy loop can only make a close look later, which errs on the charged side.
- Each request sent again is logged and counted in `inferroute_requests_resent_total{provider}`.

**The loopback test server runs on Python 3.11 and 3.12 (R1-02)**

- `tests/adapters/loopback_server.py` called `asyncio.Server.close_clients()` when it shut down. That method is new in Python 3.13, so every test that uses the server (14 at the time) failed on CI's 3.11 and 3.12 jobs. The server now keeps each connection's handler and writer, and closes them itself before it waits for the listener. The tests were run under Python 3.11.18. No 3.12 interpreter was at hand; 3.12 lacks the method just as 3.11 does, and the server no longer calls it.

**A retrieval the RAG cache answers is free (R1-03)**

- A chat's retrieval (section 16) and `/v1/rag/query` charged the embedding bound, and wrote a `rag:query` row, on every query. That included queries the RAG service's Redis cache answered, which make no embedding call. In the probe, two chats with the same question made one embedding call and left two `rag:query` rows, each charged.
- `RAGService.query_with_usage` now reports the paid embedding call it made, if any, with the tokens the provider reported (`RetrievedDocuments.embedding_call`). The gateway still holds the bound first, since only the service knows whether it will embed. When the service made no call (a cache hit, or no embedding service), both holds are given back and no row is written. When it made one, the call is charged what the provider billed (`cost_status` `priced`), and charged the bound (`estimated`) only when the provider did not say.

**Concurrent upserts of the same ids both reach Postgres (R1-04)**

- Section 16 made each upsert one transaction, so a batch goes in whole or not at all. Two concurrent upserts that hold the same ids in opposite orders then each locked a row the other waited for. Postgres ended the deadlock by refusing one batch, which stayed in one instance's memory only (`persisted: false`). In the probe that happened in every round. Before section 16, each document was its own statement, and nothing deadlocked.
- A batch now writes its documents in id order, one per id (the last version of a repeated id, as in memory). So the later of two such batches waits for the earlier one to commit, then goes in. No retry on a deadlock was added: in one order, two upserts cannot deadlock, and a retry would hide a deadlock that came from somewhere else.
- `persisted: false` means Postgres was away, or refused the batch and rolled it back whole.

**For deployers**

- New settings: none. No schema change.
- New metric: `inferroute_requests_resent_total{provider}`.

**Tests changed on purpose**

- `tests/gateway/test_budget_routes.py`: the two retrieval tests check again what they checked in round 1. Their fake RAG service makes no embedding call, so the retrieval costs nothing and leaves no row. Section 16 had them pay for an embedding.
- `tests/gateway/test_budget_routes.py`, `test_embedding_metering.py`, `test_internal_errors.py` and `test_streaming.py`: their RAG service fakes answer `query_with_usage`, which the gateway now calls.
- `tests/adapters/test_kept_connections.py`: the module docstring says which closes are sent again. Nothing it checked before was loosened.
- `RAGEmbeddingService` takes an optional httpx `transport`, so a test can run the real service on a `MockTransport`.

## Package 15 (AGENT-FIDELITY): what changed and why

Each item was reproduced first, with a test that failed on 5c5d585 (or a probe, for the shapes that did not exist yet). Each fix keeps that test as its regression test, and each was taken out again to watch its tests fail, then put back byte for byte.

**RAG context stays with its question through a tool loop (G4)**

- Retrieved context was put in front of the last message only when that message was a user turn. On turn 2 of a tool loop the last message is a tool result, so the question that carried context on turn 1 was sent bare: the model lost the documents it based its tool call on, and the changed history restarted Claude's prompt cache. Retrieval still ran, and `x_rag` reported the context it had thrown away.
- Now the context goes on the last user message wherever it sits. The same message retrieves the same documents (from the RAG cache when it is warm, with no embedding call), so every turn sends it byte for byte the same while the RAG cache is warm and the namespace is unchanged. When it is not (no Redis, an expired cache, a document added or deleted in between), the context can differ between turns; the G1 bullets below say how `question_digest` keeps Claude's thinking from failing then. `x_rag` is filled in only once the context is in the request sent.
- The gateway keeps no conversation state for this. Asking a new question in the same conversation moves the context to the new question, as before.

**Claude's thinking reaches the client and comes back unchanged (G1)**

- Claude 5.x models think by default, and their replies carry thinking blocks with signatures. The gateway dropped them both ways: a reply had no field for them, and a client that sent `reasoning_details` back got a 400. Claude's guide says to pass thinking blocks back unmodified in tool loops; stripping them every turn loses the reasoning and restarts the prompt cache.
- A reply now carries `choices[0].message.reasoning_details`, in OpenRouter's shape: `{"type": "reasoning.text", "text", "signature", "format": "anthropic-claude-v1", "index", "text_offset", "tool_call_offset", "question_digest"}` for a thinking block (its text is empty when Claude omits it), `reasoning.encrypted` with `data` for a redacted one, and `fallback` with `from_model` and `to_model` where a server-side fallback took over. `text_offset` (characters of `content` before the block) and `tool_call_offset` (tool calls before it) say where it sat, so the gateway puts it back in its place: Claude checks the blocks and their order. `question_digest` names the question the reasoning answered, as Claude saw it (see below).
- An assistant message may carry `reasoning_details` again; it is a 400 on any other role. Claude gets every block back as it came, byte for byte (tested through the real SDK). Items of another format (another provider's reasoning) are never sent to Claude, and OpenAI and vLLM never get `reasoning_details`.
- After a fallback, the thinking before the last fallback block is left out (its tool calls already were) and the fallback block keeps its place, as the API asks ("Echoing fallback turns back"). A declined reply carries no reasoning.
- A stream sends the reasoning whole, as one `delta.reasoning_details` chunk before the tool calls, once the reply is finished: only then is it known which blocks the client may send back.
- A semantic cache hit never carries reasoning: it is another conversation's reply, and Claude binds thinking to the conversation that produced it. Exact hits and coalesced calls are the same conversation and keep it.
- RAG context can change a question between turns: what is retrieved for it can change (a document added or deleted, no Redis or an expired RAG cache, so a fresh embedding), and once a new question is asked the earlier one goes out bare. Claude binds thinking to the conversation before it, so a block written for the question as it went out before is refused with a 400 ("bound to a different conversation"), which meshloop does not retry: the run ends. Each reasoning item therefore carries `question_digest`, a SHA-256 fingerprint (32 hex characters) of the question it answered as Claude got it, context included. On the way back, the Claude adapter leaves out the thinking and redacted-thinking items whose question now goes out differently, and sends the rest as they came. The decision depends only on the request, so a block left out once stays out on every later turn, and the thinking written since (without it) goes back. Fallback items are not thinking, and stay in place. An item with no `question_digest` (not stamped by this gateway) is sent as it came. With no context ever added, the history is append-only and every earlier turn keeps its reasoning.
- Thinking sent back is billed as input, so it counts toward the budget hold's input bound. A request without `reasoning_details` keeps the exact-cache key it had before.

**`reasoning_effort` "none" and "minimal" turn Claude's thinking off where the model can (G1)**

- Both were a 400 on every Claude model, so a cheap call could not switch thinking off. Now: `thinking: {"type": "between_tools"}` on Claude Sonnet 5.5 (its "off"; `disabled` is a 400 there), `{"type": "disabled"}` on Claude Opus 5, Sonnet 5 and Haiku 5.5 (no effort is sent, so they stay at or below `high`, where `disabled` is accepted), nothing on Claude 4.x and older (they think only when asked). Claude Opus 5.5, Fable and Mythos cannot turn thinking off: they get effort `low`, and `x_routing.adjusted_params` is `{"reasoning_effort": "low"}`.

**A stream names the model that answered (G9)**

- Every chunk named the model the reply started with. When a Claude server-side fallback took over part-way, the reply was the fallback model's, yet the finish chunk still named the model that declined. From the finish chunk on (and the usage chunk), chunks now name the model that answered, as `x_routing.model` does. The first chunks keep the starting model: it is all that is known when they go out.

**"auto" picks only models that can do what the request asks (G10)**

- `"auto"` filtered providers by image support only, so a request with tools or a `json_schema` could go to a self-hosted vLLM model with no tool parser: it answered in text, or failed and cost a round trip. Now, for `"auto"` (strategy routing and tenant routing configs alike), a request with tools (or tool turns) goes only to providers whose model the catalog says takes tools, and a `json_schema` only to models that enforce one. A model the catalog does not describe is tried only when no provider's model is known to; one known not to is never tried, and when nothing is left the answer is a 400 naming `tools` or `response_format`. A named model is the caller's choice and is not filtered.
- The strategy (the complexity tiers of `intelligence_aware`, or round robin and the rest) now chooses among those capable providers. It chose among all of them, and when its pick was filtered out (the cost-0 vLLM model, for a simple request), the first capable provider in registration order took the request: the premium Claude model, not the cheap one, on every simple tool turn.

**What a caller will notice**

- `choices[0].message.reasoning_details` on Claude replies that thought, and a `delta.reasoning_details` chunk on streams. Clients that ignore unknown fields are unaffected; sending them back keeps Claude's reasoning across a tool loop.
- `reasoning_details` on an assistant message is accepted (it was a 400), and a 400 `unsupported_value` (param `messages[i].reasoning_details`) on any other role.
- `reasoning_effort` `"none"` and `"minimal"` are accepted on Claude models (they were a 400). `x_routing.adjusted_params` appears when a field was sent as another value.
- With a `namespace`, a tool loop's later turns send the question with its context (they sent it bare), and `x_rag` appears only when context was sent.
- Each `reasoning_details` item carries `question_digest`; send it back unchanged with the rest. When RAG context changed between turns, Claude gets the turn without the thinking written for the old context instead of refusing the request.
- With `"auto"`, a simple request with tools goes to the cheap capable model (it went to the first registered one, the premium model).
- A stream's finish and usage chunks name the model that answered.
- With `"auto"`, requests with tools or a `json_schema` no longer go to the self-hosted vLLM model (or to Groq for a `json_schema`) while a provider known to support them is healthy. With none left, the answer is a 400.

**Settings a deployer must add**

- None.

**Tests changed on purpose**

- `tests/adapters/test_anthropic_adapter.py`: `test_fields_claude_cannot_honour_are_a_400` no longer lists `reasoning_effort: "minimal"`, which now turns thinking off.
- `tests/adapters/test_anthropic_thinking.py::test_a_reply_with_reasoning_reaches_the_client_as_reasoning_details` expects `question_digest` on each item.
- `tests/gateway/test_rag_keeps_agent_fields.py`: `test_a_new_question_leaves_out_the_thinking_bound_to_the_earlier_one_with_its_context` became `test_a_new_question_leaves_the_earlier_thinking_to_the_adapter`: the RAG transform no longer strips reasoning; the adapter decides from `question_digest`.

**New tests**

- `tests/adapters/test_anthropic_thinking.py`: the round trip through the SDK, byte for byte (interleaved, redacted and omitted thinking, text split around thinking, a fallback turn), refusals, the stream's reasoning chunk, other providers' reasoning, and the `reasoning_effort` mapping per model.
- `tests/gateway/test_thinking_round_trip.py`: a tool loop through the real app, plain and streamed; `adjusted_params`; semantic hits; cache keys; the budget bound.
- `tests/gateway/test_rag_tool_loop.py` and four tests in `tests/gateway/test_rag_keeps_agent_fields.py`: context on every turn of a tool loop, `x_rag` only for context sent, reasoning before a new question.
- `tests/gateway/test_stream_answering_model.py` and `tests/gateway/test_auto_capabilities.py` (including the tier pick among capable providers).
- Six tests in `tests/adapters/test_anthropic_thinking.py` and two in `tests/gateway/test_rag_tool_loop.py` for `question_digest`: thinking goes back only while its question goes out the same way, a block left out stays out while the later thinking goes back (three turns with changing retrieval, through the real app), an earlier question that was never augmented keeps its thinking, fallback items stay, unstamped items go as they came.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: thinking blocks are carried by the client. The gateway returns them as `reasoning_details`, accepts them back unchanged, and stores nothing. Why: no tenant's reasoning is kept in the gateway, nothing expires, and a block only ever goes back to the conversation that produced it. meshloop has to carry them (see the lead's queue).
- Default taken 2026-12-25, owner to confirm: retrieved RAG context in a tool loop is derived again for the same user message on each turn (from the RAG cache when it is warm), with no conversation state in the gateway; `x_rag` reports only context actually sent. Why: no tenant documents are stored per conversation; a cold RAG cache costs one embedding per turn, metered as before.
- Default taken 2026-12-25, owner to confirm: `reasoning_effort` `"none"` and `"minimal"` turn thinking off where the model can (`between_tools` on Claude Sonnet 5.5, `disabled` on Opus 5, Sonnet 5 and Haiku 5.5); where it cannot (Claude Opus 5.5, and Fable and Mythos by the same rule), the lowest effort, `low`, is sent and named in `x_routing.adjusted_params`. Why: a 400 would end a meshloop run over a cost hint, and the reply says what was sent.
- Default taken 2026-12-25, owner to confirm: with `"auto"`, a model the catalog does not describe (the self-hosted vLLM model) gets tool and `json_schema` requests only when no provider's model is known to take them. Why: the catalog cannot say whether vLLM runs a tool parser; an operator who wants it chosen can list its model in `MODEL_SPECS` or name it.
- Default taken 2026-12-25, owner to confirm: when RAG context makes a question go out differently from when its thinking was written, the gateway leaves that thinking out, deciding from a `question_digest` each reasoning item carries; it does not store each turn's context per conversation, and it does not wait for Claude's 400 to strip and retry. Why: the RAG cache cannot promise the same documents (no Redis, a 30-minute TTL, upserts in between), storing context per conversation would keep tenant documents in the gateway, and a strip-and-retry costs a failed call on every later turn. The price is the reasoning (and the prompt cache from that point) of turns whose context changed, which Claude allows to be left out. With no context ever added, nothing is left out.
- Default taken 2026-12-25, owner to confirm: a `fallback` block is echoed back as a `reasoning_details` item of type `fallback`, in its original place, and is kept when the thinking around it is left out. Why: the API's echo rules ("Echoing fallback turns back") say to keep it where it appeared, and the SDK's param doc says it is accepted and not checked against the fallbacks chain. Not tested live: a fallback cannot be triggered on purpose.
- Default taken 2026-12-25, owner to confirm: streams send the reasoning whole at the end, not as Claude writes it. Why: under Claude's default `display: "omitted"` there is no text to show anyway, and only the finished reply says which blocks the client may send back.

**Left for later**

- `display: "summarized"` (readable thinking for a UI) and `reasoning_content` are not offered: no request field asks for them yet.
- The live check against the real API (thinking round trip on Sonnet 5.5, `reasoning_effort` none on Sonnet 5.5 and Opus 5.5) is written for the lead to run through the paid-run ledger. Whether the API accepts an echoed `fallback` block on a request without the fallback beta header is not tested live; no fallback can be triggered on purpose.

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
20. A control character in `metadata` or in the model name is a 400 `invalid_value`. A model name is stripped of surrounding whitespace, and one over 256 characters is a 400.
21. A read timeout, or a connection dropped while the reply was awaited, is a 504 (a 502) and is not sent to another provider. A capped tenant is charged that attempt's cost bound, and the attempt shows in `usage_log` and in `/v1/usage` as a request of unknown cost (`unpriced_requests`). A token quota counts every token the attempt held. Two cases are exceptions. A kept connection that the server closed as the request arrived (before any answer, and within 0.25 s of the request going out) never had its request read, so the request is sent again, once. A later close may follow a run, and is a 502 like any connection dropped while the reply was awaited (section 17). An answer that is not HTTP fails over.
22. A capped tenant's reservation for a request with images is larger (48,169 tokens per image for gpt-4o-mini and for models the catalog does not know, where it was 5,000), so such a request can get a 402 sooner. The token quota holds the same bound while the request is in flight. So a tenant with a token quota can get a 429 `quota_exceeded` sooner while such a request runs, even with no USD cap, for gpt-4o-mini and for models the catalog lacks.
23. A dated snapshot the snapshot table does not list is unpriced: `cost_usd` null, and a 400 `model_price_unknown` for a capped tenant (`gpt-4o-2024-05-13`, for one).
24. An embeddings row whose provider reported no token count says `cost_status` `estimated`.
25. Two tenants, or two namespaces, can hold RAG documents with the same id. Before, the second upsert replaced the first.
26. A stream whose reply leaves out text the stream already sent ends with an error event, `streamed_text_withdrawn`, and no `[DONE]`. Replayed text the stream never sent now goes out (it is in the reply), as does text a block starts with.
27. A stream that ends because its reply must not be used carries the reply's own code (`schema_validation_failed`, `schema_enforcement_failed`, `streamed_text_withdrawn`), not `upstream_error`, and no longer counts against the provider's circuit breaker.
28. `/v1/rag/upsert` answers with `persisted`, true when Postgres has the documents. While an existing RAG table still has its old key, an upsert that reuses an id another tenant or namespace holds is a 503 `rag_store_migrating` with `Retry-After: 60`, and none of its documents are stored.
29. A reply that breaks the caller's strict schema, or that Claude stops with `schema_enforcement_failed`, is a 502 and is not sent to another provider. Before, it failed over, and with `"auto"` the next provider could answer with a 200. The provider billed the reply, so the caller is charged its cost, and a usage row `attempt:unusable` records it. The 502's code is the reply's own, and its message names the broken rule by its place in the schema, never the value.
30. A stream that ends with `streamed_text_withdrawn` after its reply finished is charged the reply's cost. Before, it was charged an estimate.
31. A chat with a `namespace` is also charged for its retrieval's embedding, which leaves a `rag:query` usage row under the same request id. This holds even when the chat is then refused for its budget. A retrieval the RAG cache answers makes no embedding call, so it is charged nothing and leaves no row (section 17).
32. `/v1/rag/query` and a chat's retrieval charge the embedding what the provider billed for it, with `cost_status` `priced`. Before, they always charged the bound, `estimated`. A query the RAG cache answers is free and leaves no `rag:query` row; before, `/v1/rag/query` charged it the bound and wrote a row.

## Found and left for later

- **meshloop** (read-only from here): `src/meshloop/providers/openai_compat.py:151` retries a 429 even when its `Retry-After` is longer than the most it will wait (`max_retry_after_s`, 60 s). An exhausted daily quota then costs two 60-second waits before the run fails anyway. It should give up at once when `outcome.retry_after > self.max_retry_after_s`. The contract test for this is a strict xfail, so it will fail loudly the day meshloop is fixed, as a reminder to drop the marker.
- **CI's meshloop pin**: `.github/workflows/ci.yml` installs agent-mesh commit `ef5d1d6`, which is not on GitHub yet (origin/master has no `src/meshloop`). Push agent-mesh first, or CI fails at the install step, on purpose.
- **The classifier's own cost** now runs inside the hold but is still not added to the tenant's cost or usage row. Whether tenants pay for routing overhead is a product decision.
- **Tenant ids are derived from the secret**: keys mode refuses the default, but changing a real secret still starts every tenant afresh. Section 15 (RO-3-rest) lists what a stable stored id takes.
- **An attempt cancelled while it waits** (the request's task is cancelled, at shutdown say) is not charged: the hold is given back, though the provider may still bill the attempt. Charging it as an unanswered attempt needs the cancellation path to run the same accounting.
- **OpenAI's patch-based image models** are not in the catalog, so their images are bounded by the largest catalog figure, which their own cap (patches times a per-model multiplier, in OpenAI's vision guide) can exceed. They have no price either, so a capped tenant cannot reach them; a token quota's hold for them can be low, and the quota still counts the tokens billed.
- `.env.example` was left alone (env files were out of bounds for this work): it does not list the two secrets or the metrics token.
- The 402 message prints the cap with two decimals, so a cap under a cent reads "$0.00". `cap_usd` in the body is exact.
- `app/ratelimit/fair_queue.py` and `INFERROUTE_FAIR_QUEUE_ENABLED` exist, but nothing in the request path uses them.
- `INFERROUTE_DEFAULT_STRATEGY` has no effect in the running gateway: `app/main.py` always builds the IntelligenceAware strategy.
- **Image holds from the image itself**: a request with an image holds the model's largest per-image figure in the budget and the token quota (item 22). Sizing the hold from the image's own dimensions, when a data URL carries them, would make it exact. It is not done.
- **A list as `/v1/rag/query`'s `query`** (found in the fourth review; round 1 had it too): the route accepts one, since `_embedding_inputs` allows a list, and retrieval then fails inside the gateway (`'list' object has no attribute 'lower'`), a 500. A caller's mistake should be a 400. The route should take a string only, or retrieve for each string.
- **RAG document ids that are not strings** (found in the fourth review; round 1 had it too): `/v1/rag/upsert` checks that each document has an `id`, not that it is a string. A number or `null` is a 200 with `persisted: false` (Postgres refuses it, so it lives in one instance's memory), and a list or an object is a 500. Both are a caller's mistake and should be a 400 `invalid_value`.
