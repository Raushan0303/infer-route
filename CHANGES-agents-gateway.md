# What changed on the agents-gateway branch, and why

InferRoute was a router for one prompt at a time. This branch makes it a gateway that meshloop agents run through, for products where many tenants share one gateway (distribution-os, Video Studio). Four builders did the work: the agent contract (A), keys and money (B), streaming and observability (C), and proof plus docs (D). Three reviewers then probed it (protocol, money and security, regressions and operability), and what they confirmed was fixed in section 14. A second review round fixed seven more findings and wrote down what the eighth would take (section 15). A third round found fourteen problems, most in the second round's own fixes, and section 16 fixes them. The working tree differs from the index (your 12-15 Dec work) by exactly this.

Tests: 1893 in all, measured after the merge and its follow-up (see "After the merge"). Without the test services, 1807 pass, 85 skip (they need the throwaway Redis or Postgres that `INFERROUTE_TEST_*` names), and 1 is an expected failure that records a meshloop gap (see the end). With Redis and the two Postgres servers, 1891 pass and 1 is the same expected failure. The 1 that still skips is the Redis restart test, which runs `SCRIPT FLUSH` and so also needs `INFERROUTE_TEST_REDIS_FLUSHABLE=1` and a Redis of its own.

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

## Package 2 (STOP-SILENT-LOSSES): what changed and why

Each fix closes a place where a request, a charge, a usage row or a limit was lost without a sign. Every case was reproduced first, and each has a regression test that fails with the fix taken out.

- **A breaker no longer sticks half-open (RR-1).** The one test call a half-open breaker lets through could end with no verdict: cancelled, an `unsupported` refusal, or the retry budget spent. Then the breaker stayed HALF_OPEN with its one slot taken, and every request to that provider was a 503 until restart. Now an attempt with no verdict hands the slot back, if it holds it: the breaker gives each call it lets in a ticket (`admit()`), and only the ticket of the current half-open round frees the slot. So calls let in before the breaker opened, cancelled together at shutdown, cannot let several test calls out at once. A test call still out after `circuit_breaker_half_open_timeout_s` (150 s) reopens the breaker for a new test after the cooldown. A passing health probe does not touch the breaker (see the defaults).
- **Limits survive a Redis restart (X-NOSCRIPT).** The rate limiter loaded its Lua script once, by SHA. After Redis restarted or flushed its scripts, every check got NOSCRIPT, failed open, and let every request through, with no sign. The script now runs through `register_script`, which reloads it on NOSCRIPT. Each check that fails open counts in `inferroute_limit_checks_failed_open_total{limit="rate"|"quota"}`.
- **A usage row is never lost to a slow or cancelled insert (MON-03).** The insert has 5 s. A row that times out, or whose request is cancelled while it is written, goes to the outbox and is written later. The deadline also covers a reconnect to Postgres, and a connect it cuts short now starts the reconnect backoff, as a failed connect does: otherwise, while the connect hangs (a host that drops packets), every reply waited the whole 5 s on a fresh connect.
- **A quota hold settles in the period it was taken in (MON-07).** A hold taken before midnight (or before the month turned) and settled after it was charged to the new day. The old day kept the whole hold, and the new one was given back what it never held. The hold now keeps its own period's keys.
- **A cancelled coalescing leader no longer strands its followers (RR-11).** Followers waited on the leader's call until their own timeout. Now the first follower becomes the leader and makes the call. Followers get the reply as soon as the provider answers, before the leader caches it, so a leader cancelled during its cache write leaves them the reply, and the provider is not called a second time.
- **A provider is out of routing until its first probe passes (RR-12).** The health checker treated every provider as healthy until it had failed three probes. Startup now waits for one round of probes, at most `health_check_timeout_s`. A provider that has never passed a probe leaves routing on its first failure.
- **A reused reply gets its own id (PERF-17).** A cache hit and a coalesced follower returned the first caller's `chatcmpl` id, so two requests shared one id. Each now gets a fresh one, and `x_routing.cached_from` names the reply it reused.
- **Usage ids cannot run out (MON-14).** `usage_log.id` was a 32-bit `SERIAL`: after 2,147,483,647 rows every insert failed. New tables use `BIGSERIAL`. An existing 32-bit table is not rewritten at startup. The gateway logs a warning with the ids left and the two statements that widen it.
- **A cancelled attempt is charged as unanswered (MON-14, carried).** A request cancelled after it reached the provider, at shutdown say, gave its hold back and left no row, though the provider may bill it. Now it is charged like any unanswered attempt, with an `attempt:unanswered` row. A request cancelled after its reply arrived, while the reply was being cached, is charged the reply's true cost, with an `attempt:unusable` row (`unusable_replies_total{code="cancelled_after_reply"}`): it used to give its hold back and leave no row. Still open, for package 8 (the hold): a cancel that lands while the gateway settles the hold itself, after the reply is in hand, can cut the settle off. The hold then stays reserved and is charged in full when it expires, not at the reply's true cost; it is never given back (README, Budgets step 2, says so). Also still open: a 200 reply the gateway cannot read (not JSON, no choices, a broken tool call) is not charged, though the provider billed it; the call fails over and only a reply served is paid for (same step).
- **The semantic cache embeds only when it can match (X-SEMEMBED, first half).** It embedded every prompt before it looked at its index, so an empty or stale index cost an embedding call for nothing. Now it checks the index first.
- **A partial head on a kept connection is not sent again (R2C2-01).** Section 17 sent a request again when the server closed a kept connection "before a byte of answer", but it judged that by the body. A close after part of the status line or headers came back counted as unread, and the request ran twice. The adapters now watch the bytes on the socket, so any byte of answer, head included, makes the close a 502 that is charged. A pool the gateway cannot watch never counts a close as unread. Every transport httpx may send through is watched, the proxy it mounts for `HTTPS_PROXY` included: before, a proxied deployment's closes were never counted as unread, and the idle close that is sent again for free became a charged 502.
- **`/v1/rag/query` takes a string only; `/v1/rag/upsert` ids must be strings (carried).** A list query was a 500. An id that was a number, `null`, empty or over the column's 128 characters was a 200 with `persisted: false`, and a list or an object was a 500. All are now a 400 `invalid_value`, with `param` naming the field.

What a caller will notice:

- A reply served from the cache, or shared with a coalesced request, has its own `id`. `x_routing.cached_from` holds the id of the reply it reused.
- `/v1/rag/query` with a `query` that is not a string is a 400 `invalid_value` (`param: "query"`). `/v1/rag/upsert` with a document id that is not a non-empty string of at most 128 characters is a 400 `invalid_value` (`param: "documents[i].id"`).
- A request cancelled after it reached the provider is charged its cost bound and leaves an `attempt:unanswered` usage row ("the request was cancelled while the provider had it"). One cancelled after its reply arrived, while the gateway cached it, is charged the reply's cost and leaves an `attempt:unusable` row.
- A kept connection closed after any byte of answer came back, head included, is a 502 and is not sent again.
- A provider whose first probe fails is not routed to until a probe passes. Startup waits for the first round of probes, up to `health_check_timeout_s` (5 s by default).
- A provider whose half-open test call ended with no verdict is tried again, instead of being a 503 until restart.
- A rate limit or quota keeps holding after Redis restarts.

Settings a deployer must add:

- None are required. `INFERROUTE_CIRCUIT_BREAKER_HALF_OPEN_TIMEOUT_S` is optional (150 s by default): how long a half-open breaker's test call may take before the breaker reopens.
- A new metric to alert on: `inferroute_limit_checks_failed_open_total{limit}`. Any rise means a limit is not being enforced.
- Schema: new databases get `usage_log.id BIGINT`. An existing database keeps its 32-bit id until someone runs `ALTER TABLE usage_log ALTER COLUMN id TYPE BIGINT; ALTER SEQUENCE usage_log_id_seq AS BIGINT;`. The table is locked while it is rewritten, so run it in a quiet window. The startup warning shows how many ids are left.
- Tests only: `INFERROUTE_TEST_REDIS_FLUSHABLE=1` lets the restart test run `SCRIPT FLUSH` on the Redis at `INFERROUTE_TEST_REDIS_URL`. Set it only for a Redis of the test's own.

Tests changed on purpose:

- `tests/ratelimit/test_token_bucket.py`: the mocks stub `register_script` instead of `script_load` and `evalsha`.
- `tests/gateway/test_tenant_limits.py`: the Redis that is away also fails through `register_script`.
- `tests/gateway/test_chat_contract.py`: the fake quota's `adjust` takes the hold's `period`.
- `tests/routing/test_health_checker.py`: two tests first see their provider pass a probe, since a provider never seen working now leaves routing on its first failure.
- `tests/test_lifespan.py`: the fixture marks every provider healthy after startup. The guard refuses the real probes there, so every provider would otherwise be out of routing.
- `tests/adapters/test_exchange.py`: its synthetic closes now read through the byte watcher, and say whether the head came back.
- `tests/resilience/test_breaker_verdicts.py` (new in this package): the three tests of a health probe closing a breaker are gone with that behaviour; two tests now check that only the call holding the test slot hands it back. `tests/test_lifespan.py` checks that a passing probe leaves a cooled breaker to its one test call.
- `tests/gateway/test_unanswered_attempts.py`: its counting coalescer passes on `join`'s new `then` argument (the leader's cache write, which now runs after the followers have the reply).

Defaults:

- Default taken 2026-12-25, owner to confirm: a half-open test call may take 150 s before the breaker reopens. That bounds a lost test call, not the longest call: a Claude call streams, its 120 s read timeout applies between chunks, and a healthy long reply can outlast 150 s. The breaker then lets one more test call out after the cooldown; the first is not cut off, and its success still closes the breaker (corrected after the merge, SK-P2-7).
- Default taken 2026-12-25, owner to confirm: a passing health probe does not close a breaker, open or half-open, although the plan asked that it may. The probe is a models-list call, which passes while chat calls fail or hang (overload, the case a breaker is for). Closing on it, as a first version of this package did, sent every call to such a provider as soon as its cooldown ended, where the breaker lets one test call through; with a hanging provider each of those calls is a 504 charged at its bound. Every way a test call can end now gives a verdict or hands its slot back, and a lost one reopens the breaker after 150 s, so the probe has nothing left to unstick.
- Default taken 2026-12-25, owner to confirm: only the call that took a half-open test slot hands it back, so a breaker never has more test calls out than `circuit_breaker_half_open_max_calls`.
- Default taken 2026-12-25, owner to confirm: a connect to Postgres cut short by a caller's deadline or a cancel starts the 30 s reconnect backoff, like a failed connect. Rows written meanwhile go to the outbox.
- Default taken 2026-12-25, owner to confirm: a request cancelled after its reply arrived is booked as `attempt:unusable` at the reply's true cost (the caller never got the reply), not as a served call.
- Default taken 2026-12-25, owner to confirm: startup waits for one round of health probes (at most `health_check_timeout_s`).
- Default taken 2026-12-25, owner to confirm: a provider never seen working leaves routing on its first failed probe. Once it has worked, three failures are still needed.
- Default taken 2026-12-25, owner to confirm: the usage insert's 5 s deadline is a constant (`USAGE_INSERT_TIMEOUT_S`), not a setting.
- Default taken 2026-12-25, owner to confirm: followers of a cancelled leader make the call themselves, and are charged for it, rather than getting an error.
- Default taken 2026-12-25, owner to confirm: a reused reply gets a fresh id, with `x_routing.cached_from` naming the reply it reused.
- Default taken 2026-12-25, owner to confirm: an existing 32-bit `usage_log` is not rewritten at startup; a warning names the statements.
- Default taken 2026-12-25, owner to confirm: a cancelled attempt is charged only when the request is known to have gone out (written to the socket, or headers in). A request cancelled before that is not charged.
- Default taken 2026-12-25, owner to confirm: when the gateway cannot watch a pool's bytes, no close counts as unread, so the request is charged and not sent again.
- Default taken 2026-12-25, owner to confirm: a RAG document id may be at most 128 characters, the width of the Postgres column.

## Package 3 (PROVE-TENANT-WALLS): what changed and why

The tenant boundary was right in the code, but no test could fail if it broke: five mutants that share a store across tenants (the exact cache, the semantic cache, the coalescer, the RAG query cache, and the `/v1/usage` SQL) all passed the 161 tests around them. Each item below was reproduced first (the mutants against the old tests, a failing test for the rest). Each fix, and each mutant, was then checked with the bite check: taken out, its tests failed, put back byte for byte.

**Tests that can fail when a tenant wall breaks (Q-01)**

- `tests/gateway/test_tenant_walls.py` writes as tenant A and reads as tenant B on stores that keep what they are given: fakeredis always, and the real Redis named by `INFERROUTE_TEST_REDIS_URL` as well (skipped without it). Each wall has a control, the same read as tenant A, which is served, so B's miss means the wall held rather than an empty store. It covers the exact cache, the semantic cache, the coalescer (two tenants in flight at once get two upstream calls; one tenant twice gets one), and the RAG query cache.
- `/v1/usage` is read through the app on a real Postgres holding two tenants' rows: each tenant's totals are its own, the admin token names either, and a tenant naming the other gets a 403 `other_tenant`.
- Deleted, because they could not fail: `tests/cache/test_semantic_cache.py::test_semantic_cache_tenant_isolation` and `tests/cache/test_pipeline.py::test_pipeline_tenant_isolation`. Both scripted their mock Redis to miss whatever the key, and the second sent its two requests one after the other, so the coalescer never ran.

**Every route has an access rule, and a test walks them all**

- `tests/gateway/test_route_access.py` reads the routes from the app itself (`app.routes`, through FastAPI's `iter_route_contexts` where the release has it). A route without a rule in its `RULES` fails `test_every_route_has_an_access_rule`, so whoever adds one has to say who may call it. Each route is then called as no key, tenant A, tenant B and the admin token in keys mode: who is let in, and the status and code that refuse the others. Then the wall: tenant B reads everything it may, tenant A calls every route a tenant may, and B reads again. B's answers must not change, and A's own reads must (the control).
- The walk found the two gaps below. It runs without the RAG query cache: an upsert does not clear that cache, so a tenant's read after its own upsert is its cached read from before (left for later, below).

**Feedback belongs to a tenant; experiments are the operator's (SEC-G14)**

- `POST /v1/feedback` stored no tenant, and `GET /v1/feedback/stats` counted every tenant's feedback, so tenant B read tenant A's thumbs-down count, and could post against A's traces into the one pool. Each feedback row now keeps the caller's tenant (`feedback.tenant_id`, a new column added in place), and a tenant's stats count its own rows only. The admin token sees every tenant's, or one it names with `?tenant=`. A tenant naming another gets a 403 `other_tenant`. Posting feedback takes a tenant's key: the admin token gets a 403 `admin_not_a_tenant`.
- While there: a feedback body that was not a JSON object (`[1]`, or not JSON at all) was a 500, which meshloop retries. It is now the caller's 400 `invalid_json`, through the helper the RAG and embeddings routes already use.
- `GET /v1/experiments/stats` and `GET /v1/experiments/swaps` answered every tenant. The A/B experiment pools every tenant's calls, and neither answer names a tenant, so there is no tenant's share to show: both are admin-only now, like `promote`.

**The API docs are the operator's in keys mode (SEC-G17)**

- `/openapi.json`, `/docs`, `/docs/oauth2-redirect` and `/redoc` answered any tenant key, and the schema lists the admin, MCP register and promote routes. In keys mode they now need the admin token (403 `admin_required` for a tenant). In open mode every caller is the developer on this machine, so they stay open there. The check is in the auth middleware (`app/gateway/middleware.py`, `_api_doc_paths`), which reads the paths from the app, so moving the docs keeps them guarded.
- Behind a proxy prefix (uvicorn `--root-path /api`) the guard never matched: uvicorn hands the app `/api/openapi.json`, the router strips the prefix and serves the schema, but the check compared the unstripped path, so a tenant key got the schema and Swagger. The `/metrics` scrape check had the same flaw before this package: behind the prefix any tenant key read every tenant's spend, and `/v1/health` asked for a key. The body-size limit did too (a chat body got the 1 MiB default, not its 32 MiB). Every path check in `app/gateway/middleware.py` now compares the path the router matches (`route_path()`, Starlette's `get_route_path`), so the rule applied is always the rule of the route served. The route walk runs every caller and every route both at the root and under `root_path="/api"`.

**The development compose file stays on this machine (SEC-G4, OP-02)**

- `docker-compose.yml` published Redis (with no password), its web UI, Postgres (`postgres`/`postgres`), Prometheus and Grafana (`admin`/`admin`) on every network interface. On a VPS, anyone who reached 6379 or 5432 could read every tenant's cached replies and documents, or set a budget back to zero. Every port is now published on 127.0.0.1 only. Redis runs with `--requirepass`, and the Redis, Postgres and Grafana passwords come from `REDIS_PASSWORD`, `POSTGRES_PASSWORD` and `GRAFANA_ADMIN_PASSWORD` with no default: `docker compose up` stops and names the unset one. `tests/test_compose_file.py` checks both rules. The README's Quick Start says how to set them and point the gateway at them. A production compose is package 12's.

**What a caller will notice**

- A tenant's `GET /v1/feedback/stats` counts its own feedback only (it counted every tenant's). Feedback stored before this release has no tenant, so only the admin token's count includes it.
- `POST /v1/feedback` with the admin token is a 403 `admin_not_a_tenant`, and a body that is not a JSON object is a 400 `invalid_json` (was a 500).
- `GET /v1/experiments/stats` and `/v1/experiments/swaps` need the admin token: a tenant key gets a 403 `admin_required`, and an open-mode gateway without an admin token answers 403 `admin_disabled`, as `promote` already did.
- In keys mode, `/openapi.json`, `/docs`, `/docs/oauth2-redirect` and `/redoc` need the admin token (403 `admin_required` for a tenant, 401 without a key). A browser cannot send a bearer to `/docs`, so read the schema with `curl -H "Authorization: Bearer $INFERROUTE_ADMIN_TOKEN" .../openapi.json`, or use open mode locally.
- `make infra`, `make stop`, `make clean` and every `docker compose` command (`up`, `down`, `stop`: Compose reads the whole file for each) stop until the three passwords are set, so a stack started from the earlier file needs them before it can be stopped. A `.env` next to the file is enough. The stores answer on 127.0.0.1 only.
- Behind uvicorn `--root-path`, `/metrics` needs the metrics or admin token (a tenant key read it), `/v1/health` answers without a key (it asked for one), and each endpoint has its own body limit (all had the 1 MiB default).

**For deployers**

- New schema: `feedback.tenant_id VARCHAR(128)`, added in place at startup (an instant `ADD COLUMN`, no default, no rewrite). No new index: the feedback table is small, and its stats already scan it.
- New settings for the development compose file only (the lead copies them into `.env.example`): `REDIS_PASSWORD`, `POSTGRES_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`. The gateway then needs `INFERROUTE_REDIS_URL=redis://:<REDIS_PASSWORD>@localhost:6379/0` and `INFERROUTE_POSTGRES_DSN=postgresql://postgres:<POSTGRES_PASSWORD>@localhost:5432/inferroute`. Postgres reads its password when its volume is first created, so a `postgres_data` volume from the earlier file keeps `postgres` until it is changed with `ALTER USER` or the volume is dropped.
- No new gateway setting.

**Tests changed on purpose**

- Deleted: the two scripted tenant-isolation tests named above.
- `tests/core/test_schema.py`: the count of guarded `ADD COLUMN` and `CREATE INDEX` statements includes the new feedback column, and a new test checks that it is added in place.
- New: `tests/gateway/test_tenant_walls.py`, `tests/gateway/test_route_access.py`, `tests/test_compose_file.py`, and `tests/gateway/test_body_limit.py::test_behind_a_root_path_each_endpoint_keeps_its_own_limit`.
- `tests/gateway/app_harness.py`: `Harness.request()` takes `root_path=`, and serves as uvicorn `--root-path` does (prefix on the path, and `scope["root_path"]`). The default is unchanged.
- `requirements.txt` lists `pyyaml`, which `tests/test_compose_file.py` imports; it was installed only as part of `uvicorn[standard]`.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: feedback and experiments are scoped to the caller's tenant, and only the admin token sees every tenant's. The experiments hold no per-tenant record, so the tenant's scope is empty and both read endpoints are admin-only.
- Default taken 2026-12-25, owner to confirm: feedback is kept under the caller's tenant, but its `trace_id` is not checked against the caller's own usage rows. A tenant can still post against another tenant's trace id, but that feedback counts in its own stats, not the other tenant's. Checking would cost a Postgres lookup per post, and a choice of what to do while Postgres is down.
- Default taken 2026-12-25, owner to confirm: in keys mode, `/docs`, `/redoc` and `/openapi.json` need the admin token; in open (development) mode they stay open.
- Default taken 2026-12-25, owner to confirm: the development compose file publishes every port on 127.0.0.1 and takes its passwords from the environment with no default, so it fails fast when one is unset; Grafana's admin password is one of them. The gateway's own defaults (`INFERROUTE_REDIS_URL`, `INFERROUTE_POSTGRES_DSN`) are unchanged; refusing the well-known DSN password in keys mode, as SEC-G4 suggests, is left to package 12.
- Default taken 2026-12-25, owner to confirm: feedback rows written before `feedback.tenant_id` existed keep a NULL tenant and count only in the admin token's every-tenant view. There is no backfill, since no owner can be inferred for them.

**Found and left for later**

- `/v1/rag/upsert` does not clear the tenant's cached `/v1/rag/query` results, so for `INFERROUTE_RAG_CACHE_TTL` (30 minutes) a query can miss the documents just upserted. Its own tenant only: the cache key names the tenant.
- `POST /v1/routing/configs` with Postgres down is a 500 `Failed to save config`; a store outage should be a 503. Admin-only, so no meshloop run sees it.
- `trace_id` and `comment` in feedback have no length limit, and a `trace_id` over 64 characters is kept in memory only (Postgres refuses the row). Strict bodies for every JSON endpoint are SEC-G15, package 18.

## Package 8 (TRUE-CHARGES): what changed and why

The budget hold is meant to be the most a call can cost, so that a capped tenant cannot pass its cap however many calls are in flight. It was not: dense text made more tokens than it assumed, OpenAI and Groq were never told the output cap it assumed, and a token quota let one call through with room for a single token. Each item was reproduced first with a test that failed at 5c5d585, and each fix was taken out again with the bite check (its tests failed, then the files were put back byte for byte).

**The input bound is one token per byte (MON-02)**

- The hold counted input as UTF-8 bytes ÷ 2. Dense text has more tokens than that: in the map's probe, a 160,000-byte base64 tool result on gpt-4o held $0.2102 and cost $0.2831 (109,247 o200k tokens), 35% short. The test that reproduces it now passes: the same call holds more than it can cost.
- `INFERROUTE_BUDGET_BYTES_PER_TOKEN` now defaults to 1, and a value above 1 is refused at startup. A byte-level tokenizer (o200k, cl100k, Llama 3's) never makes more tokens than the text has bytes, so this is a ceiling for every such model, whatever the text. A property test draws 200 conversations of dense text (base64, CJK, CJK Extension B, emoji, punctuation, Devanagari) in every place a model reads text and checks the bound is never below its bytes.
- The input bound is capped at the model's context window where the catalog knows it (`model_catalog.context_window`): a longer prompt is refused by the provider and never billed. Without the cap, a 1.5 MB prompt on a 1M-token Claude model held 1.5M input tokens.
- The token-quota hold and the embedding bound use the same count, so both hold more too. The token-quota hold, input and output together, is capped at the model's context window, which holds both: without that, a 990 KB prompt to a 1M-window Claude model with no `max_tokens` held 1,006,412 tokens, more than the shipped daily quota of 1,000,000, and was a 400 `request_exceeds_quota` for a call of about 250,000 real tokens (follow-up SK8-2). It now holds 1,000,000 and is served on a day the tenant has not used yet, on a model no refusal fallback can answer (see MON-11 below for one that can). The estimate for a stream the client left (output sized from the bytes it relayed) keeps its old two bytes a token: it is an estimate, not a bound (`_RELAYED_BYTES_PER_TOKEN` in routes.py).
- Not done: an exact count with a local tokenizer. None is installed for any routed model, tiktoken downloads its encodings over the network on first use, and Claude has no local tokenizer. Claude's ceiling is assumed, not measured: counting Claude tokens is a network call, and no key was available. A script that measures it is with the lead, for the paid-run ledger.

**OpenAI and Groq are sent the output cap the bound assumes (MON-10)**

- The bound assumed 16,384 output tokens (`INFERROUTE_BUDGET_ASSUMED_OUTPUT_TOKENS`) for a request without `max_tokens`, but OpenAI and Groq were sent no cap, so a model that can write more could cost more than its hold. `OpenAIAdapter` takes `default_max_tokens`, sent (under the provider's own name, `max_completion_tokens` on OpenAI) when the caller sets no cap, and the bound reads it as the provider's output bound. The app gives OpenAI and Groq the setting's value. A test of the production wiring checks the cap sent equals the cap the bound holds.
- vLLM is not sent one: see the defaults below.

**A call must fit its token quota (MON-11)**

- The quota script let a call in while the scope was under its limit, without checking that the call's bound fit: one token of room let in a call holding 16,384. Now a call is let in only when its whole bound fits under the daily and the monthly limit, holds of calls in flight counted, so the calls in flight never hold past the limit.
- A call whose bound is larger than the whole daily or monthly limit can never fit, so it is a 400 `request_exceeds_quota` (with `requested_tokens`), not a 429: a 429 would have meshloop wait and retry a call that cannot succeed. A call that does not fit what is left is still a 429 `quota_exceeded`, and its `Retry-After` now points at the window that is short of room (the month, when the month cannot fit it).
- A refusal that only the holds of calls in flight cause asks again in seconds, not at midnight (follow-up SK8-1). Holds are pessimistic (a token per input byte plus the whole output cap) and settle to what their call used within seconds, so a tenant running several agents at once could be refused at no real use, and was told to wait about 14 hours. The quota script now also keeps how much of each counter calls in flight hold (a `:held` key beside each day and month counter, taken off when the hold settles, on the day it was taken in). When the call would fit once the holds are gone, the 429 says `held_by_calls_in_flight: true` and its `Retry-After` is 15 seconds (`HELD_RETRY_AFTER_S` in `app/ratelimit/quota.py`), or the time to the reset when that is sooner. When the tokens already used leave no room, it is the reset, as before.
- The 429 body says when to ask again, not only the header (follow-up RC1-2). Its `reset_at` is when the window resets, which is midnight even when only calls in flight are in the way, so a client reading the body was told to wait hours for room that is back in seconds. The body now has `retry_at`, the `Retry-After` wait as a unix time (`QuotaResult.retry_at`); `reset_at` keeps its meaning.
- A call a Claude server-side refusal fallback may answer holds both attempts against the quota (follow-up RC1-1). The declined attempt counts, then its fallback does: the reply's usage sums both (`_sum_usage` in `app/adapters/anthropic.py`) and the quota settles to that sum, but `token_bound` held one attempt, so a fallback near a 1M window could take a scope about a window past its limit. It now adds the largest fallback target's attempt, each capped at its own model's window, as the money bound (`call_bound`) already did. On claude-opus-5-5 with a 10 KB prompt and `max_tokens` 1000 the hold goes from 11,028 tokens to 22,056.

**Prices for the routed models; unpriced ones refused or flagged (MON-04)**

- 15 of the map's 17 routed models now have a price, each with its source page and the date it was read (25 Dec 2026) in `app/routing/pricing.py`: claude-opus-4-7, -4-6, -4-5 (and its dated id claude-opus-4-5-20251101), claude-sonnet-4-6; gpt-4.1, gpt-4.1-mini, gpt-5, gpt-5-mini, o1, o3, o3-mini, o4-mini, chatgpt-4o-latest, each OpenAI one with the dated snapshot its replies carry; and openai/gpt-oss-120b. claude-opus-5-6 and claude-sonnet-5-6, on the Claude pricing page but not yet in the reference, are priced too. Each has a catalog row (`MODEL_SPECS`), with the limits its page gives. The OpenAI models their own pages list as shut down are priced and marked retired: never listed in `/v1/models`.
- Left unpriced on purpose: qwen/qwen3-32b and moonshotai/kimi-k2-instruct. Groq shut both down and publishes no price for them, so none is guessed. gpt-4o-2024-05-13 stays unpriced too, an earlier package's choice: it was priced differently from gpt-4o, so it does not take its family's price (`tests/routing/test_price_coverage.py` pins all three).
- A capped tenant is still refused an unpriced model with a 400 `model_price_unknown` before any provider call, for streams too (now tested). An uncapped tenant is served it with `cost_usd: null`, `cost_status` `unknown` in usage_log, and now the response header `X-InferRoute-Cost-Status: unknown`, on a stream before its first byte (from the price of the model the stream started on).
- The CI check is a test, `tests/routing/test_price_coverage.py`: each provider's default model has a price; every model the providers' pages list that the default globs route has a price; and the models left unpriced on purpose are still unpriced and still routed, so a price added for one moves it to the priced list.

**README**

- The glossary's "Budget hold" said concurrent calls "cannot overspend", which MON-02 showed false. It now says what the bound is, and that for Claude the per-byte ceiling is assumed, not measured. The budgets section, the request-field table (the output cap sent to OpenAI and Groq), the error table (`request_exceeds_quota`, and when `quota_exceeded` is sent), the pricing paragraph (the header) and the settings table (`BUDGET_BYTES_PER_TOKEN` 1.0) say the same.

**What a caller will notice**

- A capped tenant's hold is larger (its input part doubles: one token per byte where it was one per two), so a tenant near its cap gets a 402 sooner. Settling still charges the true cost.
- A request to OpenAI or Groq without `max_tokens` is capped at 16,384 output tokens. Before, the provider's own default applied: higher on the reasoning models, and an OpenAI or Groq model whose own output limit is below 16,384 (gpt-4-turbo, gpt-3.5-turbo, some Groq models) now answers a request without `max_tokens` with the provider's 400, until the caller sets one.
- With a token quota, a call is refused (429) when its bound does not fit what is left, not only when the quota is used up, and a call whose bound is larger than the whole quota is a 400 `request_exceeds_quota`. A tenant with a small quota must send `max_tokens`: without it the bound holds 16,384 output tokens.
- A 429 `quota_exceeded` that only calls still in flight cause carries `held_by_calls_in_flight: true` and `Retry-After: 15` (or less, just before a reset). Every 429 `quota_exceeded` now has the `held_by_calls_in_flight` field.
- At the shipped daily quota (1,000,000 tokens), a prompt near a 1M-window model's whole window holds the window itself: it is served only on a day the tenant has used nothing yet, and otherwise gets a 429 until midnight. A prompt of about 1 MB to a model whose window the catalog does not know (claude-opus-5-6, claude-sonnet-5-6, gpt-4o) or whose window is above 1,000,000 (gpt-4.1, 1,047,576) is still a 400 `request_exceeds_quota` at that quota. A deployer whose tenants send such prompts raises `INFERROUTE_QUOTA_DAILY_TOKEN_LIMIT`.
- With fallbacks on (`INFERROUTE_ANTHROPIC_REFUSAL_FALLBACKS`, the default), a call to a model that offers one (claude-opus-5*, claude-sonnet-5-5, the Fable and Mythos 5.x models) holds twice its one-attempt bound against a token quota. At the shipped daily quota of 1,000,000, a prompt above 483,972 bytes to such a model without `max_tokens` (about 500 KB with `max_tokens` 1000) is now a 400 `request_exceeds_quota`, where the window cap had let a prompt up to the whole window in. The bound counts a token per byte, and English prose is about 4 bytes a token, so that is a conversation of only about 120,000 real tokens: a long-context meshloop agent on these models reaches it, and the 400 ends its run. The 400's message says the bound counts a fallback attempt, so the input and the output cap both count twice, and that less input, a lower `max_tokens`, a higher quota or fallbacks off helps (for such long prompts a lower `max_tokens` moves the threshold only from about 484 KB to about 500 KB; for a short prompt the output cap is most of the bound, and a lower `max_tokens` is the fix). A deployer whose tenants send such prompts raises `INFERROUTE_QUOTA_DAILY_TOKEN_LIMIT`, or turns fallbacks off.
- Every 429 `quota_exceeded` body has `retry_at` (unix time): now plus `Retry-After`. `reset_at` is still when the window resets.
- A reply of unknown cost carries `X-InferRoute-Cost-Status: unknown`.
- 15 more models are priced: a capped tenant may call them, and an uncapped one gets a `cost_usd` for them. New listed models in `/v1/models`: claude-opus-5-6, claude-sonnet-5-6, claude-opus-4-7, -4-6, -4-5, claude-sonnet-4-6, gpt-4.1, gpt-4.1-mini, openai/gpt-oss-120b (each where a provider here serves it).
- An embedding call whose provider does not report its tokens is charged, and logged, at one token per byte (it was one per two).

**Settings a deployer must change**

- `INFERROUTE_BUDGET_BYTES_PER_TOKEN`: remove it if it is set above 1 (an old `.env` may say 2.0): the gateway now refuses to start with it, since the hold would again be short on dense text. `.env.example`, if it lists the setting, should say 1.0. No new settings.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: the hold is the true upper bound, one token per byte capped at the model's context window, though it means earlier 402s near a cap. An exact local count was not added: no local tokenizer exists for the routed models here.
- Default taken 2026-12-25, owner to confirm: unpriced models are refused to a tenant with a USD cap (400 `model_price_unknown`, before any provider call; meshloop does not retry a 400) and served to a tenant without one with `cost_usd` null, `cost_status` `unknown` and the header `X-InferRoute-Cost-Status: unknown`.
- Default taken 2026-12-25, owner to confirm: a call whose token bound is larger than the whole quota is a 400 `request_exceeds_quota`, not a 429, because no reset makes room for it.
- Default taken 2026-12-25, owner to confirm: vLLM gets no default output cap. A self-hosted server's limit is its context length minus the prompt, so a fixed cap of 16,384 would make every uncapped request to a small server a 400, and vLLM is registered at $0, so no budget is at stake. Its token-quota hold still assumes 16,384 output tokens, which the server does not enforce.
- Default taken 2026-12-25, owner to confirm: claude-opus-5-6 and claude-sonnet-5-6, on the live pricing page (https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-25) but not in the Claude API reference, are priced from that page, with their context and output limits left unknown (null): `claude-*` routes them, so a capped tenant could not use them otherwise, and the reference gives no limits for them.
- Default taken 2026-12-25, owner to confirm: the estimate for a stream the client left (output sized from the bytes it relayed) keeps two bytes a token (`_RELAYED_BYTES_PER_TOKEN`), not one: it is an estimate charged to tenants without a cap, not a bound, and that behavior belongs to another package.
- Default taken 2026-12-25, owner to confirm: a 429 that only the holds of calls in flight cause says `Retry-After: 15`. That is about the length of one long call; meshloop's two retries then wait 30 seconds for the holds to settle. A hold whose call never settles (a crashed worker) stays counted as in flight until its day's key expires, so such a tenant gets short waits that are refused again, not one long one.
- Default taken 2026-12-25, owner to confirm: the token-quota hold is capped at the model's context window, output included, and the shipped daily quota stays 1,000,000. Raising a gateway-wide default for every tenant is the owner's call; the cap alone ends the 400 for every model whose window the catalog knows and is at most 1,000,000 (every Claude model with a window in the catalog), when no refusal fallback can answer it (see the next default).
- Default taken 2026-12-25, owner to confirm: a token-quota hold counts a Claude server-side fallback's attempt (RC1-1), so with fallbacks on, prompts above about 484 KB to a model that offers one are a 400 at the shipped daily quota: at about 4 bytes a real token, a context of only about 120,000 tokens, which long-context agents pass. The alternative was to hold one attempt and say that a refusal can take a scope up to a window past its limit; that keeps long prompts in at the default quota but breaks the promise that no call passes its limit, and the USD hold already counts the second attempt. Refusals are rare, so the owner may prefer that alternative for long-context agents.
- Default taken 2026-12-25, owner to confirm: a quota 429 keeps `reset_at` as the window's reset and adds `retry_at` for when to ask again, rather than moving `reset_at` to the retry time: `reset_at` has meant the reset since `/v1/usage` first showed it, and a dashboard reading it should not see the day reset every 15 seconds. Clients read `Retry-After` or `retry_at`.
- Default taken 2026-12-25, owner to confirm: a new dated snapshot of a priced family (say gpt-4o-2026-03-01, the day the gpt-4o alias moves to it) is unpriced until a row is added, not billed at its family's price: an earlier package chose that, since a snapshot can be priced differently (gpt-4o-2024-05-13). Until then its replies have `cost_usd` null, an uncapped meshloop run with `budget_usd` stops, and a capped tenant is charged its whole hold.
- Default taken 2026-12-25, owner to confirm: OpenAI models whose pages list them as shut down are priced from those pages (so a reply from one is never of unknown cost) and kept out of `/v1/models`; Groq models shut down with no published price stay unpriced.

**Tests changed on purpose**

- `tests/gateway/test_tenant_limits.py`: the two plan-quota tests send `max_tokens=100`, since a bound of 16,384 output tokens no longer fits a 1,000-token quota; the concurrency test expects `1000 // bound` calls let in (whole bounds that fit), not one past the limit.
- `tests/routing/test_pricing.py`: claude-opus-5-6 and claude-opus-4-6 were its examples of unpriced names; they are priced now, so it uses names no price list has, and checks claude-opus-4-5-20251101 is priced as its family.
- `tests/gateway/test_embedding_metering.py`: a query embedding whose tokens are unknown is logged at its bound of 11 tokens (11 bytes), not 6.

**Left for later**

- Claude's tokens per byte, measured: a script for the paid-run ledger counts dense text with `count_tokens` on both Claude tokenizer families and prints the worst ratio (the hold is safe for Claude if it is at most 1.0).
- OpenAI's current models (gpt-5.1 and later, gpt-6.x) route through `gpt-*` and have no price here: their pricing page bills cache writes at 30-minute and 12-hour TTLs and a long-context tier above 272K, which the price table does not model yet. Capped tenants are refused them; uncapped ones get the unknown-cost flag.
- Groq's pages, read 25 Dec 2026, disagree about the default model, llama-3.3-70b-versatile: its models page lists it in production with no price ("Contact Sales"), and its deprecations page gives it a shutdown date of 16 Aug 2026. Its row keeps the October price. The owner should pick a Groq default that is live and priced.
- An alert on `cost_unknown_total` (MON-09) is not part of this package. It is what would catch snapshot drift: the coverage test checks only the names it lists, so a provider alias that moves to a new dated snapshot is unpriced from that day, and nothing fails (follow-up SK8-3, a known gap).

## Package 9 (SAFE-TELEMETRY): what changed and why

Each item was reproduced first, with a test or a probe that failed on the code before this package, and each fix was taken out again to watch its tests fail, then put back byte for byte.

**Prompt and answer text stay out of traces unless a tenant opts in (OBS-01, SEC-G6)**

- Every chat put the first 2,000 characters of its prompt and of its answer on the trace: on the exported OpenTelemetry span as `llm.prompt` and `llm.completion`, and in Langfuse as the observation's input and output. Tracing is on by default, and every tenant's traces land in one store with its own access rules and retention, so a tenant's customer data (a lead's email address, a quote) went there too. The OpenTelemetry GenAI conventions make message content opt-in for this reason.
- Now the text is recorded only for a tenant named in `INFERROUTE_TRACE_CONTENT_TENANTS` (registry tenant names, comma-separated; `*` for every caller, open mode included). Everything else on the span (tokens, cost, provider, model, routing decision) is unchanged. The check sits where the text is gathered (`_record_llm_trace`), so neither the OpenTelemetry span nor the Langfuse backend ever receives it.
- The request span's `http.url` no longer carries the query string: it is the caller's text too.

**Names a caller chooses are no longer metric labels (SEC-G3, OBS-04, PERF-12)**

- A probe on the code before this package: 1,000 chats with random RAG namespaces added 20,000 Prometheus samples, and 1,000 calls to random MCP tool names added 2,000, each kept until restart and written into every scrape. A 1 MB namespace was accepted.
- `inferroute_rag_query_total`, `inferroute_rag_augmented_total` and `inferroute_rag_context_tokens` lose their `namespace` label. The first two keep `tenant_id`, which the operator controls.
- `inferroute_mcp_tool_invoke_total` labels only tools someone registered. A call to a tool with no registered replica is a 404 `tool_not_found` (`param: "tool_name"`), counted under `tool_name="unknown", status="not_found"`. Before, it was a 502, which meshloop retries, under a series of its own.
- A RAG namespace is 1-64 characters of `A-Z`, `a-z`, `0-9`, `.`, `_`, `:` or `-`, starting with a letter or digit, on chat and on `/v1/rag/query` and `/v1/rag/upsert`. Anything else is a 400 `invalid_value` with `param: "namespace"`, before any embedding is paid for. An empty `namespace` on chat still means no retrieval.
- `/metrics` is rendered in FastAPI's thread pool (a plain `def` endpoint). Rendering a large registry takes a second or more, and inside the event loop every tenant's requests waited for it on each scrape.

**The feedback list and the in-memory RAG store are bounded (SEC-G3)**

- Feedback was kept in a Python list that never shrank, with comments of any size. Now this process keeps the newest `INFERROUTE_FEEDBACK_MEMORY_MAX_ENTRIES` (1,000) entries, which only the stats read while Postgres is away; Postgres still keeps every entry. A comment over `INFERROUTE_FEEDBACK_MAX_COMMENT_CHARS` (2,000) characters, a comment that is not a string, or a `trace_id` that is not a string of at most 64 characters (the column's width) is a 400 `invalid_value`.
- Every RAG upsert was also kept in memory, where keyword search reads it, without limit. Now each tenant may hold at most `INFERROUTE_RAG_MEMORY_MAX_DOCUMENTS_PER_TENANT` (2,000) documents and about `INFERROUTE_RAG_MEMORY_MAX_BYTES_PER_TENANT` (64 MiB) in one process's memory. Past either, the tenant's oldest documents leave memory, counted in the new `inferroute_rag_documents_forgotten_total{tenant_id}` and logged at WARNING. The caps are per tenant, so one tenant's upserts never push out another's documents. They bound the process only in keys mode: in open mode (this machine only) a tenant is whatever bearer string arrives, so each new string gets caps of its own (SK9-05, after the merge).
- The byte cap counts every object a remembered document holds, sized one by one with `sys.getsizeof`: its id, its text, each token of its keyword-index entry, its embedding and its metadata, plus a measured 640 bytes for the entries that hold them. A first version estimated 10 times the text plus 32 bytes per embedding number. It left out the id and the metadata, so 40 documents of 5-byte text with 1 MiB of metadata each held 10 times a 4 MiB cap, and it came out 3 times low for text of many short distinct words, each its own string in the token list. Measured with tracemalloc, what the store now counts is within 2% of what it holds, for each of those shapes and for embeddings.
- `/v1/rag/upsert` bounds what each document brings besides its text, which was already at most `INFERROUTE_EMBEDDING_MAX_INPUT_BYTES`: an `id` must be a string of 1-128 characters (the width of `rag_documents.id`; a longer one failed the whole batch's write to Postgres, leaving it in memory only), and `metadata`, when given and not null, an object of at most 40 KiB as compact JSON, nested at most 32 levels deep. Anything else is a 400 `invalid_value` naming the document (`param: "documents[1].id"`, `"documents[1].metadata"`), before any embedding is paid for.
- The metadata's size is counted by walking it with a loop, not with `json.dumps(...).encode()`. That first version answered a 500 (which clients retry) for two kinds of valid JSON: a lone surrogate escape such as `"\ud800"` in a key or a value, which the strict UTF-8 encode refused, and metadata nested some 70,000 levels deep, which `json.loads` parses but `json.dumps` cannot write back before its `RecursionError`. Both are now a 400, not a 500 (after the merge, a lone surrogate is refused rather than taken: it made every later query that returned the document a 500, RC2-02). The depth cap also keeps the store's own `json.dumps` of the metadata, and the JSON of later query replies, within the stack.
- The RAG and embeddings routes (`_json_body`) answer a 400 `invalid_json` for any body Python cannot parse. A body nested past the parser's stack (`RecursionError`), or holding an integer past Python's 4,300-digit limit (a plain `ValueError`, not a `JSONDecodeError`), was a 500.

**What a caller will notice**

- Traces carry no prompt or answer text unless the tenant is named in `INFERROUTE_TRACE_CONTENT_TENANTS`.
- A RAG `namespace` outside the shape above is a 400 `invalid_value` on chat and on `/v1/rag/*`. A namespace already stored in Postgres under another shape can no longer be named.
- A call to an MCP tool that nobody registered is a 404 `tool_not_found`, not a 502. A registered tool whose replicas are all down is still a 502.
- `POST /v1/feedback` refuses a comment over 2,000 characters and a `trace_id` over 64 with a 400.
- `/v1/rag/upsert` refuses with a 400 a document whose `id` is not a string of 1-128 characters, or whose `metadata` is not an object (or null) of at most 40 KiB as compact JSON, nested at most 32 levels deep.
- The RAG metrics have no `namespace` label. A dashboard that grouped by it must drop it.
- Keyword search on one instance finds only the newest documents per tenant within the caps. Dense search and reads by id go to Postgres first, as before. A document stored while Postgres was away (`persisted: false`) and then pushed out of memory is gone.

**Settings a deployer may add (all optional; the defaults are safe)**

- `INFERROUTE_TRACE_CONTENT_TENANTS` (empty: no tenant's text on traces).
- `INFERROUTE_FEEDBACK_MEMORY_MAX_ENTRIES` (`1000`) and `INFERROUTE_FEEDBACK_MAX_COMMENT_CHARS` (`2000`).
- `INFERROUTE_RAG_MEMORY_MAX_DOCUMENTS_PER_TENANT` (`2000`) and `INFERROUTE_RAG_MEMORY_MAX_BYTES_PER_TENANT` (`67108864`, 64 MiB).

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: prompt and answer text reach traces only for tenants named in `INFERROUTE_TRACE_CONTENT_TENANTS`, empty by default. It is a deployer setting, not a field in the tenant's plan: no key-store schema change, and the deployer, who runs the trace store, is the one who agrees to hold the text. There is no per-request header yet.
- Default taken 2026-12-25, owner to confirm: a namespace is 1-64 characters of letters (either case), digits, `.`, `_`, `:` and `-`. The security map suggested lower case only; upper case is kept so that existing mixed-case namespaces keep working.
- Default taken 2026-12-25, owner to confirm: feedback keeps 1,000 entries in memory, and a comment is at most 2,000 characters (the security map suggested 2 KB). Postgres is the record, so the memory copy only needs to serve stats while Postgres is away.
- Default taken 2026-12-25, owner to confirm: the in-memory RAG store keeps at most 2,000 documents and about 64 MiB per tenant, and drops the oldest past either cap (it does not refuse the upsert). A refusal would come after the paid embedding, and would fail upserts that Postgres had taken. With 1536-number embeddings the byte cap is reached first: at about 1,200 documents of 500 bytes of text, 750 of 4 KB, and 190 of 32 KiB.
- Default taken 2026-12-25, owner to confirm: a RAG document's `id` is at most 128 characters (the column's width) and its `metadata` at most 40 KiB as compact JSON (Pinecone's limit on a record's metadata, so metadata that fits there fits here). Metadata may hold any JSON, as before; check_metadata's string-pairs rule for chat is not applied, since RAG metadata commonly holds page numbers and tag lists.
- Default taken 2026-12-25, owner to confirm: RAG metadata nests at most 32 levels of objects and arrays. Metadata is a few flat fields; 32 leaves room for any real document while staying far inside what `json.dumps` can write.
- Default taken 2026-12-25, owner to confirm: a call to an MCP tool with no registered replica is a 404 `tool_not_found`, not a 502. It is the caller's mistake, and meshloop retries a 502. A registered tool whose replicas are all down stays a 502. The registry lives in each process's memory, so after a restart, or on another instance, a tool is a 404 until an admin registers it there again.

**Tests changed on purpose**

- `tests/mcp/test_gateway.py`: `test_invoke_no_replicas` becomes `test_invoke_an_unregistered_tool_is_not_found` (`MCPToolNotFound`, not `RuntimeError`), and a new `test_invoke_no_healthy_replicas` keeps the `RuntimeError` for a registered tool whose replicas are all down.
- `tests/rag/test_store_memory_cap.py`: `test_the_byte_cap_counts_text_and_embeddings_across_namespaces` sizes its cap from what one document counts instead of the first version's 10x-text formula.
- New: `tests/gateway/test_trace_content.py`, `tests/observability/test_metric_cardinality.py` (1,000 random names add no series), `tests/gateway/test_caller_chosen_names.py`, `tests/gateway/test_feedback_bounds.py`, `tests/rag/test_store_memory_cap.py`, `tests/gateway/test_metrics_off_the_loop.py`.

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
- The live check against the real API (thinking round trip on Sonnet 5.5, `reasoning_effort` none on Sonnet 5.5 and Opus 5.5) is written for the lead to run through the paid-run ledger. Whether the API accepts an echoed `fallback` block on a request without the fallback beta header is not tested live; no fallback can be triggered on purpose. Add this exact case to that check (S4, after the merge): turn 1 on Sonnet 5.5 fell back, and `"auto"` sends turn 2 to Haiku 5.5, which has no fallbacks, so the request carries the `fallback` block with no beta header and no `fallbacks`. If the API refuses it, the 400 ends the run; the fix then is to drop fallback items for a model without fallbacks, or to send the beta whenever one is echoed.

## Package 4 (CI-THAT-RUNS): what changed and why

CI had never run, and as written it could not pass: its meshloop pin had never been shown to install, and with only a Redis service the migration, billing-row and RAG-keying tests would have skipped while the run went green. It now has all three services and fails on any skip, and `make ci` runs the same steps on a laptop, so it can be proved before anyone pushes.

**CI (Q-02, OP-08)**

- `.github/workflows/ci.yml` has two jobs. `lint` (Python 3.14): the dev and lint locks installed with `--require-hashes`, the lock check, then actionlint, ruff and mypy. `test` (Python 3.11, 3.12, 3.13 and 3.14): Redis, `pgvector/pgvector:pg16` and `postgres:16` as services, the dev lock installed with `--require-hashes`, meshloop at its pin, the lock check, then the whole suite. The test jobs install hashed wheels only: actionlint-py, which has no Linux wheel and whose build downloads the actionlint binary from GitHub, is in `requirements-lint.lock`, which only the lint job installs.
- The meshloop pin moved from agent-mesh `ef5d1d6` to `dcddf4f`, a commit on agent-mesh's `m0/integration` branch, which is on GitHub. The contract suite passes against it (23 passed, 1 xfailed with meshloop imported from a `git archive` of that commit). It also passes against the agent-mesh checkout this repo's environment imports.
- `INFERROUTE_TEST_REQUIRE_SERVICES=1` turns every skip into a failure (`tests/require_services.py`, loaded by `tests/conftest.py`). A skip in a test or its fixture fails with the skip's reason. A module that skips while it is collected is a collection error. xfails stay xfails. `make test-ci` and `make test-services` set the flag, so CI, `make ci` and `make test-services` run with it. Nothing else sets it: under `make test` or a plain `pytest`, a missing service is still a skip.
- `make ci` runs `check-lock`, `lint` and `test-ci`: the workflow's steps after its installs, in its order. `TEST_ENV=<file>` names the services. `MESHLOOP_SRC=<agent-mesh>/src` tests a meshloop source tree in place of the installed one.

**Developer setup (Q-09)**

- The Makefile uses `.venv` (it expected `venv/`, which this checkout does not have) and bash, so `source` works under Ubuntu's `/bin/sh` too. Every recipe stops at its first failing command. `make venv` creates `.venv` from the lock. `make test-services TEST_ENV=<file>` runs the suite with the test services.

**Lint, types, pytest settings (Q-10)**

- `pyproject.toml` holds tool settings only (the gateway is still run from the checkout, not installed).
- ruff checks pyflakes, pycodestyle's error rules (E4, E7, E9), bugbear and the asyncio rules. The 46 file-and-rule pairs the tree broke when ruff was switched on are listed as per-file ignores between `BASELINE-START` and `BASELINE-END`. New files get every rule, and so does every rule a listed file did not break.
- mypy checks `app`, `server.py` and `ci`. Today's 141 errors are recorded in `ci/mypy-baseline.txt`, without line numbers, so code that moves still matches its entry. `ci/mypy_baseline.py` fails on any error the baseline lacks, and reports fixed ones (`--write` drops them).
- pytest: `testpaths`, `--strict-markers`, the asyncio loop scope set explicitly, and a 120 s per-test timeout (pytest-timeout).
- The service fixtures (`redis`, `fresh_dsn`, `plain_dsn`) reach every test module through `pytest_plugins` in `tests/conftest.py`, not an import in each module. An imported fixture reads to pyflakes as a name the test's parameter redefines (F811), and turning F811 off for `tests/` would also have let through a test defined twice in one module, whose first copy Python discards and pytest never runs. F811 is on everywhere, and `tests/test_ci_tools.py` checks that ruff fails such a module.

**Dependencies (Q-11)**

- `requirements.txt` lists what the gateway runs on: pytest, pytest-asyncio and fakeredis moved to `requirements-dev.txt`, with pytest-timeout, ruff and mypy. The workflow linter, actionlint-py, has a file of its own, `requirements-lint.txt`. All three stay hand-edited.
- `make lock` compiles them with `uv pip compile --universal --python-version 3.11 --generate-hashes` into `requirements.lock` (64 packages), `requirements-dev.lock` (79, constrained by the first, so the two never disagree) and `requirements-lint.lock` (actionlint-py alone, constrained by the dev lock). The versions are the ones this repo's environment had tested.
- `ci/check_lock.py` (`make check-lock`) fails when the running Python's packages differ from the pins of the locks it is given (`LOCKS=`, by default the dev and lint locks; CI's test job passes the dev lock alone), and reports every lock. That makes a `make ci` run on an existing environment comparable with CI's fresh install.

**Tests that run for real (Q-05, Q-06, Q-12, Q-16)**

- The budget ledger, hold and quota-scope suites, and the new token-bucket suite, take their `redis` from `tests/redis_server.py`. Each test runs twice: on fakeredis, and on the real Redis `INFERROUTE_TEST_REDIS_URL` names. Every money Lua script passes on a real Redis. Before each real-Redis test, and after it, the fixture deletes the keys under the budget, quota and rate-limit prefixes in that database, and nothing else.
- `tests/ratelimit/test_token_bucket_lua.py` runs 1,000 checks (50 in flight at a time) against a 100-token bucket and expects exactly 100 through. It also checks that an idle bucket refills to its capacity and no further (mutant M24, which the suite let through).
- `tests/auth/test_postgres_store_server.py` runs the Postgres key store on a real, migrated database: issue, verify, list, revoke, and tenant plans. The existing suite, with every service, passed with `api_keys.allowed_models` changed from `TEXT[]` to `TEXT` in the migration. This test fails on that change.
- `tests/budget/test_hold_clamp.py` covers the clamp that keeps an unanswered attempt's charge within the reservation (mutant M04, which the suite let through).

**What a caller will notice**

- Nothing. No route, response or setting of the gateway changed.

**Settings a deployer must add**

- None. `INFERROUTE_TEST_REQUIRE_SERVICES` is for test runs only (CI). Developers install with `make venv`, or `pip install --require-hashes -r requirements-dev.lock -r requirements-lint.lock` (the second only for `make lint`). A deployment installs `requirements.lock`.

**Tests changed on purpose**

- `tests/ratelimit/test_token_bucket.py`: `test_rate_limit_atomicity_1000_concurrent` is gone. It scripted a mock to allow 100 calls and then asserted that 100 were allowed, so it passed with the script's `tokens = tokens - cost` removed. `test_token_bucket_lua.py` replaces it.
- `tests/ratelimit/test_quota.py` is gone, and so is `QuotaEnforcer.check_and_consume` (`app/ratelimit/quota.py`). Nothing in `app/` called that method. One of its tests passed for the wrong reason: the mock's pipeline was never awaited, and the `AttributeError` was taken as Redis being down.
- `tests/rag/test_rag_service.py::test_rag_query_returns_results` checks which documents come back, in which order, and from which retriever. Before, it only checked that the result was a list, and it passed with the rerank order reversed.
- `tests/budget/test_ledger.py`, `test_hold.py` and `tests/ratelimit/test_quota_scopes.py` use the shared `redis` fixture. Their assertions are unchanged.
- `tests/core/test_migration_postgres.py`, `tests/rag/test_store_postgres.py` and `tests/gateway/test_usage_log_postgres.py` no longer import `fresh_dsn` or `plain_dsn` (they come from `pytest_plugins`); each keeps its `migrated` import. Nothing else in them changed.
- `tests/contract/test_meshloop_contract.py::test_a_refusal_ends_the_run_as_a_content_filter_stop_never_as_an_answer`: meshloop at the new pin ends a refused run with its own stop reason, `refused`, carrying the refusal text the gateway sent. Older meshloop ends it with `error`, naming the content filter. The test accepts each meshloop's own answer, and checks in both cases that no answer was returned and that `finish_reason` was `content_filter`.

**Default taken 2026-12-25, owner to confirm:**

- The lock: `uv pip compile` into `requirements.lock`, `requirements-dev.lock` and `requirements-lint.lock`, with hashes. `requirements.txt`, `requirements-dev.txt` and `requirements-lint.txt` stay the hand-edited inputs. Re-run `make lock` after changing any of them.
- actionlint comes from actionlint-py, in a lock of its own that only the lint job installs. Its build downloads the binary from GitHub and checks it against the sha256 its sdist carries, so the hashed sdist covers the binary too; the test jobs, which never run actionlint, no longer make that download on every leg.
- Python in CI: 3.11, 3.12, 3.13 and 3.14. 3.14 is the development version and runs the lint job.
- In CI a missing service is a failure, not a skip (`INFERROUTE_TEST_REQUIRE_SERVICES=1`, set by `make test-ci`). The flag fails every skip, not only service skips. Today a full run with the services has none, and a skip added later then fails in CI, loudly.
- Formatting is not enforced. `ruff format` would rewrite most files while other work edits them. ruff checks only rules that find bugs. Import order, line length and style are not checked.
- mypy runs with its default strictness: the bodies of unannotated functions are not checked. Turning on `check_untyped_defs` is a later step, behind its own baseline.
- actionlint runs without its shellcheck and pyflakes passes, so the GitHub runner, which has shellcheck, and a laptop, which may not, give the same verdict.
- The CI Postgres services use `POSTGRES_HOST_AUTH_METHOD: trust`, so the workflow holds no password. They are throwaway containers reachable only from the job.

**For the lead, after merging the other packages**

- Run `make lock` if any package changed `requirements.txt`. CI installs only the lock, so a package missing from it fails CI's tests at import.
- Package 3 adds `pyyaml` to `requirements.txt` right after the pytest lines this package removed, so that file conflicts. Only a test uses pyyaml: put it in `requirements-dev.txt`, then run `make lock`.
- `tests/ratelimit/test_token_bucket.py` conflicts with package 2, which edits the mock inside `test_rate_limit_atomicity_1000_concurrent`. Keep this package's deletion of that test: `tests/ratelimit/test_token_bucket_lua.py` replaces it on real Lua.
- Code in packages 2, 3, 8 and 15 breaks this package's ruff rules in 18 places, so CI's lint job fails after the merge until they are fixed (fixed after the merge; see "After the merge"). The list below is from running this package's ruff settings over every `.py` file those worktrees had changed or added since `5c5d585`, on 2026-12-25 (package 9 had none; line numbers are from that run). None of these files is in the baseline, and the baseline must not grow: fix each in the code, or hand it back to its lane before merging.
  - F811, 5 hits, the Postgres fixture imported the old way, `from tests.postgres_server import fresh_dsn, migrated  # noqa: F401`: `tests/core/test_usage_id_postgres.py` (package 2, lines 30, 44, 60) and `tests/gateway/test_tenant_walls.py` (package 3, lines 222, 292). Change the import to `from tests.postgres_server import migrated`: `fresh_dsn` comes from `pytest_plugins`.
  - ASYNC109 (an async function with a `timeout` parameter), 6 hits, package 2: `app/adapters/exchange.py` (lines 150, 159, 166, 179, 184) and `tests/adapters/test_exchange.py` (line 32). These methods implement httpcore's network stream and backend interface, which names the parameter `timeout`, so it cannot be renamed. Put `# noqa: ASYNC109` on each with that reason.
  - ASYNC110 (a sleep in a `while` loop used to wait), 4 hits: `tests/gateway/test_cancelled_attempts.py` (package 2, lines 55, 139), `tests/gateway/test_reply_ids.py` (package 2, line 59) and `tests/gateway/test_tenant_walls.py` (package 3, line 170). Wait on an `asyncio.Event` the fake sets, or, where the loop polls state the test does not own, add `# noqa: ASYNC110` with that reason.
  - B017 (`pytest.raises(Exception)`), 1 hit: `tests/resilience/test_breaker_verdicts.py` (package 2, line 105). Name the error the test expects: the one `FailoverChain.execute` raises for a request every provider refuses.
  - B905 (`zip()` without `strict=`), 1 hit: `app/ratelimit/quota.py` (package 8, line 145, in `_fits_once_holds_settle`). Both arguments are pairs, so `strict=True` is safe. Packages 2 and 8 both edit this file, and this package deletes `check_and_consume` from it: keep the deletion.
  - B007 (an unused loop variable), 1 hit: `tests/gateway/test_rag_tool_loop.py` (package 15, line 101). Rename `turn` to `_turn`.
  - To list them again before merging, without writing to any worktree, pipe each file to ruff from this checkout: `git -C <worktree> diff --name-only 5c5d585 -- '*.py'`, plus `git -C <worktree> ls-files --others --exclude-standard -- '*.py'`, then for each file `.venv/bin/python -m ruff check --no-cache --stdin-filename <file> - < <worktree>/<file>`.
- Run `make lint`. ruff names any new violation by file and line. For mypy, fix new errors, or record them deliberately with `python ci/mypy_baseline.py --write`.

**Found while writing these tests, not fixed here (package 2's code)**

- A burst of more than 100 concurrent requests turns the rate limit off. `app/main.py` builds the gateway's Redis client with `aioredis.from_url` and no pool settings. redis-py 8 then caps the pool at 100 connections and raises `MaxConnectionsError` for the 101st, at once. `TokenBucketRateLimiter.check` fails open on any error. A probe sent 1,000 concurrent checks at a 100-token bucket on a real Redis, through a client built that way: all 1,000 were let through, and 900 of those failed open. The quota check fails open the same way. The budget ledger fails closed, so its requests get a 503 instead. The fix is a `BlockingConnectionPool` with a size and a wait timeout, set from the settings. Fixed after the merge (see "After the merge"). The new atomicity test holds 50 in flight so that it tests the script and not the pool.

## After the merge: what changed and why

The six packages were merged into agents-gateway at 3d57bd0. This pass makes `make lint` pass, fixes the Redis pool that package 4 found, joins the two RAG upsert checks into one, and closes the findings the lanes' last review left open. Each item was reproduced first. Each code fix has a test that fails with the fix taken out and passes again once the file is put back byte for byte (the same hash).

**Lint: package 4's 18 ruff findings, and 9 new mypy errors**

- ASYNC109: `_ObservedStream` and `_ObservedBackend` (`app/adapters/exchange.py`) and the test's `ClosedStream` implement httpcore's network stream and backend, and that interface names the parameter `timeout`. Each has a per-line `noqa` giving that reason.
- B905: `zip(used, limits, strict=True)` in `_fits_once_holds_settle`. Both arguments are pairs.
- F811: `tests/core/test_usage_id_postgres.py` and `tests/gateway/test_tenant_walls.py` import `migrated` alone, since `fresh_dsn` comes from `pytest_plugins`.
- ASYNC110: the two tests whose fake is their own now wait on an `asyncio.Event` that the fake sets (`SlowAdapter` in `test_reply_ids.py`, `JoinCountingCoalescer` in `test_tenant_walls.py`). `test_cancelled_attempts.py` polls the loopback server's list of requests, which has no event, so it gets a `noqa` with that reason, inside the timeout it already had.
- B017: `test_breaker_verdicts.py` expects `ProvidersExhausted`, which `FailoverChain.execute` raises when every provider refuses.
- B007: the unused loop variable is `_turn`.
- mypy: the merged packages added 9 errors, all fixed in the code. The strategy protocol's `select` is now `async`, as every strategy's is (this also clears 3 baseline entries). The coalescer says `Any` where it said `any`. The half-open timeout's default is typed `float | None`. `budget_bytes_per_token` uses `Field(default=1.0, ...)`, because mypy read `Field(1.0, ...)` as having no default. The failover calls `record_no_verdict` only with an admission. The feedback `model` is `str | None`, and the routing block is a typed dict. `ci/mypy-baseline.txt` drops the 6 entries that no longer occur (via `--write`), and nothing was added to it.

**The gateway's Redis callers wait for a connection instead of failing open (package 4's finding, high)**

- `app/main.py` built both of the gateway's Redis clients with redis-py's default pool, which raises `MaxConnectionsError` at once for a 101st connection. The rate limiter and the quota fail open on any Redis error. Reproduced on the real Redis: 1,000 concurrent checks at a 100-token bucket, through a client built that way, let all 1,000 through, and 900 of them failed open.
- Both clients now come from `_redis_client()`: a `BlockingConnectionPool` of at most `INFERROUTE_REDIS_MAX_CONNECTIONS` (100) connections. A caller past that waits up to `INFERROUTE_REDIS_POOL_TIMEOUT_S` (5 s) for a free one. The first client is the classifier cache's. The second is shared by the rate limiter, the quota, the budget ledger and the caches. The same probe now lets exactly 100 through, and none fail open.
- Tests: `tests/ratelimit/test_gateway_redis_pool.py` checks that the pool's type and size come from the settings, and runs 1,000 checks at once on the real Redis with nothing throttling them: exactly 100 get through and none fail open. `tests/test_lifespan.py::test_every_redis_user_waits_for_a_free_connection` checks that every Redis user the lifespan builds has the waiting pool.

**One check for a RAG document (item 3, and package 9's RC2-01 and RC2-02)**

- `_check_document_ids` (package 2) and `_check_rag_document_fields` (package 9) both checked the id, with two constants and two messages ("a non-empty string of at most 128 characters" against "a string of 1-128 characters"). They are now one function, `_check_rag_documents`. For each document it checks the id, then the metadata, and gives one 400 for the first bad field. There is one constant, `RAG_DOCUMENT_ID_MAX_CHARS`. The id keeps package 2's message, since it ran first and is the one callers got.
- The metadata walk stops at its cap (RC2-01, medium). It sized every member before comparing the total with 40 KiB. An 8 MB body holding one list of 4 million zeros held the event loop for 4.5 s (15.7 s on this loaded machine) and allocated about 277 MiB. Now the walk counts a container's brackets and separators before it queues the members. It stops as soon as the count passes the cap, and it refuses a string longer than the room left before encoding it. The same body is refused, with the walk taking under 0.01 s. Test: `test_the_metadata_size_walk_stops_at_its_cap` counts the values the walk sizes: fewer than 500, where it used to size 100,000 and 10,000.
- What no reply can carry is refused (RC2-02). Metadata holding a lone surrogate (`"\ud800"`, as a key or a value), NaN or Infinity got a 200 at upsert. After that, every `/v1/rag/query` that returned the document got a 500, which clients retry, because FastAPI encodes a reply as strict UTF-8 with `allow_nan=False`. A lone surrogate in the id did the same. Each is now a 400 `invalid_value` on `documents[i].metadata` or `documents[i].id`.
- Found while reproducing it: a lone surrogate in a text to embed (`query` on `/v1/rag/query`, `content` on `/v1/rag/upsert`, `input` on `/v1/embeddings`) made the size check's `str.encode` raise, which was a 500. It is now a 400 `invalid_value` naming the field, and each text is encoded once.
- Tests changed on purpose: `tests/gateway/test_caller_chosen_names.py::METADATA_AT_THE_LIMITS` loses `lone-surrogate-value` and `lone-surrogate-key`, which are refused now. New: `test_rag_upsert_refuses_what_no_query_reply_can_carry` (five documents: the upsert is a 400 and a query after it a 200), `test_the_metadata_size_walk_stops_at_its_cap`, and `tests/gateway/test_rag_inputs.py::test_text_with_a_lone_surrogate_is_a_400_not_a_500`.

**The quota's 400 says when it counted a fallback attempt (package 8's RC2-1)**

- With the shipped Claude adapter, a 990 KB prompt to claude-sonnet-5-5 at the shipped quota got a 400 that said "Send less input, or (on a chat call) a lower max_tokens". That message did not mention the refusal fallback, which is why the bound doubled. When a candidate for the request offers a refusal fallback (`bound_counts_a_fallback` in `app/budget/estimate.py`), the 400 now says the bound includes a second attempt, so the input and the output cap both count twice. It advises sending less input or a lower `max_tokens` (without one, the output cap is the provider's default), or asking the operator to raise the quota or turn `INFERROUTE_ANTHROPIC_REFUSAL_FALLBACKS` off. Other 400s keep the old advice. (This pass first dropped the `max_tokens` advice, on the reasoning that a doubled input barely moves; the follow-up below puts it back.)
- Package 8's text gave the threshold as "about 480 KB". It now gives 483,972 bytes, which is about 120,000 real tokens at about 4 bytes a token: a long-context meshloop agent reaches it. The README's error row says the same.
- Test: the two `request_exceeds_quota` tests in `tests/gateway/test_true_charges.py` check each message.

**A test that claimed more than it tested (package 8's RC2-2)**

- `test_a_long_context_call_to_a_1m_window_model_fits_the_shipped_daily_quota` served claude-sonnet-5-5 through a fake adapter with no fallback. In production, with fallbacks on, the same call to that model is a 400. The test is now `..._without_a_refusal_fallback_...` and serves claude-haiku-5-5. It also checks that the production adapter offers Haiku 5.5 no fallback and that its window is 1,000,000 tokens. Served through an adapter with a fallback instead, the test gets a 400 and fails.

**Docs that said the wrong thing**

- RC2-P2-1 (package 2): README Budgets step 2, and package 2's MON-14 bullet, said a cancel during the hold's settle "can give the hold back". It cannot: the settle marks the hold done before it awaits, so a cancel there cuts the settle off, the hold stays reserved, and it is charged in full when it expires. Reproduced with the lane's probe (`hold given back: False`, `true-cost settle finished: False`). Both texts now say so.
- RC2-P2-2 (package 2): step 2 said, as a rule, that "an attempt the provider billed, or may have, is charged". A 200 reply the gateway cannot read (not JSON, no choices, a broken tool call, a Claude stream cut short) is a non-billable `ProviderError` (the lane's probe prints `billable=False` for each), so the call fails over and that attempt is never charged. Step 2 now names this as an open case. The code is unchanged: making these failures billable belongs to the hold's owner (package 8).
- SK-P2-7 (low, plausible): the comment on `circuit_breaker_half_open_timeout_s`, and package 2's default, said no call can last 150 s. Claude's `complete()` streams under the hood, and its 120 s read timeout applies between chunks, so a healthy long reply can last longer. The comment and the default now say what the timeout bounds: a lost test call. Behaviour is unchanged. A test call past 150 s lets one more test call out after the cooldown, and the first call's success still closes the breaker.
- SK3-04 (low, plausible): `docker compose config` with an empty env file stops on the unset `REDIS_PASSWORD`. Every Compose command loads the whole file, so `down` and `stop` (`make stop`, `make clean`) stop the same way. The README's Quick Start and package 3's bullet now say so. I checked this with `config -q` only, never `down`, so no container was touched.
- SK9-05 (low, plausible): reproduced. In open mode, with a cap of 1 document per tenant, three bearer strings held 3 documents, because each bearer string is a tenant of its own. Open mode serves this machine only. A process-wide cap would let one tenant push out another's documents, which package 9 chose against. The README's settings row and package 9's bullet now say that the caps bound a process only in keys mode.
- S4 (low, plausible): not changed. The lane's probe shows the request shape (a `fallback` block, with no beta header and no `fallbacks`). Whether the API refuses that shape needs a paid live call, and no paid call may be made here. Either fix, dropping the block or sending the beta, is a guess that could itself cause a 400. The case is added to the lead's live check in package 15's "Left for later".

**Follow-up: what the review of this pass found**

A skeptic's review of this pass proved four problems. Each was reproduced first, and each code fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (the same hash).

- SKM-1 (medium): the quota's fallback 400 had dropped the `max_tokens` advice, and a lower `max_tokens` is often exactly the fix. The bound adds the fallback target's whole attempt, output cap included, so the input and the output cap both count twice. Reproduced with the lane's `FallbackAdapter`: at a daily quota of 1,500 with `max_tokens` 1000 the 400 asks for 2,060 tokens and never names `max_tokens`, and the same tenant with `max_tokens` 500 gets a 200. At 20,000 with no `max_tokens` (each attempt counts the adapter's default output cap) the 400 asks for 32,828, and `max_tokens` 1000 gets a 200. Production's claude-sonnet-5-5 and the Opus 5 models offer fallbacks, so a small-quota tenant that sends no `max_tokens` got advice that did not help. The 400 now says that the input and the output cap both count twice, and advises less input or a lower `max_tokens` (without one, the output cap is the provider's default), or asking the operator to raise the quota or turn fallbacks off. Status and `requested_tokens` are unchanged. Tests: `test_a_call_a_refusal_fallback_may_answer_holds_both_attempts_against_the_quota` now asserts the `max_tokens` advice, and that a lower `max_tokens` fits with the fallback still counted; new `test_a_call_with_no_max_tokens_is_told_a_lower_one_helps_when_a_fallback_doubles_its_bound`. The README error row and package 8's bullet no longer say that a lower `max_tokens` barely helps.
- SKM-2 (medium), which is also why P9-RC2-02 was not closed at its root: a lone surrogate was refused in RAG and embedding texts only. In a chat message it was a 500 (the budget's size check, `estimate._utf8`, raised `UnicodeEncodeError`), which meshloop retries twice before it ends the run; an agent whose tool output carries a `surrogateescape` byte (an `os.fsdecode` file name, say) hits it. `/v1/feedback` with such a `trace_id` recorded the feedback and then failed to encode its reply, a 500, so each retry recorded it again; such a `comment` was kept in memory and cannot be stored in Postgres. The same probe on a copy of 3d57bd0 gives the same 500s, so this predates the merge. Now the chat body is checked once, where it is parsed (`_refuse_lone_surrogates` in `_parse_chat_request`, before validation): a lone surrogate in any string or key, whether written as `\ud800` or as its UTF-8 bytes (`json.loads` reads those with `surrogatepass`), is a 400 `invalid_value` that names the field (`messages[0].content`, `user`, `tools[0].function.parameters.properties`). `metadata` keeps its own check and its own 400. The check serializes the body once in C (0.18 s for a 30 MB body of 15 million numbers, against 3 s for a walk in Python), and walks the body, without recursion, only when that fails, to name the field. `_check_feedback_text` refuses a lone surrogate in `trace_id` and `comment` before anything is recorded. Tests: `tests/gateway/test_chat_contract.py::test_a_lone_surrogate_anywhere_in_a_chat_body_is_a_400_not_a_500` (5 cases) and `tests/gateway/test_feedback_bounds.py::test_a_lone_surrogate_is_a_400_and_nothing_is_kept` (2 cases).
- Found while reproducing SKM-2, same class: a chat body that `json.loads` refuses with a `ValueError` other than a decode error (an integer past Python's 4,300-digit limit) or with a `RecursionError` (nesting deeper than the parser's stack; 200,000 levels fit in the 32 MB chat limit) was a 500. `_json_body` already made these a 400 for the other routes. `_parse_chat_request` now catches the same two, so each is a 400 `invalid_json`. Test: `test_body_that_is_not_json_is_a_400` gains the two cases.
- SKM-3 (low): the "twelfth test not traced" was in the base count. With `--collect-only`, a copy of 3d57bd0 collects 1872 tests and this pass's tree collected 1883: this pass added exactly 11. The "1871 at 3d57bd0" was a sum of run outcomes, not a count of tests collected.
- SKM-4 (low): `tests/test_lifespan.py` has two blank lines on each side of `test_every_redis_user_waits_for_a_free_connection` (there were three before it and one after).
- S4: still not changed. The documented rules for echoing a `fallback` block (kept where it appeared, with the thinking around it) say nothing about a request with no fallback beta header and no `fallbacks`, so only a paid live call can decide it. It stays in the lead's live check.
- Not changed, for the owner: the MCP invoke route and the admin API read their bodies with `request.json()` and do not check for lone surrogates. Neither is on meshloop's path.

**What a caller will notice**

- Under a burst of more than 100 concurrent requests, rate limits and token quotas keep holding: requests past the pool wait a few milliseconds for a Redis connection, where they used to be let through unchecked.
- `/v1/rag/upsert` refuses with a 400 `invalid_value` metadata or an id holding a lone surrogate, NaN or Infinity. Before, these were a 200, and then every query that found the document got a 500. A text to embed holding a lone surrogate is a 400 too, where it was a 500.
- An upsert whose metadata is far past 40 KiB is refused at once, without stalling other requests.
- The 400 `request_exceeds_quota` for a call to a model with a refusal fallback says that the fallback's attempt is counted, and what helps.
- A chat body holding a lone surrogate anywhere (a message, `user`, a tool schema) is a 400 `invalid_value` naming the field, where a message's surrogate was a 500 and `user`'s a 200. A chat body past the JSON parser's limits (an integer past 4,300 digits, nesting too deep) is a 400 `invalid_json`, where it was a 500.
- `/v1/feedback` refuses a lone surrogate in `trace_id` or `comment` with a 400 `invalid_value`, before anything is recorded.
- Settings a deployer may add (optional): `INFERROUTE_REDIS_MAX_CONNECTIONS` (100) and `INFERROUTE_REDIS_POOL_TIMEOUT_S` (5).

**Tests**

- Measured after these changes: 1883 tests. The plain run (`INFERROUTE_TEST_REDIS_URL` at a closed port, no Postgres) gives 1797 passed, 85 skipped, 1 xfailed. With Redis and both Postgres servers, 1881 passed, 1 skipped (the Redis restart test, which needs `INFERROUTE_TEST_REDIS_FLUSHABLE`), 1 xfailed. 3d57bd0 collects 1872 tests (`--collect-only`), and these changes add 11. (The 1871 quoted for 3d57bd0 was a sum of run outcomes.) The follow-up above adds 10 more (1 quota, 5 chat surrogate, 2 chat JSON, 2 feedback): 1893 in all, 1807 passed, 85 skipped, 1 xfailed in the plain run, and 1891 passed, 1 skipped, 1 xfailed with the services.
- `make lint` passes: ruff clean, mypy with no new errors (135 baseline entries left), actionlint clean. mypy 2.5.0 (and pytest-timeout 2.4.0, both in `requirements-dev.lock` and missing from this `.venv`) were installed from uv's cache, offline. actionlint-py was not in the cache, so `make lint` ran with `ACTIONLINT=` pointing at the same actionlint-py 1.7.12.25 binary in package 4's worktree environment.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: each of the gateway's two Redis clients holds at most 100 connections (redis-py's own default size), so a process can hold up to 200. A caller past that waits up to 5 s. After 5 s, a rate-limit or quota check fails open (counted in `inferroute_limit_checks_failed_open_total`), and a budget check fails closed with a 503, since its own 2 s deadline comes first. 100 per client lets a burst ten times that size through without a failed-open check, as the test shows. Waiting longer than 5 s would only hide an overloaded Redis.
- Default taken 2026-12-25, owner to confirm: RAG metadata, or an id, holding a lone surrogate, NaN or Infinity is a 400. This reverses package 9's first choice, which took a lone surrogate (as 3 bytes). Taking it left a document that made every query returning it a 500. The alternative was to encode RAG query replies leniently, which would hand clients text that is not valid UTF-8.
- Default taken 2026-12-25, owner to confirm: a text to embed that holds a lone surrogate is a 400 `invalid_value`, on `/v1/embeddings` and both RAG routes. It was a 500.
- Default taken 2026-12-25, owner to confirm: a RAG upsert with several bad documents is refused for the first bad field in document order (the id before the metadata within a document). Before, every id was checked before any metadata.
- Default taken 2026-12-25, owner to confirm: the 400 `request_exceeds_quota` names the refusal fallback whenever a candidate for the request offers one, even when the largest candidate's bound would not need it. The flag reads the same candidates as `token_bound`.
- Default taken 2026-12-25, owner to confirm: the RAG memory caps stay per tenant in open mode too (documented), with no process-wide cap.
- Default taken 2026-12-25, owner to confirm: S4's `fallback` echo stays as it is until the live check shows whether the API accepts it without the beta.
- Default taken 2026-12-25, owner to confirm: the quota's fallback 400 names every lever (less input, a lower `max_tokens`, a higher quota, fallbacks off) rather than working out from the bound whether the input or the output cap is the larger share and advising only on that one. The message stays one fixed text, and it is true for both long and short prompts.
- Default taken 2026-12-25, owner to confirm: a lone surrogate anywhere in a chat body is a 400 `invalid_value`, `user` and tool schemas included (`user` used to get a 200, and the fake adapter never encoded it; a real provider's body cannot carry it). `metadata` keeps its own check and message, and RAG and embeddings keep theirs.
- Default taken 2026-12-25, owner to confirm: a chat body `json.loads` refuses with a `ValueError` or a `RecursionError` is a 400 `invalid_json`, as on the other JSON routes.

## Package 12 (SHIP-AN-IMAGE): what changed and why

The gateway had no way to run in production. `python server.py` ran uvicorn's reloader, set no graceful timeout, and there was no image. Each item was reproduced at abdea11 first (the probes are listed under Tests), and each new behaviour has a test that fails with it taken out and passes again once the file is put back byte for byte (the same hash).

**A production entrypoint: `python -m app.serve` (OP-05, PERF-07, OBS-10)**

- Reproduced: `server.py` hands uvicorn `reload=True` and no `timeout_graceful_shutdown`, so uvicorn's default `None` applies, which means waiting forever. Started as a deployment would start it, with one request held open (headers sent, body unfinished) and then SIGTERM, the process was still running 12 s later. Health never answered 503. Once the reloader's child had stopped listening, health calls timed out instead of being refused, because the reloader's parent still held the socket.
- `app/serve.py` runs one uvicorn process with no reloader (`uvicorn.Server`, never uvicorn's multi-process supervisor). It runs `check_auth_settings` before it binds, as `server.py` does. uvicorn's CLI reads `WEB_CONCURRENCY` as a worker count, and this entrypoint would ignore it in silence, so any value other than 1 is refused at start, before anything binds. Prometheus's registry, the breakers and the caches are per process: scale by running more containers.
- On SIGTERM, `GatewayServer.shutdown` sets `app.state.shutting_down`. `/v1/health` then answers 503 `{"status": "shutting_down", "service": "inferroute"}`, while uvicorn's lame duck (`timeout_lame_duck`) keeps serving every request for `INFERROUTE_SHUTDOWN_DRAIN_S` and closes each kept-alive connection after its next reply. Then the listener closes, and requests in flight get `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S` before uvicorn cancels them. After that, the lifespan's shutdown runs as before. The same probe against `python -m app.serve`, with a 2 s drain and a 3 s timeout: health answered 503 from 0.3 s, the held request was cancelled at the timeout, the lifespan's shutdown ran, and the process exited after 5.3 s.
- `python -m app.serve --health` is the image's health check. It exits 0 when health answers 200 on the gateway's own port (a wildcard bind is asked on loopback), and 1 on a 503, a refusal or a timeout. It imports only the settings, not the app. It closes a 503 reply before exiting. It ignores `HTTP_PROXY`: reproduced, a plain urllib opener sent a probe of 127.0.0.1 through an `HTTP_PROXY` (here a closed port) and failed, so a container whose outbound calls use a proxy would have reported itself unhealthy.
- `server.py` is unchanged, apart from a docstring that says it is the development server. `make gateway` still runs it, and `make serve` runs the production entrypoint.
- `requirements.txt`: `uvicorn[standard]>=0.58.0` (was `>=0.24.0`), the release this was built and tested against, which has `timeout_lame_duck`. The lock already pins 0.58.0, so `make lock` should change no pin.

**The image: `Dockerfile` and `.dockerignore` (OP-05, SEC-G16 in part)**

- Reproduced: there was no Dockerfile at abdea11.
- `python:3.14.6-slim-trixie`, the CPython this lane's environment runs, as a build argument (`PYTHON_IMAGE`), so a digest can be pinned too where the build can look it up. The image has one stage.
- `pip install --require-hashes --only-binary=:all: -r requirements.lock`: the runtime lock only, every file checked against its hash, wheels only (no package's build code runs, and the slim base has no compiler). No dev or lint lock. Checked offline against uv's cached PyPI indexes: each of the lock's 66 pins for Linux has a pure-Python wheel or a cp314 manylinux wheel for both x86_64 and aarch64 (pywin32 is Windows-only).
- `COPY requirements.lock` and `COPY app/`, nothing else: no tests, no `server.py`, no `.env`. `.dockerignore` ignores `*` and lets in only those two, so a local `.env`, key store, outbox or `.venv` never reaches the builder. Bytecode is compiled at build time, because the gateway's user cannot write next to the root-owned sources.
- The gateway runs as user and group 10001 (by number, so Kubernetes' `runAsNonRoot` can check it), with no shell and no home. The app's default paths for the usage outbox and the JSON key store are relative (`.inferroute/` under `/app`, which root owns), so the outbox could not have kept a row there while Postgres was away. The image sets `INFERROUTE_USAGE_OUTBOX_PATH` and `INFERROUTE_KEY_STORE_PATH` under `/var/lib/inferroute`, a directory that user owns (mode 0700). Mount a volume there.
- `INFERROUTE_GATEWAY_HOST=0.0.0.0` and port 8070 (`EXPOSE 8070`), so auth_mode `open` refuses to start in the image. The `HEALTHCHECK` (every 10 s, 5 s timeout, 30 s start period, 3 retries) is `python -m app.serve --health`. `CMD ["python", "-m", "app.serve"]` is in exec form, so python is PID 1 and gets SIGTERM itself. `STOPSIGNAL SIGTERM`.
- No image was built here: this lane may not run `docker build`. `tests/test_dockerfile.py` checks the file statically, and `tests/test_entrypoint.py` runs the health check's own command (read from the Dockerfile) against a real gateway process.

**What a caller will notice**

- Nothing under `python server.py`, which still serves development as before.
- Under `python -m app.serve` (and the image), after SIGTERM: `/v1/health` is a 503 `shutting_down` for the drain. Other requests are still served, and each kept-alive connection is closed after its next reply, so a client's next request opens a new connection, which a load balancer sends elsewhere. A request still running 30 s after the drain ends (a long stream, say) is cancelled and its connection closed. Under `server.py` it waited for SIGKILL instead: after the platform's grace period (Docker's is 10 s), or never under a supervisor with none.

**Settings to add (`.env.example`)**

- `INFERROUTE_SHUTDOWN_DRAIN_S` (5, at least 0): after SIGTERM, how long health is a 503 while requests are still served. 0 closes the listener at once.
- `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S` (30, at least 0): then, how long requests in flight get before they are cancelled.
- A deployer must also give the container a stop grace period longer than the two together, plus a few seconds for the lifespan's shutdown: `docker run --stop-timeout 45`, compose `stop_grace_period: 45s`, Kubernetes `terminationGracePeriodSeconds: 45`. Docker's default of 10 s cuts the drain off with SIGKILL.

**Tests**

- New: `tests/test_entrypoint.py` (19 tests). Each process test starts `python -m app.serve` as a child process on a free 127.0.0.1 port, in a temporary folder (no `.env` is read), and stops it with SIGTERM by its PID. The child is outside `tests/conftest.py`'s network guard, so its environment is built from nothing: no provider key, every store and endpoint at a closed loopback port, and tracing, RAG and MCP off. A probe sampled the children's sockets with `lsof` for a whole run and found no address other than loopback. The tests check: health answers 503 after SIGTERM while `/v1/models` is still a 200, and the image's health check passes before and fails after; a request held open does not hold the shutdown past its timeout, and the lifespan's shutdown still runs; `WEB_CONCURRENCY=4` is refused before anything binds; the health check fails with nothing listening, and ignores a proxy in the environment; a 503 read by the health check or by the tests' own client is closed, not left for the collector (`test_a_503_reply_is_closed_once_read`: a urllib `HTTPError` holds the reply's socket, and the full suite warned `ResourceWarning: Implicitly cleaning up <HTTPError 503>`). Unit tests cover the uvicorn config (no reload, one worker, the drain and the timeout from the settings), the defaults, the worker check, the health check's address, and the route's 503.
- New: `tests/test_dockerfile.py` (10 tests), with `tests/dockerfile.py` to read the file as the builder does. They check the pinned slim base; a numeric user that is not root, after the last `RUN`; one `pip install`, of `requirements.lock` with hashes and wheels only; `COPY` of `app/` and the lock alone, with no `ADD`; a `.dockerignore` that ignores everything and lets in exactly what `COPY` takes; written files in a directory the user owns; the health check; the exec-form `CMD` with no `ENTRYPOINT`; the exposed port. One more test checks that every module `app/` imports is a package `requirements.lock` pins, so an import of a dev-only package, of `tests/` or of `server.py` fails here before it fails in the image.
- Bite checks: 22 edits, each taken out and the file put back byte for byte. Taking out the flag, the route's 503, the graceful timeout, the drain, `reload=False`, the worker check, the defaults, the health check's verdicts, its wildcard address or its proxy bypass fails the tests named above. So does taking out `USER`, `--require-hashes`, `--only-binary`, the runtime lock (for the dev lock), `COPY app/` (for `COPY .`), the `HEALTHCHECK`, the exec `CMD` (for `python server.py`), the patch pin, the outbox path, the owned directory, `.dockerignore`'s `*`, or a lock pin that the app imports.
- Measured: plain run 1836 passed, 85 skipped, 1 xfailed (abdea11: 1807, 85, 1). With Redis and both Postgres servers, 1920 passed, 1 skipped, 1 xfailed (abdea11: 1891, 1, 1). No existing test changed. `make lint` passes: ruff clean, mypy with no new errors (135 baseline entries), actionlint clean.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: one uvicorn process per container, scaled by running more containers. There is no Prometheus multiprocess mode, and `WEB_CONCURRENCY` other than 1 is refused by the entrypoint. `uvicorn app.main:app --workers N` is still possible by hand, and is documented against.
- Default taken 2026-12-25, owner to confirm: requests in flight get 30 s after the drain (`INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S`). operability.md's OP-06 asks for at least 150 s, above the 120 s upstream read timeout: with 30 s, a long stream running at shutdown is cut off, and a deployment that wants none cut can raise it together with its stop grace period.
- Default taken 2026-12-25, owner to confirm: a 5 s drain (`INFERROUTE_SHUTDOWN_DRAIN_S`) during which health is a 503 and requests are still served. That is enough for a Kubernetes endpoint removal or a load balancer's next health check to take effect. Without a drain, the flip could not be seen: the listener closes at once on SIGTERM.
- Default taken 2026-12-25, owner to confirm: the base image is pinned to the patch release and Debian release (`python:3.14.6-slim-trixie`), not by digest, since a digest cannot be looked up offline. The build argument takes one.
- Default taken 2026-12-25, owner to confirm: the image puts the outbox and the JSON key store in `/var/lib/inferroute` (user 10001, mode 0700), with no `VOLUME` instruction. A `VOLUME` would make an anonymous volume per container that nobody manages. The deployment mounts one (package 13 is to require it).
- Default taken 2026-12-25, owner to confirm: the health check reads `/v1/health`, which now answers 503 while shutting down. Package 14 splits it into live and ready, and then the check should move to live.

**Left for later**

- The image has never been built: this lane may not run Docker. The lead, or a CI job (`docker build`, then start it with the services and check that health turns 200), should build it once before anyone deploys it. The wheel check above makes a missing wheel unlikely, but it is not a build.
- From PATH-TO-9's longer note, outside this lane's list: the version in `build_info`, a production compose (the gateway on an internal network, Redis with a password and AOF, a metrics scrape that works on Linux), and CI's dependency audit, secret scan and actions pinned by commit.
- The lifespan's shutdown has no bound of its own: uvicorn waits for it. Each step is bounded by its client's timeouts (Postgres `command_timeout` 30 s, Redis, httpx), except the Langfuse flush, which is synchronous (package 10). The container's SIGKILL is the last bound.
- `limit_concurrency` and a backlog (PERF-07) belong to package 5's overload cap.

## Package 10 (SEE-FAILURES): what changed and why

A failed call is now as visible as a good one. Each item was reproduced first at abdea11 (a probe test per item, run on an extract of that commit: all seven failed), and each fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (31 bite checks).

**Logs: JSON lines, each with its request's ids (OBS-02, OP-09)**

- Nothing configured logging. Under uvicorn the `inferroute` logger had no handler and an effective level of WARNING (probe P1), so every INFO line was dropped, and WARNING lines reached stderr through Python's last-resort handler as a bare message: no time, level, logger or request id. A pinned model's provider 5xx wrote no line at all, only the INFO request line production dropped (P2).
- `app/observability/logs.py`: the lifespan's first step, `configure_logging()`, puts one handler on the root logger that writes to stdout, as JSON lines by default (`INFERROUTE_LOG_FORMAT=text` for a laptop), with the gateway's lines from `INFERROUTE_LOG_LEVEL` (INFO) up and libraries' from WARNING. uvicorn's own lines go through it too, and its access line is turned off: the gateway writes its own.
- Every line carries `time`, `level`, `logger`, `message` and, when written while a request is served, its `request_id`, `trace_id`, `span_id`, `tenant_id` (the opaque id) and `key_id` (never a key). The outermost middleware binds the request's state for the life of the request, and a filter on the handler reads it as it is when the line is written, so a line written after auth has the tenant. An exception's line has `error_type` and `traceback`. Lines are ASCII with JSON escapes, so a lone surrogate (an `os.fsdecode` file name in a tool's output) or a stdout that is not UTF-8 cannot stop a line being written.
- One access line per request (`app/observability/access_log.py`, `AccessLogMiddleware`, outside even the request-id middleware): `method`, `path` (no query), `route` (the route's template), `status`, `duration_ms`, `error_code` (read from the error body, whichever layer wrote it, or from a stream's error event), `cause`, `provider`, `model`, `cost_usd`, `cost_status`, `cache`, `stream_outcome` and `client`. It is INFO, or WARNING for a 5xx, for a provider's failure under a 200 stream, and for the 429 when every provider is rate-limited (since wave 3, R2-N1). 401s and 429s from auth and rate limiting, the body limit's 413 and a crash's 500 each get one. The old per-request INFO line (`metrics_middleware`, which recorded no metric) is gone with its middleware.
- A WARNING line for every failed provider attempt (`app/observability/attempts.py`): `provider`, `model`, `outcome`, `status`, `code`, `duration_ms` and `detail` (the start of the provider's error message, the caller-safe text; for a gateway bug only the exception's class). An attempt refused before it was sent (`unsupported`) is INFO; a cancelled one writes nothing.
- The 500 `internal_error` line now carries the request id the caller got, as README's error table promised ("its `X-Request-Id` finds the detail in the logs").
- The usage-outbox replay and the late migration `get_pool()` can start each run outside any request (`start_outside_request` in `app/observability/logs.py`): started by whichever request found Postgres back, they would otherwise have stamped every line they wrote, for as long as they ran (a late migration retries for minutes), with that one request's and tenant's ids.
- No line carries prompt or answer text, at any level. (Not true of a provider's or a library's error that quoted it, until 2026-12-28: lane watch, RUN-R2.) Turning INFO on made one such line live: `IntelligenceAware`, the strategy every `model="auto"` call goes through, logged the first 60 characters of the first message (often the tenant's system prompt) with the request's ids. That line now has only the complexity and its source, at DEBUG (`app/routing/strategies.py`). Tested with a prompt holding an email address, on a pinned model and on `auto` through the production strategy with every level on.
- A billed attempt the caller got only an error from (a reply that broke a strict schema, an attempt that got no answer) puts its charge on the access line: `cost_usd` and `cost_status` as its usage row has them (`priced` with the amount, or `unknown`), added up when there are several, and unknown if any of them is. They said `null` before, while the tenant was charged.

**Spans: an error says so, and each provider attempt is a span (OBS-03)**

- `end_span` always set status OK, the HTTP status became one string attribute (`llm.attributes = "{...}"`), a failed request's span had `provider=''`, and there were no child spans (P3: a pinned provider 503, returned as a 502, was one span with status OK).
- A request that fails on the gateway's or a provider's side (a 5xx) is an ERROR span with `error.type` (the gateway's error code, which `gateway_error_handler` now notes on the request, or the status), `inferroute.error.cause` (the access line's cause, for any 4xx or 5xx) and `http.response.status_code`, and names the provider and model it last tried. A crash is `internal_error`, cause `internal`. A stream that breaks off after its 200 is an ERROR span with the code its error event carried and, since wave 3 (R2-N3), the access line's cause; a client that leaves is not an error.
- Any 4xx (a bad body, a spent budget, a quota, a model the key may not use) keeps `error.type`, `inferroute.error.cause` and `http.response.status_code`, but its span's status is left unset, as OpenTelemetry's HTTP conventions say for a SERVER span: trace tools' error rates and error-based sampling then count the gateway's and the providers' failures, not callers' mistakes (`is_failure` in `app/observability/tracing_backend.py`). That includes the one 4xx that is not the caller's: the 429 when every provider is rate-limited. It shows as `inferroute.error.cause="provider_rate_limited"` on the request span, as the attempts' CLIENT spans, which are ERROR whatever their status, and in `inferroute_http_responses_total{cause="provider_rate_limited"}`.
- Each provider attempt is a CLIENT span named `chat {model}`, a child of the request's span (the request span is made current around the route, `TracingContext.active`), with `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, and on success the response model, id and usage; a failed attempt is ERROR with `error.type` (its outcome) and the provider's status. Failover shows as two attempts under one request. The attempt observer wraps the action `FailoverChain` runs, from `RoutingService` (`observed(action, model_for=plan.model_for)`), so `app/resilience/failover.py` is untouched. It makes a span only while the request's span is recording: with tracing off it makes none.
- The request span carries `inferroute.request_id`.

**Metrics: the provider and the cause of every failure (OBS-05)**

- At abdea11 every chat failure counted as `inferroute_request_total{provider="unknown", status="error"}`, a 402 for a spent budget did not count at all (P4), a quota 429 never moved `inferroute_quota_exceeded_total` (P5: it had no caller), and duration was observed on success only.
- `inferroute_http_responses_total{route, status_code, cause, provider}` counts every response, failures included, with `inferroute_http_request_duration_seconds{route, cause}` for every outcome. `cause` is one of a fixed list (`error_cause` in `app/observability/access_log.py`): `none`, `invalid_request`, `authentication`, `permission`, `rate_limited` (the gateway's own limiter), `provider_rate_limited`, `quota`, `budget`, `limits_unavailable` (a USD cap, quota or rate limit Redis could not check: package 7), `key_store_unavailable`, `no_provider`, `provider_overloaded` (package 16: every provider tried was overloaded; a provider failure for alerting and Langfuse), `provider_error`, `provider_timeout`, `unusable_reply`, `internal`, `unavailable`, `client_closed`, `deadline` (package 6: the call's deadline passed before any provider had it), `other`. A provider's own error code passed on with its 4xx is never a value. `route` is the route's template (`unmatched` for a path no route serves), so made-up paths add one series however many there are (tested with 30).
- `inferroute_provider_attempts_total{provider, model_family, outcome}` and `inferroute_provider_attempt_duration_seconds{provider, outcome}`, one per call to a provider. `outcome`: `success`, `caller_error`, `rate_limited`, `provider_error`, `unanswered`, `unusable_reply`, `unsupported`, `gateway_error`, `cancelled`. `model_family` is the catalog's name for the model (a dated snapshot as its family), or `other`: a pinned name is the caller's string.
- `inferroute_quota_exceeded_total{tenant_id}` now counts each quota refusal, the 429 and the 400 `request_exceeds_quota`. The fail-open counter from package 2 (`inferroute_limit_checks_failed_open_total`) is unchanged.
- `inferroute_request_total` names the provider last tried on a failure, where it said `unknown` (still `unknown` when no provider was tried).

**Langfuse records cost (OBS-06)**

- The backend opened every observation as a Langfuse "span", and on a span the SDK's `update()` drops `model`, `usage_details` and `cost_details` (a probe against the installed langfuse 5.3.0, offline). So README's "Cost/tokens as first-class traces" was false, and the four tests passed only because their fake took any field.
- A chat request is now a "generation" (`observation_type`, passed from `tracing_middleware`), with its model, usage and the gateway's own cost; other routes stay spans. A request the gateway or a provider failed (5xx, a provider's failure under a stream's 200, or the 429 when every provider is rate-limited) is an ERROR observation, and a caller's 4xx (a quota, a budget, a bad body) a WARNING one, each with the error type as its status message. The gateway's own rate limiter refuses before tracing, so its 429 has no observation: it shows only on the access line and in `inferroute_http_responses_total{cause="rate_limited"}`. Langfuse records no attempt observations, so without that 429 rule a provider rate-limit outage would never show as an ERROR there (`_langfuse_level`). Tests run the real SDK with an in-memory exporter and read what it stores.

**The outbox counters have tests (OBS-09)**

- `inferroute_usage_rows_{spooled,replayed,dropped,sanitized}_total` were read by no test. The usage-log tests now check that each path moves its counter, and only it: rows kept and replayed, a row Postgres rejects, a row stored made storable, an outbox line that is not a row, and a new case, a row the outbox cannot keep (a full disk) while Postgres is away, which counts as dropped. No code changed for this.

**Names other tools read (OBS-11)**

- The span had every LLM field twice (`input_tokens` and `llm.input_tokens`) and nothing under `gen_ai.*` (P6). It now has each fact once, under the OpenTelemetry names (`app/observability/genai.py`): `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens` (cached included, as the conventions ask), `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens`, `error.type`; the stable HTTP names `http.request.method`, `url.path`, `url.scheme`, `http.route`, `http.response.status_code`; and `inferroute.*` for what the conventions have no name for (`cost_usd`, left off when unknown, `cost_status`, `cache_hit`, `routing_decision`, `complexity`, `tenant_id`, `request_id`, `error.cause`, `rag.*`). Opted-in message text keeps package 9's `llm.prompt` and `llm.completion`.

**Joining a client's trace (OBS-12, the gateway's side)**

- The gateway already accepted a valid incoming `traceparent` and returned `X-Request-Id` on every response, errors included (`tests/gateway/test_trace_correlation.py`, `test_internal_errors.py`): that part did not reproduce. New tests pin it through this package's surfaces: a caller's trace id is the trace of the request span, of its attempt spans and of its access line, and a 401, a 404 for an unknown path, a 413 and a 502 each carry `X-Request-Id`, the same id as their access line. meshloop's side (send a `traceparent`, keep `X-Request-Id` per step) is in the lead's queue for meshloop.

**What a caller will notice**

- Nothing on the wire: no response, status or header changed.
- An operator will: stdout is JSON lines (uvicorn's text access line is gone); the exported span's attribute names changed (a trace dashboard on `cost_usd`, `provider`, `input_tokens`, `http.url` or `llm.*` must move to the names above); each provider attempt is a child span; Langfuse shows chat requests as generations with cost; new metrics as above, and `inferroute_request_total` failures name a provider.

**Settings a deployer may add (both optional)**

- `INFERROUTE_LOG_FORMAT`: `json` (default) or `text`.
- `INFERROUTE_LOG_LEVEL`: `DEBUG`, `INFO` (default), `WARNING` or `ERROR`, for the gateway's own lines.
- Metrics to alert on: `inferroute_http_responses_total{cause="provider_error"|"provider_timeout"|"unusable_reply"|"internal"}` by `provider`, and `inferroute_provider_attempts_total{outcome!="success"}` by `provider` (alert rules are package 14's).

**Tests changed on purpose**

- `tests/gateway/test_llm_span.py::test_the_exported_span_has_the_cost_and_cache_tokens`: picks the SERVER span (the attempt is a second, CLIENT span) and reads the new names.
- `tests/gateway/test_trace_content.py`: picks the request span through a helper that also checks the attempt span carries no text; the provider and tokens under the `gen_ai.*` names; `url.scheme` and `url.path` in place of `http.url`.
- `tests/gateway/test_cors.py::test_cors_wraps_auth_and_the_request_id_wraps_everything`: the access log is outermost, the request id second, CORS third.
- `tests/gateway/test_key_not_leaked.py`: its fake tracing context takes `observation_type` and has `active()`, and its fake span has `provider` and `request_model`, as `TracingContext` and `LLMTraceSpan` now do.
- `tests/gateway/test_usage_log.py`: five tests assert the outbox counters (no other assertion changed), and one is new.
- `tests/conftest.py`: an autouse fixture puts logging back as it was after each test, since the real lifespan now configures it for the process.
- New: `tests/gateway/test_see_failures.py` (42 tests: logs, spans, metrics, request ids, billed failures' cost, background work outside a request) and seven tests with the real Langfuse SDK in `tests/observability/test_langfuse_backend.py`.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: logs are JSON lines on stdout by default; `INFERROUTE_LOG_FORMAT=text` switches to text for local development.
- Default taken 2026-12-25, owner to confirm: metric labels are the provider, the model family and the error cause (plus the route's template and the status code), never a string a tenant chooses. The tenant is on the log line and the span, not on the new metrics.
- Default taken 2026-12-25, owner to confirm: the gateway accepts an incoming `traceparent` and returns its own `X-Request-Id` on every response, errors included. A caller's own request id is not kept (OBS-12's `client_request_id` is not done).
- Default taken 2026-12-25, owner to confirm: Prometheus metrics keep the `inferroute_` prefix; the OpenTelemetry `gen_ai.*` names are used on spans, not as metric names.
- Default taken 2026-12-25, owner to confirm: the model family label is the catalog's name for the model (`family_of`, then the price table or `MODEL_SPECS`), else `other`. That is about 40 values today, one per catalog model, not one per vendor family.
- Default taken 2026-12-25, owner to confirm: the gateway configures logging in its lifespan, for the whole process (root handler, uvicorn's loggers), and turns uvicorn's access line off. A deployer who wants their own logging config sets it after startup or runs without this lifespan.
- Default taken 2026-12-25, owner to confirm: the access line is INFO for a response that did not fail on the provider's side, WARNING for a 5xx, for a provider's failure under a 200 stream, and (since wave 3, R2-N1) for the 429 when every provider is rate-limited; a failed attempt is WARNING, `unsupported` INFO. A refusal of the caller (4xx) stays INFO: it is the caller's, and WARNING would drown the provider's failures.
- Default taken 2026-12-25, owner to confirm: the access line carries the client's address (`client`, as uvicorn's line did), for abuse and auth-failure investigations.
- Default taken 2026-12-25, owner to confirm: a failed attempt's line carries the first 300 characters of the provider's error message (`ProviderError.message`, already safe to show the caller). It can in principle quote part of a request (a provider naming a bad field's value); the alternative was status and code only, which says less about what went wrong.
- Default taken 2026-12-25, owner to confirm: the span attribute names change outright (no transition period with both names): no dashboard reads them yet, and both would be the duplication OBS-11 asked to remove.
- Default taken 2026-12-25, owner to confirm: only `/v1/chat/completions` is a Langfuse generation. Embeddings and RAG calls carry no model or usage on their span yet, so an "embedding" observation would be empty.
- Default taken 2026-12-25, owner to confirm: no 4xx is an error on the OpenTelemetry request span (status unset, `error.type` and `inferroute.error.cause` kept), as the HTTP conventions say for a SERVER span; only a 5xx or a provider's failure under a stream's 200 is an ERROR there. The 429 when every provider is rate-limited is the exception in Langfuse only: an ERROR observation, because Langfuse has no attempt observations to show the outage, while trace tools have the attempts' ERROR CLIENT spans. Every other 4xx is a WARNING observation. A dashboard of 4xx refusals filters on `error.type`, `inferroute.error.cause` or `http.response.status_code`.
- Default taken 2026-12-25, owner to confirm: the `IntelligenceAware` routing line is DEBUG and carries no prompt text; per request, the complexity of a non-streamed `auto` call is still on its span (`inferroute.complexity`).

**Left for later**

- 401s and limiter 429s still get no span: `tracing_middleware` runs inside auth and rate limiting. Their access line and metrics cover them.
- Child spans for the classifier, RAG retrieval, the budget and quota checks and the usage insert (OBS-03's second half).
- Embedding calls (`/v1/embeddings`, RAG) do not go through the failover chain, so they get no attempt span, line or metric.
- The `traceparent` sent upstream still names the request span, not the attempt span. Making the attempt the parent needs the headers built per attempt, inside the action.
- Langfuse `user_id` and `session_id` (the tenant, a `run_id` from metadata) are not set; the tenant is in the metadata.
- `service.version` on the trace resource is still the hard-coded "0.1.0" (package 12's build version).

**For the lead, when merging**

- Files of other packages touched, each minimally: `app/routing/strategies.py` (the `IntelligenceAware` log line: no prompt text, DEBUG; `message_text` is still used by the heuristic); `app/core/database.py` (`_run_in_background` starts its task with `start_outside_request`, and its import); `app/routing/routing_service.py` (`RoutePlan.model_for`, and `observed(...)` around the two actions handed to `FailoverChain.execute`; package 5's breakers per provider and model should keep that wrapper, and `failover.py` is untouched); `app/gateway/errors.py` (one line in `gateway_error_handler`; package 16 normalizes errors: keep the line, and the access line reads `{"error": {"code"}}` from the body); `app/main.py` (the lifespan's first line, `metrics_middleware` removed, `AccessLogMiddleware` added outermost; packages 5, 7 and 12 edit this file: a new middleware of theirs goes inside the access log); `app/gateway/middleware.py` (`tracing_middleware`, `CHAT_PATH`, `metrics_middleware` deleted); `app/core/config.py` (two settings); `tests/conftest.py`, `tests/gateway/test_cors.py`, `tests/gateway/test_key_not_leaked.py`.
- Package 12 (entrypoint): logging is set in the lifespan, so it works under `server.py`, the `uvicorn` command line or a process manager; `--no-access-log` is not needed. Keep one worker per process (OBS-10) or the new counters jump like the old ones.
- A new gateway error code gets its cause from its status unless it is added to `_CAUSE_BY_CODE` in `app/observability/access_log.py`.
- No package added, so no `make lock`. Copy the two settings into `.env.example`.

## Package 5 (FAIR-SHARE): what changed and why

No tenant can take service from another. Every item was reproduced at abdea11 first, by a probe through the real app with fakes behind it, and every behaviour added here has a test that fails with the fix taken out and passes again once the file is put back byte for byte (the bite check, 40 specs). Review rounds then found six more gaps, each reproduced by its probe and fixed below (marked "Found in review").

**Calls in flight: each tenant's own limit, and a ceiling for the gateway (SEC-G1, RR-4, PERF-02)**

- Reproduced: with a provider holding tenant A's calls, A's 60 calls got 50 through and 10 refused, and tenant B's one call got a 503 `no_provider_available`, "No providers available (all circuit breakers open)", which was false: the cause was the 50-slot `RetryBudget`, shared by every tenant.
- Now each tenant has an in-flight limit from its plan: `Limits.max_in_flight` (the admin API's `limits`, the CLI's `--max-in-flight`), on the tenant and, optionally, on a key. A plan that sets none gets one call in flight per 20 requests a minute of its rate limit, at least 2 (`app/resilience/in_flight.py`): the default plan (10 a second, 600 a minute) gets 30, 60 a minute gets 3. Past it: 429 `tenant_concurrency_limit`, `Retry-After: 1`, `error.limit`, counted in `inferroute_tenant_concurrency_rejected_total{tenant_id}`.
- And the process has a ceiling for every tenant together, `INFERROUTE_GATEWAY_MAX_IN_FLIGHT` (512): past it a 503 `gateway_overloaded`, `Retry-After: 1`, counted in `inferroute_gateway_overloaded_total{cause="calls_in_flight"}`; `inferroute_gateway_calls_in_flight` shows the count.
- Both are counted by `InFlightLimitMiddleware` (`app/gateway/in_flight.py`), pure ASGI, just inside auth, on the four model routes (chat, embeddings, `/v1/rag/query`, `/v1/rag/upsert`). It runs before any route reads the body, so a refused call costs no parsing (PERF-13), and a call keeps its place until its response is sent in full: a stream counts for its whole life, where the old slot was given back at its first event.
- `RetryBudget` stays, as a backstop: `INFERROUTE_RETRY_BUDGET_MAX_CONCURRENT` goes from 50 to 512. Each request makes one attempt at a time, so under the ceiling it is never reached; when it is, the call is a 503 `gateway_overloaded` (`cause="attempts_in_flight"`), no longer "all circuit breakers open".
- Tests: `tests/gateway/test_fair_share.py` (A at its limit gets the 429 and B is served; a key's own limit; a stream holds its place until it ends; the ceiling's 503 and metric; a refused call never reads its body; the scaled numbers; the field's validation).

**A full connection pool never charges a breaker (PERF-01)**

- Reproduced: an `httpx.PoolTimeout` (no connection free within the 5 s pool wait, so nothing was sent) came out of both adapters as a 504 "timed out waiting for the provider", kind PROVIDER. Five of them opened the breaker, and every tenant then got a 503 from that provider.
- New failure kind `HELD_BACK` (`app/adapters/errors.py`): the gateway kept the call back and nothing was sent. `ProviderError.pool_full` is one (503 `gateway_overloaded`, Retry-After 1). The OpenAI adapter catches `httpx.PoolTimeout`, the Anthropic adapter an SDK connection error caused by `httpx2.PoolTimeout`. FailoverChain gives a held-back attempt no verdict (the breaker's test slot goes back), tries the next provider, and counts `cause="connection_pool"`. When every candidate held the call back, the caller gets the held-back error's own status and code, with Retry-After (`_from_held_back` in `app/gateway/errors.py`).
- Tests: `tests/adapters/test_pool_full.py` (both adapters, plain and streamed), `tests/resilience/test_fair_breakers.py::test_a_full_connection_pool_never_charges_the_breaker`, and the gateway test: six pool-full calls are 503s, the breaker stays closed, and the next tenant is served at once.
- Not done: pool size and pool wait as settings per provider, and a gauge and histogram for the pool (PERF-01's last two bullets). The pool stays 100 connections a provider, below the 512 ceiling, so a pool can fill; now that only costs the calls past it a 503.

**Breakers per model, on a failure rate, with a growing cooldown, and timeouts per tenant (RR-2, SEC-G1)**

- Reproduced: Opus answering 529 five times opened the one `anthropic` breaker, and Sonnet then got a 503; tenant A's five read timeouts opened it, and tenant B then got a 503; a breaker fed a failure and a success in turn 100 times stayed closed; every opening lasted 15 s, however often it reopened.
- Per deployment (`app/resilience/breakers.py`, `BreakerBoard`): the breaker registered for a provider stands for its default model (what "auto" and routing configs use, and what `/v1/health` shows). A call pinned to another model gets a breaker of its own, made on first use with the same settings, named `provider/model` on the `inferroute_circuit_breaker_state` gauge. Model names come from callers, so at most 256 are kept; past that the one used longest ago goes, a closed one first, and its gauge series with it.
- A timeout (a 504: our read timeout, a stream timing out part-way, the provider's own 504) counts only against the tenant whose call it was, on that tenant's own breaker for the deployment (never a metric label; at most 4,096 kept). That tenant is then refused there for a while (503 `no_provider_available`, whose message says it is this tenant's calls), with no further paid attempt; other tenants are served. Every other failure counts against the deployment's breaker, for everyone.
- Found in review: the Anthropic adapter reported a connect timeout as a 504 like a read timeout, so it counted against the calling tenant only. Twenty tenants with one connect timeout each left the shared breaker closed and made twenty connect waits; a black-holed Anthropic stayed in routing, and each new tenant (each distribution-os workspace) paid up to five waits before its own breaker opened. A connect timeout means nothing reached Anthropic, as with a refused connection, so the adapter now reports both as `ProviderUnreachable` (502 "could not reach Anthropic"), as the OpenAI adapter already did; the shared breaker opens after five, whoever made them.
- On a failure rate: besides 5 failures in a row, a breaker opens when at least half the calls in the last 60 s failed, once there are 10 of them (`INFERROUTE_CIRCUIT_BREAKER_FAILURE_RATE`, `_MINIMUM_CALLS`, `_WINDOW_S`). The window is kept in ten slices, so its memory does not grow with traffic.
- A growing cooldown: each opening again, without the breaker having stayed closed a whole window in between, doubles the cooldown, up to `INFERROUTE_CIRCUIT_BREAKER_MAX_COOLDOWN_SECONDS` (300): 15, 30, 60, 120, 240, 300 s. A test call that never reports (RR-1's time limit) reopens it for the same cooldown, not a longer one.
- Found while reproducing: a success from a call let in before the breaker opened closed it again at once. Under load, a half-broken provider was so reopened by whichever call happened to succeed next. Now only the half-open test call closes an open breaker.
- Found in review: that held only while the breaker was open. Once it was half-open, the late success of a call let in while it was closed still closed it, with the real test call still out. `record_success` now takes the call's `Admission` (the `Gate` passes it): a half-open breaker closes only on a success holding the current round's test slot; any other is no verdict. (That rule was later widened to the success of any test call no newer verdict overtook: next bullet.) The MCP gateway keeps no admissions (`can_execute`), so its success is taken as the test call's, as before.
- Found in review: that first rule also ignored a test call that outlasted the half-open timeout (150 s), against the wave-1 default (SK-P2-7) that its success still closes the breaker. A healthy Claude reply can last longer than 150 s, and with every call that long the breaker never closed again: a probe with 200 s calls, one every 10 s, was still half-open after 3,000 s, with 282 of 300 calls refused (503 `no_provider_available`). Now the success of any test call closes the breaker, half-open or open again after the timeout, unless a newer verdict overtook it: a later test call that failed, or a close and a new opening. Only a call let in while the breaker was closed is no verdict. The same probe now closes at 220 s.
- Found in review: the MCP gateway's replica breakers are the same class, so they too now open on the failure rate and back off with a growing cooldown (from `INFERROUTE_MCP_CIRCUIT_BREAKER_COOLDOWN` up to the 300 s maximum). That is kept, as a default below, rather than special-casing MCP.
- Tests: `tests/resilience/test_fair_breakers.py` (the rate, the window, the doubling and its reset, the late success while open and while half-open and through a gate, an overdue test call's success closing the breaker unless a newer verdict overtook it, healthy 200 s calls closing it through a gate, a success without an admission, models kept apart, the bound, Anthropic connect timeouts plain and streamed opening the shared breaker) and the gateway tests (Opus's 529s leave Sonnet and "auto" served; A's timeouts, plain and streamed, open only A's breaker and B is served).

**Request caps before validation (PERF-13)**

- Reproduced: 50,001 one-letter messages (1.9 MB) were a 200 in 0.17 s; at the 32 MiB cap that is seconds of event-loop time in which no other request moves.
- The byte cap was already checked before the body is read (a 413, BodySizeLimitMiddleware). Now the decoded body's counts are checked before the surrogate walk and the validation (`app/gateway/request_caps.py`): more than `INFERROUTE_MAX_CHAT_MESSAGES` (4,096) messages is a 400 `too_many_messages`, more than `INFERROUTE_MAX_CHAT_CONTENT_PARTS` (4,096) content parts in all the messages a 400 `too_many_content_parts`, both with `param` `messages`. The parts are capped too, since one message with a million parts costs what a million messages do. The same 50,001-message body is now a 400 in 0.02 s.
- Found in review: messages and parts were not the only lists. One message with 300,000 tools (23.7 MiB) was a 200 after 3.5 s through the route, an assistant message with 300,000 tool calls after 1.1 s, and 300,000 reasoning details took 0.6 s to validate. Every list the request model turns into objects is now capped the same way: more than `INFERROUTE_MAX_CHAT_TOOLS` (1,024) tools is a 400 `too_many_tools` (`param` `tools`); more than `INFERROUTE_MAX_CHAT_TOOL_CALLS` (4,096) tool calls, or `INFERROUTE_MAX_CHAT_REASONING_DETAILS` (4,096) reasoning details, in all the messages is a 400 `too_many_tool_calls` or `too_many_reasoning_details` (`param` `messages`). Past decoding, those bodies are now refused in under 0.01 s, and a body at every cap at once (4,096 messages, 4,096 parts, 4,090 tool calls, 4,096 reasoning details, 1,024 tools) validates in 0.04 s. Plain JSON (`stop`, `annotations`, a tool's `parameters`, `metadata`) builds no model objects, so no count cap applies to it: what it costs is the decoding, the surrogate walk and the validation of its values. That is about 0.1 to 0.2 s per 10 MiB for a list of strings, but objects with many keys cost more: one tool whose `parameters` hold 2.3 million keys (27.5 MiB, under the 32 MiB byte cap) took about 1 s to decode and 0.4 s more to walk and validate, and was accepted (measured 1.4 s, and 2.8 s on a loaded machine). So a body at the byte cap can still hold the event loop for about 1.5 s; only the byte cap bounds it (see "Left for later").
- Tests: the cap tests in `tests/gateway/test_fair_share.py` (messages, parts, and each of tools, tool calls and reasoning details; a body at every cap is served; the shipped tool cap refuses 100,000 tools).

**Each plan's share of the provider account's rate limit (X-UPSTREAM-RATELIMIT)**

- Reproduced: with a provider account that answers 429 after 20 calls a minute, tenant A made 20 calls, each inside its own limits, and tenant B's first call got the provider's 429.
- `INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE` (empty: nothing is shared out) names each provider account's request limit, as this process may use it: `anthropic=4000,openai=5000`. For a listed provider, `UpstreamShare` (`app/resilience/upstream_share.py`) counts each tenant's calls in a sliding 60 s window. Four fifths of the account (the pool) are split among the tenants active in the window, weighted by their plans' rate limits (the default rate for a plan with none); the last fifth is kept for a tenant that has not called yet. A tenant under its share is let through while the account has room (and may always make one call a window); one over it may borrow pool room that no tenant uses and no active tenant's unused share holds back. So a lone tenant can use the whole pool, a newcomer is served at once, and the account is never asked for more than its limit.
- A call over its share is held back before anything is sent: kind `HELD_BACK`, so an "auto" call tries the next provider, and when none can take it the caller gets a 429 `upstream_share_exhausted` with Retry-After (when its oldest call leaves the window), counted in `inferroute_upstream_share_refused_total{provider}`. The plan's weight reaches the routing service as the routing input `x-fair-share-weight`, which, like `x-tenant-id`, never goes upstream.
- Found in review: an attempt that never reached the provider (a full pool, a request this provider cannot take, a connection never made) still used its place. With an account of 5, four pool-full 503s left the tenant refused with a 429 for up to a minute once the pool had room, though the account had been sent nothing, and meshloop retries each 503 twice. `UpstreamShare.take` now returns the call's `Place`, and the routing service gives it back (`give_back`) when the attempt failed before anything was sent, plain or streamed.
- Tests: `tests/resilience/test_upstream_share.py` (borrowing, the newcomer's fifth, weights, the account limit, the wait, the setting, a place given back, one given back after it left the window) and three gateway tests (the third: pool-full and unreachable attempts, plain and streamed, give their places back) (A borrows the pool and is then refused, B is served, and the refused calls never reach the provider; the shares follow the plans' rate limits).

**What a caller will notice**

- A tenant with its plan's calls in flight (30 for the default plan) gets a 429 `tenant_concurrency_limit` with `Retry-After: 1` on its next one; meshloop waits and retries. A long stream counts until it ends.
- A gateway past 512 calls in flight, or a provider pool with no free connection, answers 503 `gateway_overloaded` with `Retry-After: 1`, where the first was a 503 `no_provider_available` without one and the second a 504 (or a 502 "All providers failed") that also opened the breaker.
- One model's failures no longer refuse other models at the same provider; one tenant's timeouts no longer refuse other tenants. A tenant whose own calls kept timing out gets a 503 `no_provider_available` for a while, without another paid attempt.
- A provider failing half its calls is taken out of routing, and one that keeps failing is tested less and less often (up to every 5 minutes).
- A chat body with more than 4,096 messages or 1,024 tools, or more than 4,096 content parts, tool calls or reasoning details in all its messages, is a 400.
- A connect timeout at Anthropic is a 502 "could not reach Anthropic", as at OpenAI, where it was a 504.
- With `INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE` set, a tenant over its share of a provider account, when none is free to borrow, gets a 429 `upstream_share_exhausted` with Retry-After instead of the provider's own 429.

**Settings to add** (all optional; the lead copies them into `.env.example`)

- `INFERROUTE_GATEWAY_MAX_IN_FLIGHT` (512), `INFERROUTE_MAX_CHAT_MESSAGES` (4096), `INFERROUTE_MAX_CHAT_CONTENT_PARTS` (4096), `INFERROUTE_MAX_CHAT_TOOLS` (1024), `INFERROUTE_MAX_CHAT_TOOL_CALLS` (4096), `INFERROUTE_MAX_CHAT_REASONING_DETAILS` (4096), `INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE` (empty).
- `INFERROUTE_CIRCUIT_BREAKER_FAILURE_RATE` (0.5), `INFERROUTE_CIRCUIT_BREAKER_MINIMUM_CALLS` (10), `INFERROUTE_CIRCUIT_BREAKER_WINDOW_S` (60), `INFERROUTE_CIRCUIT_BREAKER_MAX_COOLDOWN_SECONDS` (300).
- Changed default: `INFERROUTE_RETRY_BUDGET_MAX_CONCURRENT` 50 → 512. A deployment that set 50 explicitly keeps the old shared cap; drop it.
- A plan's `max_in_flight` limit (admin API `limits`, CLI `--max-in-flight`).

**Tests changed on purpose**

- `tests/resilience/test_breaker_verdicts.py::test_a_test_slot_the_retry_budget_stopped_is_given_back` expected `NoProviderAvailable` when the retry budget was full; it now expects `ProvidersExhausted` whose only error is a held-back `gateway_overloaded`, since the old message ("all circuit breakers open") was false. The slot is still given back.
- `tests/resilience/test_circuit_breaker.py::test_the_state_gauge_follows_every_state_change` waits 20 s, not 10, after the failed test call, since a breaker that opens again stays open twice as long.
- New: `tests/gateway/test_fair_share.py` (25), `tests/resilience/test_fair_breakers.py` (18), `tests/resilience/test_upstream_share.py` (8), `tests/adapters/test_pool_full.py` (4): 55 in all. Measured: the plain run gives 1862 passed, 85 skipped, 1 xfailed (was 1807, 85, 1); with Redis and both Postgres servers, 1946 passed, 1 skipped, 1 xfailed (was 1891, 1, 1). `make lint` passes, with no new mypy errors (135 baseline entries).

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: a plan without `max_in_flight` gets one call in flight per 20 requests a minute of its rate limit, at least 2: the default plan (600 a minute) 30, 60 a minute 3, 1,200 a minute 60. At its plan's full rate, calls of 3 s each fill it. Over the limit: 429 `tenant_concurrency_limit`, `Retry-After: 1`.
- Default taken 2026-12-25, owner to confirm: the gateway's ceiling is 512 calls in flight per process, on the chat, embeddings and RAG routes, with the admin held to the ceiling only; over it a 503 `gateway_overloaded` with `Retry-After: 1`, counted in `inferroute_gateway_overloaded_total`.
- Default taken 2026-12-25, owner to confirm: the in-flight counts and the upstream shares are kept per process, in memory, not in Redis. With several processes on one account, each holds a tenant to its limit, and `INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE` should be the account's limit divided among them. A shared count needs Redis leases that a crashed instance cannot leak, which package 7's Redis work should carry.
- Default taken 2026-12-25, owner to confirm: refused at once, never queued: `fair_queue_enabled` stays unwired (PERF-02's bounded wait is not done). meshloop's Retry-After wait does the queueing.
- Default taken 2026-12-25, owner to confirm: a plan's weight in a provider account's limit is its rate limit (`requests_per_minute`, else the default 600). There is no separate weight field; one can be added to `Limits` if a plan should weigh differently from its rate. A fifth of each account is kept for a tenant that has not called in the last minute, and the shares count requests only, not tokens (the accounts' token limits are not shared out). `anthropic` and `anthropic-cheap` use one account but are configured as two entries.
- Default taken 2026-12-25, owner to confirm: a breaker opens on 5 failures in a row or on half of at least 10 calls in 60 s, and its cooldown doubles from 15 s to at most 300 s, starting again at 15 s once it has stayed closed for a whole window.
- Default taken 2026-12-25, owner to confirm: every 504 (our read or write timeout, a stream that timed out part-way, the provider's own 504) counts only against the calling tenant's breaker. A provider that hangs for everyone is so taken out of routing one tenant at a time (after each tenant's own 5 timeouts), not for all at once; 5xx answers and connections refused or not made within the connect timeout still count for everyone.
- Default taken 2026-12-25, owner to confirm: a call pinned to a model other than the provider's default has a breaker of its own, at most 256 such breakers per process, shown on the existing gauge as `provider="anthropic/claude-opus-5"`.
- Default taken 2026-12-25, owner to confirm: a chat body may hold 4,096 messages, 1,024 tools (OpenAI's own limit is 128; agents with many MCP tools need more), and 4,096 each of content parts, tool calls and reasoning details over all its messages; the 32 MiB byte cap is unchanged.
- Default taken 2026-12-25, owner to confirm: for the provider breakers (whose calls go through a `Gate`, which keeps each call's admission), only a test call closes an open breaker. The success of a call let in while the breaker was closed is ignored, open or half-open. A test call that outlasted the 150 s half-open timeout still closes it, also while it is open again for a new test, unless a newer verdict came first (a later test call failed, or the breaker closed and opened again).
- Default taken 2026-12-25, owner to confirm: a caller that keeps no admissions (the MCP gateway's replica breakers, through `can_execute`) has any success while half-open taken as the test call's, so there a late success of a call let in before the opening can still close a half-open breaker. While open, such a success is ignored. Giving the MCP gateway admissions would close this; it was left so as not to change the MCP code.
- Default taken 2026-12-25, owner to confirm: the MCP gateway's replica breakers follow the same rules as the provider breakers (a failure rate as well as failures in a row, a growing cooldown), with their own threshold and base cooldown (`INFERROUTE_MCP_CIRCUIT_BREAKER_THRESHOLD`, `_COOLDOWN`). A replica failing every other call is so taken out of rotation, where before it stayed in.

**Files outside this package's own area** (kept minimal, for the lead's merge)

- `app/adapters/errors.py`, `app/adapters/openai.py`, `app/adapters/anthropic.py` (package 16): the `HELD_BACK` kind and its two constructors, one pool-timeout branch in each adapter, and in the Anthropic adapter one branch (with `_NOT_CONNECTED`) that reports a refused or timed-out connection as `ProviderUnreachable`.
- `app/auth/keys.py`, `app/admin/cli.py` (package 17): the `max_in_flight` field and its CLI flag.
- `app/main.py` (packages 7 and 12): the middleware's import and one `add_middleware` line.
- `app/observability/metrics.py` (package 10): four metrics, after `rate_limit_rejected_total`.
- `app/gateway/routes.py`: one call to `check_chat_counts`, and the weight in `_routing_headers`.

**Left for later**

- Per-provider pool size and pool wait settings, and pool gauges (PERF-01); a bounded, fair wait instead of an immediate refusal (PERF-02); renaming `RetryBudget`.
- Counts shared across processes (above), and shares of the accounts' token limits.
- Embedding calls (`/v1/embeddings`, RAG) are held to the in-flight limits but do not go through the routing service, so they take no upstream share and have no breaker.
- `NoProviderAvailable`'s 503 still has no Retry-After (RR-9).
- (Done in lane edge, below: such a body is refused before it is parsed. A worker thread would not have helped, since json holds the GIL.) A chat body near the 32 MiB byte cap whose JSON holds objects with millions of keys held the event loop while it was decoded and validated.

## Package 7 (CAPS-THAT-HOLD): what changed and why

A cap must hold through anything Redis does: a FLUSHALL, a restart without persistence, an evicted key, a Redis that hangs, one that is down, and a burst. Each item below was reproduced at abdea11 first (the probes are in the lane's notes), and each fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (40 bite checks).

**The ledger is rebuilt from usage_log, and reconciled with it each night (MON-01, OP-01)**

- Reproduced: a tenant with $9 of a $10 monthly cap spent and one $1 call in flight lost its ledger to a flush. The in-flight call's settle took its whole hold back out of a spend that no longer had it (spent -$0.99), and the tenant got 10 more $1 calls.
- usage_log is the record of truth. Each tenant now has an epoch record in the ledger Redis (one hash, `budget:{<tenant_id>}:epoch`): `since`, Redis's time when the tenant was first seen, from which on that Redis has every charge of the tenant, and one field per scope it has seen since then, noted by every reservation and every settle (a key with no cap is charged by settles alone). A flush or a restart without the append-only file takes the whole record with it. A scope (tenant or key, month or day) is rebuilt before its cap is read when its period began before `since`, or when its ledger is gone although the record has seen it (the ledger alone was evicted: an idle key's ledger goes first under a `volatile-*` policy, while every reservation touches the record). Its spend becomes the larger of the ledger's and usage_log's sum for that tenant (or key) and period. A scope first seen in a period that began after `since` was seen whole, so Postgres is read only after a loss, once for a tenant this Redis has never seen, and once per capped tenant after this upgrade. A reservation or settle that records a new scope drops, at most once an hour, the fields of scopes whose ledgers have expired, so the record stays as small as the tenant's live scopes. Rebuilt scopes count in `inferroute_budget_ledger_rebuilds_total{reason="missing"}` and log a warning when the log had more.
- What no key shows is a rollback: a restore from an older snapshot, or a failover to a replica that lagged, brings keys back older, not missing. Only the nightly reconcile raises those. (The first version of this package also missed a ledger evicted alone while its tenant's epoch survived: a key with $9 of a $10 cap spent then got 10 more $1 calls. The per-scope fields above close that; `probes/skeptic/probe_ledger_lost_epoch_kept.py` in the lane's notes. A second recheck found the same hole for a key that spent with no cap: only reservations noted scopes, so once its ledger was evicted and a $10 cap set on its $9 of spend, it again got 10 more $1 calls. Settles now note their scopes too, and mark a scope seen whole exactly as a reservation does, so a cap set mid-period on an intact ledger still costs no read of the log; `probes/recheck-1/probe_sk7_01.py`, variant C.)
- A hold that expired unsettled is charged in full, as before, and now kept in the scope's `:expired` set for a day, so its late settle still swaps that charge for the true cost. A hold Redis lost with the ledger is in neither set, so its settle adds the true cost and takes nothing back: spend no longer goes negative. An eviction can take the ledger hash alone and leave its `:pending` set; a rebuild then sets `reserved` from the holds that set still has, a settle never takes `reserved` below zero, and the reconcile leaves those holds to that rebuild (NEW-R2-01, closed after wave 2: see "After wave 2: the low findings").
- When usage_log cannot be read for a rebuild, the capped call is refused (503 `limits_unavailable`), and nothing is held: neither store can say what was spent.
- Each night at `INFERROUTE_BUDGET_RECONCILE_HOUR_UTC` (3) one instance (a Redis lock per night) sums usage_log for this month and today per tenant and key, leaving out rows newer than `INFERROUTE_BUDGET_RESERVATION_TTL_S` (their holds may not have settled, and raising for them would charge them twice). A ledger below the log by more than rounding (a nano-dollar per row) is raised to it, never lowered. `inferroute_budget_ledger_drift_usd{direction="ledger_below_log"|"ledger_above_log"}` reports both, `inferroute_budget_reconcile_last_success_timestamp_seconds` says when it last ran, and a warning names the largest corrections. The ledger above the log is expected: unknown costs are charged at their bound, and rows wait in the outbox. Before comparing, the reconcile charges each scope's expired, unsettled holds as the next reservation would: a call whose settle was lost and whose row is in the log used to be raised for and then charged its bound as well ($2.50 for a $2 hold and a $0.50 row); it now counts once, at its bound, while Redis still has that scope's ledger hash. After an eviction it counts twice, its logged cost and then its bound (see "After wave 2: the low findings", "Left for later").
- Code: `app/budget/ledger.py` (scripts and `raise_to_log`), `app/budget/rebuild.py` (new: `spent_in_log`, `reconcile`, `NightlyReconcile`).

**The ledger has a Redis of its own, checked at startup (OP-01, PERF-06)**

- `INFERROUTE_LEDGER_REDIS_URL` names it; unset, it is `INFERROUTE_REDIS_URL`, with a warning at startup. It holds every counter that limits a tenant: the USD ledger, the token quotas and the rate buckets. The caches, RAG and routing configs stay on `INFERROUTE_REDIS_URL`. Each is its own client with its own pool, so a burst of cache traffic cannot take the connections a cap is checked with (at abdea11 one client served all of them).
- With budgets or quotas on, the lifespan asks the ledger Redis for `appendonly` and `maxmemory-policy`. In keys mode it refuses to start (`UnsafeLedgerRedis`) unless they are `yes` and `noeviction`, or the operator sets `INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK=true` for a managed Redis that refuses `CONFIG GET`. A Redis that cannot be asked at startup is refused too. Open mode warns and starts. The error names the settings, never the URL. `app/budget/startup.py` (new).
- docker-compose.yml runs its Redis with `--appendonly yes --maxmemory-policy noeviction`, so the development setup starts in keys mode.

**Every Redis client has short timeouts and a small breaker (RR-7)**

- Reproduced: on a Redis that accepts connections and never answers, each step waited redis-py's 5 s socket timeout, and nothing remembered it. Three rate-limit checks at rpm=1 took 15 s and let all three through; three quota reserves did the same; a budget reserve was a 503 after its own 2 s.
- `app/core/redis_store.py` (new) builds every client: connect and read timeouts (`INFERROUTE_REDIS_CONNECT_TIMEOUT_S` 0.5, `INFERROUTE_REDIS_SOCKET_TIMEOUT_S` 1.0), the waiting pool from after the merge, and a breaker per client. After `INFERROUTE_REDIS_BREAKER_FAILURES` (3) failed commands in a row (a refused connect, a timeout, a dropped connection; a handshake that times out is one failure, where it first counted twice and opened the breaker after 2 commands) every command fails at once for `INFERROUTE_REDIS_BREAKER_COOLDOWN_S` (5), then one test command goes through, and its answer closes the breaker or its failure opens it again. An error reply (NOSCRIPT, a script error) is an answer and never counts. `inferroute_redis_breaker_open{client="ledger"|"cache"|"classifier"}` is 1 while open. The breaker hooks the connection class the URL picks (TCP, TLS or Unix socket), so every command and pipeline reports to it. `app/main.py`'s `_redis_client` delegates to it.
- The same probe now, with the default settings: the three rpm=1 checks take 2.0 s in all and let 1 through; after them the breaker is open, the three quota reserves are refused and the budget reserve is a 503 at once, with `Retry-After` 5. On Redis down, everything answers at once with the same outcomes.
- A refusal carries `Retry-After`: the breaker's cooldown left, else 1 s.

**What limits do while Redis cannot be asked (SEC-G2, RR-7)**

- Reproduced: with Redis down, a key with rpm=1 and a 1-token daily quota got 3 of 3 calls through, uncounted.
- A rate limit now counts in the gateway process (`app/ratelimit/outage.py`: the same bucket arithmetic as the Lua script), so it still holds, per process. A token quota refuses with a 503 `limits_unavailable` and a `Retry-After`. A USD budget refuses as before, now with the same code and a `Retry-After`. A plan (a tenant's limits, or a key's, which win) may choose with `rate_limit_on_outage` and `quota_on_outage`, `"local"` or `"closed"`; the gateway-wide defaults are `INFERROUTE_RATE_LIMIT_ON_STORE_OUTAGE` (`local`) and `INFERROUTE_QUOTA_ON_STORE_OUTAGE` (`closed`).
- A quota counted locally starts from the last count Redis gave this process for that counter, not from zero, and what its calls used is added to Redis once it answers (how: Lane money, Round 9): every counter it used, a past day's included when the outage spans midnight. Use not yet synced is kept for the 100,000 most recent scopes per process; one that never calls again past those loses its outage use from the counters (usage_log still has it).
- Each such check counts in `inferroute_limit_checks_without_store_total{limit="rate"|"quota"|"budget", outcome="counted_locally"|"refused"}`. `inferroute_limit_checks_failed_open_total` stays, and now moves only for the read-only `QuotaEnforcer.check`, which no route calls: no rate-limit or quota check is let through uncounted any more.
- A model no provider serves is still a 404 while the quota cannot be checked: nothing can run, so the caller is told its mistake instead of being sent to retry.

**Under a burst (MON-06)**

- Not reproduced at abdea11: the waiting pool from after the merge already holds. 1,000 budget reserves at once against a cap that fits 100 got 100 held and 900 402s, and 1,000 quota reserves got 100 held. Not changed; a test now runs both bursts through the ledger's own client.

**What a caller will notice**

- 503 `budget_store_unavailable` is now 503 `limits_unavailable`, with a `Retry-After` (meshloop waits it out and retries, as it did a 503 before). The same 503 answers a token quota Redis cannot check, and a rate limit whose plan says `"closed"`. Where Redis is down or hung, a tenant with a token quota (every tenant, by default) is refused until it answers, where it was let through uncounted; a rate limit counts per gateway process, where it let everything through.
- A request no longer waits seconds on a Redis that hangs: at most a few 1 s timeouts, then answers at once.
- In keys mode the gateway will not start on a ledger Redis without `appendonly yes` and `maxmemory-policy noeviction`, or one it cannot reach.
- A plan may carry `rate_limit_on_outage` and `quota_on_outage` (`"local"` or `"closed"`); any other value is a 400 on the admin API.
- Right after a Redis loss (and on the first capped call per tenant after this upgrade), a capped tenant's first call reads usage_log once, and is a 503 if Postgres is down then.

**Settings to add (all optional, for .env.example)**

- `INFERROUTE_LEDGER_REDIS_URL` (empty: `INFERROUTE_REDIS_URL`), `INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK` (`false`).
- `INFERROUTE_REDIS_CONNECT_TIMEOUT_S` (`0.5`), `INFERROUTE_REDIS_SOCKET_TIMEOUT_S` (`1.0`), `INFERROUTE_REDIS_BREAKER_FAILURES` (`3`), `INFERROUTE_REDIS_BREAKER_COOLDOWN_S` (`5`).
- `INFERROUTE_RATE_LIMIT_ON_STORE_OUTAGE` (`local`), `INFERROUTE_QUOTA_ON_STORE_OUTAGE` (`closed`).
- `INFERROUTE_BUDGET_RECONCILE_ENABLED` (`true`), `INFERROUTE_BUDGET_RECONCILE_HOUR_UTC` (`3`).
- Tests only: the FLUSHALL test runs with `INFERROUTE_TEST_REDIS_FLUSHABLE=1`, as the restart test does.

**Tests**

- New: `tests/budget/test_ledger_rebuild.py` (FLUSH mid-month, a lost hold, one read per scope, the larger of ledger and log, many requests after a flush, usage_log down, a key's own rows, a ledger evicted alone, a key's ledger evicted before it had a cap, a cap set on an intact uncapped key without a read of the log, the epoch record's pruning (by settles alone, and by a reservation that rebuilds), a slow rebuild landing after another's, a reconcile with an expired hold), `tests/budget/test_rebuild_postgres.py` (sums on a real usage_log, the nightly reconcile and its lock, and a real FLUSHALL through the app: the capped tenant stays at its cap), `tests/budget/test_ledger_redis_check.py`, `tests/core/test_redis_store.py` (the breaker, the timeouts, a hung Redis, one failure per failed command, error replies), `tests/ratelimit/test_outage_modes.py` (with a failed sync kept for the next, an outage across midnight, the bound on unsynced use, and no `X-RateLimit-Remaining` from a local count), `tests/gateway/test_redis_outage.py` (the real app on a hung Redis: rpm holds, caps refuse, nothing waits), the 1,000-call budget and quota burst in `tests/ratelimit/test_gateway_redis_pool.py`, `test_money_and_caches_have_clients_of_their_own` in `tests/test_lifespan.py`, and the compose Redis's AOF and eviction policy in `tests/test_compose_file.py`.
- Changed on purpose: `tests/gateway/test_budget_routes.py::test_store_down_fails_closed_for_a_capped_tenant` (code `limits_unavailable`, `Retry-After`, the metric); in `tests/ratelimit/test_token_bucket.py` the two fail-open tests are now `test_rate_limit_counts_locally_on_redis_error` and `test_a_locally_counted_result_says_so`; in `tests/ratelimit/test_limits_after_redis_restart.py` the two "let through uncounted" tests now expect a local count and a refusal, each counted, and the third checks the new metric too.
- Counts: 1956 tests (abdea11 collects 1893; this package adds 63). Plain run (`INFERROUTE_TEST_REDIS_URL` at a closed port, no Postgres): 1853 passed, 102 skipped, 1 xfailed. With Redis, both Postgres servers and `INFERROUTE_TEST_REDIS_FLUSHABLE=1`: 1955 passed, 1 xfailed (without the flag, the restart test and the FLUSHALL test skip).
- `make lint` passes: ruff clean, no new mypy errors. One baseline entry no longer occurs (`app/auth/keys.py`, `Limits(**values)`, now typed and ignored with its reason): `python ci/mypy_baseline.py --write` drops it.

**Files other packages own, touched minimally**

- `app/auth/keys.py` (package 17): two optional fields on `Limits` and their check. `app/gateway/routes.py` (16 owns the embeddings route): only `_reserve_quota`, `_chat_model_served` and the chat call to it. `app/gateway/errors.py` (16): `limits_unavailable` and the budget mapping. `app/gateway/middleware.py`: the rate-limit middleware. `app/observability/metrics.py` (10): five metrics after `limit_checks_failed_open_total`. `docker-compose.yml` (12): the Redis arguments. README: the 503 row, Budgets step 4 and "While Redis is away", the Limits line and three settings rows.
- For package 17's tenant deletion: a tenant's ledger keys are all under `budget:{<tenant_id>}:`, the new `:epoch` and `:expired` keys included.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: usage_log is the record of truth for money. A lost ledger is rebuilt from it as the larger of the two, and the nightly reconcile raises a ledger below the log and only reports one above it.
- Default taken 2026-12-25, owner to confirm: the ledger Redis is `INFERROUTE_LEDGER_REDIS_URL`, defaulting to the main Redis with a startup warning. With budgets or quotas on, keys mode refuses to start unless it has `appendonly yes` and `maxmemory-policy noeviction`, or `INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK=true`. A ledger Redis that cannot be reached at startup is refused too (it cannot show it is safe). Open mode warns.
- Default taken 2026-12-25, owner to confirm: the ledger Redis also holds the token quotas and the rate buckets, every counter that limits a tenant, apart from the caches.
- Default taken 2026-12-25, owner to confirm: during a Redis outage rate limits count per process (every plan, by default), token quotas refuse with 503 `limits_unavailable` and `Retry-After`, and a plan may choose otherwise for either. USD budgets always refuse: no plan setting counts dollars locally, since each process would count a cap from zero.
- Default taken 2026-12-25, owner to confirm: `limits_unavailable` replaces `budget_store_unavailable`, one code for every limit that cannot be checked.
- Default taken 2026-12-25, owner to confirm: a capped call whose ledger must be rebuilt while Postgres is down is refused (503), not served on what Redis has.
- Default taken 2026-12-25, owner to confirm: Redis timeouts of 0.5 s to connect and 1 s to answer; a breaker of 3 failures in a row and a 5 s cooldown, per client; `Retry-After` is the cooldown left, else 1 s.
- Default taken 2026-12-25, owner to confirm: the reconcile runs at 03:00 UTC on the current month and day, leaves out the last 900 s of rows, and allows a nano-dollar of rounding per row.
- Default taken 2026-12-25, owner to confirm: a quota counted locally starts from the last count Redis gave the process and hands its calls' use back to Redis when it answers; local buckets and counters keep at most 100,000 entries per process (the least recently used go, which loosens and never tightens).
- Default taken 2026-12-25, owner to confirm: a tenant's epoch record lives 62 days past its last reservation or settle and keeps one field per scope seen, pruned at most hourly once a scope's ledger has expired; an expired hold is remembered for a day after its expiry.
- Default taken 2026-12-25, owner to confirm: a rollback of the ledger Redis (an older snapshot, a lagging replica) is not detected on the request path; the nightly reconcile raises what it lost.
- Default taken 2026-12-25, owner to confirm: a model no provider serves is a 404 even while its quota cannot be checked.
- Default taken 2026-12-25, owner to confirm: a settle marks a scope seen whole by the reservation's rule: an uncapped scope first noted by a settle in a period that began after its tenant's epoch is marked rebuilt, so a cap set on it later costs no read of usage_log.
- Default taken 2026-12-25, owner to confirm: a tenant with no cap keeps an epoch record too, created and refreshed by its settles (62 days past the last one), so a ledger evicted before a cap is set still reads as lost.

**Left for later**

- Concurrent first calls of one tenant after a loss each read usage_log (the result is the same, by the larger-of rule); a per-process single flight would make it one read.
- Rate counters are not rebuilt after a loss: they start again full. (Token quotas are rebuilt from usage_log since lane money, MONEY-N3.)
- The admin CLI has no flags for `rate_limit_on_outage` and `quota_on_outage` (package 17's file); the admin API takes them.
- The startup check runs once: a ledger Redis reconfigured later (a failover to a replica set otherwise) is not noticed until the next start.

## Package 16 (OPENAI-SURFACE): what changed and why

A stock OpenAI client could not use four parts of the surface as OpenAI documents them. `/v1/embeddings` ignored the model and `dimensions` it was sent, answered without `usage` or a cost, and turned the provider's 429 into a 502. A Claude caller could not choose where the prompt cache breaks or for how long. An overloaded Claude came back as a 502 that says nothing about waiting, a prompt too long for the model came back with no code, and the framework's own errors (an unknown path, a wrong method) came back in FastAPI's shape. OpenAI's newer request fields were accepted and dropped, even when OpenAI served the call, and `service_tier` was accepted at any value while every call was priced at the standard rate.

**`/v1/embeddings` uses what the request asks for (G3)**

- `app/gateway/embeddings.py` (new) reads the request. `model` is the one used: `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002`, or the model the gateway is configured with. Any other model is a 404 `model_not_found`, and a request without a model gets the configured one. `dimensions` is forwarded where the model can shorten its vectors (the two `-3-` models, from 1 to the model's full size). On ada-002 it is a 400 `unsupported_value`, and out of range it is a 400 `invalid_value`. `encoding_format` may be `float` or `base64`. `user` is forwarded. Any other field is a 400 `unsupported_parameter`, as on chat.
- A key's model allowlist governs the model, as on chat: a model the list does not name is a 403 `model_not_allowed`, before any call or charge. The configured model always passes, named or not, since every key embedded with it before the field was read (and RAG embeds with it for every key). Corrected in follow-up S1: as first built, a key limited to `claude-*` could embed with `text-embedding-3-large`, 6.5x the price of the configured model.
- The reply is OpenAI's: `object: "list"`, `data[].object: "embedding"`, the model, and `usage.prompt_tokens` and `total_tokens`. Like chat, it adds InferRoute's `cost_usd` and `x_routing` (`provider`, `model`, `cost_status`). The usage and the cost are the ones the call was metered at. Where the provider reported no token count, they are the gateway's estimate (`cost_status: "estimated"`).
- `app/rag/embeddings.py` turns the provider's error statuses into `ProviderError` through the OpenAI adapter's `status_error`. A 429 becomes a 429 with the provider's `Retry-After`, a 400 stays the caller's 400, and a 5xx becomes a 502. A refused connection, a timeout and a body that is not JSON are each a 502 `upstream_error`, which meshloop retries. A timeout is not the chat path's 504: that 504 says the attempt was charged at its bound, and an embedding that timed out is not charged (its hold is given back whole). An input too long for the model is a 400 `context_length_exceeded` with `param: "input"` (OpenAI sends neither the code nor the param for it). The key never reaches a message. Where embeddings are off, the 503 is OpenAI's shape with the code `embeddings_unavailable`.

**Claude cache breakpoints a client can place (G5)**

- By default the gateway puts one breakpoint after the system prompt, or after the last tool when there is no system prompt. Claude's automatic breakpoint goes on the end of the conversation, as before. Both last 5 minutes.
- `prompt_cache` (InferRoute's own request field) sets the lifetime of those breakpoints: `5m`, `1h` or `off`. `off` and the operator's `INFERROUTE_ANTHROPIC_PROMPT_CACHING=false` remove only the gateway's own breakpoints. Breakpoints the client placed itself still go out.
- `cache_control` (`{"type": "ephemeral"}`, optional `"ttl": "5m"` or `"1h"`) is accepted on a `text` part and on a tool. Claude gets it where the client put it: on a system, developer or user part, a tool result, or a tool. A breakpoint the client placed replaces the gateway's system-prompt one. When it sits on the conversation's last block, no automatic breakpoint is added: a second one there with another lifetime is a 400 from Claude.
- Claude's rules are checked before the call, each as a 400 naming the field: at most 4 breakpoints in all, 1-hour ones before 5-minute ones, and none on assistant turns or on a system message after the first turn.
- `cache_control` and `prompt_cache` never reach OpenAI or Groq. They are not part of the exact-cache key or the reasoning `question_digest`, so existing cache entries and digests stay valid.
- 1-hour cache writes are read from Claude's usage (`cache_creation.ephemeral_1h_input_tokens`) and priced at twice the input rate (`Rates.cache_write_1h`), 5-minute ones at 1.25x as before. On a model with no 1-hour price, the cost is unknown. The budget bound uses the 1-hour rate when the request may write a 1-hour entry.

**Errors a client can act on (G7)**

- When every provider tried is overloaded (Claude's 529, or a 503), or overloaded or rate-limited, the answer is a 503 `provider_overloaded` (`type: server_error`). Its `Retry-After` is the soonest wait a provider gave, else 1. It was a 502 `upstream_error`. A stream that fails this way before its first byte gets the same 503. Claude's `retry-after` header is now read on a 529 and a 503 as well as on a 429.
- A prompt longer than the model's context window is a 400 `context_length_exceeded` with `param: "messages"`. OpenAI sends that code itself. Claude's refusals ("prompt is too long", "exceed context limit") and vLLM's ("maximum context length") are matched by their text, since neither has a code for it.
- FastAPI's and Starlette's own errors are in OpenAI's shape on every endpoint (`add_framework_error_handlers` in `app/main.py`): an `HTTPException` a route raises, an unknown path (404), a wrong method (405, its `Allow` header kept), and a route parameter that fails validation (400 `invalid_value`, named).
- A bad key inside a content part is named in the error's `param` (`messages[0].content[0].foo`), where pydantic's first error named only the string branch of the union. A member of a plain union is named by its wire path, without the class name pydantic puts in the location (`tool_choice.function.name`, not `tool_choice.NamedToolChoice.function.name`; corrected in follow-up S7). Which parts are pydantic's labels is read from the request model's annotations, so only a union's own label is dropped: a key the caller sent is kept whatever it spells (`logit_bias.Message`, `logit_bias.a[b]`, an unknown top-level `TextPart`), and the answer no longer depends on which modules the process has loaded (follow-up N1; as first built, any class name of the 2,121 pydantic models loaded with the SDKs was dropped, so `logit_bias {"Message": "x"}` was named only `logit_bias`). A discriminated union's tag is dropped too: `response_format.json_schema.name`, where abdea11 said `response_format.json_schema.json_schema.name`. The walk takes both spellings of a union, `typing.Union` and `A | B` (`types.UnionType` before Python 3.14, which the models use), so 3.11 to 3.13 name the same path as 3.14; as first built only 3.14 did, and 3.11 said `messages[0].content.list[tagged-union[TextPart,ImagePart]][0].text.foo`. Tested on 3.11 and 3.14.

**OpenAI's fields when OpenAI serves the call, and `service_tier` (G8)**

- When OpenAI serves the call, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`, `prediction`, `verbosity`, `logit_bias`, `web_search_options`, `service_tier` and `modalities` are sent to it. Only the adapter for OpenAI itself sends them (`openai_fields=True` in `app/main.py`).
- Elsewhere, the fields that change the answer (`verbosity`, `logit_bias`, `web_search_options`) make that provider refuse the call: the next one is tried, or the answer is a 400 naming the field. The others do not change the answer, so they are left out and named in `x_routing.dropped_params`. On Claude, `safety_identifier` becomes `metadata.user_id`, ahead of `user`.
- `service_tier` may be `auto` or `default`, the tiers the price table prices. On Claude, `auto` stays `auto` and `default` becomes `standard_only`. Any other tier is a 400 `unsupported_value`. A reply that says it was served at another tier has `cost_status: "unknown"`. `modalities` other than `["text"]` is a 400.
- OpenAI's `system_fingerprint`, `service_tier` and `usage.completion_tokens_details` are passed on in a reply. A stream passes on `completion_tokens_details` in its usage chunk; it reads the tier the stream reports to price the call, and does not yet write `system_fingerprint` or `service_tier` on its chunks.
- `verbosity`, `logit_bias` and `web_search_options` are part of the exact-cache key and the semantic-cache partition when they are set. When they are unset, the keys are what they were.

**What a caller will notice**

- `/v1/embeddings` answers with the model it was asked for, honours `dimensions`, and returns `usage` and `cost_usd`. An unknown model is a 404, a provider 429 is a 429, and unknown fields are a 400.
- Claude requests carry the system prompt as a list block with `cache_control` (or a breakpoint on the last tool), so the system prompt is cached by default. Callers see no change in the reply except cheaper repeat calls and `cache_write_tokens` on the first call.
- An overloaded provider gives a 503 with `Retry-After` in place of a 502. meshloop and the OpenAI SDKs retry both, and now wait the time given.
- A context overflow has the code `context_length_exceeded`.
- A key with a model allowlist may embed only with the models it lists and the configured embedding model; any other is a 403 `model_not_allowed`.
- An unknown path or a wrong method answers in OpenAI's error shape, not `{"detail": ...}` alone (the `detail` is still there).
- `service_tier` values other than `auto` and `default` are a 400. Before, they were accepted and ignored.
- OpenAI replies carry `system_fingerprint`, `service_tier` and `completion_tokens_details`.

**Settings a deployer must add**

- None.

**Tests changed on purpose**

- `tests/adapters/test_anthropic_adapter.py`, `tests/adapters/test_translation.py`, `tests/gateway/test_chat_contract.py` and `tests/contract/test_meshloop_contract.py`: the system prompt Claude receives is now a list block with the default breakpoint, and the last tool carries one when there is no system prompt.
- `tests/gateway/test_chat_contract.py::test_all_providers_down_is_502...`: the providers fail with a 500, since a 503 is now an overload, answered with a 503.
- `tests/adapters/test_openai_adapter.py`: `service_tier="flex"` became `"auto"`, since flex has no price and is now refused.
- `tests/adapters/anthropic_fake.py`: the stream's `message_start` carries `cache_creation` and `service_tier`, as Claude's does (the SDK reads them from there, not from `message_delta`).
- `tests/gateway/test_embedding_metering.py` and `tests/gateway/test_route_access.py`: their fake embedders take the model, dimensions and user the route now passes.

**New tests**

- `tests/gateway/test_openai_embeddings.py` (29): the model, the 404, dimensions, fields, encodings, the reply shape read by the OpenAI SDK, usage and cost, upstream statuses (the overflow's `param: "input"`, a timeout's 502), and the key's model allowlist. They run on the real embedding service over a mock transport.
- `tests/adapters/test_anthropic_cache_breakpoints.py` (24): the default breakpoint, `prompt_cache`, client breakpoints on every place they may go, Claude's rules, nothing reaching OpenAI, cache keys unchanged, and the 1-hour count, price and budget bound.
- `tests/gateway/test_normalized_errors.py` (37): overloads, the context overflow, framework errors, named content-part keys, plain-union members named without their class, a dict's keys kept whatever they spell, a discriminated union's tag dropped, and both spellings of a union taken (one test hides `typing.Union` from the walk, so 3.14 catches a walk that knows only that spelling).
- `tests/gateway/test_caller_chosen_names.py::test_rag_upsert_refuses_metadata_nested_past_what_json_dumps_can_write_with_a_400`: 90,000 levels expect `invalid_json` where this Python's json cannot parse them (3.11 stops near 1,000 levels; 3.14 parses them). It failed on 3.11 at abdea11 too; both answers are a 400.
- `tests/gateway/test_openai_fields.py` (28): forwarding to OpenAI, refusals and drops elsewhere, `service_tier` pricing and refusal, reply fields, and cache keys.
- `tests/test_lifespan.py::test_only_openai_is_sent_openais_own_fields`.
- Each new behaviour was proved with the bite check: 60 reversions (11 of them for the follow-up fixes), each failing at least one of these tests, with every file restored byte for byte.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: one breakpoint after the system prompt (after the last tool when there is none) plus Claude's automatic one at the end, both 5 minutes, unless `prompt_cache` says `1h` or `off`. Why: the system prompt and tools are the part an agent repeats on every turn; 5 minutes costs 1.25x on the write and needs no opt-in.
- Default taken 2026-12-25, owner to confirm: the extension field is called `prompt_cache` (`5m`, `1h`, `off`), and a part's or tool's `cache_control` takes Claude's own shape. Why: OpenAI has `prompt_cache_key` and `prompt_cache_retention`, which mean other things, and `cache_control` is the name Claude clients already write. OpenAI-served calls never see either.
- Default taken 2026-12-25, owner to confirm: a breakpoint the client placed replaces the gateway's system-prompt one, and `off` (or the operator switch) removes only the gateway's own. Why: a client that places breakpoints has chosen where the cache breaks, and an extra one could take the 4-breakpoint limit.
- Default taken 2026-12-25, owner to confirm: breakpoints on assistant turns, and on system messages after the first turn, are refused with a 400. Why: the gateway rewrites those turns (thinking blocks, merged system text), so it cannot promise the mark lands where it was written.
- Default taken 2026-12-25, owner to confirm: a tool result with several marked parts gets one breakpoint on its block, the last part's. Why: Claude's tool result is one block; the last mark is the one that covers all of it.
- Default taken 2026-12-25, owner to confirm: 1-hour writes are priced at 2x the input rate on every Claude model, and the cost is unknown where a model has no 1-hour price. Why: that is Claude's published multiplier; an unpriced write must not be charged as a 5-minute one.
- Default taken 2026-12-25, owner to confirm: `service_tier` takes `auto` and `default` only; on Claude `default` is `standard_only`, and a reply served at a non-standard tier has an unknown cost. Why: the price table has standard rates only, and a tier priced at the standard rate would under-charge.
- Default taken 2026-12-25, owner to confirm: `prompt_cache_retention` is forwarded to OpenAI though the price table has no separate rate for extended retention. Why: OpenAI bills cached reads the same; that is not verified against a live bill.
- Default taken 2026-12-25, owner to confirm: an embedding request without a model gets the configured model, and `base64` vectors are encoded by the gateway (little-endian float32, as OpenAI's are). Why: the SDK always sends a model and asks for base64 by default; the provider call stays float, so metering does not change.
- Default taken 2026-12-25, owner to confirm: a key with a model allowlist may always embed with the configured embedding model, and needs any other embedding model in its list. Why: keys with chat allowlists embedded with that model before, and RAG still does for every key; a dearer model is the tenant's choice the allowlist exists to govern.
- Default taken 2026-12-25, owner to confirm: token-array inputs to `/v1/embeddings` are still a 400. Why: the gateway meters text it can count; token arrays would need their own metering.
- Default taken 2026-12-25, owner to confirm: an overload without `Retry-After` waits 1 second, a provider's 503 counts as an overload, and overloaded plus rate-limited is a 503. Why: they all mean "try again soon", a 503 is what OpenAI clients retry with a wait, and a 429 there would blame the tenant's own rate.
- Default taken 2026-12-25, owner to confirm: Claude's and vLLM's context overflows are matched by their message text. Why: neither sends a code for it; a text that changes falls back to the provider's plain 400, as before.
- Default taken 2026-12-25, owner to confirm: an error after a stream's first byte keeps its `upstream_error` code. Why: the client already has a 200 and must read the error from the stream; changing that code would change the stream outcome label the breaker and metrics read.
- Default taken 2026-12-25, owner to confirm: a route parameter FastAPI cannot read is a 400 `invalid_value`, and an `HTTPException` keeps its own status. Why: a caller's mistake is a 400 everywhere else on the gateway, and meshloop never retries a 4xx.

**Left for later**

- `system_fingerprint` and `service_tier` on a stream's chunks (the adapter reads them; the gateway's stream does not write them yet).
- The 1-hour write price in `/v1/models`.
- Token-array inputs to `/v1/embeddings`.
- OpenAI's `flex` and `priority` prices, so those tiers can be priced rather than refused.

## Package 17 (ADMIN-PLANE): what changed and why

distribution-os has to create a tenant and its keys for each workspace. At abdea11 that took the one admin token, which can also lift any tenant's caps, mint a key for any tenant and read that tenant's documents with it. Nothing recorded who changed what, keys never expired and had no scopes, there was no rotation, no read-only admin, no way to delete a tenant's data and no retention for `usage_log`. Each gap was reproduced first with a probe through the real app at abdea11: the admin token set a $1,000,000 cap and minted a key that read another tenant's RAG documents; `expires_at` and `scopes` were 400 `unsupported_parameter`; `/v1/admin/audit`, `/v1/admin/provisioning-tokens` and `.../rotate` were 404; `DELETE /v1/admin/tenants/x` was 405 and the documents were still served; no code deleted an old `usage_log` row. Each fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (36 bite checks, and 13 more for the follow-up fixes below, every one biting).

**A provisioning token for distribution-os (SEC-G9)**

- A provisioning token (`irp_` plus 43 characters, 256 random bits; only its SHA-256 is stored, like a key) is issued by the admin with `POST /v1/admin/provisioning-tokens` `{"name", "tenant_prefix", "scopes", "expires_at"?}`. Its scopes are `tenants:create`, `keys:create`, `keys:revoke` and `read`, and each applies only to tenants whose names start with `tenant_prefix` (such as `dos-`). Video Studio's tenants are out of reach of distribution-os's token, so a leak of distribution-os's environment exposes its own workspaces only.
- It can never set a tenant's caps (`PUT /v1/admin/tenants/{t}` is the admin's), delete a tenant, issue another token or read the audit log. It is not a tenant, so it makes no model call and reads no documents or usage itself. A key it issues may carry its own limits, since a key's limits are checked on top of its tenant's plan and can only lower what the key may spend.
- `POST /v1/admin/tenants` `{"tenant"}` creates a tenant on the gateway's default limits (409 `tenant_exists` if it exists, so a provisioning token cannot reset a plan by creating the tenant again).
- A key outside the token's prefix is a 404 `key_not_found` to revoke or rotate, as if it did not exist, and listings show only the token's own tenants. A tenant name outside the prefix is a 403 `other_tenant`.
- Two layers make sure of it. The auth middleware lets a provisioning token reach `/v1/admin/*` only, and the read-only admin only `GET`s of the admin API and the reads it shares with the admin (`Principal.may_reach`): whatever a route forgets to check, neither token reaches a tenant's surfaces (403 `insufficient_scope`). Then each admin route checks its permission and the tenant (`_permit` in `app/gateway/admin.py`). `require_tenant` also refuses every operator token (403 `admin_not_a_tenant`).
- The old admin token keeps working for everything. It is now the break-glass token in the README.

**The model allowlist on `/v1/embeddings` (SEC-G9)**

- A key's `allowed_models` held on chat only: reproduced, a key allowed `claude-*` got a 403 on a `gpt-5` chat and a 200 (and a charge) on `/v1/embeddings`. Now `/v1/embeddings` checks the embedding model it will call against the allowlist (403 `model_not_allowed`), with the same check as chat. One line in `create_embeddings`; package 16 rewrites that route, so the lead keeps the check on the model it resolves (`asked.model` there).

**A read-only admin (SEC-G9)**

- `INFERROUTE_ADMIN_READONLY_TOKEN` reads what the admin reads: every admin `GET` (keys, tenants, provisioning tokens, the audit log), every tenant's `/v1/usage`, `/v1/feedback/stats` and routing configs, and `/v1/experiments/stats` and `/swaps`. It changes nothing and makes no model call. Startup refuses one under 32 characters, one equal to the admin token (the admin token is checked first, so it would be read-write), or one set without `INFERROUTE_ADMIN_TOKEN`.
- Without `INFERROUTE_ADMIN_TOKEN` every admin surface is off for every token: the read-only admin and any provisioning token get a 403 `admin_disabled` on `/v1/admin/*`, as on `/v1/experiments/*`. Before this follow-up the read-only token still read every `/v1/admin/*` route while `/v1/experiments/stats` answered `admin_disabled` and startup logged that the admin surfaces refuse every request.

**Key expiry, scopes and rotation (SEC-G9)**

- A key can carry `expires_at` (ISO-8601 with a zone, in the future) and `scopes` (`chat`, `embeddings`, `rag`, `mcp`; a key without scopes may do all of them, as every existing key does). Expiry is checked on every request against the wall clock, not when the lookup was cached, so a key stops on the second. A route outside a key's scopes is a 403 `insufficient_scope`, and a chat with a `namespace` needs `rag` as well, since its retrieval reads the tenant's documents.
- `POST /v1/admin/keys/{key_id}/rotate` issues a replacement with the old key's tenant, name, limits, models and scopes, and sets the old key to expire after `INFERROUTE_KEY_ROTATION_GRACE_S` (24 h), or sooner if it was already due to. `{"grace_s": N}` may shorten it (0 ends the old key at once, for a leaked key) but not lengthen it. A revoked or expired key is a 409 `key_not_active`. The replacement and the old key's new expiry are one write (one Postgres transaction, under the row's lock, so a revoke that lands first leaves nothing to rotate). The CLI has `keys rotate`, and `keys create` takes `--expires-at` and `--scopes`.

**An audit log written with each change (SEC-G9)**

- Every change the registry makes (a key issued, rotated or revoked, a tenant created, its plan set or the tenant deleted, a provisioning token issued or revoked) is stored with an audit entry: when, who (`admin`, `provisioner:<token_id>`, `cli`, or `local` for code with direct store access), the action, the tenant, the key or token id, the request id (the response's `X-Request-Id`) and the details (limits, scopes, counts deleted). Never a key, a token or a hash.
- With the Postgres key store the entry is a row in the new `audit_log` table, inserted in the same transaction as the change. A test on a real Postgres renames the table and checks that issue, revoke, set limits and delete then fail with nothing changed. With the JSON key store the entry goes into the same file, in the same atomic replace. `GET /v1/admin/audit?tenant=&limit=` reads it, newest first (admin and read-only admin; `limit` 1-1000).

**Deleting a tenant (SEC-G11)**

- `DELETE /v1/admin/tenants/{tenant}` (admin only) removes the tenant's keys (and forgets their cached lookups on this instance), its plan, its RAG documents (Postgres and this process's memory), routing configs (Postgres, Redis cache and memory), feedback (Postgres and memory) and cached replies (exact and semantic cache, the RAG query cache). It answers with what it removed. Its `usage_log` rows stay as the billing record, and so do its budget and quota counters, which end with their day and month.
- With the Postgres key store, the keys, plan, rows and audit entry go in one transaction. With the JSON key store the rows go first, in a transaction of their own, then the key file. So Postgres out of reach is a 503 `tenant_data_unavailable` with nothing deleted, never keys gone and documents left. The Redis purge (SCAN, never KEYS) runs last. If it fails the answer is a 503 `cache_purge_failed` and the keys are already gone; the DELETE is idempotent, so sending it again finishes. Each component forgets its own data (`forget_tenant` on the vector store, feedback store, config registry, RAG service and cache pipeline), so the deletion does not depend on how package 7 wires the Redis clients.
- A deleted tenant's name is retired: `POST /v1/admin/tenants`, `POST /v1/admin/keys` and `PUT /v1/admin/tenants/{t}` under it are a 409 `tenant_deleted`, for the admin and provisioning tokens alike, and the CLI refuses it too. The reason: a tenant's id is derived from its name, and its `usage_log` rows (with their `metadata`) and its spend counters outlive it. Reproduced before this: after a DELETE, a provisioning token re-created `dos-x` and issued a key, and that key's `/v1/usage` showed the deleted tenant's month (1,200 tokens, $0.004 spent this month and today), and its usage rows for 400 days. The name is kept in a new `deleted_tenants` table (a `deleted_tenants` list in the JSON key file), written in the deletion's own transaction. With Postgres, a change under a tenant name and the deletion of that name take one transaction lock (`pg_advisory_xact_lock(7349004, hashtext(name))`) before they look, so a key issued while its tenant is being deleted is either deleted with it or refused, never left behind; a test on a real Postgres holds a deletion open and checks this. `DELETE` on a retired name still works.
- Only a name that left something behind is retired: a key, a plan, a document, routing config or feedback row, or a `usage_log` row (a billing record holds a name even after its keys are gone). Before this, a `DELETE` on a name that never held anything (a typo, or a DELETE sent before distribution-os created the workspace's tenant) answered 200 with `keys` 0 and `plan` false and blocked the name for ever, for the admin too, with nothing to undo it (reproduced). That DELETE is still a 200, and audited, but leaves the name free. The reply and the audit entry say which with a new field, `retired`. With the Postgres key store the check runs in the deletion's transaction, under the name's lock; with the JSON key store the rows and the usage check run first, in Postgres's own transaction, and the key file decides under its lock.
- Another instance that has the tenant's key cached keeps serving it for up to `key_cache_ttl_s` (30 s): a RAG upsert, a routing-config write or feedback it takes meanwhile is stored after the deletion (reproduced with two authenticators). And a write it admitted just before its lookup expired may still be running then: an upsert whose embedding call was slow stored its document after a repeat sent at 30 s (reproduced). The reply carries `repeat_after_s`, and a second DELETE after it removes what they wrote. That promise needs every such write to end by a known time.
- The first fix took that time as a sum of per-operation timeouts (the embedding client's pool + connect + write + read, 45 s, and Postgres's 30 s command timeout, in a 90 s `IN_FLIGHT_WRITE_S`), and a recheck broke it three ways, each reproduced: httpx's read timeout is per read, so the real embedding client against a loopback server sending a byte every 2 s returned after 52 s; the auth middleware checks the key on the headers and nothing bounded the body after that (uvicorn has no body timeout), so an upsert authenticated from another instance's cached key, its body sent after both DELETEs, answered 200 and left its document behind the repeat; and a batch runs one to three statements per document, each with its own 30 s, after a wait for a pooled connection that asyncpg does not bound at all. The test that summed the timeouts passed throughout.
- Now each write a key lets in runs under one deadline, `INFERROUTE_TENANT_WRITE_DEADLINE_S` (90 s), counted from just before its key is checked (`app/gateway/write_deadline.py`; the auth middleware records the moment): reading the body, the embedding call and the store write together, with `asyncio.timeout_at` on that one absolute time. Covered: `POST /v1/rag/upsert`, `POST /v1/feedback` and `POST /v1/routing/configs` (the admin's; it writes a tenant's rows too). Past the deadline the request is cancelled where it waits: a body still arriving is a 408 `request_timeout` (`Retry-After: 1`; the client did not send it in time), an embedding call or store write still running a 504 `write_deadline_exceeded` (`Retry-After: 5`); meshloop retries both. Each store write is one transaction, so a cancelled one never sends its COMMIT and Postgres rolls it back. Feedback and routing configs were single autocommit statements, which a cancelled client cannot take back, so they now run in a transaction too, and feedback goes into memory only after Postgres. A write waits at most `POOL_ACQUIRE_TIMEOUT_S` (5 s, `app/core/database.py`) for a pooled connection, and then takes its Postgres-unavailable path; the deadline bounds it in any case. `repeat_after_s` is `key_cache_ttl_s` + the deadline + `COMMIT_MARGIN_S` (5 s), 125 s by default.
- What is guaranteed, and why: a cached lookup is served only until its entry expires, and the entry's age counts from before the store read that filled it (`Authenticator._lookup`), so no instance lets a deleted key in later than `key_cache_ttl_s` after the deletion; a write it lets in sends no COMMIT later than the deadline after its key check. So by `key_cache_ttl_s` + the deadline every such write has committed or been rolled back, and the repeated DELETE finds what committed. Tests with tenths of a second for each time (`tests/gateway/test_write_deadline.py`, and the repeat test in `test_tenant_deletion.py`) drive the three broken cases, plus an embedding call that never returns, and expect each to have ended, storing nothing, when the repeat is due; they fail with the deadline taken out.
- What still escapes, honestly: a COMMIT sent in the deadline's last instant is applied when Postgres applies it, which `COMMIT_MARGIN_S` covers for milliseconds, not for a Postgres that stalls on the commit itself; such a request may also answer 504 though it stored (an upsert retried replaces by id; feedback retried is counted twice). A reply that a chat or a RAG query caches in Redis after the deletion is not a write under the deadline: no key can read it (the name is retired) and it expires with its cache's TTL. Other instances' in-memory copies stay until they restart (see "Left for later"). An embedding call the deadline cuts off gives its budget hold back and leaves no usage row, as when a client disconnects, though the provider may still bill it. Nobody can read any of these leftovers meanwhile, since no key can be issued under the retired name.

**`usage_log` retention (SEC-G11, OP-11's retention half)**

- A background task deletes `usage_log` rows older than `INFERROUTE_USAGE_RETENTION_DAYS` (400) every hour, a deleted tenant's rows included (`app/gateway/usage_retention.py`). It holds a session advisory lock, so one instance purges at a time, and it deletes 10,000 rows per statement, oldest first, by `idx_usage_log_created_at`, so no statement holds many row locks for long. A failure is logged and tried again an hour later. 0 keeps every row. It starts with the gateway, whether or not Postgres answered at startup, and stops at shutdown.
- Startup refuses a window from 1 to 61 days (`MIN_USAGE_RETENTION_DAYS` is 62 in `app/core/config.py`). Reproduced on a real Postgres: with 7 days, three $10 rows from this month became one, and month-to-date spend in `usage_log` fell from $30 to $10. Package 7's ledger rebuild and nightly reconcile sum this month's rows to know a monthly cap's spend, so after a Redis loss a tenant could have spent past its cap. 62 days keeps this month and all of last month (its start is at most 61 days back), which a closed month's invoice needs.

**Found while there: admin request bodies that were a 500**

- Reproduced on a copy of abdea11: `POST /v1/admin/keys` with a key name holding a lone surrogate stored the key and then failed to encode its reply, a 500, so a client's retry made a second key. A body with an integer past Python's 4,300-digit limit was a 500. A NUL in the name was accepted by the JSON store, and the Postgres store would refuse it as a 503. Now the admin API's body parse catches the same errors `_json_body` does (a 400 `invalid_json`), and a key or token name holding a control character or a lone surrogate is a 400 `invalid_value`, before anything is stored.
- The first version of that fix covered the name only. A lone surrogate in `allowed_models` still stored the key and then answered a 500, and from then on `GET /v1/admin/keys` and `GET /v1/admin/audit` were a 500 for the admin and the read-only admin (a provisioning token with `keys:create` alone could do this); one in `scopes` or in a field name was a 500 too. Now the admin body parse refuses a NUL or a lone surrogate anywhere in the body, values and field names at any depth, with a 400 `invalid_value` before any route reads it, and `check_model_patterns` refuses control characters and lone surrogates for the CLI as well. This closes the admin half of "Not changed, for the owner" in "After the merge". The MCP invoke route still reads its body with `request.json()`.

**Not done: stored tenant ids (RO-3-rest, SEC-G13)**

Skipped for time. Tenant ids are still derived from `INFERROUTE_TENANT_ID_SECRET`, so the rule stays "never rotate the tenant secret". What is left, against this tree:

1. A `tenant_id` on `KeyRecord` and on `TenantPolicy`, kept by both stores (JSON fields; `ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(128)` and the same on `tenant_limits`, both instant). The policy needs it too now, since `POST /v1/admin/tenants` creates a tenant before it has a key.
2. `KeyRegistry.issue`, `rotate` and `create_tenant` give a tenant's records its existing id (from its policy or any of its keys, revoked ones included), or the id derived under the current secret for a new tenant.
3. The authenticator puts the stored id on the Principal (`_principal_for_key`), and derives one only for a record without it.
4. The name lookups made async registry lookups: `admin_named_tenant_id` and `readable_tenant_id` (`app/gateway/access.py`, behind `/v1/usage`, `/v1/feedback/stats` and the routing-config routes in `routes.py`), `_policy_view` and the issue and rotate responses in `app/gateway/admin.py`, `delete_tenant` in `app/gateway/tenant_deletion.py` (it must delete by the stored id), and the CLI's output.
5. A backfill that stores today's derived id on every existing record and policy before the first rotation, plus a way to set the new secret only after it (a startup check that refuses to derive for a record that has none once a backfill marker is set).
6. Tests for each, the Postgres store's against a real server: rotate the secret, and a capped tenant's month-to-date spend, its usage, documents and routing configs are still its own.

Open mode cannot be fixed this way: its tenant is the HMAC of the bearer string, and no record holds an id. About 8 hours.

**What a caller will notice**

- meshloop and every existing key: nothing. Keys without scopes or an expiry behave as before.
- A key with scopes gets a 403 `insufficient_scope` on a route outside them (a chat with a `namespace` needs `rag` too). An expired key gets a 401 `invalid_api_key`, "This API key has expired". After a rotation the old key works for 24 hours and then gets that 401.
- The admin API's issue, rotate and token responses add `expires_at` and `scopes` to a key record. `POST /v1/admin/keys` takes `expires_at` and `scopes`. A `scopes` naming an unknown scope is now a 400 `invalid_value` (it was `unsupported_parameter`, as any unknown field still is).
- New routes: `POST /v1/admin/tenants`, `DELETE /v1/admin/tenants/{tenant}`, `POST /v1/admin/keys/{key_id}/rotate`, `/v1/admin/provisioning-tokens` (issue, list, revoke) and `GET /v1/admin/audit`.
- `usage_log` rows older than 400 days are deleted, so `/v1/usage` cannot show more than 400 days back.
- An admin body that was a 500 (a lone surrogate or control character in a name, an integer past 4,300 digits) is a 400, and so is a NUL or a lone surrogate in any field or field name of an admin body.
- A key with an `allowed_models` that does not list the gateway's embedding model gets a 403 `model_not_allowed` on `/v1/embeddings`. A key without an allowlist is unaffected.
- A deleted tenant's name cannot be used again: creating it, issuing a key under it or setting its plan is a 409 `tenant_deleted`. A name that never held anything is not retired by a DELETE. The DELETE reply has two new fields, `retired` and `repeat_after_s` (125 s by default).
- A RAG upsert, feedback or routing-config write that has not finished within 90 s of its key check (`INFERROUTE_TENANT_WRITE_DEADLINE_S`) is a 408 `request_timeout` while its body is still arriving, a 504 `write_deadline_exceeded` after that, each with `Retry-After`, and is rolled back. Before, it had no bound at all. A feedback or routing-config write is now one transaction, and waits at most 5 s for a pooled connection (then, as with Postgres away, feedback is kept in memory only and a routing config is a 500).
- A deployment with `INFERROUTE_ADMIN_READONLY_TOKEN` and no `INFERROUTE_ADMIN_TOKEN` no longer starts; `INFERROUTE_USAGE_RETENTION_DAYS` from 1 to 61 no longer starts either.

**Settings a deployer must add (the lead copies them into `.env.example`)**

- Optional: `INFERROUTE_TENANT_WRITE_DEADLINE_S` (90; above 0): the most a write a key lets in may take, from its key check; `repeat_after_s` grows with it.
- Optional: `INFERROUTE_ADMIN_READONLY_TOKEN` (empty: no read-only admin; at least 32 characters, not the admin token, and only with `INFERROUTE_ADMIN_TOKEN` set), `INFERROUTE_KEY_ROTATION_GRACE_S` (86400), `INFERROUTE_USAGE_RETENTION_DAYS` (400; 0 keeps every row; otherwise at least 62).
- distribution-os: ask the operator for a provisioning token (`POST /v1/admin/provisioning-tokens` with the admin token, `tenant_prefix` `dos-`, the four scopes) and hold that instead of `INFERROUTE_ADMIN_TOKEN`.
- Schema, added at startup (each instant): `api_keys.expires_at TIMESTAMPTZ` and `api_keys.scopes TEXT[]`, and the new tables `provisioning_tokens`, `audit_log` (with `idx_audit_log_tenant`) and `deleted_tenants`. A JSON key file gains `provisioning_tokens`, `audit` and `deleted_tenants` lists; an older gateway reads the file and ignores them (and would not refuse a retired name).
- Upgrade every instance before relying on expiry or scopes: an instance of the previous release reads the same records and ignores both, and it does not know provisioning tokens or the read-only admin.

**Tests changed on purpose**

- `tests/gateway/test_route_access.py`: the walk has two more callers (the read-only admin token and a provisioning token for `initech*`), every new route has a rule, and a rule says whether each new caller is let in. Its fixture gives the walk a fake Postgres for the DELETE. `InMemoryConfigs` gained `forget_tenant`.
- `tests/gateway/test_admin_api.py`: `scopes` is no longer the example of an unknown field (`duration` is); an unknown scope, an empty list, a past or zone-less `expires_at` are 400 `invalid_value`. `DownStore.add_key` takes the audit entry.
- `tests/auth/test_postgres_store.py`: the fake connection opens transactions, and the SQL checks expect the key's new columns and the audit insert. `tests/auth/test_json_store.py`: `add_key` takes an audit entry.
- `tests/core/test_schema.py`: the count of guarded statements includes the two key columns and the audit log's index.
- `tests/auth/test_setup.py` and `tests/auth/test_cli.py`: their settings stand-ins have `admin_readonly_token` and `key_rotation_grace_s`.
- `tests/gateway/app_harness.py`: `READONLY_ADMIN_TOKEN`.
- `tests/gateway/test_tenant_deletion.py`: the first test checked that a key issued afresh under the deleted name saw none of the old data. Issuing one is now a 409 `tenant_deleted`, so it checks this process's RAG documents and feedback directly instead. The cached-key test expects `repeat_after_s` to be `key_cache_ttl_s` plus the write deadline plus `COMMIT_MARGIN_S`, 125 s (it was the TTL alone). The test that summed the embedding client's and Postgres's timeouts gave false confidence (R2-1) and is replaced by one that admits an upsert from another instance's cache just before the entry expires, with an embedding call that never returns, and checks that it has ended (504) and stored nothing when the repeat is due. The repeated-DELETE test's second DELETE finds nothing and checks the name stays retired. Its fake Postgres can report empty tables and no usage rows.
- `tests/auth/test_postgres_store.py`: the fake connection answers the `deleted_tenants` lookup, and the SQL checks for issue and set-limits expect the tenant's lock and that lookup before the insert.
- `tests/rag/test_store.py`: the fake pool's `acquire` takes the timeout the store now passes.
- New: `tests/gateway/test_write_deadline.py`, `tests/gateway/test_admin_plane.py`, `tests/gateway/test_tenant_deletion.py`, `tests/gateway/test_usage_retention.py`, six Postgres tests in `tests/auth/test_postgres_store_server.py`, and the new cases in `test_admin_api.py`, `test_setup.py` and `test_cli.py`.

**Defaults taken**

- Default taken 2026-12-25, owner to confirm: provisioning tokens are stored hashed, with the scopes `tenants:create`, `keys:create`, `keys:revoke` and `read`, and they never read tenant data or change caps. The old admin token keeps working and is the break-glass token in the docs.
- Default taken 2026-12-25, owner to confirm: each provisioning token is limited to the tenants whose names start with its `tenant_prefix` (required, non-empty). Without that bound, `keys:create` would let it mint a key for any tenant and read that tenant's documents with it, which is the hole SEC-G9's challenge names. distribution-os uses `dos-`.
- Default taken 2026-12-25, owner to confirm: a provisioning token may set a key's own limits, since they only lower what that key may spend; the tenant's plan stays the admin's.
- Default taken 2026-12-25, owner to confirm: the audit log is a Postgres table written in the same transaction as each admin change. The plan's default also said that without Postgres, admin writes are refused in keys mode. Taken literally, that refuses every key on a default install (`key_store` `json` is the default) and in the CLI's bootstrap, so the JSON key store instead writes its audit entries into the same file in the same atomic replace. Either way no change is kept without its entry, and a change whose entry cannot be written is refused (503). If the owner wants the literal rule, it is one check in `require_operator`: refuse writes when `auth_mode` is keys and `key_store` is not postgres.
- Default taken 2026-12-25, owner to confirm: after a rotation the old key works for 24 hours (`INFERROUTE_KEY_ROTATION_GRACE_S`). A caller may shorten it per rotation, not lengthen it. The replacement keeps no expiry unless the rotation gives one.
- Default taken 2026-12-25, owner to confirm: deleting a tenant removes its keys, plan, documents, caches, routing configs and feedback at once. Its usage_log rows are kept 400 days (`INFERROUTE_USAGE_RETENTION_DAYS`), counted from each row's own date (the usual rule for a billing record), then purged. The same window applies to every tenant's rows, which also gives OP-11 its retention.
- Default taken 2026-12-25, owner to confirm: the deleted tenant's budget and quota counters are left to expire with their day and month, and the audit log is kept (it records the deletion).
- Default taken 2026-12-25, owner to confirm: deleting a tenant needs Postgres reachable, even with the JSON key store: "deleted" must mean the documents are gone.
- Default taken 2026-12-25, owner to confirm: key scopes are `chat`, `embeddings`, `rag` and `mcp`. Feedback, usage, models and routing-config reads need no scope. A chat with a `namespace` needs `rag` too.
- Default taken 2026-12-25, owner to confirm: the read-only admin is a setting (`INFERROUTE_ADMIN_READONLY_TOKEN`), not a stored token, and reads every tenant's usage, feedback and routing configs. It cannot read `/metrics`, `/v1/health`'s details, the API docs or MCP replica endpoints, which stay with the admin and metrics tokens.
- Default taken 2026-12-25, owner to confirm: an unknown well-formed `irp_` token counts as a failed authentication for the per-address throttle, like a wrong admin token; only `ir_` keys are exempt.
- Default taken 2026-12-25, owner to confirm: a deleted tenant's name is never reused (409 `tenant_deleted`, for the admin too), until stored tenant ids give each new tenant a fresh id. The alternative, a new tenant inheriting the old one's usage history and spend, is a leak between two customers. 409 matches `tenant_exists`; it is an admin API answer, not one meshloop sees.
- Default taken 2026-12-25, owner to confirm: other instances' cached keys after a deletion are handled by a repeated DELETE after `repeat_after_s`, not by the gateway itself; the retired name keeps those leftovers unreadable meanwhile. `repeat_after_s` is `key_cache_ttl_s` plus the write deadline plus 5 s; a chat's or RAG query's cached reply written later is left to expire.
- Default taken 2026-12-25, owner to confirm: the bound behind `repeat_after_s` is made real rather than reworded. Every write a key lets in (RAG upsert, feedback, routing-config create) runs under one deadline from its key check, body included: `INFERROUTE_TENANT_WRITE_DEADLINE_S`, 90 s, enough for an upsert of a full batch on a slow provider. Past it a body still arriving is a 408 `request_timeout` (`Retry-After: 1`), anything else a 504 `write_deadline_exceeded` (`Retry-After: 5`), and the write rolls back. `COMMIT_MARGIN_S` is 5 s, and a pooled-connection wait is at most 5 s (`POOL_ACQUIRE_TIMEOUT_S`). The alternative, a cross-instance invalidation (Redis pub/sub) or a gateway-side second pass, would remove the need to repeat at all; it is left for later.
- Default taken 2026-12-25, owner to confirm: a retirement is permanent. There is no API or CLI to lift it, even after the name's `usage_log` rows are purged by retention; a name that never held anything (no key, plan, row or usage row) is not retired at all. An audited, admin-only un-retire for a name whose usage rows are gone is left for later.
- Default taken 2026-12-25, owner to confirm: the model allowlist applies to `/v1/embeddings`, where the call spends on an embedding model, and not to RAG query, upsert or a chat's retrieval, where the gateway picks the embedding model and the `rag` scope governs the route. Applying it there would refuse RAG to every existing key whose allowlist names chat models only.
- Default taken 2026-12-25, owner to confirm: `INFERROUTE_USAGE_RETENTION_DAYS` is 0 or at least 62, refused at startup otherwise, rather than silently keeping rows longer than asked.
- Default taken 2026-12-25, owner to confirm: without `INFERROUTE_ADMIN_TOKEN` the read-only admin and provisioning tokens are off too (403 `admin_disabled`), and a read-only token without an admin token is refused at startup.
- Default taken 2026-12-25, owner to confirm: stored tenant ids (RO-3-rest) are not built in this package; "never rotate the tenant secret" stands, and what is left is listed above.

**Left for later**

- A deletion clears this instance's memory only. Other instances keep the tenant's cached key lookups for up to `key_cache_ttl_s` (30 s), and its in-memory RAG documents (which also feed BM25) and feedback until they restart. What they write for the tenant meanwhile (RAG upserts, routing configs, feedback), and a write they admitted just before, waits for the repeated DELETE (`repeat_after_s`); a gateway-side second pass, or a cross-instance invalidation (Redis pub/sub), would make that automatic. A request already in flight when the tenant is deleted can still write a usage row (kept, as billing); its feedback or documents are bounded by the write deadline and go with the repeat. A rotation with `grace_s` 0 likewise reaches other instances within 30 s.
- Block and unblock for keys is not built (revoke is final; a rotation with `grace_s` 0 ends a leaked key at once). The model allowlist is not applied to the RAG routes' embedding (see the default below).
- The CLI has no provisioning-token, tenant-create or tenant-delete command (deletion needs the running gateway's memory and caches); use the admin API.
- The JSON key file's audit list grows without bound. The JSON store is for one host and development; production uses Postgres.
- An un-retire for a name whose usage rows retention has purged (see the defaults).
- `ci/mypy-baseline.txt` has one entry that no longer occurs (`app/gateway/admin.py`, `Argument 1 to "issue"`: the tenant is now checked before the call). It was left in the file to spare the lead a conflict; `python ci/mypy_baseline.py --write` drops it.
- Backups and a restore drill (OP-11's other half) are not in this package.
- Default taken 2026-12-25, owner to confirm (at the merge with package 16): on `/v1/embeddings` the key's model allowlist governs every model but the configured one, which always passes, as package 16 has it; a key that must not embed at all is issued without the `embeddings` scope. As first built here, the allowlist also refused the configured model.

## After wave 2: the low findings

Six low findings the wave-2 reviews left open, and the mypy baseline. Each was reproduced at 720cead first (a test or a probe), and each code fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (5 bite checks).

- NEW-R2-01 (`app/budget/ledger.py`): an LRU eviction can take a ledger hash and leave its `:pending` set. A live hold's settle then found the hold still pending and gave it back out of a fresh hash, so `reserved` went to -$5, and neither the rebuild nor the reconcile (which only raise `spent`) put it back: a $10 cap with $4 spent and a $5 hold settled at $5 then gave 6 more $1 calls, $15 against $10 (the wave-2 probe's variant H on the private Redis prints `granted 6`; now `granted 1`). A rebuild now also sets `reserved` to the sum of the holds its `:pending` set still has, so those holds keep taking room until they settle, and a settle never takes `reserved` below zero (a hold given back from a fresh hash went with the hash). Normally `reserved` equals that sum already, so the rebuild changes nothing for an intact ledger. `RAISE_TO_LOG_SCRIPT` now takes each scope's pending key after its ledger key; `raise_to_log`'s callers are unchanged. Found in review (SK-AM-1): the nightly reconcile could reach the evicted ledger first. If the hold had expired by then, its `charge_expired` moved it out of `:pending` into the fresh hash (`reserved` -$5, `spent` $5), and the next rebuild set `spent` to max($5, the log's $4) and `reserved` to the now empty `:pending`: the $5 presumed charge was lost for good (no usage_log row will come for a crashed call), and 5 more $1 calls fitted where 1 should. `CHARGE_EXPIRED_SCRIPT` now leaves alone a ledger with no `rebuilt` mark: every reservation marks its scope first and an uncapped scope holds nothing, so holds under an unmarked ledger mean its hash was evicted. They stay in `:pending` for the next reservation's rebuild, which counts them in `reserved` and then charges the expired ones; the reconcile still raises that ledger's `spent` to the log, and reports it as raised. Until that next reservation, `/v1/usage` shows the raised spend without the lost hash's holds (never a negative `reserved`). Tests: `tests/budget/test_ledger_rebuild.py::test_a_ledger_evicted_under_a_live_hold_does_not_open_the_cap_when_the_hold_settles`, `::test_a_rebuild_counts_the_holds_still_pending_as_reserved` and `::test_the_reconcile_leaves_an_evicted_ledgers_expired_holds_to_the_rebuild`, each on fakeredis and the real Redis, deleting only the hash.
- R2-N1 (`app/observability/access_log.py`): the 429 when every provider is rate-limited was an ERROR in Langfuse but an INFO access line, so a log alert on WARNING missed a provider rate-limit outage. The module had `PROVIDER_CAUSES` (Langfuse's) and `_PROVIDER_CAUSES` (the access line's), with the same comment and different members. The access line's set is now `_WARNING_CAUSES = PROVIDER_CAUSES | {"unusable_reply", "internal"}`, so every provider cause is a WARNING on both. Test: `tests/gateway/test_see_failures.py::test_every_provider_rate_limited_is_a_warning_access_line_as_it_is_an_error_in_langfuse`.
- R2-N2: Package 10's text, and `tests/observability/test_langfuse_backend.py`, said the gateway's own rate-limit 429 was a WARNING observation. The limiter refuses outside `tracing_middleware`, so that 429 has no span and no observation (the wave-2 probe: two calls at 1 request a minute end one span, the 200's). The text now says so, and the test, `test_a_tenant_s_spent_quota_stays_a_warning_observation_though_its_status_is_a_429`, records a `quota_exceeded` 429, which does reach the backend.
- R2-N3 (`app/gateway/routes.py`, `_record_trace`): a stream that broke off after its 200 was an ERROR span with `error.type` and no `inferroute.error.cause`, because the middleware names a cause only for a status of 400 or more. `_record_trace` now sets the access line's cause too (`provider_error` for a provider's 429 mid-stream). Test: `test_a_stream_that_breaks_off_names_the_access_line_s_cause_on_its_span` checks that the span, the Langfuse span and the access line agree.
- Docs: P5-R2-1 (Package 5's intro now says 40 specs and six gaps found in review, and its first breaker bullet points to the rule that replaced it), NEW-R2-02 (Package 7's two missing defaults, and its epoch TTL, which lives 62 days past the last reservation or settle, in CHANGES and in `_EPOCH_TTL_S`'s comment).
- `ci/mypy-baseline.txt`: the two entries that no longer occur are dropped with `--write` (`app/auth/keys.py`, `Argument 1 to "Limits"`; `app/gateway/admin.py`, `Argument 1 to "issue"`), and nothing was added: 133 entries remain.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: a provider's rate limit is a provider-side failure, so its access line is a WARNING, as its Langfuse observation is an ERROR.
- Default taken 2026-12-26, owner to confirm: a rebuilt scope's `reserved` is set from the holds still pending, never left negative; a settle that would take it below zero leaves it at zero.
- Default taken 2026-12-26, owner to confirm: after an eviction, the holds still in `:pending` are counted at their bound even when their call's row is already in the log, so a call whose settle was lost counts twice (refusing early, by at most the hold's bound) rather than a crashed holder's call going uncharged (see "Left for later").

**Left for later**

- The same eviction under a hold that had already expired: the hold was charged in full as spent and kept in `:expired`; with the hash gone, the rebuild sets `spent` from usage_log, which has no row for the call yet, and the late settle then takes the $5 presumed charge back out of that. A probe ($4 spent, a $5 hold expired, the hash evicted, the late settle at $5) leaves `spent` at $4 where $9 was spent, until the nightly reconcile raises it to the log. Adding the `:expired` holds to the log's sum at a rebuild would close it, but would charge a call twice when its settle was lost and its row was written. Both cases need eviction, which keys mode's `noeviction` check prevents.
- The other side of that trade (RC1-AM-01): after an eviction, a call whose usage_log row was written but whose settle was lost and whose hold expired counts twice, its logged cost and then its bound. The rebuild raises `spent` to the log, which has the row, and the hold it finds still in `:pending` is counted in `reserved` and then charged at its bound. A probe ($10 cap, $4 spent, a $5 hold, the call's $5 row written, its settle lost, the hash evicted, the hold expired) counts $14 against a true $9 and refuses the next $1 call with $1 of cap left. That holds on the request path since NEW-R2-01 (at 720cead the request path counted this call once, but let a crashed holder's call, which has no row, go uncharged) and on the nightly reconcile's path since SK-AM-1, which leaves an evicted ledger's holds in `:pending` for that rebuild (before it, the reconcile counted this call once). It only ever refuses early, by at most the hold's bound, and only for the month or day the hash was evicted in. Closing it would need the rebuild to tell the holds that have a logged row from those that do not; it reads only the log's sums.

## Package 14 (HEALTH-ALERTS-RUNBOOK): what changed and why

An operator could not tell when something was wrong, and had nothing to say what to do. Each item was reproduced at 720cead first, with a probe through the real app (Postgres and Redis at a closed port): `/v1/health` answered 200 `{"status": "ok"}` with Postgres unreachable; `/v1/health/live` and `/v1/health/ready` were 404; `/metrics` had no outbox depth, no dependency gauge and nothing for a budget settle that failed; `prometheus.yml` had no `rule_files`, Grafana had no data source or dashboard, and there was no backup, restore drill or runbook. Each new behaviour has a test that fails with it taken out and passes once the file is put back byte for byte (24 bite checks, every one biting).

**Live and ready (OP-03, RR-10)**

- `GET /v1/health/live`: 200 `{"status": "ok"}` while the process answers, 503 `shutting_down` once the production entrypoint has had SIGTERM. It asks no dependency.
- `GET /v1/health/ready`: 503 `not_ready` while a check fails, `starting` before the lifespan has run, `shutting_down` after SIGTERM; else 200 `ok`. The checks (`app/gateway/readiness.py`, built in the lifespan): `postgres` (`SELECT 1`, below) always; `redis` (`PING` to the ledger Redis) when a budget, quota or rate limit is on; `key_store` in keys mode (the Postgres store: a lookup of a hash no key can have in `api_keys`, asked as the `postgres` check is, so a missing table is down; the JSON store: the same lookup in its file). They run at once, each cut off after `INFERROUTE_READY_CHECK_TIMEOUT_S` (2 s). Anyone gets the status; the admin token (or open mode's local callers) also gets `checks`, each `ok` or `down: <error type>` (the type only: an error's text can name a host).
- `GET /v1/health` answers as ready (status and code), and keeps the operator's details, now with `checks`, also while not ready.
- The route is public, so one verdict is reused for 1 s and callers that arrive while one is being worked out wait for it: 50 concurrent ready checks cost one probe (tested). A flood of anonymous ready checks cannot take the pool the usage rows are written through.
- A busy pool is not a Postgres that is down (found by the package's review, reproduced with every pooled connection running `pg_sleep(3)` on the test Postgres: `down: TimeoutError` while the server answered a connection of its own at once). Slow queries on a healthy server (`GET /v1/usage` over a long range, the nightly reconcile, a RAG search) can hold the whole pool, and a check that queued behind them took every instance under the same load out of the load balancer together. The Postgres checks (`PostgresCheck`) wait for a pooled connection for half the timeout, and when none is free ask on a connection of their own, opened and closed for the probe: one more connection per instance, for a moment, while the pool is full.
- The pool is opened outside the check's timeout (also found by the review: with a 1.5 s connect and a 1 s timeout every probe cut the connect off, each cut started the 30 s reconnect backoff, and the pool never opened, since an unready instance gets no request that would open it). The connect runs as a task of its own; a probe that times out stops waiting for it, and the next probe finds the pool open.
- Each check sets `inferroute_dependency_up{dependency}`, and a check that goes down is logged once ("Not ready: postgres is down (...)"), and once when it is back, not at every probe.
- To add a check, add one `ReadyCheck` line in `standard_checks()` (`app/gateway/readiness.py`). Package 13's "the schema is not behind" check goes there; the comment marks the place.
- The image's `HEALTHCHECK` (`python -m app.serve --health`) now asks `/v1/health/live`, as package 12's last default said it should. A Postgres outage makes every instance unready at once, and an orchestrator that restarts unhealthy containers would have restarted them all.

**Signals the alerts needed (OBS-08, MON-09)**

- `inferroute_usage_outbox_pending_bytes`: the bytes of usage rows waiting in the outbox and in claims a replay left unfinished, measured on disk at each scrape (a few stat calls; `UsageOutbox.pending_bytes()`). The outbox's counters start at zero in each process while the file outlives it, so after a restart nothing said how much of the bill still waited on local disk. Registered once in `app/main.py`, read through `routes._outbox` so it follows the outbox the routes write to.
- `inferroute_budget_settle_failures_total`: a settle Redis could not take was only logged (`app/budget/hold.py`). A reserve that fails was already counted (`inferroute_limit_checks_without_store_total{limit="budget"}`).
- `inferroute_dependency_up{dependency}`, above.
- `inferroute_budget_reconcile_last_success_timestamp_seconds` is now the cluster's (`app/budget/rebuild.py`). One instance a night takes the reconcile's Redis lock; the gauge each process kept for itself said 0 on every other instance and on every process started since, so an alert on it fired for ever on a healthy cluster of two (reproduced: 0.0 after a run that lost the lock). The instance that reconciles records the time in the ledger Redis (`budget:reconcile:last_success`), and every instance exports what it reads there: at start, and each night it does not take the lock. Before any reconcile has finished, the first instance to start writes the time it began waiting (SET NX), so a reconcile that never succeeds is still reported a day later. Where the reconcile is off, the gauge stays 0.
- `inferroute_limit_checks_failed_open_total` (rate, quota) and `inferroute_limit_checks_without_store_total` (each limit and outcome the code counts) are exported at 0 from the start (`app/observability/metrics.py`): a labelled series is otherwise made by its first increment, and one first scraped at 4 has an `increase()` of 0.

**Alert rules, their tests, and a dashboard (OBS-08, MON-09)**

- `ops/prometheus/alerts.yml`, 14 rules: InferRouteDown, InferRouteNotReady, KeyStoreUnavailable, ProviderErrorRatioHigh, CircuitBreakerOpen, UsageRowsDropped, UsageOutboxNotDraining, CostUnknown, SpendPerHourHigh, LimitChecksFailingOpen, BudgetStoreErrors, LedgerRedisBreakerOpen, BudgetLedgerDrift, BudgetReconcileStale. Each has `severity` (`page` or `ticket`), a summary, a description and a `runbook` naming its section of OPERATIONS.md.
- `ops/prometheus/alerts.test.yml`: promtool unit tests, a case where each alert fires and cases where it must not (a provider with too few attempts, an outbox that drains, the other Redis client, the other drift direction). They pass with promtool 3.5.0.
- The alerts on any rise of a counter (KeyStoreUnavailable, UsageRowsDropped, CostUnknown, LimitChecksFailingOpen, BudgetStoreErrors) also count a series that did not exist a window ago at its whole value, where a scrape of its instance succeeded a window ago: `(x unless x offset W) + 0 and on (instance, job) (python_info offset W) or increase(x[W])`. `increase()` alone needs two samples of a series, so the first unknown-price call for a tenant and model, or a Redis blip's first fail-open checks on a new series, never fired (reproduced with promtool: a series `_ _ _ _ 4x40` gave no LimitChecksFailingOpen). The `python_info` guard keeps old totals from paging after Prometheus was away or the scrape failed, when every series looks new. Still unseen: counts a restarted process made before its first scrape when no scrape of its instance succeeded in the window before; its next rise is seen.
- BudgetReconcileStale takes the newest last success over the cluster (`max by (job)`), and stays quiet where every instance exports 0 (the reconcile is off). promtool cases: a healthy cluster of two where one instance never took the lock, the reconcile off, and a cluster where nothing finished for 27 hours.
- `tests/observability/test_alert_rules.py` reads the gateway's own registry and checks that every metric a rule or a panel names is exported, every label it matches or groups by is on that metric, and every label value it matches is a string in `app/` (a renamed outcome would silence an alert). It also checks the runbook links, that each alert has a promtool case, the dashboard's data source, OPERATIONS.md's own links, and runs `promtool check rules`, `promtool test rules`, and promtool's parser over every panel query, when promtool is on PATH or `INFERROUTE_TEST_PROMTOOL` names it.
- `ops/grafana/dashboards/inferroute.json`: availability (responses by status, dependencies, p95 latency), providers (error ratio, open breakers, breaker state), the bill (rows dropped, outbox depth, spooled and replayed, spend per hour, top tenants, unknown-price calls), limits (fail-open, budget store errors, Redis breakers, ledger drift). `ops/grafana/provisioning/` provisions it and its data source.
- `ops/alertmanager/alertmanager.yml`: pages to an `on-call` receiver, tickets to `tickets`, both webhooks to `alert-receiver.invalid` until the owner fills in a real integration; InferRouteDown holds back the rest of that instance's alerts. `amtool check-config` passes (alertmanager 0.28.1).
- `prometheus.yml` loads `/etc/prometheus/rules/*.yml` and sends alerts to `alertmanager:9093`. `docker-compose.yml` mounts the rules into Prometheus, adds an `alertmanager` service (`prom/alertmanager:v0.28.1`, on 127.0.0.1:9093) and mounts Grafana's provisioning and dashboards. `docker compose config -q` passes.
- CI: `ci/install_promtool.sh` fetches Prometheus 3.5.0 and checks its SHA-256. The lint job runs `make check-alerts` (new: `promtool check rules` and `promtool test rules`). The test job installs promtool too and sets `INFERROUTE_TEST_PROMTOOL`, and prints `pg_dump --version`: under `make test-ci` a test that skips fails. `make ci` runs check-alerts after lint.

**Backups, retention and a restore drill (OP-11)**

- `ops/backup/pg_backup.sh`: a `pg_dump --format=custom` of `BACKUP_DSN` into `BACKUP_DIR`, written under a temporary name and renamed only once `pg_restore --file=/dev/null` has read all of it, every table's data included, then dumps older than `BACKUP_KEEP_DAYS` (30) removed. Nothing else in the folder is touched. A dump cut short or unreadable leaves nothing behind. The check was `pg_restore --list`, which reads only the table of contents at the front (found by the review: a real 4.4 MB dump cut to half passed it); the test now cuts a real dump in its data with the real tools.
- `ops/backup/restore_drill.py`: builds a database as the gateway does, fills it through the gateway's code (three tenants with plans and keys through the key registry, usage rows with the gateway's own INSERT, a pgvector document), dumps it, writes more usage rows to the source, restores the dump into a second database and compares: every table's row count, each tenant's usage totals with the `/v1/usage` query, the rollback's carry of the later rows (below; afterwards both databases hold the same rows and totals), the migration on the copy, a key issued before the backup, and a new usage row after the restored and carried ones (the id sequence stands past them). It drops both databases whatever happens. The password goes to pg_dump and pg_restore in `PGPASSWORD`, never on their command line, and the report names databases, never a DSN.
- `ops/backup/carry_usage_rows.py`, the rollback's step 2: carries the usage rows written since the backup from the database being replaced into the restored one, without their `id`, `ON CONFLICT (row_id) DO NOTHING`, in one transaction, after setting an id sequence that stands behind the largest id to that id (it did so last at first; see "After wave 3: the low findings"). OPERATIONS.md said to `COPY (SELECT * ...)` the rows in, which carries their ids while the restored sequence stays where the backup left it: the gateway's next inserts collide on `usage_log_pkey`, are taken as rows Postgres refuses, and are dropped (found by the review: 4 of 4 next rows dropped). Run after the copy-everything step, the carry still sets the sequence right (tested).
- The carry is run twice: once before any gateway points at the restored database, and again once every gateway does. The gateways move one at a time, and the ones not yet moved went on writing to the database being replaced after the first carry; no step brought those rows over, so they stayed there unbilled (found by the second review: 3 of 3 rows written during the switch missing from the restored database). The second run skips every row already carried, and it no longer sets the id sequence to `max(id)` whatever it stood at (it took the greater of `max(id)` and the sequence's own last value, which still left a race under concurrent inserts, closed in "After wave 3: the low findings"): a gateway insert in flight holds an id `max(id)` cannot see, and setting the sequence to `max(id)` handed that id out again, so the gateway's next row was refused on `usage_log_pkey` and dropped (reproduced deterministically with a re-run that had nothing left to carry). Its report's `next_id` is now read from the sequence.
- Run on the test Postgres (16.14) with pg_dump 16.2: every check held, with 500 rows (46 KB dump, 0.08 s dump, 0.16 s restore) and 2,000 rows (118 KB, 0.08 s, 0.22 s). Both databases were gone afterwards.
- Retention: package 17's purge already keeps `usage_log` rows 400 days (`INFERROUTE_USAGE_RETENTION_DAYS`); nothing changed, OPERATIONS.md documents it.

**OPERATIONS.md (OP-13)**

- New: what runs and what each part holds; deploy and sizing (the image, settings, the outbox volume, the startup refusals, the stop grace period, probe settings, pool sizing per instance); health; upgrade and rollback (why additive migrations make both possible, the order, the RAG re-key exception); backups, PITR, retention, the restore steps and the drill; a failure-mode table (Postgres: behind a load balancer on readiness, an outage stops all traffic, and only direct callers keep chat with rows in the outbox; the ledger Redis, the cache Redis, the key store, one provider, every provider, a full outbox disk, rejected rows, SIGKILL, the scrape, the reconcile, unpriced models, spend); a section per alert with what it means and what to do; rotation of tenant keys, provisioning tokens, the admin, read-only and metrics tokens and provider keys as package 17 built them, and why the tenant secret is never rotated.
- README: the health routes, the HEALTHCHECK, the Grafana and Alertmanager paragraph, the public paths and the project tree now say what is true. Its test counts are left alone.

**What a caller will notice**

- `/v1/health` is a 503 `{"status": "not_ready"}` while Postgres, the ledger Redis (when a limit is on) or the key store (keys mode) fails its check. It was a 200 `ok`. A load balancer health-checking `/v1/health` now takes such an instance out of rotation, which is the point; a monitor that pinged it for "the process is up" should move to `/v1/health/live`.
- `/v1/health` before the lifespan has run is a 503 `starting` (it was a 200 `starting`). Under uvicorn no request is served before then, so only a test sees it.
- `/v1/health/live` and `/v1/health/ready` are new, and public like `/v1/health`.
- The operator's `/v1/health` details gain `checks`.
- Nothing else: no request path changed, and meshloop never calls the health routes.

**Settings to add**

- Optional: `INFERROUTE_READY_CHECK_TIMEOUT_S` (2.0, above 0): each readiness probe counts as down past it. A load balancer's probe timeout must be longer.
- The backup job's own environment, not the gateway's (deliberately without the `INFERROUTE_` prefix, so package 13's check of unknown `INFERROUTE_` settings never sees them): `BACKUP_DSN`, `BACKUP_DIR`, `BACKUP_KEEP_DAYS` (30), `PG_BIN` (optional), and `PGPASSWORD` or a `.pgpass` file. The drill: `DRILL_SERVER_DSN`, `PG_BIN`.
- Tests only: `INFERROUTE_TEST_PROMTOOL` (promtool's path when it is not on PATH), `INFERROUTE_TEST_PG_BIN` (pg_dump's folder when it is not on PATH).

**Tests**

- Changed on purpose: `tests/gateway/test_routes.py::test_health_endpoint` asserts `/v1/health/live` 200 and `/v1/health` 503 `not_ready` (Postgres is at a closed port there). `tests/test_entrypoint.py`: the gateway is waited for and checked on `/v1/health/live`, the image's probe URL is `/v1/health/live`, the stand-in healthy server answers that path, and `test_health_answers_503_once_shutdown_has_begun` checks all three routes. `tests/gateway/test_route_access.py` has rules for the two new routes (anyone). `tests/gateway/app_harness.py` resets `app.state.readiness` per test, so a lifespan run by an earlier test cannot leave its checks behind.
- New: `tests/gateway/test_health_ready.py` (25), `tests/observability/test_operator_signals.py` (11), `tests/observability/test_alert_rules.py` (117 with promtool: each rule and panel query checked three ways), `tests/ops/test_backups.py` (10; the drill, the backup and the carry need the test Postgres, and the first two pg_dump).
- Changed on purpose after the review: the drill's check `a_new_usage_row_goes_in_after_the_restored_ones` is now `a_new_usage_row_goes_in_after_the_restored_and_carried_ones`, beside a new `rows_written_after_the_backup_are_carried_once`; `test_a_dump_pg_restore_cannot_read_is_never_kept_as_a_backup` (stand-in tools) is replaced by `test_a_dump_cut_short_in_its_data_is_never_kept_as_a_backup` (the real tools on a real dump cut in its data); the promtool case for a stale reconcile uses a cluster of two that read the same last success, since an instance exporting 0 now means the reconcile is off.
- Changed on purpose after the second review: `test_the_carry_moves_the_id_sequence_past_ids_someone_already_copied` no longer expects the next id to be 9: the rows the carry offers and skips take sequence values, and the sequence is no longer moved back to `max(id)`, so it asserts that the next insert takes the report's `next_id`, past every copied id. New: `test_a_second_carry_after_the_switch_brings_the_rows_written_meanwhile` and `test_the_carry_never_moves_the_id_sequence_back_under_a_gateway_insert_in_flight`.
- Bite checks: 24, every one biting. Readiness: the Postgres probe, the 503 on ready and on /v1/health, the reuse, the timeout, the key-store check, the shutdown flag, the public paths, the image's probe path. Alerts: a metric name, a label value, a label name, the provider error ratio's minimum traffic (promtool), a runbook heading, a dashboard metric. Signals: the gauge's registration, claims counted, the settle counter. Backups: the drill dumping without usage_log's rows, the drill's password handling, the backup's retention, its partial-file cleanup, its pg_restore check, its retention check. After the review, 16 more, every one biting: the busy-pool fallback, the shielded connect, the Postgres key-store query; the new-series term, the scrape guard, the cluster's max and the off guard (promtool); the limit counters at 0; the reconcile's Redis read at start and on a lost lock, its record of a success, its clock start; the backup's full read; the carry without `id`, its sequence reset, its `ON CONFLICT`. After the second review, 2 more, both biting: the sequence moved forward only (without it, the in-flight insert's id is handed out again: `usage_log_pkey`), and the re-run reading every row since `--since` (a carry that starts at the restored database's newest row misses the rows written during the switch).
- Measured: the plain run (Redis at a closed port, no Postgres, no promtool or pg_dump) gives 2558 passed, 129 skipped, 1 xfailed (720cead: 2383, 116, 1). With Redis, both Postgres servers, promtool 3.5.0 and pg_dump 16.2: 2685 passed, 2 skipped (the two that need a Redis the suite may flush), 1 xfailed (720cead: 2497, 2, 1). `make lint` passes (ruff clean, mypy with no new errors; the two stale baseline entries it reports, in `app/auth/keys.py` and `app/gateway/admin.py`, were stale at 720cead and are the AM lane's).

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: `/v1/health/live` (process up) and `/v1/health/ready` (dependencies and shutdown); the old `/v1/health` keeps working and answers as ready.
- Default taken 2026-12-26, owner to confirm: readiness counts the ledger Redis as a dependency whenever a limit is on, so a Redis outage makes every instance unready together (and the load balancer has nowhere to send traffic), where before uncapped tenants were still served. The alternative, one line, is to drop the `redis` check and rely on LedgerRedisBreakerOpen; OPERATIONS.md says how.
- Default taken 2026-12-26, owner to confirm: Postgres counts always, since `usage_log` is the bill of record and rows would otherwise pile up on one instance's disk.
- Default taken 2026-12-26, owner to confirm: a busy pool counts as ready when Postgres answers the readiness check on a connection of its own (one more connection per instance, for a moment, while the pool is full); readiness is not a load signal.
- Default taken 2026-12-26, owner to confirm: liveness answers 503 during the drain, as LiteLLM's does, so the image's HEALTHCHECK still fails once shutdown has begun.
- Default taken 2026-12-26, owner to confirm: alert rules in Prometheus format, with an Alertmanager receiver left as a placeholder the owner fills; a Grafana dashboard as JSON.
- Default taken 2026-12-26, owner to confirm: thresholds: a provider's error ratio above 10% for 10 minutes with at least 20 attempts in 5; spend above $50 in an hour; ledger drift above $1; the reconcile older than 26 hours; a breaker open 2 minutes; the outbox non-empty 10 minutes; any dropped row, fail-open check, budget store error or unknown-price call. `page` for lost money or no service, `ticket` for the rest; pages repeat hourly, tickets every 12 hours.
- Default taken 2026-12-26, owner to confirm: a nightly `pg_dump` kept 30 days, plus WAL archiving for point-in-time restore where the host offers it; `usage_log` rows kept 400 days (package 17's default).
- Default taken 2026-12-26, owner to confirm: a starting size of 1 vCPU and 1 GiB per instance, at least two instances.
- Default taken 2026-12-26, owner to confirm: before any reconcile has finished, the reconcile gauge (`inferroute_budget_reconcile_last_success_timestamp_seconds`) reports when the first instance began waiting (SET NX of `budget:reconcile:last_success` in the ledger Redis), so BudgetReconcileStale fires 26 hours after the start of a cluster whose reconcile never succeeds, and not at once on a new one.
- Default taken 2026-12-26, owner to confirm: a rollback by restore keeps the gateways serving while they move to the restored database, and the carry runs twice (before the switch and after it). Stopping the gateways for the switch and carrying once is the alternative where a short outage is acceptable; OPERATIONS.md gives both.

**Left for later**

- The ledger Redis check still waits for a pooled connection (up to `INFERROUTE_REDIS_POOL_TIMEOUT_S`, cut at the 2 s timeout). Each Redis command is bounded by the 1 s socket timeout, so a held connection frees within a second unless Redis itself is slow, which is what the check is for; it was left as it is.
- `inferroute_dependency_up` is current only where something probes readiness; the alerts that matter for money do not depend on it (they read request-path counters).
- The image, the compose stack's Alertmanager and the provisioned Grafana have not been started here (no `docker run` or `compose up` in this lane): `docker compose config -q`, `promtool` and `amtool` checked the files. The lead should bring the stack up once and see the dashboard fill.
- CI's test job assumes the runner's `pg_dump` is at least the service's Postgres 16; the step that prints its version shows it on the first run.

## Package 18 (TENANT-EDGES): what changed and why

This package closes the places where one tenant could reach another tenant, the operator's tools or the providers' internals through the gateway's edges: MCP tools, retrieved RAG text, made-up keys, the identity sent to providers, loosely checked JSON bodies, provider error text, and Claude's shared prompt cache. Each gap was reproduced first at 720cead, with a probe through the real app or adapter. MCP was on by default; after one failure a replica answered "No healthy replicas" for good; a tenant whose plan granted no tool got a 200 calling one; the tool server's `_meta` was empty; and a field next to `payload` was accepted. A RAG document holding `Question:` put two such markers in the prompt. 2,000 made-up keys from one address gave 2,000 401s and 2,001 key-store lookups, and pushed a real key out of the lookup cache. Providers were sent the caller's own `user`, or no tenant identity at all. `top_k: "abc"` was a 500, unknown fields on admin and tenant bodies were ignored with a 200, and a 1,000,000-character `user` was accepted. A provider's own error text reached the caller on 400, 401 (as 502), 404, 500 (as 502) and 503. Two tenants' Claude prompts (tools and system) were the same bytes, so one tenant's `cached_tokens` told it what another had sent. Each fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (51 bite checks, and 18 more for the follow-up fixes, every one biting).

**MCP tools: off by default, granted per tenant, told who called, recovering (SEC-G5)**

- `INFERROUTE_MCP_ENABLED` is now `false` by default. With MCP off, every MCP route answers 404 `mcp_disabled`. It used to answer 503, which meshloop would retry.
- With MCP on, a tenant lists and calls only the tools its plan grants. The plan's limits gain `mcp_tools`, a list of names or globs set with `PUT /v1/admin/tenants/{t}`. A plan without one gets `INFERROUTE_MCP_DEFAULT_TOOLS` (comma-separated globs, empty by default, so a tenant has no tool until one is granted). A key's own `mcp_tools` can only narrow its plan's grant, so a provisioning token, which may set a key's limits, can never grant a tool. An empty list grants nothing. A tool that is not granted is a 404 `tool_not_found`, the same answer as for a tool that does not exist, so a tenant cannot probe what the operator has registered. `GET /v1/mcp/tools` lists only granted tools and their replicas. The invoke route keeps needing the key's `mcp` scope.
- The grant is stored next to the plan's and the key's `limits`, not inside them: an `mcp_tools` entry beside `limits` in the key file, and an `mcp_tools TEXT[]` column on `tenant_limits` and on `api_keys` in Postgres (NULL = not set; both added at start, like every other column). The admin API still takes and shows it inside `limits`. 720cead and earlier refuse a stored limit they do not know: with the grant inside `limits`, one plan's grant made a 720cead instance read the whole key file as malformed (every key of every tenant a 503) and made that tenant's keys 500s on Postgres. Beside `limits` they ignore it, so a fleet part-way through the upgrade, or a rollback, keeps serving (probes: `p1_rollback_*.py`, `fix1/pg_rollback.py`; tests: `tests/auth/test_grant_storage.py`).
- Rolling out: an instance on 720cead or earlier has MCP on by default and knows no grants, so it serves every tool to every tenant. Set `INFERROUTE_MCP_ENABLED=false` on old instances, or turn MCP on only once every instance runs this version. While old instances remain, one that rewrites a plan in the key file drops that plan's grant (the tenant then has no tool: closed, not open), and one that rotates a key, in the key file or on Postgres, gives the new key no narrowing of its own: it gets its plan's whole grant, and keeps it after the whole fleet is upgraded (checked by hand, no test: this version writes a key narrowed to one tool to the key file, 720cead rotates it, and this version reads the replacement back with `mcp_tools` None). Rotate no key on an old instance while a key is narrowed; if one was rotated, set the new key's `mcp_tools` again once every instance runs this version.
- The tool server learns who called. Each `tools/call` carries `_meta: {"inferroute/tenant": "<upstream id>"}`, which is the tenant's hashed upstream ID (see below), never its name or key. A tool server reads it from the request's `params.meta`.
- A failed replica recovers. Before, one failure marked a replica unhealthy, and with no health checker running, every later call answered "No healthy replicas". Now every replica is tried in order, healthy ones first, and the circuit breaker (threshold and cooldown) decides when a failing one is skipped. A success marks the replica healthy again.
- The invoke body is `{"payload": {...}}` with no other field (400 `unsupported_parameter`; a `payload` that is not an object is 400 `invalid_value`), or else the tool's arguments themselves, as before. The replica register body is checked strictly too (see SEC-G15).

**Retrieved RAG text fenced as data (SEC-G8)**

- A chat with a `namespace` used to put the retrieved text between `Context:` and `Question:`, so a document could close the context and write its own question. Now the retrieved documents go in a `<documents>` block, one `<document index="N" id="...">` for each, after a preamble that says the documents are data to draw on and not instructions. The user's message follows `The user's message:`. A `<document` or `</documents` tag inside a document is escaped (`&lt;`), and the id is HTML-escaped, so no document can close the block. `INFERROUTE_RAG_MAX_CONTEXT_BYTES` is spent in rank order as before (`app/rag/fencing.py`).
- Fencing lowers the risk and does not remove it: a model may still follow text it was told is data.

**Floods of made-up keys throttled (SEC-G10)**

- `ir_` keys carry 256 random bits, so guessing one is hopeless and was never throttled. But each made-up key cost a key-store lookup (a Postgres query) and took a slot in the lookup cache. Now each address may make `INFERROUTE_UNKNOWN_KEY_LIMIT` (300) store lookups per `INFERROUTE_AUTH_FAILURE_WINDOW_S` for keys this instance does not know to exist. Past that limit, such a key gets a 429 `too_many_unknown_keys` with `Retry-After`, before any lookup. Unknown keys are cached apart from real ones (1,000 entries), so a flood can no longer push a real key out of the lookup cache.
- What counts is a lookup the store was asked, not an attempt. It is counted before the lookup is awaited, so 500 made-up keys sent at once with a limit of 5 cost 5 lookups (it was 500), and given back when the key exists. A key answered from the unknown-key cache costs no lookup and is neither counted nor refused: a deleted tenant's key retried by its agents counts once per `INFERROUTE_KEY_CACHE_TTL_S`, not once per try, and stays a 401. A lookup the store failed (503) still counts. Concurrent calls of one key the cache does not hold share one store lookup and one reservation: after a restart, 12 calls of one real key at once with a limit of 5 were five 200s and seven 429s (400 at once with the default limit: 100 429s, with a `Retry-After` of up to 60 s), and now they are twelve 200s and one lookup (`tests/auth/test_unknown_key_flood.py::test_a_burst_of_one_real_key_after_a_restart_is_one_lookup_and_never_a_429`). This also ends the duplicate store lookups such a burst made before this package. A lookup under way when `forget()` runs is not shared with later calls, and its answer is not cached, so a revocation applies to every call after it.
- A key the store has shown to exist is never held back. That knowledge is kept apart from the lookup cache (10,000 hashes), so `forget()`, which every plan change runs, no longer sends other tenants' keys behind a neighbour's count: distribution-os sends every workspace's traffic from one backend address. A restarted instance knows no key yet, so a real key's first call from an address that is over the limit waits out the window; with the defaults that takes 300 distinct unknown keys in a minute from that address (about 150 if each is retried all minute, since each counts again when its 30 s cache entry ends). Distinct real keys looked up at the same moment also hold a reservation each until their lookups return: more than 300 distinct uncached keys from one address within one store round trip (a few milliseconds) get 429s, with a `Retry-After` up to the window's end, though the reservations come back at once. Raise `INFERROUTE_UNKNOWN_KEY_LIMIT` above the number of workspaces one backend address reconnects at once.
- The counter is per process, like the existing failed-auth throttle. The metric `auth_failures_total` gains the reason `unknown_keys_throttled`.

**A hashed tenant id sent upstream (SEC-G12, SEC-G11)**

- Every call to a provider now names the tenant by its upstream ID: `u_` plus 32 hex characters, an HMAC of the tenant id under its own label (`upstream_id_for` in `app/gateway/tenancy.py`). Claude gets it as `metadata.user_id` and OpenAI as `user`, on chat, on `/v1/embeddings` and on the RAG upsert's embedding call. The key is `INFERROUTE_UPSTREAM_ID_SECRET`. When that is empty, the key is derived from `INFERROUTE_TENANT_ID_SECRET` under a separate label, so the upstream ID can never be matched against the tenant ids in usage rows. A provider's abuse report then names one tenant, and nothing outside the gateway can turn the ID back into a name or key.
- The caller's own `user` and `safety_identifier` are still accepted, as OpenAI's API accepts them, but they are no longer sent on. A caller's `user` could be anything, including another tenant's name, and it used to reach the provider as if the provider should trust it. The caller's `user` still keys its A/B assignment, as before.

**Strict models on every JSON endpoint (SEC-G15)**

- `POST /v1/rag/query`, `POST /v1/experiments/promote` `POST /v1/mcp/servers/register` and `POST /v1/mcp/tools/{tool}/register` now parse into strict models (`app/gateway/bodies.py`): no unknown field, no type coercion. `top_k` must be 1 to 100, and a replica endpoint is at most 2,048 characters, with no whitespace or control characters. `POST /v1/feedback`, `POST /v1/rag/upsert` (top level and each document, reported as `documents[i].field`) refuse unknown fields with 400 `unsupported_parameter`. A feedback `trace_id` holding a control character (a newline, say) is 400 `invalid_value`. `POST /v1/routing/configs` is left to package 20, which checks its body in `config_from_body` (`app/routing/config_registry.py`).
- On chat, `user` and `safety_identifier` are at most 256 characters. Chat and embeddings otherwise keep accepting OpenAI's own fields, as before.

**Provider error text kept from tenants (SEC-G18)**

- A provider's own error message can name internal hosts, org or project ids, and keys the gateway does not know to redact (a vLLM server's, a proxy's). Now a caller reads a fixed text chosen by the provider's status, such as "the provider refused the request as invalid. Its own message is kept in the gateway's log under this response's X-Request-Id". A context overflow reads "the prompt is longer than the model's context window". The status, `type`, `code`, `param` and `provider` stay as they were, so a client acts on the same fields. The provider's text goes into a warning log line, redacted, under the request's id (since 2026-12-28 only its known words do, unless the tenant opted in: lane watch, RUN-R2). The gateway's own messages (for example, a model not configured) are unchanged. `ProviderError.provider_text` marks which messages came from a provider.
- Redaction now covers every setting whose name ends in `_key`, `_token` or `_secret` (8 characters or more), not only the three provider keys. The semantic cache's embedding key and the gateway's own tokens and secrets were missed before.

**Claude's prompt cache as a side channel (X-PROMPTCACHE-SIDECHANNEL)**

- Claude caches a prompt prefix (tools, then system, then messages) per workspace, and every tenant shares the gateway's workspace. So a reply's `cached_tokens` tells tenant B whether anyone sent the same prefix in the last few minutes. With a short, guessable prefix (a common system prompt with a name or a number in it), B can test guesses about A's prompts. The README describes this.
- `INFERROUTE_ANTHROPIC_CACHE_PER_TENANT` (default `false`) keeps each tenant's cache apart. Each call to Claude starts its system prompt with a block naming the tenant's upstream ID ("Prompt-cache scope u_...; not part of the instructions."), so no two tenants share a cached prefix. Claude reads tools before the system prompt, so a breakpoint the client put on a tool, which would cache the tools alone and shared, moves to that block: the same tools are still cached, now under the scope (one mark, 1 h if any moved mark was 1 h). The field names (`metadata.user_id`, `cache_control` with `type` and `ttl` on a text block) were checked against the installed `anthropic` SDK. The cost: tenants stop sharing the saving on a common prefix, and each first call per tenant writes the cache again.

**What a caller will notice**

- MCP is off unless the operator turns it on. With MCP off, every MCP route is a 404 `mcp_disabled` (it was a 503). With it on, a tenant sees and calls only its granted tools; anything else is a 404 `tool_not_found`.
- A provider no longer sees a chat's `user` or `safety_identifier`. It sees the tenant's `u_...` ID, as `user` (OpenAI) or `metadata.user_id` (Claude).
- A RAG chat's prompt reads differently: a `<documents>` block after a preamble, then "The user's message:", in place of "Context:" and "Question:".
- An address whose unknown keys cost more than 300 store lookups in a window gets 429 `too_many_unknown_keys`, with `Retry-After`, for keys this instance does not know to exist. A repeated unknown key stays a 401.
- Unknown fields on feedback, RAG query and upsert, promote and MCP bodies are a 400 `unsupported_parameter`. Wrong types there are a 400, no longer a 500 or a silent coercion. `top_k` outside 1 to 100 is a 400. A `user` over 256 characters is a 400.
- A provider's error reaches the caller as a fixed text, with the same status, code and param.

**Settings to add (the lead copies them into .env.example)**

- `INFERROUTE_MCP_ENABLED=false`: turn MCP on per deployment.
- `INFERROUTE_MCP_DEFAULT_TOOLS=`: comma-separated globs granted to a plan that names no `mcp_tools`. Empty means none; `*` means every registered tool.
- `INFERROUTE_UPSTREAM_ID_SECRET=`: a long random value. Empty derives the key from `INFERROUTE_TENANT_ID_SECRET`. Changing it gives every tenant a new upstream ID, and nothing the gateway counts depends on it.
- `INFERROUTE_UNKNOWN_KEY_LIMIT=300`: unknown `ir_` keys per address per `INFERROUTE_AUTH_FAILURE_WINDOW_S`.
- `INFERROUTE_ANTHROPIC_CACHE_PER_TENANT=false`: keep each tenant's Claude prompt cache apart.

**Tests**

- New: `tests/mcp/test_tenant_edges.py` (5), `tests/gateway/test_mcp_grants.py` (8), `tests/gateway/test_rag_fencing.py` (4), `tests/auth/test_unknown_key_flood.py` (14), `tests/auth/test_grant_storage.py` (3), `tests/gateway/test_upstream_identity.py` (5), `tests/gateway/test_strict_bodies.py` (15), `tests/gateway/test_provider_error_text.py` (10), `tests/adapters/test_anthropic_cache_scope.py` (7).
- Changed on purpose:
  - `tests/mcp/test_gateway.py`: `test_invoke_no_healthy_replicas` is now `test_a_replica_marked_unhealthy_is_still_tried_and_recovers`. It covers the behaviour this package fixes.
  - These tests now grant the tools their tenants call, since no tool is granted by default: `test_admin_plane.py` grants `*`, `test_internal_errors.py` grants `crm_*` and `test_operator_surfaces.py` grants `crm_lookup`. The MCP fakes in `test_route_access.py` and `test_internal_errors.py` accept `caller`.
  - The RAG prompt assertions in `test_rag_keeps_agent_fields.py`, `test_rag_chat.py`, `test_rag_tool_loop.py`, `test_streaming.py` and `test_embedding_metering.py` check the fenced prompt in place of "Context:" and "Question:".
  - `test_chat_contract.py` and `tests/contract/test_meshloop_contract.py` expect Claude's `metadata` to be `{"user_id": <upstream id>}`. The contract's upstream-400 test expects the fixed text and the provider's code and param.
  - In `test_openai_embeddings.py`, `test_user_is_forwarded` is now `test_the_provider_is_sent_the_tenants_upstream_id_as_user_never_the_callers`, and the context-overflow message is the fixed text.
  - `tests/auth/test_postgres_store.py`'s fake rows and the key insert's arguments have the `mcp_tools` column. `tests/core/test_schema.py` counts the two new guarded `ADD COLUMN` statements.
  - `tests/auth/test_authenticator.py::test_the_cache_is_bounded` checks both caches. `tests/auth/test_setup.py`'s settings stand-in has `unknown_key_limit`. The embedder fake in `test_tenant_deletion.py` accepts the new `user` option.

**Defaults**

- Default taken 2026-12-26, owner to confirm: MCP is off by default. When it is on, a tenant sees only the tools its plan grants (`mcp_tools` globs, or `INFERROUTE_MCP_DEFAULT_TOOLS`, empty, for a plan without one), and a key's `mcp_tools` can only narrow that grant. An empty list grants nothing, unlike a model allowlist, because a tool runs with the operator's credentials.
- Default taken 2026-12-26, owner to confirm: a tool that is not granted is a 404 `tool_not_found`, the same as a tool that does not exist. With MCP off, every MCP route is a 404 `mcp_disabled`, where it was a 503, which meshloop would retry.
- Default taken 2026-12-26, owner to confirm: the tool server is told the caller in `_meta["inferroute/tenant"]`, the tenant's upstream ID, unsigned. The tool server trusts it because only the gateway reaches the tool server.
- Default taken 2026-12-26, owner to confirm: the upstream ID is `u_` plus 32 hex of an HMAC of the tenant id, keyed with `INFERROUTE_UPSTREAM_ID_SECRET`, or with `INFERROUTE_TENANT_ID_SECRET` under its own label when that is empty. It is sent as Claude's `metadata.user_id` and OpenAI's `user`. The caller's `user` and `safety_identifier` are dropped, so no `safety_identifier` reaches OpenAI. The owner's default names `user` alone, and OpenAI now prefers `safety_identifier`; sending the same ID there is one line in `_named_upstream` (`app/gateway/routes.py`).
- Default taken 2026-12-26, owner to confirm: 300 store lookups for unknown keys per address per window, counted per process, reserved before each lookup and given back when the key exists. A key this instance has seen exist is never held back, across plan changes. A real key this instance has not yet looked up (after a restart), offered from an address over the limit, is held back until the window ends. This is the price of skipping the lookup.
- Default taken 2026-12-26, owner to confirm: the MCP grant is stored beside `limits` (key-file entry, Postgres columns), so a fleet part-way through the upgrade or a rollback to 720cead keeps reading every key.
- Default taken 2026-12-26, owner to confirm: unknown fields on admin and tenant JSON bodies are a 400. `top_k` is 1 to 100, and `user` and `safety_identifier` are at most 256 characters. Chat and embeddings keep accepting OpenAI's own fields.
- Default taken 2026-12-26, owner to confirm: a provider's own error text never reaches a tenant, for every status. The caller gets a fixed text with the provider's status, code and param, and the operator gets the text in the log. Secrets are redacted by the setting's name (`_key`, `_token`, `_secret`).
- Default taken 2026-12-26, owner to confirm: the prompt-cache side channel is written down, and per-tenant cache separation (`INFERROUTE_ANTHROPIC_CACHE_PER_TENANT`) is off by default. When it is on, a scope block naming the upstream ID leads the system prompt, and client breakpoints on tools move to that block.

**Left for later**

- The unknown-key counter is per process. A counter shared through Redis would hold across replicas.
- MCP calls are not metered per tenant, and a tenant's tool calls have no budget or rate limit of their own beyond the key's request limits.
- The RAG query path's embedding call (and a chat's retrieval) does not yet send the upstream ID as `user`, though the upsert path and `/v1/embeddings` do.
- Anthropic's user profiles (the `anthropic-user-profile-id` header) give stronger per-customer attribution than `metadata.user_id`. They are not used yet.
- Sending OpenAI's `safety_identifier` (see the defaults).
- The caller ID sent to tool servers is not signed. A tool server reachable by others than the gateway should not trust it.
- Routing-config bodies are package 20's (`config_from_body`). It refuses unknown target fields; an unknown top-level field (`retry_atempts`) is still ignored there.
- A reader still refuses a stored limit it does not know. A limit added later should be stored beside `limits` too, or every reader made tolerant first (package 13's schema policy).
- OpenAI's prompt cache is per organisation, and a caller may set `prompt_cache_key`. That side channel is not separated per tenant.

## Package 20 (ROUTING-QUALITY): what changed and why

The only measurement of `"auto"` (`benchmarks/results/routing_quality.json`: 500 GSM8K and MMLU questions) found it sent 98.6% of them to Sonnet and saved nothing. Most real prompts are "medium", a medium prompt went to the standard tier and then premium, and the shipped Claude pair (Sonnet as premium, Haiku as cheap) has no standard tier. Failover then followed registration order, the reply named the tier the classifier wanted rather than the one that answered, and the classifier ran twice per request. Tenant routing configs (`X-Config-Id`) did not do what they said, and nothing tested them. A 503 never said when to try again. Each item below was reproduced at 720cead first (probe output in the lane's notes), and each new behaviour has a test that fails with it taken out (36 reversions with the bite check, and 15 more for the follow-up fixes, every file restored byte for byte).

**`"auto"` tiers (RR-5)**

- The tier a "medium" prompt goes to is a setting, `INFERROUTE_ROUTING_MEDIUM_TIER` (`cheap`, `standard` or `premium`; default `cheap`). After it come the other tiers in the order medium always had: standard, premium, cheap. So with the default a medium prompt goes to Haiku, then Sonnet (`tier_order` in `app/routing/strategies.py`).
- Why `cheap`: the eval's own data. Always-Haiku scored 95.2% for $0.076, always-Sonnet 95.6% for $0.995. Routed (Sonnet on 98.6% of items, so it stands for Sonnet) minus Haiku was +0.4 points, 95% interval [-1.2, 2.0], paired over the same 500 questions: within a 2-point margin. Haiku is the cheapest tier that passed.
- Failover after the first pick follows the tier order for the prompt's complexity, cheapest first within a tier (`IntelligenceAware.failover_order`). At 720cead a simple prompt whose cheap provider failed went to the premium one whenever it was registered first, past a cheaper cheap or standard one.
- `x_routing.tier` is the tier of the provider and model that answered (for `"auto"`; a named model still reports `null`). It was the tier the classifier asked for, so a medium prompt served by Sonnet said `standard`. Routing stores it with the reply (`InferRouteResponse.routing_tier`), so a cache hit reports the tier stored with the reply it reuses, and a config target asking a provider for a model off its default reports that model's tier: the tier of the provider registered with that model as its default, else the target's own `tier` label. A Haiku target at the Sonnet provider said `premium`.
- The classifier runs once per request, in the route, on the prompt as the caller sent it, and its verdict goes to routing in `RouteInputs` (`app/routing/routing_service.py`). The strategy classified again, on the prompt with RAG context added, so the two could disagree, and an unclear prompt read Redis twice. A stream is classified in the route too, so its usage chunk now carries `complexity` and `tier` like a plain reply. A call under a routing config is not classified at all, plain or streamed: the config's plan never reads the verdict, and the classifier can be a paid call nobody is billed for (a plain call under a config was classified at 720cead, a streamed one was not; streamed ones were for a while in this package).
- The paid rerun is written, not run: `benchmarks/rerun_routing_quality.sh` starts a gateway with exactly the Claude pair and runs the three arms with `--max-cost-usd 2.50`. `benchmarks/routing_quality.py` gains that cap (new calls stop once the arms together have spent it, so the total can pass it by at most `--concurrency` calls, under $0.50) and writes `strong_minus_cheap` and `medium_tier.cheapest_passing`, the tier the setting should keep by this run's data. Pairs use only the questions both arms answered: a failed or capped call is not a wrong answer (scored as one, a capped strong arm came out 90 points behind the cheap one and voted `cheap`). When the cheap or strong arm left any question unanswered, `cheapest_passing` is `null` with an `inconclusive` reason, and a run with any unanswered question exits 1 and writes `benchmarks/results/routing_quality.incomplete.json`, so the recorded `routing_quality.json` is never replaced by a run that is not evidence. The script prints the gateway's log path on every exit (from its EXIT trap), a failed run included: before, `set -e` stopped it at the eval's exit 1, before the line that printed the path.

**Tenant routing configs, kept and honoured (RR-6)**

- Each target is asked for its own model. The request went out as `"auto"`, so a target naming `claude-haiku-5-5` was served by `claude-sonnet-5-5`. A target is its provider with the target's model as its default (`DynamicRouter.targets`), ranked at that model's list rates, and an attempt at a model off the provider's default answers to that model's own breaker.
- A config never sends a request where it does not list. With none of its targets healthy, the answer is a 503 `no_provider_available` (with `Retry-After`), where the request went to any healthy provider. Shadow traffic, when a deployer turns it on, is not sent for a request under a config: the copy went to the shadow provider whether the config listed it or not (as at 720cead).
- A config the gateway has none of the targets of (no targets, a provider it does not have, a model its provider does not serve) is a 422 `routing_config_unusable` naming the config, with no `Retry-After`: waiting fixes nothing, and as a 503 a client retried it with a 10 s wait each time. At 720cead such a config fell back to any healthy provider. `POST` still accepts such a config (the providers registered can change). A pinned model under a config goes only to the listed providers that serve it, and is a 404 `model_not_found` when none does; the unlisted ones used to be tried after the listed ones.
- Fallback targets are health-checked like the targets, and come after them in their order.
- `retry_attempts` is honoured: the most calls one request sends to its targets (1-10, default 3). It was stored and never read. The failover chain counts it (`FailoverChain.execute(max_attempts=...)`): a target passed over for an open breaker, or an attempt the gateway kept back, sent nothing and does not use one up. Cutting the plan to `retry_attempts` targets first made a config whose top target's breaker was open refuse every call for the cooldown while a later target was healthy.
- A config the tenant does not have is a 404 `routing_config_not_found`. A config that cannot be read (Postgres down) is a 503 `routing_config_unavailable` with `Retry-After: 1`, and nothing is sent. Both used to mean default routing, without a word.
- Each process keeps its copy of a config for 5 minutes (`CACHE_TTL`), and reads it only while Redis cannot answer. It kept it until restart, and read it before Postgres whenever Redis missed, so after a change or a delete on one instance the others kept the old config.
- The budget hold and the token quota cover the config's targets (`_bound_candidates` in `app/gateway/routes.py`): a target can name a model dearer than any provider's default, which the bound over the defaults did not cover. The config is looked up once, in the route, before the bounds, and handed to routing.
- `POST /v1/routing/configs` checks the body (`config_from_body`): each target needs a provider and a model, may have a tier and a positive weight, and nothing else; at most 16 targets per list; `retry_attempts` 1-10; `latency_budget_ms` and `cost_ceiling` positive. A field it cannot honour is a 400 `invalid_value` naming it, where a target without a model was a 500.
- `GET /v1/routing/configs/{id}` returns the config as an object; it returned one JSON string holding it. With its store down it is a 503, not a 404.

**Retry-After and the attempts trail (RR-9)**

- Every 503 from routing carries `Retry-After`: the soonest breaker test when every breaker refused (`CircuitBreaker.seconds_until_test`; 1 s while a test call is out), the health-check interval when no provider is healthy, else 1. A 502 carries one when a provider tried gave a wait (the soonest). Package 16 had added it to 429 and 503 `provider_overloaded` only.
- `x_routing.attempts` lists what routing considered, in order: `{"provider", "model", "outcome"}`, with the model the attempt asked for and an outcome from a fixed list (`success`, `provider_error`, `overloaded`, `rate_limited`, `refused`, `unanswered`, `unusable_reply`, `unsupported`, `held_back`, `breaker_open`, `gateway_error`). It is on every reply (empty for a cache hit or a coalesced follower), in a stream's usage chunk, and beside `error` on an error routing reached. The provider's error text is never in it (`app/resilience/attempts_trail.py`; FailoverChain records each entry).

**What a caller will notice**

- `"auto"` sends most prompts to the cheap tier: on the shipped Claude pair, Haiku where it was Sonnet. Set `INFERROUTE_ROUTING_MEDIUM_TIER=premium` to keep sending medium prompts to Sonnet (`standard` gives the old order).
- `x_routing.tier` names the tier that answered. Streams report `complexity` and `tier` for `"auto"`, where both were `null`.
- `x_routing.attempts` on replies and stream usage chunks, and `x_routing.attempts` at the top level of an error body when routing ran.
- `Retry-After` on every 503, and on a 502 when an upstream gave one. meshloop and the OpenAI SDKs wait that long instead of their own backoff.
- With `X-Config-Id`: the target's model answers; a config with no healthy target is a 503, one with no target the gateway has a 422, an unknown one a 404, an unreadable one a 503; a pinned model the config lists no provider for is a 404. `x_routing.complexity` is `null` under a config (no classification) and `x_routing.tier` is the target model's. No shadow copy is sent. `GET /v1/routing/configs/{id}` returns an object. A bad config body is a 400.

**Settings a deployer may add**

- `INFERROUTE_ROUTING_MEDIUM_TIER` (optional; `cheap`).

**Tests changed on purpose**

- `tests/routing/test_strategies.py::test_medium_task_routes_to_standard` is now `test_a_medium_task_routes_to_the_tier_the_setting_names`, for each of the three tiers.
- `tests/gateway/test_auto_capabilities.py::test_a_tenant_routing_config_cannot_send_tools_to_a_model_not_known_to_take_them` resolves the config and hands it to `plan()` in `RouteInputs`, as the route does; routing no longer reads `x-config-id` from the headers it is given.
- The routing fakes in `tests/cache/test_cache_agent_safety.py`, `tests/cache/test_semantic_cache_egress.py` and `tests/gateway/test_key_not_leaked.py` take the new `inputs` argument.

**New tests**

- `tests/gateway/test_auto_tiers.py` (14): the medium default and setting, the tier orders, failover by tier then price, one classification per call (plain and streamed), the served tier (plain and streamed), a pinned model's nulls.
- `tests/gateway/test_tenant_routing_configs.py` (43): target models (plain and streamed), the list never left, fallback health, `retry_attempts` (counted by calls sent: past an open breaker, auto and pinned, and past a held-back attempt), the 422 for a config with no target the gateway has (6 cases, and in routing itself), the 404 and both 503s, the target model's tier (plain, streamed, cached, and the config's label), no shadow copy and no classification under a config, pinned models under a config, the budget bound, target rates and breakers, body validation (8 cases), the GET route, and the registry's copy (expiry, Redis up, Redis down, a failed lookup).
- `tests/gateway/test_routing_configs_postgres.py` (2, with Postgres): a change and a delete on one instance seen at once by another; a lookup with Postgres gone fails loudly.
- `tests/gateway/test_retry_hints_and_attempts.py` (12): the 503 waits, the 502 with and without an upstream wait, the trail on replies, errors, pinned models and streams, no provider text, the outcome list, the breaker's wait.
- `tests/evals/test_routing_quality.py`: the cost cap across arms and the medium-tier verdict (4); unanswered questions left out of the pairs, no verdict and exit 1 when an arm left any (6).

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: `INFERROUTE_ROUTING_MEDIUM_TIER` defaults to `cheap`, the cheapest tier that passed the last eval: routed (98.6% Sonnet) minus Haiku was +0.4 points, 95% interval [-1.2, 2.0], within a 2-point margin. The rerun's `medium_tier.cheapest_passing` should confirm it; until then the number rests on a run where routed stood in for always-Sonnet.
- Default taken 2026-12-26, owner to confirm: the eval's pass rule is a 2-point non-inferiority margin on the paired 95% upper bound of strong minus cheap (`--margin-pts`).
- Default taken 2026-12-26, owner to confirm: after the medium tier come standard, premium, cheap (medium's old order without the chosen tier); failover within a tier is cheapest first by the registered average rate.
- Default taken 2026-12-26, owner to confirm: `x_routing.tier` is reported for `"auto"` only, as before; a cache hit reports the tier stored with the reply it reuses (one cached before this change: its provider's registered tier). A config target's model off its provider's default takes the tier of the provider registered with that model as default, else the target's `tier` label (`standard` unless the admin set one).
- Default taken 2026-12-26, owner to confirm: the classifier reads the prompt as the caller sent it, before RAG context, and still runs before the cache lookup (as before), so a cache hit can still cost a classification.
- Default taken 2026-12-26, owner to confirm: tenant routing configs are kept and honoured. An unreadable config fails closed (503), since a tenant may list providers for data reasons. A pinned model under a config goes only to listed providers.
- Default taken 2026-12-26, owner to confirm: `retry_attempts` counts calls sent per request (not retries of one target), 1-10; a breaker skip or a held-back attempt is not one. An empty `targets` list is still accepted at `POST`, since existing callers create such configs; using it for `"auto"` is the 422 `routing_config_unusable`, as is a config naming only providers or models the gateway does not have. A target listed twice counts once.
- Default taken 2026-12-26, owner to confirm: no call under a routing config is classified, so its `x_routing.complexity` is `null`; and no shadow copy is sent for it.
- Default taken 2026-12-26, owner to confirm: the eval gives no medium-tier verdict when the cheap or strong arm left a question unanswered, and exits 1 when any arm did.
- Default taken 2026-12-26, owner to confirm: a config's breakers are left to the failover chain (an open one is skipped and shows as `breaker_open`), not filtered out before scoring.
- Default taken 2026-12-26, owner to confirm: a 502 gets `Retry-After` only when an upstream gave a wait. A made-up second would replace the client's jittered backoff, and a 502 such as an account out of credit is not fixed by waiting. Every 503 gets one (1 s when nothing better is known), the embeddings route's included.
- Default taken 2026-12-26, owner to confirm: the attempts trail is `{provider, model, outcome}` in the body only, with no header, and lists breaker-skipped providers too. An error carries it only when routing ran.
- Default taken 2026-12-26, owner to confirm: the rerun's cost cap is $2.50 for the three arms (about $1.2-1.5 expected).

**Left for later**

- The paid rerun (`benchmarks/rerun_routing_quality.sh`), for the lead; then the README's routing-quality row and status line get its numbers.
- The exact cache and the coalescer key ignore `X-Config-Id`, so a reply first served by a provider outside a config can answer a request under it. No prompt goes to an unlisted provider that way; whether such a reply may be reused is the owner's call.
- `list_configs` still answers `[]` when Postgres is down.
- `app/observability/attempts.py` labels a held-back attempt `provider_error` in its metrics (its own fixed list); the trail says `held_back`.
- The classifier's own LLM call is still not priced to the tenant (noted above, "Found and left for later").

## After wave 3: the low findings

Seven low findings the wave-3 reviews left open. Each was reproduced at 5d8e87d first, and each code fix or new test fails through an assertion with the behaviour it holds taken out, and passes once the file is put back byte for byte (11 bite checks).

- RC2-1 (`ops/backup/carry_usage_rows.py`): the carry ended with `setval(seq, GREATEST(max(id), last_value))`, on every run. Nothing stops another session's `nextval` between the read and the `setval`, which then undoes it: the id is handed out again, and the second billing row is refused on `usage_log_pkey` and dropped. Usually the sequence is not behind, so that statement did nothing but open the race. On the test Postgres, six connections inserting for 15 s while that statement ran in a loop lost 105 rows (13,499 statements); with the fix, 0 in 20 s (94,825 runs of the step), and 0 with the whole carry in a loop (539 carries). A sequence that is not behind is now left alone, with no lock. One that is behind is moved with `usage_log` locked against inserts (`EXCLUSIVE`; reads go on), after checking again under the lock. That step now comes before the carried rows, in a transaction of its own, for two reasons. Taken after the carry's INSERT, the lock could deadlock with a gateway insert waiting on a carried `row_id`. And with the sequence behind, the carried rows themselves could take an id already copied in, and the whole carry fail on `usage_log_pkey` (reproduced: ids 6 to 8 copied, rows 4 and 5 to carry). OPERATIONS.md and the docstring said it "never moves the id sequence backwards"; they now say what it does. The race sits inside one statement, so the tests check what closes it: `tests/ops/test_backups.py::test_the_carry_never_sets_a_sequence_that_is_not_behind` and `::test_the_carry_holds_gateway_inserts_back_while_it_moves_a_sequence_that_is_behind`. The lock itself rests on that reasoning: 20 s of hammering a sequence kept behind handed out no id twice, with the lock or without it.
- N18-R2-1 (`tests/auth/test_unknown_key_flood.py`): no test failed when `forget()` with no argument (every plan change) kept the lookups under way, or when an older lookup's end let go of the one that had replaced it. The code was right. New: `test_a_plan_change_applies_to_every_call_after_it_with_an_older_lookup_under_way` and `test_an_older_lookup_ending_does_not_let_go_of_the_one_that_replaced_it`.
- N18-R2-2: the README said a burst of one key after a restart "is never refused". From an address already over its unknown-key limit every call of it is a 429, and the README now says so.
- N18-R2-3: Package 18's text cited two probe scripts that are not in the repo. It now names the regression test for the burst, and gives the steps of the rotation check, which has no test.
- N18-R2-4: two of that file's tests failed through a `TypeError` when a revoked key was served (they sliced the `200`). They now compare the whole result, so the failure reads `200 == (401, 'invalid_api_key', None)`.
- R2-1 (`benchmarks/rerun_routing_quality.sh`): with a gateway that stayed up but never answered its health check, the script went on to the paid eval after 60 tries, and the cheap and strong arms would have been paid for with no gateway for the routed one. It now exits 1 without starting the eval, and each try is cut off after 5 s. It also asks `/v1/health/live` instead of `/v1/health`: since Package 14 the latter is a 503 without Postgres and Redis, so with the new check alone the script would have refused every run on a machine without them (seen with the real gateway, both at a closed port, and a stand-in eval). Tests: `tests/evals/test_routing_quality.py::test_the_rerun_script_does_not_start_the_paid_eval_without_a_healthy_gateway`, and `::test_the_rerun_script_names_the_gateway_log_however_the_eval_ends`, whose gateway now answers on `/v1/health/live` only. The paid rerun itself is still not run.
- R2-2: `mktemp -t` ignores `TMPDIR` on macOS, so each run of that test left log files in the user's temp folder. The script now names the file under `${TMPDIR:-/tmp}`, and the test checks that the log is in its own folder.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: the carry waits at most 5 s for the lock (the migrations' `lock_timeout`), then fails with nothing carried, rather than hold up the gateways' inserts queued behind it.
- Default taken 2026-12-26, owner to confirm: the paid rerun needs a gateway that is up, not one whose Postgres and Redis answer.

## Package 11 (BILL-OF-RECORD): what changed and why

usage_log is to be the bill of record: an invoice is built from its rows alone. At 720cead it could not be. Each gap was reproduced first with a probe through the real app, or with a bite check on the tests that should have caught it. A plain reply took 1.09 s when Postgres took 1 s to answer, because the route waited for the INSERT (PERF-03). A process killed during a provider call left nothing behind, so the call was never billed (OP-06). A row had no unit prices, price version or region. A call that two models billed for, a server-side fallback, was one row under the model that answered, with both models' tokens added up. There was no export and no way to close a month (MON-05). The classifier ran on an `"auto"` call and left no row (MON-08). An embeddings call moved usage_log's cost but not Prometheus spend (OBS-07). The outbox's tests still passed with its fsync removed, and also with its check for a file renamed under an append removed (Q-04). Each fix has a test that fails with the fix taken out and passes once the file is put back byte for byte (40 bite checks, every one biting. A 41st, taking out the close route's own admin-only check, does not bite: the middleware already refuses a read-only admin's POST, so the route's check is a second layer).

**Every row goes to the outbox first, and Postgres gets them in batches (PERF-03)**

- `_log_usage` appends the row to the outbox (fsynced, under its lock, with the time it was made) and returns. A background writer (`UsageWriter`, one per process) writes the outbox to usage_log in batches: when 200 rows wait (`INFERROUTE_USAGE_BATCH_MAX_ROWS`) or 250 ms after the first one came in (`INFERROUTE_USAGE_BATCH_MAX_WAIT_MS`). A batch is one `executemany`, which is atomic. If Postgres refuses one row of it (a duplicate row id, a value it will not take), the batch is written row by row, so one bad row does not hold back the others. While Postgres is away the writer tries again every `INFERROUTE_USAGE_WRITER_RETRY_S` (5 s), or sooner when a row comes in (then after the 250 ms batch window, so an outage costs at most a pass per window).
- If the disk refuses the append, the row goes straight to Postgres, as before. The row is never lost to a full disk while Postgres is up.
- At shutdown the writer stops, and one last pass gets `INFERROUTE_USAGE_FLUSH_TIMEOUT_S` (5 s). What it leaves waits in the outbox for the next start, as rows did before.
- The metrics keep their meaning: `inferroute_usage_rows_spooled_total` counts rows a write failed for, once each, and `_replayed_total` counts those rows written later. New: `inferroute_usage_rows_written_total`, the gauges `inferroute_usage_outbox_rows` and `inferroute_usage_outbox_oldest_row_age_seconds` (after each writer pass), and `inferroute_usage_attempts_interrupted_total`.

**A provider call leaves a row even when its process dies during it (OP-06)**

- Before each provider attempt (each step of the failover chain, and each embeddings call), the gateway writes an attempt line to its process's journal and fsyncs it. The journal is `<outbox>.attempts.<pid>.<ns>`, beside the outbox. The line holds the tenant, key, request, model and the most the attempt can cost, plus the row id that the attempt's usage row will carry. When the call ends, an end line follows (not fsynced: if it is lost, the row id dedupes). The process holds its journal's flock for as long as it lives.
- A journal whose lock can be taken belongs to a dead process. The writer's pass takes such journals, under the replay lock and before it claims the outbox. Only once every outbox row has been written does it bill each attempt still open as an `attempt:interrupted` row. That row is priced at the attempt's bound, with `cost_status` `unconfirmed`, and carries the attempt's row id. So a call whose real row did reach usage_log (`idx_usage_log_row_id`) is not billed twice, and a call with no final line is never dropped.
- On SIGTERM, readiness flips and the drain and graceful timeout run as package 12 built them. What is new: each step of the lifespan's shutdown is bounded by `INFERROUTE_SHUTDOWN_STEP_TIMEOUT_S` (10 s). A step that hangs, such as a Redis close, is logged and abandoned, and the next step runs, so the usage flush always gets its turn.

**Each row says how its cost was worked out, and a month can be exported and closed (MON-05)**

- New usage_log columns: `purpose` (`tenant`, or `gateway_internal`), `part`, `cache_write_1h_tokens`, `unit_prices` (JSONB: USD per million tokens for each kind of token, with the region multiplier and long-context tier already applied), `price_version` (a fingerprint of the price tables, such as `prices-060c4a1a190f`, which changes when any price does), `region` (the provider's `inference_geo`), `billing_period` and `belongs_to_period`. New table: `usage_periods`.
- A call that several models billed for is a row per model, with each model's own tokens, cost and unit prices. `part` 0 keeps the attempt's row id; each later part has a row id of its own, made with it. All of a call's rows go to the outbox in one write, so a crash keeps every part or none (and then the open attempt bills the call at its bound). `/v1/usage` counts `requests` on part 0 only, so a call is still counted once.
- `GET /v1/admin/usage/export?tenant=&period=YYYY-MM&format=json|csv` (admin and read-only admin) streams one tenant's rows for one calendar month in UTC, with totals: rows, calls, cost, the gateway's own cost, unpriced, unconfirmed and late rows, and the price versions used. CSV carries `X-InferRoute-Period-Closed`. `GET /v1/admin/usage/periods` lists closed months.
- `POST /v1/admin/usage/periods/{period}/close` (admin only; 409 `period_not_over` for a month not yet over; closing again is a 200 with `already_closed` true) records the close and writes an audit entry (`usage_period.close`). It locks usage_log for the length of that short transaction, so an insert in flight lands before the close. A trigger on usage_log then does two things. It refuses an UPDATE of a row in a closed month. It bills a row that arrives later for that month in the next open month, with `belongs_to_period` naming its own month. Every writer is held to it, since it lives in Postgres.

**The gateway's own calls are billed rows, and Prometheus agrees with usage_log (MON-08, OBS-07)**

- The LLM classifier's call, the semantic cache's embeddings and a shadow call are each priced. Each is written as a row with `purpose` `gateway_internal` and `routing_decision` `system:classifier`, `system:semantic_cache` or `system:shadow`, attributed to the tenant and request that caused it. Each is counted in `inferroute_gateway_cost_usd_total{purpose}` (or `_unknown_total`). By default they do not count against the tenant's caps, `/v1/usage` or the ledger's rebuild and reconcile. `INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS=true` makes them count in all three. A failure to book one never changes what the call decided.
- Embeddings, `attempt:unanswered` and `attempt:interrupted` rows now move `inferroute_cost_usd_total` (or `_cost_unknown_total`), as chat rows do. A test runs a mixed workload and checks the two agree to the cent.

**The outbox's durability is tested (Q-04)**

- One test spies on fsync and checks that the append is synced after its row is written. Another runs a second process whose append waited out a claim, and checks that the row goes to the new outbox, not to the claim. A third has one process append 400 rows while another replays, and checks every row arrives once. A fourth kills a replay with SIGKILL partway through, and checks the next replay writes the whole claim (the already-written rows again, which the row id dedupes).

**Found in review, and fixed**

Each was reproduced first with a probe, and each fix has a test that fails with the fix taken out (21 more bite checks, every one biting).

- A rolling deploy lost rows. A build up to 720cead keeps rows in `INFERROUTE_USAGE_OUTBOX_PATH` and replays that file after every row it writes; it made a row of each line and dropped one with the new fields (`TypeError: ... unexpected keyword argument 'purpose'`). An old worker sharing the outbox dropped every row a new one kept (probe: 0 rows written, dropped counter 1). This build now keeps its rows in `<INFERROUTE_USAGE_OUTBOX_PATH>.v2`, which no older build claims, and drains `<INFERROUTE_USAGE_OUTBOX_PATH>` first, under that file's own replay lock (an older worker's replay takes the same lock): an older build's lines are rows this build can read. After the fix the probe's old worker sees nothing, and the next new pass writes both workers' rows.
- A refused batch could stall the outbox for good. The batch's row-by-row fallback shared one 5 s deadline, so on a Postgres slower than about 25 ms a round trip each pass was cut off at about the same row, and the next began again at the top (probe: 149 of 400 rows, then no progress). Each row now gets its own deadline, and a pass that Postgres leaves partway keeps only the rows it did not write, so the next pass starts after them.
- An outage made every retry pass expensive. Each pass read the whole claim, rewrote it, and counted every waiting row on the event loop (probe: 360,000 rows waiting, the loop held 450 to 550 ms every 5 s). A pass now reads a claim a batch at a time, as far as it writes; one that wrote nothing leaves the claim untouched; the outbox is claimed only once no claim waits (so an outage no longer leaves a claim file per pass); and the depth gauge counts only what was appended since its last count, in a thread. The same probe now holds the loop 2 to 3 ms.
- A busy process's attempt journal never shrank. It was emptied only at a moment with no call in flight, which a loaded process almost never has (probe: 443 bytes a call, 8.9 MB after 20,000 calls). Past 256 KiB it is now replaced by one holding only the attempts still open (probe: 220 KB after 20,000 calls).
- That compaction then ran at every call's end once the open attempts alone passed 256 KiB (about 700 calls in flight, or about 28 with the most metadata a request may carry): each end rewrote and fsynced every open attempt, on the event loop (probe: 2,000 compactions in 2,000 calls, 3 ms a call with 700 in flight). The next compaction now waits until the journal has doubled since the last one, so a rewrite costs about one begin line per call and the file stays within twice the open attempts (probe: 4 compactions in 2,000 calls, 0.05 ms a call).
- A replay could take a living process's new journal for a dead one's: the journal was opened, then locked, in two steps. A journal (new, or compacted) is now made under a name the replay does not look at, locked, fsynced, and renamed into place, and the replay checks that the name still names the file it locked.
- A row that came in while the writer waited to retry did not wake it, so after an outage rows waited out the retry timer (probe: 2.8 s with a 3 s retry). Now it wakes, after the batch window (probe: 0.05 s).
- A worker whose pass found another worker's pass holding the replay lock waited out the outage retry (`INFERROUTE_USAGE_WRITER_RETRY_S`, 5 s), though nothing was down; the other pass had claimed the outbox before the row came in, so it did not write it either (probe: lock released at 0.20 s, row written at 3.1 s with a 3 s retry). A pass now says when a lock was busy, and the writer then looks again after the batch window (probe: row written at 0.21 s).
- The row ids of a fallback's later parts were derived from part 0's, with a comment saying this kept a replay from writing them twice. It did not: a replay reuses the id stored in the outbox. The derivation is gone. What did matter: each part was its own outbox write, and the attempt closed with the first, so a crash between two writes lost the later parts. They are now one write.

**What a caller will notice**

- A reply no longer waits for Postgres. A row reaches usage_log within about 250 ms, so `/v1/usage` can lag the reply by that much. While another worker's pass is still writing (a backlog), a row follows about 250 ms after that pass ends; while Postgres is away, rows wait until it is back.
- A server-side fallback is a row per model. `requests` still counts the call once.
- New rows: `gateway_internal` rows (in the export, and not in `/v1/usage` by default), and `attempt:interrupted` rows with `cost_status` `unconfirmed`.
- New admin routes for export and period close. A row of a closed month cannot be updated.

**Settings to add (the lead copies these into `.env.example`)**

- `INFERROUTE_USAGE_BATCH_MAX_ROWS=200`, `INFERROUTE_USAGE_BATCH_MAX_WAIT_MS=250`, `INFERROUTE_USAGE_WRITER_RETRY_S=5`, `INFERROUTE_USAGE_FLUSH_TIMEOUT_S=5`, `INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS=false`, `INFERROUTE_SHUTDOWN_STEP_TIMEOUT_S=10`.
- Schema, added at startup in one block at the end of `SCHEMA_SQL` ("bill of record (package 11)"): the eight columns, `usage_periods`, the function `usage_log_billing_period()` and its trigger, and the online index `idx_usage_log_tenant_period`. Package 13 moves this block under its version table as it stands.

**Tests changed on purpose**

- `tests/conftest.py`: the outbox fixture also gives each test its own writer and spooled set, and closes the journal afterwards.
- `tests/gateway/test_usage_log.py`, `test_usage_row_deadline.py`, `test_see_failures.py`, `test_usage_log_postgres.py`, `tests/core/test_migration_postgres.py`: rows reach Postgres in a batch now. The fakes have `executemany`, and the tests call `flush_usage()` before they look. The INSERT's arguments include the new columns. `_keep_for_later` is gone (the outbox is appended to directly). The deadline tests state the writer's behaviour, and the cut-off test sets the batch to 2 rows.
- `tests/gateway/test_usage_log.py`: the two full-disk tests make the disk refuse at `UsageOutbox._append_lines`, which every append now goes through (a call's rows are one write), instead of at `append`.
- `tests/gateway/test_stream_withdrawn_text.py`: a reply two models billed for is now two rows.
- `tests/core/test_schema.py`: the new usage columns.
- `tests/gateway/test_route_access.py`: rules for the three new admin routes, and the walk's empty Postgres answers the closed-periods read.
- `tests/gateway/test_attempt_journal.py`: the subprocess and file lock moved into plain helpers (lint).
- New: `tests/gateway/test_attempt_journal.py`, `test_usage_writer.py`, `test_usage_export.py`, `test_usage_export_postgres.py`, `test_gateway_internal_usage.py`, `test_spend_reconciles.py`, `test_outbox_durability.py`, `test_outbox_rollout.py`, `test_outbox_passes.py`, and `tests/test_shutdown_steps.py`.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: usage_log is the bill of record, and the export is built from it alone.
- Default taken 2026-12-26, owner to confirm: an attempt line is written, and fsynced, before each provider call.
- Default taken 2026-12-26, owner to confirm: a row with no final line is billed at the hold's upper bound, flagged `unconfirmed`, never dropped.
- Default taken 2026-12-26, owner to confirm: batches of 200 rows or 250 ms.
- Default taken 2026-12-26, owner to confirm: the export is a GET admin route with JSON and CSV. Closing a month makes its rows read-only, and late rows go to the next open month with a pointer to their own.
- Default taken 2026-12-26, owner to confirm: `gateway_internal` rows do not count against caps by default.
- Default taken 2026-12-26, owner to confirm: a close applies to every tenant at once, and a month closes only once it is over. DELETE stays allowed on closed rows, so retention (`INFERROUTE_USAGE_RETENTION_DAYS`) can still purge them.
- Default taken 2026-12-26, owner to confirm: the price version is a hash of the price tables, not a hand-kept number, so it cannot be forgotten when a price changes.
- Default taken 2026-12-26, owner to confirm: the attempt line's fsync runs on the event loop (about a millisecond on a local disk), like the outbox's own. (Replaced: a thread writes and syncs both now, see "Lane flow".)
- Default taken 2026-12-26, owner to confirm: an embeddings call cancelled mid-flight ends its attempt as failed. It is not billed at its bound, as an unanswered chat attempt is. (Replaced: it is billed at its bound now, see "Lane flow".)
- Default taken 2026-12-26, owner to confirm: the graceful timeout stays at package 12's 30 s. The new per-step bound keeps one hung step from eating the time the flush needs.
- Default taken 2026-12-26, owner to confirm: the outbox's file name carries its line format (`<INFERROUTE_USAGE_OUTBOX_PATH>.v2`), rather than each line a version, so that an older build, which has no version check, never claims a line it cannot read. A rolling deploy needs nothing else. A rollback to a build up to 720cead leaves the rows in `.v2` waiting (not dropped) until a build of this format or later runs again: drain first (`flush_usage`) or roll forward.

**Left for later**

- Outbox and journal lines carry no version of their own: the outbox's file name does (`.v2`, above). Package 13's line versions take this over. A later line format that an older build cannot read needs a new suffix, with the current file among the `earlier` ones it drains (`routes.usage_outbox_at`).
- A crash in the instant a journal is made or compacted can leave its staged copy (`.<outbox>.attempts.<pid>.<ns>.tmp`, a few KB) behind. Nothing reads it, and nothing removes it yet.
- The gateway's own calls write no attempt line, so a crash during a classifier call leaves no row for it.
- `ci/mypy-baseline.txt` has 4 entries that no longer occur. `python ci/mypy_baseline.py --write` drops them; they were left to spare the lead a conflict.

## Package 13 (STATE-AND-SCHEMA): what changed and why

Some state the gateway needs lived where only one process or one host could see it. The schema had no version, and settings were never checked. Each gap was reproduced first at 720cead with a probe (`probe_base.py`):

- The JSON key store started on `0.0.0.0`, and the image used it.
- The outbox path was relative by default.
- MCP registrations and the keyword index were lost at every restart (a BM25 search after a restart found nothing).
- A bare `get_pool()`, such as the admin CLI's, built nine tables.
- There was no version table, and nothing said which model made a RAG vector.
- Settings were never checked. A misspelt cap, a cap of -5, a rate-limit capacity of -1, a reservation TTL of 0, a similarity of 7, routing policy `bogus`, a RAG dimension of 768 and a 3-character metrics token were all taken.
- The upstream timeouts were fixed at 10 s and 120 s. Postgres had no connect timeout (asyncpg waits 60 s).

Each fix has a test that fails with the fix taken out and passes once the file is put back byte for byte. That is 34 bite checks, and every one bites. One of them, the start-up log line of the outbox, bit only after its test was changed to run the lifespan instead of calling the helper.

**State that must outlive a process (OP-04)**

- **The JSON key store.** It is refused unless the gateway binds a loopback address. A key revoked through one instance kept working on another, and a new container started with no keys. The image now sets `INFERROUTE_KEY_STORE=postgres`.
- **Upgrading an image deployment from 720cead.** That image kept its keys in `/var/lib/inferroute/keys.json` on its volume, and the Postgres store never reads that file: without a step, every caller gets a 401, which meshloop does not retry. Before the new image serves, in the new image and with its settings, run `python -m app.migrate`, then copy the file into Postgres: `python -m app.admin keys import-json /var/lib/inferroute/keys.json`. The import does not create tables: on a Postgres the gateway has never migrated it stops with `relation "api_keys" does not exist`, and changes nothing. It copies the keys (hashes only), plans, provisioning tokens, retired tenant names and the audit log in one transaction, leaves out what Postgres already has (so a second run copies nothing), and audits itself as `keys.import`. While the file still holds active keys (neither revoked nor expired) that Postgres lacks, each start logs how many and the command.
- **The outbox path.** Off loopback, a relative `INFERROUTE_USAGE_OUTBOX_PATH` is refused: the rows waiting in it would sit in whatever directory the process started in. At start, the gateway logs where the outbox is and how many rows wait there, so a lost volume shows at once.
- **MCP registrations.** They persist in Postgres, in the new table `mcp_replicas` (tool, replica, endpoint). Both register routes save the registration and answer with `persisted`. At start the gateway loads every saved registration, and retries until Postgres answers. A retried load adds only the replicas this process does not know: one re-registered (or removed) while Postgres was away keeps its new endpoint and its health.
- **Taking a registration back.** Since a registration now outlives a restart, `DELETE /v1/mcp/replicas/{replica_id}` (admin only; `?tool=<name>` for one tool, else every tool the replica serves) removes it from this process and from Postgres. It answers `{"status": "removed", "replica", "tools", "persisted"}`: `persisted` false means Postgres was not reached and the next start loads it again. 404 when no replica of that id is registered; 503 when none is here and Postgres was not reached. Other instances drop it at their next start.
- **The keyword index.** At start, `VectorStore.warm()` loads documents from Postgres into memory, newest first across tenants, each tenant up to its caps, and all of them together up to `INFERROUTE_RAG_WARM_MAX_BYTES` (256 MiB; 0 loads none). It reads them in batches of 200 through a cursor. Before, keyword search knew only what this process had seen. A document upserted since the start is never replaced by the older copy, and stays in memory longer than the loaded ones when a cap pushes documents out. If the load fails, it is tried again after 30 s, then twice as long each time, up to 10 minutes.

**Migrations are numbered and recorded (OP-07)**

- **What a migration is.** The schema is a list of numbered migrations in `app/core/database.py`:
  1. the core tables;
  2. package 11's bill-of-record block, as it stood;
  3. `mcp_replicas`;
  4. the RAG tables (needs pgvector);
  5. `rag_documents.embedding_model` (needs pgvector).
  
  A migration only adds (expand, then contract). A drop or a rename comes in a later release, once no instance of the previous release still runs.
- **How one is applied.** Each migration runs in one transaction together with its row in the new table `schema_migrations` (version, name, applied_at, applied_by). That transaction holds an advisory lock and a 5 s `lock_timeout`. A start with nothing to apply reads the versions and takes no lock.
- **A database from before the version table.** It is adopted in place: each step checks the catalog and adds only what is missing.
- **The one-off job.** `python -m app.migrate` applies the migrations and waits for the online indexes. `python -m app.migrate --check` only reports. Both print JSON lines: exit 0 when the schema is current, 1 when it is behind or the run failed, 2 for bad usage.
- **The off switch.** Startup still migrates, unless `INFERROUTE_MIGRATE_ON_START=0`. With it off, a schema that is behind, or whose version cannot be read, stops the start with `SchemaBehind`, and nothing is created. If Postgres is away at start, the gateway starts without it, as before. Its first reconnect then reads the schema's version before any request gets the pool. While the schema is behind, the pool is closed and the reconnect backoff runs, as if Postgres were down; the next reconnect after `python -m app.migrate` serves. That reconnect also reads the online indexes, so `/health` shows their state (`ok`, or which are missing) rather than `pending` for the life of the process.
- **A released migration is never edited.** A database that recorded a version never runs it again, so an edit reaches new databases only. `tests/core/test_schema.py` pins each released migration's SHA-256 and fails on an edit. A schema change is a new migration, appended to `MIGRATIONS`.
- **Bare pools.** A pool that is not the gateway's own (the admin CLI's) never migrates.
- **The readiness hook.** `app.core.database.schema_status(database=None, *, timeout_s=2.0)` returns `SchemaStatus` with `missing`, `rag_missing`, `newer`, `error` and `current`. `schema_is_current(database=None)` returns a bool. Both are read-only and bounded. They are for `/health/ready` (package 14), which the lead wires at the merge.
- **The index lock.** A second instance whose index build finds the lock taken now says "building elsewhere", waits for the lock, then checks each index itself. Before, it said "ok" at once, though the other build could fail. It polls `pg_try_advisory_lock` because a waiting `pg_advisory_lock` holds a snapshot. `CREATE INDEX CONCURRENTLY` waits for every snapshot, so the two deadlocked.
- **The RAG re-key.** The re-key of the RAG table (package 3) runs whenever the table exists. Before, a later RAG migration held off by a lock skipped it too.
- **Outbox lines carry their format.** Each line is `{"v": n, "row": ...}`. `app/gateway/usage_row.py`:
  - `OUTBOX_LINE_FIELDS` lists the fields of each format: format 1 is 720cead's 19 fields, format 2 adds package 11's six. A test pins `UsageRow`'s fields to the newest format, so adding a field without a new format fails CI.
  - Each format keeps its own file, `<INFERROUTE_USAGE_OUTBOX_PATH>.v<n>`. Format 1 is the path itself, as package 11 began. A build drains every older format's file, and an older format's dead process has its open attempts billed.
  - A line of a newer format, which can only arrive by hand, is moved to that format's file, never dropped.
  - A line naming a field its format lacks is not a row, and is dropped with a log line.
- **The previous-release check.** A new CI job, `previous-release`, checks out the previous release (`PREVIOUS_RELEASE` in `.github/workflows/ci.yml`, 720cead now) and runs `tests/core/check_previous_release.py`. That check migrates a fresh database with this release. It then starts the previous release on it, has it bill a usage row, issue a key and store a RAG document, and reads each back with this release. The file is named `check_*` so the main run does not collect it.

**Settings are checked (OP-10)**

- **Unknown names.** An `INFERROUTE_` variable that names no setting stops the start, and the error names the setting it was probably meant to be: `INFERROUTE_BUDGET_DEFUALT_MONTHLY_USD (did you mean INFERROUTE_BUDGET_DEFAULT_MONTHLY_USD?)`. `INFERROUTE_UNKNOWN_SETTINGS=warn` logs it instead. The check covers `app.serve`, the app's lifespan and `python -m app.migrate`. The test harness's own names (`INFERROUTE_TEST_*`, `INFERROUTE_REQUIRE_MESHLOOP`) and a client's names for the gateway (`INFERROUTE_API_KEY`, which README's quick start exports and meshloop's `inferroute` preset reads, and `INFERROUTE_BASE_URL`) are not settings, and are passed over: a gateway sharing a shell or a compose env with a client must start. A `.env` file with an unknown name was already refused by pydantic-settings.
- **Retired settings.** `FAIR_QUEUE_ENABLED`, `EVAL_SAMPLE_RATE` and `MCP_HEALTH_CHECK_INTERVAL` do nothing. They still parse, so an old env file starts, but setting one logs a warning.
- **Invalid values.** These are refused at start:
  - caps and TTLs below their floor;
  - a port outside 1 to 65535;
  - a similarity outside (0, 1];
  - a routing policy or tracing service outside their lists;
  - a RAG dimension other than the column's 1536;
  - a RAG embedding model outside `[A-Za-z0-9._:/@+-]` (it becomes a column default);
  - a metrics token under 32 characters.
- **The hard-coded timeouts are settings.** `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S` (10) and `INFERROUTE_UPSTREAM_READ_TIMEOUT_S` (120) reach every provider adapter: OpenAI, Groq, both Claude adapters, vLLM and the classifier. `INFERROUTE_POSTGRES_CONNECT_TIMEOUT_S` (10) and `INFERROUTE_POSTGRES_COMMAND_TIMEOUT_S` (30) reach the pool. Before, the command timeout was fixed in code, and there was no connect timeout.
- `Settings` uses `model_config = SettingsConfigDict(...)` instead of the deprecated `class Config`. The unused `ProviderConfig` model is gone.

**Each RAG vector says which model made it (X-RAG-EMBED-MODEL)**

- `rag_documents.embedding_model` (migration 5) is added with a constant default: the model configured when it is added. That is instant on a table of any size. The rows already stored, and each row the previous release writes during a rolling deploy, read as made with that model.
- An upsert stamps the store's model. Dense search compares a query only with vectors of its own model, in Postgres and in the in-memory fallback. Until migration 5 is in, the store uses the SQL without the column.
- At start, vectors of another model stop the gateway with `OtherEmbeddingModels`, which names each model and its count. Before, changing `INFERROUTE_RAG_EMBEDDING_MODEL` hid every stored document from dense search without a word. `INFERROUTE_RAG_OTHER_EMBEDDING_MODELS=hide` starts anyway, with them left out and a warning.

**What a caller will notice**

- `POST /v1/mcp/tools/{tool_name}/register` and `POST /v1/mcp/servers/register` answer with `persisted`: true when Postgres keeps the registration, false when only this process does.
- New: `DELETE /v1/mcp/replicas/{replica_id}` (admin only) takes a registration back.
- New: `python -m app.admin keys import-json <path>` copies a JSON key file into the Postgres store.
- A gateway off loopback with `INFERROUTE_KEY_STORE=json`, or with a relative outbox path, does not start.
- A misspelt or invalid `INFERROUTE_` setting stops the start.
- A RAG store holding another model's vectors stops the start.
- With `INFERROUTE_MIGRATE_ON_START=0`, a schema that is behind stops the start.
- The image keeps its keys in Postgres.

**Settings to add (the lead copies these into `.env.example`)**

- `INFERROUTE_UNKNOWN_SETTINGS=refuse` (or `warn`)
- `INFERROUTE_MIGRATE_ON_START=true`
- `INFERROUTE_POSTGRES_CONNECT_TIMEOUT_S=10`
- `INFERROUTE_POSTGRES_COMMAND_TIMEOUT_S=30`
- `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S=10`
- `INFERROUTE_UPSTREAM_READ_TIMEOUT_S=120`
- `INFERROUTE_RAG_OTHER_EMBEDDING_MODELS=refuse` (or `hide`)
- `INFERROUTE_RAG_WARM_MAX_BYTES=268435456` (256 MiB; 0 loads none at start)
- Off loopback: `INFERROUTE_KEY_STORE=postgres`, and an absolute `INFERROUTE_USAGE_OUTBOX_PATH` on a volume.
- Remove `INFERROUTE_FAIR_QUEUE_ENABLED`, `INFERROUTE_EVAL_SAMPLE_RATE` and `INFERROUTE_MCP_HEALTH_CHECK_INTERVAL` if they are set.

**Tests changed on purpose**

- `tests/core/test_schema.py`:
  - the schema text is now built from `MIGRATIONS`;
  - the lock test checks `MIGRATION_LOCK`;
  - the `lock_timeout` check reads `Database._apply`;
  - the statement count includes `embedding_model`.
  
  New: the migrations are numbered in order and only add, and each released migration's hash is pinned.
- `tests/gateway/test_route_access.py`: a row for `DELETE /v1/mcp/replicas/{replica_id}` (admin only).
- `tests/core/test_database_backoff.py`: the fake connection has `fetch` and `transaction()`, and the tests use `CORE_SCHEMA_SQL`.
- `tests/auth/test_setup.py`:
  - `config()` sets a relative outbox path;
  - `test_keys_mode_on_any_host_starts` uses the Postgres key store and an absolute outbox path, since the JSON store is now refused there.
- `tests/rag/test_store.py`, `tests/rag/test_store_postgres.py`, `tests/gateway/test_write_deadline.py`: the fakes answer the store's column check (`fetchval`), and a patched `_write_document` takes the new keyword.
- New:
  - `tests/core/test_settings.py`
  - `tests/core/test_schema_versions_postgres.py`
  - `tests/test_state_at_start.py`
  - `tests/mcp/test_registry_postgres.py`
  - `tests/gateway/test_mcp_registrations_kept.py`
  - `tests/rag/test_store_state_postgres.py`
  - `tests/gateway/test_outbox_line_versions.py`
  - `tests/core/check_previous_release.py` with `tests/previous_release_driver.py`
  - `tests/mcp/test_registry_load.py`, `tests/auth/test_key_import_postgres.py`
  - tests for the timeouts in `tests/test_lifespan.py` and for the key store in `tests/test_dockerfile.py`

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: a version table, `schema_migrations`, and a one-off job, `python -m app.migrate`. Startup also migrates unless `INFERROUTE_MIGRATE_ON_START=0`. With it off, a schema that is behind stops the start.
- Default taken 2026-12-26, owner to confirm: unknown `INFERROUTE_` names stop the start, and `INFERROUTE_UNKNOWN_SETTINGS=warn` makes them a warning.
- Default taken 2026-12-26, owner to confirm: the JSON key store is refused unless the gateway binds loopback.
- Default taken 2026-12-26, owner to confirm: MCP registrations persist in Postgres.
- Default taken 2026-12-26, owner to confirm: a relative outbox path is refused off loopback. The outbox stays a local file, on a volume.
- Default taken 2026-12-26, owner to confirm: RAG rows from before the column take the model configured when migration 5 runs.
- Default taken 2026-12-26, owner to confirm: other models' vectors stop the start (`refuse`), rather than being hidden.
- Default taken 2026-12-26, owner to confirm: the three retired settings still parse, with a warning, for one release.
- Default taken 2026-12-26, owner to confirm: the start loads the newest documents first across tenants, each tenant up to its memory caps and all of them up to 256 MiB (`INFERROUTE_RAG_WARM_MAX_BYTES`), in the background.
- Default taken 2026-12-26, owner to confirm: removing an MCP registration is an admin route, `DELETE /v1/mcp/replicas/{replica_id}`; other instances drop it at their next start.
- Default taken 2026-12-26, owner to confirm: moving keys to Postgres is a command the operator runs (`keys import-json <path>`, the path always named), and the start only warns about keys left in the file; it never imports by itself.
- Default taken 2026-12-26, owner to confirm: a released migration is guarded by a hash pinned in a test, not by a checksum stored in `schema_migrations`.
- Default taken 2026-12-26, owner to confirm: the previous release for the CI job is 720cead. Move `PREVIOUS_RELEASE` at each release.

**Left for later**

- The semantic cache keys its entries without the embedding model. A change of model there is package 19's.
- The keyword index is loaded at start only. A document another instance upserts later is found by dense search, and by this instance's keyword search only after a restart.
- A tenant deletion that runs while the start is loading documents can bring that tenant's documents back into this process's memory until the next restart. Postgres no longer holds them.
- `.env.example` and README's settings table are still kept by hand. They should be generated from `Settings`.
- `default_strategy` was read by nothing; it is a retired setting since lane tests (2026-12-27).
- Package 11's note on line versions (its "Left for later") is done here.
- A registration removed through one instance stays in the other instances' memory until they restart, as a new registration reaches them only at their next start.
- A tenant's documents that did not fit `INFERROUTE_RAG_WARM_MAX_BYTES` at start are found by keyword search only once they are upserted again. Loading a tenant's index on its first keyword query would cover them.

## Packages 11 and 13 meet 14, 18 and 20: what the merge changed

Built side by side from 720cead, these packages needed more than a textual merge.

- Package 18's `mcp_tools` columns are migration 6 ("MCP grants"), not lines in migration 1, which a database that has it never runs again.
- `GET /v1/health/ready` has a fourth check, `schema`: an instance whose build needs a migration Postgres lacks is not ready (`down: SchemaBehind`) until it is in.
- `keys import-json` carries each plan's and each key's MCP grant.
- The outbox alert read "any bytes waiting for 10 minutes". Since package 11 every row goes through the outbox, so on a busy gateway some row waits at every scrape, and the alert would have paged on a healthy one. UsageOutboxNotDraining now reads the age of the oldest row (over 300 s for 5 minutes). `inferroute_usage_outbox_oldest_row_age_seconds` is measured on disk at each scrape, as `_pending_bytes` is, so it is right while the writer is stuck too, and both count an earlier build's outbox file.
- A ledger Redis lost is rebuilt from usage_log, and since package 11 a row waits in the outbox for a batch first, so a FLUSHALL right after a tenant spent its cap rebuilt it at $0 of $0.048 spent. The existing test for it needs `INFERROUTE_TEST_REDIS_FLUSHABLE=1` and was skipped in package 11's runs. A rebuild now writes this instance's waiting rows first (`routes.spent_on_record`), and refuses the call (503 `limits_unavailable`) when they cannot be written, as when usage_log cannot be read. Another instance's rows of the last batch window (250 ms) are still missed until the nightly reconcile.
- `DELETE /v1/mcp/replicas/{replica_id}` answers 404 `mcp_disabled` with MCP off, as the other MCP routes do (it was a 503, which clients retry).
- Package 11's last review left two low findings, closed here. RC2-01: a pass that found one outbox file held by another pass while Postgres refused the other file's rows reported "busy", so the writer tried again every batch window (28 failing passes in 1.5 s in the probe) instead of after `INFERROUTE_USAGE_WRITER_RETRY_S`; it now says busy only when no write failed. RC2-02: its two unwritten defaults are below.
- `INFERROUTE_BENCH_` names belong to `benchmarks/rerun_routing_quality.sh`, which starts a gateway in its own environment: they do not stop the start.

- Default taken 2026-12-26, owner to confirm: an attempt journal is compacted at the larger of 256 KiB and twice its size after the last compaction.
- Default taken 2026-12-26, owner to confirm: a writer whose pass found another pass holding the replay lock looks again after the batch window, not after `INFERROUTE_USAGE_WRITER_RETRY_S`.
- Default taken 2026-12-26, owner to confirm: after a Redis loss, a budget whose waiting usage rows cannot be written to usage_log is refused (503), not rebuilt from a log known to be short.

## Package 6 (PAY-ONCE): what changed and why

One logical call is now paid for once. Inside the gateway, an attempt a provider may bill was already final (no failover), but the caller could not tell: "the provider took the request and did not answer" was a 504 or 502 `upstream_error`, the same code as "nothing was billed", and meshloop and the OpenAI SDKs retry both by status, so one call could be paid for three times (X-MAYBE-BILLED-CODE). And long calls did not finish: one fixed 120 s read timeout, no deadline for a whole call, a classifier that could hold every `"auto"` call, and streams that went silent while Claude thought (RR-3, PERF-11, G2). This package builds the gateway's side of the billing contract it shares with meshloop, which builds the other side in its own worktree. An earlier builder for this lane was interrupted by a session restart; its uncommitted work was read, its tests run (all green), and it was kept and finished: the gaps below marked "found while finishing" were reproduced and fixed. Every behaviour has a test that fails with the fix taken out and passes once the file is put back byte for byte (34 bite checks).

**The billing signal on every error (X-MAYBE-BILLED-CODE)**

- Every response with a status of 400 or more carries `X-InferRoute-Billed`: `no` (no provider was charged), `maybe` (the request reached a provider and no answer came back: a timeout, a dropped connection, a stream cut off part-way, the deadline passing while the provider had it) or `yes` (a provider charged and the reply was lost: a reply that broke the caller's strict schema, or a gateway failure after the reply arrived). `BilledHeaderMiddleware` (`app/gateway/billing_signal.py`, pure ASGI, outside the request-id middleware) writes it, so a middleware's 401, 413 or 429, a route's error and a crash's 500 all have it.
- Two sources decide it, and the stronger wins: the error itself (`GatewayError.billed`) and the request's own record (`mark_billed`, in the ASGI state every layer shares). The record is what makes a crash after a billed reply a `yes`: the 500 knows nothing of the reply, but the route marked `yes` the moment the provider's reply arrived (chat, `/v1/embeddings`, a RAG upsert's embeddings), and each charged attempt marks `maybe` or `yes` as it is booked.
- The status codes are unchanged (502, 503, 504...), so an older client keeps working. The code says the same thing: `upstream_timeout_maybe_billed` (504), `upstream_disconnected_maybe_billed` (502), `stream_cut_off_maybe_billed` (a stream's error event), and the error object gains `"billed": "maybe"` or `"yes"` (a stream's error event has no header to carry it; a `no` adds no field). A billed reply that must not be used keeps its own code (`schema_validation_failed`...) and says `yes`. "All providers failed" without running the call stays 502 `upstream_error`, billed `no`; when one of the failures was a gateway bug, which cannot say whether its request went out, it is `maybe`.
- A `maybe` or a `yes` also sends `x-should-retry: false`. OpenAI's and Anthropic's servers send that header, their SDKs obey it over the status, and so does meshloop's m0/integration line (CI's pin), so a client that knows nothing of `X-InferRoute-Billed` still does not pay twice. Reproduced first: the OpenAI SDK with its default retries made 3 provider calls for one maybe-billed 504; now 1.
- `/v1/embeddings` and RAG embeddings: a read timeout was a 502 `upstream_error` (nothing billed); it is now a 504 `upstream_timeout_maybe_billed`, and a dropped connection a 502 `upstream_disconnected_maybe_billed`. A chat's retrieval is the exception: its query embedding is not the call the header speaks of, so one that got no answer stays the 502 `upstream_error`, billed `no`, that it was (found in review, SK-P6-2: it said `maybe` and `x-should-retry: false` with no model called and nothing charged).
- The access line has `billed` (the header, or a stream's error event's), and CORS exposes both headers to a browser.

**Long calls finish (RR-3, PERF-11)**

- A deadline for the whole call: `INFERROUTE_REQUEST_DEADLINE_S` (300 s) bounds every failover attempt together, where each attempt used to get a fresh 120 s (`bounded_call`, `app/gateway/call_deadline.py`). A caller may ask for another with `X-Request-Timeout` (seconds), up to `INFERROUTE_REQUEST_DEADLINE_MAX_S` (1800 s): a minutes-long plan call asks for more, or streams. A bad value is the caller's 400 `invalid_value` naming the header, raised before anything is held. When the deadline passes, the attempt in flight is cancelled. If the provider already had it, the adapter reports it as an attempt with no answer (charged its bound, a usage row `attempt:unanswered`, as any unanswered attempt), and the caller gets a 504 `upstream_timeout_maybe_billed`, billed `maybe`, whose message names `X-Request-Timeout`. If nothing was sent, or every request sent came back with an error status (a 503, a 429: no provider bills those), it is a 504 `request_deadline_exceeded`, billed `no`, which a client may retry. A request still in doubt is never `no`: a cut while one that went out has not come back with an error status, and no attempt was booked for it, is still a `maybe` (logged as a WARNING, since it is a call the books may not have charged). A stream is held to the deadline until its reply starts.
- Timeouts per provider and per model: `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S` (10), `INFERROUTE_UPSTREAM_READ_TIMEOUT_S` (120, the longest wait for the next byte) and `INFERROUTE_UPSTREAM_READ_TIMEOUTS`, as `openai=300,openai/o3*=900` (`app/resilience/timeouts.py`): a provider's own, or a provider and model glob, the first matching glob first. A malformed entry stops the gateway at startup, naming it. The OpenAI and Claude adapters pick the read timeout per call from the model sent, so a reasoning model asked for a plain reply can wait longer without every model waiting as long. The deadline bounds them all.
- When the client leaves (a plain call). Before, the gateway never noticed. Now a watcher on the request's receive channel sees the disconnect. A call that has not sent a request to any provider yet is cancelled: nothing was sent, so nothing is billed, and the hold and quota are given back (the access line says 499 `client_closed_request`). A call whose request has gone out is finished, still bounded by its deadline, and billed from the usage the provider reports: the provider bills it whether anyone reads the answer, so cancelling would save nothing and leave the bill unknown, charged at its bound. "Gone out" comes from the connection's own history (`Exchange` records when httpcore starts writing the request; `app/resilience/call_progress.py`). `INFERROUTE_FINISH_AFTER_CLIENT_LEAVES=false` cancels instead.
- The classifier (PERF-11): an `"auto"` call the heuristic cannot settle waited on the Groq classifier with the adapter's default timeouts and no bound of its own. Its adapter now has `INFERROUTE_CLASSIFIER_TIMEOUT_S` (2 s) for connect and read, and the whole classification gets the same in all (found while finishing: the adapter's timeouts bound each wait for a byte, not the call, and a reproduction with a classifier that never answered held the call until the test gave up). Past it the call goes on as `medium`, the heuristic's fallback, with a WARNING line.
- Two counters: `inferroute_request_deadline_exceeded_total{billed}` and `inferroute_client_disconnects_total{outcome}` (`cancelled` or `finished`).

**Streams (G2)**

- One task reads the provider's stream and the response body takes its events from a short queue. While no event comes, the body writes an SSE comment, `: keep-alive`, every `INFERROUTE_STREAM_KEEPALIVE_S` (15 s; 0 sends none), so a proxy that closes idle connections (often after 60 s) does not cut a stream while Claude thinks or writes a tool call. Every SSE client skips comment lines; the official OpenAI SDK reads such a stream unchanged (tested).
- A stream may run `INFERROUTE_STREAM_MAX_S` (1800 s) from when the gateway began it. Past it the gateway ends it with an error event, `stream_cut_off_maybe_billed`, billed `maybe`; the provider's breaker is not charged for the gateway's own limit.
- A client that leaves mid-stream no longer ends the provider's stream. The reader finishes it in the background and the stream is settled from the reply's own usage, where it used to be an estimate from the bytes relayed (with `finish_after_client_leaves` off, the old behaviour). At shutdown, those still finishing get `INFERROUTE_FINISHING_STREAMS_GRACE_S` (10 s) to end, then are ended and settle with what they know; this runs first, before the provider clients, Redis and Postgres close (`drain_finishing_streams`).
- Found while finishing: a gateway bug in the stream's body (a chunk that failed to format) was taken for a client that left, so the provider's stream was read on in the background and the books stayed open until the provider finished. The body now records that it ended by itself, the reader is stopped, the provider's stream closed and the stream settled at once.
- Found while finishing: the watcher for a client that leaves, if reading the receive channel failed, turned the deadline's 504 into a crash's 500. A failed watcher is now logged and the deadline decides.

**Found in review (follow-up fix)**

- SK-P6-1: a deadline that passed after the provider's reply had come back threw the reply away and answered 504 `request_deadline_exceeded`, billed `no`, "nothing was sent", with nothing charged, so a client that retried paid twice. Reproduced with a real adapter and server that answered at once, and the breaker's success record held for 2 s against an `X-Request-Timeout` of 0.5. `FailoverChain.execute` now records an attempt's success, and gives back its in-flight slot, shielded from a cancel: the reply is in hand (a stream's has started, and holds a connection), so the cancel reaches the caller's next wait instead, where the cache write reports a cancelled reply as billed (`cancelled_after_reply`, package 2), or, with no wait left, the reply is served and charged. Under it, `bounded_call` reads the call's progress: a cut after a request went out is a `maybe` even when no attempt was booked, never "nothing was sent" (the 499 for a client that left too).
- SK-P6-2: a chat with a `namespace` whose query embedding timed out or dropped said `maybe` and `x-should-retry: false`, though no model was called and nothing was charged; meshloop would pause the run over it. A chat's retrieval now turns an embedding that got no answer into the 502 `upstream_error`, billed `no`, it was before; `/v1/rag/query` and `/v1/embeddings`, where the embedding is the call, keep the `maybe`.
- The access line's `cause` can be `deadline`; package 10's fixed list above now names it.

**Found in review (second follow-up)**

- RC1-P6-1: on the Claude path, the deadline (or a client that left, with `finish_after_client_leaves` off) could land while the SDK closed the reply's stream, after `complete()` already had the final message Claude billed. The cancel left the adapter and nobody reported the reply: a 504 `maybe` with nothing charged and no usage row (reproduced with a real `AnthropicAdapter`, a loopback server that answered at once, the close held 1 s and `X-Request-Timeout: 0.4`). The close in `_message_stream` (`app/adapters/anthropic.py`) now runs shielded and bounded (`_CLOSE_WAIT_S`, 5 s, then left to the connection pool with a WARNING), the same rule as `FailoverChain`'s bookkeeping: the cancel reaches the caller's next wait, where the reply is accounted for, or the reply is served and charged. Now: 200, charged, one `direct` row.
- RC1-P6-2: the floor under SK-P6-1 read "a request of this call ever went out", so a provider that answered a plain 503 (billed nothing), then a failover whose next provider was still connecting when the deadline passed, said `maybe` and `x-should-retry: false`: meshloop would pause or fail a run it could have retried for free (reproduced with a real `OpenAIAdapter` over loopback). `CallProgress` now counts the requests still in doubt (`in_doubt`, `app/resilience/call_progress.py`): one is in doubt from the moment httpcore starts writing it, and stops being so when its answer's head carries a status of 400 or more, its answer is not HTTP, or the server closed a kept connection without reading it and it was sent again (`app/adapters/exchange.py`). A reply that came back (a 200) stays in doubt: the provider billed it, and only an attempt on the books clears the floor. The floor reads `in_doubt`; "went out at all" (`sent`) still decides the rule for a client that leaves. Now: 504 `request_deadline_exceeded`, billed `no`, no `x-should-retry`.
- RC1-P6-3: the shield on the retry-budget release (SK-P6-1) had no test of its own: taking it out left every test green. The after-reply test now runs with a slow retry-budget release as well as a slow breaker record, and fails without that shield.

**What happens after a 504: the contract (part of Q-07)**

- `tests/contract/test_meshloop_contract.py` runs real meshloop through the real app with a provider that times out. Whatever the meshloop under test does, every reply it got is a 504 with `X-InferRoute-Billed: maybe`, `x-should-retry: false` and the code `upstream_timeout_maybe_billed`; no attempt went to a second provider or out again; each is on the tenant's books. A second test pins the contract's other half, that meshloop then makes no second paid attempt: a strict xfail on a meshloop that reads neither header (agent-mesh's master today, which this checkout imports), a plain test on one that reads either (it passes against meshloop-m0). A third pins that a 502 billed `no` is still retried and the retry answers.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: the header and codes are as in the shared billing contract (`X-InferRoute-Billed: no | maybe | yes`; statuses unchanged; `upstream_timeout_maybe_billed`, `upstream_disconnected_maybe_billed`, `stream_cut_off_maybe_billed`), and the error object carries `billed` when it is not `no`.
- Default taken 2026-12-26, owner to confirm: a `maybe` or a `yes` also sends `x-should-retry: false`, so the OpenAI and Anthropic SDKs, and meshloop before it reads the new header, stop retrying those calls. A client that wants to pay again asks again itself.
- Default taken 2026-12-26, owner to confirm: the request deadline is a setting, 300 s, bounding every attempt of one call; a caller may ask for up to 1800 s with `X-Request-Timeout`. Per-provider and per-model read timeouts are one setting (`INFERROUTE_UPSTREAM_READ_TIMEOUTS`), not a field in the model catalog: the catalog is code, and a timeout is an operator's choice.
- Default taken 2026-12-26, owner to confirm: when the client leaves, a call already sent to a provider is finished in the background (bounded by its deadline; a stream by `STREAM_MAX_S`) and billed from its real usage; a call not yet sent is cancelled. "Sent" is per call: after a first attempt went out and failed, a client that leaves while the next one waits for a connection lets it finish.
- Default taken 2026-12-26, owner to confirm: a stream sends an SSE comment every 15 s while no data flows, and runs at most 1800 s; at shutdown, streams finishing after their clients left get 10 s.
- Default taken 2026-12-26, owner to confirm: the `"auto"` classifier gets 2 s in all, then the call goes on as `medium`.
- Default taken 2026-12-26, owner to confirm: `X-InferRoute-Billed` speaks of the model call. A chat with a `namespace` whose retrieval embedding was billed, and whose provider then failed without running the call, says `no`: the embedding is charged on its own `rag:query` row, and a retry is answered by the RAG cache. A chat whose retrieval embedding got no answer says `no` too (a 502 `upstream_error`): no model was called, and the embedding's hold is given back. (Since lane flow that embedding is booked on a row of its own; the header still says `no`.)
- Default taken 2026-12-26, owner to confirm: a call cut off (by its deadline, or a client that left with `finish_after_client_leaves` off) while any request it sent is still in doubt says at least `maybe`, even when no attempt was booked for it. A request stops being in doubt only when its answer shows no provider billed it (a status of 400 or more, an answer that is not HTTP, a kept connection closed unread); a 200 stays in doubt until its attempt is on the books. A transport that reports no steps (a test's `MockTransport`) marks nothing sent, as before.
- Default taken 2026-12-26, owner to confirm: once a provider's reply is in hand, the gateway's bookkeeping around it (the breaker's success record, the retry-budget slot given back, the Claude SDK closing the reply's stream) runs shielded from a cancel, so a deadline or a client that leaves during it cannot drop a reply the provider billed. The reply is then served, or charged as `cancelled_after_reply` at the next wait, even though the deadline has passed: a reply a few hundred milliseconds late beats one paid for and thrown away. Each shielded step must bound its own I/O: the Claude close has 5 s; the breaker and the retry budget are in memory today, and a shared breaker added later (Redis, say) must carry its own timeout, or a stuck one would hold calls past their deadline.
- Default taken 2026-12-26, owner to confirm: a client that left before anything was sent is logged as a 499 `client_closed_request` (nginx's status for it; nobody reads the reply), cause `client_closed`; a deadline that passed before any provider had the call is cause `deadline`, a new value in package 10's fixed list.

**Left for later**

- The optional Idempotency-Key (a short-lived result store, so a retried `maybe` could be answered with the first call's reply) is not built, as asked.
- An embeddings call that timed out (`/v1/embeddings`, `/v1/rag/query`, a RAG upsert) is now billed `maybe`, but the tenant's hold is still given back whole and no usage row is written, as before. The `maybe` is true there (the embeddings API may have billed the gateway's key) and is what keeps a client from paying twice; the hold given back costs the gateway the embedding, a fraction of a cent, never the tenant twice. Charging it as chat's unanswered attempts are needs the embeddings path to report attempts the same way. (Done in lane flow.) A chat's retrieval no longer says `maybe` for it (SK-P6-2).
- `/v1/rag/query` and a RAG upsert whose store failed after the embedding was billed: the upsert marks `yes`; the query, whose embedding and search run as one step, says `no`. (Done in lane flow: `yes`, and charged.)
- The plan's "each attempt gets what is left of the deadline" is met by cancelling: the deadline cuts off whatever attempt runs when it passes. Each attempt's read timeout is still its own, so a read timeout shorter than what is left ends that attempt first (a 504 billed `maybe`, as before).
- meshloop's side of the contract (not retrying `maybe` and `yes`, and pausing the run) is built in meshloop's own worktree; this suite's strict xfail turns into a plain test once the checkout it imports reads either header.

**For the lead, when merging**

- Files of other packages touched: `app/main.py` (the `BilledHeaderMiddleware` outside the request-id middleware; the adapters' timeouts; `_classifier_adapter`; the first shutdown step; `anthropic_options` typed and `_shutdown`'s steps typed `Callable | Any`, which drops four mypy baseline entries); `app/gateway/middleware.py` (two exposed CORS headers); `app/gateway/errors.py` (`billed`, the new codes, `from_stream_failure`); `app/gateway/routes.py` (`mark_billed` at three places, `bounded_call` around the chat and stream calls, `_classify`'s bound); `app/gateway/streaming.py` (the reader, the keep-alive, the background finish); `app/adapters/openai.py`, `app/adapters/anthropic.py` and `app/adapters/vllm.py` (timeouts per model; `connect_timeout` and `read_timeout` typed float); `app/adapters/exchange.py` (`request_went_out()`, and a request's doubt cleared by an error status, an unreadable answer or an unread close; `note_resent` takes the exchange); `app/resilience/failover.py` (the success record and the retry-budget release shielded); `app/adapters/anthropic.py` also closes the reply's stream shielded and bounded, and has a module logger; `app/rag/embeddings.py`; `app/observability/access_log.py` and `metrics.py`; `app/resilience/billable_attempts.py` (`collected_attempts`); `app/core/config.py` (ten settings).
- `ci/mypy-baseline.txt` is unchanged and lint has no new error; ten recorded entries no longer occur (the float timeouts and the `_shutdown` typing), so `python ci/mypy_baseline.py --write` drops them when convenient.
- When meshloop's side of the contract lands in the agent-mesh checkout the suite imports, `test_after_a_504_that_may_be_billed_meshloop_does_not_pay_for_the_call_again` runs as a plain test by itself; when CI's pin moves past a meshloop that reads the header, nothing needs editing.
- No package added, so no `make lock`. Copy the new settings into `.env.example`.

## After package 6: what its last review left, and one older bug

- A stream that finished got no access line, and no `inferroute_http_responses_total` or duration sample: its outcome noted `error_status` None, and working out the cause compared None with 400. The middleware logged "Writing the access line failed" and went on, so every healthy stream was missing from the request counts and error ratios. Older than package 6 (it was there at fa0918a).
- RC2-P6-1: a request closed unread on a second stale connection stayed in doubt, so a deadline that cut the failover after it said `maybe` although nothing had run. Each unread close now clears the doubt (`note_unread`).
- RC2-P6-2: the `request_deadline_exceeded` message said "nothing was sent" also when a provider had answered the request with an error. It now says no provider ran the call.
- `finishing_streams_grace_s` and package 11's `shutdown_step_timeout_s` are both 10 s, so the step's limit could cut the drain off before it settled the streams it ended. That step's limit is now the two together.

## Package 21 (TESTS-THAT-BITE): what changed and why

The suite now fails when a claim breaks. Five parts, in the plan's order: a chaos suite for every row of README's error and outage tables (RR-8), mutation testing on the money and tenancy code (Q-03), two gateway processes on shared stores and an upgrade from the previous commit, golden replies meshloop's tests can replay (Q-07), and a fake clock in place of real sleeps (Q-13). Every gap the builder found was a rule the tests did not pin, not a wrong answer; one found in the second review was a wrong answer, and is the lane's only change under `app/` (a Redis breaker per server, not per client: below). An earlier builder of this lane was cut off by a session restart; its work was kept, checked test by test, and finished (what changed in it is said below). Each new test was proven with the lane's bite check, a planted bug that must fail it, then the file restored byte for byte: 27 bite checks, every one biting, on top of the mutation run itself (882 planted bugs), 9 more after a skeptic's review, and 7 more after the second (below).

**RR-8: every row of the error and outage tables, broken on purpose (`tests/chaos/`)**

- `test_error_table.py` reads README's error table from README.md and has one test per row (`@proves(status, codes)`), each driving the assembled app (every middleware, the routes, the error handlers) into the row's condition and asserting the status, `error.code` and the `Retry-After` the row promises, and that a status a client does not retry carries none. A row added to README without a test, or a test left for a row that is gone, fails `test_every_row_of_the_readme_error_table_has_its_test`. The faults are real where it matters: the provider rows run the real `OpenAIAdapter` against a provider on a 127.0.0.1 socket (`tests/chaos/faults.py`), so a timeout is httpx's read timeout firing and a stream cut off is a connection closed inside a chunked body, or the real `AnthropicAdapter` on the official SDK with canned Claude replies.
- README gained an **Outages** table (8 rows) and `test_outage_table.py` proves each the same way: Redis down (a port nothing listens on), hung (a socket that accepts and never answers, and on the suite's own Redis, `CLIENT PAUSE` then the breaker's cooldown), flushed (`FLUSHALL`: the cap still holds at the spend usage_log has), Postgres down (rows wait in the outbox and are written once when it is back; the Postgres key store serves a key cached in the last 30 s and refuses another with 503 `key_registry_unavailable`), Postgres slow (a table held locked: the reply does not wait, and its row is written once the lock goes), a provider erroring (502s, then the breaker's 503 `no_provider_available` with nothing sent, then one trial call closes it), timing out (504, not sent to another provider, charged its bound, a usage row of unknown cost) and cutting a stream off (an error event, no `[DONE]`, never sent again, charged and recorded).
- Found by it: README's 400 row said `invalid_value` for a forced `tool_choice`, a conversation that does not start with a user turn and a prefill. The gateway answers `unsupported_value` for those three, as OpenAI does for a value it does not support; `invalid_value` stays for a JSON schema that cannot be enforced. The row now says both.
- Fixed in the earlier builder's work: the hung-Redis test asserted only that eleven requests took under 2 s, and a bite that disabled the breaker's open check had passed it once (its half-open path still slowed things a little). It now also asserts that the hung Redis saw exactly the breaker's 3 connections (25 with the check removed).
- 69 tests in about 8 s, the slowest row 2.2 s: they run in the normal services job. Its Redis is the job's own, so CI now sets `INFERROUTE_TEST_REDIS_FLUSHABLE=1` there, and the suites that `FLUSHALL`, flush scripts or pause the server run in CI (`make test-chaos` runs them alone). Before, the job turned every skip into a failure but left the flag unset, so the two FLUSHALL tests already in the suite (`tests/budget/test_rebuild_postgres.py`, `tests/ratelimit/test_limits_after_redis_restart.py`) would have failed it.
- The rows check today's wire. Once package 6's `X-InferRoute-Billed` lands, `expect()` in `tests/chaos/faults.py` should assert it per row too (see Left for later).

**Q-03: mutation testing on the money and tenancy code (`ci/mutate.py`, nightly)**

- A small tool of our own plants one bug at a time in a target module and runs that module's tests in a copy of the tree, stopping at the first failure: a comparison flipped (`<` to `<=`, `==` to `!=`), `+` to `-`, `and` to `or`, a `not` dropped, an `if` negated, a number moved by one, `True` to `False`, `min` to `max`, a call statement removed, and an operator flipped inside the Lua the module sends to Redis (the ledger, the quota and the buckets count in Lua, which neither mutmut nor cosmic-ray reaches). Calls on a logger or on a metric the module imports from `app.observability.metrics`, docstrings, f-string messages and Lua comments are left alone; a call is quiet by what it is called on, not by its method's name (see the follow-up below). Each worker runs on a Redis database of its own and never `FLUSHALL`s (so nothing that does may run beside it: a `FLUSHALL` empties every database). The report names, for each mutant, the first test that failed on it, so a kill by a test that has nothing to do with the planted bug shows: one run killed a `zip(strict=...)` change that cannot alter anything, which points at a test that is timing-sensitive on a loaded machine. A mutant's id names its function, not its line, so `tests/mutation/equivalent.json` keeps naming it after edits elsewhere in the file.
- Targets: `app/budget/` (estimate, hold, ledger, rebuild), `app/ratelimit/` (quota, token_bucket, outage), `app/gateway/tenancy.py` and `access.py`, and `app/auth/authenticator.py` and `keys.py` (a key's expiry, revocation, model allowlist and a plan's limits).
- The bar: at least 90% killed, and every survivor listed in `tests/mutation/equivalent.json` with why it changes nothing a caller or a bill can see. An unlisted survivor fails the run whatever the score, so new money code without a test that pins it fails the nightly job. `tests/test_mutate_tool.py` checks the tool: what it plants and skips, that ids survive an edit, the verdict, and that each listed survivor is still a mutant it plants (a stale entry fails).
- Two functions are not mutated: `QuotaEnforcer.check` and `.consume`. Nothing in `app/` calls them since `reserve()` replaced them; tests use them to read and fill a scope. `UNCALLED` in the tool names them with why, and every run fails if code in `app/` calls one again.
- Result: the first full run planted 912 mutants and killed 768 (84.2%). The survivors were real gaps: nothing pinned when a token quota resets (midnight, the 1st, New Year's Eve), the numbers a 429 `quota_exceeded` carries, a call that exactly fills the month, a hold given back for an in-flight count Redis lost (a key would have been written with no TTL), the counters a settle writes after Redis lost them, the throttle window's last second and its address-table bound, a wrong provisioning token counting against its address, a cached provisioning token's TTL and `forget()`, a JSON object or a number where a list or a tenant prefix belongs (a bug there would answer the number with a 500), the outage choices and a $0 cap in a plan, the tenant id's derivation (a change would start every tenant afresh), the nightly reconcile's loop, its per-row rounding tolerance and the 1st of the month, and the in-process counters' recency and Retry-After rounding. Each is pinned by a test now (`tests/ratelimit/test_quota_edges.py`, `test_outage_edges.py`, `tests/auth/test_auth_edges.py`, `test_key_validation_edges.py`, `tests/budget/test_reconcile_edges.py`, `test_estimate_exact.py`, `test_hold_edges.py`, `test_ledger_edges.py`, `test_rebuild_postgres.py`, `tests/gateway/test_tenant_ids_are_stable.py`). The final run: 882 mutants, 842 killed (95.5%), 40 listed as equivalent, none unlisted; every module was at 90% or more (authenticator, keys, access, tenancy and token_bucket 100%, hold 99%, estimate 98%, outage 96%, ledger and quota 91%, rebuild 90%). After the follow-up below the tool plants 888: 846 killed (95.3%), 42 listed, none unlisted; quota 91%, rebuild 88% (58 of 66, its two new survivors being the reconcile lock's lifetime). It ran in two parts: something outside this lane stopped the full run with a signal at 725 of 882, after every module up to `app/gateway/access.py` had finished, and the stores were briefly down then, so `app/auth/` and `app/ratelimit/outage.py` ran again on their own once they were back. A run of those two with no Redis or Postgres let two more through, a rotated key's deadline (`min` to `max`: rotating would extend a key that was to expire sooner) and a settle after Redis answered again (a missing count read as 1); only the services suites caught them, so plain tests pin both now. One `zip(strict=...)` change in the in-process counters, killed in two earlier runs by a test that cannot see it, survived this one and is listed: both arguments are always (daily, monthly) pairs. The 40 listed survivors are of four kinds: Lua loop bounds and millisecond boundaries on Redis's own clock that no outcome depends on, defaults no caller leaves unset, rounding below a nano-dollar, and tuning values (timeouts, memory bounds, how long a refusal for calls in flight waits) that a test would only restate.
- `.github/workflows/nightly.yml` runs it each night (02:17 UTC, and by hand), with the smoke tests below, and keeps the report as an artifact. `make mutate` runs it here.

**Two gateway processes, and an upgrade (`tests/smoke/`, nightly)**

- `test_two_workers.py` starts two real gateway processes at once (they also race the schema migration) on random 127.0.0.1 ports, sharing one Redis and one Postgres, with a stub provider on a thread. Calls alternate between them: a USD cap refuses at one shared ledger's total, a rate limit allows one bucket's worth across both, every served call leaves one usage row with an id of its own, and a key issued on one works on the other at once. A ledger or a bucket kept per process fails it (both bite checks did).
- `test_upgrade.py` takes the previous commit (`INFERROUTE_UPGRADE_FROM`, by default `HEAD~1`) with `git archive`, starts it against a schema today's release migrated while today's still runs (the hour of a rolling deploy), and both serve each other's keys and write rows the other reads; then the previous release makes a database and today's upgrades it in place. A NOT NULL column without a default that today's release writes, the classic rolling-deploy mistake, fails both tests.
- They start real processes, so they are marked `nightly` and deselected unless `INFERROUTE_TEST_NIGHTLY=1` or `pytest --nightly` (`tests/nightly.py`): deselected, not skipped, because a skip fails the services job. The nightly job checks out the whole history. `make test-nightly` runs them here (35 s).

**Q-07: golden replies (`tests/contract/golden/`)**

- 19 files, one per reply a client must tell apart: a completion, one with a tool call, a stream with its usage chunk and `[DONE]`, a stream cut off (a 200, an error event, no `[DONE]`), and each error class (400, 401, 402, 403, 404, 413, 429 rate and quota, 500, 502 upstream and schema, 503 overloaded, limits, gateway full, 504). Each holds the request, the status, the headers a client acts on (`content-type`, `retry-after`, `x-inferroute-billed` once sent), the body or the stream's events with ids and times replaced by placeholders, and `client_should`: `use`, `retry` or `not retry`. `test_golden_replies.py` fails when today's gateway answers differently from a file; `make golden` records them again after a change made on purpose.
- Added in this lane: `client_should` must follow from the wire alone (the status, `Retry-After` and `X-InferRoute-Billed`), never the message, or meshloop's replay would learn a rule the wire does not carry. Two files say `not retry` for a status a client retries (the 502 for a billed reply that broke the schema, the 504 the provider may still bill); only package 6's header can tell a client that, so those two are strict xfails today. When the header lands and the files are recorded again, they pass, strict mode fails them, and the markers go. Once any error file carries the header, every one must.
- The meshloop side (a test that replays each file through `OpenAICompatible` and checks it does what `client_should` says) is in the lane's notes for the meshloop builder.

**Q-13: a fake clock in place of sleeps**

- `tests/fake_clock.py`: a clock that moves only when a test moves it. The circuit breaker's half-open tests and its gauge test now pass it as `clock=` instead of sleeping 1.1 s each or patching `time.time` for the whole process, and the shadow-traffic test waits on an event instead of 2.5 s of sleeps. The shadow test is also stricter: its provider cannot answer until after `maybe_shadow` returns, so a `maybe_shadow` that awaited the call would hang and fail (5 s timeout) where before it only took 2 s longer. About 6 s off the suite.

**After the skeptic's review: four gaps, each reproduced, then closed**

- The 408 row did not pin its code. `test_408_a_writes_body_arrives_after_the_write_deadline` was the one row that did not go through `expect()`: the slow ASGI client it uses (`HeldBody`, `tests/gateway/test_write_deadline.py`) threw the response body away, so the test read the status and `Retry-After` only. Renaming the 408's code to `write_deadline_exceeded` passed the whole suite with services (2782 passed). `HeldBody` now keeps the body the app sends and gives it back as an httpx response, the chaos row runs `expect(..., 408, "request_timeout", 1)` like every other row (status, code, detail and `Retry-After`), and the write-deadline suite's own 408 test checks the code too. The same rename now fails both.
- README's "Redis hung" row promised each answer within the 1 s command timeout. Before the breaker opens, a request waits one timeout per Redis step it takes, and one request takes up to three (the rate limit, the token quota's reserve, then the USD cap's hold or the quota's settle): 0.62 s at a 0.2 s timeout, three connections, so about 3 s at the shipped 1 s. The test only bounded eleven requests' total. The row now says what happens (about 3 s at most, then nothing waits until the cooldown ends), `test_redis_hung` bounds each request (none over three timeouts; only the requests that met the breaker's three failures take a timeout's time; the second review turned this into connection counts, below), and a new test, with the breaker held shut, checks for three plans that one request takes at most three Redis steps, so a fourth step added to the request path fails it (a planted extra rate-limit call did) instead of quietly making the README wrong.
- The smoke and upgrade bite checks bit without running a test. `tests/smoke` is deselected unless the run asks for it; when every test is deselected pytest exits 5, and the lane's bite check reads any non-zero exit as "the tests failed", so the three specs reported a bite with nothing run unless the caller's shell had exported `INFERROUTE_TEST_NIGHTLY=1`. `pytest --nightly` now asks for them on the command line (`tests/nightly.py`; `tests/test_nightly_selection.py` checks both ways), the three specs pass it, and the lane checks them with a stricter wrapper that needs a test that ran and failed. Run so, all three bite for real (1, 1 and 2 tests failing), and the old spec without the option is reported as not biting.
- The mutation tool skipped money calls by their method's name. Its quiet list matched `.observe`, `.set`, `.inc` and the like on any receiver, so the calls that seed the in-process quota counters from Redis's last word (`self._local.observe(...)` in `QuotaEnforcer.reserve`) got no "drop the call" mutant, and the nightly reconcile's lock (`self._redis.set(lock, "1", nx=True, ex=2 * 86_400)`) got no argument mutants. A call is now quiet only when its chain starts at a logger or at a metric the module imports from `app.observability.metrics`. That plants six more mutants: four are killed by tests already there (both dropped `observe` calls, `nx=False`, and `2 / 86_400`), and two change only the lock's lifetime (three days, or two days and a second), which are listed as equivalent: the lock is named for its date, so the next night takes a new key whatever the old one's TTL. `tests/test_mutate_tool.py` checks that a call is judged by its receiver.

**After the second review: the hung-Redis row in the shipped wiring, and the stopwatch**

- README's "Redis hung" row (about 3 s at most, nothing waits once the breaker has opened) held only where the caches were off, and the chaos tests wired only the limits. In the shipped wiring (`app/main.py`) the exact cache is on, and its client (and the classifier's) uses `INFERROUTE_REDIS_URL`, the same Redis as the limits unless `INFERROUTE_LEDGER_REDIS_URL` is set, each with a breaker of its own. A request reads the cache before the call and writes it after, so on a hung Redis the first request waited five timeouts (the rate limit, the quota's reserve, the cache's read, its write, the quota's settle: 1.02 s at a 0.2 s timeout, six connections, so about 5 s at the shipped 1 s), and the second waited one more for the cache's breaker; model `auto` added the classifier's. A wrong answer, so the code changed rather than the row: the breaker is now one per Redis server (`RedisBreakers` in `app/core/redis_store.py`; the lifespan makes one and builds every client with it), so failures add up wherever they happen. The first request now waits three timeouts (the rate limit, the quota, the cache's read; the write and the settle are refused at once) and no later one waits: three connections in all. Each client keeps its own pool, so cache traffic still cannot take the connections a cap is checked with (PERF-06). A server is its host and port, or its Unix socket; the database number and the user do not count, since a server that hangs hangs for all. A registry is not global: each start of the app (each test) begins with every breaker shut. `inferroute_redis_breaker_open` keeps one series per client (`ledger`, `classifier`, `cache`), and each shows its server's breaker.
- What a caller can see: on one Redis, a cache command that times out now counts toward the breaker that also refuses capped tenants (503 `limits_unavailable`). In effect it did before too: a Redis that does not answer the cache in 1 s does not answer the limits either. A ledger Redis of its own keeps a breaker of its own.
- Tests: `test_redis_hung_with_the_caches_on_it_as_the_gateway_wires_them` (the clients built by `app/main.py`'s own helpers, a `CachePipeline` on the same hung server, six requests: three connections on the first, none after); `tests/test_lifespan_redis_breakers.py` (the real lifespan: the ledger, the classifier and the cache share one breaker, a ledger Redis of its own has its own, a restart starts shut); and `tests/core/test_redis_store.py` (one server shared whatever the database or user, another port, host or socket apart, no sharing without or across registries, the gauge for every client, and an answer on any client closes it). Bites: a breaker per client again, the lifespan leaving the registry out for the cache or the classifier, the helper dropping it, a server keyed without its port, and the gauge shown for the first client only: each fails them.
- The per-request stopwatch in `test_redis_hung` and the step test (three timeouts plus 0.15 s; later requests under half a timeout) failed once on a loaded machine (0.88 s against 0.75 s) while its connection count was right. Each timed-out command drops its connection, so the connections the hung server took count the waits exactly: `test_redis_hung` now checks that the eleven requests opened the breaker's three connections in all, only the first requests opened any, and none more than three; a cooldown planted at 0.05 s fails it. The stopwatch stays as a loose check (under four timeouts a request). The hung tests passed 4 runs of 4 with six CPU-bound processes beside them.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: mutation testing uses a small tool of our own (`ci/mutate.py`), not mutmut or cosmic-ray: neither mutates the Lua the money code runs in Redis, and neither gives each worker its own Redis database. No new dependency.
- Default taken 2026-12-26, owner to confirm: the bar is 90% killed on `app/budget`, the quota, token bucket and outage code, `app/gateway/tenancy.py` and `access.py`, `app/auth/authenticator.py` and `app/auth/keys.py` (added: it holds a key's expiry, the allowlist match and a plan's limits), nightly in CI.
- Default taken 2026-12-26, owner to confirm: functions with no caller in `app/` are not mutated (`UNCALLED`, checked each run), and tuning values are listed as accepted survivors rather than pinned by tests that restate the constant.
- Default taken 2026-12-26, owner to confirm: the chaos suite runs in the normal services job (no row needs 5 s); the two-process and upgrade tests run nightly, at 02:17 UTC, against `HEAD~1`.
- Default taken 2026-12-26, owner to confirm: a golden file's `client_should` is derived from the status, `Retry-After` and `X-InferRoute-Billed` only; the two files that need package 6's header are strict xfails until it lands.
- Default taken 2026-12-26, owner to confirm: the Redis breaker is one per Redis server, shared by every client of it (the limits, the caches, the classifier's cache), so a hung Redis costs a request at most `INFERROUTE_REDIS_BREAKER_FAILURES` timeouts in all (about 3 s). A request still asks Redis after its own first failure until the breaker opens (stopping at once would be a per-request rule on top). The lane's one change under `app/`.
- Default taken 2026-12-26, owner to confirm: the reconcile lock's lifetime (2 days) is a tuning value, its two mutants listed as equivalent, not pinned by a test that restates it; the mutation bar stays on the total (95.3%), with `app/budget/rebuild.py` at 88% on its own.

**Left for later**

- When package 6 merges: run `make golden` (the 502 and 504 files gain `X-InferRoute-Billed`, and the 504's code becomes `upstream_timeout_maybe_billed`, so its case is renamed), remove the two strict xfails in `tests/contract/test_golden_replies.py`, and have `expect()` in `tests/chaos/faults.py` assert the header on each row.
- `QuotaEnforcer.check` and `.consume` have no caller in `app/`: delete them or move them into the tests' helpers, and drop them from `UNCALLED`.
- Eight test modules keep a `Clock` class of their own (`tests/auth`, `tests/resilience`, `tests/core/test_redis_store.py`, ...); they could all use `tests/fake_clock.py`. Left alone while other lanes edit those files.
- The slowest tests left wait on real timeouts in another process or in Postgres (`tests/test_entrypoint.py`'s SIGTERM test, 6 s; the two migration lock tests, 5 s each): a fake clock cannot reach them.
- `QuotaEnforcer._result` computes a `reset_at` nothing reads (a refusal's comes from `_refusal`); harmless, listed as equivalent.

### After its last review: what counts as an answer from Redis

- **A slow reply is an answer** (`app/core/redis_store.py`). A cache read of many megabytes can outlast the socket timeout on a healthy Redis. Since the limits and the caches share a breaker, three such reads refused every capped tenant for a cooldown. A command that times out while its reply is arriving still fails, but the breaker takes it as an answer.
- **A greeting is not.** A timed-out command drops its connection, so the next one connects again, and the handshake's replies cleared the failure count each time. Behind a proxy that greets for a hung Redis the breaker never opened. The handshake's replies count for nothing now.
- **An error reply is an answer after the cooldown too.** A restarted Redis answers the first script call `NOSCRIPT`. That reply now closes the breaker, so the client's next command, which loads the script, goes through.
- `tests/core/test_redis_store.py` has a test for each, and each fails when its line is taken out.

### Mutation testing on the merged code

Packages 11, 13, 17 and 18 changed five of the mutated modules after package 21 was built. On the merged code 23 planted bugs in them survived unlisted. Tests elsewhere already caught 7, so `ci/mutate.py` now runs those files too. New tests in `tests/auth/test_unknown_key_flood.py` and `tests/gateway/test_upstream_identity.py` catch 13, and 3 change nothing and are in `equivalent.json` with why.

One was a fault, not a gap: a key lookup that failed after its caller had left was logged as an unhandled error on Python 3.14, where `asyncio.shield` reports it. `Authenticator._lookup` waits for the shared lookup instead.

## Lane flow: streams, embeddings and the disk (what changed and why)

**A stream its client left keeps its in-flight place**

- Before: hanging up freed the tenant's place at once, while the gateway read the provider's stream to its end in the background to learn the usage. A tenant limited to 2 calls held 100 provider streams, and another tenant's call got a 503 after 5 s.
- Now the place is given back when the provider's stream ends, however it ends. That holds for the tenant's, the key's and the gateway's count, and for the calls-in-flight gauge. The same probe ends with 2 provider streams, 110 refusals (429), and the other tenant served at once.
- `CallPlace` (`app/resilience/in_flight.py`) counts who still needs the place; the last one to let go gives it back.

**A stream that ends early is billed for its input too**

- Before: OpenAI's wire format reports usage only at the end, so a stream that broke off, was left past its grace, or was cut by a shutdown was booked with 0 input tokens. A prompt of about 88,000 tokens cost $0.000072.
- Now, when the provider has not said, the input is estimated from the request the provider got (retrieved context included), at 4 bytes a token plus a few for each message. The row says `cost_status: estimated`, and the budget, the quota, the metrics and the trace use the same figure. The same prompt is booked as 99,007 tokens.
- An image in that prompt is counted as a typical one: 85 tokens at `detail: low`, else 765 (OpenAI's gpt-4o price for a 1024 x 1024 image); gpt-4o-mini has its own, larger figures. The first version of this change used the most any image can bill, so a one-pixel image on gpt-4.1 was booked at 48,169 tokens.
- The estimate counts the text itself (`app/gateway/input_estimate.py`) and takes nothing from the budget's bound, so a larger hold never means a larger charge. A one-word prompt is estimated at 8 tokens. (The second version of this change borrowed the bound's allowances: 26 tokens for that prompt, and 435 once lane money raised them.)
- The shared fake provider can start a stream as Claude does or as OpenAI does, and the stream billing tests run in both shapes. `tests/gateway/test_openai_stream_billing.py` runs the real OpenAI adapter against a server on 127.0.0.1.

**An embeddings call that got no answer is booked**

- Before: it answered `X-InferRoute-Billed: maybe`, but left no usage row and gave the whole hold back.
- Now it is booked as a chat attempt is: an `attempt:unanswered` row, the budget and the token quota charged at the call's bound. This covers `/v1/embeddings`, `/v1/rag/query`, a RAG upsert, and the retrieval of a chat with a `namespace`.
- A call cancelled while it waits (an upsert's write deadline, a shutdown) is booked the same way, and an upsert cut off there says `maybe`.
- A `/v1/rag/query`, or a chat's retrieval, whose store fails after the embedding was answered used to be free. Now it gets its `rag:query` row at the embedding's real cost, and `/v1/rag/query` says `X-InferRoute-Billed: yes`. The chat still says `no`: no model was called. One cancelled while the store searches is booked at the embedding's bound.
- A streamed chat's retrieval now runs within the call's deadline, as a plain chat's does, and stops when the client leaves. Before, a stream with `X-Request-Timeout: 0.3` and a store that hung was still waiting after 100 s. Now it is a 504 `request_deadline_exceeded`, billed `no`.

**Embedding calls are observed like chat calls**

- Each one now counts in `inferroute_provider_attempts_total` and its duration histogram, has a span, logs a WARNING line when it fails, and puts its provider, model and cost on the access line. The semantic cache's own embeddings are not covered.

**The disk no longer holds the event loop**

- Before: each call made two blocking fsyncs on the event loop, one for its attempt line and one for its usage row. While the disk worked, no other request or stream moved.
- Now a thread per file writes the lines (`app/gateway/group_commit.py`): it takes what every waiting call handed over, writes it once and syncs it once. A call still waits for its own lines: the provider is not called before the attempt line is on disk, and the reply does not go out before the usage row is.
- Measured with a 50 ms fsync, 64 calls, 16 at once, in process: 8.5 calls a second and 128 syncs before, 71 and 8 now. The longest the event loop stood still was 943 ms before, 36 ms now.
- A write the disk refuses part way is cut back, so its torn line cannot take the next line with it. A call cancelled while it waits for the disk makes no provider call, and leaves no open attempt: a client that leaves in that moment gets a 499, billed `no`. A usage row whose request is cancelled during the sync is still kept.

**A dead process's calls are billed by an idle instance too**

- Before: the replay started only if Postgres answered at startup. After that it waited for a new call, and the outbox gauges read 0 meanwhile.
- Now it starts either way, and tries again every `INFERROUTE_USAGE_WRITER_RETRY_S` until nothing is left. Calls that a dead process left open count in `inferroute_usage_outbox_rows`, `_pending_bytes` and `_oldest_row_age_seconds`, so `UsageOutboxNotDraining` can fire for them.
- A dead process's journal that the disk damaged does not stop anything. A line that cannot be read is dropped with an ERROR, and the calls around it are billed. That includes a line of nothing but brackets, too deep for the JSON parser, in a journal or in the outbox. A journal that cannot be read at all stays on disk, is left out of the gauges, is logged as an ERROR at each try, and holds up no other journal. The same goes for one the process may not open (another user's file, say), which used to be passed over in silence; the next pass after its permissions are put right bills it (on an instance with nothing else to write, that pass comes with the next call or a restart). (In the first version of this change one bad byte failed the whole `/metrics` scrape, the writer and the ledger rebuild.)
- An error nobody foresaw during a pass is logged, and the writer tries again. It used to end the writer until the next call.

**Each usage row says what the caps were charged**

- `usage_log.charged_usd` (migration 7, a nullable column) is what the budget ledger was charged for the call. It differs from the cost where a capped tenant's cost was unknown (the attempt's bound, or the whole hold) or estimated (the whole hold). A lost ledger can then be rebuilt to what it held; lane money sums it.
- NULL means the charge was the cost: every older row, and a call of an uncapped tenant whose cost is unknown. Rows for the gateway's own calls store 0 unless they count against the caps, also when two models billed for one call.
- The outbox has a new line format, so this build writes `<INFERROUTE_USAGE_OUTBOX_PATH>.v3`, and drains the path itself and `.v2`.
- Roll back to an earlier build only while Postgres answers, so that each instance writes what waits as it stops. An earlier build does not read `.v3`: rows and attempt journals left there are not lost, but wait until a build with this format runs again.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: a missing input count is estimated at 4 bytes a token. English prose is close to that; code and CJK text use more tokens, so there the estimate is low. An uncapped tenant is charged the estimate, a capped one its whole hold as before.
- Default taken 2026-12-26, owner to confirm: an image in that estimate is taken for 1024 x 1024, since its size is not read, and a model whose image price the catalog does not have is estimated at gpt-4o's. A larger image is booked too low, a tiny one too high.
- Default taken 2026-12-26, owner to confirm: a chat whose retrieval embedding got no answer pays for that embedding, while the reply's `X-InferRoute-Billed` stays `no`, because the header speaks of the model call.
- Default taken 2026-12-26, owner to confirm: an embeddings call cancelled while it waits is billed at its bound even if it was still connecting. The client does not say whether the request had gone out.
- Default taken 2026-12-26, owner to confirm: when the disk refuses an attempt line, the call still goes ahead, as before. Only a crash during that call would leave no row.

**Left for later**

- An embedding call's span is named `chat text-embedding-3-small`, and its metric's `model_family` is `other`: the observer (`app/observability/attempts.py`) knows chat only.
- A chat's complexity classifier (`auto` only) still runs before the call's deadline starts, within its own `INFERROUTE_CLASSIFIER_TIMEOUT_S`.
- A journal that cannot be read is logged at every pass, so a busy instance writes that ERROR several times a second until someone fixes the file.
- The access log is still written on the event loop.

## Lane money (2026-12-26): what changed and why

From the rescore of 2026-12-26 (MONEY-N1 to N4, N6 and the price part of QUAL-SURVIVORS). Each fix has a test that fails without it.

**Everything sent is held (MONEY-N1)**

- Reproduced: the budget's hold counted a message's `content` and tools, not its `refusal` text, nor `prediction`. Both are sent to the provider, so with a fake provider that bills them as input, $32 was spent on a $1 cap. That OpenAI bills them so is likely, and not checked against a real bill.
- The hold now counts the request as JSON, one token a byte, with every field. The few fields that never leave the gateway (`metadata`, `namespace`, `user` and others) are left out by name (`app/budget/estimate.py`), so a new field is counted unless someone says otherwise.
- `tests/budget/test_sent_bytes.py` fills every field of every request model, builds the real OpenAI and Claude bodies, and checks that no body has more bytes than were counted. A new field without an example fails it. 300 random requests per provider are checked the same way.

**A late Redis reply no longer costs the tenant (MONEY-N2)**

- Reproduced with the rescore's probe: three $15 calls refused with a 503 while Redis was slow left $45.01 spent on a $50 cap (true: $0.01), so the next $20 call was a 402. A refused quota hold left 400,010 tokens used (true: 10).
- A reserve or a settle without an answer is now closed again in the background until Redis answers (`app/budget/late_closes.py`). It acts only if the hold is still there, and it leaves a note, so a late copy of the first command does nothing. The same probe now ends at $0.01 and 10 tokens.
- A quota hold is an entry with an expiry, as a budget hold is. Before, a process that died left its tokens "in flight" until midnight, and every refusal said "retry in 15 s". An expired hold stays counted as used, and a late settle still corrects it.
- `python -m app.admin ledger reset <tenant>` sets a tenant's and its active keys' dollars and tokens to usage_log plus the holds of running calls. `--dry-run` shows both numbers and changes nothing. It needs the admin token and writes a `ledger.reset` audit entry before it changes anything.
- Not covered: the queue is in the process. One that dies first leaves its holds to expire, charged in full; the command above corrects that.

**A token quota survives a Redis loss (MONEY-N3)**

- Reproduced: after Redis lost its keys, a tenant at its daily limit had the whole day again. The USD ledger was rebuilt, the quota was not.
- A quota counter Redis may have lost is rebuilt from usage_log before a limit is checked, with the ledger's epoch record. A window that began after Redis did is not asked about. Tested through the gateway's routes with Redis and Postgres; `tests/budget/test_app_wiring.py` checks that `app/main.py` connects it.
- This replaces package 7's note that token quotas start again from zero. Rate buckets still do.
- Not covered: usage_log has no tokens for a call no provider answered, so a rebuild leaves those out. Rows still waiting in another instance's outbox are not seen either (an instance's tokens from an outage are, once their rows are written: Round 9).
- What callers will notice is in items 50 to 54 of the list below.

**The ledger is rebuilt from what was charged (MONEY-N4)**

- Reproduced: a timed-out call is charged at its bound, but its row has no cost, so a rebuild gave that money back. A stream that broke off had the same gap.
- The rebuild, the nightly reconcile and the reset now sum `charged_usd`, and the cost where it is null (older rows). Lane flow adds and fills that column: this code needs its migration.

**A wrong price fails a test (QUAL-SURVIVORS)**

- Reproduced: gpt-4.1's output price and claude-opus-5-6's prices divided by ten passed the whole suite.
- `tests/routing/reviewed_prices.py` is a second copy of every price, with its source and the day it was read. Every row must match it. The Claude rows were read again on 2026-12-26 in the bundled claude-api reference, but for three older models it does not price. OpenAI, Groq and embedding prices were not read again: this machine had no network for it.
- `ci/mutate.py` now covers `app/routing/pricing.py`, `app/budget/late_closes.py` and `app/budget/reset.py`. In those three and `app/ratelimit/quota.py`, every planted bug fails a test or is in `tests/mutation/equivalent.json` with why it changes nothing. In the other budget modules, only the bugs planted on lines this lane changed, and the listed ones, were run again.

**Follow-up 1: what a second reviewer found in the work above**

- **A quota was rebuilt short while the outbox was busy (SK-MONEY-1).** Reproduced on Redis and Postgres: when another pass was writing the outbox's rows, or Postgres refused them, a tenant with 1,000 of 1,000 tokens used was let in, and the counter was marked whole for good. The quota now waits for those rows, or, when they cannot be written, counts from what Redis has and asks again 30 s later without marking the counter.
- **Tokens counted during an outage were added again for each lost reply (SK-MONEY-2).** Reproduced: 510 tokens used read as 1,510. This was there before lane money. Each batch of tokens now goes to Redis under an ID that Redis remembers for a day, so it is added once. A cancelled call no longer loses the batch. Not covered: a batch whose reply was lost and that is sent again more than a day later (the tenant made no call in between) is added twice.
- **A cancel during a settle charged the RAG top-ups in full (SK-MONEY-3).** Reproduced: a $0.01 call with a $20 top-up ended at $20.01. The top-ups are now given back in the background too.
- **Nothing tested that the app connects these parts (SK-MONEY-4).** `tests/budget/test_app_wiring.py` starts the app and checks that both counters have their log, and that shutdown closes late holds before Redis closes.
- **A cancel between the tenant's and the key's quota hold kept the tenant's (SK-MONEY-5).** The fix is in `app/gateway/routes.py`, which lane flow owns: it is a patch for that lane, with its test.
- **Two smaller ways a lost counter passed for a whole one (SK-MONEY-6).** A call that settled while usage_log was read was not counted; it is now added on top. If its row was read all the same, it counts twice, which errs under the limit. And an outage's tokens no longer hide that Redis had lost the counter.
- **The estimate reads a tool call's arguments again only when a number in them can grow (SK-MONEY-8).** One with an exponent, or with a fraction after 17 digits or more. For 1 MB of plain floats: 8 ms, where the reviewer measured 57 ms. `ledger reset` for a tenant Redis has not seen no longer leaves a key without an expiry.

**Follow-up 2: what the second reviewer found next**

- **After an outage, tokens were counted twice with more than one instance (SK-MONEY-9).** Reproduced on Redis and Postgres: 900 tokens used read as 1,800, so the tenant was refused early until the day or month ended. The first instance back rebuilt the counter from usage_log, which had every instance's rows, and each other instance then added its own tokens again. It needed `quota_on_outage` `local` and a counter that had to be rebuilt. An instance now adds its tokens only to a counter that was not rebuilt since its outage began, or that is still to be rebuilt; else the counter is rebuilt again, its own rows included. `ledger reset` counts as a rebuild. `tests/ratelimit/test_outage_use_and_rebuild.py` checks this, also with 40 random orders of outages, losses and calls on three instances: each ends at exactly what was used.
- **Many first calls slowed down the write they waited for (SK-MONEY-10).** Reproduced with 30,000 rows waiting: 300 callers ran 25,000 passes, and all hit the 5 s limit. Each process now has one wait that its quota rebuilds share. The dollar ledger's own reader has the same loop in `app/gateway/routes.py`: the patch for lane flow changes it too.
- **One tenant's slow sum stopped every other tenant's rebuild for 30 s (SK-MONEY-11).** Reproduced. Postgres now stops a token sum just before the 5 s are over, so the gateway can tell a slow sum from a Postgres that is away. A slow sum makes only that tenant (or key) wait 30 s; a Postgres that does not answer still makes all of them wait, as one try is enough to learn that.
- **A call that settled during the rebuild of an evicted counter was not counted (SK-MONEY-12).** Reproduced: 500 where 800 was true. A lost counter now starts again from the holds that are still there.
- **Found while fixing it: a counter evicted while Postgres was away passed for a whole one.** Reproduced: a tenant with 910 of 1,000 tokens used was let in, with 10 counted, until the window ended. The call served during the outage wrote the counter again, and nothing said that it lacked the rest. It is now rebuilt once usage_log can be read.
- **Also found: a Postgres that froze in the middle of a sum kept a first call for 35 s, not 5.** Reproduced through a proxy that stops answering. The database driver waits out its own 30 s clean-up before it gives up. The call no longer waits for that, for token quotas and for the dollar ledger's sum.

The bugs `ci/mutate.py` plants in the parts this follow-up changed were run again: each fails a test, or is in `tests/mutation/equivalent.json` with why it changes nothing.

Not covered, all of them small and rare (Round 9 adds to them):

- A call that ends in the few milliseconds before that rebuild, and whose row is not in the outbox yet, is missed. So is a call held in Redis that could not settle, if Redis then lost its hold and another instance rebuilt the counter before the call's row was written.
- A tenant whose sum always takes longer than 5 s is never rebuilt: its quota counts from what Redis has. The log says so each time.

**Decisions**

- Default taken 2026-12-26, owner to confirm: a first quota call waits up to 5 s for a slow Postgres, as a budget does (SK-MONEY-7). Why: with a shorter limit, a busy tenant's month might never be read in time, and its quota would never be rebuilt.
- Default taken 2026-12-26, owner to confirm: an expired quota hold stays counted as used. Why: the call may have used the tokens, and a budget's expired hold is treated the same way.
- Default taken 2026-12-26, owner to confirm: when usage_log cannot be read, a token quota counts from what Redis has and asks again after 30 s (for one tenant alone when only its sum is too slow); a budget still refuses. Why: a quota is a fairness limit, and refusing would turn a Postgres outage into an outage for everyone.
- Default taken 2026-12-26, owner to confirm: a key's token limit set mid-window counts the key's earlier use. Why: the USD cap does.
- Default taken 2026-12-26, owner to confirm: `ledger reset` drops expired holds. Why: they are what makes a counter too high. A stream that outlives its hold is counted when it settles.

**Round 9 (2026-12-27): one rule for an outage's tokens, and few sums for many calls**

This is about a token quota with `quota_on_outage` `local`: each instance counts for itself while Redis is away. usage_log is the truth, and Redis's counter is a cache of it. The new rule:

1. An instance counts its calls' tokens itself until usage_log has their rows. Until then it adds them to what Redis says, in every check and in `/v1/usage`.
2. Then it hands them in. Each time usage_log is read into a counter, the counter gets a new mark (its "build"). If the counter still has the build the instance last saw, no sum was read into it since, so the tokens cannot be in it: they are added.
3. In any other case the hand-in has the counter rebuilt from usage_log. So is one whose first hand-in got no answer.
4. The instance stops counting them itself only when the counter has them. If the tenant's sum takes too long to rebuild it, the tokens are added all the same: that can count them twice, never leave them out. (Not when it only got no connection: it is then tried again.)

The hand-in runs in the background, starting about 1 s after the first such call, until it succeeds. It needs no further call of that tenant. The rule replaces the comparison of ages between two clocks, its 5 s of slack, the time of the last rebuild, the IDs that Redis kept for a day, and the choice of adding when usage_log cannot be read.

- **An instance's outage tokens could be lost until the day or month ended (SK-MONEY-13).** Reproduced: 1,510 tokens used read as 10, when an instance was cut off from both Redis and Postgres and Redis came back first. Also when the one call that handed them in was cancelled. Now the count ends at 1,510.
- **The same for a tenant whose sum always takes too long (SK-MONEY-18).** Reproduced: with 1,600 of 2,000 tokens used, 1,500 of them during an outage, the count read 100 after the hand-in and a call of 1,000 was let past. The first form of rule 3 left the tokens to a rebuild that never came. Rule 4 keeps them: the count reads 1,600 and the call is refused.
- **Two ways to count them twice (SK-MONEY-14).** Reproduced: 1,900 for 1,000 when they arrived during a `ledger reset`, and 1,805 for 905 when a second instance finished reading usage_log late. The first now stops the reset for that counter, with a message to run it again. The second gives the counter a new build.
- **Found on the way: a call during a `ledger reset` could double a lost counter, in tokens and in dollars.** Reproduced: 900 tokens read as 1,800, and $900 as $1,800, when a call rebuilt the counter during the 5 s the reset waits. It only refused early. The reset now stops with the same message.
- **A burst of one tenant's first calls stopped every tenant's rebuild (SK-MONEY-15, and the rest of SK-MONEY-11).** Calls that wait for the same counter now share one rebuild. A tenant has one sum under way at a time, and all tenants together have a third of the Postgres pool. The dollar ledger does the same, with a third of its own. A sum that got no connection because all were in use is now a slow sum (that tenant waits 30 s), not a Postgres that is away (everyone does). Tested on real Postgres with 60 calls at once and a pool of 10 (the first form of the test had a pool of 4: SK-MONEY-21).
- **A tenant with many keys does not wait in line for itself (SK-MONEY-17).** Reproduced on the first form of this change: 40 keys calling at once after Redis lost the counters, 0.3 s a sum. Each key summed the tenant's month and day again, one after another: 32 of 40 capped calls got a 503 after 10 s, and 25 of 40 keys at their token limit were let past. Now each counter is rebuilt once, the keys that wait are summed by one query, and so are the tenant's month and day in dollars. In the same test on real Postgres all 40 capped calls are let in, the slowest after 0.6 s, and none of the 40 full keys is. A dollar ledger that another instance has rebuilt meanwhile is not summed again.
- **Slow sums do not hold up a small tenant (SK-MONEY-19).** Reproduced: beside 8 tenants whose sums take 3 s, a small tenant's first capped call got a 503 after 10 s. A sum that is not done after 0.25 s is now stopped and starts again among the slow ones, which leave one place free. The small tenant is let in after 0.5 s.
- **A call refused only for tokens that may be counted twice is told to retry soon (SK-MONEY-20).** Until the hand-in, an instance adds its outage tokens to a count that may have them already, from another instance's rebuild. Reproduced: with 490 tokens left, a call of 100 was refused with a `Retry-After` of over 4 days. It is still refused, now with 15 s at most.
- **The random test now runs on one clock (SK-MONEY-16).** It also cuts instances off from Postgres, loses replies, and lets hand-ins and resets land while usage_log is read. 4,000 random orders were played for this change, and every count came out exact. The suite plays 60 of them, and 40 more in which sums are too slow at times: there the count is never too low. The wiring test for the shared wait now holds the pass until every caller waits: with the wait not shared it failed 5 times out of 5.
- **The planted bugs were run again over all 24 modules of `ci/mutate.py`, on the merged tree, and once more over the five modules that changed after that.** 1,809 of 1,903 were killed (95%), and `tests/mutation/equivalent.json` says why each of the other 94 changes nothing that matters. Two modules are at 87%, with every survivor listed: `app/rag/versions.py` and `app/gateway/attempt_journal.py`. Three tests of real time were left out of the runs, because a loaded laptop fails them on the unchanged tree. One listed survivor was a real gap by now (a reconciliation that raises nothing must not stop a `ledger reset`): it has a test instead. Two runs at once on one Redis no longer share databases when their URLs name numbers far enough apart.

What an existing caller will notice is in items 78 to 81 of the list below.

Not covered:

- An instance that stops before its hand-in is through leaves those tokens out of the counters until something rebuilds them (usage_log has them). A normal shutdown tries once more (`app/main.py`).
- A counter that is rebuilt after an outage, rather than added to, is as good as usage_log is then: another instance's rows of the last quarter of a second, and calls no provider answered, may be missing from the difference.
- When many large tenants come at once after a Redis loss, some of them wait too long: two slow sums run at a time (with a pool of 10). With 8 tenants and 3 s sums in dollars, 2 of the 8 first calls got the 503 after 10 s; with 4 tenants, none. Before this round none of the 8 did, but from about 10 slow sums every tenant's rebuild stopped for 30 s.
- Tokens added because a sum takes too long (rule 4) may be in the counter already, from an earlier rebuild or a hand-in whose answer was lost. The tenant is then refused early until the window ends, or until `ledger reset`.
- Between Redis's return and the hand-in, `/v1/usage` on that instance can show outage tokens twice (3,010 for 1,510 in the test). It lasted 1.5 s with the app's own waits, and lasts longer if Postgres goes away before the hand-in.
- An ordinary call whose instance cannot write its row (Postgres away) is not in usage_log, so a counter that Redis loses then is rebuilt without it.

- Default taken 2026-12-27, owner to confirm: outage tokens stay with the instance that counted them until their rows are in usage_log, even when that takes long. Why: added earlier, they could be lost for the rest of the month, or counted twice, by a rebuild in between.
- Default taken 2026-12-27, owner to confirm: when a tenant's sum takes too long, its outage tokens are added to a counter that may have them. Why: counted twice they refuse the tenant early, left out they let it past its limit.
- Default taken 2026-12-27, owner to confirm: a sum has 0.25 s before it counts as slow and starts again. Why: a small tenant's sum takes milliseconds, and a large one loses little by starting again.
- Default taken 2026-12-27, owner to confirm: rebuilds may use at most a third of the Postgres pool per kind (tokens, dollars). Why: usage rows and key lookups need the rest, and a rebuild itself waits for usage rows.

## Lane wire (2026-12-26): what changed and why

From the rescore of 2026-12-26 (WIRE-P1, P2, P4 to P8, WIRE-R4, PERF-02b, RUN-O2). Each fix has a test that fails without it.

**A caller's JSON schema can no longer stop the gateway (WIRE-P1)**

- Reproduced: a strict schema with a slow pattern held the event loop for 4 to 52 seconds, so every tenant waited. A `$ref` with a URL was fetched, from the gateway's own network.
- The check runs in a child process (`app/adapters/schema_check.py`, `schema_worker.py`). Past 2 seconds the process is killed. A thread would not help: Python's pattern matching does not let other threads run.
- Nothing is fetched. A `$ref` that points outside its schema is a 400 `invalid_value` before any paid call.
- A schema that cannot be run is a 400 before the call: a bad pattern, a reference to nothing (`#/...`, an anchor, below an `$id`), a reference that loops, or one that takes too long on every value. A property named `id` used to switch the reference check off, and the call was paid for. A schema that is slow only on some values still shows after the call. A reply that cannot be checked in time is a 502 `schema_check_failed`, billed `yes`.
- One tenant's slow checks wait for each other, so they cannot take both processes from the rest. Several such tenants can: a check that waits 5 s before the call is a 503 `schema_check_unavailable`, and nothing is sent. After the call it waits on, since the reply is paid for.
- The schemas of one request may hold 262,144 characters in all (`INFERROUTE_JSON_SCHEMA_MAX_CHARS`), else a 400. Reproduced: the rewrite of a schema for Claude runs on the event loop, and took 0.8 to 2.3 s of CPU at 10 MB. At the bound it takes 20 to 40 ms.
- JSON nested deeper than about 250 levels (`tools`, `response_format`, `prediction`, `web_search_options`, `annotations`) is a 400. It was a 500: the request could be read and not written again.
- Measured here: a normal check adds 0.25 to 3 ms, and the first strict call after a start waits 0.14 to 0.5 s for the process.

**An unfinished reply is not an answer (WIRE-P2)**

- Reproduced: a Claude reply that ended without a stop reason came back as a finished answer, was cached and priced as exact, and could carry half a tool call.
- It is now refused, on a plain call and on a stream: 502 `upstream_disconnected_maybe_billed`, billed `maybe`, never cached, cost unknown. A stream that already sent text ends with an error event, and its unfinished tool call is not sent.

**A billed reply without an answer is billed `yes`**

- Reproduced: a 200 from an OpenAI-compatible provider with `usage` but no usable choice was called free and sent to the next provider, so it was paid twice.
- It is now a 502 `unusable_reply`, billed `yes`, charged from its usage, and not sent on. A choice without a `message`, or with no answer and no `finish_reason`, counts as none; it was an empty 200. Without `usage` it stays billed `no` and fails over, as before.

**Reading streams (WIRE-P4, P5, P7)**

- Lines end at `\n`, `\r\n` or `\r` only (`app/adapters/sse.py`). Before, a U+2028 or U+0085 inside a text broke the stream.
- Two tool calls that a server sends under one index stay two calls, and a later piece finds its call by id. Before, they were joined into one broken call.
- A Claude error after `message_start` is billed `maybe`, on a plain call and on a stream. Before, a plain call said `no` and tried the next provider.
- So is a Claude reply the gateway cannot read (an event for a block never opened, no `usage`, no message, broken JSON). Reproduced: the SDK raised a plain Python error on these, the next provider was paid as well, and the first attempt had no usage row. Now it has one, of unknown cost.

- A stream that a 400-type Claude error cuts off has the code `stream_cut_off_maybe_billed`, like every other break. It had no code.

**One tenant's bad request can no longer switch Claude off for everyone**

- Reproduced: Python reads `NaN`, `1e999`, half an emoji (`"\ud800"`), a 5,000-digit number and 150,000 nested levels from JSON, but cannot write them back. Sent in a tool's schema or in replayed tool call arguments, each was a 502 billed `maybe`, although nothing left the gateway. It counted as Claude's failure, so after 5 of them every tenant got a 503.
- Each is now a 400 `invalid_value` that names the field, billed `no`, and no breaker is charged. The schemas, `prediction` and `web_search_options` are checked when the request is read, for every provider. Tool call arguments are checked when they are translated for Claude.
- An OpenAI-compatible provider used to get `null` in place of a `NaN` in a tool's schema: a schema the caller did not write. `NaN` in `prediction` or `web_search_options` charged its breaker too.
- A net under these checks: whatever else the SDK or httpx cannot write as JSON, before a byte is sent, is the caller's 400 as well.
- An output cap of 400 digits was a 500 for a tenant with a USD cap. The most is now 2,147,483,647.

**A good answer is kept when its `usage` is broken**

- Reproduced: an answer from an OpenAI-compatible server whose `usage` was a list, or held text, fractions or negative counts, was thrown away. The next provider was paid as well, and the first call left no usage row. On a stream, negative counts were booked as a price of -1 tokens, and the others ended the stream with an error.
- The answer is now served, and the next provider is not called. A plain call has `cost_status` `unknown`, `cost_usd` `null` and the header `X-InferRoute-Cost-Status: unknown`. A stream is `estimated`, as one without `usage` already was. A tenant with a USD cap is charged what the call held.
- The same goes for a plain answer with no `usage`, with only zeros, or with text and no output tokens. It was booked as an exact $0, or as input only.
- A `model`, `id` or `finish_reason` that is not text no longer loses the answer either.

**The caller can read why a request was refused (WIRE-P6)**

- A 400, 413 or 422 from `api.anthropic.com`, `api.openai.com` or `api.groq.com` now carries the provider's words, redacted and cut to 500 characters. Self-hosted servers, proxies, 401 and 403 keep the fixed text. README's Errors section lists it.

**A full pool no longer makes a healthy provider look down (WIRE-R4, PERF-02b)**

- Reproduced: with every connection busy, the health probe waited for one, timed out, and the provider was marked down.
- A probe has a client of its own with 2 connections. A probe that gets no connection returns `None`, "no result".
- A provider's pool has room for `INFERROUTE_GATEWAY_MAX_IN_FLIGHT` calls (512); it was 100. `INFERROUTE_UPSTREAM_MAX_CONNECTIONS` sets it per provider. This replaces PERF-01's "Not done" note on pool size above.

**No credit left is not the caller's mistake (RUN-O2)**

- A provider's 400 that begins with known billing words ("Your credit balance is too low", ...), or has a billing code, is read as a 402 of the gateway's own account: the next provider is tried and the breaker is charged. Only the start of the message counts, so a caller's quoted text cannot cause it.

**Small differences from OpenAI's API (WIRE-P8)**

- `stream: null` is `false`. Fields copied from a reply (`parsed`, `reasoning_content`, `reasoning`, a tool call's `index`, `parsed_arguments`) are accepted and dropped. `developer` goes out as `system` to every provider but OpenAI. README lists what stays out of scope.

- `/v1/embeddings` takes token arrays (one list of ids, or a list of lists), which were a 400. When the provider reports no usage, an array is charged its own length. RAG endpoints still take text only.

**What an existing caller will notice**

1. A schema with a remote `$ref`, in `response_format` or a strict tool, is a 400 for every provider.
2. An unfinished Claude reply is a 502 or an error event, where it was a 200. So is an empty choice without a `finish_reason` from an OpenAI-compatible server.
3. New codes: `schema_check_failed` and `unusable_reply` (502, billed `yes`), `schema_check_unavailable` (503).
4. A Claude error after the reply began is a `maybe`, so SDKs no longer retry it by themselves.
5. The message of a 400, 413 or 422 from a hosted provider is that provider's own. Read `code` and `param` in a program, not the message.
6. Requests with `stream: null` or echoed reply fields, which were a 400, now work.
7. More than 262,144 characters of enforced JSON schema in one request is a 400, for every provider.
8. `NaN`, `Infinity` and `1e999` in a schema, `prediction` or `web_search_options` are a 400, for every provider. OpenAI-compatible ones used to answer such a schema.
9. A plain answer from a server that sends no `usage` has `cost_usd: null`, not `0.0`, and charges a USD cap what the call held. Its `usage` in the reply is still zeros.

**Decisions**

- Default taken 2026-12-26, owner to confirm: a schema check may run 2 seconds, in at most 2 processes for the Claude adapter. Why: a normal check takes milliseconds.
- Default taken 2026-12-26, owner to confirm: 262,144 characters of schema for each request, for every provider. Why: at that size the loop is held for about 40 ms at most here, and one bound is easier to explain than one for each provider.
- Default taken 2026-12-26, owner to confirm: a call waits 5 s for a schema process, as long as for a connection, and the wait after a paid reply has no limit but the call's deadline. Why: before the call nothing is lost, after it the answer is.
- Default taken 2026-12-26, owner to confirm: a plain OpenAI-compatible reply with an answer and no `finish_reason` is served as `stop`. Why: the body arrived whole, and some servers never send one. A stream without one is refused, since it can end early.
- Default taken 2026-12-26, owner to confirm: a remote `$ref` is refused for every provider, but not in a tool without `strict`. Why: a loose tool's schema is only read by the model, never run here.
- Default taken 2026-12-26, owner to confirm: a reply that could not be checked is refused and billed `yes`. Why: the caller asked for a guarantee, and the provider was paid.
- Default taken 2026-12-26, owner to confirm: an error after `message_start`, and a stream that ends cleanly but empty, are `maybe`. Why: whether the provider bills them was not checked against a live bill.
- Default taken 2026-12-26, owner to confirm: provider text is passed on from three named hosts only. Why: any other address can be a private server.
- Default taken 2026-12-26, owner to confirm: billing refusals are found by their first words, "This organization has been disabled" included. Why: Claude sends no code for them; wording that changes falls back to a plain 400, as before.
- Default taken 2026-12-26, owner to confirm: a provider's pool is as large as the gateway's in-flight limit. Why: a smaller pool refuses calls the gateway has already let in.
- Default taken 2026-12-26, owner to confirm: an answer without readable `usage` has an unknown cost, for self-hosted servers too. Why: zero is a claim nobody made. A server that never sends `usage` makes every plain call of a capped tenant cost its whole hold.
- Default taken 2026-12-26, owner to confirm: the largest output cap is 2,147,483,647. Why: far past any model, and a number the budget can still multiply.
- Default taken 2026-12-26, owner to confirm: echoed `reasoning_content` is dropped without a note in the reply. Why: the servers that send it ask not to get it back.

**Left for later**

- A server that sends a new id and the function name with every piece of one tool call has it split into several calls. It looks the same as several calls.
- The 2 schema processes are fixed, not a setting.
- `usage` that cannot be read beside no usable choice still counts as no usage: billed `no`, and the next provider is tried.
- `reasoning_content` in replies.
- `param` for a Claude refusal: its message names the field, in Claude's own path.

## Lane ROUTE (one tenant's trouble stays its own): what changed and why

Seven gaps of the 2026-12-26 re-score, in failover and the breakers. Each was reproduced on 35e04e5 with the re-score's own probes first, and each new test fails with its fix taken out.

**WIRE-R1: one tenant could close a provider to everyone.** Five 500s in a row from one tenant's prompts opened the breaker all tenants share, and the next tenant got a 503. Now every failure counts on the calling tenant's own breaker for that deployment, and on the shared one under that tenant's name. The shared one opens only with failures of at least two tenants: in a row, no tenant counts for more than half the threshold (3 of 5); by rate, everyone but the worst tenant must have made at least half of the 10 calls needed, and fail at the rate too. When a half-open test call of one tenant fails, the others get the next test, for one cooldown. (`app/resilience/circuit_breaker.py`, `breakers.py`; `tests/resilience/test_shared_breakers.py`)

**WIRE-R1, second part: a bug of the gateway's on a reply that had arrived.** It was taken for the provider's failure: charged to the breaker, and the request sent to the next provider, so five requests made ten paid calls. Such a call now ends as a 502 billed `maybe`, is charged once at its bound, goes to no other provider and counts against no breaker. An error before anything went out still moves on to the next provider. (`app/resilience/call_progress.py`, `app/routing/routing_service.py`)

**WIRE-R3: a provider that took calls and never answered stayed open for everyone.** A timeout counted only on its own tenant's breaker, so 80 calls of many tenants each waited it out. Timeouts now count like any failure: a second tenant's open the shared breaker. In the probe 20 calls went out, then every tenant was refused at once.

**WIRE-R2: one replica that hung made the whole vLLM provider unhealthy.** Its probe used up the health check's time. Each replica's probe now has 80% of the time the checker gives, and they run side by side; the provider is healthy while any replica passes. Tested with a replica that accepts and never answers, and one whose connect never completes. A probe that says "no result" (`None`) leaves the provider's state and failure count as they were. (`app/routing/replicas.py`, `health_checker.py`)

**WIRE-R5: one failing replica opened the provider's breaker.** Each replica now has a breaker of its own (with the same rule about tenants), and a replica that failed its probe is skipped until it passes one. The provider's breaker is charged only when no other replica is left. A replica that answers 429 or 503 with a `Retry-After` is skipped for that long, by the rules of WIRE-R6 below, while the others serve; only with none left does the provider ask for a wait, until its first replica is back. After any "busy" answer, with a time or without, the other replicas come first for the pool's cooldown (10 s), while they have room (SK3-ROUTE-1, in "Lane rest" below): a caller that waited the second it was told to was sent back to the busy replica by its prompt's prefix, and 12 of 12 calls got a 429 with two replicas idle; now one does. With no other replica to take the call, the busy one is asked. (`app/routing/replicas.py`)

**WIRE-R6: a provider that said "wait" was asked again at once.** The gateway forgot a `Retry-After` when the request ended, and tried `anthropic-cheap` with the key that had just been refused. Now a model at a provider account is skipped until the wait has passed, for at most `INFERROUTE_UPSTREAM_RETRY_AFTER_MAX_S` (60 s). In the probe a throttled provider got 1 call where it got 11. The wait holds back the tenant that was given it, and everyone once a second tenant has been given one too: a 429 can be about one tenant's own oversized prompt. A 429 without a `Retry-After` skips the account's other entry for that request only. The memory is per process and holds 1,024 models. (`app/resilience/retry_after.py`)

**WIRE-R7: the shared provider limit counted requests only.** A tenant with large prompts could use up the account's input tokens while inside its share of the requests. `INFERROUTE_UPSTREAM_INPUT_TOKENS_PER_MINUTE` (`anthropic=2000000`) shares those out by the same rules. A call counts at the size the budget hold uses until the provider has counted it, then at that count (without cache reads for Claude, whose limit leaves them out). A reply that reports no input tokens keeps its bound. Both limits stay off until set, and startup now logs a warning for each hosted account with neither. Both Claude entries count in one share. (`app/resilience/upstream_share.py`)

**RUN-O7: the breaker gauge could show "open" for ever, and carry a caller's text.** It was set when a call changed the state, so a breaker nobody called stayed at 1, and a pinned model's name became a label. It is now worked out at each scrape, and labelled `provider` or `provider/model family` (`anthropic/claude-opus-5`; a name the catalog does not know is `other`). It shows what callers meet: also "open" when no tenant is answered and a tenant's own breaker is open. A scrape reads each breaker once: 4 ms in the probe with 256 pinned models and 4,096 tenant breakers.

**What telling the tenants apart costs.** Each failed call summed every active tenant's calls: 1.4 ms of event-loop time with 1,000 tenants in the window. The breaker now keeps a running total and looks at the tenants one by one only once the calls together fail at the rate: 2 us in the same probe, however many tenants there are. (`app/resilience/circuit_breaker.py`)

**WIRE-R8: no second home for Claude, now said plainly.** README has a section, "Which providers can stand in for Claude today?". No provider was added.

**Known limits.** The breakers, the waits and the shares are per process. The thresholds are reasoned, not tuned on real traffic. A provider that is down for everyone costs each lone tenant its own first failures until a second tenant has failed too. A provider that throttles the whole account gets one refused call from a second tenant before everyone waits. A call cut off by its own deadline before the read timeout opens no breaker, so a provider that hangs is not closed by callers who all ask for deadlines shorter than its read timeout (120 s by default): each such call lasts until its deadline and may be billed. A plain reply that thinks for minutes looks the same until it ends, and counting the cut would let two tenants with short deadlines close a healthy provider to everyone. Startup warns when a read timeout is not below `INFERROUTE_REQUEST_DEADLINE_S`, where every hang ends so.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: the shared breaker never opens on one tenant's failures, even when it is the only one calling. That tenant's own breaker stops it.
- Default taken 2026-12-26, owner to confirm: two tenants are enough to open it, for timeouts too, and one tenant counts for at most half the threshold, rounded up.
- Default taken 2026-12-26, owner to confirm: a call a replica failed with an error or a timeout is not sent to another replica. The first may still be running it, and a prompt that crashes one server would crash the next.
- Default taken 2026-12-26, owner to confirm: a replica that answered "busy" comes last for 10 s, for every tenant. Being wrong costs its callers a cold prompt cache. It could cost refusals too, a wave of them, until 2026-12-27 (SK3-ROUTE-1, in "Lane rest" below).
- Default taken 2026-12-26, owner to confirm: a `Retry-After` is believed for at most 60 s, and one tenant's holds back that tenant alone until a second tenant is given one.
- Default taken 2026-12-26, owner to confirm: a call cut off by its deadline counts on no breaker, however long it waited.
- Default taken 2026-12-26, owner to confirm: the two account limits stay off by default, with a warning at startup, since only the owner knows what the accounts allow.
- Default taken 2026-12-26, owner to confirm: Claude keeps one home (Anthropic's API) for now.

## Lane cache (2026-12-26): what changed and why

From the rescore of 2026-12-26. Each gap was reproduced on 35e04e5 first, and each fix has a test that fails without it.

**The semantic cache answered a different question (PERF-04, SEC-N3)**

- Reproduced: two short questions under one long system prompt. "Is aspirin safe for a child of 2?" got the stored answer about ibuprofen (with a stand-in embedding that counts words). All the messages were embedded as one text with their roles dropped, so the shared part made any two requests look alike.
- It is off now, and on only for a tenant whose plan opts in. "Similar" is a guess, and a tenant should choose to take it.
- When on, only the last user turn is compared by meaning. The messages before it with their roles, every setting that changes an answer, the namespace and the embedding model must match exactly.
- A question over 2,000 characters (`INFERROUTE_CACHE_SEMANTIC_MAX_CHARS`) skips it: two long texts that differ in one fact look the same to an embedding.
- Not measured: how often a real embedding model puts two different questions above the 0.95 threshold.
- The plan field, `semantic_cache`, needs a column, so it comes with the merge of the schema work (lane flow). Until then no tenant can turn the semantic cache on.

**A semantic lookup cost more the more a tenant stored (PERF-05)**

- Before, every stored entry was read and scored on the event loop, and nothing capped them. A lookup took 327 ms at 1,000 entries (README's old figure), and other tenants' requests waited behind its scoring.
- A partition keeps its newest 200 answers (`INFERROUTE_CACHE_SEMANTIC_MAX_ENTRIES`). The vectors are read in one call and scored in a thread, and only the reply that is served is read.
- A request that misses embeds its question once, not once to look and once to store.
- The old "XFetch" is gone (PERF-10). It was a random early miss, not XFetch, and nothing refreshed the entry.

**An upsert did not change the answers (PERF-09), and `top_k` was ignored on a hit (PERF-NEW-TOPK)**

- Reproduced: a price changed by `/v1/rag/upsert` was still answered with the old one for up to an hour. A query with `top_k: 1`, then the same with `top_k: 10`, returned one document both times.
- Each tenant and namespace has a version (`app/rag/versions.py`), and every upsert ends it, a failed one too. It is in the keys of the RAG, exact and semantic caches, and calls in flight are shared only within one version.
- It is a random token, not a count. The cache Redis may evict it, and a count that starts again would bring old answers back.
- `top_k` is in the RAG key. Two namespaces and queries that joined to the same text ("a:b" with "c", "a" with "b:c") no longer share one.
- Known limit: when Redis cannot be told of an upsert, the instance that took it stops using the old answers, but another instance may serve them until they expire. Two upserts at once could make that instance forget it too (CACHE-SK5): an earlier one's late reply from Redis cleared the later one's note. Each change has a note of its own now.
- Known limit: a gateway killed after Postgres stored the documents and before it replied leaves the old version in place, so old answers stand until they expire: up to 30 minutes for `/v1/rag/query`, an hour for a chat. The caller got no reply, and sending the same upsert again ends it. Closing it needs the version in the same Postgres transaction as the documents.
- An instance that could not find a new document answered for the one that could (CACHE-SK7). Reproduced with two instances and one cache, by keyword search only: one took a document, the other was asked first and cached a result without it, and the first then served that result. The version in the keys now names the instance too, for a namespace where instances cannot find the same documents: there is no embedding service, or Postgres did not take a document (`persisted: false`). The gateway as shipped always has an embedding service, so there only the second applies. Sharing returns when the instance finds the document in Postgres (CACHE-SK11, in "Lane rest" below).
- Known limit: with an embedding service, another instance finds a new document by meaning and not by keyword until it restarts (as before), and its result is shared. Reproduced: a new document with a part number, whose vector was not among the 10 nearest, was missing from the second instance's result, and then from the first one's too, for up to 30 minutes (an hour for a chat). Keeping every namespace's cache apart would end the sharing and not the gap. The real fix is to load what another instance took into the keyword index.

**The exact cache's key left out the `refusal` of a replayed reply (seen under MONEY-N1)**

- Providers are sent it, so two different conversations could share one answer. It is in the key when it is set, and keys made without one stay valid.
- A test sets every field of a request in turn and checks the bodies built for OpenAI and for Claude: if a body changes, the key must. A new field fails the test until someone says which side it is on.

**An "auto" call got the answer of another routing config (CACHE-SK2)**

- Reproduced, on 35e04e5 too: "hi" to `auto` under a config that lists Claude, then the same under a config that lists only gpt-4o-mini, was answered with Claude's reply from the cache. The keys held the request and not what chose the model.
- The config, hashed whole, is in the keys of the exact and semantic caches and of calls in flight. An edited config takes effect at once. It counts for a named model too, where a config limits which providers may serve it.
- The A/B variant's provider is in them as well. It was only in the key of calls in flight, so one variant's cached reply answered the other's callers.
- A request with neither keeps the key it had, so an upgrade does not empty the cache.

**An embedding of NaN or infinity matched everything (CACHE-SK1)**

- A fault of this lane's own first version, found in review: a similarity of NaN is not below the threshold, so an unrelated stored answer was served. Such a vector is not stored or compared now, and only a similarity at or over the threshold is served.
- On Python 3.11 two vectors of different lengths were compared by their first numbers. They are a miss now, as on 3.12 and later.
- One stored vector of another length ended every lookup of its partition, a miss each time, until it expired (CACHE-SK9). It takes an embedding server that changes its vector size under the same model name. Such an entry is passed over now, and the others are compared.

**A repeated request is served from the cache at any temperature, and the docs now say so (PERF-08)**

- Nothing changed in what happens. README says it under "Why two cache tiers" and in the API reference, with the way out: `Cache-Control: no-cache` for a new answer, `no-store` to also store nothing.

**Tests**

- Mutation testing covers the cache modules, the document versions and the attempt journal. Of 160 planted bugs in the exact cache, the semantic cache, the pipeline and the versions, 150 fail a test; the other 10 change nothing a caller sees and are listed with why (`tests/mutation/equivalent.json`). New tests close what the rescore found alive: a similarity just under and just over the threshold, the cache lifetimes, the journal's sync before a call, and the 5 s wait for a connection.
- The journal's list is for the module as lane flow rewrote it, checked on both lanes' code together. New tests there: a forked child's journal, a folder that is not there yet, a rename that fails, and that a running process bills a dead one's journal.
- `make venv` and `make meshloop` install the meshloop commit CI pins, read from the workflow (QUAL-CONTRACT-LOCAL). With an older meshloop, `tests/contract` fails one test that says what is missing and what to run, where one test ended in an `AttributeError`.
- README holds no test counts (it had three that disagreed) and no link to a file that is not there; `tests/test_docs.py` keeps it so (QUAL-DOCS-DRIFT).
- `make test-load`, and each night with `make test-nightly` (PERF-15, QUAL-NO-PERF-TEST): two gateway processes, with a connection pool filled by four tenants, a disk that stops, and the CPU one call takes, with the exact cache on. None of it compares a wall-clock time: the provider and the disk are held until the test lets go, and the CPU is divided by that of a fixed task that runs beside the calls.
- The CPU test fails at 1.5 times the figure in `benchmarks/results/cpu_per_call.json`. Its first version let a doubled cost pass (CACHE-SK3): the figure was recorded on an overloaded machine, the limit was twice that, and the fixed task ran before the calls, not beside them. Measured on the seven lanes' code together, on an arm64 laptop: 0.35 to 0.38 units when quiet, 0.39 to 0.41 with 6 to 24 other busy processes, and 0.76 with a call planted to cost twice as much (0.66 on a busy machine), which fails. An hour later, on the lanes' newer code and with their test runs beside it, it read 0.42 to 0.47, and in the last review 0.44 to 0.49, against a limit of 0.55 (CACHE-SK8). The committed figure is older than the code it guards: record it again once the lanes are merged, on a quiet machine.
- There is one figure for each kind of processor. Only arm64 has one. On x86, where the nightly job runs, the test records the figure and passes until somebody commits it (since 2026-12-27; it failed before: CACHE-SK8, in "Lane rest" below).
- The first two of these need the wider pool (lane wire) and the journal's group commit (lane flow). They pass on those lanes' code together with this one, and fail on this branch alone. The third is about those lanes' code too.
- The latency figures in README are marked old. `benchmarks/cache_latency.py` measures the new semantic cache.

**What a caller will notice**

- `x_routing.cache_status` is no longer `semantic`, and a question that only resembles an earlier one goes to the provider and is billed, unless the plan opts in.
- The same body under another `X-Config-Id`, or after its config was edited, goes to the provider and is billed, where it could be answered from the cache. So is a call in another A/B variant.
- After an upsert that Postgres did not take (`persisted: false`), the instance that has the document shares no cached answer for that `namespace` with the others.
- After an upsert, chats and queries with that `namespace` miss the caches once. When Redis cannot be read, a chat with a `namespace` skips them and does not share an identical call in flight.
- `/v1/rag/query` returns the number of documents asked for (at most `INFERROUTE_RAG_RERANK_TOP_K`), also right after the same query with another `top_k`.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: the semantic cache is off, and on only when a tenant's plan opts in.
- Default taken 2026-12-26, owner to confirm: a question over 2,000 characters skips it, and a partition keeps 200 answers, the oldest going first.
- Default taken 2026-12-26, owner to confirm: a repeated request is served from the exact cache at any temperature, as before.
- Default taken 2026-12-26, owner to confirm: instances go on sharing cached answers for a namespace whose documents Postgres has, though their keyword indexes may differ after an upsert. Not sharing would cost a provider call per instance for each repeated question.
- Default taken 2026-12-26, owner to confirm: when the documents' version cannot be read, a chat with a `namespace` skips the caches rather than risk an old answer.
- Default taken 2026-12-26, owner to confirm: cached answers are not shared between routing configs, nor between A/B variants, at the cost of some cache hits.
- Default taken 2026-12-26, owner to confirm: the CPU test fails at 1.5 times the recorded figure. (On a kind of processor that has none it failed too, until 2026-12-27.)

## Lane edge (6.4 to 8): what changed and why

Five findings of the second scorecard, on the edge of the gateway: what a request may cost before it is served, who it is, and what happens to it while Postgres is away.

### SEC-N1: one body could stop the gateway

**Before.** The byte cap (32 MiB for a chat) said nothing about what a body costs. 25 MiB of small keys is 2.1 million Python objects. One such call, served or refused by its quota, held the event loop for 5.15 s in the probe (every other tenant's calls stood still) and added 784 MiB.

**Now**, in `app/gateway/body.py` and `BodySizeLimitMiddleware`:

- **The body is counted while it arrives, before anything is parsed**: its JSON keys and values, its nesting, and its bytes outside strings. The chunk that goes past a limit ends it. A text counts as one value whatever its length, so a long prompt or an image as a data URL passes as before. The probe's body is refused in about 0.1 s without holding the loop for more than 23 ms, and adds about 1 MiB, whether or not the tenant has quota (on a laptop under load).
- **The long texts of a body of 1 MiB or more are decoded in steps** of 256 KiB, with the event loop let go in between, and put back into what json parsed of the rest. A thread does not help: json holds the GIL for the whole parse, and in a thread it stopped the loop for as long as inline. The first version parsed in a second interpreter, which copies the body there and back: for 27 MiB of text with one emoji it took 328 MiB at its peak and 193 ms, where the steps take 115 MiB and 41 ms and hold the loop for 10 ms. The steps give what `json.loads` gives (90,000 random bodies cut at random places, and a smaller such test in the suite).
- **The JSON in a tool call's `arguments` counts too**, against the same limits. It arrives as one string, so the first version counted it as one value; the Claude adapter then parsed it on the event loop. 26 MiB of small keys in it held the loop for 0.7 to 2.3 s, on a tenant with the default quota, and cost the sender nothing. The same body is now a 400 `too_much_json` whose `param` names the call, with no step of the loop over 4 ms in the probe. The text in arguments has no limit of its own, since it costs what a message's does: a tool call that writes a 24 MiB file held the loop for 164 ms, a 24 MiB message for 146 ms. The costliest arguments still allowed (numbers of 4,300 digits) held it for 92 ms.
- **The memory of the bodies held at once is bounded**: 128 MiB for a tenant, 320 MiB for the process, counted until the response is sent.
  - A body counts for what it takes in Python, not for its bytes on the wire: twice its size for plain text, up to six times for text with an emoji, since one emoji makes Python keep the whole text around it at 4 bytes a letter. That is what a call was measured to hold while Claude worked (54 MiB for 27 MiB of plain text, 161 with one emoji). Images and bodies of many small values were counted too low here; "Lane gate" below corrects that. The text inside a tool call's `arguments` counts again, since the Claude adapter keeps it parsed. (The first version counted bytes on the wire, so eight bodies inside its limits took a process from 193 MiB to over 4 GiB on macOS.)
  - A body alone always fits. A tenant's share counts what its calls announce, so one too many is refused at its first chunk; the process's total counts only what has arrived, so nobody fills it by announcing.
  - A refused body stops counting at once. (It counted until its answer was sent, so of ten 28 MiB bodies sent together none or one was served where nine fitted. Now all that fit are served: 5 of 10, with the memory counted as above.)
  - A body that counts for 256 KiB or less (128 KiB of plain text) is never refused for the process's total. (Five tenants with large bodies had every other tenant's 20 KB chat refused for as long as their calls ran.) The 512 calls in flight hold all such bodies together to 128 MiB.
- **A body has 120 s to arrive** (`INFERROUTE_BODY_READ_TIMEOUT_S`), then a 408 `request_timeout`. Nothing bounded a chat's body before, so one that never ended held its bytes and its call's place for good.
- **The request is measured once.** The budget's bound and the exact cache's key each walked the whole request again; `once_per_object` (`app/core/per_object.py`) keeps the answer for as long as the request lives.
- A body in UTF-16 or UTF-32 is refused. JSON is UTF-8, and Python's parser read the others too, which would have hidden a body from the count.

The limits are defaults taken 2026-12-26, owner to confirm: `INFERROUTE_MAX_JSON_VALUES` 100,000, `INFERROUTE_MAX_JSON_VALUES_EMBEDDINGS` 350,000 (room for OpenAI's 300,000 token ids), `INFERROUTE_MAX_JSON_DEPTH` 100, `INFERROUTE_MAX_CHAT_SCHEMA_BYTES` 1 MiB, `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT_PER_TENANT` 128 MiB, `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT` 320 MiB and `INFERROUTE_BODY_READ_TIMEOUT_S` 120.

**What an instance needs.** Real processes that start at 193 MiB, 27 MiB bodies, the provider holding each call for 6 s. Peak memory, the base first:

| Bodies sent together | Plain text | With one emoji |
|---|---|---|
| 1 | 299, now 282 MiB | 507, now 458 MiB |
| 2, one tenant | 418, now 355 MiB | 658, now 488 MiB (the second is a 429) |
| 8, four tenants | 1053, now 600 MiB (5 served) | 1857, now 578 MiB (1 served) |

These are from macOS with its allocator told not to keep large freed blocks (`MallocLargeCache=0`). With the allocator as it comes, which keeps them, the most was 928 MiB. The Linux image was not measured. By the count, the worst mix is about 900 MiB: 193 for the process, 320 for the bodies, 128 for small ones beside them, and about 256 for the one call being written for its provider. (That sum held for text only until lane gate made the count true for images and small values.)

**What stays.** Texts of less than 64 KiB, and those of up to 256 KiB that arrive in one piece, are parsed with the rest at once: 30 MiB of 330-byte texts full of line breaks hold the loop for about 95 ms, the costliest parse the limits leave. While large bodies fill the process's 320 MiB, a medium one (400 KB, say) from another tenant still gets the 503. A body refused before all of it has arrived is answered at once and its connection closed: a client that does not read while it sends (Python's urllib) can see a dropped connection in place of the 400 or 429. A legal 27 to 30 MiB body still holds the loop, while it is validated or written for the provider. This said 56 to 260 ms; with quota, budget and cache on it was up to 550 ms (the base: 1,170). Lane gate below has the figures since. JSON that Python reads and cannot write (`NaN`, `1e999`, half of a surrogate pair), in a schema or in arguments, is lane wire's to refuse, by the field's place.

### SEC-N2: other people's junk keys could lock a valid key out

**Before.** Behind a load balancer every caller had its address. 300 made-up keys a minute from anyone then refused every key the instance had not seen yet with a 429 for up to a minute: after a deploy, that is every key.

**Now**:

- `INFERROUTE_TRUSTED_PROXIES` names the load balancers, and `python -m app.serve` gives them to uvicorn, so `X-Forwarded-For` names the caller. A value that is not an address, a network or `*` stops the start (uvicorn would have taken it for a host name that matches nobody). Empty is as before.
- A request with forwarded headers from an address that is not trusted logs a warning that names the setting, once per address and for at most 10 addresses.
- **Each instance knows which keys exist.** It reads the hashes of the store's active keys when it starts (up to 100,000), and again before it refuses one it does not know, at most every 5 s. So a real key is looked up whatever the junk does, also right after a deploy or when it was issued a moment ago. The 429 for a key that is not in the store says to try again in at most 5 s, not at the end of the window.

**What stays.** The admin and metrics tokens are still held back by bad tokens from the same address: behind a load balancer, set the setting. `*` lets whoever can connect pose as any address.

### RUN-P1: a Postgres outage stopped chat

**Before.** With the Postgres key store, a known key got a 503 31 s into an outage, and readiness took every instance out of the load balancer within seconds, chat included, though a chat needs Postgres for nothing else (usage rows wait in the outbox).

**Now** (default taken 2026-12-26, owner to confirm):

- A key Postgres vouched for in the last `INFERROUTE_KEY_CACHE_STALE_S` (600 s) goes on working on that instance while Postgres is away, for chat, embeddings and the model list, with the plan it had. A Postgres that hangs costs a call 1 s, once per 5 s; then it is not waited for. `0` turns it off.
- Everything else is refused as before with a 503 `key_registry_unavailable`: a key the instance has not served in that time, and a known key's admin, feedback and RAG calls.
- `/v1/health/ready` stays 200 without Postgres while three things hold: Postgres has answered since the start; less than 570 s have passed since (the 600 s less the 30 s key cache); and the outbox's disk has `INFERROUTE_USAGE_OUTBOX_MIN_FREE_BYTES` (256 MiB) free. A new instance is not ready until it has had Postgres.
- **The price: a revocation, or a tenant's deletion, can take up to 10 minutes** on an instance that cannot reach Postgres while another can. Once an instance has heard from Postgres that a key is revoked or gone, it refuses the key through any later outage. (In the first version a deleted tenant's key, already refused, worked again when Postgres went away.) A revocation or deletion made through the instance itself applies at once, and an expiry applies on the second. Restarting an instance ends its cached keys.

Proven with a real process behind a proxy that refused or hung its Postgres connection: the known key was served throughout and refused once its time was up, an unseen key was refused, readiness came back within 1.5 s of Postgres, and the 33 provider calls left 33 usage rows. `tests/test_lifespan_outage.py` holds what `app/main.py` joins up for this, on the app as it starts.

The log lines "Not ready: X is down" and "Ready again" are now "Dependency down: X" and "Dependency back: X answers", since the instance may still be ready.

### SEC-N4: Claude's prompt cache is one per tenant

Claude keeps one cache per workspace, so a reply's `cached_tokens` could tell a tenant that another had sent the same long prefix. `INFERROUTE_ANTHROPIC_CACHE_PER_TENANT` split it but was off. Unset, it is now on in keys mode and off in open mode (default taken 2026-12-26, owner to confirm).

What it costs: about 90 characters in front of every Claude prompt, and one cache write (1.25x the input rate) per tenant for a prefix that several tenants share, where one write served them all. A tenant's own hits are as before. Right after the upgrade every cached prefix is written once more. For tenants that are all yours, set it to `false`. OpenAI caches per organization and this does not change that.

### RUN-P7: the Postgres pool

`INFERROUTE_POSTGRES_POOL_MAX_SIZE` sets the most connections of a process (10, as before). A value under the pool's minimum lowers that too.

The advised stop grace period should be 75 s, not 45: the drain (5 s), the requests in flight (30 s) and the streams finishing after their clients left (10 s) already add up to 45 (default taken 2026-12-26, owner to confirm). The text and the compose file are lane ops's.

## Lane ops: alerts, the image, the build, sampling, the runbook, CI

**The alerts slept through a total outage (RUN-O1, RUN-O2)**

- The reviewer's six outages (every reply a 5xx, every provider rate-limited, no process left, a provider that refuses every caller, ...) raised nothing: each rule watched one part inside the gateway, and none watched what callers get. `CallerRequestsFailing` now pages on the share of a route's requests that fail through no fault of the caller: 99.5% are to succeed, and it fires when that allowance burns 14.4 times too fast (over 1 h and 5 min) or 6 times (6 h and 30 min), after at least 10 failures. `CallerRequestsFailingSlowly` is the ticket for a slow burn (3 times, over a day). A 429 counts as a failure when a provider caused it, not when the tenant's own limit did. A cause nobody has classed counts as a failure, so a new one is loud (`CALLER_CAUSES` in `app/observability/access_log.py`).
- The ratio is per route. Over all of them together, chat could be down for almost three hours beside busy embeddings before it paged; now it takes 8 minutes, after six healthy hours.
- An hour in which every call ends as the caller's doing fires too. `CallersGivingUp` pages when more than half of a route's calls end because the client left (a gateway or a provider that hangs), and `CallersMostlyRefused` is a ticket when more than half are refused for one cause (a 401 for every tenant, a release that rejects good bodies). The second is a ticket because one client in a loop looks the same: the metric names no tenant.
- Half of a route could still hang for hours unseen, which is what one bad instance of two does. `CallersGivingUpOnInstance` now pages when more than half of one instance's calls on a route are given up on, and `SomeCallersGivingUp` is a ticket when more than 15% of a route's are, over half an hour. `CallersMostlyRefusedByInstance` is the same ticket as `CallersMostlyRefused` for one instance, which had the same hole. Alertmanager holds these back while the alert for the whole route fires.
- A stream, or a finished reply, whose client left before its last byte is now `cause="client_closed"` in the access log and in `inferroute_http_responses_total`. It was `none`, a call served, so a provider that stalled every stream looked healthy. The status and the bill do not change.
- `InferRouteAbsent` pages when no gateway is scraped at all. Tickets: `GatewayOverloaded`, `LatencyP95High` (over 120 s), `ProviderRateLimiting` (over 10% of a provider's calls) and `ProviderRefusesCallers` (a 4xx on over 20% of its calls from 3 tenants or more, or over 90% whoever calls), read from the new `inferroute_provider_caller_errors_total`, a tenant refused only once included. `Watchdog` always fires: point its receiver at a service that calls you when it stops.
- Proof: `ops/prometheus/alerts.test.yml` has a case for each, the hour of total failure and a healthy hour with every caller mistake in it that raises nothing but the watchdog. The cases that last many hours are in `alerts.days.test.yml`, evaluated every 10 minutes: they took half of promtool's time. Each share, floor and wait has a case just over it and one just under in `alerts.limits.test.yml`: moved by a quarter, a number fails one of them. A case where every health check, scrape and unknown path goes wrong raises nothing. All three files name the order of the rule groups: promtool takes them in a random one otherwise, and a case could pass on one run and fail on the next.
- What stays unseen is in OPERATIONS.md, under each alert: one tenant or one model failing alone, fewer than 10 failures of a route in 6 hours (or 20 leavers or refusals in 10 minutes), a hang that makes at most 15% of a route's callers leave and at most half of any one instance's (spread over the instances, or on one of them), refusals for one cause that are half of the calls or fewer, and requests that never reach the gateway.

**The image is built and run before it ships (RUN-P2)**

- `ops/smoke_image.sh` (`make smoke-image`, CI's `image` job) builds the image, starts it from `ops/deploy/compose.yml` with Redis, Postgres and a fake provider, waits for ready, makes a call, and stops it with SIGTERM while a call is in flight. That call takes 15 s, well past the 5 s drain, so an image that cuts calls off right after the drain fails. Run on a16c904 on 2026-12-28: it passed. Its steps are also tested against real gateway processes behind a stand-in for `docker` (`tests/ops/test_smoke_image.py`).
- `ops/deploy/compose.yml` is one host's deployment: the gateway, its ledger and cache Redis, Postgres, the nightly backup, Prometheus and Alertmanager. Only loopback ports are published, and it does not start without its passwords.

**Which build is it (RUN-O4)**

- `--build-arg BUILD_COMMIT=...` puts the commit in the image; `inferroute_build_info{version, commit}` and the traces' `service.version` say it. The operator's `/v1/health` shows it too once the lane's patch to `app/gateway/routes.py` is in.

**Tracing (RUN-O5, RUN-O6, RUN-O8)**

- LangSmith is gone from the settings and README: that backend recorded nothing. `INFERROUTE_TRACING_SERVICE=langsmith` now stops the start with a message that says so. Leftover `INFERROUTE_LANGSMITH_*` settings only log a warning.
- A caller's `traceparent` that says "not sampled" is obeyed: nothing of that call goes to the OTLP exporter or to Langfuse. Before, the flag was overwritten with "sampled".
- `INFERROUTE_TRACE_SAMPLE_RATIO` (1, all of them) is the share exported of the traces the gateway starts itself. A trace with a failure in it is always exported. Langfuse keeps every call, because its cost figures are sums.
- `inferroute_trace_spans_exported_total{outcome}` counts the spans that reached the collector (`exported`), those it did not take (`failed`), and those the export queue had no room for while it hung (`dropped`), which are most of what an outage loses. When the queue is full the newest span is dropped, where the library dropped the oldest.
- The duration histograms have buckets at 300, 600 and 1800 s, so a slow call is no longer "over 120 s" and nothing more.

**The runbook (RUN-P4)**

- It said a quota fails open while the ledger Redis is down (every tenant is refused, by default) and that SIGKILL loses the usage of calls in flight (the attempt journal bills them). The five places are corrected. `tests/ops/test_failure_table.py` now ties each row of "Failure modes" to the test or alert case that proves it, its error codes to what that test expects, and its defaults to the settings. It also holds the words an operator acts on (who is refused, what is billed, what is lost), in each row and in the four other places that repeat them, and refuses the wrong statements the runbook used to make: each of the five, put back, fails. It reads words, not meaning, so a wrong sentence of a new kind is still for a reviewer to see.

**Backups (RUN-P5)**

- `ops/backup/nightly.sh`, the `backup` service of the deployment, runs `pg_backup.sh` each day at `BACKUP_HOUR_UTC` (2), at once when it starts and the last such hour has no backup, and again every 15 minutes after a failure. `pg_backup.sh` writes `inferroute_backup_last_success_timestamp_seconds` when `BACKUP_METRICS_FILE` is set, and `BackupStale` fires when that is over 26 hours old, or missing. Once a dump is in place the run has succeeded: a metric that cannot be written, or an old dump that cannot be removed, is a warning, not a second full dump. The copies stay on the same host until the owner ships them elsewhere.

**CI (SEC-N5)**

- `actions/checkout` and `actions/setup-python` are pinned by commit, and move from v4 and v5 to v7. `actions/upload-artifact` stays at v4 (v4.6.2). `make audit` runs pip-audit on the three lock files, on each push and each night (**not run yet**: it needs the network). `make secret-scan` (`ci/secret_scan.py`) looks for credentials in the tracked files and in every line the history added, merges included, and never prints one. The gateway's own secrets are random text with no shape, so the scan finds those by the name they are given to (`..._TOKEN`, `_SECRET`, `_KEY`, `_PASSWORD`). It finds a password with symbols in it, and a JSON web token wherever it stands. A model's name beside a `..._TOKEN` or a `..._KEY` is not a finding: a test holds that for every model the gateway prices. Its header says what it cannot see. Run here on everything but the `.env` files, it found four made-up values in tests, now listed with two more that lanes edge and wire bring.
- The nightly job runs all of `tests/smoke`, so lane cache's load tests run there once merged.

**Defaults taken**

- Default taken 2026-12-26, owner to confirm: the objective is 99.5% of requests, with the burn rates above and a floor of 10 failures.
- Default taken 2026-12-26, owner to confirm: the ticket thresholds: p95 over 120 s, 10% of a provider's calls rate-limited, 20% refused from 3 tenants or 90% from any.
- Default taken 2026-12-26, owner to confirm: half of a route's calls given up on is a page, half refused for one cause is a ticket, each over 10 minutes with at least 20 of them, for the route or for one instance. Over 15% of a route's calls given up on in 30 minutes is a ticket.
- Default taken 2026-12-26, owner to confirm: `BackupStale` is a ticket, and also fires where no backup job reports.
- Default taken 2026-12-26, owner to confirm: every trace is exported (`TRACE_SAMPLE_RATIO=1`); a caller's "not sampled" hides its failures too; Langfuse ignores the ratio.
- Default taken 2026-12-26, owner to confirm: `langsmith` as the tracing service is refused at start, and its leftover settings are only warned about.
- Default taken 2026-12-26, owner to confirm: the shipped deployment is one host with one gateway, and the backup runs at 02:00 UTC.
- Default taken 2026-12-26, owner to confirm: the secret scan is a small script of our own, not gitleaks.

**Left for later**

- The receivers in `ops/alertmanager/alertmanager.yml`, the watchdog's included, are placeholders: no alert reaches a person until the owner fills them in.

## Lane gate (2026-12-27): what changed and why

The findings of the last review on the edge, the adapters and the usage writer. Each was reproduced first, and each fix has a test that fails without it.

### EDGE-U1: an error could repeat megabytes of the caller's own text

- Reproduced: a 400 names the place of the mistake, and a place holds the caller's own field names. One field name of 28 MiB came back three times in an 86 MiB answer, held the loop for 205 to 573 ms and took a process from 191 to 1,162 MiB. A wide content part `type` or `tool_choice` did the same with 57 and 76 MiB.
- A field name longer than 4,096 bytes is now a 400 `json_key_too_long`, found while the body arrives and before it is parsed. Names inside a tool call's `arguments` are not limited: a model wrote those, and no error repeats them.
- Every error reply has a bound, whoever wrote the text: 800 characters for `message`, 200 for `type`, `code` and `param`. What is cut keeps its beginning and its end, with `[...]` between them.
- Measured: the 28 MiB name is answered with 223 bytes in 1 to 2 ms of loop time, and the process goes from 194 to 220 MiB. No error in the probes is over 5 KB. Eight such bodies from eight tenants peak at 378 MiB, where they took 1,304.

### SK3-1: a provider's odd error became the gateway's own fault

- Reproduced: an error whose `type`, `code` or `param` is a number, a list or an object broke the code that reads errors. The caller's 400 became a 502 billed `maybe`, and a few of them opened the breaker of a healthy provider.
- Those fields are now read as whatever JSON they are. The status decides: a 400, 422 or 429 stays one, billed `no`, plain and streamed, on the first call and on the sixth.
- A `Retry-After` too large for a number is ignored. It raised.

### SK3-2 and SK3-4: a paid answer was lost over a detail

- **Half of a letter in a reply** (SK3-2). JSON can carry half of a surrogate pair (`"\ud83d"`), and no UTF-8 reply can. Such an answer was a 500 after the provider was paid. It is now served with U+FFFD in place of the half letter. In a stream, two halves that come in two chunks are joined into the letter they make.
- **A broken field beside a good answer** (SK3-2). `completion_tokens_details` holding `NaN`, text or lists was the same 500 on OpenAI. Only its counts are passed on now.
- **Token counts no provider sends** (SK3-4). A count above 1,000,000,000, alone or in the sum of its parts, is read as no usage. Before, the sum of three legal counts could pass the limit and lose the answer.
- **Claude's own unreadable usage** (found on the way). The Claude adapter answered a 502 for a good reply whose `usage` could not be read. It now serves the reply with an unknown cost, as the OpenAI adapter does.

### SK3-3 and FLOW-SK3-1 to 3: streams and the usage writer

- A stream that finished without readable usage gave its token quota an estimate, where a plain call keeps its whole hold. Both keep the whole hold now. A stream that broke off keeps the estimate of what it sent.
- A journal whose permissions are put right is billed at the next pass. An idle instance has no pass until the next call or a restart, and OPERATIONS now says that. The sentence was wrong, not the code: a retry on a timer would log an ERROR every 5 s for a file that belongs to another user's running process.
- One outbox line of brackets that Python can read and cannot write held back every row after it. It is dropped with an ERROR now.
- The comment above `COST_STATUS_HEADER` and one in `tests/gateway/test_streaming.py` say what the code does.

### EDGE-U2: bodies counted for less than they hold

- Reproduced with tracemalloc at the moment the provider is called. Text was exact. An image for Claude held 1.5 times its count, because its data is copied out of the data URL. 4,000 short messages held 2.9 times theirs, small tools and tool calls 2 times.
- An object, a list or a named field now counts 288 bytes, and a bare value in a list 64 as before, so token ids for embeddings cost no more room. An image sent as a data URL counts once more. A call now holds at most 1.04 times its count in every shape measured. Some shapes are counted too high: a tool list with 19,000 properties at 1.5 to 1.8 times, JSON in arguments for an OpenAI-compatible provider more.
- A body refused for its image or its arguments gives its room back at once. Of eight 28 MB images from four tenants, one was served where three fit; now all three are.
- Measured on macOS, those eight images peak at 750 MiB (658 with `MallocLargeCache=0`), where five were let in and took 855 (728). 60 tool lists of 19,000 properties with 300 chats of 680 messages peak at 451 MiB, where they took 868.

### EDGE-U3: a large legal body held the loop for all its passes together

- The text check, the validation, the token bound and the cache key each go over the whole body, one after the other. For a body of 1 MiB or more the loop now gets a turn between them.
- **The text check itself goes in steps** (GATE-SK3; `app/gateway/text_check.py`). It wrote the whole body out as JSON and encoded it, in one step: 139 ms for 28.6 MiB with one emoji on a quiet laptop, and up to 241 ms on a loaded one, so the 82 to 135 ms this entry first gave were too low. It now looks at 256 K letters at a time, 0.7 ms at most, and at far fewer bytes: 8 ms in all for the same body. Many small values cost more in all (100,000 numbers: 33 ms, where it was 2), and a small chat 0.005 ms.
- Measured with quota, budget and exact cache on, as CPU time of the longest step, 28 to 30 MiB with an emoji. Before this lane: 229 to 333 ms, on a loaded laptop. Now, up to the provider's own write: 47 to 95 ms in one probe and 52 to 149 ms in another. The write is one step of the Claude SDK and the longest: 99 to 217 ms (212 to 310 ms on the loaded laptop). Three runs of each shape, at a load average of 5 to 8; under load every figure is higher.

### GATE-SK1: a long `model` held the loop for more than a second

- Reproduced: a `model` of 28 million letters was read letter by letter for control characters before its length was looked at. The free 400 held the loop for 1.1 to 1.8 s, and any key could send it again and again.
- The length is checked first now. The same body holds the loop for 2 ms, and gets the same 400. A name that is both too long and holds a control character is refused for its length.

### GATE-FX1: a small body with long field names could take gigabytes (found on the way)

- Reproduced: when a body held half of a surrogate pair, the check wrote down the full place of every value to name the one at fault. A place holds all the names above it, so 90 KiB with 20 long names above 4,000 numbers took 306 MiB. The limits allow 90 names above 80,000 numbers in 587 KiB: about 27 GiB by the same sum (not run).
- The place is put together once, for the error. The 587 KiB body now takes 2 MiB and gets its 400. Of several wrong texts, the first in the body is named, where it was one near the end.

### GATE-SK2: an embeddings answer that is paid for and cannot be used

- An embedding call whose answer cannot be used is booked as a chat's is: a 502 `unusable_reply` billed `yes`, a usage row `attempt:unusable`, charged at what the provider says it billed, or at the bound when it does not say. For `/v1/embeddings`, `/v1/rag/query` and `/v1/rag/upsert`. A chat whose retrieval failed that way books the embedding and stays billed `no`, since no model call was made.
- The client reads the answer with the chat adapters' rules (`app/rag/embeddings.py`). Good vectors beside a `usage` that is no count (a list, text, a negative or fractional number, zero, `true`, one above 1,000,000,000) are served and charged at the bound. They were a 500 billed `no`, or charged as written: three billion tokens were $60 to a tenant with a $5 cap.
- An answer without one vector of finite float32 numbers for each input is the 502 above. It was a 500, or passed on as it was: `null` for a vector, or fewer vectors than inputs.
- A 200 with neither vectors nor a count of tokens, or nested too deep to read, is a 502 billed `no`, as on chat.

### Tests that depended on speed

- Two tests of the `: keep-alive` comments gave a stream a fixed time to be silent, and failed on a loaded machine. The provider's silence now ends when the third comment has been seen.

**Decisions**

- Default taken 2026-12-27, owner to confirm: a field name may have 4,096 bytes, and names in a tool call's `arguments` any length. Why: no API has a name of that size, and a model may write one.
- Default taken 2026-12-27, owner to confirm: 800 characters for an error's message and 200 for its other fields. Why: long enough for every message the gateway writes and for a provider's 500 characters.
- Default taken 2026-12-27, owner to confirm: half of a letter in a reply becomes U+FFFD. Why: the answer is paid for, and the rest of it is good.
- Default taken 2026-12-27, owner to confirm: a finished stream without readable usage keeps its whole token hold. Why: plain calls do, and an estimate can be too low. On a server that never reports usage every stream pays its hold; a smaller `max_tokens` makes it smaller.
- Default taken 2026-12-27, owner to confirm: an idle instance does not retry a journal it may not open. Why: see FLOW-SK3-1.
- Default taken 2026-12-27, owner to confirm: the cost of an embeddings answer nobody can use is the tenant's, as for a chat's. Why: the provider billed it, and `yes` tells the caller so.
- Default taken 2026-12-27, owner to confirm: an image counts three times its size for every provider. Why: which one serves the call is not known when the body is counted, and Claude's adapter holds that much.

## Lane rest (2026-12-27): what changed and why

What the last re-check left open in routing, the caches, the alerts and the secret scan. Each gap was reproduced first, and each new test fails with its fix taken out.

**One "busy" answer from a vLLM replica started a wave of refusals (SK3-ROUTE-1)**

- Reproduced in a simulation: three replicas that refuse above 10 calls at once, clients that ask again after 1 s, 60% load, and one 429. The replica that said "busy" came last for 10 s however full the others were. Its share pushed the next one over its limit, then the next, and the refusals had not stopped after two minutes.
- The others now come first only while they have room, by the load bound the routing already uses (1.25 times the average number of calls in flight). Past it, the call goes to the busy replica, which answers for itself. In the simulation at most 5 calls are refused, all in the first minute, at 60% to 80% load, with 2, 3 and 4 replicas, for a 429 and a 503, with a named wait and without. An idle replica still takes a busy one's callers, as before.
- The rule holds only while some replica is busy. Its first version ran on every pick, and with nobody busy it kept a prompt from the replica that holds its prefix in 11% to 23% of random loads: the prefix cache hit rate of the repo's own simulation fell from 80.3% to 75.3% with 8 replicas at 24 calls a second. With nobody busy each policy now picks as it did before this change, in 36,000 random cases, and the hit rates are the old ones (SK4-ROUTE-1).
- At 90% load and more the simulated replicas refuse calls all the time, about as many with the rule as without it (104 and 118 in two minutes). That is too little capacity, and no routing rule mends it.
- Not checked: which model servers refuse above a limit. The wave needs one that does, or a proxy in front that does. (`app/routing/replicas.py`; `tests/routing/test_busy_wave.py` runs two minutes of it in virtual time, so a slow machine changes nothing)

**Callers were told to wait 60 s for a replica that is tested again in 15 s (SK3-ROUTE-3)**

- With one replica's breaker open and the other asking for 60 s, the `Retry-After` was the second one's. It is now the time until the first replica may take a call: the end of a wait, a breaker's next test, or the end of a cooldown. (`app/routing/replicas.py`)

**A result made while Postgres was away was cached for every instance (CACHE-SK10)**

- Reproduced with two instances on one Postgres and one cache. One lost Postgres, was asked about a document, found nothing, and the empty result and the chat reply made without it were cached. With Postgres back, both instances served them: up to 30 minutes for `/v1/rag/query`, an hour for a chat.
- A search that could not ask Postgres is now marked, and neither its result nor the chat reply made from it is stored, in any cache. So is a search made before the keyword index has been loaded at a start. The caller still gets the answer, as before. (`app/rag/degraded.py`, `store.py`, `rag_service.py`, `app/cache/pipeline.py`)
- What it costs: while an instance cannot reach Postgres, every chat with a `namespace` there goes to the provider and is billed, and every `/v1/rag/query` pays for its embedding. Identical calls in flight are still shared.
- A Postgres that answers and has no RAG table (no pgvector) is not away: memory is all there is, and results are cached as before. A test now holds this after the load at a start too, as every gateway makes it (SK4-CACHE-1).

**Cache sharing did not return when a retry reached another instance (CACHE-SK11)**

- An upsert answered with `persisted: false` marks the instance's documents as its own, and its cache is kept apart. The retry often reaches another instance, which stores the document, and the first one stayed apart until it restarted.
- After a search that Postgres answered, the instance asks whether Postgres has those documents with the same text, at most every 30 s for each namespace, and shares its cache again when it has them all. With another text there it stays apart, since it can still find its old text by keyword; that ends when it takes the document itself, drops it from memory or restarts. A search answered from the instance's own cache does not ask, so sharing can take as long as those entries last.

**The secret scan missed the gateway's own secrets in ordinary Python (OPS-T1)**

- 1,000 random secrets in each of five shapes, and none was found: `setenv("ADMIN_TOKEN", "...")`, `ADMIN_TOKEN: str = "..."`, `SecretStr("...")`, `getenv("ADMIN_TOKEN") or "..."` and `b"..."`. Nor after names ending in TOKENS, CREDENTIALS, PASSPHRASE, SECRET_VALUE, or PASS with nothing before it (`DBPASS`). All of these are found now: the same probe finds at least 99% of 1,000 random values in each.
- So are values in a bracket (`("...")`, `["..."]`, `{"..."}`), in triple quotes on one line, in an f-string with no field in it, given as `value="..."`, or after a type with a call in it (`Annotated[str, Field(min_length=1)]`). None of 300 values in each was found before, and at least 99% are now (SK4-OPS-1). Still unseen, and named in the docstring: a value after the first in a list, a raw string (`r"..."` is a pattern), and a value whose type has a quoted text in it.
- `make secret-scan` is clean on this repo's files and history with no new line in the allow list. To keep it so, a constant's name, a path and a query string are not taken for values. What the scan cannot see is in its docstring, a call broken over two lines included.

**The windows of the recording rules are held by a test (OPS-T2)**

- `ratio_rate5m` could read two minutes, and `ratio_rate1d` three days, with every promtool case passing. Each recorded name must now say the window that its expression reads.

**A hang that stays silent is described as it is (OPS-T3)**

- OPERATIONS.md named only a hang spread over the instances. One instance that hangs on just under half of its own calls is silent too, when that is 15% of the route's calls or less. It says so now, and a promtool case holds it, with a hang of a little over half as the control. No rule changed: a lower limit for one instance would page for people who stop an answer they no longer want.

**The nightly job was red on a processor nobody had measured (CACHE-SK8)**

- `benchmarks/results/cpu_per_call.json` has no x86_64 figure, and the CPU test failed without one, where the nightly job runs. It now records this run's figure, says "NOTHING COMPARED" in a warning at the end of the run, and passes. The job keeps the file as the artifact `cpu-per-call`.
- Until somebody commits that file, the nightly job does not notice a call that got dearer on x86_64. The arm64 figure is still the one from 2026-12-26: this laptop was too busy to record a new one.

**A hanging provider whose callers all give up early: looked at again, and left (SK2-ROUTE-5)**

- A call cut off by its own deadline still counts on no breaker. Having the adapters report the head of a reply would tell a hang from thinking for streams only: a plain reply sends its head when it is done. Counting the cut without that would let two tenants with short deadlines close a healthy provider to everyone. A test now holds this choice.
- What limits it already: a provider that hangs altogether hangs its health probe too, and leaves routing after three failed probes in a row (10 s apart, 5 s each). What is left is a provider that lists its models and hangs on the calls. Those calls end as 504s, which the failure alerts count.

**What a caller will notice**

- From several vLLM replicas under load, fewer 429s and 503s after one replica was busy, and a shorter `Retry-After` when a replica is back sooner than the one that asked for a wait.
- While Postgres is away, a repeated question with a `namespace` is not served from the cache: it is asked again, and billed.

**Defaults taken**

- Default taken 2026-12-27, owner to confirm: while Postgres is away, a repeated RAG question costs a new call rather than risk a poorer answer that outlives the outage.
- Default taken 2026-12-27, owner to confirm: when the other replicas are past the load bound, the busy replica is asked again, though it may refuse.
- Default taken 2026-12-27, owner to confirm: the nightly CPU test passes, with a warning, on a kind of processor that has no figure.
- Default taken 2026-12-27, owner to confirm: a call cut off by its own deadline still counts on no breaker.

## Lane health (2026-12-27): what changed and why

What the re-score found in provider health and in what the operator can see. Each gap that changed code has tests that fail on the code before it; the control cases pass on both.

**A failing models list took a working provider away from everybody (ROUTE-N1)**

- The health check asks a provider for its models list, because a real call is paid for. When the list failed and chat worked (a rate limit on the list, a proxy that does not pass it, a key that may not read it), three probes later every call for that provider's models was a 503 `no_provider_available`, for every tenant, though no call had failed.
- The rule now depends on how the probe failed. A provider whose list answered with an error is asked when no healthy provider can take the call, and its breaker refuses it if its calls fail or time out too: callers then get the 503 with the breaker's own `Retry-After`. One that did not answer, or whose vLLM server lacks its model, gets no call, as before: a call only it could take is a 503 at once. The same holds for a named model, for `"auto"`, for a tenant's routing config, which still never goes outside its list, and among the replicas of a vLLM pool. (`routable()` in `app/routing/provider_registry.py`; `UNSURE` in `app/adapters/base.py`; `routing_service.py`, `dynamic_router.py`, `replicas.py`)
- Two earlier versions were withdrawn after independent checks. The first asked every unhealthy provider: a hung one kept each call until the read timeout, billed it as maybe run, and at a few calls a second took every place the gateway has, so a tenant of a healthy provider got 503s. The second tried a provider with a failing list after the healthy ones: its 404, 502 or timeout took the place of the healthy one's 429 with a `Retry-After`.
- An unhealthy provider has 4 calls at a time until one succeeds, to any of its models, since its calls may hang though its list answers. More get a 503 `no_provider_available` with `Retry-After: 1`. (`UNPROVEN_CALLS`; counted as `unhealthy` in `inferroute_provider_held_back_total`)
- For `"auto"`, what a model can do now comes before health. With the only provider that reads images failing its probe, and a healthy one that does not read them, the caller got a 400 `unsupported_content`. It is asked now. (`_able_to_answer()`)
- A probe says less than a call, so a provider that has served its default model since the check before passes a failing probe, and comes back at the next one. No older call counts: a provider that hangs would stay longer. A stream counts when it ends well, not when it starts. Only the default model counts: a vLLM server that serves another model must not hide that its own is gone. (`app/routing/health_checker.py`)
- A probe answered 429 is a provider that is up. One answered 503 or 529 proves nothing for a hosted provider and changes nothing. For vLLM a 503 is still down: it is a proxy with no server behind it. (`app/adapters/base.py` `shows_up()`)
- What it costs: with no healthy provider, one whose list and calls both fail takes a few failed calls until its breaker opens, where callers got a 503 at once.
- What stays as it was: one whose list hangs while its calls work is refused once no call has been served between two checks. And when a healthy provider fails its calls, one whose list fails is not tried in its place.
- Known limits. In a vLLM pool with no replica up, one that did not answer its probe gets no call while another's list was answered with an error, also when that other one's calls fail and its breaker opens: until the next good probe the callers get 502s, then 503s. A provider that answers 404 to its list and to its calls never opens a breaker, since a 404 is taken for the caller's wrong model name: ProviderOutOfRouting is a ticket for it, and no page. A long stream proves the provider only when it ends, so four of them at the start of an outage hold everyone else off until the first is over.
- Five existing tests stated the old rule, a 503 on the probe's word alone. They now state the new one. (`tests/routing/test_probe_against_calls.py` is new)

**Calls held back after a provider's 429 counted as the caller's own rate limit (RUN-N1)**

- After a 429 with a `Retry-After`, the gateway answers the next calls itself until the time is over. No provider was noted for them, so the cause was `rate_limited`, the caller's own limit, which the failure page leaves out. With the only provider for a model at its limit, nearly every call failed and nothing fired.
- Such a call now names the provider that asked for the wait, and its cause is `provider_rate_limited` or `provider_overloaded`, on the access line and in the metric. So does one that joined an identical call in flight. A tenant past its share of the account's limit (`upstream_share_exhausted`) counts there too, as it did for chat: it is inside its own plan, and the account is the operator's.
- While only one tenant has been told to wait, what it sends before the wait is over has a cause of its own, `told_to_wait`, which the failure page leaves out and CallersMostlyRefused counts. One client that ignored a 429 and asked once a second would page on-call otherwise, with every other tenant served. The provider's own 429 still counts, and so does every call held back once a second tenant is told. The held calls are out of both sides of the ratio, as every cause of the callers' own is. So where hardly anybody else calls, the provider's own 429s are most of what is left, and still page.
- `inferroute_provider_held_back_total{provider, cause}` counts them (`rate_limited`, `overloaded`, `share_used_up`, `gateway_busy`). They used to be in `inferroute_provider_attempts_total` as the provider's errors, or nowhere; nothing was sent, so they are no attempt. ProviderRateLimiting and ProviderErrorRatioHigh add the ones that are the provider's.
- How the two gaps meet: a provider that answers 429 stays healthy and closes its breaker, the hold keeps calls off it until the time it named, and the metrics and the page say that callers fail because of it. (`app/observability/attempts.py`, `access_log.py`, `app/gateway/errors.py`, `app/resilience/failover.py`; `tests/gateway/test_held_back_calls.py`)

**Nothing asked readiness, so InferRouteNotReady could not fire (RUN-N6)**

- `inferroute_dependency_up` was set only when somebody asked `/v1/health/ready`. In `ops/deploy/compose.yml` nobody does: the image's probe asks liveness, and Prometheus asks `/metrics`.
- The gateway now runs the checks itself every 15 s, and stops before its stores close. A load balancer's question still shares a verdict less than 1 s old. (`Readiness.watch` in `app/gateway/readiness.py`, `app/main.py`)
- InferRouteDependenciesUnchecked is a ticket for an instance that is scraped and does not export the gauge.

**Five more signals have an alert (RUN-N2)**

- Tickets, each with a promtool case and a runbook section: ProviderOutOfRouting, CallsInterrupted, CacheRedisBreakerOpen, TraceSpansLost, and InferRouteDependenciesUnchecked above. ProviderOutOfRouting asks only after a provider that was healthy within the week, because vLLM is always registered, also where no server runs.

**Health checks and scrapes filled the logs and the trace store (RUN-N3)**

- Some 30,000 access lines and spans a day for each idle instance. One that is answered well is now a `DEBUG` line and no span, and still counts in the metrics. One that fails keeps its line. (`app/observability/access_log.py`, `app/gateway/middleware.py`)

**The dashboard answers the runbook's first questions (RUN-N4)**

- Six panels: failure ratio by route, failed requests by cause and provider, requests by build, calls lost to a provider's rate limit, calls in flight, and calls refused because the gateway was full. "Provider error ratio" now reads what its alert reads.

**An unknown stop reason of Claude's was a finished answer (WIRE-N3)**

- `pause_turn`, `server_timeout` and any reason added later became `finish_reason` `stop`, and the reply could be cached. They are `length` now, a tool call the reply ended in is dropped, and the reply is not cached. The gateway asks for nothing that brings one today. (`app/adapters/anthropic.py`, `app/cache/pipeline.py`)

**Strict schemas on OpenAI-compatible servers are described as they are (WIRE-N1)**

- The gateway checks a reply against a strict schema on Claude only. The README says so now, and that on OpenAI, Groq and vLLM a server that ignores the schema gives a 200. Checking there too is a larger change, and the owner's to decide. No code changed.

**Left**

- One tenant or one model that fails alone still raises no alert (RUN-N5): the threshold needs real traffic.
- No Kubernetes manifest (RUN-N8): where the outbox lives when a pod is replaced is a decision, and nothing here can prove a manifest.
- Closed 2026-12-28 (RUN-N7): `make smoke-image` built the image at a16c904, ran it with Redis, Postgres and a fake provider, had a chat answered, and stopped it with SIGTERM while a call was in flight; it exited with 0 after 16 s. CI's `image` job repeats this for every push.

**Defaults taken**

- Default taken 2026-12-27, owner to confirm: with no healthy provider, calls go to one whose models list answered with an error, 4 at a time until one succeeds, and its breaker decides; never to one that did not answer.
- Default taken 2026-12-27, owner to confirm: what one tenant sends into a wait that only it was told does not count toward the failure page.
- Default taken 2026-12-27, owner to confirm: a call served since the check before outweighs a failing probe.
- Default taken 2026-12-27, owner to confirm: a tenant past its share of the provider's limit counts as a failure, not as the caller's doing.
- Default taken 2026-12-27, owner to confirm: the gateway checks its dependencies every 15 s, and the thresholds of the five new tickets.

## Lane tenant (2026-12-27): what changed and why

What one tenant could do to the others on the same process, and two gaps in the money. Each gap has tests that fail on the code before it. "Held" is CPU time in one step of the event loop, in which no other tenant's call moves, measured on the real app with the shipped default settings, fake providers and a Redis (one laptop core; a cloud vCPU can be slower).

**A long `auto` prompt froze the gateway for everybody (SEC-R1)**

- The classifier searched the whole prompt once for each of 55 keywords, on the event loop: 1.8 s for 5 MiB, so about 10 s for 28 MiB. The test harness routes round robin, so no test saw the shipped strategy.
- The keywords are now found in one pass, over at most 65,536 characters: all of a prompt up to that length, and the first and last 32,768 of a longer one (the instructions are at the start, the question usually at the end). The length rule still sees the whole length. A thread would not have helped: Python's regex engine holds the interpreter lock. (`app/routing/strategies.py`; the classifier had a copy of the same rules, and now uses these)
- Prompts up to 65,536 characters are classified as before: 1,500 random prompts are held to the old rules by a test. A longer one can come out differently when its keywords are only in its middle.

**Three more roads to the same freeze (SEC-R1)**

| One request | Held before | Now |
|---|---|---|
| `auto`, a 5 MiB prompt (28 MiB) | 1.83 s (about 10 s) | under 0.01 s (0.06 s) |
| `/v1/rag/query`, or a chat with a `namespace`: a 32 KB query over 200 documents of 32 KB, all different words | 21.1 s | 0.14 s |
| `/v1/embeddings`, 2,048 inputs, text-embedding-3-large, floats (77 MiB) | 4.60 s | 0.03 s |
| the same with text-embedding-3-small (38 MiB) | 1.63 s | under 0.01 s |
| tool call arguments: 28 MiB of `e.e.` | 0.84 s | 0.12 s |

- Keyword search (BM25) counted each word of the query again in every document. The counts are now made once, when the document is stored. The scores are the same. (`app/rag/store.py`)
- An embeddings reply is read, checked and written 16 vectors at a time, with the loop let go in between. The JSON is what FastAPI wrote. (`app/rag/embeddings.py`, `app/gateway/embeddings.py`)
- The budget looked for numbers that grow with a regex that was slow on `e` and `.`. It now looks in the text's outline (`bytes.translate`). (`app/budget/estimate.py`)
- `tests/loop_steps.py` gives any test the longest step of the loop. (`tests/gateway/test_loop_held.py`)

**What stays.** Some 120 other shapes of request were measured. The longest steps left, each one tenant can ask for again and again: a RAG upsert full of metadata 0.28 s; a 28 MiB text with an emoji 0.16 to 0.23 s; a 28 MiB chat with a `namespace` 0.18 s (its keyword search reads 65,536 characters of the message at most, half from each end: 25 MiB of different words had held the loop for 0.9 s); 28 MiB of tool call arguments 0.07 to 0.14 s; a full keyword search 0.14 s; a search of 1,500 to 2,000 documents in memory (Postgres away, or without them) 0.11 s; images, predictions and plain text of 28 MiB 0.05 to 0.10 s. Everything else was at 0.06 s or less. The semantic cache (off by default) was not measured.

**One tenant's `/v1/usage` reads could take the loop and every Postgres connection (SEC-R2)**

- `group_by=metadata.run_id` has a group per run. 30,000 runs were a 4.8 MiB answer that held the loop for 0.6 s, and 15 such reads took all ten connections, so a key the instance had not seen waited 36 s (on a loaded machine).
- An answer now has at most 1,000 groups, with `has_more` and `after=<last key>` for the rest. `totals` still count everything: past 1,000 groups Postgres sums them in a second query.
- Each caller has one read at a time, and all callers together a fifth of the pool (2 of 10, and 2 of any pool of 4 or more). The others wait their turn for up to 5 s, so a dashboard that sends five reads at once gets all five. Past that, a caller held up by its own reads gets a 429, and one held up by others' the `"usage_store": "unavailable"` it gets when Postgres is down, with a line in the log. A read may take 10 s, both of its queries together (a query had 30).
- A read not done in 1 s begins again among the slow ones, which never have every place. Without that, an independent check found, two tenants whose reads took 9 s left the others 41 of 79 reads. The cost: a slow read is up to 1 s slower. With a pool of 3 or fewer there is one place, and slow reads can keep it. Callers with slow reads wait for each other: with four of them at 9 s a read, most of their own reads are refused. (`app/gateway/usage.py`; `tests/gateway/test_usage_reads_postgres.py`, on a real Postgres)

**A call over midnight was charged to two periods (MONEY-R1)**

- The ledger charged the day and month the hold was taken in, and the usage row is dated when the call ends. So the night's reconcile found the new month short of the row, and raised it: a $50 call was $50 in December and $50 in January. The bill was right; the caps were not.
- A call is now charged to the periods it ends in, and its hold is given back in the ones it was taken in, in the same script. No schema change, and either release can settle what the other reserved. (`BudgetHold._settle`, `scopes_at()` in `app/budget/ledger.py`)
- What stays: a call that ends in the milliseconds between its charge and its row, either side of midnight, is still counted in both, and so is one whose settle never came and whose hold expired. Both make a cap refuse early, never late. So does a settle that comes after its hold expired and after the night's reconcile had counted its row. And a new period can pass its cap by what was in flight at midnight: those calls were held against the old one. The parent spent the same and did not show it. Token quotas still count a call where it began.

**An unused `prediction` was held at the input rate (MONEY-R2)**

- OpenAI bills the tokens of a `prediction` that the answer did not use at the output rate. The hold now has them at that rate, a token a byte, on top of the output cap, for a provider that is sent the field (OpenAI only). The token quota's hold has them too. With a fake provider that bills them that way, 5 calls at once on a cap for one all passed; now one does. (`output_token_bound()`; `tests/gateway/test_refusal_text_is_held.py`)
- Not checked against OpenAI itself: whether it counts them within the output cap or on top. If within, the hold is too high, and settles to the true cost.

**Left**

- RAG searches share the pool too, within the tenant's in-flight limit (30 by default): one tenant's slow searches can still take every connection for a while. Not measured.
- The limits on usage reads are per process.

**Defaults taken**

- Default taken 2026-12-27, owner to confirm: 65,536 characters of a prompt are classified, half from each end.
- Default taken 2026-12-27, owner to confirm: 1,000 groups an answer, one usage read at a time per caller, a fifth of the pool for all of them, 1 s before a read counts as slow, 10 s a read.
- Default taken 2026-12-27, owner to confirm: a call over midnight counts where it ends.
- Default taken 2026-12-27, owner to confirm: a prediction is held on top of the output cap.

## Lane perf (2026-12-27): what changed and why

What one process can take, and who is served when it is full. Each gap has tests that fail on the code before it.

**At about 100 calls a second one process collapsed, and every tenant with it (PERF-N1)**

- httpcore 1.0.9, under httpx, goes over its whole pool each time a request enters or leaves it, and once more for each idle connection it finds. With 400 calls in flight that was more than half of the process's CPU. The loop fell behind, and everyone waited.
- The calls to OpenAI, Groq and vLLM now go over several small clients of 32 connections behind one transport (`app/adapters/split_pool.py`). The limit is kept in front of them: a call waits, first come first served, only when every place is taken, for the same 5 s, and gets the same 503. The rest is as before: timeouts, HTTP/1.1, proxies from the environment, what is known of a request that was or was not sent (each small client is observed as the one was), and the close at shutdown.
- A call goes to the first client with room, so few calls share few connections and find them open. Clients that a burst leaves unused have their expired connections closed by a later call, as the one pool did.
- httpcore also loses a place for ever when a call is cancelled while an expired connection closes. A probe that cancelled a call at each of its steps showed it on a pool of one: cancelled at either of two of them, the place never came back. The small clients have no limit of their own, so a lost place refuses nobody, and the same steps are now a test (`tests/adapters/test_split_pool.py`).
- Claude's adapter is unchanged. Its SDK is on httpx2, whose pool goes over its connections once: 0.5 ms a call with 400 in flight, against 6.6 ms or more.
- Why not httpx2 for every provider: it is already a dependency and would do, but it trusts the system's certificates where httpx trusts certifi's, and some 30 test files stand on httpx's types. Worth doing on its own, and it would make the split unnecessary.

| Replies of 3 s, 110 calls a second, a plan of 510 in flight (two runs each, in turns, same machine) | Before | Now |
|---|---|---|
| CPU a call | 13.4 and 10.3 ms | 4.0 and 4.4 ms |
| The quiet tenant's slowest call | 7.4 and 7.9 s | 0.04 and 0.05 s |
| Times the Redis breaker opened | 6 and 2 | 0 and 0 |

At 150 calls a second, in the same runs, the quiet tenant's slowest call went from 8.0 and 7.6 s to 0.6 s.

**The Redis breaker opened on a Redis that was well (PERF-N1)**

- What timed out were connects to Redis (0.5 s): each takes a few rounds of the event loop, and the loop was late. Three in a row opened the breaker that the limits share, and every capped tenant got 503 `limits_unavailable` for 5 s.
- `app/core/loop_lateness.py` notes when the loop could not run a timer on time. A timeout counts against Redis only when the loop was on time for at least half of it. A Redis that is slow or hung does not make the loop late, so it still opens the breaker, on a loop that is a third busy too.
- The call whose check timed out is treated as before: a USD cap and a token quota refuse it (503, `Retry-After: 1`), a rate limit counts in the process, and what Redis may have counted meanwhile is given back as for any lost reply (MONEY-N2). No capped tenant passes a limit because of this. The next call asks Redis again, where it used to be refused for a cooldown.
- `inferroute_redis_late_loop_timeouts_total` counts them, and a warning says the instance has more work than one CPU can do. It has no alert of its own. (This said that LatencyP95High and the CPU show it first. No rule watched the CPU, and LatencyP95High counts from the moment the process takes a call up, so neither did: InferRouteCpuHigh and InferRouteLateLoop do since 2026-12-28, lane watch.)

**One plan could hold every place in the process (PERF-N2)**

- A limit scaled from the rate stops at half of `GATEWAY_MAX_IN_FLIGHT` (`INFERROUTE_TENANT_IN_FLIGHT_SHARE`). From 10,240 requests a minute it was all 512.
- The last sixteenth of the places, 32 of 512, are for tenants with at most one call in flight. So several large plans together, or one that asks for everything, leave a quiet tenant its place. At most one and not none: a place comes back a moment after the answer, so a tenant that calls again at once still holds the last one, and the first version refused it.
- A plan that sets a higher `max_in_flight` gets it. The admin API's reply (`PUT` and `GET`) and `python -m app.admin tenants set` carry `warnings` with what is left for the others, and the log has it.

**Nothing raised the load until the gateway broke (QUAL-N2)**

- Two nightly tests (`tests/smoke/test_busy_gateway.py`, `make test-load`), one gateway process each. One holds 400 calls with others arriving, and wants the quiet tenant served, the breaker shut, and a held call to cost at most 1.5 times one that is answered at once. Then it makes the loop late on purpose. The other fills the process with one large plan, then with two, then has every caller hang up.
- The load follows the machine: calls arrive at 40% of what it can answer, measured first, and are held longer on a slow one. The cost is in units of a reference task beside it. Other work can only make an attempt worse, so one good attempt of three passes. The breaker must stay shut in all of them.

**No current figures (PERF-15)**

- `make figures` measures added latency at 1, 8 and 32 at a time, an exact hit, a curve of calls in flight and the calls a second one process keeps up with, with the limits, a USD cap and the exact cache on. The result has the machine, the load, the date and the commit.
- Run on 2026-12-28 at 50f4e98 (load 2.6 on 12 cores); README and OPERATIONS.md have the figures. A run just before, on a busier machine (3.6), gave nearly the same and was not kept. One process keeps up with 150 calls a second, only just. "Sizing" no longer says that 512 in flight is what bounds an instance: with replies of a few seconds it is CPU. The advice to add instances is now at 0.5 s of CPU a second, not 0.6, because the limit was met at 0.57.

**What the independent check found (2026-12-28), fixed**

- A Redis that was really hung never opened the breaker while the loop was held 150 ms at a time: each request waited out every Redis step, for as long as the overload lasted. Late timeouts now count once Redis has answered nothing at all for two cooldowns (10 s): the same probe opens after 6 or 7 tries, 12 to 13 s. By time and not by number alone, since one long stall ends hundreds of commands in one moment.
- A late timeout of an older command let another test command through beside the one that was out. Only the test's own does now.
- An unused shard was closed inside the call that found it, which waited for that, and failed when it failed. It is dropped and closed in the background, the first shard too, which used to keep a burst's connections.
- A shard that could not be made (a proxy setting httpx refuses) lost a place.
- Tests for two lines that had none: a shard in use is not closed, and calls follow `HTTP_PROXY` and `NO_PROXY`.

**Left**

- A burst of several hundred calls that arrive in the same instant is worked off one after the other: 450 at once took about 1.6 s, the quiet tenant's among them. The loop serves in order of arrival.
- Two clients that are not split: the semantic cache's and RAG's embeddings, on httpx's default of 100 connections.
- On a machine with many times more work than processors, checks of the limits can time out and refuse calls (503, `Retry-After: 1`), as before.

**Defaults taken**

- Default taken 2026-12-27, owner to confirm: 32 connections to a small client.
- Default taken 2026-12-27, owner to confirm: a Redis timeout counts when the loop was on time for half of it.
- Default taken 2026-12-28, owner to confirm: two cooldowns without any answer before timeouts of a late loop count.
- Default taken 2026-12-27, owner to confirm: half of the places at most from a rate limit alone, and a sixteenth kept for tenants with at most one call in flight.
- Default taken 2026-12-27, owner to confirm: "keeps up" means every call answered and p95 of the added wait under 100 ms. The first rate that fails twice in a row ends the curve.

## Lane tests (2026-12-27): what changed and why

A review found that the mutation gate left out the code that writes the bill, streams, fails over and talks to the providers, and scored the tests 7.5 of 10. The new tests found one bug in the gateway, and the review of its fix found the same fault in Claude's adapter, the embeddings client and the health checks.

**An answer whose body cannot be read: the status decides**

httpx reads a body before it hands over the response, and raises when it cannot. It raises a `DecodingError` for broken compression, and does not count that among its transport errors. So an answer that had arrived was read as something else, and each client got it wrong in its own way:

| The provider's answer | Before | Now |
|---|---|---|
| A 4xx or 5xx, its body corrupt | OpenAI-compatible and Claude: "an error inside the gateway", billed `maybe`, no usage row. Embeddings: a 500 `internal_error` | That status with an empty body: billed `no`, `Retry-After` is kept, and the breaker and the failover treat it as they treat that status (a 429 or a 500 goes to the next provider, a 400 back to the caller) |
| A 4xx or 5xx, the connection dropped in its body | OpenAI-compatible and embeddings: taken for a call that may have run, so charged at its bound and sent to no other provider. Claude: right | The same as with a corrupt body |
| A 4xx or 5xx, its body stalled | OpenAI-compatible and embeddings: a timeout after the read timeout (120 s by default, 30 s for embeddings), charged at the call's bound. Claude: right, but only after the read timeout | The same, after 2 s |
| A redirect (3xx) | Billed `no`, except: from an OpenAI-compatible provider, one that answered a stream, and one whose body was corrupt or dropped; from Claude, some of those whose body was; for embeddings, one whose connection dropped. Those were charged at the bound | A failure of the provider's, billed `no`, and the next one is asked, whatever its body. Claude's client follows a redirect that names a place, and then the last answer decides |
| A 200, its body corrupt from the start | OpenAI-compatible: charged at its bound with one row, as now, but called a failure of the gateway's, and the breaker did not count it. Claude: "could not reach Anthropic", billed `no`, and sent to the next provider, though Claude may bill it. Embeddings: a 500, billed `no`, no row | As when the connection drops there: a 502 `upstream_disconnected_maybe_billed`, charged at the call's bound, one `attempt:unanswered` row, no other provider asked, and the breaker counts it |
| A 200 whose compression stops early, with nothing else wrong | "Unreadable reply" (Claude: "could not reach Anthropic"), billed `no`, and sent to the next provider. An OpenAI-compatible stream: right | The same as with a corrupt body |
| A 200 stream, corrupt after it began | OpenAI-compatible: it ended with `internal_error`, and the breaker heard nothing. The bill was right. Claude: right | It ends with `stream_cut_off_maybe_billed`, and the breaker counts it |

- One rule and one helper: `error_status_decides()` in `app/adapters/exchange.py` puts a hook on the client that reads the body of an answer of 300 or more as soon as its head is in, and takes the body as empty when it cannot be read. The OpenAI-compatible adapter, Claude's and the embeddings client use it. For a 200, `DecodingError` stands beside the dropped connection in each of them. (`tests/adapters/test_status_decides.py`, `test_openai_wire.py`)
- The hook waits 2 s for such a body and reads 64 KiB of it at most. It decides nothing but the words of the error, and a call held for it does not go to the next provider: a body that came a byte at a time held one until its deadline (300 s by default), and one without an end took over 500 MB of memory in 2 s. An error in a longer body loses its own words, so the log and the caller read what its status means. Part of a body is not used: it is not JSON, and a key cut in half would get past the filter that takes keys out.
- A call cut off (its deadline, or a client that left) while an error answer's body was still on its way was booked as one that may have run, and charged. The status was in, so it is no longer booked, for a chat and for an embedding. (`Exchange.may_have_run`, `Refusal`)
- A compression that stops early raises nothing in httpx, for a gzip or a deflate: `compression_cut_short()` asks the unpacker whether it saw the end. A reply that is whole JSON and lacks only its last bytes is served. Without compression nothing says that a body is short, so a 200 that is no JSON is an "unreadable reply" as before, billed `no`.
- A health check judges the status and does not read the body. A provider whose models list came back corrupt was "down", with a 200 as with a 401. A vLLM server's list is still read, to see that it has the model: a 200 whose list cannot be read now says "up, but not sure of what it serves", so the server is asked when no healthier one can take the call. One whose list has not come when the check's time is up is down, as before: it did not answer in time.
- vLLM replicas go through the same adapter, so a replica's 429 with a corrupt body now makes the pool wait for that replica alone. The semantic cache's embeddings needed no change: any failure is a miss, and leaves no row, as before.

**Sixteen more modules in the mutation gate (QUAL-N1)**

`ci/mutate.py` plants one small bug at a time and expects a test to fail; 90% must be caught, and each one that is not needs a reason in `tests/mutation/equivalent.json`. "Before" is each module's score with the tests as they were. The last six rows came in with the merge of 2026-12-28: until then another lane was changing three of those modules.

| Module | Mutants | Before | After | Listed as equivalent |
|---|---|---|---|---|
| `app/adapters/anthropic.py` | 532 | 89.9% | 98.5% | 8 |
| `app/adapters/openai.py` | 218 | 82.6% | 99.5% | 1 |
| `app/gateway/billing_context.py` | 61 | 78.7% | 100% | 0 |
| `app/gateway/streaming.py` | 157 | 79.6% | 94.3% | 9 |
| `app/gateway/usage_outbox.py` | 153 | 77.8% | 88.9% | 17 |
| `app/gateway/usage_row.py` | 65 | 69.2% | 96.9% | 2 |
| `app/gateway/usage_writer.py` | 134 | 74.6% | 97.0% | 4 |
| `app/resilience/breakers.py` | 86 | 88.4% | 96.5% | 3 |
| `app/resilience/circuit_breaker.py` | 213 | 86.9% | 91.5% | 18 |
| `app/resilience/failover.py` | 90 | 80.0% | 98.9% | 1 |
| `app/adapters/pool.py` | 14 | 50.0% | 100% | 0 |
| `app/adapters/split_pool.py` | 39 | 92.3% | 92.3% | 3 |
| `app/core/loop_lateness.py` | 42 | 70.7% | 90.5% | 4 |
| `app/core/redis_store.py` | 117 | 82.9% | 95.7% | 5 |
| `app/resilience/in_flight.py` | 58 | 89.7% | 100% | 0 |
| `app/resilience/upstream_share.py` | 91 | 87.9% | 96.7% | 3 |
| All sixteen | 2,070 | 83.6% | 96.2% | 78 |

- Every mutant left is one of the 78 listed. `usage_outbox.py` stays under 90% by itself: its 17 are read sizes, locks let go just before the file closes, and starting values that are never read. The bar is on a whole run, so the nightly part passes, but `ci/mutate.py --only app/gateway/usage_outbox.py` ends with exit 1.
- Bugs that no test would have noticed, and that fail one now, in the first ten modules: a failure of unknown kind written to the attempt journal as billable; a usage column's width off by one, which would lose the row it was meant to save; a row Postgres refuses twice, dropped without a word; the rows of a call cancelled during a shutdown; a budget rebuilt from a log that the waiting rows never reached; a stream whose client left after more than 64 events, never read to its end and never billed; a stream's failure after its client left, never told to the breaker; a test call of a breaker answered with a 4xx, which left the breaker shut; a system message to Claude dropped where it cannot stand.
- And in the last six: an answer from Redis that did not end a row of failures, or did not close the breaker; a Redis that takes no more of a large command, never told to the breaker; a wrapper put around a Redis connection once more for each command, until the connection fails; a slow greeting counted as a Redis that is down; a warning logged for each command an overloaded process loses, instead of once a cooldown; a watch on the event loop that never starts again after five quiet seconds, or that keeps every stall for good; a tenant's calls that left the window still counted against its share of a provider account; a limit of 1 a minute that lets no large call through; a tenant that ends one of two calls and is counted as having none; the default rate a plan is scaled from; and the warning that a provider's pool is smaller than the calls let in.
- The new tests: `tests/gateway/test_billing_context.py`, `test_usage_row_columns.py`, `test_outbox_depth.py`, `test_usage_writer_failures.py` and `test_stream_wire.py`; `tests/resilience/test_failover_answers.py` and `test_breaker_slots_and_waits.py`; `tests/adapters/test_openai_wire.py` and `test_anthropic_wire.py`. For the last six they are in the files those modules had: `tests/core/test_redis_store.py`, `test_late_loop.py`, `tests/resilience/test_upstream_share.py`, `tests/gateway/test_fair_share.py` and `tests/adapters/test_probe_and_pool.py`.
- 25 that were listed were not equivalent, and a test pins each now. Six in the first ten modules: Claude's thinking counted into an estimated bill; an append torn after its first byte, which spoiled the next row; how long a hung Postgres, a hung close or books that hang hold a call (5 s, 5 s and 15 s); and the tenths the breaker's window moves by. The other 19, most of them in the older modules:
  - How long something may take, called "tuning" though a caller waits it out: 10 s for a ledger's rebuild, 5 s for a quota's, 5 s for a sum of `usage_log` and 5 minutes for the nightly one, a quarter of a second before a sum counts as slow, 30 s for a write to a provider, the `Retry-After` of 15 s for calls in flight, and two short waits for rows on their way.
  - With a Postgres pool of 6 to 8 connections, slow rebuilds could take both places, and a small tenant's waited behind them.
  - A ledger that a settle brought up while the nightly reconcile looked was reported as raised, by nothing or by less.
  - The order of a caller's `logit_bias` made another partition of the semantic cache: the same question paid for twice.
  - What `/v1/usage` and `ledger reset` show above about $300,000 got a tenth decimal of noise; and a latency was off by a thousandth (three places).
- Seven more are equivalent for another reason than the one given, which is corrected. One had hidden a small fault: the count of waiting usage rows tells two outbox files apart by their first 256 bytes, and the first row's request id often came after them. It reads 1,024 now. The count is kept in memory only, so an upgrade changes nothing: a new process counts each file from its start once, as always. (`_LineCounter`)
- The gate also found a rule that did nothing: a tenant over its share of a provider account was asked whether the others' unused share had room for it, and the answer was always no. The shares of the active tenants are the whole pool, so over one's own there is nothing left. The rule is gone and nothing behaves differently; what the docs called borrowing is that a lone tenant's share is the whole pool. (`app/resilience/upstream_share.py`)
- `INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE=anthropic=²` failed at startup with a message that did not name the setting. It does now.
- A run with no mutants in it fails: a shard with no module, or an empty report given to `--again`, ended with "Killed: 100.0%" and exit 0. `--again` with no survivor left still passes, and says so. It fails when its report cannot tell: one with no result for a module asked for, or with a survivor whose line has changed since. A mutant that no test ran for counts as a survivor there.
- The closest test files run in a pytest call of their own, before the folders. Named in one call with their folder they ran in the folder's order, so a mutant of `failover.py` that its closest file kills could wait out the 60 s timeout first.
- The gate now holds 3,993 mutants, too many for one job of 120 minutes (about 175 by estimate; no run on GitHub's machines yet). The nightly has a `mutation` job of its own, in four parallel parts of about 1,000, so about 45 minutes each (`ci/mutate.py --shard 2/4`, `make mutate SHARD=2/4`). A new target lands in one of the parts by itself, and a test fails if the workflow leaves a part out. Each part is held to the 90% by itself.

**An outage test that timed itself (QUAL-N3)**

- `test_postgres_down` said "replies do not wait for Postgres" by asserting that they took under 2 s. Postgres now refuses only when the test says so, and the test checks that all three calls were served before it did, that one connection was tried for all of them, and that each row went in once when it was back. (`tests/chaos/test_outage_table.py`)

**`INFERROUTE_DEFAULT_STRATEGY` is retired (RUN-P7b)**

- Nothing that serves a call read it: `auto` is always routed by complexity, or by a tenant's routing config. Someone who still sets it gets a warning at start that says so, as for the other retired settings (`RETIRED_SETTINGS` in `app/core/config.py`). `.env.example` still sets it.

**The docs (part of QUAL-BIG-FILES)**

- The README's opening paragraph is a third as long and no longer points at `docs/PLAN.md`, which is not in the repo. [CONTRIBUTING.md](CONTRIBUTING.md) is one page: set up, tests, lint, the mutation gate, and where things live.

**Left**

- `app/main.py`'s `lifespan` and `app/gateway/routes.py` are as long as they were.
- Closed 2026-12-28 (RUN-N7): `make smoke-image` built the image at a16c904, ran it with Redis, Postgres and a fake provider, had a chat answered, and stopped it with SIGTERM while a call was in flight; it exited with 0 after 16 s. CI's `image` job repeats this for every push.

**Defaults taken**

- Default taken 2026-12-27, owner to confirm: four parallel mutation jobs a night.
- Default taken 2026-12-28, owner to confirm: a 200 whose compression is broken or stops early is charged like a dropped connection, since the provider took the call.
- Default taken 2026-12-28, owner to confirm: the body of an error is waited for 2 s and read up to 64 KiB, whichever comes first. (`ERROR_BODY_LIMIT_S` and `ERROR_BODY_LIMIT_BYTES` in `app/adapters/exchange.py`; no setting)
- Default taken 2026-12-28, owner to confirm: a vLLM server whose models list cannot be read is used as a last resort, not left out.

## Lane tools (2026-12-28): what changed and why

**One tenant's MCP calls and everyone else's (in "missed" of the third review)**

Three bad calls by one tenant (a wrong argument is enough) opened a tool's circuit breaker for every tenant. A tool that hung held its call with no deadline, and nothing limited how many. The chat and embeddings routes had rules for all of this, so tool calls follow the same ones now:

| A tool call | Before | Now |
|---|---|---|
| The tool server answers with a protocol error (a wrong argument can be one) | Counted on the breaker all tenants share; the next replica was asked; a 502 | A 422 with the tool's own message, as for an error the tool itself reports. The server answered, so it counts against nobody and no other replica is asked |
| Nothing answers, one tenant's calls | Counted on the shared breaker | That tenant's own breaker for the tool. The shared one opens only with failures of at least two tenants (`BreakerBoard`) |
| Sent, and the connection drops or the deadline passes | Sent to the next replica, so a tool with a side effect could run twice | A 502 or 504 `tool_may_have_run` with `x-should-retry: false`, and nothing sent again |
| A replica that cannot be reached, or does not finish the MCP handshake | Waited for without limit | 10 s (`INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S`), then the next replica |
| Every breaker open | A 502 | A 503 `tool_unavailable` with `Retry-After` |
| Deadline | None | `X-Request-Timeout`, else `INFERROUTE_REQUEST_DEADLINE_S` (300 s). One the caller made shorter than that counts on no breaker |
| Calls in flight | Not counted | In the tenant's `max_in_flight` and the gateway's, as a chat is: a 429 `tenant_concurrency_limit` |

The rest of `app/mcp`, read with the same question:

- A result had no size limit: one tool could fill the process's memory. `INFERROUTE_MCP_MAX_RESULT_BYTES` (4 MiB) is counted as the bytes arrive, over the whole answer, and the server is asked for no compression. (`app/mcp/connection.py`)
- A 3 MB result held the event loop, and so every tenant, for 0.4 to 0.5 s in FastAPI's encoder. The reply is JSON already, so it is written as such.
- Registering a server that never answers `tools/list` hung the admin's call. It has the request deadline too.
- `GET /v1/mcp/tools` told each tenant how many calls all of them had on a replica (`in_flight`). Only the admin token sees that now.

`tests/mcp/test_fair_tools.py`, `tests/mcp/test_connection.py` (the SDK's client against a real server on a loopback socket), `tests/gateway/test_mcp_fair_share.py`.

**Blank text never goes to Claude (WIRE-W1)**

- Claude refuses a text block of blank space only, in any role. User turns left such text out; assistant, system and tool messages did not, so a blank line before a tool call, which models often write, made the next turn of a tool loop a 400. All of them ask one function now (`_visible` in `app/adapters/anthropic.py`).
- The places of Claude's thinking in the text (`reasoning_details`) still count the blank text, since they are places in the text the client has.
- An assistant turn with nothing left, or with thinking alone, is left out as an empty one was: Claude reads the user turns around it as one. A blank tool result is sent as an empty one, because each tool call needs its result. A system prompt of blank text is none.

**A 200 that is not JSON may be billed (MONEY-S1)**

- It was told as billed `no` and sent to the next provider, so a call could be paid for twice and the first bill was on nobody's account. The provider took the call: it is now a 502 `upstream_disconnected_maybe_billed`, charged at its bound, with a usage row, and not sent on. A stream whose first chunk cannot be read is the same. So is an embedding (`app/rag/embeddings.py`), on all three of its routes.
- A 200 that is a JSON object with neither a choice nor a token count is billed `no` and sent on, as before: nothing in it says that a model ran. An answer that is not HTTP is too: no status says that the call was taken.
- The README still said that a reply without choices, a broken tool call and a Claude stream cut short were not charged. They have been for some time; the text says so now.

**One key's refusal was another key's answer (in "missed")**

- Equal calls of one tenant in flight at once share one provider call. When the first of them was refused by its own key's budget or quota, the others got that refusal too, though their keys had room. Such a refusal is the first caller's alone now: the next one in line makes the call under its own limits. (`refused_by_own_limits` in `app/gateway/errors.py`, `RequestCoalescer.join`)

**Three small ones**

- WIRE-W2: some servers send the finish reason and the token count, then neither `[DONE]` nor the end of the stream. A whole answer waited for the read timeout and was told as failed. The stream now ends at most 2 s after both are in. With a finish reason and no count, the wait is the read timeout as before, and then the answer is served with an estimated cost. A stream without a finish reason is still a failure.
- WIRE-W3: an OpenAI model that writes less than 16,384 tokens answers a call without a cap with a 400. Every model in the catalog has a known limit of at least that, or none known, and the older ones (`gpt-4-turbo`, `gpt-3.5-turbo`, `gpt-4`) are in neither the catalog nor the price table. So nothing in the code can choose a lower cap, and none was invented: the README says to set `max_tokens` for them.
- WIRE-N2: several tenants with slow schemas could hold both schema workers, one kill after another. A tenant whose last check was killed now waits behind everyone else, and all such tenants together leave one worker free, until a check of their own ends in time. In the review's probe (six such tenants, thirty calls), another tenant's three calls took 11 s, 503 and 503; now 4.9 s, then no wait. (`_Slots` in `app/adapters/schema_check.py`)

**Left**

- Claude's refusal of blank text is from the API's documentation and the review: no paid call was made to see it.
- A caller that leaves during a tool call is not noticed: the call runs to its end or its deadline, and holds its place in flight until then.
- WIRE-N2 is narrower, not gone: tenants nobody knows to be slow yet hold a worker for 2 s each the first time, so several new ones at once can still make another wait.
- A tool server that compresses its answer although it was asked not to is counted by the packed size. Only an operator can register a server.
- A tool result with a NaN in it is a 500 `internal_error`, as before.

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: an MCP result is at most 4 MiB (`INFERROUTE_MCP_MAX_RESULT_BYTES`).
- Default taken 2026-12-28, owner to confirm: a tool call that was sent and not answered is never sent to another replica, also for a tool that only reads. The gateway cannot tell which those are.
- Default taken 2026-12-28, owner to confirm: every error a tool server answers is a 422, a protocol error (JSON-RPC) included.
- Default taken 2026-12-28, owner to confirm: a tool server has `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S` to connect and shake hands, with no setting of its own.
- Default taken 2026-12-28, owner to confirm: a 200 that is not JSON is charged like a dropped connection.
- Default taken 2026-12-28, owner to confirm: a finished stream waits 2 s for its `[DONE]` (`DONE_WAIT_S` in `app/adapters/openai.py`; no setting).
- Default taken 2026-12-28, owner to confirm: an assistant turn of thinking alone is not sent to Claude.

## Lane tenant 2 (2026-12-28): what changed and why

One party crowding out the others, again: a review found the third shared resource that one tenant can take whole. So this lane closes the instances and then went through every shared resource of a process. Each fix has tests that fail without it.

**One tenant's RAG upserts took every Postgres connection (SEC-S1)**

- An upsert held one of ten connections for up to three statements a document, 2,048 documents a batch, and the default plan allows 30 such calls at once. Another tenant's upsert waited 5 s, gave up, and was answered 200 with `persisted: false`: its documents were gone at the next restart, on a healthy Postgres.
- The rule is now in one place, `app/core/connection_share.py`. What a tenant's request asks of Postgres takes a connection with `tenant_connection()`: two short reads and one write of many rows at a time for a tenant, half the pool for all tenants, a fifth of it for such writes. Usage reads and the sums a counter is rebuilt from keep the share they had, and take it with `shared_connection()`. Neither touches the last two connections, which are for what every call needs: key lookups, usage rows, the readiness check.
- `tests/core/test_connection_share.py` lists who takes a connection from the pool itself, and why. A new place in `app/` that does fails there until somebody has decided, so the next instance of this fault is found by a test.
- A batch is written in statements of 100 documents: insert what is new, then lock and replace what was there. Two batches with the same ids in opposite orders still cannot deadlock.
- A pool that is only busy is a 503 `gateway_overloaded` that stores nothing (RAG upserts, feedback, routing configs). `persisted: false` now means that Postgres was away or refused the batch.
- The loop is let go while documents are made ready, counted and searched. A full batch held it for 0.3 s or more.
- The key store's two bare acquires have a 5 s limit.

**All tenants' documents together had no limit in memory (high, found by the challenger)**

- Each tenant had a cap (2,000 documents, 64 MiB) and nothing added them up, and each vector was kept as Python floats, 49 KiB a document. A real gateway with 16 tenants of 1,300 short documents held 2,100 MiB; its container has 1 GiB. The same run is now at 262 MiB, from 173 at start.
- All tenants' documents together have `INFERROUTE_RAG_MEMORY_MAX_BYTES`. Past it, a tenth of it is freed: the oldest documents of the tenants that used theirs longest ago, those Postgres has first. The count is close to the truth: 238 MiB counted took 236 MiB of the process.
- A tenant whose documents left is answered as before. Keyword search reads memory, so its next search loads them back from Postgres, once for all its searches that wait. That also covers what the start had no room for, which keyword search did not find until it was upserted again. When they cannot be loaded, the result counts as degraded and is not cached.
- A vector is dropped once Postgres has it, as after a restart. The rest are kept at 4 bytes a number. So while Postgres is away, a search finds the documents it has by their words only.
- Without Postgres, `count` is the number of documents memory had room for, where it was the number sent.

**The vectors of calls in flight had no limit in memory (found in the walk below)**

- 2,048 one-letter inputs are 20 KB sent, and were 160 MiB or more of vectors and text held (350 with text-embedding-3-large). One tenant may have 30 such calls in flight. They now count with the call's body (`INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT_PER_TENANT` and the total), before the call is made. (30 to 50 bytes a number at first; 5 since lane share, below, which made the vectors that small.)

**A provider that hangs filled the gateway (ROUTE-B1)**

- No breaker opens before the first read timeout, 120 s. Until then calls to a provider that never answered took all 512 places, and tenants of a healthy one got 503.
- A provider account's calls no longer take every place while another account can serve (healthy, or a last resort): first three quarters of them at most, and since lane share, below, three times the places that are free. Past that a call is refused at once and goes to its next provider, or gets the 503. A lone provider has every place, also when vLLM is registered with no server behind it. A provider named in `INFERROUTE_UPSTREAM_MAX_CONNECTIONS` keeps the operator's number. (`_refuse_past_its_share()` in `app/routing/routing_service.py`)
- The runbook said of one provider down only "failover, a little latency", and of a full gateway "add instances". Both now say what happens and how to see which provider holds the places.

**After an outage everybody waited for one test call (ROUTE-B2)**

- A plain call of 100 s as the one test call lengthened a finished outage by 100 s. Three may now be out at once, two of them at most one tenant's, and the first success closes the breaker. When all three are long, the others still wait for the shortest. (As first written, one tenant's failing test calls opened it again each time: SHARE-N1, below.)

**A hosted provider whose models list hangs is kept while its calls work (ROUTE-B3)**

- Only calls to its default model counted. Now a call to any of its models does, when the list was not answered at all. A vLLM server is judged as before.

**The account's output tokens are shared out too (WIRE-R7)**

- `INFERROUTE_UPSTREAM_OUTPUT_TOKENS_PER_MINUTE`, by the rules of the input tokens. A call counts at the most its answer may have until it is done. Off until set.

**Every other shared resource**

| Resource | What stops one tenant from taking it all |
|---|---|
| Postgres: `/v1/usage` | one read at a time, a fifth of the pool for all (since 2026-12-27) |
| Postgres: rebuilding a counter | one sum at a time for a counter, a share for all (`app/budget/shared_runs.py`), and never the last two connections |
| Postgres: key lookups | from the pool itself; one lookup for all calls with the key, then cached; unknown keys 300 a minute an address |
| Postgres: usage rows | one writer for all; its rows go in groups |
| Redis (100 connections a client) | no limit of its own. A command ends within 1 s, and calls in flight bound how many run. The limits have a client of their own, so a slow cache does not hold them up |
| Threads: semantic cache comparison | at most 200 entries a call. Off by default |
| Threads: the usage outbox, the attempt journal | a thread for each file, short writes in groups |
| Strict schema checks | one at a time a tenant, two for all; a tenant known to be slow waits behind the others (WIRE-N2, lane tools) |
| Connections to the embeddings API | were 100, which one tenant with a large plan could hold. Now one for every call in flight, whose limits hold |
| Attempts in flight (512) | as many as calls in flight, so those limits hold |
| The event loop | nothing limits a tenant's share of it. Its largest requests hold it for 0.3 s at most, one after the other |

`/v1/mcp/tools/*/invoke` counts in the calls in flight, with a deadline (lane tools, above).

**What an existing caller will notice**

- `/v1/rag/upsert`: a tenant's upserts are written one after the other, so many at once each take longer. A 503 `gateway_overloaded` can come where `persisted: false` did. `count` can be less than was sent when `persisted` is false.
- Large embedding batches at once: a 429 `tenant_concurrency_limit` (`Retry-After: 1`) when their vectors pass the tenant's 128 MiB: more than 8 full batches of 2,048 documents at a time, or 4 of 2,048 inputs of `text-embedding-3-large`.
- With two or more providers, a call to one that already has 360 calls in flight can get a 503 `gateway_overloaded`, where it needed 480. (Less when others are busy too: lane share, below.)
- For the operator: `inferroute_gateway_overloaded_total` has two new causes, `provider_share` and `postgres_connections`.

**Left**

- More tenants searching at once than fit in the memory limit load their documents again and again, about 0.3 s of the loop's time, in short steps, for 2,000 documents. Not measured with real traffic.
- The places, shares and memory are per process.
- An upsert refused with a 503 has paid for its embeddings.

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: 128 MiB for all tenants' RAG documents in a process, and as much at most loaded at start (it was 256).
- Default taken 2026-12-28, owner to confirm: vectors leave memory once Postgres has them, so a search during an outage of Postgres is by words only.
- Default taken 2026-12-28, owner to confirm: of the pool, two connections kept free, half for tenants' reads and writes, a fifth for upserts; two reads and one upsert at a time a tenant.
- Default taken 2026-12-28, owner to confirm: a busy pool is a 503 for a write, not a 200 with `persisted: false`.
- Default taken 2026-12-28, owner to confirm: one provider account has at most 0.75 of the places while another can serve (`INFERROUTE_PROVIDER_IN_FLIGHT_SHARE`). Since lane share, below, one that looks hung has it only of the places the calls to others leave.
- Default taken 2026-12-28, owner to confirm: 3 test calls after a cooldown, where it was 1.

## Lane watch (2026-12-28): what changed and why

An independent scoring found states that hurt callers or lose money while no alert fires, no figure for streams, and prompt text in the logs. The ids are its own.

**A full disk (RUN-R5)**

- On the one-host deployment Postgres and the outbox share a disk. When it filled, Postgres refused the usage rows, the outbox had no room for them, and the calls went on: each row was logged as lost. `SELECT 1` still worked, so the instance said it was ready.
- The readiness check `usage_rows` now fails when the outbox's volume is under its floor or cannot be written, and rows do not get into Postgres either (one has waited 30 s, or one was lost in the last 60 s), whatever Postgres answers to `SELECT 1`. It is not ridden out as a store that is away is: here nothing is left that keeps the rows. It ends by itself when there is room. (`app/gateway/readiness.py`, `app/gateway/usage_writer.py`)
- `inferroute_usage_outbox_free_bytes` is the room on the outbox's volume, read at each scrape. OutboxDiskLow pages under twice the instance's own floor (512 MiB; the floor is exported as `inferroute_usage_outbox_min_free_bytes`, so a small volume needs one number lowered, not a rule edited too). A volume that cannot be asked reads 0, where it had no series and paged nobody. The shipped node-exporter reads filesystems: HostDiskFilling (a ticket under 20%) and HostDiskAlmostFull (a page under 10%).
- What it does not do: with one instance and no load balancer nobody acts on "not ready" but the page. Calls are not refused.

**A process out of CPU, or out of memory (RUN-R1, PERF-R3-NO-SATURATION-ALERT, and memory from the final scoring)**

- One process has one CPU. Past it callers waited for seconds, no rule fired, and the gateway's own latency looked fine: it starts to count when the process takes a call up, and the wait was before that.
- `inferroute_event_loop_delay_seconds`: twice a second the process times a timer and 50 turns of its event loop, about what a call needs. A timer alone is not enough: it is late by one turn, 5 to 30 ms, while callers wait for seconds. (`observe_delay` in `app/core/loop_lateness.py`)
- InferRouteLateLoop pages when the average is over 0.1 s for 5 minutes. The first number was 0.25 s, and a review measured that it stayed silent in the overload it is for: at 220 to 300 calls a second, a connection each, 6 to 14% of the callers could not connect, and the average was 0.18 to 0.25 s. With room left it is up to 0.07 s (200 live streams at 0.79 of the CPU: 0.02 s). The table is in the runbook. InferRouteCpuHigh is a ticket over 0.5 s of CPU a second for 10 minutes, the figure in OPERATIONS.md's Sizing.
- `inferroute_memory_limit_bytes` is the smallest memory limit of the process's control groups, else the machine's memory. The rules divide by it: InferRouteMemoryHigh (a ticket over 80%), InferRouteMemoryAlmostOut (a page over 90%). A gauge, since the limit is set where the container is started: a setting, or a number in the rule, would be a second copy that nobody changes with the first. HostMemoryLow pages when the host has less than 10% left. (`app/observability/memory_gauge.py`)
- The one-host deployment gives the gateway 1.5 GiB, where it was 1 GiB: with the RAG documents' new total (128 MiB) the most that everything together can take is about 1 GiB, a sum in OPERATIONS.md's Sizing. The ticket at 80% (1.2 GiB) is above that sum and under the limit.
- Each has a runbook section, and the dashboard has a row "CPU, memory and disk". The CPU and memory of a process need `process_*` series, which only Linux has.
- Not changed: the event loop takes one new connection each turn (libuv's rule), so callers that connect anew for each call feel a late loop first. Listening on a second copy of the socket did not help in a trial on a busy machine.

**Streams (PERF-R3-STREAMS, QUAL-R3-NO-STREAM-LOAD)**

- Every chunk of a stream passed through three layers built on Starlette's `BaseHTTPMiddleware`, each of which hands it to another task. That was a third to a half of a chunk's CPU. Auth, rate limiting and tracing are plain ASGI classes now, with the same order and the same answers. (`app/gateway/middleware.py`)
- Chunks that already wait for one another leave in one write, at most 64 events. The bytes, their order and the usage are the same; a client that counts network reads, not events, sees fewer. On an idle process each chunk still leaves alone. (`_ready_chunks` in `app/gateway/streaming.py`)
- `make figures` measures live streams at 50 chunks a second and a reply of 2,000 chunks, on the OpenAI path and on Claude's. A step counts as kept up only when the first chunk is on time too. The sizing rule said that calls in flight bound long replies. For streams it is CPU, and Sizing says so.
- `tests/smoke/test_stream_load.py` runs nightly: the CPU of a chunk on both paths against the recorded figure (it fails above 1.5 times), and 300 streams that must all come whole while a quiet tenant is served. With the old layers put back it read 1.5 and 1.7 times the figure, and failed. The figures in `benchmarks/results/cpu_per_call.json` for a chunk were recorded on a busy laptop.

**Prompt text in the logs (RUN-R2)**

- A provider that quoted the request in its error put the prompt into two WARNING lines, and an exception that quotes it would have put it into a traceback. The code and this file said that no line ever holds it.
- Now the choice a tenant makes for its traces (`INFERROUTE_TRACE_CONTENT_TENANTS`) holds for the log. For everybody else a provider's message is written with only the words of a fixed list, the ones in which APIs say what is wrong, and "…" for the rest: "your credit balance is too low", "maximum context length is … tokens". What is in quotes goes, and every number. The status, `code` and `type` stand beside it (`type` is new on the attempt's line); a code or type that is no short name is "…" there, on the access line and on the span. (`app/observability/log_words.py`)
- One rule, applied where a line is written: text that somebody else worded is written only in known words, wherever it stands in the record (the message, an argument, inside a list or a dict, a field, the traceback and its causes), during a request and outside one. The first version looked only at exceptions among the arguments and in the traceback, and outside a request only at a few libraries' errors.
- What stays whole: the gateway's own messages, names and numbers; uvicorn's lines; the operating system's errors (those with an errno), Redis's about its connection, and Postgres's except those about a value or a row; the frames and types of a traceback. A built-in exception without an errno is somebody's words, the gateway's own `ValueError` included, whose line of code stands in the traceback.
- A library's own line (asyncio's "task exception was never retrieved", the MCP client's "unknown sse event: …") keeps its fixed words and numbers when it was given arguments, and known words otherwise.
- An exception of the gateway's that repeats a foreign one (`KeyStoreError(f"... {e}")`) is cut at that place and keeps its own words. Python keeps the earlier error behind the new one, so no class has to remember it. One whose words are somebody else's altogether says so (`foreign_text`, `MCPToolError`). A review found the hole through an MCP tool server: its 404 quoted the call's argument, one line cut it, and the next, of the gateway's `MCPNoAnswer`, wrote it whole.
- Where text is taken over outside the handler that caught it, the earlier error is not there to see. `tests/observability/test_foreign_text_is_told.py` reads the code of `app/` for that and fails on `f"{error}"` or `str(error)` without `told()`; the exceptions to it are listed there, each with its reason.
- Python's warnings went to stderr past every logger; pydantic's quote the value. They are lines now, "UserWarning at file:line: …", under the same rule. `logging.captureWarnings` was not used: it hands over one string with the file, the line and the text in it, of which the rule would have left little. A line that cannot be formatted says where it is in the code; logging printed its arguments to stderr.
- What it cannot do: a caller can have words of the list written, never others. Names a caller chooses still stand in lines: the model, the path, a tool, a RAG namespace, a routing config. The reading of the code goes by names (`e`, `error`, `last_error`), so an error under another name is not seen. What Python itself prints to stderr past logging (an exception in a destructor, or in a bare thread) is not covered.
- The fixed text a caller reads ends in "The gateway's log says more under this response's X-Request-Id". It said that the provider's message was kept there.
- The mutation gate has the module now. When Postgres takes no rows, when the outbox's volume does, the 503 of a busy pool, the writer's one pass for a full batch, and whose refusal a waiting caller does not share have direct tests that the gate runs.

**Small ones**

- RUN-R3: InferRouteRestarting pages when an instance started more than three times in 30 minutes. A crash loop that answered a scrape between two crashes fired nothing. Four deploys of one instance within half an hour page too, and that stays: Prometheus cannot tell them from crashes, and they cut off as many calls. The runbook says to silence it first.
- InferRouteOftenAway is a ticket for what is slower: over 5% of the last hour's scrapes missed, or more than 5 starts in 3 hours. A process away one minute in ten, or killed for its memory every 20 minutes, fired nothing.
- InferRouteNotReady also pages for a dependency that is down for the third time in 15 minutes. One that came back within the 2 minutes each time paged nobody.
- An MCP replica that refused one call got no other while a second one worked, so its ticket never ended and its share of the calls never came back. One call asks it first after the breaker's cooldown (10 s), then after twice that, up to every 5 minutes; when it is still down the next replica is asked, and the caller waits for the refused connection (at most `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S`). A replica that takes the call and drops it or hangs still costs that caller its answer, and then has its next trial 15 minutes later (lane tool endings). A caller that set a short deadline is used for it only when no other comes for 5 minutes (lane tool check). (`app/mcp/registry.py`)
- RUN-R4: MCPReplicaDown is a ticket after 10 minutes, for a tool that was called within the hour: a replica's health is how its last call went. The two drift detector metrics have no alert, and OPERATIONS.md says why: nothing in the gateway feeds the detector scores yet, so they cannot rise.
- RUN-R6: the one-host deployment runs Grafana with the dashboard, on 127.0.0.1:3000. It needs `GRAFANA_ADMIN_PASSWORD`.

- When a client leaves and the provider's usage never comes, the call is estimated from the bytes the client got. Chunks that leave in one write were counted before it went out, up to 64 events that nobody received; they count once the write has returned. (`app/gateway/streaming.py`)
- A full disk under Postgres was logged as "Postgres is unavailable (could not extend file: ...)". The line says that Postgres did not take the rows, with its reason, and that they wait.

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: the thresholds and waits of the eleven new alerts, as above; each is one number in `ops/prometheus/alerts.yml`.
- Default taken 2026-12-28, owner to confirm: an instance that has no place for its usage rows is not ready.
- Default taken 2026-12-28, owner to confirm: error texts in the log are cut to known words for every tenant that has not opted in to trace content.
- Default taken 2026-12-28, owner to confirm: an unhealthy MCP replica is tried by one call after 10 s, 20 s, 40 s and so on, at least every 5 minutes.
- Default taken 2026-12-28, owner to confirm: 1.5 GiB of memory for an instance.
- Default taken 2026-12-28, owner to confirm: Grafana is part of the one-host deployment.

**Looked at and left as it was**

- The usage writer takes its Postgres connection without a time limit of its own, but each of its writes, the wait for the pool included, has 5 s (`USAGE_INSERT_TIMEOUT_S`), and past them the rows stay in the outbox. A test for a pool with no connection free says so now. (`tests/gateway/test_usage_row_deadline.py`)

**Started for real**

- The whole one-host deployment, from the image at f204054 with a fake provider: every service up, both scrape targets answering, the rules all loaded with only Watchdog firing, the host's memory and disk and the container's own limit (1.5 GiB) read, and every query of the dashboard accepted. The alerts' receivers are still placeholders, so nothing was delivered.

## Lane gate, the request path (2026-12-28): what changed and why

**The request path in the mutation gate (QUAL-R3-REQUEST-PATH)**

The gate of `ci/mutate.py` held the code that prices, streams, fails over and talks to the providers, and left out the code every call goes through first: the middleware, the routes, the router. A review planted two bugs there, and all 4,653 tests passed. No bug was found in the code itself; what was missing is tests.

- The first: a stream that fails to start was never taken off the provider's count of calls in flight. The provider looks busier with each one, so calls go elsewhere, and an unhealthy one that is let through a few calls at a time gets none. (`tests/routing/test_routing_service.py`)
- The second: open mode's check that a call came in on the loopback interface. Without it, a gateway in open mode that listens on a network interface serves anyone whose call says it is local. (`tests/gateway/test_open_mode_callers.py`)

| Module | Mutants | Killed | Listed as equivalent |
|---|---|---|---|
| `app/adapters/exchange.py` | 103 | 99 (96.1%) | 4 |
| `app/gateway/middleware.py` | 222 | 215 (96.8%) | 7 |
| `app/routing/routing_service.py` | 174 | 169 (97.1%) | 5 |
| `app/gateway/routes.py` | 574 | 558 (97.2%) | 16 |
| `app/routing/replicas.py` | 204 | 192 (94.1%) | 12 |
| `app/gateway/embeddings.py` | 83 | 81 (97.6%) | 2 |
| `app/gateway/errors.py` | 228 | 222 (97.4%) | 6 |

- Other bugs that no test would have noticed, and that fail one now: a call refused at its key's token quota that kept the tenant's tokens until the hold ran out, and the same for a stream refused before a provider was asked, a reply from the cache, and a search the RAG cache answered; a retrieval's attempt line left open, which bills a call nobody made after a crash; a call that timed out charged at the provider's default model, not the one it named; a reply nobody could use, missing from the spend metrics; a provider priced as another one; a key without the `rag` scope reading documents through a chat; a body of exactly the size limit refused; a trace marked as recorded when it was not; and an experiment told of cached replies, which cost nothing and take no time.
- The gate now holds 5,581 mutants. The nightly runs them in six parts, where it was four (`make mutate SHARD=2/6`), so each part has about 930 mutants (it was 1,000 in four parts, and would have been 1,400).
- Every one of the 52 survivors is listed in `tests/mutation/equivalent.json` with the reason nothing can tell it from the code.
- A test of the write deadline gave an upsert 0.2 s to reach its embedding call. On a busy machine it did not, and failed. It has 1 s now. (`tests/gateway/test_embedding_attempts.py`)

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: six parallel mutation jobs a night.

## Lane tool results and search (2026-12-28): what changed and why

An independent review of the lanes above found five faults in what lane tools and lane tenant 2 had built. Each was reproduced first, and has tests that fail without its fix.

**An HTTP error counted as the tool's answer (N4, a regression of lane tools)**

- The SDK gives an HTTP status of 400 or more as a plain `MCPError`, the status lost, and any such error was "the tool server answered". So a replica behind a proxy that said 502 to every call stayed healthy and first in line, its breaker closed, and a second replica that worked was never asked. Callers got a 422 that did not say that the tool may have run.
- The status is kept now (`app/mcp/connection.py`, `Exchange`):

| tools/call ends with | Did it run? | Breakers | Then |
|---|---|---|---|
| a JSON-RPC error, at any status | the server answered | none | 422 with its message |
| HTTP 401, 404 or 429, a 503 with a `Retry-After`, or a 307 or 308 that is not followed | no | a failure | the next replica |
| another HTTP 4xx | no | none | 422: the handshake went through, so the proxy refuses this call's arguments (a 413) |
| anything else: another HTTP 5xx, a 202, a page, broken JSON | perhaps | a failure | 502 `tool_may_have_run` |

- A 503 alone does not say that the tool did not run: Envoy and Istio send it also when the server dropped the connection after it took the call. A server that is full sends a `Retry-After`, and a dropped connection does not.
- A failure still counts first for the tenant that called, and for all only together with another tenant's, so bad arguments that make a server answer 500 switch it off for nobody else.
- Found on the way: a session the server no longer knows (a 404) was "may have run". The call was not taken, so it goes on. And after a result the SDK lists the server's tools; an HTTP error there was the tool's error too, and is `tool_may_have_run` now. (A lost session at that point was taken for one at the call, and the tool ran twice: lane tool endings.)

**Tool results had no limit in memory together (N5)**

- 4 MiB of `{"a":[]}` were 440 MiB of Python objects for one call, and nothing added up the calls. Two rules of a request's body hold for a result now, with the same counter (`JsonScan`), as its bytes arrive: at most `INFERROUTE_MAX_JSON_VALUES` keys and values, and what it takes in memory counts with the call's body, for the tenant and in total.

| One tenant, results just under 4 MiB (the review's probe) | Before: peak | Loop held | Now: peak | Loop held |
|---|---|---|---|---|
| 1 call, `{"a":[]}` | 637 MiB | 0.26 s | 200 MiB (a 422) | 0.02 s |
| 10 calls, `{"a":[]}` | 1,694 MiB | 0.87 s | 212 MiB | 0.03 s |
| 30 calls, `{"a":[]}` | 3,587 MiB | 2.94 s | 213 MiB | 0.05 s |
| 30 calls, plain text | 629 MiB | 0.08 s | 372 MiB (7 served, 23 dropped) | 0.05 s |

- What is counted was held against the Python memory a result takes at its peak, for thirteen shapes of result: between 0.98 and 2.7 times it (0.93 as an event stream).
- A result that has no room was made by a tool that has run. So the answer is `tool_may_have_run` with `x-should-retry: false`, at the status that says whose limit it was: 429 or 503.
- A server that compresses its answer although it was asked not to is refused: 4 MiB of gzip can be 4 GiB. This closes what lane tools left.
- Found on the way: a result that came as an event stream was refused above 1 MiB, the SDK's own limit for an event. It is 4 MiB for both kinds now.

**Keyword searches that found a part and did not say so (N7)**

- A search loads its tenant's documents and then read memory, from which the other tenants' loads may have pushed them out again. Eight tenants of 64 MiB each, searching at once: 27 of 32 answers were a part, one of them empty, and each could be cached.
- A search takes its notes while the documents are read: each one's length and its count of the words asked for, which is all that BM25 needs. So it finds them all, whether they stay in memory or not, and needs no more memory for it than the notes. The review's probe: 32 of 32 whole, in the same time. Its random run with cuts and deletions: 400 of 400 answers whole, where it was 385.
- A load that loses a part of its documents to others stops keeping the rest. It could not become whole any more, and only pushed out what others were loading.
- Equal scores are ordered by document id. Before, the order was that of the last load.

**An upsert cut off after its COMMIT (N8)**

- Its deadline could end it between the COMMIT and memory's last document. Memory was then held to have all, and what it lacked was not found by its words until a restart; a replaced document was found by its old text. The batch leaves memory now, and the tenant's next search loads it from Postgres. A document that only this process has stays, unless the commit is known.

**A tenant deleted while its documents were loaded (N9)**

- The load went on and put the rest back into memory, where a search found them. Each load under way is told now which tenants' rows it must not keep. (`_ask_again` in `app/rag/store.py`)

**What an existing caller will notice**

- An MCP result of more than 100,000 JSON keys and values, or more than 100 levels deep, is a 422. A table of 11,000 rows with four columns still fits.
- Many large results at once: about eight of 4 MiB of plain text a tenant, where there was no limit. The next is a 429 `tool_may_have_run`.
- A tool server behind a proxy that fails is a 502 `tool_may_have_run`, or served by the next replica, where it was a 422.
- `inferroute_mcp_tool_invoke_total` has a new status, `no_room`.

**The mutation gate**

- No test in the gate's list for `app/gateway/routes.py` looked at the replies of a tool call that failed, so a wrong status there would have passed. `tests/gateway/test_mcp_fair_share.py` is in the list now, with a test of each reply.

**Left**

- A result that finds no room is dropped, not waited for: calls that each hold half a result and wait for the others would wait for ever.
- 19,000 content blocks in one result hold the loop for 0.1 s of CPU, in the SDK's validation. Several that come in together hold it one after the other.
- Tenants that search at once and do not fit still load their documents at each search, as before.
- The memory of a full gateway was measured on a Mac, not in the container.

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: a tool's result may hold as much JSON as a chat's body (`INFERROUTE_MAX_JSON_VALUES`, `INFERROUTE_MAX_JSON_DEPTH`), with no setting of its own.
- Default taken 2026-12-28, owner to confirm: tool results share the limits of the bodies in flight (128 MiB a tenant, 320 in all), and one without room is dropped after the tool ran.
- Default taken 2026-12-28, owner to confirm: an HTTP 503 on tools/call may mean that the tool ran, so it is not sent to another replica; only one with a `Retry-After` is. The price is small: a proxy whose server is down says 503 to the handshake already, before the call is sent, and then the next replica is asked. Only a server that goes down between the handshake and the call, or a proxy that refuses the call alone, costs that call (a 502).
- Default taken 2026-12-28, owner to confirm: any HTTP 4xx but 401, 404 and 429 is about the call's own arguments, and counts on no breaker.
- Default taken 2026-12-28, owner to confirm: a compressed answer is refused.

## Lane tool endings (2026-12-28): what changed and why

A check of the lanes above by somebody who had not written them found six faults in tool calls. Each has tests that fail without its fix: `tests/mcp/test_endings.py` is a table of the ways a call can end, in both versions of the protocol, with how often each replica ran the tool.

**A tool that had answered was run again on the second replica (a regression of lane tool results)**

- After a result the SDK asks for the server's tools. When the session was gone by then (a restart, or a load balancer that sends each request elsewhere), the official server says so with a 404 in JSON-RPC, and the gateway took that for "the call was turned away". The next replica booked the flight again, and the caller saw a 200.
- The same in protocol 2026-07-28: a tool that asked for more input had begun, and when the second round met a 404, 429 or 503, another replica began again.
- The rule is turned round, so that an end nobody thought of is safe: a call is passed on only when the HTTP reply to every `tools/call` that went out says that no tool got it (`Exchange.tool_never_got_it` in `app/mcp/connection.py`). Everything else after the call was sent may have run.

**A server that redirects `/mcp` to `/mcp/` was down after the upgrade (a regression of lane tool results)**

- Starlette answers so by itself for a server mounted at `/mcp/`. The gateway read the body of the request that follows a redirect, which had not been loaded, and each call and registration failed. Such a server works again. The tool runs once and its result comes back, also when only the call is redirected.
- The SDK follows a 307 or 308 on the same host only. Another redirect of a call is passed on (307, 308), or may have run (303 says that it was done).

**A replica that hangs cost ten callers an hour their answer (a gap of lane watch)**

- Each trial of an unhealthy replica that takes the call and never answers costs its caller the whole deadline (300 s) and a 504. Five of them could be out at once.
- There is no trial while a call is out on the replica, and after one without an answer the next waits 15 minutes. A replica that cannot be reached costs nobody an answer, and keeps its wait of up to 5 minutes. When every replica has failed there are no trials: the calls ask them all.
- In a simulated hour of calls every 2 s, beside a replica that works: 4 callers, the first and three trials, where it was 10.

**The log did not say what was wrong with a tool server**

- Connection refused, an unknown host, a wrong path, a login page and a dropped connection all read "errors in a TaskGroup". The line names the innermost error now, its type, the system's error behind it and the last HTTP reply. Registering a server that fails says the same in its reply to the administrator. (`told_apart` in `app/observability/log_words.py`)

**A tool that reports its progress was refused after it ran (a regression of lane tool results)**

- The limits on a result were counted over the whole event stream: 7,400 reports before a result of four bytes were too large, and held 23 MiB of the tenant's memory count. They are each event's now, and the memory counted is that of the largest event, since the SDK lets go of each before it reads the next.

**Ends that did not say that the tool may have run**

- A 202 in place of an answer, a page or broken JSON with a 200, and an error to the SDK's question after the result were a 422, the tool's own error. They are `tool_may_have_run` (502), and count as the replica's failure.

**What an existing caller will notice**

- Those ends are a 502 `tool_may_have_run` with `x-should-retry: false` where they were a 422.

**Left**

- A result is still lost when the question after it fails: the SDK does not hand it over. Asking it not to check results against the tool's schema would end that, and save a request a call.
- Trials are each gateway process's own. With four processes, a replica that hangs costs up to four times as many callers their answer.
- A replica repaired after a trial that hung is asked again up to 15 minutes later. Registering it again brings it back at once, in the process that takes the registration.
- A server that restarts between the handshake and the call refuses the connection. That is `tool_may_have_run` too, though nothing was sent.
- An event stream may now be of any length, up to the call's deadline. What the server asks in it has one limit (lane tool check).

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: 15 minutes until the next trial of a replica that took one and never answered (`_TRIAL_AFTER_NO_ANSWER_S` in `app/mcp/registry.py`, no setting).
- Default taken 2026-12-28, owner to confirm: a 307 or 308 that is not followed is proof that the call did not run, as a 401 is.

## Lane tool check (2026-12-29): what changed and why

A second check of lane tool endings, by trying to break it, found four faults and five small ones. Each has a test that fails without its fix.

**A caller's own words switched a tool off for everyone**

- The gateway looked for `"tools/call"` and `"tools/list"` in the first 200 bytes of a message, and in protocol 2025-06-18 the call's arguments stand there. An argument `"tools/list"` made the tool's refusal of the call (a 422) "the tool may have run" (a 502) and the replica's failure: calls of two tenants shut both replicas.
- The method is read from its place at the start of the message now. A message whose start cannot be read is taken for a call, so the tool may have run. The id a server gives to a request of its own is no method either. (`_method_of` in `app/mcp/connection.py`)

**Half an emoji did the same**

- A lone surrogate (`"\ud83d"`, an emoji cut in two) cannot be written to the tool server. Nothing was sent, yet the caller read that the tool may have run, and six such calls of two tenants shut both replicas. It is a 400 `invalid_value` now, before a replica is asked. (`tool_arguments` in `app/gateway/bodies.py`)
- Behind it a second guard: a call that never went out has not run, and counts on no breaker. A replica that left an earlier message of the connection without a reply is another case: that is its failure, and counts.

**What a tool server asks in a stream was counted one at a time**

- A server may ask something of the client in the stream of its answer, such as a ping. The SDK keeps each request until its reply is sent, one reply after the other. 400 pings of 1 MB were 391 MiB of memory, counted as 4.
- Such requests now add up for the whole call, for the size and value limits and in the bytes in flight; the same 400 pings end after 4 MB, at a peak of 14 MiB. Progress and log lines are each gone before the next, as before. A ping every 3 s of a 300 s call is under a hundredth of the limits.
- The reports of a stream that was dropped and resumed are gone too. The largest of each part was added up: 300 polls of 200 KB counted as 128 MiB, and the result was dropped. They count as 0.8 MiB.

**Where every caller asked for a short deadline, a repaired replica never came back**

- Only a call with the gateway's full deadline (300 s) was a trial. With callers that all send `X-Request-Timeout: 60`, a replica that was down for 30 s had no call in two simulated hours.
- Once a trial has been due for 5 minutes, a call with less time may be it, if it has more than the connect timeout (10 s). In the same simulation the replica was back after 5 minutes. A trial of that kind that gets no answer puts the next one off for 15 minutes, as any other, and counts on no breaker.

**Small ones**

- `HEADER_MISMATCH` (protocol 2026-07-28: the call's headers do not fit the tool) is said before a tool runs. When the SDK's list of tools or its second call was then turned away, the caller read "may have run"; the next replica is asked now. A second mismatch is the tool server's answer, a 422 as before.
- 64 KiB of empty comments (`:`), which some servers send to keep a stream open, held the event loop for 42 ms. They are passed over: 1 ms.
- A JSON error to the call, sent with a 401, 404, 429 or a 503 with `Retry-After`, whose body was cut off or had no room in memory, was taken for "no tool got it", and the next replica ran the call. It may be the tool's own error, so the call may have run now.
- A replica registered again while calls were out on it showed fewer calls in flight than it had.
- `MCPRegistry.select`, the round robin that nothing called any more, is gone.
- The mutation gate has the three files of `app/mcp` now. `tests/mcp/test_what_a_call_leaves.py` is for what it found untested: the breaker's test place, the counts and the texts after each end of a call.

**Left**

- A replica that hangs costs at most four callers an hour their answer once it is marked unhealthy. Only a call with the gateway's full deadline marks it: where every caller sends 60 s or less it is never marked, and in a simulated hour 429 of 14,449 calls ended there.
- Where every caller's deadline is at or under the connect timeout (10 s), an unhealthy replica gets no trial, and never comes back while another answers. Registering it again brings it back.

**What an existing caller will notice**

- Arguments with a lone surrogate are a 400 `invalid_value` where they were a 502.
- A tool server that sends more than 4 MB of requests of its own in one call has that call end in a 422. The tool has run.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: 5 minutes until a call with a short deadline may be a trial (`_TRIAL_WAITS_FOR_FULL_DEADLINE_S` in `app/mcp/registry.py`, no setting). At most four callers an hour then lose an answer to a replica that hangs and is marked unhealthy, as before (see Left).
- Default taken 2026-12-29, owner to confirm: what a tool server asks in its streams shares one limit of the result's size (4 MiB, 100,000 values) for the whole call.

## Lane share (2026-12-28): what changed and why

A second pair of eyes tried to break the lanes tools and tenant 2, and found four places where one party could still crowd out the others: two of them made by those lanes. The ids are that review's.

**One tenant kept a provider that works shut for everyone (SHARE-N1)**

- After an outage three test calls may be out, and the first that failed opened the breaker again, for twice as long. A tenant whose own calls fail quickly (a prompt that gets a 500) won that race again and again: with 10 of its calls a second beside 3 tenants whose calls work, the breaker was still not closed after an hour in 200 of 200 simulated outages that were over.
- Now a test that fails gives its place to the next call, and its tenant waits one cooldown (15 s) before it may test again, in this round and the later ones, until the breaker closes. The breaker opens again, for twice as long, only when tests of two tenants have failed in the same round. A success always closes it, also that of a test still out when others opened it again.
- So one tenant alone never doubles the cooldown, however many rounds. The price: a provider that still fails for everybody gets more test calls while it does, 7 to 18 in simulated outages of random length, where it was 4 to 5 with a single test call. It was open to all again as soon after them as before, or sooner.
- And the price with a provider that is up and fails most calls (70 to 97% of everybody's, simulated for an hour with 20 and 100 tenants): more callers get its failure. Of failures that take the read timeout, up to 30% more than before (for example 5,944 an hour where it was 4,826). Of failures that come at once, 1.5 to 3 times as many, and still few: 46 to 106 an hour where it was 29 to 43. In return about as many more calls are answered.
- Half of a hundred simulated outages were over for everyone after (3 good tenants whose calls take 20 s; the bad ones send 10 calls a second each):

| Bad tenants | One test call (until 2026-12-28) | Now |
|---|---|---|
| 0 | 37 s | 36 s |
| 1 | 67 s | 36 s |
| 2 | 1,687 s; 35 of 100 not within the hour | 66 s |
| 5 | 81 of 100 not within the hour | 126 s |

- With 20 bad tenants beside 3 good ones it still takes about 40 minutes: by then nearly every call the provider gets does fail.
- `/v1/health` and the gauge show a provider open while the breaker of the only tenant that calls it is, also while the shared one waits for a test.
- Breakers are a process's own; nothing of them is in Redis. The seeded test runs two instances side by side.

**Hung backends filled the gateway: several providers, a tool server, the embeddings API (SHARE-N3, SHARE-N6)**

- One hung provider was held to 384 of the 512 places, a second one took the rest. A hung MCP tool server and a hung embeddings API had no limit at all, and refused other tenants' chats to a healthy provider for minutes.
- One rule for all of them now (`InFlight.backend_full()` in `app/resilience/in_flight.py`): a backend that hangs may hold at most three times the places that no backend's call holds at that moment. It needs no list of who is well. However many hang, some places are left. (As first written it held healthy backends to the same, and refused them calls: "Lane busy is not hung", below.)

| Backends that hang | Each holds | Left for those that answer |
|---|---|---|
| 1 | 360 | 120 |
| 2 | 206 | 68 |
| 3 | 144 | 48 |
| 4 | 111 | 36 |

- The last 32 places come on top, for tenants with at most one call in flight. 68 places serve 22 calls a second that take 3 s each. That is less than a healthy gateway serves; the rest get a 503 with `Retry-After: 1`, billed `no`.
- This is where it settles. When a second backend hangs later than the first, the first keeps its 360 until those calls have ended (120 s at most for a provider), and 30 places and the last 32 are left until then.
- A lone chat provider still has every place, as long as no tool or embeddings call is in flight. A provider in `INFERROUTE_UPSTREAM_MAX_CONNECTIONS` has the operator's number.
- A tool call refused for this is a 503 `gateway_overloaded` that did not run; with a second replica of the tool on another address, it goes there.

**One embeddings call of 10 KB took nearly all of the memory count (SHARE-N2)**

- A legal call (2,048 inputs, `text-embedding-3-large`) counted for 300 of the 320 MiB while it ran. Another tenant's upserts were refused, 25 of 25, for as long as one tenant sent such calls one after the other.
- The memory was real, so it is smaller now. The reply is read as it arrives, each vector going to 4 bytes a number at once, and written to the caller one vector at a time. Measured for that call: 25.5 MiB at most, where it was counted as 30 (5 bytes a number). This was true only of vectors of more than about 80 numbers: see "Lane busy is not hung".
- A tenant's bodies and vectors may take at most three times what they leave free of the total, the rule the places have. So a few tenants with all that one may hold (128 MiB) leave some for the next. The only body in the gateway, and one of up to 256 KiB, is still never refused.

**What an existing caller will notice**

- `/v1/embeddings` with more than one input answers in chunks, without a `Content-Length`. A list of numbers has at most 9 digits a number, which is all that a float32 holds. `encoding_format: base64` is as it was.
- `/v1/rag/upsert` and `/v1/mcp/tools/*/invoke` can answer 503 `gateway_overloaded` with `Retry-After: 1` when the backend they need hangs. Nothing was run or billed.
- For the operator: `inferroute_mcp_tool_invoke_total` has a new status, `busy`, and `provider_share` in `inferroute_gateway_overloaded_total` also counts tools and embeddings.

**Tests**

- `tests/resilience/test_one_tenants_tests.py` (seeded outages with a clock moved by hand), `tests/gateway/test_backend_share.py`, and new cases in `test_body_cost.py`, `test_loop_held.py` and `test_vectors_held.py`. Each fails without its fix, tried in a copy.
- `app/core/connection_share.py` is a target of `ci/mutate.py`: all 42 planted bugs are found, nine of them only since the tests added here.
- Two tests failed on an overloaded machine and judged by its clock. A connection the test server closed at once was seen later than the 0.25 s in which a close counts as idle: those tests now run with that window wide open (`every_close_is_soon` in `tests/conftest.py`; the window itself is tested with times given by hand). And the check of `tests/mutation/equivalent.json` parsed a module for each of thousands of mutants, near its 120 s limit: it now looks only for the listed ones, in a second.
- Seven planted bugs made a test wait for ever instead of failing it (`tests/gateway/test_backend_share.py`, `tests/routing/test_probe_against_calls.py`). They fail by a count now.

**Left**

- Several tenants that load large batches at the same time still refuse each other with a 503 when they pass the total. Smaller calls beside them are served.
- A call whose task is cancelled from outside in the moment its stream starts does not give its provider's place back. Deadlines and clients that hang up do not do that (0 of 4,000 aimed calls each); from reading, uvicorn cancels a task that way only when it stops.
- Writing a RAG batch builds the statement's text, about 56 bytes a number for the 100 documents of a statement. That is not counted for the call: at most two such writes run at a time.

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: `INFERROUTE_PROVIDER_IN_FLIGHT_SHARE` keeps its 0.75, and is now what a backend of any kind gets.
- Default taken 2026-12-28, owner to confirm: the same three times for the memory of bodies and vectors (`TIMES_WHAT_IS_FREE` in `app/gateway/body.py`, no setting).
- Default taken 2026-12-28, owner to confirm: a tenant whose test call failed waits one cooldown, not a growing one, before its next.

## Lane busy is not hung (2026-12-28): what changed and why

A review of lane share found that its rule for hung backends also refused calls to healthy ones, and that short vectors were not counted at what they take.

**Healthy backends were refused calls the gateway had places for**

- "At most three times the places that are free" needs nobody to say who hangs, and so it held everybody to it. With answers that take 2 s: two providers with 230 calls each had 372 of 2,338 calls refused in 9 s, one with 440 beside a single embeddings caller 619 of 2,351, 340 beside 100 calls 421 of 1,803, 350 beside 60 embeddings calls 274 of 1,804. Before lane share, none.
- Now a backend that answers is held to a fixed share, 360 places, and a lone chat provider to none, as before lane share for chat. Three times what is free holds only a backend that looks hung itself: it has taken 30 calls (a sixteenth of the places) since its last answer, and that was 1 s ago or more. An answer is a reply, an error the backend itself sent, or any part of a stream. A caller who hangs up, a deadline, a cancel, a connection that failed or a read timeout is none.
- The same loads now have 0 refused from the first answers on. A cold start is another matter: until a backend has answered nobody can tell a slow one from one that hangs, and each of two is held to 206, for as long as the first reply takes. With every caller there within 1.3 s, 0 to 84 calls were refused in the 2 s before the first reply. With 220 callers each and replies of 8 to 12 s it is about 210 in 8 s, with replies of 20 to 60 s about 560 in 20 s (each caller asks again after 1 s).
- What backends that hang may hold is unchanged: 360, 206 each, 144 each.
- As first written, what a backend that looks hung holds was also taken off the share of those that answer. So 30 slow calls to an idle tool server or the embeddings API, which had never answered, cut a busy provider: on a gateway with 420 chat callers of a lone provider, 32 embeddings calls of 15 s had 107 of 546 chat calls refused while they ran, and 1,202 of 1,735 in a review's run. Now none in four runs of five; in the fifth the machine was overloaded and the provider's own answers stopped for over a second (see Left). The fixed share leaves a quarter of the places anyway.
- The price: nothing is kept back for a third or fourth backend that hangs. In simulations of a healthy provider with 15 calls a second beside backends that stop answering, refused of its calls (before and after this correction):

| Backends that hang | Before | Now |
|---|---|---|
| 2, at 30 calls a second each, 30 s apart | 1% | 0% |
| 2, at 100 a second, 5 s apart | 1% | 9% |
| 3, at 30 a second, 5 s apart | 15% | 7% |
| 3, at 100 a second, 30 s apart | 12% | 29% |
| 4, at 100 a second, 5 s apart | 31% | 46% |
- It is not a longer silence, such as 5 s, because two backends that stop answering together have no limit but 360 each until they look hung. At 100 calls a second between them they take 100 more in 1 s, and would have every place in 5 s, for up to the 120 s of the read timeout. At several hundred calls a second they still can in 1 s.
- When a tool replica's trial call after a failure finds its server full, the next call makes the trial, or that of another replica which was due before. It used to be over with nothing sent, and the wait for the next doubled.

**Short vectors were counted at a twelfth of what they take**

- `dimensions` may be as low as 1. A vector whose JSON was shorter than 1,024 characters (up to about 76 numbers) was kept as Python floats and counted as float32. One tenant's 150 calls of 2,048 inputs at 76 numbers took the process to 1,412 MiB, and 240 calls of eight tenants on the default plan to 2,243, past the 1.5 GiB an instance is advised.
- Every vector is now taken out of the reply as it arrives, whatever its length, and a call counts 768 bytes for each vector besides 5 for each number, in `/v1/embeddings` and in a RAG upsert. The same two loads (all calls sent once, at the same moment) now peak at 210 and 425 MiB. The eight tenants sending again and again for 12 s, 30 callers each, against an embeddings server on a socket, take the process to 590 to 660 MiB. The calls past a tenant's or the gateway's memory get their 429 or 503. Measured from 1 to 3,072 numbers and 1 to 2,048 inputs, a call of 512 inputs or more takes 60 to 95% of what it counts for.

**Left**

- A call also holds the piece of the reply it is reading, about 250 KB in the layers that pass it on, and the process keeps some of what calls have let go. Neither is counted, and for calls of middling size it is more than what is: 240 calls at a time of 60 inputs of 1,536 numbers count for 116 MiB and added 375 to 470. The most seen for a full gateway was 828 MiB (96 inputs), of the 1.5 GiB advised. To count it for every call would refuse the smallest ones when memory is short, so it is only said here.
- A backend that hangs some of its calls and answers others does not look hung. It is held to 360 places; two such can fill the 480 between them, and what is left then is the last 32 places and the breaker.
- Many callers that move in step can make a healthy backend look hung between two waves: one had taken 70 calls after its last answer, and the next answers were due 1.3 s later. Another call to it that comes in that gap, on a gateway about nine tenths full, can get the 503 with `Retry-After: 1`. So can calls to a lone provider while a tool or the embeddings have calls, when its answers, or the gateway, stop for a second.
- Tools or embeddings that are all a gateway serves are held to 360 places too: only a lone chat provider has them all.

**Tests**

- `tests/gateway/test_busy_is_not_hung.py`: loads and hangs simulated with a clock moved by hand, and what counts as an answer, for each kind of backend. New cases in `test_loop_held.py` and `test_vectors_held.py`.

**Defaults taken**

- Default taken 2026-12-28, owner to confirm: a backend looks hung after 30 calls (`UNANSWERED_CALLS`, a sixteenth of the places) and 1 s (`SILENT_FOR_S`) without an answer; constants in `app/resilience/in_flight.py`, no settings.
- Default taken 2026-12-28, owner to confirm: 768 bytes for each vector (`HELD_BYTES_PER_VECTOR` in `app/rag/embeddings.py`).

## Lane models (2026-12-29): what changed and why

The gaps are those of the independent score of e052aba. "The reference" is the claude-api skill's, whose model table is dated 10 Dec 2026, read again on 29 Dec.

**The two newest Claude models got older models' rules (WIRE-C1)**

- Claude Opus 5.6 and Sonnet 5.6 were listed and priced, and the adapter's tables did not name them. A table matched by prefix, so `claude-opus-5-6` was taken for `claude-opus-5`, and `claude-sonnet-5-6` for `claude-sonnet-5`.
- Against a loopback Claude that keeps the documented rules, `reasoning_effort: "none"` was a 400 on both. It is a 200 now, at effort `low`, and `adjusted_params` says so. A forced `tool_choice` was sent on for Claude to refuse; it is refused before the call, by name.
- Sonnet 5.6 was sent without `fallbacks`, and its later system messages went as reminders in the user turn. Both are as on Sonnet 5.5 now.
- One difference: a request to Sonnet 5.6 that still has a system message among its turns names its fallback, `[{"model": "claude-sonnet-5-5"}]`, in place of `"default"`. The reference asks for that, because Sonnet 5 takes no such message. The hold already counted Sonnet 5.5. Sonnet 5.5 itself can only fall back to Sonnet 5, and the reference does not say what to do there, so it keeps `"default"`.
- The reference describes both models in every table, so no rule had to be taken from an older one.
- A name now matches only itself and its dated or suffixed forms (`claude-opus-5-5-20260801`), never a later version. Only the 3.x and 4.x lines, which take no new models, still match by prefix. A Claude model that no table names gets no special rule. "Do not think" is asked of it outright, so one that cannot stop thinking says so in a 400.
- `tests/adapters/test_claude_model_rules.py` holds a row for each of the 21 Claude models of the catalog, written from the reference: forced tools, system messages, thinking off, fallbacks, efforts, prefill, sampling. A model added to the catalog without a row fails it.

Read for the other models at the same time:

- Claude Fable 5.2 and Mythos 5.2 may fall back to Claude Fable 5.1, which bills twice what Opus 5 does. The budget's hold counted only the two Opus models. It counts Fable 5.1 too.
- An effort an older model does not have was sent on, and came back as a 400 without a name. It is refused before the call with `param: "reasoning_effort"`, so `"auto"` can ask another provider: any effort on Haiku 4.5, `xhigh` and `max` on Opus 4.5, `xhigh` on Opus 4.6 and Sonnet 4.6.
- The retired Claude Sonnet 4 and Haiku 3.5 were said to take a JSON schema. The reference does not list them, so the catalog says no.

**The pages a web search cites were lost (WIRE-C2)**

- `web_search_options` went to OpenAI, and `message.annotations` was never read. The caller paid for a search and got the text without its sources, and nothing said so.
- They come through in OpenAI's shape now: in a plain reply, in a stream as `delta.annotations`, and from the exact cache. `tests/gateway/test_citations.py` reads each with the official SDK, streams both with `create(stream=True)` and with its `chat.completions.stream()` helper.
- A stream sends them once, all in one delta, just before its finish chunk. Passed on as they came, two chunks of them broke the helper ("Expected list delta entry to have an `index` key"): it joins lists by each entry's `index`, and citations have none. The caller lost a paid answer part-way. A stream that breaks off sends none: it ends in its error.
- One that is not shaped as a `url_citation` is left out, and the answer beside it is kept. A Claude reply has none: the README says so.

**Large prompts to the two newest models were held for too much (MONEY-T2)**

- The catalog had no context window for them, so the hold was not capped there. A prompt of 1.5 MB was held as 1,500,497 tokens, $8.27 on Opus 5.6. It is 1,000,000 and $5.52 now, as on Opus 5.5 (without the fallback's part). `/v1/models` shows 1M and 128K for both.

**More cached tokens than prompt tokens was billed as a price (MONEY-T1)**

- 1,000 prompt tokens of which 5,000 were cached cost $0.00975, `priced`. OpenAI counts cached tokens within the prompt, so from OpenAI that is no count now: the cost is `unknown` in a plain reply, `estimated` (from the text sent) in a stream, and in both a capped tenant pays the call's bound ($0.0022 in the probe), as for every other impossible count.
- Such a count beside no usable choice (`choices: []`) still says that the call ran. It is a 502, billed `maybe`: one usage row `unknown`, the bound charged, and no second provider. The first version of this change told it as "not billed", so it was sent on and paid for twice. A stream was never sent on: it had started, so it ends in `stream_cut_off_maybe_billed`, with one row.
- Other OpenAI-compatible servers are read as before: some report `prompt_tokens` without the cached ones, and there more cached than prompt is right. The price table itself also refuses to price such a count, wherever it came from.

**The model table was in no test (part of QUAL-R4-REST-OF-APP)**

- With every GPT model marked as unable to use tools, only an unrelated test failed, though `"auto"` would then never send OpenAI a call with tools. The table is compared with a copy written by hand (`tests/routing/reviewed_models.py`), as the prices are. The same planted bug fails 10 tests.
- `app/routing/model_catalog.py` is a target of `ci/mutate.py`; `app/routing/pricing.py` already was. All 87 bugs planted in the first are found, and in the second all but 7 that change nothing (listed with their reasons).

**What an existing caller will notice**

- `message.annotations` and `delta.annotations` on OpenAI answers that cite pages.
- On Claude Opus 5.6 and Sonnet 5.6: `reasoning_effort: "none"` works, a forced `tool_choice` is a 400 that names the field, and a declined call to Sonnet 5.6 can be answered by Sonnet 5.5 or 5, so `fallback_from` can appear.
- A capped tenant has more held for a call to Claude Sonnet 5.6, Fable 5.2 or Mythos 5.2 (the fallback's part), so it can get a 402 sooner; with a token quota, Sonnet 5.6 counts twice, as Sonnet 5.5 does. For a prompt over 1 MB to the 5.6 models less is held for each attempt.

**Left**

- A plain 200 from OpenAI with no usable choice, whose token count is broken in another way (a negative number, text), is still read as "not billed" and sent on to the next provider, as before.
- WIRE-C3: a stop of only blank space (`"\n"`), and tool-call ids with `.` or `:` in them, are still sent to Claude as they are. Neither the reference nor the SDK's types say that Claude refuses them. One live call for each settles it. If it does refuse: name `stop` in a 400, and map the ids both ways within a request.
- The rules are the reference's, not seen in a live call: no paid calls were made.
- The hold covers one fallback, the dearest target. The reference does not say outright that `"default"` tries only one. If it tried several and each billed, a call could cost more than its hold: for Fable 5.2 up to 1.6 times, for Opus 5.6 twice.
- Claude Sonnet 5.5 with a later system message and `fallbacks: "default"`: whether Claude takes it, or a declined one can then be answered by Sonnet 5, is not in the reference. One live call shows the first.
- The OpenAI and Groq rows of the reviewed model table are the catalog's own readings of 25 Dec: their pages could not be opened again.
- An OpenAI-compatible server that leaves cached tokens out of `prompt_tokens` is only noticed when they are more than the rest. Below that its calls are billed for too little. That is as it was.

**Tests**

- New: `tests/adapters/test_claude_model_rules.py`, `tests/gateway/test_citations.py`, `tests/routing/test_reviewed_models.py`. New cases in `test_openai_unusable_replies.py`, `test_cost_arithmetic.py` and `test_estimate.py`. Each fix was undone in a copy, and a test failed each time.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: Claude Sonnet 5.6 is sent `fallbacks: "default"` (or Sonnet 5.5 by name, see above), as the reference advises and as Sonnet 5.5 is. `INFERROUTE_ANTHROPIC_REFUSAL_FALLBACKS=false` turns it off for all models.
- Default taken 2026-12-29, owner to confirm: Claude Fable 5 is still sent no `fallbacks`. It takes them, but it is not among the models the reference says to send them for.
- Default taken 2026-12-29, owner to confirm: an effort the model does not have is refused, not left out, because it changes the answer.

## Lane streams (2026-12-29): what changed and why

Three gaps from the reviewers: the circuit breaker did not work for streams (ROUTE-C1), a Claude that only pings was waited for until the deadline (ROUTE-C2), and nothing said that a provider had become much slower (RUN-R4-1).

**A stream counted twice, and so the breaker never opened (ROUTE-C1)**

- Its start counted as a success and its break as a failure. A provider that broke off most of its replies never had five failures in a row, nor half of its calls failed. A stream now counts once, by how it ends, on the provider's breaker (the shared one and the tenant's) and on a replica's. Calls sent to a provider that fails for ten minutes, of 2,400 (20 tenants, two runs each, by a clock):

| Calls that fail | Plain calls | Streams before | Streams now |
|---|---|---|---|
| 50% | 190, 96 | 2,385, 2,387 | 173, 97 |
| 60% | 55, 81 | 2,360, 2,352 | 73, 87 |
| 80% | 24, 15 | 1,647, 1,783 | 47, 33 |

- At 95% it is 32 and 30 now. Those streams break at once. When they break after 1 to 20 s, and whole ones take 5 to 40 s, about 690 to 840 of 2,400 are sent at 50% broken, 250 to 380 at 80%, and the breaker opens 14 to 139 s after the trouble began.
- Counting the ends alone would have shut healthy providers. Broken streams end first: from a cold start, a provider whose replies take minutes and that breaks one in twenty after seconds shows nothing but breaks. So a stream that still runs counts as gone well once it has run for longer than the ones that broke. And no breaker opens on breaks that are few beside the streams too young to tell. Simulated at 0, 2 and 5% broken, 0.2 to 100 calls a second, whole streams of 5 s to 10 minutes, with a few plain calls of which 30% fail, and with one tenant whose every stream breaks: the shared breaker opened in none of 189 runs, nor in 800 cold starts.
- **A test call that is a long stream.** It keeps its place, but closes the breaker once it has run for longer than the calls that failed had, 5 s at most, or when it ends. After an outage in which calls got no reply at all, its start is enough, as before.
- **A caller who hangs up, the gateway's own limits, a cancel:** no failure, and a test place is given back at once; what else it says is under "Clients that leave". **A stream that never ends** is no failure by itself; the silence limit below or `INFERROUTE_STREAM_MAX_S` ends it.
- A stream is judged when the provider ends it, not when a slow client has read it.

**Clients that leave (found by a second check of the above)**

- With `INFERROUTE_FINISH_AFTER_CLIENT_LEAVES=false` and clients that mostly hang up (an autocomplete), a healthy provider was shut. A stream whose client had left was dropped from the count, and the breaks were not, so one in twenty became half of what was left: 344 of 700 calls refused through a real gateway (99% leave, 5% broken), where the old counting refused none. Now none of the 700 is.
- A stream whose client left counts for what it had shown. Longer than all that broke: gone well. Longer than the average of them only: weighed as a running stream too young to tell. Younger: nothing. Weighing every young one was tried and dropped: with 95% leaving after 0.5 to 5 s, a provider that breaks every reply after 5 to 20 s was then sent 95% of its calls, not 36%.
- After an outage, clients that never stay for 5 seconds kept the breaker half-open for good (81% of the calls of the next 15 minutes refused, simulated; now 4%, before this lane 8%). Ten test streams left, with no failed test call among them, close it. So does one that had proven itself just before its client left.
- Simulated, 5% broken after 0.2 to 3 s, 4 calls a second, 12 runs of 15 minutes each: 95% leaving after 0.5 to 5 s opened the breaker in 12 of 12 runs, 99% in 12 of 12, and now both in none. At 30 a second none either.
- **What it costs** is at a provider that breaks half its replies, where the leavers' good calls now count. Share of the calls still sent in ten bad minutes, with 95% leaving after 0.5 to 5 s:

| Broken | Replies break after | Before this lane | Leavers dropped | Now |
|---|---|---|---|---|
| 50% | 0-1 s | 96% | 5% | 16% |
| 50% | 1-3 s | 95% | 9% | 13% |
| 50% | 5-20 s | 100% | 84% | 91% |
| 80% | 5-20 s | 100% | 46% | 57% |
| 100% | 5-20 s | 100% | 36% | 37% |

- With 99% leaving after 0.5 to 5 s it is more: 98% of the calls still sent at a provider that breaks half its replies after 1 to 20 s, and 57% at one that breaks them all (100% before this lane for both, 37% and 14% with the leavers dropped). Most of those callers had got what they waited for.
- When clients leave sooner still (0.5 to 2 s, and breaks after 1 to 3 s) it is 31% at 50% broken (17% with the leavers dropped) and 8% at 100% (5%), since ten leavers may close the breaker before a test call has failed. With nobody leaving, nothing changed: the simulations above give the same numbers to the last digit.

**A provider that sends signs of life and nothing else (ROUTE-C2)**

- Each ping met the read timeout. Against a Claude that only pings, 14 plain calls of 14 ran to their deadline and the breaker stayed closed; a stream ran to `INFERROUTE_STREAM_MAX_S` (30 minutes). Now a call that hears nothing but signs of life for twice the read timeout (240 s by default) ends as a read timeout does: 504, billed `maybe`, not sent again, counted on the breakers. In the same probe five calls end so and the other nine are refused at once. For OpenAI-compatible providers the signs are comments, chunks with nothing in them, and blank lines before a plain reply. Code: `app/adapters/silence.py`.
- **A Claude that thinks is not cut.** Its thinking is not shown unless asked for, so there is nothing to pass on for minutes. It says that it has begun a thinking block, though, and the 5.6 models send an empty piece about once a second. A tool's input is held back until a whole parameter is written, which can take minutes. So inside a thinking or tool block, and once a reply that must match a schema has begun, the limit is 15 minutes: Anthropic's reference calls a request of that length normal for hard tasks, and that is all of its blocks together. Pings alone, before the reply begins or between blocks, are work of no kind the reference names.
- The limit follows the model's read timeout, so `INFERROUTE_UPSTREAM_READ_TIMEOUTS` raises it for one that needs longer. No new setting.

**A slower provider raised nothing (RUN-R4-1)**

- First tokens after 60 s instead of 1 s, for hours, fired nothing. New ticket `FirstTokenSlow`: over 15 minutes, half of a provider's streams wait more than 5 s and more than three times what half of them waited over the last day, and three in four wait longer than that half did, for 15 minutes, from 20 streams on. In that case it now fires after 23 minutes.
- Its own normal, not a fixed limit: 40 s is ordinary for a model that thinks first. The "three in four" is for a provider with short and thinking calls mixed. The median alone jumps between the two by chance: about 0.5 false tickets a day in a simulation at 20 to 40 streams in 15 minutes, and none in 18 days with it.
- The dashboard has a panel with both numbers, and the runbook a section.

**What callers notice**

- A provider that breaks its streams off is skipped after a few of them; until now each caller had a broken reply. A call that hears only pings ends after 240 s, not 300 s (a stream: not 30 minutes).

**Left**

- A break counts when it comes. A provider that breaks its streams off after 30 to 120 s is noticed after 2 to 3.5 minutes, and at 50% broken most of its calls (about 1,710 to 1,960 of 2,400) are still sent.
- When streams are a small part of a provider's calls and all of them break while the plain calls work, less than half of its calls fail, so its breaker stays closed. ProviderErrorRatioHigh tells of it.
- A Claude that stalls inside a thinking or tool block holds a plain call to its deadline (300 s), which counts on no breaker, and a stream for 15 minutes. So does one that only pings where the read timeout is above half the deadline.
- An OpenAI-compatible server that sends comments while a call waits in its queue for more than 240 s is given up. Raise that provider's read timeout.
- FirstTokenSlow does not see plain calls, nor a stream whose client left before the first token. A stream counts when it has ended. A slowdown that stays becomes the normal, and the ticket closes after about half a day. The 60 s case was run with a promtool test and not on live traffic.
- After an outage, how soon a provider is back is mostly the cooldown, which doubles up to 5 minutes, as for plain calls.

**Tests**

- `tests/resilience/test_streams_on_the_breaker.py` (the table, healthy providers from a cold start, test calls, one tenant), `tests/routing/test_how_a_stream_ended.py` (each way a stream can end, and replicas), `tests/adapters/test_silence.py` (pings, comments, thinking, slow readers), and cases in the three promtool files. With the old code, 65 of the tests in these and the files below fail.
- Changed because they held the old counting: `test_replicas.py` and `test_fair_share.py` (5 broken streams shut a breaker, not 6), `test_shared_breakers.py`. `test_exchange.py` and `test_translation.py` stood in for a client method the adapter no longer calls.
- Planted bugs: 97% killed in `routing_service.py`, 95% in `circuit_breaker.py`, 96% in `breakers.py`, 99% in `failover.py`, 94% in `replicas.py`, and all 19 in `silence.py`, a new target. Every other one is listed in `equivalent.json`. In `anthropic.py` and `openai.py` only this lane's lines were run: 24 of 26 killed, and the other two are listed too. Each number in the FirstTokenSlow rule, moved up or down, fails a promtool case.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: while half-open, ten test streams whose clients left, with no failed test call among them, close the breaker (its existing `minimum_calls`; no new setting).
- Default taken 2026-12-29, owner to confirm: a test call's stream closes the breaker after 5 s at most (`PROVEN_AFTER_S`). Why: longer keeps everybody refused by a provider that is well again; shorter lets one that breaks its replies off after a few seconds back in.
- Default taken 2026-12-29, owner to confirm: signs of life alone are waited for twice the read timeout (240 s), and 15 minutes inside a thinking or tool block, or a reply checked against a schema. Why: 240 s is below the deadline, so the breakers hear of it, and nothing the reference describes takes that long outside those blocks.
- Default taken 2026-12-29, owner to confirm: FirstTokenSlow's numbers (three times the last day's median, 5 s, 20 streams in 15 minutes, 100 over the day, for 15 minutes), and that it is a ticket.

## Lane store (2026-12-29): what changed and why

Four reviews in a row found one more place that one tenant could fill for all the others. This time it was the Postgres disk (SEC-T1, SEC-T2, RUN-R4-4), and going through the code for the rest found two more ways to fill the same disk, both for nothing.

**One tenant could fill the Postgres disk**

- 43 upserts of small texts with 28 KB of metadata each grew `rag_documents` by 387 MiB in 10.8 s, for $0.0003, and deleting the tenant left the table at 387 MiB. Nothing counted what a tenant had stored.
- A tenant's documents may now take 1 GiB (`INFERROUTE_RAG_STORAGE_MAX_BYTES_PER_TENANT`, or `rag_storage_bytes` on its plan, by the admin API or `tenants set --rag-storage-bytes`). The same tenant, sending for 45 s: 107 upserts, then 403 `storage_full` at 1,021 MiB counted, with the table at 963 MiB.
- What counts is what Postgres takes: text, metadata, vector, index entries and the row, estimated from the row itself each time. The estimate was 0.93 to 1.2 times the table's real growth in most of what we measured (1.03 for vectors), and up to 5 for text that Postgres packs well.
- The count is a row for each tenant (`tenant_storage`), locked inside the write's own transaction. So upserts at once in several processes stop at the limit together, and a write that fails changes no count. A replaced document counts for the difference. The look before the embeddings are paid for says the same, without the lock.
- Replacing the same 600 documents for 80 s held 17 MiB and took 1.4 GiB, since Postgres keeps a replaced row's room until autovacuum has been there. So a tenant may also write no more than its limit within an hour: then a 429 `storage_write_limit` with `Retry-After`. The same load now stops at 950 to 980 MiB.
- Deleting a tenant deletes its rows and its count at once. The room is Postgres's to give back: autovacuum did so after 121 s with the default settings, and the file went from 963 to 12 MiB, because that tenant's rows were at its end. Room in the middle of the file stays the table's, and is used for the next documents.
- `/v1/usage` shows what a tenant's documents take and may take. `inferroute_storage_refused_total{store,tenant_id}` counts what was refused. No alert: the limit did its work, and the tenant was told.

**The same disk, two more ways**

- Feedback: free, 10 a second and up to 8 KB each, so some 6 GB a day, kept for ever. A tenant's may take 256 MiB (`INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT`).
- Metadata of calls: it is kept with each usage row for 400 days, and a cache hit has a row too. At the default rate, cache hits with the most metadata that OpenAI's limits allow added 9.1 GiB a day (31.6 in characters of four bytes) for nothing, where rows without it add 0.7. The first 1,024 bytes of a call's metadata are now free; past them, a tenant's calls may carry as much again for each call its rate admits, a day's worth at once, then a 429 `metadata_limit`. Any one call may still carry all that OpenAI allows. With rate limits off and no rate in the plan there is no such limit: first the default rate counted there too, and a tenant at 100 calls a second with 2 KB each got the 429 after 2.7 hours.

**A tenant could not delete its documents**

- `POST /v1/rag/delete` with `ids`, or `"all": true`, in one namespace of its own. They leave Postgres, this instance's memory and index, and every cached answer (the namespace's version changes, as with an upsert). Another instance that still has one in memory asks Postgres before it answers with it.
- That was not enough for a document the other instance took while Postgres was away (`persisted: false`): Postgres never had it, so no row was missing, and it was served for as long as that instance ran. A deletion now leaves its time for the namespace in the tenant's `tenant_storage` row, in the same transaction, and an instance forgets such documents taken before it. It compares how long ago each was, so clocks need not agree, and a document sent again after the deletion stays. The times of the 20 namespaces deleted from last are kept, and one time for all the others.
- A search whose document was gone by the time its text was read (another instance, or the tenant's deletion) gave an empty text in its place. It is left out.

**Every other place**

- OPERATIONS.md, "What one tenant can take", lists every table, both Redis servers, the outbox, logs, traces, series, memory, connections and places: one tenant's most, everybody's, and the file with the limit. It was made from the code. Those with no limit are in bold, with what they cost. A test fails when a new Postgres table is not in it.
- Each counter had a second line in `/metrics` with the time it began, which nothing read. 5,000 tenants with 3 models each were 180,291 lines, 18 MB and 0.65 s of the event loop a scrape; now 90,223, 8 MB and 0.33 s.
- The shadow provider's replies were kept in memory until the process ended (with `INFERROUTE_SHADOW_TRAFFIC_ENABLED`, off by default). The newest 100 are.
- A pool that a reconnect opens and then does not use (an extension missing, a refused migration) was closed by the code, but no test saw it: with the line taken out, 5 refused reconnects left 10 connections open. A test counts them now.

**The migrations**

- 9, `tenant storage`: the `tenant_storage` table, and `tenant_limits.rag_storage_bytes`. 10, `tenant deletions`: `tenant_storage.deletions`. Both are instant on a table of any size: nothing is rewritten and no row is read. An index on `feedback(tenant_id)` is built after the start, without locking the table.
- The first commit of this lane (1940532, in no release) had another migration 10, `RAG document sizes`, which kept each document's size with its row. The previous release replaced the row and left the size: 1 MB counted for 64 MB, or too much the other way, and no later count could tell. A database that ran that commit needs `ALTER TABLE tenant_storage ADD COLUMN deletions JSONB` by hand, or a new start; without it no limit holds there.
- A tenant's documents are counted at its first write, and once a day after, always from the rows. So a day's count also corrects, up or down, what the previous release wrote during a deploy and what an operator deleted by hand. Counting a full tenant took 0.04 to 0.15 s (110,000 documents, 919 MiB).
- Feedback sent with `"comment": null` was left out of the daily count, so its limit began again each day. It is counted.
- The previous release, and the commit before this lane, run on the new schema (`tests/core/check_previous_release.py`). A database that has not got the column yet stores as before, with no limit.

**Left**

- There is no limit on all tenants together: the disk must hold them. OPERATIONS.md has the sum and the queries.
- Usage rows have no limit but the plan's rate: 0.7 GB a day at the default 10 calls a second, for nothing when they are cache hits, plus their metadata. They are the bill.
- The cache Redis has no share for each tenant. One that fills it costs the others misses, and their calls the provider's price.
- Autovacuum may leave up to a fifth of a large table's rows dead before it runs.
- Metadata, like calls in flight, is counted in each process: N instances let through N times as much.
- A tenant whose limit is lowered just after it wrote a lot waits for its hour to pass, longer by as much as the old limit was larger.
- A tenant cannot delete its feedback: when that is full, the operator deletes old rows or raises the setting.
- The `/v1/rag/delete` of a whole namespace is one transaction, and ends at the write deadline (90 s).
- A deletion's time is the namespace's and not the document's: every instance, the one that got the call too, also forgets the documents nobody deleted there, if Postgres never took them. Their upsert said `persisted: false`. While an instance cannot reach Postgres it can still answer with a deleted document, and so can one of the previous release during a deploy. Without pgvector a deletion reaches only the instance that got the call.
- A deleted tenant's row takes its deletions with it: a tenant made again under the same name can find, on another instance, a document from before that only that instance had, until it restarts.
- Close to its limit, a tenant can be refused a document whose large metadata would have fitted once Postgres packed it.
- A write waits up to 20 s for the tenant's own other writes, and holds one of the places for writes meanwhile (a fifth of the pool, so one with a pool under 10). Other tenants' upserts wait with it.
- A call refused after the look at its metadata (a 402 for its budget, say) has used some of the metadata allowance all the same.

**Tests**

- New files: `tests/rag/test_storage_limit_postgres.py` and `tests/gateway/test_storage_limit_postgres.py`, on a real Postgres; `tests/rag/test_stored_bytes.py`, `tests/core/test_tenant_storage.py` and `tests/ops/test_what_a_tenant_can_take.py`.
- New cases in `test_attribution.py`, `test_schema_versions_postgres.py`, `test_database_backoff.py`, `test_store.py`, `test_store_memory_cap.py`, `test_store_state_postgres.py`, `test_degraded_search.py`, `test_error_table.py`, `test_grant_storage.py`, `test_cli.py`, `test_metric_cardinality.py` and `test_shadow_traffic.py`.
- `app/core/database.py`, `app/rag/store.py`, `app/core/tenant_storage.py` and `app/gateway/attribution.py` are now under the planted-bug gate. Killed: 159 of 169, 363 of 378, 57 of 57 and 33 of 33; the other 25 are in `equivalent.json`, each with its reason. The first run of the first two, with the tests there were, killed 75% and 72%. The bugs on the lines this lane changed in `keys.py`, `errors.py` and `routes.py` are all killed. The gate now holds about 6,900 bugs, some 1,150 for each of the six nightly parts.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: 1 GiB of documents for a tenant (some 110,000 short ones with vectors of 1,536 numbers), and as much written in an hour.
- Default taken 2026-12-29, owner to confirm: 256 MiB of feedback for a tenant.
- Default taken 2026-12-29, owner to confirm: 1,024 bytes of metadata free with each call, and as many again on average (`METADATA_BYTES_A_CALL`), no setting.
- Default taken 2026-12-29, owner to confirm: a full store is a 403 `storage_full`, which clients do not retry, and not a 429 or 507; a deletion is `POST /v1/rag/delete`, since clients and proxies may drop the body of a `DELETE`.
- Default taken 2026-12-29, owner to confirm: a tenant is counted again once a day (`RECOUNT_AFTER`).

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
21. A read timeout, or a connection dropped while the reply was awaited, is a 504 (a 502) and is not sent to another provider. A capped tenant is charged that attempt's cost bound, and the attempt shows in `usage_log` and in `/v1/usage` as a request of unknown cost (`unpriced_requests`). A token quota counts every token the attempt held. Two cases are exceptions. A kept connection that the server closed as the request arrived (before any byte of answer, head included, and within 0.25 s of the request going out) never had its request read, so the request is sent again, once. A later close may follow a run, and is a 502 like any connection dropped while the reply was awaited (section 17). An answer that is not HTTP fails over.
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
33. A reply no longer waits for Postgres: its usage row reaches usage_log in a batch, within about 250 ms (or about 250 ms after another worker's pass that is still writing ends), so `/v1/usage` can lag a reply by that much (package 11).
34. A call that several models billed for (a server-side fallback) is a usage row per model, each with its own tokens, cost and unit prices; `/v1/usage` still counts it as one request.
35. The gateway's own calls (the classifier, the semantic cache's embeddings, shadow traffic) leave `gateway_internal` rows for the tenant whose request caused them. They are left out of `/v1/usage` and the caps unless `INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS` is on.
36. A call whose process died while the provider had it is billed at its bound, as an `attempt:interrupted` row with `cost_status` `unconfirmed`. A row of a closed month cannot be updated, and a late row for it is billed in the next open month.
37. Every error carries `X-InferRoute-Billed` (`no`, `maybe` or `yes`), and a `maybe` or `yes` also `x-should-retry: false`, so the OpenAI and Anthropic SDKs no longer retry those calls by themselves (package 6).
38. A provider that took the request and did not answer is a 504 `upstream_timeout_maybe_billed` (a dropped connection, a 502 `upstream_disconnected_maybe_billed`), where both were `upstream_error`; the status is unchanged. A stream cut off part-way ends with `stream_cut_off_maybe_billed`, not `upstream_error`. An error object that is not billed `no` has a `billed` field.
39. An embeddings or RAG embedding call that timed out (`/v1/embeddings`, `/v1/rag/query`, a RAG upsert) is a 504 `upstream_timeout_maybe_billed`, where it was a 502 `upstream_error`. A chat's retrieval whose embedding timed out is still the 502 `upstream_error`, billed `no`.
40. A call ends at its deadline, 300 s for every attempt together, with a 504 (`request_deadline_exceeded` when nothing was sent, or every request sent came back with an error status, billed `no`; `upstream_timeout_maybe_billed` while a request that went out may have been billed). Before, each attempt had 120 s of read timeout of its own and nothing bounded the call. A longer call sends `X-Request-Timeout`, or streams; a bad `X-Request-Timeout` is a 400.
41. A client that leaves before its call was sent cancels it; one that leaves after has it finished and billed from the provider's usage, a stream too, where a stream was cut and charged an estimate.
42. A silent stream gets `: keep-alive` SSE comment lines every 15 s, and a stream ends after 1800 s with an error event.
43. An `"auto"` call waits at most 2 s for the LLM classifier.
44. A stream you leave still holds its place in your in-flight limit until the provider's stream ends, so leaving many streams at once can answer 429.
45. A stream that ends early on an OpenAI-compatible provider is charged for its input, marked `estimated`.
46. An embeddings call that times out is charged at its bound and shows in `/v1/usage` as an unpriced request.
47. A RAG upsert cut off while it was embedding answers `X-InferRoute-Billed: maybe` and `x-should-retry: false`.
48. `/v1/rag/query` whose store fails after the embedding was billed answers `X-InferRoute-Billed: yes` and `x-should-retry: false`, and the embedding is charged.
49. A streamed chat with a `namespace` whose document search is slow ends with a 504 at the call's deadline, as a plain chat does.
50. A capped tenant's hold is a little larger (lane money): the bytes of the request's JSON with every field that is sent, plus 384 tokens a request and 40 a message. A call close to its cap can get a 402 sooner. It settles to the true cost, as before.
51. A token quota holds the same bound, so a call close to its quota can get a 429 `quota_exceeded` sooner.
52. After Redis loses its data, a tenant past its token quota stays refused. Before, it had the whole day and month again.
53. A token limit set on a key in the middle of a day or month counts what the key already used in it.
54. After the upgrade, each tenant's and each limited key's first call with a token quota reads usage_log twice (its day and its month), once. With a Postgres that hangs, that call waits 5 s and is then served, counted from what Redis has. The same can happen to one call or more every 30 s until Postgres answers.
55. One tenant's failing or timed-out calls no longer close a provider to the others. That tenant is refused there for a while (503 `no_provider_available`), and with two tenants failing everyone is.
56. After a 429 or an "overloaded" with a `Retry-After`, that tenant's calls for that model are answered by the gateway with the same error and the time left, without asking the provider again, for up to 60 s; so are everyone's once a second tenant has been given one. From one vLLM replica of several, the caller's `Retry-After` is 1 while another replica is ready, and its next calls go to the others. `x_routing.attempts` shows them as `retry_after`.
57. A gateway bug while it reads a provider's reply is a 502 billed `maybe` and is not retried elsewhere.
58. The breaker gauge's `provider` label for a pinned model is its family, not the name the caller sent. A dashboard that matched full model names needs changing.
59. Startup logs a warning for each hosted provider account with no limit set, and for each read timeout that is not below the request deadline.
60. A body with more than 100,000 JSON keys and values (350,000 for embeddings and RAG) is a 400 `too_much_json`, and one nested more than 100 levels a 400 `json_too_deep`, before it is parsed. A chat with, say, 50,000 short messages gets this instead of `too_many_messages`. The JSON inside tool calls' `arguments` counts towards both. A chat's `tools` and `response_format` over 1 MiB together are a 400 `schemas_too_large`. A body in UTF-16 or UTF-32 is a 400 `invalid_json`.
61. A tenant whose calls in flight hold 128 MiB of memory in request bodies gets a 429 `tenant_concurrency_limit` with `Retry-After: 1` for the next one that does not fit; a process with less free of its 320 MiB than a third of what the tenant would hold answers 503 `gateway_overloaded`, except to small bodies. Plain text counts twice its size, an image three times, text with an emoji up to six times: a tenant can have two 28 MiB texts in flight at once, or one such image or text with an emoji. A body still arriving after 120 s is a 408 `request_timeout`: at 32 MiB, an upload slower than about 2.3 Mbit/s.
62. While Postgres is away, a key used in the last 10 minutes goes on working for chat, embeddings and the model list, and `/v1/health/ready` stays 200 for about as long. A key revoked, or a tenant deleted, meanwhile can work for up to 10 minutes on an instance that cannot reach Postgres.
63. In keys mode, tenants no longer share Claude's prompt cache: a prefix common to several is written once for each, so the first call of each costs more.
64. A 429 `too_many_unknown_keys` says to try again in at most 5 s.
65. A call whose `traceparent` says "not sampled" (flags `00`) leaves no trace in the collector or in Langfuse. Before, it was traced anyway.
66. For the operator: the gateway does not start with `INFERROUTE_TRACING_SERVICE=langsmith`.
67. For the operator: in the access log and `inferroute_http_responses_total`, a 200 whose client left before its last byte has `cause` `client_closed`, not `none`.
68. A field name longer than 4,096 bytes is a 400 `json_key_too_long`.
69. An error's `message` has at most 800 characters, and its `type`, `code` and `param` at most 200. A longer one is cut in the middle (`[...]`).
70. Images and bodies of many small messages or tools use up the memory limits sooner (a 429 `tenant_concurrency_limit` or a 503 `gateway_overloaded`, both with `Retry-After`): one 28 MiB image a tenant at a time, where it was two.
71. A Claude reply whose `usage` cannot be read is a 200 with `cost_usd: null`, where it was a 502.
72. A finished stream without readable `usage` uses its whole token hold of the quota, not an estimate.
73. Half of a surrogate pair in a reply arrives as U+FFFD, where the call was a 500.
74. A provider's 400, 422 or 429 with an unusual error body keeps its status and is billed `no`, where it could be a 502 billed `maybe`.
75. A chat body with several texts that hold half of a surrogate pair is refused for the first of them, not one near the end. It is the same 400, with that field as its `param`.
76. While Postgres is away, a repeated question with a `namespace` is not served from the cache: each one goes to the provider and is billed.
77. `/v1/embeddings` and RAG answer 200, charged at the bound, when only the provider's usage cannot be read (it was a 500), and 502 `unusable_reply`, billed `yes`, when the vectors cannot be used.
78. After an outage, other instances see an instance's tokens a few seconds after Redis is back (and the rows are written), not at the tenant's next call there. While Postgres is away too, each instance goes on counting its own, so the limit is up to N times looser with N instances, as during the outage.
79. `ledger reset` can now end with "Run the reset again". Counters before the named one are set, and that one and those after it are as they were.
80. A capped tenant's first call after a Redis loss waits at most 10 s for the rebuild, then gets the 503 `limits_unavailable` it got before when usage_log could not be read. The rebuild goes on, so a later retry finds it done.
81. A 429 `quota_exceeded` just after an outage can carry a short `Retry-After` (15 s at most) with `held_by_calls_in_flight` false. `reset_at` still says when the window ends.
82. A provider whose models list answers with an error is asked when no healthy one can take the call, where it was left out. A 503 `no_provider_available` still means that breakers are open (its `Retry-After` is the soonest breaker test) or that no provider for the call answers its health check (the check's interval); or that the only one's check fails and it has its few calls under way (1 s).
83. Dashboards: calls the gateway holds back left `inferroute_provider_attempts_total` for `inferroute_provider_held_back_total`. A response held back because of a provider's limit has the cause `provider_rate_limited`, with that provider, where it was `rate_limited` and `none`. While only one tenant was told to wait, the cause is `told_to_wait`, a new value: add it wherever a rule of your own lists the callers' causes.
84. An answered health check or scrape writes no access line at `INFO` and no span.
85. A Claude reply that stopped for a reason the gateway does not know has `finish_reason` `length`, where it was `stop`.
86. An `"auto"` prompt over 65,536 characters is classified by its first and last 32,768. One whose keywords are only in the middle can go to another tier.
87. `/v1/usage` lists at most 1,000 groups an answer: a caller with more must follow `has_more` with `after=<the last key>`. `has_more` is a new field. `totals` still count every group.
88. A caller's `/v1/usage` reads run one at a time. One that waits longer than 5 s for the caller's others is a 429 `tenant_concurrency_limit`. A read that Postgres cannot answer in 10 s (it was 30), or that other callers' reads keep waiting for 5 s (10 s more when it takes over 1 s itself), has `"usage_store": "unavailable"`.
89. A call that runs past midnight UTC counts against the USD caps of the day and month it ends in, not those it began in.
90. A capped tenant that sends OpenAI a `prediction` has more held while the call runs, so it can get a 402 sooner, and with a token quota a 429 `quota_exceeded` sooner.
91. A plan of more than 5,120 requests a minute with no `max_in_flight` of its own has at most 256 calls in flight in a process, half of `GATEWAY_MAX_IN_FLIGHT`. Past them it gets a 429 `tenant_concurrency_limit`.
92. A tenant with two or more calls in flight can get a 503 `gateway_overloaded` from 480 calls in the process on, where it was 512.
93. For the operator: `/v1/admin/tenants` replies can carry a `warnings` list.
94. A 200 that cannot be unpacked (its compression is broken, or stops early) is paid for by the caller, as for a dropped connection: a 502 `upstream_disconnected_maybe_billed`, a capped tenant charged the call's bound, an unpriced request in `/v1/usage`, and no other provider asked. For a broken one from an OpenAI-compatible provider the bill is as it was, and only the message is new. One from Claude was billed `no` and the next provider was asked; for embeddings and RAG it was a 500 billed `no`. One that stops early was billed `no` everywhere but on an OpenAI-compatible stream.
95. An error status whose body is corrupt, cut off or stalled is that status, billed `no`, and goes to the next provider when that status does. Before, an OpenAI-compatible provider's was a 502 billed `maybe`, and when the connection dropped in the body the call was charged at its bound. An embeddings 429 like that is a 429, where it was a 500 or a 502. A chat, or a `/v1/rag/upsert`, whose deadline passes while such a body is still on its way is billed `no`, where it was charged at its bound.
96. A redirect from a provider is billed `no` always. One that answered an OpenAI-compatible stream, and most whose body could not be read, were charged at the call's bound.
97. The body of a provider's error is waited for 2 s and read up to 64 KiB. Past either, the error keeps its status and `Retry-After` and loses the provider's own message.
98. An MCP tool call counts in `max_in_flight`, so a tenant with many at once can get a 429 `tenant_concurrency_limit`, and it ends at the request deadline (300 s, or `X-Request-Timeout`).
99. An MCP call that was sent and not answered is a 502 or 504 `tool_may_have_run` with `x-should-retry: false`, and no other replica is asked. With every breaker open it is a 503 `tool_unavailable`, where it was a 502. Every error the tool server answers is a 422.
100. An MCP result over 4 MiB is a 422 (`INFERROUTE_MCP_MAX_RESULT_BYTES`). `GET /v1/mcp/tools` no longer shows a tenant `in_flight`.
101. A 200 from a provider that is not JSON is a 502 `upstream_disconnected_maybe_billed`, charged at the call's bound and not sent to another provider, for chats and embeddings. It was billed `no` and sent on.
102. Blank text in an assistant, system or tool message is not sent to Claude, which answered such a request with a 400.
103. The fixed text for a provider's refusal ends in "The gateway's log says more under this response's X-Request-Id". Its status, `code`, `type` and `param` are as they were.
104. On a busy instance several events of a stream can come in one network read. The events are the same.
105. For the operator: `/v1/health/ready` answers 503 while usage rows have no place to go, with the check `usage_rows`. The one-host deployment needs `GRAFANA_ADMIN_PASSWORD`. The log no longer holds a provider's message whole.
106. A chat, an embeddings call or a tool call can get a 503 `gateway_overloaded` while the gateway still has free places, when its backend holds three times as many calls as there are free places. Before, only a provider that had 384 answered so.
107. `/v1/embeddings` with several inputs answers in chunks, without a `Content-Length`, and writes at most 9 digits a number.
108. A tenant whose RAG documents take 1 GiB of Postgres (or its plan's `rag_storage_bytes`) gets a 403 `storage_full` for the next upsert, before its embeddings are paid for, and one that has written that much within an hour a 429 `storage_write_limit`. A tenant that is past the limit when this release is installed keeps what it has, and can replace and delete.
109. Feedback past 256 MiB for a tenant is a 403 `storage_full`.
110. A tenant whose calls carry much more than 1,024 bytes of `metadata` each, at its full rate for hours, gets a 429 `metadata_limit`. A call with less goes through at once.
111. `/v1/usage` has `storage`, a new field. `POST /v1/rag/delete` is a new route.
112. A RAG answer can hold fewer than `top_k` documents when one was deleted meanwhile. It held an empty text in its place.
113. For the operator: `/metrics` has no `_created` series any more. Nothing of ours read them; a query of your own that does needs changing.

## Found and left for later

- **CI's meshloop pin**: `.github/workflows/ci.yml` installs agent-mesh `f1b73af` (29 December), a commit on its `m0/integration` branch on GitHub. Since `4d34411` meshloop ends a run at once when a `Retry-After` is longer than it will wait, so the exhausted-quota contract test is an ordinary test now. Move the pin when meshloop moves, and when that branch merges into agent-mesh's master.
- **The classifier's own cost** is a `gateway_internal` usage row for the tenant since package 11, not charged to its caps unless `INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS` is on. Whether tenants pay for routing overhead is still the owner's call.
- **Tenant ids are derived from the secret**: keys mode refuses the default, but changing a real secret still starts every tenant afresh. Section 15 (RO-3-rest) lists what a stable stored id takes.
- **OpenAI's patch-based image models** are not in the catalog, so their images are bounded by the largest catalog figure, which their own cap (patches times a per-model multiplier, in OpenAI's vision guide) can exceed. They have no price either, so a capped tenant cannot reach them; a token quota's hold for them can be low, and the quota still counts the tokens billed.
- `.env.example` was left alone (env files were out of bounds for this work): it does not list the two secrets or the metrics token.
- The 402 message prints the cap with two decimals, so a cap under a cent reads "$0.00". `cap_usd` in the body is exact.
- `app/ratelimit/fair_queue.py` and `INFERROUTE_FAIR_QUEUE_ENABLED` exist, but nothing in the request path uses them.
- **Image holds from the image itself**: a request with an image holds the model's largest per-image figure in the budget and the token quota (item 22). Sizing the hold from the image's own dimensions, when a data URL carries them, would make it exact. It is not done.

## Lane stop (2026-12-29): what changed and why

A deploy, and the small faults around it. Measured with real processes, a slow fake provider and the real OpenAI SDK.

**A call that a deploy cut off was paid for twice**

- A plain call still running when `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S` (30 s) was over was cancelled by uvicorn. Its caller got a bare text 500 (30 of 30), without a request id, `X-InferRoute-Billed` or `x-should-retry`, or a dropped connection when it was the only one. The OpenAI SDK repeats both by itself: the provider had 2 calls where the test wants 1.
- The gateway now ends such calls itself, as a deadline that passed does: 504 `gateway_stopped_maybe_billed`, charged and recorded, with `x-should-retry: false`; the provider has 1 call. 30 of 30 get it. A call no provider had is a 503 `gateway_stopping`, billed `no`, and may be sent again. A stream gets the same code in its error event, embeddings and RAG are as chats, a tool call is `tool_may_have_run`.
- The healthy lose nothing: calls keep their whole 30 s. uvicorn's own limit is 5 s later (`ENDING_S` in `app/serve.py`), and is for what waits elsewhere, such as a write on a slow Postgres. That gets a 504 `gateway_stopped` (part of it may be done).
- What marks a wait that a stop may end is `cancelled_by_stop` in `app/core/open_calls.py`, in five places: the call to a provider, the embeddings API, a stream's next event, a tool server, a body that is still arriving. The books and the reply come after the wait, so the end does not fall into them.
- A call that ignores its cancel held the process for ever, until SIGKILL. The process now leaves 10 s after its last step whatever runs. A second SIGINT ends the calls at once; a second SIGTERM does nothing, as before.

**The usage row of a call cut off could be missing**

- The cancel fell into the bookkeeping: with 1 call cut off, 0 rows at the exit, and the row came only once a gateway ran on the same volume again. Now 1 row for 1 call and 30 for 30 at the exit, and no more after a restart.
- The first step of the shutdown waits for the calls' books, at most `INFERROUTE_SHUTDOWN_STEP_TIMEOUT_S`, before the usage writer and the pools close.
- OPERATIONS.md says to run a gateway once more on an outbox volume before deleting it.

**One provider call got two usage rows** (older than this lane; a stop made it show at once)

- A call ended by its deadline, or by a stop, after its provider had answered and while the reply was being cached (Redis hangs) got a row with an id of its own. Its attempt's line stayed open, and the next start billed it again at its bound: 0.0000045 and 0.000345 USD in a run with real processes. The row has the id of the attempt that answered now (`row_id_for_failure` in `app/gateway/billing_context.py`). An id is given out once, so no real second row is lost.
- The paid, whole reply was also thrown away there. The write to the cache is held to 2 s, and neither the deadline nor a stop lands in it, as in the bookkeeping of the failover chain: the caller gets its reply and one row at the true cost, at most 2 s after its deadline. Only the server's own cancel, at the very end of a stop, can still land there.
- A chat with a `namespace` ended during its retrieval was told "nothing was billed", though its embedding was. It says now that only the search was, on a stop and on a deadline. The header stays `no`: it speaks of the model call.

**What an operator can set was not said**

- A deploy ends what needs over about 35 s, while a call may run 300 s. OPERATIONS.md, "A deploy ends long calls", has what each caller gets, what new calls get (served for 5 s, then refused, and safe to repeat), and the numbers to let every plain call finish: 300 s, with a grace period of 345 s for compose or Kubernetes.
- The shipped 75 s holds: 5 + 30 + 5 + 10 is 50, and leaves 25 for the last steps. The test counts all of it now.

**Small ones**

- The gateway's own paid calls (`inferroute_gateway_cost_usd_total`: classifier, semantic cache, shadow traffic) were in no alert and on no panel. SpendPerHourHigh counts them, and the panel "Spend per hour" shows them by purpose.
- A backup killed by SIGKILL left its partial dump, up to a whole dump's size, for good. The next run removes any that nothing has written to for a day, before it writes its own. A tiny backup looked fine: the ticket BackupShrunk says when the last is under half the largest of seven days.
- The watchdog's beat was said to be every minute and could be every two: Alertmanager looked every minute and skipped a beat that was a moment younger than a minute. `repeat_interval` is 50 s now.
- The gateway's log on the shipped host held 250 MB, about 30 minutes at 200 calls a second. It holds 2 GB, about 4 hours. The line of a lost usage row named only the request, so the runbook's "insert it again from the log" could not be done: it now holds the row (never the metadata or the model name the caller sent). The runbook says how long the log lasts and that a deploy deletes it.

**Left**

- What a stop ended is only in the log. Prometheus cannot ask a process whose port is closed, so its last counts are in no metric and no alert.
- A lost row is still only in the log, which is on the same host. It is written there only when both the disk and Postgres refused the row, so there is no third place on the host to put it: ship the log.
- With several stores hanging at once the last steps can take longer than 25 s, and SIGKILL ends them. The rows are on the volume then.
- The first backup of a new deployment has nothing to be compared with. CostUnknown does not count the gateway's own calls at an unknown price (`inferroute_gateway_cost_unknown_total`).
- Only the `Retry-After` header and the refused connection tell a client to come back. On one host there is a gap until the new process is up.

**Tests**

- `tests/test_stop_of_a_process.py`: real processes, SIGTERM and SIGINT, the real OpenAI SDK against a provider that counts its calls, and the rows on disk after the exit. All five fail on the code before.
- `tests/gateway/test_stop_ends_calls.py`: each kind of call, ended before and after its provider had it. Three rows in `tests/chaos/test_error_table.py`. New cases in `test_entrypoint.py`, `test_usage_log.py`, `test_backups.py`, `test_deploy_compose.py`, `test_alert_rules.py` and `alerts.test.yml`.
- The mutation gate has `app/core/open_calls.py` and `app/gateway/call_deadline.py` now.

**What an existing caller will notice**

- During a deploy: a 504 or a 503 with a code where a bare 500 or a dropped connection was.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: 5 s for the replies and books of the calls a stop ends (`ENDING_S`), and 10 s until a process that does not end is ended (`LEAVE_WITHIN_S`); constants in `app/serve.py`, no settings.
- Default taken 2026-12-29, owner to confirm: a paid reply waits at most 2 s to be cached (`CACHE_WRITE_S` in `app/cache/pipeline.py`, no setting), also past its call's deadline. A write that takes longer is given up: the reply is not cached.
- Default taken 2026-12-29, owner to confirm: 30 s for calls and a 75 s grace period stay the shipped values, so a deploy ends calls over about 35 s. The other choice is 300 and 345.
- Default taken 2026-12-29, owner to confirm: the statuses and codes above (503 `gateway_stopping`, 504 `gateway_stopped_maybe_billed`, 504 `gateway_stopped`), and the cause `stopping` in the access log.
- Default taken 2026-12-29, owner to confirm: the $50 of SpendPerHourHigh is for the tenants' calls and the gateway's own together.
- Default taken 2026-12-29, owner to confirm: BackupShrunk is a ticket at half the week's largest; partial dumps go after a day.
- Default taken 2026-12-29, owner to confirm: 2 GB of gateway log on the shipped host (10 files of 200 MB).

## The shipped deployment, started whole (2026-12-29, RUN-R4-5)

`make smoke-image` starts the gateway of `ops/deploy/compose.yml` and its stores. Prometheus, Alertmanager, Grafana, the backup and node-exporter had never been started from that file. They were on 2026-12-29, on a laptop (Docker Desktop, arm64).

**What was broken**

- The first backup of a new deployment was empty. The backup container starts when Postgres is healthy, before the gateway has made its tables: a dump of 881 bytes without a table, recorded as a good backup, with nothing further until the next night. `pg_backup.sh` now refuses a dump without `usage_log`, and `nightly.sh` tries again 15 minutes later as after any failure. The same check catches a `BACKUP_DSN` that names another database.
- Grafana is set by default to install a plugin from grafana.com at each start (`preinstall` in its `defaults.ini`) and to ask there for plugin updates. Nothing here uses either: both are off.
- The token file: mode 600 under one's own name cannot be read by Prometheus's user (65534) on Linux, and Docker Desktop hides it. Shown with a file in a Docker volume. The header of the compose file and InferRouteDown in OPERATIONS.md say what to do. It was never silent: the target is down and InferRouteDown fires.

**What was seen to work, by `ops/smoke_deploy.py`**

- Both targets up, all 55 rules loaded and evaluating without an error, and only Watchdog firing on a new deployment.
- node-exporter sees the `/metrics` volume as a mount of Docker's disk (`/dev/vda1`, ext4), so HostDiskFilling and HostDiskAlmostFull have their numbers; the host's memory is there too.
- The backup's time reached Prometheus and moved with a second backup, whose dump held as many rows of `usage_log` (10) as Postgres.
- Through Grafana, 28 of the dashboard's 33 queries had data after ten calls, some streamed, and a few the provider failed. The other five are named with their reason in the script (`MAY_BE_EMPTY`), for example the drift of a reconcile that has not run.
- With the gateway stopped, InferRouteDown was at the on-call receiver after 172 s; its end came 300 s after the start was asked for, which is Alertmanager's `group_interval`. The watchdog beat 10 times, at most 60 s apart. The shipped Alertmanager file ran unchanged: the receiver has its placeholder's name.

**Repeatable:** `make smoke-deploy` (about 12 minutes), and the job `deployment` of the nightly workflow. `tests/ops/test_smoke_deploy.py` holds what needs no container.

**Left**

- No real alert channel, and so no phone, has received anything: the receivers are the owner's to fill in.
- No real host: not a Linux server, not after a reboot, not with a full disk or weeks of data. The nightly job runs it on Linux, and has not run yet.
- A panel "has data" when its query returns a value. Nobody looked at the drawing.

**Default taken**

- Default taken 2026-12-29, owner to confirm: a new deployment has its first backup up to 15 minutes after the start (`BACKUP_RETRY_S`), not at once, and its log says that the first try failed.

## Lane wire (2026-12-29): what changed and why

**WIRE-N1: an agent whose system prompt changed got a 400 it could not fix**

- What was wrong. Claude ties each thinking block to the system prompt, the tools and the messages before it, and to the thinking block before it. Its newest models (Opus 5.5-5.6, Sonnet 5.5-5.6, Haiku 5.5, Fable and Mythos 5.1-5.2) check that, and refuse the whole request when it has changed. The gateway hands thinking out as `reasoning_details` and the OpenAI SDK sends it back by itself, so an agent with the time in its system prompt got a 400 on turn 2 ("the provider refused the request as invalid"). The gateway covered one edit only: a question whose RAG context had changed.
- What changed. The note on each piece of thinking (`question_digest`) is now a keyed digest of all that Claude had read when it wrote it, and of the thinking before it. When the thinking comes back and the note no longer fits, the gateway leaves it out, and `x_routing.dropped_params` names `messages.reasoning_details`. This also covers the RAG edits.
- What does not count as an edit, as at Claude: cache breakpoints, the order of the tools and of a schema's keys, an image's address signed again, blank space around a text, a blank text block, 1.0 for 1, another model, effort or `max_tokens`. Cutting old turns off in front is an edit: the thinking of the turns that stay goes, and what is written after the cut is kept for as long as the history only grows.
- A tool call that still waits for its result goes back without its thinking when that no longer fits. The reference says so of its own `drop_block`: it drops "blocks in an assistant turn whose `tool_use` is still waiting", and the request proceeds.
- Models that do not check (Opus 5, Sonnet 5, Fable 5, Mythos 5, Claude 4.x and older) get all their thinking back, also after an edit. The old rule took thinking from them for nothing.
- The note tells nothing about the prompt. Its key is made from the provider's API key and the tenant, so nobody can test a guess against it, another tenant neither. A forged note decides only whether the forger's own thinking is sent.
- The numbers, against a simulated Claude that keeps the documented check (400 conversations of 8 turns a row):

| | Before | After |
|---|---|---|
| Edited histories, models that check: turns refused with a 400 | 1,308 of 3,200 | 0 of 3,200 |
| The same: thinking blocks sent of those carried | 11,394 of 11,871 | 6,667 of 11,871, as many as `drop_block` would keep |
| Append-only histories: blocks sent of those carried | 14,534 of 14,534 | 14,534 of 14,534 |
| Edited histories, models that do not check: blocks sent | 8,485 of 8,944 | 8,944 of 8,944 |

- The check of the review, 4,800 pairs of append-only turns, still keeps every block. The cache breakpoints are placed as before, and thinking is left out only where the prefix before it has changed, which has already ended the cache there.
- The price is time on the event loop, only where there is thinking: the whole history is digested once for the request and once for a reply that holds thinking. The first version wrote it out as JSON for that. Now long texts and images go in as they are, a piece at a time, and the older digest of the question, which every call paid for, is worked out only for a note that has it. CPU time on a loaded laptop, request and reply:

| History with thinking | Release before | First version | Now |
|---|---|---|---|
| 1 MB of text | 1.2 + 0 ms | 4.2 + 3.0 ms | 0.7 + 0.7 ms |
| 30 MB of text | 45 + 0 ms | 133 + 89 ms | 21 + 20 ms |
| 30 MB, one image | 45 + 0 ms | 125 + 90 ms | 20 + 19 ms |
| 2,046 tool turns, as many as a request may hold | 16 + 0 ms | 41 + 16 ms | 47 + 19 ms |

  Without thinking the 30 MB take under 1 ms here (45 before) and the 2,046 turns 14 ms. A thread was not needed: the longest step of such a call is the Claude SDK writing it out.
- An independent check found the first version too strict: a client that reads a tool call's arguments and writes them anew lost 117 of 4,491 blocks that Claude would have taken, and one that trims the text 292. Now none, judged by the reference's own differ, and still no turn is refused.

**MONEY-R5-1: a web search was billed without its fee, and said "priced"**

- What was wrong. OpenAI charges for each search beside the tokens. A `gpt-4o` call with `web_search_options` came back `priced` at $0.000125, its tokens alone, and a cap counted that.
- What changed. Its cost is unknown, as for a model with no price: `cost_usd` null, `cost_status` `unknown`, the header `X-InferRoute-Cost-Status`, plain, streamed, broken off, and in the shadow traffic's rows. A tenant with a USD cap is refused before anything is sent: 400 `model_price_unknown`, `param` `web_search_options`.
- No price is taken from a call that does not search. Groq, vLLM and Claude refuse the field, so no such call is ever billed there, and OpenAI's models that cannot search refuse it themselves.

**What an existing caller will notice**

- `x_routing.dropped_params` may name `messages.reasoning_details`. The value of `question_digest` is longer (58 characters, it was 32).
- A capped tenant's call with `web_search_options` is a 400. An uncapped tenant's has a null `cost_usd`, and counts for the alert CostUnknown.

**Left**

- Thinking an earlier release handed out carries the digest of its question alone. It goes back as before, so an edit elsewhere is still a 400 for it, until that conversation ends. After a deploy is taken back, the older release leaves out the thinking this one handed out.
- Thinking without a note (the client removed it), or with a note from another key (the provider's API key was changed), is sent as it came: right for an agent that only adds messages, a 400 for one that edits.
- Some rewrites still count as edits. Where the reference is of two minds the gateway is strict, since a kept block that Claude refuses is a 400: blank space around a tool's result (the differ's code trims it, its text says it counts), whole numbers from 2^63 on, two user messages made into one. A client that trims blank space in front of a text also moves the places where the thinking after it sat: 57 of 4,491 blocks in the check, which Claude would refuse too.
- An image whose address stays the same and serves other bytes is an edit to Claude, and the gateway cannot see it.
- The rule is read from the reference, and the simulated Claude is written from it too. No live call has confirmed either.
- The fee of a search is not in the price table: the reply does not say how many ran, and nobody has read the price from OpenAI's page here. That only OpenAI's search models take `web_search_options` is not confirmed live either.
- WIRE-C3 is open: it needs a live call.

**Tests**

- `tests/adapters/test_thinking_after_an_edit.py`: whole conversations against the simulated Claude, append-only and edited at random; what is an edit and what is not; a client that writes a turn anew; that a long text is digested in pieces and never written as JSON; older, foreign and forged notes; what a note tells. 26 of its 37 cases fail on the code before the lane, the other eleven hold on both. Eight of the 37 fail on the first version.
- `tests/gateway/test_thinking_round_trip.py`: through the app: the agent with the time in its system prompt, plain and streamed; the provider's key changed in the middle of a conversation; two tenants that say the same; forged notes; notes from the release before. `tests/adapters/test_claude_model_rules.py` has a column for which model checks.
- `tests/gateway/test_web_search_cost.py`, and a case for shadow traffic in `test_gateway_internal_usage.py`.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: the gateway's own digest, not the API's `prefix_mismatch_behavior: "drop_block"`. Why: that needs a beta header and an explicit `thinking` setting on every agent call, does not work with thinking `disabled` or `between_tools` (`reasoning_effort` `none`), and cannot be tried here without a paid call. The digest touches only histories that were edited, and kept the same blocks in the simulation.
- Default taken 2026-12-29, owner to confirm: thinking left out is named in `dropped_params` as `messages.reasoning_details`; the call is served, not refused.
- Default taken 2026-12-29, owner to confirm: the key of the notes is made from the provider's API key, with no setting of its own. After a change of that key the old notes say nothing.
- Default taken 2026-12-29, owner to confirm: a Claude model nobody has listed yet counts as one that checks.
- Default taken 2026-12-29, owner to confirm: a capped tenant's web search is refused, not charged a guess.

## Lane ops (2026-12-29): what changed and why

**An outbox volume the process may not write was taken in silence** (RUN5-1, RUN5-1a)

- A bind mount or a cluster volume belongs to root, and the image runs as user 10001. The gateway started, was ready, and its disk gauge said how much was free. Killed with 3 calls at a provider, it billed 0 of them after the restart, and `inferroute_usage_attempts_interrupted_total` stayed 0. On a volume it could write: 3 of 3.
- The start now writes, syncs and removes one small file there, opens the outbox as a row's append does, and lists the folder. In keys mode it ends (exit 3) and names the folder, the reason and its own user. Open mode, for development, starts with a warning.
- Refused, and not "not ready": on one host nobody asks for readiness, so the calls would be served and not billed all the same. A start that fails also stops a roll-out while the old instances are up.
- What works today still starts: a new named volume (it takes its owner from the image), a full disk (a warning: Postgres takes the rows, and OutboxDiskLow pages), an empty file of an older build that nobody can write.
- Later, while it runs: `inferroute_usage_outbox_writable` is 0 at the next scrape, and OutboxNotWritable pages at once. Seen with a real process: 0 while the disk had 38.9 GB free and calls were answered 200, and 1 again after the repair, without a call or a restart. A folder it could not enter used to fail the whole `/metrics` scrape, too.
- OPERATIONS.md says that user 10001 must own the volume: `chown` for a bind mount, `fsGroup: 10001` for Kubernetes.

**One file that could not be read held back every row, and no alert saw it** (found by the independent check of the above)

- A `.replaying.` file an earlier process left and this one may not read ended each pass: 20 calls answered 200, 0 rows in Postgres, ready, and all gauges as in good health. The change above had made it silent: before it, the scrape failed and InferRouteDown paged.
- A pass now goes past such a file, writes all others and says so once. The other way, to stop there and page, would leave every tenant unbilled for one file. `inferroute_usage_outbox_writable` is 0 meanwhile, and OutboxNotWritable pages.
- Two things wait for such a file on purpose. The calls that dead processes left open: it may hold the true row of one, and their bound, billed first, would stand for good. And a budget that has to be rebuilt from `usage_log`, as with Postgres away.
- The start logs it and goes on. No new row waits for the file any more, so refusing would only turn one bad file into an outage at the next restart.
- A journal the process may only read (a `chown` without `-R`) was passed by in silence, and its open calls stayed unbilled. Reading is enough to lock it and bill them, so they are billed.
- A folder that cannot be listed: 0 of 5 rows reached Postgres, since a pass moved them to a file it could not find. It leaves them where they are now. That folder, an outbox that is a link to nowhere, and one that can be written and not read, stop the start in keys mode, and set the gauge to 0 later.

**A broken alert receiver was seen by nobody** (RUN5-2, RUN-P5b)

- Alertmanager was not scraped, so its count of failed deliveries was read by nobody, and the watchdog's beats went on. Both Prometheus files scrape it now, and the page AlertsNotDelivered goes to a receiver of its own, `second-way`.
- `second-way` is a placeholder, as the other three are: until the owner fills it in, nobody hears of this alert either.
- `alertmanager.yml` told the owner to keep secrets under a path that nothing was mounted at. Both compose files now mount `ops/alertmanager/secrets`, read only. Git ignores all in it but its README, and it may stay empty.
- Seen with the real Prometheus and Alertmanager, the shipped files, and the on-call's secret file missing: the alert was at the second way after 104 s. With the file put there and nothing restarted, the page itself arrived 254 s later. The alert ended at 1,005 s, 15 minutes after the one failure.

**An empty or short tenant secret was taken in silence** (RUN5-5)

- A blank line in a settings file was enough, and tenant ids could be worked out from tenant names. Keys mode refuses under 32 characters now.
- A deployment that already issued keys under one must not change it: every budget would start afresh. It sets `INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT=true`, keeps its ids (the same id before and after, seen), and gets a warning at each start. The message says so itself. The development default is never taken.

**Two things the alerts did not see** (RUN5-4, RUN-R4-3)

- CostUnknown counts the gateway's own calls at an unknown price too (`inferroute_gateway_cost_unknown_total`), by purpose.
- InferRouteLateLoop reads an average, in which a loop that stops for 20 s in every 5 minutes is 0.04 s. The ticket InferRouteLoopStalls counts the stops: three or more in an hour of over 2.5 s. One or two an hour, or shorter ones, it does not see, and OPERATIONS.md says so.

**A test that depended on its order** (QUAL-R5-ORDER-DEPENDENT)

- `test_a_call_its_process_died_during_is_on_the_metrics_at_its_bound` read a counter that another test of its file adds to: 0.84 for 0.42 when that one ran first. It reads before and after now.

**The workflows, read as GitHub would run them** (RUN-P3)

- `ubuntu-latest` moves to a release with other tools; the restore drill needs `pg_restore` 16. Every job names `ubuntu-24.04`, and the job checks the version.
- Three jobs had no time limit, so one that hangs would hold a runner for 6 hours. All have one.
- The nightly mutation job was six parts of 120 minutes. By the times recorded in earlier runs, the longest part takes about 59 minutes with 3 workers and 176 with the one worker of a runner with 2 CPUs. It is twelve parts of 240 minutes now: about 35 and 106.

**Left**

- CI has still never run on GitHub. Only that shows whether the pinned actions, the downloads and the times are right. The job `previous-release` fetches commit 720cead, which is on no remote branch until this one is pushed.
- Readiness asks only for the folder's rights: one file in it that cannot be written, or a quota, shows on the metric and not in readiness.
- A claim with a bad block in the middle is read up to there at each pass, and `usage_log` refuses the rows it has. That costs time for as long as nobody moves the file away.
- On NFS, a journal the process may read and not write cannot be locked: it is logged at each pass, and not on the metric.
- The dashboard has no panel for the new gauge. `.env.example` does not have the new setting.
- All four alert receivers are placeholders.

**Tests**

- `tests/gateway/test_outbox_not_writable.py`, and one with a real process in `tests/test_entrypoint.py`. New cases in `tests/auth/test_setup.py`, `test_deploy_compose.py`, `test_failure_table.py`, `test_smoke_deploy.py`, `test_supply_chain.py`, `test_alert_rules.py`, `alerts.test.yml` and `alerts.limits.test.yml`. On the code before, 38 tests fail, and so do the new cases of the rules.
- What an earlier process left: 22 more cases in `test_outbox_not_writable.py`; 21 tests of that file fail without that change. The gate has `app/observability/outbox_gauge.py` now.

**What an operator will notice after the upgrade**

- A gateway in keys mode does not start when its outbox volume belongs to root, or when its tenant secret has under 32 characters. Both messages say what to do. Check both before the roll-out.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: an outbox that cannot be written stops the start in keys mode; a full disk does not.
- Default taken 2026-12-29, owner to confirm: a file of an earlier process that cannot be read does not stop the start, nor the other rows; it pages.
- Default taken 2026-12-29, owner to confirm: OutboxNotWritable is a page, without a wait.
- Default taken 2026-12-29, owner to confirm: 32 characters for the tenant secret, and `INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT` as the way out.
- Default taken 2026-12-29, owner to confirm: AlertsNotDelivered is a page to `second-way`, over 15 minutes.
- Default taken 2026-12-29, owner to confirm: InferRouteLoopStalls is a ticket at three stops an hour of over 2.5 s.
- Default taken 2026-12-29, owner to confirm: the receivers' secrets are in `ops/alertmanager/secrets`.
- Default taken 2026-12-29, owner to confirm: `ubuntu-24.04`; limits of 20 minutes for lint and previous-release, 90 for the tests, 240 for each of twelve mutation parts.

## Lane nul (2026-12-29): what changed and why

One character that Postgres cannot store let a tenant past every limit on the disk. Measured on a real Postgres with a tenant limited to 20 MiB, unless it says otherwise.

**Writes that failed took the disk and were counted nowhere** (SEC-R5-1)

- An upsert whose last document held a NUL (`\u0000`) had its first rows written, then refused and rolled back. Rows that are rolled back stay on the disk until autovacuum has been there, and neither `storage_full` nor the hourly write limit moved: 194 upserts, each answered 200, took the table to 1,745 MiB in 60 s, for $0.0016, with 0 bytes held. The same tenant now gets 400s, and the table grows by 0 MiB in 60 s.
- The NUL was one way of several. A commit that Postgres refuses, a request's deadline in the middle of the batch and a lost connection leave the same rows, so refusing the character was not enough.
- A write to `rag_documents` or `feedback` is now counted before its first row goes out, in a short transaction of its own (`counted()` in `app/core/tenant_storage.py`). Whatever ends the write after that, this process's death too, it has been counted. What it holds is still counted with the rows. So a tenant writes at most its limit in an hour, whether its writes succeed or fail.
- An honest tenant does not pay for a failure that sent nothing. The part of a batch that never went out is given back, in a task of its own that tries again for about 12 minutes while Postgres is away, less what the hour has made good meanwhile. So a retry after a lost connection goes in. It is asked of Postgres once: when the connection is lost then, it is not asked again, since given back twice it would let the tenant write more than its limit (1,839,048 bytes counted became 1,381,516).
- A document that is replaced is counted when its UPDATE goes out, not for the INSERT before it, which finds the id there and writes nothing. A batch of 20 that only replaces and lost its connection before its first UPDATE counted 459,668 bytes while the table grew by 0; it counts 0 now.
- A tenant whose rows an operator had deleted stayed refused until the operator had it counted: the look before the embeddings went by the old count, and no upsert came to make a new one. The look now makes the count that is due after a day, and keeps it. A refused write keeps it too: with 238 MiB of feedback, each refused rating had all of it counted again, 268 ms instead of 34 ms.
- A tenant's writes to one store take turns (an advisory lock held over both transactions). Without it, several instances would each count their batch before any had finished, and refuse a tenant near its limit that is well within it.

**What Postgres cannot store is refused by name** (SEC-R5-2)

- A NUL in one document made its whole batch non-durable under a 200 (`persisted: false`), a delete with one was a 503 that said "retry", and feedback with one in its comment was answered 200 "recorded" and never reached Postgres.
- One check (`refuse_unstorable` in `app/gateway/text_check.py`) now looks at every text a tenant sends to Postgres, before anything is embedded or billed: a document's id, content and metadata (keys and values, at any depth), the ids of a delete, the query of `/v1/rag/query`, a feedback's trace id and comment, a routing config's texts and id, `group_by` and `after` of `/v1/usage`. The 400 `invalid_value` names the field, such as `documents[3].metadata`. A lone surrogate gets the same. (A namespace could never hold either.)
- The operator's routes ask the same: `tenant` and `tenant_id` wherever the admin token names a tenant, the ids of keys, provisioning tokens, routing configs and MCP replicas, and a tool's name. They were a 500 (`POST /v1/routing/configs`), a 503 "unavailable" (keys, tokens, the export), or a 200 for a tenant that cannot exist. A `tenant_id` that is not a string was a 500 as well.
- When Postgres refuses the values themselves all the same (SQLSTATE class 22), the answer is a 400 and nothing is kept in memory, where it was a 200 `persisted: false`. One exception: a vector of another size than the column is the embedding model's fault, not the caller's, and stays as it was.

**What it costs**

- An upsert makes 6 more round trips to Postgres and a feedback 5, and neither waits for the disk once more (the count's own commit does not: `synchronous_commit` off). With the old and the new code taking turns on a busy laptop, that is 5 ms more for an upsert of one document, 17 ms for one of 100 with vectors and 3.5 ms for a feedback (median of the pairs), and more where Postgres is far away.

**Looked at, and left as it was**

- `usage_log`: a batch of rows with one that Postgres refuses is rolled back and written again row by row, so it takes its room twice, once. The usage rows of a tenant cannot hold such a value: the model and the metadata are checked before. Traces, the semantic cache and answers are not in Postgres, and there are no idempotency records.
- `/v1/embeddings` may hold a NUL: it stores nothing.

**Left**

- When the process dies during a write, or Postgres stays away for longer than the tries, the part that was never sent stays counted until the hour has made it good. A deadline that falls on the count's own commit can leave a write counted that was never sent. So can a connection lost while the giving back is under way, and a statement that found its connection gone: it may have come in, so its documents, at most 100, count. All of these take from the tenant, for an hour at most, and only matter to one near its limit.
- A crash of Postgres itself can lose the last moment of counts.
- `tenant_storage` is rewritten twice by each write. The row of a tenant that deletes in many namespaces is 2 KB, and leaves that much behind each time until autovacuum has been there: 2.4 MB a minute at 10 calls a second.
- While Postgres is too slow to finish a batch of usage rows in time, each try writes it again. That is the gateway's own doing and goes by the number of rows, not by what a tenant sends.
- The turn is a lock of the Postgres session. Behind a proxy that shares one session among clients by transaction (PgBouncer in that mode) it would not hold.
- During a deploy, instances of the release before count a write only when it succeeds.

**Tests**

- `tests/gateway/test_failed_writes_postgres.py`: for each store above, writes that fail after their first statement, and the size of the table on the disk, not only the count. Upserts fail in four ways: a value Postgres refuses, a refused commit, the deadline, a lost connection. 12 of the first 15 fail on the code before. Autovacuum is off for the tables whose growth is measured: one that came between the second and the third try cut `rag_documents` from 1.87 MB back to 82 KB, and the test, which had failed so once, saw less than half the limit. Without it the table grows by 98.6% of what is counted.
- Planted bugs, with a real Postgres: 109 of 109 killed in `tenant_storage.py`, 376 of 391 in `store.py`; the other 15 are in `equivalent.json`.
- `tests/core/test_tenant_storage.py`: what is counted, sent and given back, and when, with a clock moved by hand. `tests/gateway/test_rag_inputs.py`: each field with a NUL and a surrogate, that nothing was embedded or written, and that nothing was billed. New cases in `test_store.py`, `test_feedback.py`, `test_storage_limit_postgres.py`, `test_tenant_routing_configs.py` and `test_admin_api.py` (the operator's routes).

**What an existing caller will notice**

- A 400 where a document, an id, a query or a comment holds a NUL, instead of a 200 or a 503. For the operator the same, in an id or a tenant's name.
- An upsert or a deletion whose values Postgres refuses is a 400, not a 200 with `persisted: false` or a 503.
- Feedback can get a 429 `storage_write_limit`. A tenant whose writes succeed meets `storage_full` first.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: a write that fails counts against the hour for what it had sent, whoever's fault the failure was: the room on the disk is taken either way.
- Default taken 2026-12-29, owner to confirm: feedback may write as much in an hour as it may hold (`INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT`), no setting of its own.
- Default taken 2026-12-29, owner to confirm: what was never sent is given back at once and after 1, 5, 30, 120 and 600 s (`GIVE_BACK_AFTER_S`, no setting).
- Default taken 2026-12-29, owner to confirm: a refusal by Postgres of the values themselves is a 400 `invalid_value`.

## Lane route (2026-12-29): what changed and why

One gap that held Routing back (ROUTE-N1), what it did to capped tenants' budgets, and one that was looked at and left (ROUTE-N2).

**A provider whose streams stall was let back in after every cooldown (ROUTE-N1)**

- A test call that is a stream closed the half-open breaker once it had been open for 5 s. A provider that starts a reply and then says nothing passes that every time. Everybody was then sent to it until five of those streams had run into the read timeout, two to four minutes later, and so on for as long as it was sick.
- Now a test stream is judged by how old it was when the provider last said something. One that is only open closes nothing, and keeps its place until it speaks, ends or fails.
- **Streams that all break off after 30 s** passed a test of 5 s too. So the 5 s double with each opening in a row, as the cooldown does, up to the age at which the failed streams fell silent. After streams that stall within their first seconds, 5 s of words stay enough however often it opened.
- **What counts as saying something** is what the silence limit counts: also thinking, a tool's input, and an OpenAI-compatible server's reasoning. The adapters say so with a new event, `StillWriting`, which goes no further than routing. Pings, comments and empty chunks make none. Time in which a slow client does not read is no silence, since the gateway asks for no more meanwhile.
- **Only streams begun since the trouble did say that age.** In the first version every failed one did: streams that had run well for ten minutes when the provider fell silent then had up to 100 s of words asked of it once it was well, where 5 s are enough. A second check found it, with streams already running when the trouble began; the first simulations all began in the middle of it. The trouble begins after the last word that any of the calls that opened the breaker heard, or when the last of them was let through, if they heard none.
- **Clients that leave** (with `INFERROUTE_FINISH_AFTER_CLIENT_LEAVES=false`; otherwise the gateway reads on): ten test streams left with no failed one among them close the breaker, as before. Those left after 5 s of silence look like a stall, so ten of them are not enough. They close it once five minutes have gone by (twice `INFERROUTE_CIRCUIT_BREAKER_HALF_OPEN_TIMEOUT_S`) in which no test call failed and none is out that is older. In the first version they never did: a healthy model that thinks for 20 s, all of whose clients left after 6 to 18 s, was still shut 20 minutes later.
- **A breaker that had been closed for less than a minute** when the calls that opened it again were made now stays open for twice as long. It measured up to when they failed, so two minutes of waiting in vain counted as two good minutes. For a stream that had begun it was right already.

Calls sent in the second half hour of a sick hour, of about 7,200 (20 tenants, 4 calls a second, by a clock, three runs each). "From the start": the simulation begins with a sick provider. "After 15 good minutes": its streams of 5 to 10 minutes are running when the trouble begins, and are cut short by it.

| The provider | Before, from the start | Now | Before, after 15 good minutes | Now |
|---|---|---|---|---|
| Plain calls all hang 120 s | 17, 17, 14 | the same | 16, 18, 15 | the same |
| Streams all stall after 0 to 3 s, 120 s | 1,658, 1,680, 1,722 | 17, 15, 16 | 1,615, 1,507, 1,547 | 17, 16, 16 |
| Streams all stall after 0 to 3 s, 240 s | 2,948, 2,837, 2,976 | 15, 15, 15 | 2,970, 3,141, 2,844 | 15, 15, 15 |
| Streams all stall after 0 to 20 s, 120 s | 2,000, 1,702, 1,808 | 16, 16, 18 | 1,602, 2,008, 2,003 | 17, 16, 18 |
| 40% plain 500s, the other calls stall 120 s | 743, 716, 890 | 18, 18, 14 | 803, 801, 1,054 | 19, 18, 19 |
| Streams all break off at 30 s | 625, 564, 603 | 20, 18, 21 | 575, 590, 599 | 19, 20, 23 |
| Streams all break off at 10 to 60 s | 875, 790, 734 | 20, 20, 20 | 748, 761, 670 | 20, 25, 19 |
| 60% break at once | 79, 55, 96 | 77, 53, 61 | 86, 66, 95 | 60, 52, 66 |
| 60% break after 1 to 20 s | 511, 419, 455 | 367, 410, 282 | 453, 501, 473 | 343, 362, 400 |
| 80% break at once | 44, 46, 51 | 12, 18, 30 | 49, 42, 47 | 22, 33, 21 |
| 80% break after 1 to 20 s | 314, 246, 332 | 193, 188, 213 | 293, 260, 298 | 126, 53, 209 |
| More and more stall, all of them after half an hour | | | 1,886, 1,957, 2,043 | 16, 16, 19 |
| More and more break at 30 s, all of them after half an hour | | | 615, 585, 673 | 17, 17, 23 |

- **Healthy traffic pays nothing.** The reviewer's 48 runs of a provider that breaks 3% of its streams (0.2 to 40 calls a second, with nobody or 90% of the clients leaving) open no breaker, before and now. Nor do models that say something only every 45 s, or nothing at all until they end, with one stream in twenty broken or stalled.
- **While the breaker is closed a running stream still counts by its age, silent or not.** Counting only those that had spoken was tried and dropped: it shut a healthy provider with quiet streams that breaks one in twenty, and gave a sick one no fewer calls. A stalled stream does count as going well there until the first of them fails; none outlives that one.

Seconds from the end of the cooldown until everybody is served, the provider being well again just then (mean of four runs):

| It was sick with | Its traffic now | Before | Now |
|---|---|---|---|
| Errors, or calls that hang | any | 0 to 2.5 | the same |
| Stalls | streams of 5 to 10 minutes | 5.1 to 5.7 | 6.0 to 6.3 (a word every 2 s) |
| Stalls | streams of 1 to 3 s, or plain calls | 1.4 to 2.5 | 1.5 to 2.4 |
| Breaks at 30 s | streams of 5 to 10 minutes, after the 1st, 2nd, 3rd, 5th opening in a row | 5.5, 5.4, 5.2, 5.2 | 6.5, 10, 20, 30 |
| Stalls | a model that says something every 20 s | 5 | 20 |
| Stalls | a model that is silent for its first 60 s | 5 | 60 |

From the moment it is well until the last refusal, which is mostly the cooldown still to run (mean of 16 runs):

| It was sick with | Its traffic now | Before | Now |
|---|---|---|---|
| Stalls of 120 s, 240 s | streams of 5 to 10 minutes | 193 s, 294 s | 114 s, 103 s |
| Stalls of 120 s, 240 s | streams of 1 to 3 s | 186 s, 253 s | 110 s, 96 s |
| Breaks at 30 s | streams of 5 to 10 minutes | 189 s | 207 s |
| Breaks at 30 s | streams of 1 to 3 s | 181 s | 154 s |
| Stalls of 120 s, 240 s | a model that is silent for its first 60 s | 193 s, 288 s | 168 s, 217 s |
| Breaks at 30 s | a model that is silent for its first 60 s | 189 s | 282 s |
| Breaks within 3 s | streams of 5 to 10 minutes | 147 s | 159 s |
| Breaks within 3 s | a model that is silent for its first 60 s | 147 s | 244 s |

The same after 15 good minutes, then a sick time, then a well provider (mean of eight runs, streams of 5 to 10 minutes):

| It was sick with | Half-open to closed, before | Now | Refused once it was well, before | Now |
|---|---|---|---|---|
| Stalls for 10 minutes | 5 s | 7 s | 378 | 543 |
| Stalls for 30 minutes | 5 s | 21 s | 756 | 256 |
| 500s for 30 minutes | 12 s | 12 s | 504 | 504 |
| Hanging calls for 30 minutes | 6 s | 7 s | 434 | 438 |
| Breaks at 30 s for 30 minutes | 5 s | 31 s | 401 | 452 |
| Stalls for 30 minutes, and then a model silent for its first 60 s | 5 s | 76 s | 756 | 507 |

- The 21 s are one run of 120 s and seven of about 6: three stalled test calls were out when it got well, and hold the test places until the first is given up, as plain calls that hang do.
- The 543: before, a sick provider had been let back in several times by then, so less of its cooldown was left.

Tried with the real routing service and the real replica adapter, on an event loop whose clock jumps (two runs each, 2 calls a second, after some good minutes):

- Of about 2,400 calls in the last 20 of 40 sick minutes, a provider whose streams stall gets 11 (636 and 675 before), and 13 to 15 when they break at 30 s (241 to 277). One tenant alone: 9 and 12 (696 to 755, and 224 to 244). Two replicas: 19 to 20 and 30 (773 to 950, and 293 to 469). With half the clients taking 1 to 30 s over each piece it is the same as without.
- Nothing piles up: after 5,500 calls, half of them cancelled at a random moment and four in ten of the rest left early, no breaker has a stream on record and none is open at the provider. A closed breaker still names its last test calls, three at most, until it opens again, as before.
- What a breaker is told of each event costs 0.7 to 0.8 microseconds of CPU an event: measured twice on a busy laptop, reading one cost routing 1.1 and 1.5, where it was 0.4 and 0.8.

**A stalled provider emptied capped tenants' budgets**

- That a stream with an unclear end is charged its bound is the rule, and stays. What changed is how many there are. Through the gateway, with two capped tenants, five streams that say one word and stall, and a sixth that is the test call: the next 40 calls are all refused, where they were sent and charged before. The first tenant pays for its three streams, and nothing for its 20 calls after them.
- In real time, with Postgres and Redis: 20 capped tenants, 4 streams a second for 100 s, each with `max_tokens` 8,000, at a provider that says one word and stalls. The read timeout was 12 s and the cooldown 2 s, so that it fits. Of 400 streams 196 were sent before and 69 now, and of the 200 in the second half 102 and 8. The caps were charged $1.30 before and $0.46 now, for words worth about $0.001. Most of what is left is the first 12 s, before any of them had failed.
- README (Budgets) and the runbook (CircuitBreakerOpen) now say what such a stream takes from a cap, that most of them come before the first is given up, and how to see what they took.

**A shorter silence limit inside a thinking block (ROUTE-N2): left as it is**

- A Claude that stalls inside a thinking block is still waited for 15 minutes. The reference describes an empty `thinking_delta` about once a second for Opus 5.6 and Sonnet 5.6, with one `display` setting, and calls it a keepalive that holds the connection open. That is no promise that every model at work sends one, nor that one which sends them is at work. A limit built on it could cut a Claude that thinks.

**Left**

- Streams that all break off after 120 s or later still get 15 to 20% (1,108 to 1,448 of 7,200; it was 1,384 to 1,709). They pass any test shorter than that.
- When 60% of the streams stall and the rest are whole, 826 to 1,598 are sent (it was 1,880 to 2,251); at 80%, 269 to 1,162 (1,756 to 1,939). A whole test stream closes the breaker, and the stalls count two minutes later.
- When 90% of the clients leave a stalled provider within 6 s, 1,516 to 2,056 are sent (it was 2,347 to 2,390): a stream left that soon looks like one of a slow model. A stricter rule for these was tried and dropped, as a slow model that was well again took two to three times as long to come back.
- A tenant calling alone is stopped by its own breaker, which is made at its first failure and does not know how long the streams before it ran. It lets one more round of about 50 streams through, once.
- A stream that stalls inside a thinking or tool block counts 15 minutes later, so at the start of such an outage more are sent.
- With `INFERROUTE_FINISH_AFTER_CLIENT_LEAVES=false` and a model whose first word takes longer than all its clients wait, everybody is refused for five minutes after the cooldown, 1,533 calls in the simulation (410 before this lane). One client that waits for the first word ends it: with 5% who do, about 100 s and 777 calls (411 before).
- A client that reads nothing for 5 s while a test stream is out counts for the provider, stalled or not. It has to leave more unread than the network's buffers hold, which a stalled provider's few words do not fill.

**Tests**

- `tests/resilience/test_stalled_streams.py`: the rows of the first table, healthy and quiet providers, how soon one is back, slow clients and leavers, by a clock moved by hand. In `tests/routing/test_how_a_stream_ended.py` a test stream that stalls through the routing service and through a replica. In `tests/adapters/test_silence.py` what counts as saying something, up to the breaker. In `tests/gateway/test_streaming.py` the two capped tenants.
- In the same file, a provider that is well for 15 minutes first (the rows of the first table, and how soon it is back), and clients that leave in silence. With the age asked of every failed stream again 4 of them fail, and with silent leavers never counted 5.
- With the test stream judged by its age again, 26 of them fail; without the doubling 12; with silent leavers counted, or the closed minute measured as before, one each.
- Changed because they did not know the new event or held the old rule: `test_streams_on_the_breaker.py`, `test_replicas.py`, `test_anthropic_stream.py`, `test_openai_wire.py`, `test_unfinished_replies.py`.
- Planted bugs: 449 of 470 killed in `circuit_breaker.py` and `breakers.py`, and the other 21 are listed in `equivalent.json`. In `routing_service.py`, `replicas.py`, `openai.py` and `anthropic.py` only this lane's lines were run: 23 of 23. The 470 were run without a real Redis, the 23 with one. Of the 34 on the lines changed after the second check 32 are killed, with a real Redis, and the other two are listed.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: the 5 s of words asked of a test stream double with each opening in a row (5, 10, 20 s and so on), up to the age at which the failed streams fell silent. Why: without it a provider that breaks every reply off after 30 s keeps getting 8% of the calls. The cost: one that was sick in that way and is well again, with only long streams, is back up to 25 s later, at most a third of the cooldown just waited.
- Default taken 2026-12-29, owner to confirm: a model that is quiet at first is back at its first word or at the end of a reply, not after 5 s. Until then it cannot be told from one that stalls.
- Default taken 2026-12-29, owner to confirm: ten test streams left after 5 s of silence or more close the breaker only after five minutes (twice the half-open timeout) without a failed test call. Why: after once that time, a stalled provider nine in ten of whose clients leave was let back in every fifteenth time. Reading such a stream on would tell sooner, but costs what the operator has switched off.

## The first run on GitHub (2026-12-29): what changed and why

The suite passed on the laptop and failed in all four test jobs and in lint. One cause was a fault of the gateway, the others were tests that depended on the machine or on the Python version.

**On a slow machine a burst was refused, or counted twice, with Redis well (the gateway's fault)**

- 1,000 checks or holds at once open the pool's 100 connections together. On GitHub's runner the event loop was 0.5 to 0.8 s late just then, and a connect may take 0.5 s: all 100 were given up. A hundred USD holds got 503 `limits_unavailable`. A hundred rate checks were counted in the process alone, in a bucket of its own: 200 calls got in where 100 may. No USD cap was passed.
- The time the loop was late is no time Redis took. A connect, a reply and the ledger's whole step (`INFERROUTE_BUDGET_STORE_TIMEOUT_S`) now get it on top of their timeout, up to 3 s (`LoopLateness.timeout`, `app/core/loop_lateness.py`). The reply too, since with the connects mended it was next: the answer lay in the socket, and its hold was refused. On a loop that is on time nothing changes. The new timer costs 3 to 4 µs more than asyncio's for each command.
- The two cooldowns after which a silent Redis counts as hung, whatever the loop does, now begin when the first command began to wait, or with Redis's last answer after that. They began at its timeout, which can come 3 s later now.

Bursts that were exact (100 in, 900 refused), of 1,000 calls each, in a Linux container with part of one processor:

| Processor | Python | Before: checks, holds | Now: checks, holds |
|---|---|---|---|
| 0.3 | 3.14 | 14 of 15, 14 of 15 | 20 of 20, 20 of 20 |
| 0.3, the laptop at ten times its load | 3.11 | 8 of 10, 2 of 10 | 10 of 10, 8 of 10 |
| 0.1 | 3.14 | 2 of 5, 0 of 5 | 11 of 12, 10 of 12 |

A Redis that takes connections and never answers, with the loop held again and again. Seconds until the breaker opens, for one caller and for 20 at once, and the longest one command waited:

| The loop | Before | Now |
|---|---|---|
| on time | 3.0, 2.0; 1.0 | 3.1, 2.0; 1.0 |
| held 20 ms of every 60 | 3.0, 2.0; 1.0 | 3.9, 2.6; 1.3 |
| held 150 ms at a time | 12.5, 12.6; 1.4 | 10.7, 7.2; 3.5 |
| held 600 ms at a time | 12.1, 12.1; 0.6 | 18.7, 12.7; 6.0 |

**Tests that depended on the machine or on Python**

- The unit test of LatencyP95High expected `3m 29s` for a value of 210 s to the last digit. An ARM processor gives 209.99…, GitHub's x86 gives 210 and shows `3m 30s`. The input is off that edge now (205.3 s). All 34 different values that the three files show were printed in full: no other comes to lie on an edge by arithmetic.
- 37 tests that run on a simulated clock stopped on Python 3.11. Claude's client asks for its platform in a thread. With nothing else to run, the clock had no timer to skip to while the loop, at its end, waited for that thread. Later versions wait with a limit of 300 s, which the clock skipped at once, so they passed with a warning. Work for a thread is now done on the simulated loop itself.
- A provider's counts nested 2,000 deep: Python 3.11 cannot read past about 1,000 levels, so the reply was a 502 there. The test has 500 now, which every version reads and no reply can carry (254).
- A replica was marked down by the machine's own clock, then the test's clock was put in, which starts at 1,000 s. On a machine that was started less than about 16 minutes before, the replica was back.
- An upsert that gets no connection: the test locked the table against reads too, so all three upserts waited 30 s in the check before the write and then raced for the two places. It locks out writes only: 0.6 s instead of 30, and no race.
- Three more that failed in a Linux container here, not on GitHub: chunks that must not be written together were a real millisecond apart (they are on the simulated clock now), a large command that Redis does not take had to open the breaker at the third try, also when the loop was late, and an embedding cut off by its deadline had 0.4 s to get as far as the provider (1.5 now).

**Left**

- With a tenth of a processor some bursts still lose checks: the loop was up to 8.7 s late, and the wait for a free connection (`INFERROUTE_REDIS_POOL_TIMEOUT_S`, 5 s) counts every second. Such a hold is refused (503, `Retry-After: 1`) and such a rate check counted in the process, as before.
- On Python 3.11 a reply nested deeper than about 1,000 levels is still a 502 that says it may be billed. The image runs 3.14.
- A command to Redis that cannot be sent in time (the socket takes no more) has its plain timeout.

**Tests**

- `tests/core/test_late_loop.py`: a connect and a reply that wait only for the loop get their answer; how much is given back, by a simulated clock; when the two cooldowns begin. `tests/budget/test_how_long_a_call_waits.py`: a hold waits 2 s and what the loop was late. `tests/ratelimit/test_gateway_redis_pool.py`: both bursts run a second time with the loop held for 0.6 s while they connect, which fails on the code before on any machine.
- Planted bugs: 178 of 189 killed in `redis_store.py` and `loop_lateness.py`, and the other 11 are listed in `equivalent.json` (2 of them new). None can be planted in the ledger's changed lines.

**Defaults taken**

- Default taken 2026-12-29, owner to confirm: 3 s of the loop's lateness at most are given back to one wait. Why: the bursts above needed up to 2, and without an end a request would wait at each Redis step for as long as the overload lasts.

## Lane route (2026-12-30): what changed and why

**A quick refusal let everybody back in to a provider that stalled (ROUTE-N3)**

- A 400 or a 429 comes from the provider's front door within a tenth of a second. While the breaker was half-open it counted as an answer and closed it, for all tenants and every kind of call, although each stream still stalled.
- Now a refused test call (400, 404, 413, 422, 429) is no verdict. Its place is free again at once. While the breaker is closed a refusal is an answer, as before. A 401, 402, 403, 408, 409, 5xx or a 429 about the account's credit is a failure, as before; a reply that arrived and must not be used still closes it.
- So that a crowd of bad requests cannot hold every place, a tenant whose test call was refused leaves the last free place to the others for one base cooldown (15 s). With one place only (`INFERROUTE_CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS=1`) it leaves that for a second, and only when another tenant found it taken within the last cooldown: a tenant alone would otherwise keep itself out, for good if it sends a refused call and at once a repaired one. Behind one tenant with 50 bad requests a second, one place comes back after 12 s in the middle of 200 runs (42 s at most), and 1.6 good calls are refused.
- A provider that is well while it gets nothing but bad requests: the breaker stays half-open and lets them through, and the first call the model answers closes it. The gauge shows 2, and no alert fires. Some of the bad requests then get a 503 with `Retry-After: 1` in place of their 400, since all places are taken: 15% of them at 4 a second, 61% at 20.

Stalled streams sent in the second half hour, of about 7,200 (4 calls a second, 20 tenants, simulated):

| Other calls refused | Before | Now |
|---|---|---|
| none | 14 to 20 | 14 to 20 |
| 2% with a 400 | 14 to 113 | 14 to 20 |
| 5% with a 400 | 16 to 143 | 13 to 20 |
| 10% with a 400 | 18 to 614 | 15 to 18 |
| 10% with a 429 | 227 to 426 | 14 to 16 |
| 50% with a 429 | 928 to 995 | 15 to 17 |
| all those of one tenant of 20, plain calls hang | 121 | 17 |

What it costs a provider that is well again: before, the first refusal let everybody in, and now a good call has to, which takes as long as its reply. The numbers here are for replies of a few seconds. With replies of 60 s the healthy tenants are refused for up to one reply longer: 226 to 286 good calls, the last 98 to 115 s after the recovery (110 to 129, and 48 to 51 s, before). Behind five tenants with 50 bad requests a second each that is after 5 s (31 at most in 20 runs), and 0.2 good calls are refused. Without the place left to others it would be 48 s (156 at most) and 11.5 calls. Random sick spells with 2 to 90% refusals (300 runs): every breaker came back, the last good call was refused at most 309 s after the recovery (404 before), and 9.8% of the good calls were refused (9.1% before).

**The breaker went by the time of day (ROUTE-N4)**

- A clock set back an hour while the breaker was open held it open: `Retry-After` said 3,615 s. While it was closed, 30 good calls did not end a streak of failures, and two more opened it. It runs on `time.monotonic` now, as the replica pool and the Retry-After book did: 15 s, and the streak ends.
- Nothing else changes. Logs and `Retry-After` give durations, the gauge gives the state, and no breaker time leaves the process.

**A setting left at its default was a 400 on Claude (WIRE-N2)**

- `presence_penalty: 0` and `frequency_penalty: 0`, which stock clients and chat UIs send with every call, were a 400 on every Claude model, and with `"auto"` took Claude off the list. A value that asks for what a model does anyway now counts as not sent wherever the provider has no parameter for it (`NOTHING_ASKED` in `app/gateway/models.py`). Both adapters ask the same question (`InferRouteRequest.asks_for`), and routing hears of a field from the adapter only, so they cannot disagree.
- Every field with such a default, and what a call that sends it gets:

| Field at its default | Before | Now |
|---|---|---|
| `presence_penalty`, `frequency_penalty` 0, 0.0, -0.0 | 400 on Claude; sent elsewhere | not sent to Claude; sent elsewhere |
| `logit_bias` {} | 400 on Claude, Groq and vLLM | not sent there; sent to OpenAI |
| `verbosity` "medium" | 400 on Claude, Groq and vLLM | not sent there; sent to OpenAI |
| `top_logprobs` 0 | 400 on all | accepted, never sent |
| an unknown field that is null (`functions`, `function_call`, `audio`, ...) | 400 on all | as if it were not there |
| `temperature` 1, `top_p` 1 | Claude: left out and named in `dropped_params`; sent elsewhere | the same |
| `parallel_tool_calls` true, `tools` [], `tool_choice` "auto" or "none" without tools | nothing on Claude; sent elsewhere | the same |
| `stop` [] | nothing on Claude; sent elsewhere | the same |
| `n` 1, `logprobs` false, `store` false, `stream` false, `metadata` {}, `user` "", `service_tier` "auto", `response_format` text, `modalities` ["text"], null in any known field | fine | the same |

- Still refused, since they ask for something: `seed` 0 (a seed like any other), a penalty other than 0, `web_search_options` {} (a search), `reasoning_effort` "medium" on a Claude model without effort (Haiku 4.5).

**A partly sick provider (ROUTE-PARTIAL)**

- One line in the README and one in the runbook: plain calls and streams share a breaker, so when only the streams stall neither is served well. Nothing changed in the code.

**The simulations of stalled streams ran out of their two minutes (ROUTE-T1)**

- Eleven of the 74 took 0.9 million events each and 2.0 to 2.6 s on an idle machine, nearly all of them words of streams that were well for hours, one every half second. Such a stream now speaks every 15 s and once just before the trouble, a stalled one's words are made one at a time, and a loop that ran for every seed and share runs once per seed.
- The whole file: 11.4 million events and 26 s before, 2.5 million and 7 s now, with eleven tests more. The largest one takes 137,000 events and 0.3 s. A test that needs more than 150,000 events fails, by count and not by time. The limit of 120 s is as it was.
- The same ten bugs were planted under the old file and the new one. The new one sees every bug the old one saw, each with as many tests or more.

**Left**

- An MCP tool server's breaker still closes on a refusal. A tool that ran and reports an error looks the same there as one that refused its arguments.
- With one place only (three is the default) a crowd of bad requests can keep a breaker half-open for as long as it goes on, over 10 minutes in the simulation: five tenants at 50 a second whose refusals take a second each, or a hundred tenants at 5. Before, their first refusal closed it. With three places the same crowds hold it up for 7 and 12 s (31 at most).
- The partly sick case above. It needs a breaker for streams and one for plain calls.

**Tests**

- `tests/resilience/test_refused_tests.py` (new): a refused test call gives its place back and closes nothing; who leaves the last place to others, for how long, and when that is forgotten; the tenant's own breaker; a provider well again behind a crowd of bad requests is back within 45 s. With a refusal taken as an answer again eight of its tests fail, without the place left to others five.
- `test_failover_answers.py`: every status, as the answer to a test call and while the breaker is closed. `test_how_a_stream_ended.py`: a stream refused after its first words, with one breaker for the provider and one for a replica. `test_stalled_streams.py`: three more sick providers that refuse a tenth or half of the calls; eight tests fail with the old rule.
- Changed because they held the old rule: two cases of `test_failover_answers.py` and one of `test_replicas.py`.
- `test_circuit_breaker.py`: the default clock is the monotonic one. The breaker, routing and MCP tests also pass as on a machine started one second or 15 minutes before.
- `tests/gateway/test_values_that_ask_for_nothing.py` (new): what Claude, an OpenAI-compatible server and OpenAI are sent for each such value, what is still refused by name, and that `"auto"` takes turns between Claude and Groq for a client that sends all its defaults. Ten of its tests fail without the fix.
- Planted bugs: 586 of 609 killed in `circuit_breaker.py`, `breakers.py` and `failover.py`, and the other 23 were listed in `equivalent.json` already. In `routing_service.py`, `replicas.py`, `anthropic.py` and `openai.py` only this lane's lines were run: 30 of 30. With a real Redis and Postgres. `models.py` is not a target of the gate.

**Defaults taken**

- Default taken 2026-12-30, owner to confirm: with nothing but refused calls a half-open breaker stays half-open. Why: a refusal cannot be told from the front door of a provider whose model does not answer. The cost: part of a flood of bad requests gets a 503 with `Retry-After: 1` in place of the 400.
- Default taken 2026-12-30, owner to confirm: a tenant whose test call was refused leaves the last free place to others for one base cooldown (15 s), or for a second where there is one place only.
- Default taken 2026-12-30, owner to confirm: `verbosity: "medium"` counts as not sent on Claude, Groq and vLLM. It is OpenAI's own default, but a caller may have meant it.
- Default taken 2026-12-30, owner to confirm: an unknown field of the request itself that is null is ignored, a misspelt one too. With any other value it is a 400, as before.

## Small finds of the sixth score (2026-12-30): what changed and why

- **A stream could keep its place at a provider for good (QUAL-R6-BACKEND-SHARE).** A test that gives back every place failed once and nobody knew why. In 2,100 random orders of calls and cancels it failed three times, and from then on in every test after it: a place was never given back. A request whose task was cancelled after the provider's stream had begun and before its response existed dropped the stream. Its place at the provider stayed taken, and its budget was given back unspent, though the provider bills it (the attempt journal books it at the next start only, at its bound). The stream belongs to the object that closes and pays for it at once now, with no wait in between. 2,200 random orders pass. By reading the code, only a server that is made to stop cancels a request that way; a client that leaves, a deadline and an orderly stop do not. The new test cancels a stream at every step of its way, with and without finishing it for the bill; before, it failed at the seventh.

- **An error in the log that nobody made (PERF-R6-SHIELD-LOG).** A caller that waited for another's identical call and then hung up left a mark: when the shared call failed later, Python 3.14 logged it as an unhandled error, once for each caller gone. Followers now wait for the result without awaiting it, as the key lookups do. Everything else is as it was: a follower that leaves cancels nothing, and the failure still goes to those who stayed.
- **The README contradicted itself (PERF-R6-README-CONTRADICTS).** An exact cache hit takes 2.6 ms at p50 through the whole gateway; one table still said about 8. Coalescing cuts duplicate calls to one per instance, not to zero: instances do not share the calls they have under way.
- **A tenant at its limit gets no cached reply (PERF-R6-HIT-NEEDS-QUOTA).** The limits are held before the caches are looked at. That stays, and the README says it now. Default taken 2026-12-30, owner to confirm: strict, so that whether a call is let in does not depend on what happens to be cached.
- **Wrong numbers in `GET /v1/usage` went unnoticed (QUAL-R5-OUTSIDE-GATE).** A tenant could have been shown a wrong rest of its token quota and no test would have failed. `app/gateway/usage.py` is in the planted-bug gate now: 28 of its 92 planted bugs survived at first. The new tests check what is used and left below, at and above both limits, the longest range, the longest metadata key, amounts to a billionth of a dollar, an answer of exactly 1,000 groups, how many reads may run at once for each pool size, and that a slow read begins again after one second with ten. How many reads may run at once is a function of its own now (`_reads_at_once`), with the same numbers.
- **A request cancelled by a server that is made to stop lost more.** Such a cancel goes to the request's own task, which the shield around a stream's last books does not keep out: a stream whose books were half written lost its row and its place. The books are written in a task of their own now, and a stop waits for them. And the caller of a stream dropped before its response was told that nothing was billed, though the provider had begun its reply; it is told `maybe` now. The new tests cancel a stream at every step, once and again and again.
- **Two limits nobody had written down.** After a kill, the budget held for callers that only waited for a shared call is charged to their tenant's cap when it expires, though nothing was billed for them. And the published 200 calls a second has no room to spare: beside other work on the same laptop no version kept to the 100 ms limit there, and all did at 150. Both are in `OPERATIONS.md`.
- **A test of the planting tool took 5 s (QUAL-R6-SLOW-MUTATE-TEST).** It counted the planted bugs of every module to show that an empty part fails. One module in two parts shows the same.
- **Every push ran the CI twice (QUAL-R6-CI-TWICE)**, once for the branch and once for its pull request. A branch is checked by its pull request alone, `master` by its pushes, and a newer commit of a pull request stops the run of the older one. So a branch without a pull request and a tag are not checked by themselves, and a pull request that conflicts with `master` gets no run until that is solved: GitHub runs the merge of the two. Any branch can be run by hand (`workflow_dispatch`), once this is on `master`.

**Left**

- A plain call cancelled that way in the moment between its reply and its books: every place comes back, but its budget is given back unspent, and the attempt journal books it at the next start, at its bound.

**Tests**

- `tests/gateway/test_backend_share.py`, `test_stream_lifecycle.py`, `test_usage_endpoint.py`, `tests/cache/test_coalescer_cancel.py`: one or more for each point above that changes what the gateway does; each fails without its fix.
- Planted bugs: 92 of 92 killed in `usage.py`, 15 of 15 in `coalescer.py`.

## Lane ops (2026-12-30): what changed and why

**A stalled log reader stopped the gateway for every tenant** (RUN6-4)

- Every log line was written to stdout on the event loop, and a write to a full pipe waits for its reader. With the reader stopped, 94 more calls were answered, then no call, no health check and no scrape, until it was back. Docker's log drivers block in the same way when their far end hangs, and the runbook advised four of them without a word on that.
- Lines are handed to a thread now (`app/observability/log_writer.py`), which writes them in the order they came, many in one write. The same probe: 400 of 400 calls answered with the reader stopped, and `/v1/health/live` and `/metrics` 200 the whole time, also 20 s later.
- Such a gateway could not be stopped either. With 8 calls at the provider and the log not read, it still ran 75 s after SIGTERM: SIGKILL, no reply for the 8 callers, and each call billed at its bound. Now all 8 get their 200 and the process ends after 7.2 s, 5.2 s with the log read. The same as the first process of a container, which SIGTERM alone cannot end (7.7 s).
- Whatever else wrote to stdout or stderr by itself goes the same way now: uvicorn's first lines, and Python's report of an error that nothing catches (a crash, a thread, a destructor, which can run on the event loop). Such an error is a log line with a traceback, cut like every other line, where Python wrote it uncut. A process that ends with its reader gone waits 2 s at most, whatever ends it.
- Memory is bounded: the newest 8 MiB of lines wait, and the oldest are dropped. When the reader is back, the first line says how many are missing and from when to when. `inferroute_log_lines_lost_total` counts them, `inferroute_log_write_stuck_seconds` says how long a write has waited, and LogLinesLost is a ticket.
- A line that is the only record of a usage row ("LOST", "rejected by Postgres and dropped") has 8 MiB of its own and never makes way for another. It waits in memory, for the disk is what refused the row.
- With a reader, the last lines of a process still come out: before exit code 3, at a normal stop, at a crash, and before the signal that uvicorn raises again after its own last line. A closed pipe and a full disk under the log are tried again every 0.1 s, and a stop does not wait for them.
- A line costs the thread that logs it no write any more. In time it is the same: 19 to 22 µs before, 19 µs now, two runs each.
- The runbook says to leave the driver in Docker's blocking mode: the gateway bears it and counts what it loses, while `mode: non-blocking` throws lines away uncounted.

**The limit on open files was never looked at, and running out looked like a provider's outage** (RUN6-3, RUN6-1)

- The start raises the soft limit to 16,384, or to what the settings need when that is more, as far as the hard limit lets it. With the default settings they need 1,498. When the hard limit is under that, a warning names the number, the settings it comes from and how to raise it. The compose file sets both limits.
- When no file is left, the log says so once a minute. The caller gets a 503 `gateway_overloaded` with `Retry-After: 1` and billed `no` (cause `open_files`). No breaker hears of it, a provider's or Redis's, and the call is not sent round the other providers.
- 64 files are kept back and given up in that moment. A connection the process has no file for is closed by the event loop without a word, so without them neither the refusals nor the health checks would get out.
- Usage rows: the reviewer's 7 lost rows of 116 were refused by the outbox, which opened its file for each row, and then by Postgres, whose new connection is a file as well. The outbox keeps the file of its last append open now.

What callers got with every file in use, before and now (the hard limit as given, one slow provider, 17 tenants):

| Limit | Load | Before | Now |
|---|---|---|---|
| 256 | 200 calls | 119 answered, 81 cut off without an answer; health check and scrape cut off | 117 answered, 83 got the 503; both answered |
| 1,024 | 500 calls, 80 idle connections | 463 answered, 37 cut off; health check and scrape cut off | 455 answered, 45 got the 503; both answered |
| 1,024 | 40 calls, 960 idle connections | 23 answered, 17 cut off | 15 answered, 25 got the 503 |
| 1,024, soft only | 40 calls, 960 idle connections | as above | 40 answered: the start raised it |

In every run now each billed call has its row, none was refused by the outbox, the provider's breaker stayed closed, and the log names the open files as the cause. In the runs before one or two rows were refused by the outbox and went straight to Postgres, and the log had no word of the files. In the reviewer's the breaker opened, and 25 to 55 callers got a 503 for it.

- Two alerts, a ticket at 80% of the limit and a page at 95%, a panel, a runbook section, and a row in Failure modes.

**What an independent check of the two repairs above found**

- A stop with a second signal (SIGTERM, then Ctrl-C) skipped the step that writes the log out, a regression of this lane: of three usage rows whose only record was a line, none came out for a reader that had paused for 1.5 s. The forced stop writes the log out too now, and so does the last resort 10 s after the stop.
- With no file left to open, an MCP tool server was still blamed: both replicas' breakers opened, and the tool stayed off once there were files again. Now a tool call does what a chat does: a 503 `gateway_overloaded`, no second replica, no verdict. The SDK says of few requests why they failed, so the shortage is noted where the connection is made (`app/mcp/connection.py`).
- Every other caller that opens a connection was looked at. Postgres was taken to be down for 30 s after a connect that found no file, and is asked again at once now. Right as they were: the replicas of a model server, the health probes and the embeddings of RAG. The semantic cache's embeddings, shadow calls and the trace export give no verdict on anybody.
- A second shortage of files within a minute of the first left "There are files to open again" as the log's last word. Each shortage is named now.
- The thread that writes the log could die with lines in its hand (no memory), and they were in no count. They are counted, and the next line says how many are missing.
- With no thread to be had the log stayed empty, and the exit waited 2 s for it. The exit writes the lines itself then.
- On a stdout that makes no write wait (`O_NONBLOCK`), a full pipe was taken for a reader that is gone, so a burst just before the exit was cut off. It is waited for now.
- A process started without stdout counted no line as lost. It counts each now.
- A line of more than 8 MiB pushed out every line that waited. Only that line is dropped now. A machine without `/dev/null` was taken for one without files.

**What its second look found**

- With no thread to be had, Ctrl-C or a lack of memory during the exit's own write left the process waiting for a write nobody made any more, without a limit. So did Ctrl-C just as the log's thread began. Both end now, and the lines are counted.
- A tool call that found no file for its own connection got a 502 `tool_may_have_run`, though nothing had gone out. It gets the 503 now. The 502 stays for a call that was out before the files ran out.
- A tool server that failed, or never answered, was excused when the end of the session found no file afterwards, so its breaker stayed shut. Only a shortage that kept one of the call's own messages back excuses it now.
- What follows a batch of log lines that was cut short begins on a line of its own. It stood behind half a line, and no reader of JSON lines could read either. An empty line may stand there instead of the half one.
- With no memory for any write, the log's threads began and ended 3,800 times in 2 s, on a whole CPU. A thread that follows one that wrote nothing waits 0.1 s first now; a stop does not wait for that.
- Three rare ones in the same file: a stop took 3.5 s, not 2, when the log's thread died during its wait; a line taken out of the queue as the memory ended was in no count; and in a script that goes on after Ctrl-C in its first log line, two threads wrote and mixed their lines. A thread that finds no memory at all, not even to ask which thread it is, still leaves its place to the next one. What stays is Python's own: Ctrl-C at one exact point inside `Thread.start()` leaves a lock of `threading` held, and that process starts no thread any more.

**A rollback did not start, and the liveness example had no startupProbe** (RUN6-5, RUN-N8)

- Rollback step 1 says to take out the settings added for the release first, or to set `INFERROUTE_UNKNOWN_SETTINGS=warn`: the older image refuses names it does not know.
- The probes have a startupProbe of 5 minutes. A start took 9 s on a calm laptop and up to 81 s on an overloaded one, and the liveness probe alone kills a process after 30.

**What the alerts did not see** (RUN5-3, RUN-N5, RUN6-2)

- ProviderCallsSlow: half of a provider's calls take over 30 s and five times its normal of the last day, for half an hour, from 20 calls in 15 minutes on. LatencyP95High sent the reader to FirstTokenSlow for this, which does not see plain calls; both sections now name the right one. A batch of long replies that runs every night raises it on its first night only.
- ModelFailing: one model fails more than half of its calls over an hour, from 20 failures on, while its provider looks well. The runbook says that a model that fails every call is covered by its own breaker, which CircuitBreakerOpen names.
- One tenant failing alone still raises nothing. A rule for each tenant would fire for every small one with a bad hour, so the runbook says so instead.
- AlertmanagerNotScraped: Prometheus could not read Alertmanager for 10 minutes. AlertsNotDelivered is blind then.
- Panels for a provider's calls, failed calls by model, open files, the outbox gauge, and lost log lines.

**Left**

- Lines in memory are gone when the process is killed (SIGKILL, out of memory): those of the last hundredth of a second, or with a stuck reader all that wait, a lost usage row's too. `inferroute_usage_rows_dropped_total` still counts the row. More than 8 MiB of such lines, about 10,000 rows, are dropped and counted.
- Two things still write to stderr by themselves: a refusal before the log is set up (a setting that cannot be read, `WEB_CONCURRENCY`), into a pipe that is still empty then, and the interpreter's own last words when it breaks down (`Fatal Python error`).
- Far past the limit on open files, when the 64 are gone too, connections are still closed without an answer, and no metric of the gateway's sees them. Idle connections cost no key: only a load balancer can limit them.
- The two alerts on open files need the Prometheus client's process numbers, which it has on Linux only. Nothing here was run on Linux.
- A provider that gets most of its calls as streams hides slow plain calls from ProviderCallsSlow: its metric counts a stream by the time to its first event. One that goes from 1 s to 20 s stays under the 30 s.
- When the client for embeddings makes its first connection with no file left, it cannot read its certificates, and that call gets a plain 500.
- The thresholds of the new rules need real traffic.
- The test stores went away on 2026-12-30 at 11:46. What changed after that (uvicorn's own lines, crashes, the very last write) ran without them: the stop with 8 calls was measured in open mode, with no Postgres. The tests that need a store have to run again.

**Tests**

- New: `tests/observability/test_log_writer.py`, `tests/core/test_open_files.py`, `tests/gateway/test_no_file_left.py`, with real processes for the stuck reader, each way a process can end, the last lines, the limit and the kept rows. New cases in `tests/test_stop_of_a_process.py`, `test_deploy_compose.py`, `test_failure_table.py`, `test_alert_rules.py`, the three files of promtool cases, and in the tests of the usage writer.
- With one fix taken out at a time, in a copy: the log on the event loop again, 3 tests fail, one of them a gateway that stops answering; no wait for the last lines, 1; a stop with 8 calls and the log of before, 2 (neither process ended); crashes on stderr, 6; a last write that waits for room, 2; uvicorn's own log setup, 1; lost rows not marked, 6; a missing file counted against the provider, 2; failover to every provider, 2; no refusal at the door, 1; Redis's breaker told of it, 1; the outbox opened for each row, 8; the limit not raised, 1; nothing kept back, 8; no `ulimits`, 1; the old rules and panels, 6; the old runbook, 13.
- Planted bugs: 191 of 206 killed in `log_writer.py` and `open_files.py`, 211 of 229 in `usage_outbox.py`, and the others are listed in `equivalent.json` (17 of them new). In `failover.py`, `openai.py`, `anthropic.py`, `redis_store.py` and `usage_writer.py` only this lane's lines were run: 13 of 13. The first three ran without Postgres and Redis, the 13 with them.
- The repairs after the independent check: with each one taken out in a copy, at least one test fails. Of the bugs planted in their lines, 81 of 83 are killed, and the other two are listed in `equivalent.json`. The parts that check found without a test have one now: the limit raised and the watch started at the start, a crash of the gateway's own process, an outbox that is scraped with no file left, the lock over its kept file, half a character in a line, and the rule by which a provider's alert silences those of its models. The two alert rules it could take apart unseen fail promtool's cases, which it had no promtool to run.
- The repairs after its second look: with each one taken out in a copy, at least one test fails. All 24 bugs planted in their lines are killed by `test_log_writer.py` or `test_no_file_left.py`.

**Defaults taken**

- Default taken 2026-12-30, owner to confirm: 8 MiB of log lines wait for a reader, and 8 MiB of lines that are the only record of a row; the oldest go first. A stop gives a stuck reader 2 s.
- Default taken 2026-12-30, owner to confirm: 16,384 open files, in the start and in the compose file; 64 of them kept back.
- Default taken 2026-12-30, owner to confirm: with no file left a new call gets the 503 `gateway_overloaded` that a full gateway gives, not a code of its own.
- Default taken 2026-12-30, owner to confirm: tickets for LogLinesLost (any line in 30 minutes, or 60 s stuck), InferRouteOpenFilesHigh (80% for 15 minutes), AlertmanagerNotScraped (10 minutes), ProviderCallsSlow and ModelFailing (above); a page for InferRouteOpenFilesAlmostOut (95% for 2 minutes).

## Lane mem (2026-12-30): what changed and why

A few bytes from a tenant could become hundreds of megabytes that no limit saw. Measured on a real Postgres and a real gateway process, unless it says otherwise.

**A search counted for its 50 bytes, and brought 8.6 MB** (SEC-R6-1)

- Postgres keeps the numbers of a document's metadata as `numeric`, which knows no exponent: `1e308` comes back as 309 digits, `1e-300` as 302. So 40 KB of metadata, the limit, were 1.7 MB in every search, every reply and every load. The limit now counts a number at the digits Postgres gives it back in. A few such numbers (a p-value) take little and go in as before.
- 30 searches at once by one tenant on the default plan, whose replies nobody read, took the process from 219 to 698 MiB, all 30 answered. Two such tenants took it from 173 to 1,471 MiB, and 200 searches on a larger plan from 219 to 2,585 (both measured by the reviewer). Now 30 take it from 229 to 420 MiB with documents an earlier release let in: 7 are answered and 23 get a 429, while another tenant's search takes 0.01 to 0.03 s. 200 take it to between 565 and 701, with 14 of the large replies held.
- What is in use then is what is counted. In a test whose Postgres is a stand-in, 200 such searches held 119 MiB where 117 were counted, 130 for a moment, and the process grew by 120 MiB. With a real Postgres it grew by three to four times that. The rest is most likely freed memory that macOS's allocator had not given back; that was not looked into.
- The documents a search finds now count in the tenant's memory in flight as they are read (`app/rag/counted.py`), from the RAG cache as from Postgres, and so does the reply until its client has read it. With no room the search is a 429 or 503, billed for the embedding it made and marked so.
- A document's metadata stays the text Postgres wrote, from there to the reply. It was parsed (up to 24 times its size), cached, parsed again and walked value by value.

**Documents were read 200 rows at a time, however long**

- They are read by bytes now, 3 MiB at a time, at a start, in a search and when a tenant's are loaded back. A row longer than that comes alone. The first search of a tenant with 200 such documents took the process from 246 to 665 MiB, and now from 172 to 299; four at once from 354 to 1,876 in 8.1 s, and now from 172 to 450 in 2.0 s. A start peaked at 644 MiB, and now at 267.
- After a start fewer of these documents are in memory, 37 of 200 where it was 68, and that is right: as text each takes 1.7 MB, as parsed numbers it took 0.96. What is counted is what they take (62.7 and 62.8 MiB). A usual document takes 1.9 KiB, where it took 2.6.
- A deletion gives back exactly what was counted, also for documents of an earlier release. It asks Postgres for their number and bytes, no longer for each id: 200,000 ids were 60 MiB.

**A reply was over when the server had it, not when the client did**

- The server keeps what the client has not taken, on every route. A large reply gave its place and its bytes back at once and stayed in memory for as long as nobody read it. One over 64 KiB now goes out in pieces, and until the last has gone the call goes on and the reply counts (`app/gateway/reply.py`).
- A client that takes nothing at all for as long as a body may take to arrive (120 s, up to twice that) loses its connection. One that always takes something keeps it: at 0.1 KB a second for over an hour of a clock moved by hand, and in a Linux container at 80 KB a second with 2 s of patience. On Linux what the kernel still holds for the client is asked too; without that, this client was let go of.
- Bytes and headers are the same as before, for GET and HEAD, for replies without a body, of one piece, a byte more, 5 MB, in chunks without a length and broken off in the middle, and for event streams, which are not timed while they run. The gateway compresses nothing, so there was nothing to test there.
- A reply counts, and its client's time runs, from before its first byte. The server has a reply wait to begin while earlier ones on its connection are unread, and at first only the pieces after that were timed and counted. So 14 reports of 58 KB left unread and one of 2.9 MB behind them held that one for good: 80 such connections 222 MiB, counted as 0, and with chats 30 connections all 30 places of their tenant. The same connections are closed now after the time above and hold nothing. Refusals (401, 413, 429) that nobody reads are timed too.
- Small replies had no end while no call waited: with the time set to 0.5 s, 150 connections of one tenant kept 107 KiB each after 12 s, counted as 0 (an independent check of this lane, which reckoned 290 MiB an hour for one tenant). Every way a server closes a connection first sends what is unsent, so for such a client none ended: not the 5 s without a request, not a stop's. And the answers to a browser's preflight, which need no key, were never timed, even one that waited to begin. The connection itself keeps the time now, around every layer (`TimedReplies`), and after its last call too: with 40 s set, 150 connections that had left 15.6 MiB unsent were all gone when counted 85 s later, and one that read its replies late got all 549 KB of them. No time runs while nothing is unsent, or while a call runs that has nothing to send yet or sends an event stream.
- A large reply to a GET costs nothing to ask for again, so it is refused when it finds no room, at its start, where its size is known: a 429 when its tenant's unread replies would pass 128 MiB, a 503 when they would hold more than they leave free of the process's 320 MiB. The reply is dropped before its refusal goes out. With both limits at a tenth, six tenants that read no `/v1/usage` held 83 of 32 MiB, and from the third on another tenant's chat of 600 KB was a 503. Now they hold 27.8, and it goes through every time.
- A chat's, a search's or a tool's reply is paid for by then and always goes out. Its tenant is refused at the next call instead, a small one too, while its unread replies hold more than three times what is free. With the same limits six tenants' unread chats held 80 of 32 MiB, and hold 40 now.
- Only unread replies are compared for a GET, never bodies: one chat of 22 MiB with an emoji counts as 132 MiB, and for a while every other route was a 429 for its tenant as long as it ran.
- The operator is never refused for unread replies, its own neither: for a while its `POST /v1/admin/keys` was a 503 for them when the process was full. They count in the process's total.
- The trace of a GET refused in its reply's place said 200, without an `error.type`, where the caller got a 429. It has the refusal's status and code now.

**A neighbour waited for each of these replies**

- One tenant that asked one question again and again, 10 times a second, for documents like those, made another's chats take 556 ms where they took 62 (the reviewer's numbers). Each reply was read from the cache, parsed and written again in one go. Now no result over 256 KiB is cached or written out to find that out, and metadata is never parsed: a search of such documents takes 29 ms of the gateway's CPU, not 108, and one of usual documents 4, not 15. The chats beside it have not been measured again yet.
- So a large result is embedded and paid for each time it is asked for.

**What else a few bytes could take: every row of "What one tenant can take", and every route**

- A keyword search noted each word of the question for each document. A question of 32 KB against 110 documents that have all its words took 23.3 MiB, and 30 at once 697, counted nowhere. It takes 9.2 now, and it counts. A usual search takes the same 2.9 ms as before.
- Anybody, without a key, could send 50 MB of headers on one connection (529 MiB of memory; 2,390 for one long header), or small requests ahead of their replies: 37 MB on 20 connections were 2 million requests and 3,061 MiB. A connection is now closed past 64 KiB of address and headers, 200 headers or 16 requests ahead (`GatewayConnection` in `app/serve.py`). The same 50 MB take 2 MiB, and 85 MB of requests on 200 connections 10. A connection is closed without a 400 while an earlier request on it waits for its reply, or for the rest of it: written there, the 400 would be read as part of that reply.
- The check of a RAG upsert's metadata held the event loop for as long as it took: 0.6 to 1.2 s of CPU for a body full of numbers. The others have a turn every 0.1 s now.
- An address of 60 KB was written to the log whole (120 to 240 KB), and into its span. Both have its first 256 characters now.
- The other ratios are in OPERATIONS.md, "From few bytes to many".

**What it costs**

- A search asks Postgres for its documents in one statement, where it was one for each. A batch with a document of over 15 KB takes one more.
- A reply of up to 64 KiB costs what it did (47 µs, server and client). One of 200 KB costs 84 µs instead of 58, one of 8 MB 2.2 ms instead of 1.7.

**For operators:** connect to Postgres directly or through a pooler in session mode, never in transaction mode. The turn a tenant's upserts take is a lock of the session. OPERATIONS.md says so at the sizing now (SEC-R6-2).

**What an existing caller will notice**

- Metadata full of numbers like `1e308` is a 400 where it went in. What is stored stays, and is found as before.
- A call with a large reply keeps its place among its tenant's calls in flight until the reply has been read, and its duration in the log and the metrics is as long. A search can get a 429 `tenant_concurrency_limit`, and so can a GET with a large reply while others are unread; with the process full it is a 503 `gateway_overloaded`.

**Left**

- Two such tenants at once, and the chats of a neighbour beside such searches, have not been measured on this code: the test databases went away on 2026-12-30. The tests that need a real Postgres were last run before the last changes.
- Not counted: rows on their way from Postgres (3 MiB, or one longer row, for each of a tenant's 2 reads), unread replies of up to 128 KiB in all for each connection while none waits to go out, the vectors a lookup in the semantic cache reads (1.6 MB), the prompts of shadow calls.
- Each further call on a connection gives its client the 120 s anew. So one that reads nothing and asks for little again and again keeps its connection until 64 KiB are unsent and the next reply has to wait: at 250 bytes every two minutes, for about 9 hours.
- Replies already paid for can go past the process's 320 MiB: a call is let in by what it sends, and nobody knows its reply's size before it is there.
- Only Linux tells how much of a reply its kernel still holds. On macOS a client that takes less than some hundred KB in the time it has loses its connection though it reads.
- On Linux too a very slow one can. A client that was fast has a receive buffer of up to 6 MB, and its system asks for more only when a 16th of that is free again, up to about 400 KB. Between two such steps the gateway sees nothing taken. In 120 s that is a client at under about 3 KB a second, more where `tcp_rmem` allows larger buffers. Reasoned from how Linux does it, not measured.
- Postgres writes a space after each comma and colon of a document's metadata, which the limit of 40 KB does not count: a list of 20,000 ones counts for 40,007 bytes and comes back as 60,007. Counted, metadata that fits in Pinecone would be refused.
- A connection that never finishes its headers has no time limit, and how many connections there are is the load balancer's to limit.
- An event stream whose client reads nothing keeps its place for up to `INFERROUTE_STREAM_MAX_S`, 30 minutes.
- A server other than the shipped one (`python -m app.serve`) does not tell the gateway its connections, so there a client may take as long as it likes, and the limits on headers are the server's own.

**Tests**

- `tests/gateway/test_reply_held.py`, over a real socket and on a clock moved by hand: everything said of replies above, and that the count and the place are free again however a call ends. `tests/gateway/test_rag_held.py`: what searches hold, count and give back, by the bytes held, and how much JSON is parsed or written for one reply between two turns of a neighbour. `tests/rag/test_documents_by_bytes.py`, `tests/test_connection_bounds.py`. New cases in `test_rag_inputs.py`, `test_storage_limit_postgres.py`, `test_store.py`, `test_llm_span.py` and `test_see_failures.py`.
- Each change was taken out in a copy, 77 in all, and its tests failed. That includes parts that no test had covered: a client that takes something and then no more, the last piece of a reply, the cache's key, documents only one process has in a deletion's count, a search's connection given back when it is refused, its documents let go one by one, the words of a search counted in steps, and two faults in one read answered once.
- Planted bugs, on the lines this lane changed and without a real Postgres or Redis: 222 of 240 killed. 10 of the others are in `equivalent.json`, one changes nothing (`rag_service.py`, which is no target of `ci/mutate.py`), and 7 in `store.py` need the tests with a real Postgres, which have not been run on them yet. `reply.py` and `counted.py` are new targets. On the lines changed after an independent check of this lane, 77 of 79 killed, and the other two are in `equivalent.json`. On those changed after a second check, 53 of 54 killed; the last changed nothing, and its line is gone.

**Defaults taken**

- Default taken 2026-12-30, owner to confirm: a client that takes nothing of its replies for `INFERROUTE_BODY_READ_TIMEOUT_S` (120 s, let go of between that and twice that) loses its connection; no setting of its own. Small replies are timed too, and so is what is left of an event stream once it is over; one that runs is not. Why: without an end, its place, or its memory, is gone for good.
- Default taken 2026-12-30, owner to confirm: 64 KiB of address and headers, 200 headers and 16 requests ahead for each connection, no settings.
- Default taken 2026-12-30, owner to confirm: a large reply to a GET is refused when its tenant's unread replies would pass 128 MiB with it, or hold more than they leave free of the process's limit. Bodies may take three times what is free: they cannot be had again for nothing.
- Default taken 2026-12-30, owner to confirm: metadata's 40 KB count each number written out in full.
- Default taken 2026-12-30, owner to confirm: search results over 256 KiB are not cached. The entries of the release before are not read, so each question misses once after the deploy.
- Default taken 2026-12-30, owner to confirm: paths are cut at 256 characters in the log and in spans.
