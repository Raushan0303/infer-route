# Operating InferRoute

How to run the gateway in production, and what to do when something breaks. README.md is the
reference for the API and every setting; CHANGES-agents-gateway.md says why each behaviour is the
way it is. Where this document gives a number that is a default someone chose (a threshold, a
size, a retention), it says so: those are to be confirmed by the owner and tuned on real traffic.

- [What runs](#what-runs)
- [Deploy and sizing](#deploy-and-sizing)
- [Health: live and ready](#health-live-and-ready)
- [Upgrade and rollback](#upgrade-and-rollback)
- [Backups and restore](#backups-and-restore)
- [Failure modes](#failure-modes)
- [What one tenant can take](#what-one-tenant-can-take)
- [Alerts](#alerts)
- [Rotating keys, tokens and secrets](#rotating-keys-tokens-and-secrets)

## What runs

| Part | What it holds | If it is lost |
|---|---|---|
| The gateway (`python -m app.serve`, the image's command) | Nothing that must survive, except the usage outbox file | Start another; the outbox volume must survive (below) |
| Postgres | `usage_log` (the bill of record), keys and plans (`api_keys`, `tenant_limits`, `provisioning_tokens`, `audit_log`, `deleted_tenants`), routing configs, RAG documents, feedback, and what each tenant holds of these two (`tenant_storage`) | Restore from backup. This is the one store that must be backed up |
| The ledger Redis (`INFERROUTE_LEDGER_REDIS_URL`) | USD budgets, token quotas, rate buckets | Budgets and token quotas are rebuilt from `usage_log` on first use; rate buckets start again full |
| The cache Redis (`INFERROUTE_REDIS_URL`) | Exact, semantic and RAG cache, document versions, classifier cache, routing-config cache | Nothing: caches refill |
| The outbox volume (`/var/lib/inferroute` in the image) | Usage rows Postgres could not take yet | The rows on it are lost: billed calls with no usage row |
| Prometheus, Alertmanager, Grafana | Metrics history, alert state | History only; the gateway does not depend on them |

## Deploy and sizing

**The image.** Build from the `Dockerfile` and deploy it by tag or digest, never `:latest`. It runs
one uvicorn process as user 10001 and binds `0.0.0.0:8070`. Scale by running more containers, not
more workers: metrics, breakers and caches are per process, and `WEB_CONCURRENCY` other than 1 is
refused at start.

**Build and prove it.** `make smoke-image` (`ops/smoke_image.sh`, and CI's `image` job) builds the
image with its commit in it, starts it with Redis, Postgres and a fake provider, waits for ready, makes
one call, and stops it with SIGTERM while another is in flight; that call must be answered and both
must be in `usage_log`. Build a release the same way: `docker build --build-arg BUILD_COMMIT="$(git
rev-parse HEAD)"`. The commit is then on `inferroute_build_info`, on every trace (`service.version`),
and in `/v1/health` for the admin token. During a roll-out, split any rate by build:
`sum by (commit) (rate(inferroute_http_responses_total[5m]) * on (instance) group_left (commit) inferroute_build_info)`.

**One host.** `ops/deploy/compose.yml` is a whole deployment on one machine: the gateway, two Redis
servers, Postgres, the nightly backup, Prometheus, Alertmanager and Grafana with the dashboard (on
`127.0.0.1:3000`: use an SSH tunnel). Its header says which settings it
takes. `make smoke-image` starts the gateway of it and its stores; `make smoke-deploy` (`ops/smoke_deploy.py`,
nightly in CI, about 12 minutes) starts all of it beside a fake provider and an alert receiver, on ports of its own,
and checks that its three targets are scraped, each rule evaluates, the backup holds `usage_log` and its time reaches
Prometheus, the dashboard's panels have data, and InferRouteDown arrives and is resolved. It says nothing of your
own receiver: send yourself one alert after filling it in. One host is one point of failure, and a deploy there has a
gap of a drain and a start; two or more instances run the same image under an orchestrator, each with
an outbox volume of its own. The volumes there share the host's disk, and its rules watch that disk and
the host's memory ([OutboxDiskLow](#outboxdisklow), [InferRouteMemoryHigh](#inferroutememoryhigh)).
Elsewhere, watch the stores' disks where the stores are: nothing here can see them.

**Settings.** Pass them in the environment (README, "Configuration", lists every one). Keys mode
(the default) needs at least `INFERROUTE_TENANT_ID_SECRET` (random, at least 32 characters, set once, never
changed: see [rotation](#the-tenant-secret-never-rotate-it)), `INFERROUTE_ADMIN_TOKEN` (at least 32
characters), `INFERROUTE_KEY_STORE=postgres`, `INFERROUTE_POSTGRES_DSN`, `INFERROUTE_REDIS_URL`,
`INFERROUTE_LEDGER_REDIS_URL`, `INFERROUTE_METRICS_TOKEN` and the provider keys. Keep them in the
platform's secret store.

**Behind a load balancer**, set `INFERROUTE_TRUSTED_PROXIES` to its addresses or networks
(`10.0.0.0/8`), so that `X-Forwarded-For` names the caller. Without it every caller has the load
balancer's address, and shares one limit on failed authentications: bad tokens from anyone then hold
the admin token back too. The log warns once for each address that sends forwarded headers and is
not listed. `*` trusts anyone who can connect, who can then pose as any address.

**Volumes.** Mount a persistent volume at `/var/lib/inferroute`: the usage outbox lives there. A
container whose outbox is on its own writable layer loses every row in it when it is replaced.

**User 10001 must own the volume.** The image runs as user and group 10001, and in keys mode it does not start on an
outbox it cannot write: with one, a kill loses the calls it had at a provider, an outage of Postgres loses every call,
and no metric says so before. The log line names the folder and the user. A new named volume of Docker takes the
owner from the image, so `ops/deploy/compose.yml` needs nothing. The others belong to root until you say otherwise:

- a bind mount: `chown -R 10001:10001 <folder>` on the host;
- Kubernetes: `securityContext: {runAsUser: 10001, runAsGroup: 10001, fsGroup: 10001}` in the pod's spec, which gives the
  group the volume at each mount. A few kinds of volume ignore `fsGroup` (`hostPath`, NFS): there, `chown` it once;
- another user (`docker run --user`, OpenShift): it must own the volume in the same way.

The start writes, syncs and removes one small file there, opens the outbox as a row's append does, and lists the folder. A
full disk does not stop it: the rows go to Postgres meanwhile, and [OutboxDiskLow](#outboxdisklow) pages. Nor does a file
that an earlier process left and this one cannot read (a `chown` without `-R`, a bad block): new rows go past it, the log
names it, and [OutboxNotWritable](#outboxnotwritable) pages, as for a volume that turns unwritable later. Open mode, for
development, starts with a warning.

**Startup refuses**, and exits, when: keys mode has the development tenant secret, or one under 32
characters ([if yours is](#the-tenant-secret-never-rotate-it)), or cannot write its usage outbox; the admin token
(or the read-only admin token) is under 32 characters, or the read-only token is set without the
admin token or equals it; open mode binds anything but loopback, or allows CORS from `*`; keys
mode's ledger Redis does not answer `CONFIG GET`, or does not have `appendonly yes` and
`maxmemory-policy noeviction` (set `INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK=true` only for a
managed Redis that hides CONFIG and is set so); `INFERROUTE_USAGE_RETENTION_DAYS` is between 1 and
61. The log line names the setting.

**Stop grace period.** On SIGTERM the gateway drains for `INFERROUTE_SHUTDOWN_DRAIN_S` (5 s), then
gives requests in flight `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S` (30 s), then ends those still running
(up to 5 s for their replies and usage rows), then gives streams whose clients
left `INFERROUTE_FINISHING_STREAMS_GRACE_S` (10 s), then closes its stores. That is up to 50 s before the
last step, so give the container more: `terminationGracePeriodSeconds: 75` (Kubernetes, whose own default is 30),
`stop_grace_period: 75s` (compose), `docker run --stop-timeout 75` (default taken 2026-12-26, owner
to confirm). Raise it with any of the three. Docker's default of 10 s
ends the drain with SIGKILL: the callers of the requests in flight get no answer, and each call a
provider already had is billed at its bound instead of its true cost (Failure modes, SIGKILL).
So it is when several stores hang at the end, each for its 10 s (`INFERROUTE_SHUTDOWN_STEP_TIMEOUT_S`): the rows are
on the outbox volume by then, and the next start writes them.

**A deploy ends long calls.** With the settings above, a call or a stream that needs more than about 35 s from
the SIGTERM is ended, although a call may run 300 s (`INFERROUTE_REQUEST_DEADLINE_S`) and a stream 1800 s
(`INFERROUTE_STREAM_MAX_S`). What its caller gets:

| The call | The reply | May it be sent again? |
|---|---|---|
| A provider had it | 504 `gateway_stopped_maybe_billed`, billed `maybe`; charged at its bound, with a usage row. A stream gets the same in its error event | Not by itself (`x-should-retry: false`, which the OpenAI SDK obeys): it may be paid for twice |
| No provider had it yet, or its body was still arriving | 503 `gateway_stopping`, billed `no`, `Retry-After: 1` | Yes. The SDKs do it by themselves |
| A tool had it | 504 `tool_may_have_run` | Not by itself: the tool may run twice |
| It waited for a store of the gateway | 504 `gateway_stopped`: part of it may have been done | Not by itself |
| New, in the first 5 s (the drain) | Served, with the time that is left | |
| New, after that | The connection is refused: the port is closed | Yes. The SDKs do it by themselves; a load balancer sends it to another instance |

To let every plain call finish, set `INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S=300` and give the container 345 s
(5 + 300 + 5 + 10, and 25 for the last steps): `stop_grace_period: 345s` in `ops/deploy/compose.yml`, or
`terminationGracePeriodSeconds: 345`. A stop takes that long only while such a call runs. On one host nothing serves
new calls meanwhile, so there it trades a few ended calls for a longer gap; with two or more instances behind a
load balancer it costs nothing but a slower deploy. The log counts what a stop ended ("Ended 3 calls ..."); no
metric does, since nobody scrapes a process whose port is closed.

The last lines of the log leave before the process does. When nobody reads its stdout, the stop goes on all the same and
every call in flight gets its reply; the process then waits 2 s for a reader, once, and goes without those lines
([LogLinesLost](#loglineslost)): the 25 s for the last steps have room for that.

A second SIGTERM changes nothing. A SIGINT (Ctrl-C) after either signal ends the calls at once; the last lines of the log
still leave first. A call that ignores its end cannot hold the process: it leaves 10 s after the last step, whatever still
runs.

**Before you delete an outbox volume**, run a gateway on it once more, with Postgres up, until
`inferroute_usage_outbox_pending_bytes` is 0. What a killed process left on it (calls it had not billed, rows
Postgres had not taken) is written only by a gateway that starts on that volume. The same goes for a
Kubernetes StatefulSet scaled down: its volume keeps the rows, and nobody writes them.

**Probes** (Kubernetes; other platforms have the same two):

```yaml
startupProbe:            # the two others wait until this one has passed
  httpGet: {path: /v1/health/live, port: 8070}
  periodSeconds: 5
  timeoutSeconds: 3
  failureThreshold: 60   # 5 minutes
livenessProbe:
  httpGet: {path: /v1/health/live, port: 8070}
  periodSeconds: 10
  timeoutSeconds: 3
  failureThreshold: 3
readinessProbe:
  httpGet: {path: /v1/health/ready, port: 8070}
  periodSeconds: 5
  timeoutSeconds: 3      # more than INFERROUTE_READY_CHECK_TIMEOUT_S (2 s)
  failureThreshold: 2
```

Do not leave the startupProbe out. A start took 9 s on a calm laptop and 42 to 81 s on an overloaded one, and the
liveness probe alone gives a new process 30 s: on a busy node it would kill each one before it is up.

**Sizing.** Default taken 2026-12-28, owner to confirm: start each instance at 1 vCPU and 1.5 GiB (it was 1 GiB),
and run at least two behind the load balancer, so a deploy or a lost node never takes the gateway
down. An instance is one process on one CPU, and three things bound it. Which comes first depends on how
long your providers take to answer, and on how much of it is streamed:

- **CPU**, when replies take a few seconds. One process kept up with 200 calls a second of 1 s replies (every call
  answered, p95 of the added wait 14 ms), and no longer with 250 (262 to 294 ms, against a limit of 100). There is no
  room to spare in the 200: beside other work on the same laptop it was 132 to 649 ms at 200 a second, and 10 to 70 ms
  at 150, for the measured version and for later ones alike. So take 150 as what it holds. With 3 s
  replies, 67 calls a second had 200 calls in flight and an added wait of 19 ms at p95. Measured on an Apple M4 Pro
  with limits, budget and exact cache on (`make figures`, `benchmarks/results/gateway_figures.json`); plan for half of
  what you measure on your own machines. A call cost 2.5 ms of CPU at 200 a second and 11 ms at 17 a second, most
  likely because the laptop runs a mostly idle processor slowly: measure near the load you plan for, not at a trickle.
  Long prompts cost more. Add instances when
  `process_cpu_seconds_total` rises by more than 0.5 a second ([InferRouteCpuHigh](#inferroutecpuhigh) says so): at
  0.55 all was well above, and at 0.8 it was past the limit. Then the event loop falls behind and every call on the instance
  waits, which `inferroute_event_loop_delay_seconds` measures and [InferRouteLateLoop](#inferroutelateloop) pages for.
- **CPU again, for streams.** Every chunk is read, checked and written, so a stream costs CPU for as long as it
  lasts: live streams x chunks a second each x the CPU of a chunk. With 50 chunks a second each, one process kept
  up with 360 live streams on the OpenAI path, at 0.6 of a CPU, and with 200 on Claude's, at 0.5 (every reply whole; the
  first chunk, and the delay of a later one, under 100 ms at p95). The 360 are all that one provider may hold while
  another can serve: 400 were sent. With 300 on Claude's path, at 0.7 of a CPU, every reply was whole too, but the first
  chunk took 103 and 142 ms at p95 in two runs. A chunk cost 126 and 123 microseconds with 50 streams, 48 and 68 with
  300 (the steps in the result file have it for more). On a process that is behind, chunks that wait for one another leave together, so the caller
  gets the same text later and in larger pieces.
  Read your own rate from `process_cpu_seconds_total`, and keep to the same 0.5 a second.
  **A long reply from Claude costs CPU without streaming too**, since the gateway always streams from Claude: a reply
  of 2,000 chunks took 214 ms of CPU whole and 206 ms streamed; on the OpenAI path 14 ms and 250 ms.
- **Calls in flight**, when replies take longer than about 3 s and few of them are streamed (or, from Claude, long):
  `INFERROUTE_GATEWAY_MAX_IN_FLIGHT` (512 at once, then 503 `gateway_overloaded`). In flight = calls a second x
  seconds a reply takes, so 30 s replies fill it at 17 calls a second. One provider gets at most 360 of them while another
  can serve (`INFERROUTE_PROVIDER_IN_FLIGHT_SHARE`): with 400 sent to it at once, 144 of 1,333 calls got a 503. If nearly all your calls go to one, plan with 12 a second, or give
  it a number of its own in `INFERROUTE_UPSTREAM_MAX_CONNECTIONS`. Add instances when
  `inferroute_gateway_calls_in_flight` stays near it or `inferroute_gateway_overloaded_total` rises. Raising it
  costs memory and open files, and helps only while there is CPU to spare. For streams the CPU above usually ends
  first: do not plan for 512 of them on one instance.
- **Large request bodies**, below.

One tenant cannot take all of the 512. Its limit is one call per 20 requests a minute of its plan, up to
`INFERROUTE_TENANT_IN_FLIGHT_SHARE` (half) of them, and the last sixteenth (32; none under
a ceiling of 16) is kept for tenants with at most one call in flight. A plan with a higher `max_in_flight` of
its own gets it: the admin API's reply and the log warn, with the places left for everyone else. Give such a tenant instances of its own, or raise the ceiling.

Of the 1.5 GiB, the process takes about 200 MiB, and the bodies, embedding vectors, MCP tool results, documents that a
search found and replies not read yet up to
`INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT` (320 MiB in memory, which is about five prompts or three images of 28 MiB at
once); past it, large bodies get the same 503, counted under `cause="body_bytes"`. Small bodies take at most 128 MiB,
all tenants' RAG documents at most 128 MiB (`INFERROUTE_RAG_MEMORY_MAX_BYTES`), and the call being written to its
provider about 250 MiB for a moment. All of it at once is about 1 GiB: a sum, not a measurement (16 tenants with
1,300 documents each were measured at 262 MiB for the whole process, 173 at start). The rest is room, so
[InferRouteMemoryHigh](#inferroutememoryhigh), at 80% of the limit (1.2 GiB), fires for what this sum does not hold,
and before the limit is reached.
The sum holds with MCP tools on: a tool's result counts in the bodies in flight at what it takes in memory (4 MiB of
plain text for 16 MiB, with an emoji in it for 64), and past the limit it is dropped (429 or 503 `tool_may_have_run`).
Measured with nothing else running, twelve tenants with ten calls each at once and results of 4 MiB: the process went
from 200 MiB to 0.7 GiB, and to 1.0 GiB with an emoji in each text, and stayed there. At most 280 MiB of that was in
use; the rest was freed memory that the allocator (macOS's; Linux's was not measured) had not given back. One result
holds the event loop for up to 0.1 s of CPU. Lower `INFERROUTE_MCP_MAX_RESULT_BYTES` (4 MiB) when your tools answer with less.
It holds for RAG searches too. A tenant had 5 documents of 1.7 MB, sent 200 searches at once and read no reply: 14 were
answered and 186 refused (429), and 119 MiB were in use where 117 were counted, 130 for a moment. The process grew by 120 MiB in that
test, whose Postgres was a stand-in; with a real one it grew by 350 to 490, most likely freed memory not given back as above.
A reply counts at its size until its client has read it, whatever the route, and from before it begins: it may have to
wait for earlier replies on its connection to be read. One of up to 64 KiB does not count.
A large reply to a GET, as of `/v1/usage`, can be asked for again. So it is refused when the tenant's unread replies
would pass 128 MiB with it (429), or would hold more than they leave free of the 320 MiB (503). With both limits at a
tenth, six tenants that read nothing held 27.8 of 32 MiB, and another's chat of 600 KB went through each time. A
model's or a tool's reply is paid for by then and always goes out, so unread ones can go past the 320 MiB: a tenant's up
to its 128 MiB and what its calls in flight bring at once. While they hold more than three times what is free, that
tenant's next calls get the 503, small ones too.
With more memory, raise the settings by as much. One event loop serves every tenant of an
instance: the largest legal request holds it for up to about 0.3 s of CPU (a 28 MiB text with an
emoji; CHANGES-agents-gateway.md, SEC-R1), so a tenant that sends such
requests one after the other slows the others' calls on that instance. The metadata of a RAG upsert full of numbers takes
0.6 to 1.2 s of CPU to check, with a turn for the others every 0.1 s. Size the stores from the instance count:

| Store | Per instance | So the server needs |
|---|---|---|
| Postgres | a pool of up to `INFERROUTE_POSTGRES_POOL_MAX_SIZE` (10) connections | `max_connections` at least that x instances, plus about 20 for backups, the admin CLI and migrations. Connect directly, or through a pooler in session mode (PgBouncer's `pool_mode = session`), not in transaction mode: a tenant's RAG upserts take turns by a lock that belongs to the Postgres session (`pg_advisory_lock`), over two transactions. A pooler that gives each transaction another session would leave the lock behind in one, and that tenant's upserts would wait for it, or run side by side (not tried) |
| The ledger Redis | up to `INFERROUTE_REDIS_MAX_CONNECTIONS` (100) | `maxclients` above 100 x instances; AOF on, `noeviction` |
| The cache Redis | up to 100 (cache) + 100 (classifier) | `maxclients` above 200 x instances; an eviction policy is fine here |
| Disk for Postgres | nothing: it goes by tenants | 1 GiB for each tenant that fills its RAG store, and up to that again until autovacuum has been there; 0.8 KB for each usage row ([Room on the Postgres disk](#room-on-the-postgres-disk)) |
| Disk for the outbox | about 1 KB per usage row while Postgres is away | a few GB covers a long outage; `inferroute_usage_outbox_pending_bytes` shows it |

Each provider may hold as many connections as `INFERROUTE_GATEWAY_MAX_IN_FLIGHT`, or its own number in
`INFERROUTE_UPSTREAM_MAX_CONNECTIONS` (`anthropic=800,vllm=64`). Each vLLM replica has a pool of that size of its own:
`vllm=64` with 4 replicas is up to 256.

**Open files.** Every connection is one: a call in flight has two, its caller's and its provider's, and a caller's idle
connection has one for as long as it stays open. With the default settings a process needs up to 1,498: 2 x 512 calls,
3 x 100 connections to Redis, 10 to Postgres, 100 for everything else, and 64 it keeps back for the moment it runs out.
At the start it raises its own soft limit to 16,384, or to what the settings need when that is more, as far as the hard
limit lets it. When the hard limit is under what they need, the log warns and says how much that is and which settings it
comes from. So the hard limit is yours to set: `ops/deploy/compose.yml` gives 16,384 (`ulimits`); elsewhere `docker run
--ulimit nofile=16384`, or `LimitNOFILE=16384` in a systemd unit. On Kubernetes it is the node's container runtime that
sets it. More than the calls need is room for idle connections, which cost about 5 KB of memory each: 16,384 files are
80 MB at the most. [InferRouteOpenFilesHigh](#inferrouteopenfileshigh) says what happens at the limit.

Strict JSON schemas are checked in up to 2 small child processes, started at first use and killed when a
check passes `INFERROUTE_STRICT_SCHEMA_CHECK_LIMIT_S` (2 s): a log line says so. Each tenant has one check
running at a time, and those whose last check was killed wait behind everyone else and share one of the two
processes, until a check of their own ends in time. So a tenant can slow the others once, not again and again. A call that waited
5 s before it was sent gets a 503 `schema_check_unavailable`: with many calls waiting, that is nearly always a
tenant whose schemas are slow.

## Health: live and ready

| Path | 200 means | 503 means | Use it for |
|---|---|---|---|
| `/v1/health/live` | the process answers | shutdown has begun | the image's `HEALTHCHECK`, a liveness probe |
| `/v1/health/ready` | live, and every dependency answered its check, or only Postgres did not and the instance can do without it for now (below) | `not_ready` (a check failed), `starting`, or `shutting_down` | a readiness probe, a load balancer's health check |
| `/v1/health` | as ready (kept for existing callers) | as ready | the operator's view: with the admin token it also lists each check, the providers, breakers, MCP replicas and the migration state |

Liveness asks no dependency on purpose: when Redis goes away every instance fails readiness at
once, and an orchestrator that restarts unhealthy containers would restart all of them, cutting
off the requests they were serving.

Readiness runs these checks at once, each cut off after `INFERROUTE_READY_CHECK_TIMEOUT_S` (2 s):

| Check | When | What it does | Down means |
|---|---|---|---|
| `postgres` | always | `SELECT 1` on a pooled connection; when none frees within half the timeout (the pool is busy), on a connection of the check's own | usage rows spool to the local outbox; `/v1/usage` and the admin API fail |
| `redis` | when a budget, quota or rate limit is on | `PING` to the ledger Redis | with the default settings, every tenant's model calls get 503 `limits_unavailable`: the token quota cannot be checked, and it refuses unless told to count locally (Failure modes, the ledger Redis) |
| `key_store` | keys mode | the Postgres store: a lookup in `api_keys`, asked as the `postgres` check is (a missing table is down); the JSON store: a lookup in its file | keys the instance knows keep working for `INFERROUTE_KEY_CACHE_STALE_S` (10 minutes); every other keyed request gets 503 `key_registry_unavailable` |
| `usage_rows` | always | no question to Postgres: is the oldest row in the outbox 30 s old, or was a row lost in the last minute, while the outbox's disk has less than `INFERROUTE_USAGE_OUTBOX_MIN_FREE_BYTES` free or cannot be written? | billing rows are being lost, or will be: Postgres does not take them, though it may answer `SELECT 1` (its own disk is full), and they have nowhere to wait |
| `schema` | always | reads `schema_migrations`, asked as the `postgres` check is | this build needs a migration Postgres lacks: it is still being applied, it failed, or migrations are off here (run `python -m app.migrate`) |

A verdict is reused for 1 s, and callers that arrive while one is being worked out wait for it, so
a flood of anonymous ready checks costs each dependency at most one probe a second. Each check sets
`inferroute_dependency_up{dependency}` (1 or 0), and the gateway runs them itself every 15 s, so the
gauge and its alert work where no load balancer asks (`ops/deploy/compose.yml` has none). A down check
is logged once when it goes down and once when it comes back. A health check or a scrape that is
answered well writes no access line (it is there at `DEBUG`) and no span; one that fails has its line. Anyone sees the status; the admin token (or open mode's local callers)
also sees `checks`, each `ok` or `down: <error type>`.

A busy pool is not a Postgres that is down. Slow queries on a healthy server (the nightly
reconcile, RAG searches, `GET /v1/usage` over a long range) can together hold every pooled connection for
seconds (`GET /v1/usage` alone cannot: one read a caller at a time, a fifth of the pool for all of
them, and 10 s a read); a check that queued behind them would time out and take every instance under the same
load out of the load balancer at once, a wider outage than the slow queries cause. So a busy pool
is asked about on a connection of the check's own, opened and closed for it (one more
connection per Postgres check, for the second at most, while the pool is full). And a pool that is not open is
opened outside the check's timeout: an unready instance gets no request that would open it, and a
connect cut off part way starts the 30 s reconnect backoff, so a connect slower than 2 s (a
recovering primary, TLS across regions) would otherwise never finish.

To add a check, add one `ReadyCheck` line to `standard_checks()` in `app/gateway/readiness.py`.

**Without Postgres an instance stays ready** (default taken 2026-12-26, owner to confirm), since it
can serve the keys it knows and keep their usage rows in its outbox. That holds while all of these
do: Postgres has answered since the instance started; with the Postgres key store, less than
`INFERROUTE_KEY_CACHE_STALE_S` less `INFERROUTE_KEY_CACHE_TTL_S` (570 s) has passed since it last did;
and the outbox's disk has `INFERROUTE_USAGE_OUTBOX_MIN_FREE_BYTES` (256 MiB) free and can be written. The operator's view
still shows the check as down, and `inferroute_dependency_up` is 0. The `usage_rows` check is never waived: a disk that
is low while no row waits leaves the instance ready, and rows that wait with no room for the next one do not.
Refusing calls then is the point (default taken 2026-12-28, owner to confirm): each call served would be one nobody is
billed for. It helps only where a load balancer asks: with `ops/deploy/compose.yml` nothing reads readiness, so calls go
on, and what you get is the page.

What readiness cannot tell you: Postgres and Redis are shared, so when Redis is down (or Postgres,
for longer than above), every instance is unready together, and the load balancer has nowhere to send traffic. That is the
intended trade (a client gets a fast refusal from the load balancer instead of a request that
writes its usage row to one instance's disk). Dropping the `redis` check alone would serve nobody
through a Redis outage: every tenant has a token quota, and the quota refuses while Redis is away.
To keep serving tenants with no USD cap, drop the `redis` check (one line) **and** set
`INFERROUTE_QUOTA_ON_STORE_OUTAGE=local` (or `quota_on_outage: "local"` on the plans that may), so
each process counts the quota itself; [LedgerRedisBreakerOpen](#ledgerredisbreakeropen) still pages.
A tenant with a USD cap is refused either way. Provider outages never make an instance
unready: failover and the breakers handle them, and every instance shares the same providers.

**The providers' own health check** asks each for its models list every
`INFERROUTE_HEALTH_CHECK_INTERVAL_S`, since a real call would be paid for. The list can fail while
calls work, so what a provider that fails it 3 times loses depends on how. One whose list answers with
an error is asked only when no healthy one can take the call, with 4 calls at a time until one
succeeds; its breaker, which counts real calls, refuses it if they fail or time out too. One that does
not answer at all gets no call: each would wait out the read timeout and hold a place in the gateway.
When no other can take a call, its caller gets a 503 at once. Either stays in while calls to its default model succeed (one since the check before). A 429 there is a provider that is up; what its limit costs shows as
[ProviderRateLimiting](#providerratelimiting).

## Upgrade and rollback

Schema changes are numbered migrations (`MIGRATIONS` in `app/core/database.py`), each recorded in
`schema_migrations`. A start applies the ones Postgres lacks; with
`INFERROUTE_MIGRATE_ON_START=false` it refuses to start on a schema that is behind, and
`python -m app.migrate` applies them as a job before the roll-out (`--check` only looks). Every
change is additive (`CREATE TABLE IF NOT EXISTS`, `ADD
COLUMN IF NOT EXISTS` with a constant default, indexes built `CONCURRENTLY` in the background), so
the release before an upgrade still runs on the upgraded schema. That is what makes a rolling
upgrade and a rollback by image possible.

**Upgrade**

1. Read the release's section in CHANGES-agents-gateway.md: settings to add, behaviour a caller
   will notice, and anything marked "stop the old instances first".
2. Take a backup and check it restores (the nightly one, if it ran within the hour; else run
   `ops/backup/pg_backup.sh` now).
3. Add any new settings to the environment. A misspelt or retired `INFERROUTE_` name is caught at the
   start: an unknown one stops it (`INFERROUTE_UNKNOWN_SETTINGS=warn` only logs it).
   Coming from an image that kept its keys in `/var/lib/inferroute/keys.json` (720cead and before),
   run these with the new image and its settings before it serves, or every key is refused:
   `python -m app.migrate`, then
   `python -m app.admin keys import-json /var/lib/inferroute/keys.json`.
4. Roll the new image out one instance at a time (Kubernetes `maxUnavailable: 0`, `maxSurge: 1`).
   Each new instance migrates as it starts; a migration step that fails is logged ("Postgres
   migration step ... failed") and retried in the background, and `/v1/health` with the admin
   token shows `db.migration`.
5. Watch the dashboard and the alerts for 15 minutes: error ratio, `inferroute_dependency_up`, the
   outbox, `inferroute_http_responses_total` by cause.

Exception: the first upgrade from a release that keyed `rag_documents` by `id` alone (before
package 2) must replace every instance together, or stop the old ones first: once a new instance
moves the key, an old one's RAG writes reach its memory only (`app/core/database.py` explains).

**Rollback**

1. First take the settings that you added for the release out of the environment, or set
   `INFERROUTE_UNKNOWN_SETTINGS=warn` there: the previous image does not know them, and does not start ("these
   environment variables name no setting"). Then roll that image back out the same way. It runs on the newer schema
   (above). Do it while Postgres answers: an instance writes the rows that wait in its outbox as it stops. An
   earlier build does not read a newer line format's file (`.v3`), so rows and `.attempts.` files
   still there afterwards are kept, but wait until a build that reads them runs again.
2. If a release wrote data the old one misreads (CHANGES would say so), restore the pre-upgrade
   backup instead, into a new database (see Restore below), and keep the one it replaces. The
   usage rows written since the backup are only in the one it replaces: before any gateway points
   at the restored database, carry them over with

   ```bash
   CARRY_FROM_DSN=<the database being replaced> CARRY_TO_DSN=<the restored database> \
     python ops/backup/carry_usage_rows.py --since <when the backup was taken, less a day>
   ```

   It first sets the id sequence to the largest id, if the sequence stands behind it, then inserts
   each row without its `id` and skips a `row_id` the restored database already holds (so reading
   from before the backup is safe; the day covers rows an outbox kept, which carry the time their
   call was made). Never copy
   the rows with `COPY (SELECT * ...)`: that carries their ids while the restored sequence stays
   where the backup left it, and the gateway's next inserts collide with them on the primary key
   and are dropped as rows Postgres refuses (UsageRowsDropped), one billing row lost for each row
   carried. If that was done already, running the carry afterwards still sets the sequence
   right. The restore drill runs this step and then inserts a row.

   Then roll the gateways onto the restored database (Restore, step 3). The instances not yet
   moved go on writing usage rows to the database being replaced, and the first carry has not
   seen them: once every gateway points at the restored database, **run the same command again**
   (same `--since`). It brings those rows over and skips every row already carried, and it is
   safe with gateways writing meanwhile: it leaves an id sequence that is not behind alone (the
   usual case), and moves one that is behind with `usage_log` locked against inserts for the
   milliseconds that takes, so no id is handed out twice. If it cannot get that lock within 5 s it
   fails with nothing carried: run it again. Check that its `inserted` count is what the replaced
   database gained since the first run, and that the replaced database's newest `created_at` is
   older than the switch. If the gateways can be stopped for the switch instead, stop them,
   carry once, then start them on the restored database.
3. Never roll back by dropping columns or tables: the old release does not need them gone.

## Backups and restore

Default taken 2026-12-26, owner to confirm: a nightly `pg_dump` kept 30 days, plus WAL archiving
(point-in-time recovery) wherever the Postgres host offers it; `usage_log` rows kept 400 days.

**Nightly dump.** `BACKUP_DSN=<database> BACKUP_DIR=<folder> ops/backup/pg_backup.sh` writes
`inferroute-<UTC time>.dump` (custom format) to `BACKUP_DIR`, renames it into place only once `pg_restore` has read all of it (every table's data, into `/dev/null`; `--list` reads only the table of contents and passes a dump cut off in its data), and then removes dumps
older than `BACKUP_KEEP_DAYS` (30). A run that is killed leaves `.inferroute-<UTC time>.dump.partial`, up to a whole dump's size; the next run a day later removes it. `ops/deploy/compose.yml` runs it every night
(`ops/backup/nightly.sh`, at `BACKUP_HOUR_UTC`, 2, and at once when it starts and the last such hour
has no backup). A dump without `usage_log` is refused as a failure, so the first try of a new deployment, made before
the gateway has its tables, may fail; the next, 15 minutes later, does not;
elsewhere run it from cron or a Kubernetes CronJob, with `BACKUP_METRICS_FILE` in the folder
node_exporter's textfile collector reads, or [BackupStale](#backupstale) fires ([BackupShrunk](#backupshrunk) reads it too). Run it as a role that
can read every table, with the password in `PGPASSWORD` or `~/.pgpass`, never in the DSN (`PG_BIN` names
the folder of pg_dump and pg_restore when they are not on PATH). Ship `BACKUP_DIR`
off the database host (object storage with its own 30-day lifecycle rule): a dump on the same disk
dies with it. pg_dump must be at least the server's major version.

**Point-in-time recovery.** A managed Postgres (RDS, Cloud SQL, Neon, Supabase) offers it: turn it
on with at least 7 days of WAL. Self-hosted, use `archive_mode = on` with pgBackRest or WAL-G. The
nightly dump is then the second, independent copy.

**What else to keep.** The outbox volume needs no backup (its rows are written to Postgres once it
is back), but it must survive a container being replaced. The ledger Redis needs none either:
budgets are rebuilt from `usage_log` (keep AOF on so a restart does not need the rebuild). The
JSON key store is for development; production keeps keys in Postgres, so the dump has them.

**Retention.** Package 17's background task deletes `usage_log` rows older than
`INFERROUTE_USAGE_RETENTION_DAYS` (400), every hour, 10,000 rows per statement. 0 keeps every row;
anything from 1 to 61 is refused, since budgets are rebuilt from this month's rows and a closed
month is billed from its own. A dump keeps what the table held that night, so a row stays in the
backups for up to 30 days after it leaves the table.

**Restore**

1. Create an empty database (and the `vector` extension's package on the server, for RAG).
2. `pg_restore --no-owner --exit-on-error --dbname <new database> inferroute-<time>.dump`
   (a point-in-time restore is the host's own procedure instead).
3. Point `INFERROUTE_POSTGRES_DSN` at it and roll the gateways. Each migrates on start, as on any
   start; nothing is left half-built.
4. Check `/v1/usage` for a tenant you know, and that a known key authenticates.
5. Usage rows written between the backup and the loss are gone from Postgres. Rows still in an
   outbox (an instance that could not write them) go in by themselves.

**The restore drill.** `DRILL_SERVER_DSN=<a throwaway or staging server> python
ops/backup/restore_drill.py` proves steps 1 to 4 end to end: it builds a database as the gateway does, fills it
through the gateway's own code (tenants, plans, keys, usage rows, a RAG document), dumps it,
writes more usage rows to the source (the rows a rollback must carry), restores the dump into a
second database, and checks that every table has its rows, that each tenant's usage totals (the
`/v1/usage` query) match to the last token and 10^-10 dollar, that the rollback's carry (Upgrade
and rollback, step 2) brings the later rows over once each, that the migration runs on the copy,
that a key issued before the backup still authenticates, and that a new usage row goes in after
the restored and carried ones (the id sequence stands past them). It drops both
databases at the end. Run it after any change to the schema, and once a quarter. Measured
2026-12-26 on the test server (Postgres 16.14, pg_dump 16.2): every check held, with 500 usage rows
(a 46 KB dump, 0.08 s to dump, 0.16 s to restore) and with 2,000 (118 KB, 0.08 s, 0.22 s). Those
are floors, not a restore time objective: time the drill on a copy of production's size.
`tests/ops/test_backups.py` runs it in CI.

## Failure modes

| What fails | What callers see | What shows it | What to do |
|---|---|---|---|
| Postgres down or unreachable | For the first 9.5 minutes or so, chat and embeddings go on for the keys each instance has served in the last 10 minutes (their usage rows wait in the outbox); a key it has not gets 503 `key_registry_unavailable`, and `/v1/usage`, the admin API and RAG documents fail or degrade. A key revoked just before the outage can work until those 10 minutes are up. After that every instance is unready, and callers get the load balancer's own refusal (often a 502 or 503, which meshloop retries twice) for every route | [InferRouteNotReady](#inferroutenotready) (postgres), [UsageOutboxNotDraining](#usageoutboxnotdraining), [KeyStoreUnavailable](#keystoreunavailable) | Bring Postgres back; the outbox replays by itself. If it cannot come back, [restore](#backups-and-restore) |
| The ledger Redis down, or hung (the same answers, up to about 3 s later until its breaker opens) | Every tenant's model calls: 503 `limits_unavailable` with Retry-After, because the token quota refuses when it cannot be checked (`INFERROUTE_QUOTA_ON_STORE_OUTAGE=closed`, the default; a plan may set `quota_on_outage` to `local`). A tenant with a USD cap is refused whatever its plan says. Rate limits go on, counted in each process | [LedgerRedisBreakerOpen](#ledgerredisbreakeropen), [CallerRequestsFailing](#callerrequestsfailing), [BudgetStoreErrors](#budgetstoreerrors) (capped tenants), InferRouteNotReady (redis) | Bring Redis back. Budgets and token quotas are rebuilt from `usage_log` when Redis lost them. A restart in keys mode while it is down fails (the startup check) |
| The cache Redis down | Nothing but latency: every lookup misses | [CacheRedisBreakerOpen](#cacheredisbreakeropen) | Bring it back; caches refill |
| The key store down (keys mode) | As the row on Postgres: known keys keep working for 10 minutes, every other keyed call is a 503 `key_registry_unavailable` | [KeyStoreUnavailable](#keystoreunavailable), InferRouteNotReady (key_store) | With the Postgres store, this is Postgres: as above |
| One provider down | Failover to the next provider, and a little latency, when it refuses calls or answers with errors. When it takes calls and never answers, each waits for the read timeout (120 s) and is then a 504, not sent elsewhere, since it may be billed. When it sends signs of life and nothing else (a Claude that only pings), that is after twice the read timeout (240 s). A provider that breaks its streams off opens its breaker as one that fails plain calls does: a stream counts by how it ends. No breaker opens before the first of them, unless the health check fails too (three in a row, about 30 s). Until then its calls hold at most three quarters of the places the other backends' calls leave (`INFERROUTE_PROVIDER_IN_FLIGHT_SHARE`: up to 360 of 512 when it is the only one that hangs); more go to their next provider, or get a 503 `gateway_overloaded` when they have none. Tenants of the other providers are served. A model only that provider has (every `claude-*`) fails until it is back | [ProviderErrorRatioHigh](#providererrorratiohigh), [ProviderRateLimiting](#providerratelimiting), [ProviderRefusesCallers](#providerrefusescallers), [CircuitBreakerOpen](#circuitbreakeropen), [ProviderOutOfRouting](#provideroutofrouting); [FirstTokenSlow](#firsttokenslow) when it is only slow | Check the provider's status page. Nothing to do on the gateway unless it is a key problem (401s): rotate the key |
| Every provider for a model down | 502 or 503 with Retry-After; meshloop retries twice | [CallerRequestsFailing](#callerrequestsfailing), ProviderErrorRatioHigh and CircuitBreakerOpen for each | As above; tell the tenants |
| The outbox disk full, or not writable | Calls still served while Postgres takes the rows. When it does not, usage rows are lost while Postgres is also away or refuses them, until the instance is unready (about 30 s) and its load balancer stops sending; where nothing reads readiness, for as long as it lasts. A call the process is killed during is billed to nobody. In keys mode a volume it cannot write stops the start | [OutboxDiskLow](#outboxdisklow) before it is full, [OutboxNotWritable](#outboxnotwritable) at once, InferRouteNotReady (usage_rows), [UsageRowsDropped](#usagerowsdropped) | Free the volume; find out why Postgres refuses rows |
| The host's disk filling (one host: `ops/deploy/compose.yml`) | Nothing until it is full. Then Postgres takes no rows and the outbox has no room for them, both at once: calls go on and are not billed, until Postgres or the ledger Redis stops and they are refused | [HostDiskFilling and HostDiskAlmostFull](#outboxdisklow), OutboxDiskLow | Free space before it is full: old images, old backups, Prometheus's history |
| The gateway out of CPU | Every call on the instance waits, for seconds; new connections wait longest, and some fail | [InferRouteCpuHigh](#inferroutecpuhigh), [InferRouteLateLoop](#inferroutelateloop) | Add instances; find a tenant that sends far more than before |
| The gateway out of memory | The kernel kills it: calls in flight are cut off, and the next ones are refused until it is back | [InferRouteMemoryHigh](#inferroutememoryhigh), then [CallsInterrupted](#callsinterrupted) and, if it goes on, [InferRouteRestarting](#inferrouterestarting) or [InferRouteOftenAway](#inferrouteoftenaway) | Give it more, or lower what it may hold |
| The gateway out of open files (more connections than its limit allows) | New calls get a 503 `gateway_overloaded` with Retry-After: nothing was sent, and they may be sent again. Calls already in go on. Far past the limit new connections are closed without an answer. No breaker opens for it, a provider's or a tool server's, and no usage row is lost | [InferRouteOpenFilesHigh and InferRouteOpenFilesAlmostOut](#inferrouteopenfileshigh), [GatewayOverloaded](#gatewayoverloaded) (`open_files`), the log line "No file left to open" | Raise the hard limit ([Sizing](#deploy-and-sizing)); find who holds the connections |
| Nobody reads the gateway's log (a log driver that hangs, a full disk under it) | Nothing: calls, health checks and scrapes go on, and a stop ends as usual. The newest lines wait in memory, 8 MiB of them, and the oldest are dropped | [LogLinesLost](#loglineslost) | Bring the reader back; the log then says how many lines are missing |
| One tenant's store full | 403 `storage_full`, or 429 `storage_write_limit` when it wrote too much within an hour, on its RAG upserts or feedback; nobody else notices | `inferroute_storage_refused_total{store,tenant_id}` | [Room on the Postgres disk](#room-on-the-postgres-disk): it deletes documents, or you raise its plan |
| Postgres refusing rows (not away: a bad row) | Nothing | UsageRowsDropped, the log line "Usage row for request ... LOST" or "refused" | The log has the reason and the row itself; fix the cause, then insert it again from the log ([UsageRowsDropped](#usagerowsdropped)) |
| An instance killed with SIGKILL (no drain) | Requests in flight on it are cut off | [CallsInterrupted](#callsinterrupted), from `inferroute_usage_attempts_interrupted_total`: each call a provider had is billed at its bound, as an `attempt:interrupted` row with `cost_status` `unconfirmed`, from the attempt journal on the outbox volume, once a gateway runs on that volume again | Give the container its stop grace period (above), and start the next one on the same volume |
| The gateway full | 503 `gateway_overloaded` with Retry-After | [GatewayOverloaded](#gatewayoverloaded), CallerRequestsFailing | Add instances; find what got slow |
| A bug in the gateway | 500 `internal_error` | CallerRequestsFailing (`cause` `internal`) | Roll back; the log has the traceback |
| Prometheus cannot scrape | Nothing | [InferRouteDown](#inferroutedown), or [InferRouteAbsent](#inferrouteabsent) when the target is gone from its list | Check the instance, then the metrics token |
| Prometheus, Alertmanager or their host down | Nothing | The dead man's switch, when the [Watchdog](#watchdog) stops arriving | Bring them back; until then no alert reaches anyone |
| An alert receiver broken (its token revoked, its secret's file missing) | Nothing | [AlertsNotDelivered](#alertsnotdelivered), by the second way, once the owner has filled that in; the watchdog's beats go on | Mend the receiver; see what fired meanwhile on Alertmanager's page |
| The nightly backup not running | Nothing | [BackupStale](#backupstale); [BackupShrunk](#backupshrunk) when it runs and saves next to nothing | Run it by hand, then fix the job |
| The nightly reconcile not running | Nothing at once; ledger drift goes unnoticed | [BudgetReconcileStale](#budgetreconcilestale) | Check the logs at `INFERROUTE_BUDGET_RECONCILE_HOUR_UTC` |
| A model with no known price, or a web search (`web_search_options`), whose fee has none | `cost_usd` null on its replies; a capped tenant is refused it (400 `model_price_unknown`) | [CostUnknown](#costunknown) | Add the model's price to `app/routing/pricing.py`; the fee of a search has no place there yet |
| Spend far above normal | Nothing (caps hold where set) | [SpendPerHourHigh](#spendperhourhigh) | Find the tenant on the dashboard's spend panel; cap it or revoke its key. The gateway's own calls are on the panel beside it |

## What one tenant can take

Every place where a tenant's calls write or hold something, taken from the code (2026-12-29), with what keeps one
tenant from having all of it. First what a call holds while it runs, and gives back:

| Shared by all tenants | One tenant's most | All tenants together | In the code |
|---|---|---|---|
| Requests a second | its plan's `requests_per_minute`, by default 100 at once and 10 a second | no limit: add instances | `app/ratelimit/token_bucket.py` |
| Calls in flight (512) | its plan's `max_in_flight`, by default at most half | 480, then 32 more for tenants with at most one | `app/resilience/in_flight.py` |
| Calls at one backend: a chat provider's account, an MCP tool server, the embeddings API | as above | 360 each while they answer. One that looks hung (30 calls taken since its last answer, and none for 1 s): three quarters of what the calls to the others leave, so 360 when one hangs, 206 each when two do, 144 when three do; 120, 68 or 48 are left for those that answer, and the last 32 places on top. Until its first answer a backend counts as hung, so a burst above these numbers to one that was idle is refused in part for as long as its first reply takes. A lone chat provider has every place | `app/resilience/in_flight.py` |
| A provider account's rate limit | its share by plan weight, once `INFERROUTE_UPSTREAM_*_PER_MINUTE` is set | the account's | `app/resilience/upstream_share.py` |
| Memory in flight: bodies, vectors, tool results, the documents a search found, replies until they are read | 128 MiB, and three times what is still free. What is small as sent and large in memory counts as it is in memory ([below](#from-few-bytes-to-many)). Large replies to its GETs: 128 MiB of them unread, and as much as they leave free ([Sizing](#deploy-and-sizing)) | 320 MiB, and past it the replies already paid for | `app/gateway/body.py`, `app/gateway/reply.py`, `app/rag/counted.py` |
| Postgres connections (10) | 2 reads and 1 RAG upsert or deletion at a time; 1 `/v1/usage` read | 5, of them 2 for upserts and deletions; 2 for `/v1/usage`; 2 are left alone for key lookups and usage rows | `app/core/connection_share.py`, `app/gateway/usage.py` |
| Strict schema checks (2 processes) | 1 at a time, about 32 MiB: a request's schemas have 262,144 characters at most | 2, so 64 MiB beside the gateway's own memory | `app/adapters/schema_check.py` |
| Redis connections (100 a client) | no limit of its own: each command ends within 1 s, and its calls in flight bound them | 100 | `app/core/redis_store.py` |
| Copies for the shadow provider (off by default: `INFERROUTE_SHADOW_TRAFFIC_ENABLED`) | **no limit of its own**, and in none of the counts above: one in 10 of its calls routed `auto`, each with its prompt, which takes 2 to 6 times its size (28 MB are 56 to 168) until the shadow has answered | as one tenant | `app/experiments/shadow_traffic.py` |
| The event loop (one CPU) | **no limit**: its largest requests hold it for up to about 0.3 s each (Sizing) | the CPU | [InferRouteLateLoop](#inferroutelateloop) |
| Connections to the gateway | **no limit on how many**: one is an open file, and needs no key. Each holds at most 64 KiB of address and headers (and one read more, up to 256 KB), 200 headers and 16 requests ahead of their replies, and is closed past that. A body has 120 s to arrive, and a client that takes nothing of its replies is let go of after 120 to 240 s, whether or not a call still waits for it; an event stream that runs has 30 minutes. Up to 128 KiB of small unread replies are in no count, and each further call gives the client its 120 s anew. **No time limit** on headers that never end | the process's open files (16,384): past them new calls get a 503, from every tenant ([InferRouteOpenFilesHigh](#inferrouteopenfileshigh)) | `app/serve.py`, `app/core/open_files.py`; how many is the load balancer's to limit |

Then what stays when the call is over:

| Kept for all tenants | One tenant's most | All tenants together | In the code |
|---|---|---|---|
| Postgres: `rag_documents` | its plan's `rag_storage_bytes`, by default `INFERROUTE_RAG_STORAGE_MAX_BYTES_PER_TENANT` (1 GiB) held, and as much written in an hour, replaced documents and writes that failed included; it can delete them | no limit: tenants x theirs, twice for the room of rows that were replaced or rolled back | `app/rag/store.py`, `app/core/tenant_storage.py` |
| Postgres: `feedback` | `INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT` (256 MiB) held, and as much written in an hour, writes that failed included | no limit: tenants x that, twice for the room of rows that were rolled back | `app/evals/feedback.py`, `app/core/tenant_storage.py` |
| Postgres: `usage_log`, a row for each billed call and cache hit | **no limit on rows**: they are the bill. 0.8 KB each, so 0.7 GB a day at the default 10 calls a second, for nothing when they are cache hits, and kept `INFERROUTE_USAGE_RETENTION_DAYS` (400). A lower `requests_per_minute` lowers it. Their metadata: 1 KB a call, and as much again on average, a day's worth at once; then 429 `metadata_limit`. So 2.5 GB a day at most, and 0.9 GB once more on the first. **No limit** on either with `INFERROUTE_RATE_LIMIT_ENABLED=false` and no `requests_per_minute` in the plan. A batch of rows that Postgres rolls back takes its room and is written again: once more when it holds a row Postgres refuses, and at each try while Postgres is too slow to finish it | tenants x that | `app/gateway/attribution.py`, `app/gateway/usage_retention.py` |
| Postgres: `api_keys`, `tenant_limits`, `provisioning_tokens`, `audit_log`, `deleted_tenants`, `routing_configs`, `mcp_replicas`, `usage_periods` | nothing: no tenant's key writes there, only the admin and provisioning tokens. `tenant_storage`: 2 rows, which each of its writes and deletions rewrites twice. One that deletes in many namespaces has a row of 2 KB, and leaves as much behind at each rewrite until autovacuum has been there, about once a minute: 2.4 MB a minute at the default 10 calls a second | no limit: a provisioning token adds a key and an audit row a call | `app/auth/store.py`, `app/gateway/access.py`, `app/core/tenant_storage.py` |
| The outbox volume, while Postgres is away: usage rows and the journal of attempts | **no limit of its own**: its usage rows as above, metadata too, for as long as the outage lasts | the volume. Under 256 MiB free the instance is unready and [OutboxDiskLow](#outboxdisklow) has fired | `app/gateway/usage_outbox.py` |
| The ledger Redis: rate buckets, token quotas, USD budgets, the holds of calls in flight | a few keys for itself and for each of its API keys, and an entry for each call in flight (gone after `INFERROUTE_BUDGET_RESERVATION_TTL_S`, 15 minutes, at the latest); buckets expire in minutes, quotas in 2 and 35 days | the keys issued | `app/ratelimit/`, `app/budget/ledger.py` |
| The cache Redis: exact and semantic answers, RAG searches, document versions, the classifier's answers, copies of routing configs | **no limit of its own.** Entries expire (an hour, 30 minutes, 7 days for a version of 32 letters); a semantic partition has 200 answers at most, but a tenant can have any number of them. One that asks for long answers at its full rate pushes the others' out | the server's `maxmemory` (512 MB in `ops/deploy/compose.yml`), with an eviction policy: without one it grows until it is full. What is pushed out costs its tenants a miss, never a wrong answer: a call at the provider's price | `app/cache/`, `app/rag/versions.py` |
| Memory of RAG documents | 64 MiB, 2,000 documents. They are read from Postgres 3 MiB at a time, or one alone when it is longer, at a start, in a search and when they are loaded back. Of 200 documents of 1.7 MB (what an earlier release let in: numbers like 1e308 come back from Postgres as 309 digits) a start keeps 37, and took 68 MiB at its peak, where it took 341. A usual document takes 1.9 KiB | 128 MiB; the longest unused leave, and are loaded back when searched | `app/rag/store.py` |
| Memory of the rest | its newest feedback, among the newest 1,000 of all; breakers, waits and local rate counts, each in a list of fixed length; for each RAG namespace it changes while the cache Redis is away, a note of some 300 bytes, until it is back and the namespace is next read (**no limit**: 10 MB an hour at 10 a second) | 4,096 breakers of tenants, 1,024 models with 64 waits each, 100,000 local counts, 100 shadow replies | `app/evals/feedback.py`, `app/resilience/`, `app/ratelimit/outage.py`, `app/rag/versions.py` |
| Metric series | about 6 for each model it uses, and one for each kind of refusal it got, kept until the process ends. No name a caller makes up is a label | **no limit**: 1,000 tenants with 3 models each are 1.6 MB a scrape and 0.06 s of the event loop, 5,000 are 8 MB and 0.33 s. Past some 2,000 tenants, scrape less often or give groups of tenants instances of their own | `app/observability/metrics.py` |
| Logs | **no limit of its own**: a few lines a call of about 0.5 KB, by its rate, with none of its text but the path, cut at 256 characters | what the host keeps: 5 files of 50 MB for each container in `ops/deploy/compose.yml`, where a busy tenant's lines push out the others'. While nobody reads them, 8 MiB in memory, and in there too | `app/observability/logs.py`, `app/observability/log_writer.py` |
| Traces | **no limit of its own**: its calls' spans, by its rate and `INFERROUTE_TRACE_SAMPLE_RATIO` | 2,048 spans wait to be sent, then they are dropped and counted ([TraceSpansLost](#tracespanslost)); what the trace store keeps is its own setting | `app/observability/trace_export.py` |

Those in bold are left open: what they count is the bill, or a limit is the operator's to set (the load balancer, the
stores), or none has been written yet. What a tenant can still grow on a disk is a few GB a day, at its full rate.
Watch the free space of the Postgres disk: InferRoute does not see it, unless it is the gateway's own host (HostDiskFilling).

### From few bytes to many

How many times what a caller sends it takes in memory, at worst. Every route was looked at, and these measured, on 2026-12-30
("about" is reckoned from a smaller one):

| What is sent | In memory, times what was sent | What bounds it |
|---|---|---|
| A search of 50 bytes: its documents and its reply | 170,000 (8.6 MB, with five documents an earlier release let in). Of the longest that go in now, five are 0.5 MB, and the 100 one search may ask for about 9, or 26 when they are all control characters | the memory in flight |
| A search with a question of 32 KB, against 110 documents that have all its 10,900 words | 290 (9.2 MiB; it was 23.3) | the memory in flight; 0.19 s of CPU |
| `GET /v1/usage` with 1,000 groups | a reply of 0.2 to 3 MB, up to 8 MB while it is written | one read a tenant at a time; the reply counts until it is read, and is refused when too many are unread |
| `/v1/embeddings` with many short inputs | 750 to 1,500 (20 KB ask for 15 to 30 MiB of vectors) | the memory in flight, before the call is paid for |
| A chat of many short messages or parts; of small tool calls; of small tools | 29; 21; 20 | the memory in flight |
| A chat's text; with an emoji; an image; a schema full of numbers | 2; 6; 3; 6 | the memory in flight |
| Headers and address, without a key | 11 for short headers, 48 for one of 50 MB | 64 KiB and 200 headers a connection |
| Requests sent ahead on one connection, without a key | 84 | 16 a connection |
| A tool's result | 4 to 16 | the memory in flight; a compressed one is refused |

Left as they are, since they are the operator's own: `GET /v1/admin/usage/export` reads 1,000 rows at a time, which are
0.6 MB, or about 36 when every call carried the most metadata there may be; `GET /v1/admin/keys` lists all keys at once, 220 bytes each; and a
provider's reply is read whole and unpacked, whatever its size. A lookup in the semantic cache, for a tenant whose plan has
it, reads up to 200 vectors, 1.6 MB, that are in no count. Postgres writes a document's metadata with a space after each
comma and colon, up to half as much again as the 40 KB it was let in with. An event stream whose client reads nothing holds a place
of its tenant's until `INFERROUTE_STREAM_MAX_S` (30 minutes).

### Room on the Postgres disk

`inferroute_storage_refused_total{store,tenant_id}` counts the requests refused by the
limits above. It has no alert of its own: the limit did its work, and the tenant was told. (One that goes on uploading
all the same can set off [CallersMostlyRefused](#callersmostlyrefused) for its route.) The caller gets one of:

- 403 `storage_full`, with `used_bytes`, `needed_bytes` and `limit_bytes`. It deletes documents (`POST /v1/rag/delete`),
  or you raise its plan: `python -m app.admin tenants set <tenant> --rag-storage-bytes 5368709120` (this
  replaces the whole plan: give its other limits too). `/v1/usage` shows what it holds.
  Feedback has no route to delete it: delete old rows of `feedback` yourself, or raise `INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT`.
- 429 `storage_write_limit` with `Retry-After`: it wrote its limit within an hour, replaced documents included, and
  what its failed writes had sent (their rows are gone, and Postgres keeps the room until autovacuum). A tenant that
  gets it with little stored has writes that fail: look in the log for "Failed to persist RAG documents", "Failed to
  persist feedback" and "Postgres refused a caller's data", and in the access log for `write_deadline_exceeded`. The
  allowance comes back by the hour. To give it back at once, when the fault was not the tenant's:
  `UPDATE tenant_storage SET written = 0 WHERE tenant_id = '...'`.

Which tenants hold the most, and what the table takes:

```sql
SELECT tenant_id, store, pg_size_pretty(bytes) FROM tenant_storage ORDER BY bytes DESC LIMIT 20;
SELECT pg_size_pretty(pg_total_relation_size('rag_documents'));
```

The bytes are an estimate: 1.03 times what Postgres takes for documents with a vector, up to several times for text it
packs well, and at the least 0.93 times in what we measured (a text and metadata of 1.6 KB each). A tenant is counted at
its first write after the upgrade, and again once a day. After a DELETE of your own,
`UPDATE tenant_storage SET bytes = NULL WHERE tenant_id = '...'` has it counted at the next write. (Do not delete the
row: it also has the times of the tenant's deletions, by which every instance forgets what was deleted.)

Deleting documents or a whole tenant deletes the rows at once, not the room. Autovacuum makes it free for new rows a
minute or two later (121 s after a tenant with 1 GiB was deleted, with Postgres's default settings; a table of many
millions of rows is vacuumed only when a fifth of them have changed: lower `autovacuum_vacuum_scale_factor` for
`rag_documents` and its TOAST table there). It gives room back to the disk only from the end of the file: 963 MiB
became 12 when the one tenant in the table went. What is free in the middle stays the table's and is used for the next
documents. To give that back, `pg_repack`, or `VACUUM FULL rag_documents`, which locks every tenant out of RAG while it runs.

## Alerts

The rules are `ops/prometheus/alerts.yml`, with promtool unit tests beside it: `alerts.test.yml` (what
each alert is for), `alerts.limits.test.yml` (each number, just over and just under) and
`alerts.days.test.yml` (the cases that last many hours). `make check-alerts` runs them, and so does CI's
lint job. `tests/observability/test_alert_rules.py` checks that every metric, label and label value a rule
or a dashboard panel names is one the code exports, and that each alert has a
section below. `prometheus.yml` loads the rules and sends alerts to Alertmanager
(`ops/alertmanager/alertmanager.yml`), whose four receivers (`on-call`, `tickets`, `second-way`, for an alert that could
not be delivered, and `watchdog`, the dead man's switch) are placeholders for the owner to fill in: until then, alerts show
in Alertmanager and Prometheus and reach nobody, the one that says so included. Put their secrets in files in
`ops/alertmanager/secrets` (its README says which file is whose): both compose files mount it, and git ignores
them. Then send one alert to each, and see it arrive:

```bash
# page: on-call. ticket: tickets. For second-way: alertname=AlertsNotDelivered, severity=page. Each ends by itself after 5 minutes.
docker compose --env-file <deploy settings> -f ops/deploy/compose.yml exec alertmanager \
  amtool alert add TestAlert severity=page instance=test --annotation=summary="A test" --alertmanager.url=http://127.0.0.1:9093
```

The dashboard is `ops/grafana/dashboards/inferroute.json`,
provisioned with its data source by both compose files (`ops/deploy/compose.yml` and the development one).
In a Grafana of your own, import that file, with a Prometheus data source whose uid is `prometheus`.

Two metrics have no alert. `inferroute_drift_alert_total` cannot rise: nothing in the gateway gives the drift
detector scores yet. `inferroute_redis_late_loop_timeouts_total` is a detail of InferRouteLateLoop.

`severity: page` means money or the bill is being lost, or callers' requests fail: someone acts
now. `severity: ticket` is for working hours. `severity: none` is the watchdog's. Thresholds are
defaults taken 2026-12-26 for the owner to confirm.

The alerts that fire on any rise of a counter also count a series Prometheus has not seen before
at its whole value (the header of `alerts.yml` explains): a labelled counter is made by its first
increment, so the first unknown-price call for a tenant and model, or a Redis blip's first
fail-open checks, would otherwise be invisible to `increase()`. The fixed label values of the two
limit counters are exported at 0 from the start for the same reason.

Useful first steps for most alerts:

```bash
# Which check is down, on one instance (the admin token from the secret store):
curl -s -H "Authorization: Bearer $INFERROUTE_ADMIN_TOKEN" http://<instance>:8070/v1/health/ready
# What failed, from the access log (JSON lines on stdout): the cause and the provider of each failure
<your log tool> 'logger="inferroute.access" AND status>=500' | group by cause, provider
```

### CallerRequestsFailing

Callers' requests are failing, whatever the cause: this is the page for an outage no other alert
names. It counts every response that is not the caller's own doing: a 5xx, a stream that broke
after its 200, and a 429 a provider's rate limit caused, whether the provider said it or the gateway
held the call back (until the provider's Retry-After is over, or because the tenant's share of the
account is used up). While only one tenant has been told to wait, what it sends before the wait is over
is its own (`told_to_wait`), and is left out of the ratio, on both sides; ProviderRateLimiting still counts it. A caller's mistake (a bad key or body, a
spent quota or budget, its own rate limit, leaving early) is left out of both sides of the ratio,
as are health checks and `/metrics`.

The objective is 99.5% of each route's requests served (default taken 2026-12-26, owner to confirm). It pages
for a route when a month's allowance burns 14.4 times too fast over an hour and still over the last 5 minutes
(7.2% failing), or 6 times over six hours and the last 30 minutes (3%), with at least 10 failures in
the window. **CallerRequestsFailingSlowly** is the ticket for a leak too small to page: 1.5% over a
day and the last 2 hours.

1. Which failure (the dashboard's first row shows it by route, cause and build): `sum by (cause, provider, status_code, route) (rate(inferroute_http_responses_total[5m]))`,
   or the access log's `cause`. `internal` is a bug in the gateway: the log has the traceback, and
   the last deploy is the first suspect ([rollback](#upgrade-and-rollback)). `provider_*` and
   `no_provider`: see [ProviderErrorRatioHigh](#providererrorratiohigh),
   [ProviderRateLimiting](#providerratelimiting) and [CircuitBreakerOpen](#circuitbreakeropen). `limits_unavailable`: [LedgerRedisBreakerOpen](#ledgerredisbreakeropen).
   `unavailable`: [GatewayOverloaded](#gatewayoverloaded). `stopping` (in the log only): a deploy or a restart ended the
   call ([Stop grace period](#deploy-and-sizing)).
2. One instance or all: the same query `by (instance)`. One: replace it.
3. One tenant or all: `tenant_id` in the access log. A caller that sends a very short
   `X-Request-Timeout` gives itself 504s, which count here (`deadline`, `provider_timeout`).

The ratio is each route's own, so chat being down pages however many embeddings go well beside it.

What it cannot see:

- calls that end as the caller's doing. A gateway that hangs until clients leave is
  [CallersGivingUp](#callersgivingup); one that refuses everybody is
  [CallersMostlyRefused](#callersmostlyrefused);
- one model failing while the rest of the route goes well: the metric does not name it. When it fails every call, its
  own breaker covers that: each model of a provider has one, it opens after a few failures, and the model's callers then
  get the next provider that has it, or a 503 at once. [CircuitBreakerOpen](#circuitbreakeropen) names it
  (`provider/model family`) once it stays open for 2 minutes, and [ModelFailing](#modelfailing) is the ticket for one that
  fails more than half of its calls, from 20 failures in an hour on. A provider that fails altogether is
  [ProviderErrorRatioHigh](#providererrorratiohigh);
- one tenant failing alone. No alert says so: a rule for each tenant would fire for every small one with a bad hour. The
  access log has the tenant;
- fewer than 10 failures of a route in six hours, and requests that never reach the gateway.

### CallersGivingUp

For 5 minutes, more than half of the calls the gateway took on this route ended because the client
left first, with at least 20 of them in 10 minutes. Nothing failed as far as the gateway knows, which
is what a hang looks like from inside: callers wait, their own timeout ends, and they go. It counts a
client that left before the reply, and one that left a stream or a finished reply before its last byte
(`cause` `client_closed`, whatever the status).

Two more alerts catch a hang that is less than half of the route:

- **CallersGivingUpOnInstance** pages for the same share of one instance's calls. One bad instance of two is
  exactly half of the route, and of ten a tenth. Replace that instance; the others are fine if they did not
  page. Alertmanager holds it back while CallersGivingUp fires for the route, so first ask which instances:
  `sum by (instance) (rate(inferroute_http_responses_total{cause="client_closed"}[10m]))`.
- **SomeCallersGivingUp** is a ticket for over 15% of a route's calls in half an hour, at least 20 of them.
  Look for one slow provider, model or tenant (step 2, and `tenant_id` in the access log). People who stop an
  answer they no longer want count too: raise the 15% if yours do that often.

1. `inferroute_gateway_calls_in_flight` near its limit: calls go in and do not come out.
2. `inferroute_provider_attempt_duration_seconds` by provider. One that got slow is the cause: its
   breaker does not open for a slow answer, so take it out of the routing or lower its timeout.
3. No provider is slow: the wait is in the gateway. Look at Redis and Postgres
   ([InferRouteNotReady](#inferroutenotready)) and at the instance's CPU ([InferRouteLateLoop](#inferroutelateloop)), then
   [roll back](#upgrade-and-rollback) the last deploy.
4. One client with a very short timeout can do this alone on a quiet deployment: `client` and
   `tenant_id` in the access log.

They cannot see a hang that fewer than 20 clients give up on (in 10 minutes for the pages, in 30 for the
ticket), nor one that is at most half of every instance's calls and at most 15% of the route's: spread thin
over the instances, or on one of them that hangs on just under half of its own.
[LatencyP95High](#latencyp95high) sees some of those, where clients wait longer than 2 minutes.

### CallersMostlyRefused

For 5 minutes, more than half of a route's calls were refused for one `cause`, with at least 20 in 10
minutes. Each refusal is a caller's mistake, and one client in a loop does this alone, so this is a
ticket. When every tenant gets it, the gateway is wrong and callers are down: treat it as a page.
Tell them apart with the access log: how many `tenant_id` (or `client`, for a 401) have the cause.

| `cause` | When it is everybody |
|---|---|
| `authentication` | The keys are gone or read from the wrong place: `INFERROUTE_POSTGRES_DSN`, a restore from an old backup |
| `permission`, `invalid_request` | The last release refuses what the one before took: [roll back](#upgrade-and-rollback) |
| `quota`, `budget`, `rate_limited` | A limit counts wrong, or a default changed: compare a tenant's `/v1/usage` with its plan |

**CallersMostlyRefusedByInstance** is the same ticket for one instance: started with the wrong keys, or left
on an old release. Compare it with the others by `instance`, then replace it. It is held back while
CallersMostlyRefused fires for the route and cause.

They cannot see two causes that each refuse less than half, or fewer than 20 refusals in 10 minutes.

### InferRouteAbsent

Prometheus has had no InferRoute target for 5 minutes, up or down: the service was renamed, its
target list is empty, or the deploy is scaled to nothing. No other InferRoute alert can fire
meanwhile. Check Prometheus's service discovery page and `prometheus.yml`'s `inferroute` job. When
only some instances leave, this stays quiet.

### AlertsNotDelivered

Alertmanager gave up on delivering an alert: a page or a ticket may have reached nobody. It is sent to the receiver
`second-way`, since the one it is about may be the on-call's. `integration` says by which kind (slack, pagerduty,
email, webhook), and Alertmanager's log names the receiver and the reason (`docker compose ... logs alertmanager`,
"Notify for alerts failed").

1. See what fires now, on Alertmanager's page (`http://127.0.0.1:9093`) or Prometheus's `/alerts`, and act on it.
2. `no such file or directory` or `permission denied`: the secret's file is not in `ops/alertmanager/secrets`, or user 65534
   may not read it. 401, 403 or 404: the token or the webhook was revoked. Make a new one and write it to the file; it is read
   at the next try. `connection refused`, a name that is not found, or `context deadline exceeded`: that service, or the
   network out.
3. Alertmanager tries again by itself every 5 minutes while the alert lasts. This one ends 15 minutes after the last failure.

A receiver that refuses is seen within about 2 minutes; one that does not answer at all about 5 minutes later, since
Alertmanager tries that long first. One missed beat of the watchdog fires it too. What it cannot see:

- **`second-way` broken as well.** It is a placeholder until you fill it in, and then nobody hears of this alert, or that it
  failed. Give it another service than on-call's (e-mail beside Slack, say): with the same token the two break together.
  Test it when you test the others.
- a message the service took and showed to nobody: a muted channel, a phone that is off.
- anything while Alertmanager or Prometheus is down: that is the [Watchdog](#watchdog)'s.
- an Alertmanager Prometheus does not scrape. When it fails to, that is [AlertmanagerNotScraped](#alertmanagernotscraped).
  When it was never told to, nothing says so: outside the two compose files, give it the job `inferroute-alertmanager`.

### AlertmanagerNotScraped

For 10 minutes Prometheus could not read Alertmanager's own numbers, so [AlertsNotDelivered](#alertsnotdelivered) is
blind: a page that reaches nobody is seen by nobody. Prometheus's target page has the error. If Alertmanager runs and only
the scrape fails, mend the address or the network between the two. If it is down, this ticket went nowhere either:
you see it on Prometheus's `/alerts` page, and what tells you is the dead man's switch ([Watchdog](#watchdog)).

### Watchdog

Always firing, on purpose. Alertmanager sends it once a minute to a dead man's switch (the `watchdog`
receiver, a placeholder until the owner fills it in), which alarms when it stops: then Prometheus,
Alertmanager or the way out of the host is broken, and no other alert would arrive. If you are paged
by the switch, check Prometheus's `/alerts`, then Alertmanager's page, then the network out. Its beats say nothing of the
other receivers: with on-call's broken they go on ([AlertsNotDelivered](#alertsnotdelivered)).

### GatewayOverloaded

Calls got a 503 `gateway_overloaded` with `Retry-After`: this process was full. `cause` says of what:
`calls_in_flight` (`INFERROUTE_GATEWAY_MAX_IN_FLIGHT`, 512; tenants with more than one call in flight are
refused from 480 on, so that a quiet one still gets in), `attempts_in_flight`
(`INFERROUTE_RETRY_BUDGET_MAX_CONCURRENT`, 512), `connection_pool` (a provider's connections:
`INFERROUTE_UPSTREAM_MAX_CONNECTIONS`), `provider_share` (one chat provider, one MCP tool server or the embeddings
API has all the calls it may have: 360, or fewer while it looks hung, `INFERROUTE_PROVIDER_IN_FLIGHT_SHARE`),
`body_bytes` (request bodies, MCP results, the vectors asked for and the replies nobody has read yet, held at once: a
tenant has more than three times what is still free of `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT`, 320 MiB), `postgres_connections`
(a write got no pooled connection in time: `INFERROUTE_POSTGRES_POOL_MAX_SIZE`, below) or `open_files` (the process has as
many files and connections open as it may: go to [InferRouteOpenFilesHigh](#inferrouteopenfileshigh), the rest of this
section does not help).

First find out whether one provider holds the places: compare `inferroute_provider_in_flight{provider}` with
`inferroute_gateway_calls_in_flight`. (Calls to tools and to the embeddings API are in the second number and not
in the first: when neither the providers nor the tenants explain it, look at
`inferroute_mcp_tool_invoke_total{status="busy"}` and the embeddings' latency.) If one has most of them, it is
slow or hangs (LatencyP95High, or `provider_share` above): more instances only give it more places to fill.
Check its status page, and give it a lower number in `INFERROUTE_UPSTREAM_MAX_CONNECTIONS` until it is well
(`anthropic=100`; its calls past that wait 5 s, then get the 503). If the calls are spread over the providers,
the load is real: add instances. Raise a limit only with memory to spare. For `postgres_connections`, look for
slow queries first (`pg_stat_activity`).

What one tenant can take of all this is in [What one tenant can take](#what-one-tenant-can-take).

### LatencyP95High

One call in 20 on this route has taken 2 minutes or more, for 15 minutes (calls that failed are left out;
those the client gave up on are in). A call lasts until its client has read the reply: one of over 64 KiB, a list of
vectors say, on a slow line is in here too. Compare
`inferroute_provider_attempt_duration_seconds` by provider: when it rose too, the provider is slow
(or callers ask for longer replies: compare output tokens per call). When it did not, the time goes
in the gateway: Redis or Postgres slow, or the instance out of CPU
([InferRouteLateLoop](#inferroutelateloop) pages for that long before this fires). Long plan calls are normal for
some deployments: tune the 120 s to yours. A provider whose calls got much slower and still end within the 2 minutes
does not show here: [FirstTokenSlow](#firsttokenslow) is for its streams, [ProviderCallsSlow](#providercallsslow) for its
plain calls.

### InferRouteCpuHigh

An instance has used more than half of its CPU for 10 minutes, on average. One process uses one CPU and no
more, so there is little left for a burst: past about 80% every call waits
([InferRouteLateLoop](#inferroutelateloop)). Add an instance ([Sizing](#deploy-and-sizing)). If the traffic did not
grow, look for what did: streams and long replies (`inferroute_gateway_calls_in_flight`), large prompts, one tenant
(`sum by (tenant_id) (rate(inferroute_request_total[10m]))`), or the last deploy.

### InferRouteLateLoop

For 5 minutes, every step of every call on this instance has waited for the CPU, and a whole call for a tenth of
a second or more on top of what its provider took. Twice a second the gateway times 50 turns of its event loop, about
what one call takes, and `inferroute_event_loop_delay_seconds` holds the result. A caller can wait much longer than it
says: the process takes one new connection a turn, so callers who open one for each call queue outside it, where no
metric of the gateway's sees them, and some cannot connect at all. That is why the page comes at a tenth of a second
(default taken 2026-12-28, owner to confirm). One process on a shared laptop, replies of 1 s, 70 s of each load (the
200 a second: 12 s; the streams: 37 s of 50 chunks a second each):

| Load | CPU | Delay, on average | What callers got |
|---|---|---|---|
| 200 calls a second, a connection each | not read | 0.04 s | all answered, 1.3 s at p95 |
| 220 calls a second | 0.88 | 0.25 s | 11% could not connect; 7.8 s at p95 |
| 250 calls a second | 0.90 | 0.18 s | 6% could not connect; 7.8 s at p95 |
| 300 calls a second | 0.96 | 0.22 s | 14% could not connect; 7.8 s at p95 |
| 200 live streams | 0.79 | 0.02 s | all whole, the first chunk within 0.1 s at p95 |
| 300 live streams | 0.85 | 0.38 s | all whole, the first chunk within 0.6 s at p95 |
| 400 live streams | 0.75 | 0.76 s | all whole, the first chunk within 4.7 s at p95 |

1. CPU near its limit (the dashboard's last row)? The instance has more work than it can do: add instances now, then
   find who sends it, as under [InferRouteCpuHigh](#inferroutecpuhigh).
2. CPU well under it? Somebody else has the CPU: a neighbour on the host, or a container limit below 1 CPU
   (`container_cpu_cfs_throttled_seconds_total`, where cAdvisor runs).
3. One instance of several: the load balancer sends it more than its share, or one tenant's very large requests
   hold it ([Sizing](#deploy-and-sizing)).

It reads an average over 5 minutes, which hides a loop that stops and goes on: 20 s in every 5 minutes is 0.04 s. For that
there is **InferRouteLoopStalls**, a ticket: three times or more in an hour a measurement took over 2.5 s (default taken
2026-12-29, owner to confirm). Too much work gives 0.2 to 1.3 s and the largest requests about 0.3 s, so this is something
else: code that waits without letting the loop go (the last deploy), a host that swaps or stops its guests, or a container
throttled for seconds. Look at what the log says around the gaps in its own times. It does not see one or two stalls an hour,
nor any of under 2.5 s; `histogram_quantile(0.999, rate(inferroute_event_loop_delay_seconds_bucket[1h]))` shows those.

### InferRouteMemoryHigh

The process uses more than 80% of the memory it may have, for 15 minutes. **InferRouteMemoryAlmostOut** pages at 90%
for 5 minutes. At 100% the kernel kills it, and every call in flight is cut off. The limit is
`inferroute_memory_limit_bytes`: the gateway reads it from its own container (or the machine's memory, when the
container has no limit), so the rule is right for every size and there is no setting to keep in step. A
process that shares a machine with others and has no limit of its own can be killed long before 80%: give it one.

1. Up with the traffic and down with it: the bodies in flight, replies that clients are slow to read, and the calls. Lower
   `INFERROUTE_MAX_BODY_BYTES_IN_FLIGHT`, `INFERROUTE_RAG_MEMORY_MAX_BYTES` or `INFERROUTE_GATEWAY_MAX_IN_FLIGHT`, or give the container more
   ([Sizing](#deploy-and-sizing)).
2. Up for days and never down: what the process keeps (RAG documents in memory, caches), or a leak. A restart
   with a drain gives the memory back; compare builds by `inferroute_build_info` before you call it a leak.

**HostMemoryLow** is the page for the machine of the one-host deployment: under 10% left for 10 minutes. Postgres and the
Redis servers have no limit of their own there, so the kernel may kill one of them instead of the gateway. `docker
stats` says who has it.

### InferRouteOpenFilesHigh

This process has more than 80% of the files open that it may, for 15 minutes. A connection is an open file. At 95%, for 2
minutes, **InferRouteOpenFilesAlmostOut** pages. When none is left:

- new calls get a 503 `gateway_overloaded` with `Retry-After: 1`, counted under `cause="open_files"`. Nothing was sent to a
  provider, so they may be sent again, and the SDKs do that by themselves;
- calls that are in go on, and their usage rows are kept: the outbox file stays open for them;
- no breaker hears of it, a provider's, a tool server's or Redis's, and a call is not sent round the other providers or
  replicas, which it could not reach either. A tool call gets the same 503 when the tool did not run, and a 502
  `tool_may_have_run` when the files ran out after the tool had the call;
- health checks and scrapes are answered, from the files the process had kept back: 64, or fewer under a limit of 2,048.
  When these are gone too, new connections are closed without an answer, and no metric counts them.

The log says "No file left to open", once a minute while it lasts, and "There are files to open again" when it is over. To see
that, the process opens up to 128 files for a moment, so near the end of a shortage another part of it may be refused a file
that was free.

1. What is the limit? `process_max_fds` has it, and so has `cat /proc/<pid>/limits`; the dashboard's "Open files" panel shows
   the share in use. Under 16,384 the hard limit is low (the start warned if it is under what the settings need). Raise it
   ([Sizing](#deploy-and-sizing)) and replace the instance: a running process does not take it up.
2. Who has them? Compare with `inferroute_gateway_calls_in_flight`: two files a call is normal. Far more are connections
   that carry no call, since a client may open one and send nothing, without a key. `ss -tn state established '( sport = :8070 )'`
   on the host or in the container's network shows from where. Limit them at the load balancer, by address, and give idle
   ones a timeout there: the gateway has no limit of its own.
3. Rising day by day whatever the traffic is a leak: a restart with a drain helps for now; compare builds by
   `inferroute_build_info`.

Both alerts read numbers the Prometheus client has on Linux only. ENFILE in the log line instead of EMFILE means that the
whole machine is out of files (`fs.file-max`), and raising the process's limit does not help.

### InferRouteDown

Prometheus has not scraped an instance for 2 minutes. The process is gone, is not listening, or
refuses the scrape's token (a 401 shows as `up` 0 too). Check the instance is running and its
liveness answers; check Prometheus's target page for the error. A 401 means the metrics token in
Prometheus's credentials file is not the gateway's `INFERROUTE_METRICS_TOKEN`; "permission denied" means Prometheus's
user (65534) cannot read that file, as with mode 600 under your own name. A connection that is reset, from a process
that runs, can be one that is out of open files ("No file left to open" in its log:
[InferRouteOpenFilesHigh](#inferrouteopenfileshigh)). Alertmanager holds
back every other alert from that instance while this one fires.

### InferRouteRestarting

The process started more than 3 times in 30 minutes: it crashes and comes back, and is never away for the 2
minutes InferRouteDown waits for. (One that does so more slowly is [InferRouteOftenAway](#inferrouteoftenaway).)
Every restart cuts off the calls in flight. Read the end of the log of the process before (`docker compose logs gateway`) and the container's exit code: 137 is a kill, most often
out of memory ([InferRouteMemoryHigh](#inferroutememoryhigh)); 1 with a traceback is a crash, and the last deploy is
the first suspect ([rollback](#upgrade-and-rollback)). A fourth deploy of one instance within half an hour fires it too,
and is meant to: Prometheus cannot tell a deploy from a crash, and four restarts cost callers the same. Whoever deploys
that often silences this alert for the instance first. A platform that gives each new instance a new name never sees it.

### InferRouteOftenAway

An instance is away again and again, too slowly for the page above: it missed more than 5% of the last hour's scrapes,
or its process started more than 5 times in 3 hours. A process that is away one minute in ten refuses a tenth of its
calls for as long as that goes on, and one killed for its memory every 20 minutes cuts off its calls each time. Look for
the reason as under [InferRouteRestarting](#inferrouterestarting). With few restarts and missed scrapes, the process
lives and does not answer in time: look at its CPU ([InferRouteLateLoop](#inferroutelateloop)) and at the network between
Prometheus and it. After one outage of more than 3 minutes it stays up for the rest of the hour.

### InferRouteNotReady

A dependency has failed its check for 2 minutes, or for the third time in 15 minutes: one that comes back each time
before the 2 minutes are over still refuses or delays calls. `/v1/health/ready` says whether the instance still
takes traffic without it; when it answers 503, the load balancer sends the instance nothing. Without
Postgres (`postgres`, `key_store` with the Postgres store, `schema`) a running instance goes on
serving the keys it knows, for `INFERROUTE_KEY_CACHE_STALE_S` (10 minutes) less the 30 s key cache at
most: bring Postgres back before then.

The `dependency` label says which: `postgres`, `redis` (the ledger Redis), `key_store`, `schema` or `usage_rows`. The last
means that billing rows wait, or one was just lost, and the outbox's disk has no room: look at the disk
([OutboxDiskLow](#outboxdisklow)) and at why Postgres refuses rows (the log says; its own disk may be full). Ask
`/v1/health/ready` with the admin token for the error type; the log has a "Dependency down: ..."
line with the full error. Usually the dependency is down for every instance (then fix the
dependency); when only one instance is unready, look at that instance's network path to it, then
replace the instance. The gateway sets the gauge itself every 15 s, whether or not anything probes
readiness.

### InferRouteDependenciesUnchecked

An instance is scraped and exports no `inferroute_dependency_up`, for 5 minutes, so InferRouteNotReady
cannot fire for it. It runs an older release than its rules (one that set the gauge only when readiness
was asked), or its own checks have not finished one round: look for "Readiness checks failed" in its
log. Ask `/v1/health/ready` by hand until it is replaced.

### KeyStoreUnavailable

Keyed requests are being refused with 503 `key_registry_unavailable`: the key store could not be
read. With `INFERROUTE_KEY_STORE=postgres` this is Postgres (see InferRouteNotReady); with the JSON
store, the key file is unreadable or malformed (the log says which). Keys the instance has
served keep working for `INFERROUTE_KEY_CACHE_STALE_S` (10 minutes); the refused calls are of keys it
does not know, or of routes other than chat, embeddings and the model list.

### FirstTokenSlow

A provider has become much slower to begin its replies than it usually is. Over the last 15 minutes, half of its
streams waited more than 5 s for their first token, and more than three times what half of them waited over the
last day (up to an hour ago); and three in four waited longer than that half did. It has been so for 15 minutes,
with at least 20 streams in 15 minutes, and 100 over the day to know the normal by. The calls still work, so nothing
else fires.

1. The dashboard's "First token of a stream" panel shows since when, and whether other providers slowed down with it.
   All of them at once: look at the gateway ([InferRouteLateLoop](#inferroutelateloop)), Redis and Postgres first.
2. Is it other work, not a slower provider? A move to a model that thinks first, or to far longer prompts, looks the
   same: compare `sum by (model) (rate(inferroute_input_tokens_total[15m]))` with the hours before. The time counts from
   the request's arrival, so it also holds the time another provider took to fail before this one was asked.
3. The provider's status page. If it is the provider, send `"auto"` calls elsewhere with a routing config that ranks
   it lower; a call that names its model waits.

What it does not see: plain calls (no first token to time: [ProviderCallsSlow](#providercallsslow)), a stream whose client left before its first token
([CallersGivingUp](#callersgivingup)), and a stream until it has ended, which is when its time is counted. The times
are read from a histogram with edges at 1, 2, 5, 10, 30, 60, 120 and 300 s, so a figure between two edges is an
estimate. A slowdown that stays becomes the provider's normal, and the ticket closes by itself after about half a
day. The 5 s, the three times and the 20 streams are defaults to tune.

### ProviderCallsSlow

A provider's calls take much longer than they usually do. Over 15 minutes half of those that worked took more than 30 s,
and more than five times what half of them took over the last day (up to an hour ago); and three in four took longer than
that half did. It has been so for half an hour, with at least 20 calls in 15 minutes, and 100 over the day to know the normal
by. No call fails, so nothing else fires, and [LatencyP95High](#latencyp95high) begins at two minutes.

1. The dashboard's panel "A provider's calls that worked" shows since when, and which providers. All of them at once: look
   at the gateway first ([InferRouteLateLoop](#inferroutelateloop)).
2. Longer replies, not a slower provider? A plain call takes as long as its reply is. Compare the tokens of an average
   reply, `sum(rate(inferroute_output_tokens_total[15m])) / sum(rate(inferroute_request_total[15m]))`, with the hours
   before. A batch of long replies that runs every night raises this on its first night only: it stays quiet when the same
   hour of the day before was over 30 s too.
3. The provider's status page. Send `"auto"` calls elsewhere with a routing config that ranks it lower.

What it does not see: a provider whose calls stay under 30 s, however much slower they got (from 1 s to 20, say); one that
is slow at the same hour a day later, since that looks like the nightly batch; fewer than 20 calls in 15 minutes, too few to
tell; and plain calls where most of the provider's calls are streams, because the metric counts a stream there too, by
the time to its first event. The 30 s, the five times and the 20 calls are defaults to tune with real traffic.

### ProviderErrorRatioHigh

More than 10% of a provider's calls have failed for 10 minutes (errors, attempts it never
answered, replies that could not be used, and calls held back because it said it was overloaded and
asked for a wait), with at least 20 in 5 minutes. Failover hides
most of it from callers, at the cost of latency and a second attempt. Check the provider's status
page and `inferroute_provider_attempts_total` by outcome on the dashboard. A run of `unanswered`
means timeouts: the provider is slow or the network is. A key problem shows as 401 or 403 in the
access log's provider errors: [rotate the provider key](#provider-api-keys).

### ModelFailing

More than half of one model's calls at one provider failed over the last hour, and at least 20 of them, while the
provider as a whole looks well: its other models hide this one. (When the provider's own alert fires, Alertmanager holds
this one back.) The usual reasons are a model the provider is retiring, or one that is overloaded alone. Look at the
dashboard's "Failed calls by model" panel, the provider's page of models, and the attempt lines' `detail` in the log. When
nearly all fail, the model's own breaker is open most of the time ([CircuitBreakerOpen](#circuitbreakeropen) says so too):
its calls go to another provider that has it, or get a 503 at once. Have callers name another model until it is well, and
take this one out of the routing configs.

What it does not see: a model with fewer than 20 failures in an hour, and replies that came and could not be used, since one
tenant's schema can be behind all of those. It stays for up to an hour after the model is well.

### ProviderRateLimiting

For 10 minutes, a provider's rate limit has cost more than 10% of the calls meant for it. `"auto"`
calls fail over; a named model's callers get the 429. Most of them never reach the provider: after a
429 with a `Retry-After` the gateway holds the next calls back until it is over. So
`inferroute_provider_attempts_total{outcome="rate_limited"}` has a few, and
`inferroute_provider_held_back_total` the rest, by `cause`: `rate_limited`, or `share_used_up` when a
tenant's share of the account was used up. (`unhealthy` is its health check's, not its limit's.) The account's own limit is reached: ask the provider for more,
or set `INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE` so each tenant gets its share of what there is.
Which tenant sends the most: `inferroute_request_total` by `tenant_id`.

### ProviderRefusesCallers

A provider refuses more than 20% of calls as invalid (400, 404, 413, 422), from three tenants or
more at once, or more than 90% whoever sends them. One client with a bug does not do that, so look
on our side: the provider account's credit (some providers word it as a 400: read the attempt
lines' `detail` in the log), a model the provider retired, or a request a new release builds wrong.
A provider's message can quote the request, so the log holds only the words of it that are in a fixed list
(`app/observability/log_words.py`), with "…" for the rest, beside its `status`, `code` and `type`. If that does not
say why, name one tenant it happens to in `INFERROUTE_TRACE_CONTENT_TENANTS`, with that tenant's consent, since its
prompts and answers then go to the traces too: its lines carry the message whole.
These failures do not open a breaker and do not fail over for a named model. When only one tenant is
behind it (`inferroute_provider_caller_errors_total` by `tenant_id`), tell that tenant.

### CircuitBreakerOpen

A provider's breaker has been open for 2 minutes: no traffic goes to it, and its calls fail over.
It closes by itself after a successful test call once the cooldown ends. A test call that is a stream need not end
for that: it closes the breaker once the provider still says something past the age at which the failed ones ended, 5 s
at most. That most doubles with each opening in a row, as the cooldown does, up to the age at which the failed streams
fell silent. A stream that is only open closes nothing. If the breaker stays open, the provider is down for this gateway
(ProviderErrorRatioHigh says how), or the provider's key no longer works.

A provider that is well again and whose model is quiet for its first minute is back a minute after the cooldown, not
5 s after it: until its first word such a stream looks like one that stalls. With
`INFERROUTE_FINISH_AFTER_CLIENT_LEAVES=false` and clients that all leave before that word, it is five minutes.

The state is worked out at each scrape, so a breaker nobody calls stops showing "open" when its
cooldown ends. A stream counts as one call, by how it ends: a break counts when it comes, so a provider that breaks
its streams off after minutes opens the breaker minutes later. A client that hung up is no failure: its stream counts
as gone well if it had run for longer than the ones that broke, and hardly or not at all if it was younger. The
label is the provider, or `provider/model family` for a named model. One tenant's failures do not open the
breaker the others use. They do show here when no tenant's calls are answered, so with a single tenant
calling, check that tenant's requests as well as the provider.

**When the provider's streams stalled** (they begin, say a word and then nothing), look at the capped tenants. Each such
stream holds its whole bound for as long as it waits, and is then charged it, since the provider never says what it
cost. Most of them were sent in the two to four minutes before the first was given up (15 when they stall inside a
thinking block). After that it is 13 to 20 in half an hour, for all tenants together (simulated, at 4 calls a second),
also when up to half of the other calls are refused with a 400 or a 429. What they took beyond the estimate of what
came:

```sql
SELECT tenant_id, count(*), round(sum(charged_usd - COALESCE(cost_usd_exact, 0)), 2) AS beyond_estimate_usd
FROM usage_log WHERE created_at > now() - interval '1 hour' AND charged_usd > COALESCE(cost_usd_exact, 0)
GROUP BY tenant_id ORDER BY 3 DESC LIMIT 20;
```

A tenant that gets a 402 for it needs a higher cap until the period ends (`PUT /v1/admin/tenants/{tenant}` replaces the
whole plan, so send all of it). `ledger reset` gives nothing back: usage_log has the same charge. Compare with the
provider's bill before you do more.

**When only the streams stall and plain calls to the same model still work**, the breaker cannot settle: each good plain
call lets the streams in again. With half of each, 947 to 991 of about 3,650 stalled streams were sent in half an hour
and about 2,600 of 3,600 plain calls refused; with one stream in five nearly all of both went out (1,262 and 1,404
streams), and this alert did not fire (simulated).

**Half-open for long** (`inferroute_circuit_breaker_state` is 2) is no fault while the model gets nothing but calls it
refuses (400, 404, 413, 422, 429): they are let through, and the first call it answers closes the breaker.

### ProviderOutOfRouting

A provider that was in routing this week has failed its health check (its models list) for 10 minutes,
and no call to its default model has succeeded between two checks. Calls go to the other providers.
When its list answers with an error, those only it can serve still go to it, and its breaker judges
them; when it does not answer, they get a 503 `no_provider_available`. When
`inferroute_provider_attempts_total` shows its calls succeeding, only the list is broken: a proxy that
does not pass `/models`, or a key that may not read it. When it gets no calls, try the list with its
key by hand; a 401 is the key ([rotate it](#provider-api-keys)). A provider taken away for good stops
the alert after a week. One that has never been healthy raises nothing: vLLM is always registered.

### MCPReplicaDown

A replica of an MCP tool has answered no call for 10 minutes, as at least one instance sees it, and the tool is in use
(called within the hour). There is no separate health check: `inferroute_mcp_replica_health` is how the instance's last
call to the replica went. Its calls go to the tool's other replicas; with none left they fail, and count in
CallerRequestsFailing. Check the replica. If the gauge is 0 on one instance only, look at that instance's network.

Once it works again the alert ends by itself on a tool that is called, within about 5 minutes, or 15 when its last
trial got no answer (5 more where every caller asks for a shorter deadline than the gateway's: such a call is a trial
only when no other came for 5 minutes). While other replicas answer, one call asks the unhealthy one first after
`INFERROUTE_MCP_CIRCUIT_BREAKER_COOLDOWN` (10 s), then after twice that, and so on up to 5 minutes. What such a trial
can cost its caller, in each gateway process:

| The replica | The caller of the trial | The next trial |
|---|---|---|
| cannot be reached, or turns the call away | waits for that (at most `INFERROUTE_UPSTREAM_CONNECT_TIMEOUT_S`, 10 s), then has the next replica's answer | after twice the last wait, at most 5 minutes |
| takes the call and drops it | a 502 `tool_may_have_run` | after 15 minutes |
| takes the call and hangs | a 504 `tool_may_have_run` at the end of its deadline (300 s, or what it asked for) | after 15 minutes; none while a call is still out on it |

So a replica that hangs costs up to four callers an hour their answer. Take such a one out (`DELETE
/v1/mcp/replicas/{replica_id}`). After the repair, register it again (`POST /v1/mcp/servers/register`): the process that
takes this gives it its share at once, where the next trial may be up to 15 minutes away. The others wait for theirs, or
for a restart.

The gateway's line `MCP replica … failed` says which fault it is: `ConnectionRefusedError`, `gaierror` (the host name
is unknown), `no answer in time`, `HTTP 401` or another status, `HTTP 200, an HTML page` (a login page), `failed to
parse json response`, `HTTP 307, a redirect` (one that leads to itself or to another host; register the address it
leads to), `server disconnected` or `ConnectionResetError` (it dropped the connection). Registering a server that fails
says the same in its reply.

### UsageRowsDropped

Billing rows were lost: Postgres refused them as invalid even after their text was made storable,
or Postgres was away and the outbox could not keep them (a full or read-only disk). The calls were
served and may have been billed by the provider; the usage log does not have them. Find the
"Usage row for request ... LOST" or "rejected by Postgres and dropped" log lines: they hold the reason and, after
"The row:", the row itself as JSON by column (tenant, key, model, tokens, cost, when; never the metadata or the
name the caller asked for). It is the only copy. Fix the cause (free the outbox volume if it is full), then insert the
rows into `usage_log`: `row_id` is unique there, so one inserted twice is refused and not billed twice.

The log does not last. `ops/deploy/compose.yml` keeps 2 GB of the gateway's: at about 700 bytes a call that is 2.9 million
calls, about 4 hours at the 200 calls a second one instance takes, and weeks at one a second. Replacing the
container (every deploy) deletes it, and on a full disk nothing new is written to it. So ship the log off the host if
these rows matter to you: with an agent that reads Docker's files, or one of Docker's own drivers (`syslog`, `fluentd`, `awslogs`,
`gcplogs`). A driver whose far end hangs stops reading, and the gateway bears that: such a row's line then waits in memory in a
place of its own, up to 8 MiB (about 10,000 rows), and is dropped only when 8 MiB of newer ones wait behind it. It is gone
when the process dies before the reader is back, so with [LogLinesLost](#loglineslost) firing beside this alert do not
restart the instance: mend the reader first. Leave the driver in Docker's default mode. With `mode: non-blocking` Docker
throws lines away by itself when its buffer is full, these too, and nobody counts them. A dropped row's cost is still counted in
`inferroute_cost_usd_total`, which is how to estimate what is missing from the bill.

### LogLinesLost

Nobody reads this process's stdout, or not fast enough: a write of log lines has waited for more than a minute, or lines were
dropped in the last half hour. Calls, health checks and scrapes go on, and so does a stop. Lines wait in memory, the newest 8 MiB
(some 5,000 calls), and the oldest are dropped first. Lines that are the only record of a usage row
([UsageRowsDropped](#usagerowsdropped)) have 8 MiB of their own and never make way for others.
`inferroute_log_lines_lost_total` counts what was dropped, `line="usage_row"` for those and `line="other"` for the rest;
`inferroute_log_write_stuck_seconds` is how long the write that runs now has waited.

1. What reads it? With Docker, the log driver (`docker inspect -f '{{.HostConfig.LogConfig}}' <container>`): a remote one
   (`syslog`, `fluentd`, `awslogs`, `gcplogs`) stops when its far end hangs, and `json-file` when the host's disk is full or
   very slow. Elsewhere, the agent on the pipe.
2. Mend that, and leave the process alone. What waits goes out by itself once somebody reads, and the first line then says how
   many are missing and from when to when. A restart loses all that waits: a stop gives a stuck reader 2 s.
3. `line="usage_row"` above 0: rows are lost for good, and `inferroute_usage_rows_dropped_total` is what is left of them. Their
   cost is in `inferroute_cost_usd_total`.

A process that was started with its stdout closed has nowhere to write, and counts every line as lost. A single line of more
than 8 MiB is dropped and counted, and the others stay. When a write was cut short (no memory, a stop with a stuck reader), half
a line or an empty one may stand before the line that says how many are missing: your log's reader should pass over it.

What can still be lost without a count: the lines of the last hundredth of a second when the process is killed (SIGKILL, out of
memory), and everything that waited when it is killed with a stuck reader. A line that the driver or the agent took and lost is
theirs. An error that nothing catches, a crash's too, is a log line like the others ("nothing caught this error"), so with a
stuck reader it may be lost as well: the exit code (1) is then all there is.

### UsageOutboxNotDraining

Usage rows have waited in an instance's local outbox for 10 minutes: Postgres refused them, or the
writer is not running. Every usage row goes through the outbox, normally for a fraction of a
second, so the alert reads the age of the oldest row
(`inferroute_usage_outbox_oldest_row_age_seconds`), not whether any waits. Check Postgres first
(InferRouteNotReady); the writer tries again every `INFERROUTE_USAGE_WRITER_RETRY_S` (5 s), and at
startup, so it resumes by itself once Postgres answers. If Postgres is fine and the age does not
fall, look for the writer's errors in the log. Do not delete the outbox files (the path itself and
those beside it, `.v2` and later: one per line format): they are the only copy of those rows.
The same goes for the `.attempts.` files: a call that a process died in waits there, counts in
this age and in the pending bytes, and is billed once Postgres answers. An attempt journal the disk
cannot read, or the gateway's user may not, is in neither, and [OutboxNotWritable](#outboxnotwritable) pages for it:
make the file readable for that user (on NFS, writable too). The next pass bills it, and on an
instance with nothing else to write no pass runs by itself: make one call through it, or restart it.
Before replacing the instance, make sure the new one mounts the same volume.

### OutboxNotWritable

This instance cannot write its usage outbox, or cannot read all of it (`inferroute_usage_outbox_writable` is 0). The log
says which:

- **No new row can be kept** (`could not keep the row`, `Could not write the attempt line`, `Usage outbox pass failed`): the
  folder or the outbox changed hands or rights, the disk turned read-only, or it refused the last row. Calls are served, and
  their rows go straight to Postgres. But a call the process is killed during is billed to nobody, and when Postgres goes away
  the instance is unready, and what it still serves is lost ([UsageRowsDropped](#usagerowsdropped)). So do not restart it
  first: that ends calls whose rows have nowhere to wait, and in keys mode the new process does not start.
- **A file an earlier process left cannot be read** (`was passed over`, `cannot be read`). All other rows are written. Those in
  the file are billed once it can be read, and nothing is lost while it lies there. While it is a `.replaying.` file or an older
  build's outbox, calls that dead processes left open wait too (their true rows may be in it), and a budget that has to be
  rebuilt is refused (503 `limits_unavailable`: a tenant with a cap that this Redis has never seen, or all of them after
  Redis lost its data), so do not leave it for the morning.

1. `ls -la` the folder, and look at the file the log names.
2. `Permission denied`: give the volume back to user 10001, with `-R` ([Volumes](#deploy-and-sizing)). `Read-only file
   system`: the disk had errors (`dmesg` on the host); move the instance to another volume, and keep the old one: rows may
   wait on it. `Input/output error` for one file: copy what can be read of it to another name, then `mv` the copy over the
   file (a pass must never find half a copy). A damaged line in it is dropped and logged; the other rows go in.
3. It ends without a restart: at the next scrape, or for a file that was passed over, once a pass has written it
   (`INFERROUTE_USAGE_WRITER_RETRY_S`, 5 s). The full disk is [OutboxDiskLow](#outboxdisklow), which comes before this one.

### OutboxDiskLow

The disk that keeps usage rows Postgres has not taken has less left than twice
`INFERROUTE_USAGE_OUTBOX_MIN_FREE_BYTES` (256 MiB, so 512 MiB), or cannot be read at all, which shows as 0 bytes. Nothing
is lost yet: below the setting itself an instance whose rows wait is not ready, and at 0, with a Postgres that does not
take rows, each call is served and its row is lost. An outbox volume that small when it is healthy fires this for good:
give it more, or lower the setting, which the alert reads from each instance
(`inferroute_usage_outbox_min_free_bytes`). At 0 there is no floor and no alert.

**HostDiskFilling** (a ticket, under 20% left for 15 minutes) and **HostDiskAlmostFull** (a page, under 10% for 5) say
the same of the whole disk of the one-host deployment, where the outbox, Postgres, the ledger Redis, the backups,
Prometheus and the logs lie together. They read node_exporter, and no other deployment has them.

1. `df -h` and `docker system df -v` on the host: what grew.
2. Safe to remove: images no container runs (`docker image prune -a`), and nightly dumps that a copy elsewhere has.
   Prometheus's history can go too, if you can do without it.
3. Never delete the outbox's files, or anything in the Postgres and ledger volumes, to make room.
4. When Postgres could not write, its rows wait in the outbox and go in by themselves afterwards. For rows that
   were lost, see [UsageRowsDropped](#usagerowsdropped).

### CallsInterrupted

A gateway process died while providers had calls of its tenants: a crash, an out-of-memory kill, or a
stop that did not wait for the drain. Those callers got no answer, and each call is billed at its bound
(`attempt:interrupted` rows, `cost_status` `unconfirmed`). It shows up when the next process starts on
the same outbox volume and reads the attempt journal, so look at what ended the process before it: the
container's exit code (137 is a kill), its memory limit, the last deploy's stop grace period
([Deploy and sizing](#deploy-and-sizing)). Once in a while after a host failure is expected; after
each deploy is a grace period that is too short.

A caller that only waited for another's identical call (request coalescing) held budget too, and has no row, since
nothing was billed for it. When its hold expires after 15 minutes (`INFERROUTE_BUDGET_RESERVATION_TTL_S`), it is
charged to the tenant's cap in full, because nobody is left to say that it cost nothing. That tenant has so much less
room until its day or month ends; its usage and its bill are right.

### CostUnknown

Calls to a model were billed at a price nobody knows: `cost_usd` was null on their replies, spend
metrics under-count them, and a capped tenant is refused that model. It also fires for the gateway's own calls (the
summary says "The gateway's own calls" and what for: `classifier`, `semantic_cache`, `shadow`), which no tenant is billed
for and no reply shows: look for their model in `usage_log`, `purpose = 'gateway_internal'`. Add the model's price to
`app/routing/pricing.py` and release; until then the usage rows carry the tokens, so the cost can
be worked out later. If the model has a price, the calls asked for a web search (`web_search_options`):
OpenAI charges for each search beside the tokens, and that fee is only on its bill.

### SpendPerHourHigh

Every tenant and the gateway's own calls together spent more than $50 in the last hour, at list prices. The
dashboard's "Spend per hour" panel has the two apart. The gateway's own (`inferroute_gateway_cost_usd_total`, by
`purpose`: `classifier`, `semantic_cache`, `shadow`) are billed to no tenant, and no cap stops them
unless `INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS` is on: for `shadow` turn the shadow traffic down, for the two
others turn the feature off. For the tenants', find which one on the dashboard's "Top tenants by spend" panel, and whether it is expected (a launch, a batch job).
If not, set or lower that tenant's cap (`PUT /v1/admin/tenants/{tenant}`) or revoke its key.
Tune the threshold to the deployment's normal hourly spend.

### LimitChecksFailingOpen

Rate-limit or token-quota checks are letting requests through uncounted, because Redis could not be
asked. No request path does this since package 7: a check Redis cannot answer is counted in the
process or refused (`inferroute_limit_checks_without_store_total` says which). So this firing means a
code path went back to it: tenants can exceed their limits meanwhile. Fix the ledger Redis (see
LedgerRedisBreakerOpen), then find the caller in the "fail-open" log line.

### BudgetStoreErrors

The budget ledger could not be reached: a capped tenant's call was refused (503
`limits_unavailable`, which meshloop retries after Retry-After), or a call's cost could not be
settled (`inferroute_budget_settle_failures_total`). The instance keeps each such hold and settles
it at its true cost once Redis answers; a refused call's hold is given back the same way. Only an
instance that stops first leaves holds behind: each is charged in full when it expires, so the cap
holds, and the tenant may be refused early. An uncapped tenant's spend is missing from the ledger
until the nightly reconcile raises it to `usage_log`. Fix the ledger Redis.

A counter that stays too high (the 402 or 429 names more than `usage_log` has) is lowered by hand:

```bash
python -m app.admin ledger reset acme --dry-run   # what Redis has, and what usage_log has
python -m app.admin ledger reset acme             # set them to usage_log plus the calls still running
```

It covers the tenant's and its active keys' dollars and tokens, for the day and the month, needs the
admin token, and leaves a `ledger.reset` entry in the audit log. Run it while Postgres takes usage
rows (no UsageOutboxNotDraining): a row still in an outbox is not counted. `usage_log` has no tokens
for a call no provider answered, so a reset or a rebuild leaves those out. If it says that a counter
was rebuilt or got an outage's tokens in the meantime, run it again: that counter was left as it was.

### LedgerRedisBreakerOpen

The ledger Redis failed several commands in a row, so the gateway stopped asking it for a few
seconds at a time. (It is the Redis or the network: timeouts of an instance that was short of CPU itself are
not counted here.) With the default settings every tenant's model calls now get 503
`limits_unavailable`: the token quota cannot be checked, and refuses. Tenants whose plan says
`quota_on_outage: "local"` and that have no USD cap are still served; rate limits count in each
process. Check the Redis server: memory, `maxclients`, the network. If it lost its data on a
restart, budgets and token quotas are rebuilt from `usage_log` on first use; rate buckets start
full. If Postgres is away at the same time, a budget refuses and a quota counts from what Redis has,
until `usage_log` can be read and the rows in the outbox can be written.

### CacheRedisBreakerOpen

The cache Redis has not answered an instance for 10 minutes. No call fails: every lookup misses, so
repeated questions go to the provider and are paid for again, and latency rises. Check that server as
for LedgerRedisBreakerOpen. If both fire it is one Redis, or one network: start with the ledger's.

### BudgetLedgerDrift

The nightly reconcile found the ledger more than $1 below `usage_log` and raised it to the log.
Some settles never reached Redis (BudgetStoreErrors would have fired), or Redis lost keys. The
ledger is right again; find out which happened, since a ledger below the log lets a capped tenant
spend past its cap until the reconcile.

### BudgetReconcileStale

No instance has finished the nightly reconcile for over 26 hours, so drift goes unnoticed. One
instance a night takes the lock and reconciles; it records the time in the ledger Redis
(`budget:reconcile:last_success`), and every instance exports the time it last read there (at
start, and each night it did not take the lock), so the alert takes the newest over the cluster.
Before any reconcile has finished, the clock starts when the first instance began waiting for one.
Look for the reconcile's log lines around `INFERROUTE_BUDGET_RECONCILE_HOUR_UTC` on each instance:
Postgres or Redis was down at that hour, or the query timed out. With
`INFERROUTE_BUDGET_RECONCILE_ENABLED` off everywhere the gauge is 0 and the alert stays quiet.

### TraceSpansLost

For 30 minutes an instance has lost over 10% of its trace spans: the collector refused them or did not
answer (`failed`), or the queue was full (`dropped`), in `inferroute_trace_spans_exported_total`. Calls,
bills and metrics are not affected. Check the collector at `INFERROUTE_OTLP_EXPORTER_ENDPOINT` (its
credentials, its own limits); the log has the exporter's error. Only `dropped`: more spans than it takes
in time, so lower `INFERROUTE_TRACE_SAMPLE_RATIO`.

### BackupStale

No Postgres backup has succeeded for over 26 hours, or Prometheus sees no backup metric at all.
Everything the gateway cannot lose is in Postgres, so this is the one ticket to clear the same day.
Look at the backup job's log (`docker compose ... logs backup`, or your cron's): "the backup failed"
is followed by pg_dump's reason (a password, a full disk, a pg_dump older than the server), or by "the dump holds no
usage_log": `BACKUP_DSN` names another database, or the gateway never made its tables. Run
`ops/backup/pg_backup.sh` by hand once it is fixed; the alert ends when its metric is scraped. When
dumps are there and the alert still fires, the way to Prometheus is broken: `BACKUP_METRICS_FILE`,
node_exporter's textfile collector, the scrape (a "warning: the backup is good, but ..." line in the
job's log names the file it could not write). If the Postgres host makes the backups itself and
you do not run this job, silence the alert for good and watch the host's own.

### BackupShrunk

The last backup is under half the size of the largest in seven days. It was read back whole, so it is a good dump of
something: the wrong database (`BACKUP_DSN`), one whose tables were dropped or emptied, or one that shrank for a reason
you know (`INFERROUTE_USAGE_RETENTION_DAYS` turned on, a big tenant deleted). See what is in it: `pg_restore --list <dump>` for
the tables, or a restore drill for the rows. When rows are gone, keep the older dumps: move them out of
`BACKUP_DIR` before `BACKUP_KEEP_DAYS` removes them, and see [Backups and restore](#backups-and-restore). When the smaller
size is right, silence the alert for a week; it then measures against the new size. The very first backups have
nothing to be measured against: run a restore drill after setting the job up.

## Rotating keys, tokens and secrets

As package 17 built it. Every rotation of a tenant key or a provisioning token is in the audit log
(`GET /v1/admin/audit`).

### Tenant API keys

`POST /v1/admin/keys/{key_id}/rotate` (or `python -m app.admin keys rotate <key_id>`) issues a
replacement with the same tenant, limits, models and scopes, printed once. The old key keeps
working for `INFERROUTE_KEY_ROTATION_GRACE_S` (24 h), then gets 401 `invalid_api_key`. For a leaked
key, rotate with `{"grace_s": 0}`: the old key ends at once (other instances see it within
`INFERROUTE_KEY_CACHE_TTL_S`, 30 s; one that cannot reach Postgres, within
`INFERROUTE_KEY_CACHE_STALE_S`, 10 minutes: restart it to end the key there now).
`POST /v1/admin/keys/{key_id}/revoke` ends a key with no replacement. A provisioning token
(distribution-os) may rotate and revoke the keys of its own
tenants.

### Provisioning tokens

Issue a new one (`POST /v1/admin/provisioning-tokens`, same `tenant_prefix` and scopes), give it to
distribution-os, then revoke the old one (`POST /v1/admin/provisioning-tokens/{token_id}/revoke`).
There is no grace period: revoke only after the client has switched.

### The admin, read-only admin and metrics tokens

These are settings (`INFERROUTE_ADMIN_TOKEN`, `INFERROUTE_ADMIN_READONLY_TOKEN`,
`INFERROUTE_METRICS_TOKEN`), each accepted in one value only. Set the new value in the secret store
and roll the instances; during the roll, old instances accept the old value and new ones the new.
For the metrics token, write the new value to Prometheus's credentials file (read on every scrape)
as soon as the first new instance is up: InferRouteDown may fire for the instances not yet rolled,
so roll quickly or silence it for the roll. A leaked admin token: rotate at once, then read the
audit log for what was done with it.

### Provider API keys

Create the new key at the provider, set it (`INFERROUTE_ANTHROPIC_API_KEY`, `..._OPENAI_...`,
`..._GROQ_...`), roll the instances, and revoke the old key at the provider once every instance
runs with the new one.

### The tenant secret: never rotate it

**It is refused at the start as empty or too short, and you have tenants?** Do not make it longer: that is a new secret, with
all that follows below. Keep the value as it is and set `INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT=true`: the ids stay the
same, and each start logs a warning. (Releases up to 2026-12-29 took any secret but the development default.) What you live
with: who guesses the secret, or knows that it is empty, can work out a tenant's id from its name, and so find that tenant in
metrics and logs. It opens no account. The ids providers are told are derived from it too: `INFERROUTE_UPSTREAM_ID_SECRET`,
long and random, gives those a key of their own, and nothing the gateway counts depends on them. If no key was ever issued, set
a long secret instead: there is nothing to keep.

`INFERROUTE_TENANT_ID_SECRET` derives every tenant's id. A new secret gives every tenant a new id,
so their budgets, quotas, usage history, documents and routing configs no longer belong to them,
and capped tenants start again from zero. Package 17 left stored tenant ids for later (its CHANGES
section lists what that takes); until they exist, set the secret once, before the first key is
issued, keep it in the secret store, and never change it. If it leaks, an attacker can work out a
tenant's id from its name, which grants no access by itself (every call still needs a key); plan
the stored-id work before any rotation.
