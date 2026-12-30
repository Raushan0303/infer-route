# Contributing to InferRoute

One page to get from a clone to a change that CI accepts. What the gateway does is in [README.md](README.md), running it in production in [OPERATIONS.md](OPERATIONS.md), and why each part is as it is in [CHANGES-agents-gateway.md](CHANGES-agents-gateway.md).

## Set up

```bash
make venv        # .venv from the hashed locks, and the meshloop commit CI pins (Python 3.11+, GitHub)
make help        # every target
```

To run the gateway itself: [Quick Start](README.md#quick-start).

## Run the tests

```bash
make test                                        # no services needed: what wants Redis or Postgres skips
.venv/bin/python -m pytest -q tests/budget       # one folder while you work
make test-services TEST_ENV=~/ir-test.env        # with services: a test that skips fails
make ci TEST_ENV=~/ir-test.env                   # what CI runs on a pull request
```

`TEST_ENV` is a file that names throwaway servers. Tests delete keys and create databases there, so never name one that anything else uses:

```bash
docker run -d --name ir-test-redis -p 127.0.0.1:6390:6379 redis:7
docker run -d --name ir-test-pgvector -p 127.0.0.1:5477:5432 -e POSTGRES_HOST_AUTH_METHOD=trust pgvector/pgvector:pg16
docker run -d --name ir-test-pg -p 127.0.0.1:5478:5432 -e POSTGRES_HOST_AUTH_METHOD=trust postgres:16
cat > ~/ir-test.env <<'END'
INFERROUTE_TEST_REDIS_URL=redis://127.0.0.1:6390/0
INFERROUTE_TEST_REDIS_FLUSHABLE=1
INFERROUTE_TEST_POSTGRES_DSN=postgresql://postgres@127.0.0.1:5477/postgres
INFERROUTE_TEST_POSTGRES_PLAIN_DSN=postgresql://postgres@127.0.0.1:5478/postgres
END
```

No test reaches the network or a paid provider: `tests/conftest.py` lets only loopback connect. A test says what a caller, an operator or a bill would see, and does not depend on a fast machine: wait for an event or use a fake clock (`tests/fake_clock.py`, `tests/virtual_time.py`), not a time limit.

## Lint

`make lint` runs actionlint, ruff and mypy. mypy fails only on errors that are not in `ci/mypy-baseline.txt`; after fixing one, run `.venv/bin/python ci/mypy_baseline.py --write`.

## The mutation gate

Each night `ci/mutate.py` plants one small bug at a time in the code that decides who is billed, refused or served, and checks that a test fails. At least 90% must be caught, and each one that is not needs a reason in `tests/mutation/equivalent.json`. After a change to one of its `TARGETS`:

```bash
set -a; . ~/ir-test.env; set +a
.venv/bin/python ci/mutate.py --only app/budget/hold.py --workers 4 --report /tmp/hold.json
.venv/bin/python ci/mutate.py --only app/budget/hold.py --again /tmp/hold.json   # only its survivors, after a new test
```

For a survivor, write the test. List it as equivalent only when nobody could see the difference, never because the test is hard to write.

## Where things live

| Folder | What is in it |
|---|---|
| `app/main.py`, `app/serve.py` | The app and what it wires at start; the production entrypoint |
| `app/gateway/` | The HTTP side: `routes.py`, request and response shapes, streaming, errors, tenancy, usage rows and their outbox |
| `app/adapters/` | One file per provider's wire format; `base.py` is the interface |
| `app/routing/`, `app/resilience/` | Which provider gets the call, and prices; failover, breakers, deadlines, in-flight limits |
| `app/budget/`, `app/ratelimit/` | USD budgets; token quotas and rate limits (the counts are kept by Lua scripts in Redis) |
| `app/auth/`, `app/admin/` | Keys and plans; the admin CLI |
| `app/cache/`, `app/rag/`, `app/mcp/` | Exact and semantic cache; document search; the tool gateway |
| `app/core/` | Settings (`config.py`), Postgres and its migrations, the Redis clients |
| `tests/` | The same folders, and `chaos/` (every row of the README's error and outage tables), `contract/` (meshloop), `smoke/` (nightly) |
| `ops/`, `ci/`, `benchmarks/` | Deployment, alerts and backups; CI's own tools; the measurements |

## Before you send a change

- A bug fix has a test that fails without it.
- A new setting goes in `app/core/config.py` with what it does. A removed one goes in `RETIRED_SETTINGS` there, so that an old env file still starts, with a warning.
- A change a caller will notice goes under "What an existing caller will notice" in [CHANGES-agents-gateway.md](CHANGES-agents-gateway.md#what-an-existing-caller-will-notice-changed-on-purpose), and its reasons in a section of their own.
- After a change to the wire made on purpose, `make golden` records the replies meshloop's tests read.
- No secrets in the tree: `make secret-scan`.
