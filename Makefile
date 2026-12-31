.PHONY: help venv meshloop lock check-lock lint check-alerts test test-services test-ci ci dev infra gateway serve stop clean \
	test-routing test-cache test-resilience test-ratelimit test-rag test-mcp test-chaos test-nightly test-load figures mutate golden smoke-image smoke-deploy \
	audit secret-scan

# bash, not /bin/sh (dash on Ubuntu has no `source`), and a recipe stops at its first failing command.
SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c

VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
UV ?= uv
# The actionlint binary the actionlint-py package (requirements-lint.lock) installs next to this
# Python's scripts.
ACTIONLINT ?= $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/actionlint
# An env file that names the test services (INFERROUTE_TEST_REDIS_URL, INFERROUTE_TEST_POSTGRES_DSN,
# INFERROUTE_TEST_POSTGRES_PLAIN_DSN): throwaway servers only (tests/redis_server.py,
# tests/postgres_server.py). It is read with `set -a; . file`, never printed.
TEST_ENV ?=
# A meshloop source folder (agent-mesh's src/) to test against instead of the installed meshloop.
MESHLOOP_SRC ?=
# The meshloop commit CI tests against, read from the workflow so that there is one pin.
MESHLOOP_SPEC ?= $(shell sed -n 's/^ *MESHLOOP_SPEC: "\(.*\)"$$/\1/p' .github/workflows/ci.yml)
# The locks `make check-lock` holds this environment to. CI's test job installs only the dev lock
# and passes LOCKS=requirements-dev.lock; the lint job and a developer's .venv have both.
LOCKS ?= requirements-dev.lock requirements-lint.lock

define load_test_env
if [ -n "$(TEST_ENV)" ]; then set -a; . "$(TEST_ENV)"; set +a; fi
endef

define use_meshloop_src
if [ -n "$(MESHLOOP_SRC)" ]; then export PYTHONPATH="$(MESHLOOP_SRC)$${PYTHONPATH:+:$$PYTHONPATH}"; fi
endef

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

venv: ## Create .venv with the locked dependencies and the meshloop commit CI pins (needs GitHub)
	@if [ ! -x "$(PYTHON)" ]; then python3 -m venv "$(VENV)"; fi
	@$(PYTHON) -m pip --version >/dev/null 2>&1 || $(PYTHON) -m ensurepip --upgrade  # a uv-made venv has no pip
	$(PYTHON) -m pip install --require-hashes -r requirements-dev.lock -r requirements-lint.lock
	$(MAKE) meshloop

# --no-deps, as in CI: meshloop's own dependencies come from the lock.
meshloop: ## Install the meshloop commit CI pins (tests/contract runs real meshloop agents)
	$(PYTHON) -m pip install --no-deps --force-reinstall "$(MESHLOOP_SPEC)"

lock: ## Compile requirements*.txt into the lock files, with hashes, for Python 3.11 and later (needs uv)
	$(UV) pip compile requirements.txt --universal --python-version 3.11 --generate-hashes \
		--custom-compile-command "make lock" -o requirements.lock
	$(UV) pip compile requirements-dev.txt --universal --python-version 3.11 --generate-hashes \
		--constraint requirements.lock --custom-compile-command "make lock" -o requirements-dev.lock
	$(UV) pip compile requirements-lint.txt --universal --python-version 3.11 --generate-hashes \
		--constraint requirements-dev.lock --custom-compile-command "make lock" -o requirements-lint.lock

check-lock: ## Fail unless this environment has exactly the versions the locks (LOCKS=) pin
	$(PYTHON) ci/check_lock.py $(LOCKS)

# actionlint's shellcheck and pyflakes passes are off: CI's runner has shellcheck and a laptop
# may not, and the same workflow must get the same verdict in both places.
lint: ## actionlint on the workflow, ruff, and mypy against its baseline (ci/mypy-baseline.txt)
	$(ACTIONLINT) -shellcheck= -pyflakes= .github/workflows/ci.yml .github/workflows/nightly.yml
	$(PYTHON) -m ruff check --no-cache .
	$(PYTHON) ci/mypy_baseline.py

# pip-audit reads the locks as they are: it installs none of what they name. pipx gives it an environment
# of its own, so its packages are in no lock and no other job.
PIP_AUDIT ?= pipx run --spec pip-audit==2.9.0 pip-audit

audit: ## Known vulnerabilities in the lock files (needs pipx and the network)
	for lock in requirements.lock requirements-dev.lock requirements-lint.lock; do \
		$(PIP_AUDIT) --require-hashes --disable-pip -r "$$lock"; \
	done

secret-scan: ## Credentials in the tracked files and in the whole history (ci/secret_scan.py)
	$(PYTHON) ci/secret_scan.py
	$(PYTHON) ci/secret_scan.py --history

# promtool from a Prometheus release (ci/install_promtool.sh fetches the one CI uses).
PROMTOOL ?= promtool

check-alerts: ## Check the alert rules and run their unit tests with promtool (ops/prometheus/)
	$(PROMTOOL) check rules ops/prometheus/alerts.yml
	$(PROMTOOL) test rules ops/prometheus/*.test.yml

test: ## Run the test suite; the Redis, Postgres and meshloop tests skip when theirs is missing
	@$(use_meshloop_src); $(PYTHON) -m pytest tests/ -q

test-services: ## Run the test suite with the services TEST_ENV names; a missing one fails
	@$(load_test_env); $(use_meshloop_src); export INFERROUTE_TEST_REQUIRE_SERVICES=1; \
	$(PYTHON) -m pytest tests/ -q -rs

test-ci: ## CI's test step: every service and meshloop required (services from CI's job env, or TEST_ENV)
	@$(load_test_env); $(use_meshloop_src); \
	export INFERROUTE_TEST_REQUIRE_SERVICES=1 INFERROUTE_REQUIRE_MESHLOOP=1 INFERROUTE_TRACING_ENABLED=false; \
	$(PYTHON) -c 'import meshloop; print("meshloop", meshloop.__version__, "imported from", meshloop.__file__)'; \
	$(PYTHON) -m pytest tests/ -q -rs

ci: check-lock lint check-alerts test-ci ## The steps of .github/workflows/ci.yml after its installs, in its order, here

test-chaos: ## The chaos suite: every row of README's error and outage tables, on the assembled app (tests/chaos)
	@$(load_test_env); $(PYTHON) -m pytest tests/chaos -q -rs

test-nightly: ## The nightly tests: two gateway processes on shared stores, load, and an upgrade from HEAD~1 (tests/smoke)
	@$(load_test_env); export INFERROUTE_TEST_NIGHTLY=1 INFERROUTE_TEST_REQUIRE_SERVICES=1; \
	$(PYTHON) -m pytest tests/smoke -q -rs

test-load: ## The load tests alone (full pools, a stopped disk, 400 in flight, streams, CPU per call and chunk); LOAD_TEST_RECORD=1 records the CPU figures
	@$(load_test_env); export INFERROUTE_TEST_NIGHTLY=1 INFERROUTE_TEST_REQUIRE_SERVICES=1; \
	$(PYTHON) -m pytest tests/smoke/test_load.py tests/smoke/test_busy_gateway.py tests/smoke/test_stream_load.py -q -rs

figures: ## The latency and capacity figures README and OPERATIONS.md publish, on a quiet machine (benchmarks/gateway_figures.py)
	@$(load_test_env); $(PYTHON) -m benchmarks.gateway_figures

smoke-image: ## Build the production image and prove it runs, with a fake provider (needs docker; ops/smoke_image.sh)
	ops/smoke_image.sh

smoke-deploy: ## Start all of ops/deploy/compose.yml and prove its monitoring, backup and alerts work, about 12 minutes (needs docker; ops/smoke_deploy.py)
	$(PYTHON) ops/smoke_deploy.py

mutate: ## Mutation testing (ci/mutate.py): 90% killed, every survivor listed; SHARD=2/6 runs the second of six parts
	@$(load_test_env); $(PYTHON) ci/mutate.py $(if $(SHARD),--shard $(SHARD)) --report mutation-report.json

golden: ## Record the golden replies meshloop's tests read again (tests/contract/golden), after a wire change
	$(PYTHON) -m tests.contract.golden --write

test-routing: ## Run only routing tests
	$(PYTHON) -m pytest tests/routing/ -v

test-cache: ## Run only cache tests
	$(PYTHON) -m pytest tests/cache/ -v

test-resilience: ## Run only resilience tests (circuit breaker, failover)
	$(PYTHON) -m pytest tests/resilience/ -v

test-ratelimit: ## Run only rate limiting tests
	$(PYTHON) -m pytest tests/ratelimit/ -v

test-rag: ## Run only RAG tests
	$(PYTHON) -m pytest tests/rag/ -v

test-mcp: ## Run only MCP gateway tests
	$(PYTHON) -m pytest tests/mcp/ -v

infra: ## Start Redis + Postgres + Prometheus + Grafana via docker-compose
	docker compose up -d
	@echo ""
	@echo "Infrastructure started:"
	@echo "  Redis:        localhost:6379 (Insight UI at :8001)"
	@echo "  Postgres:     localhost:5432"
	@echo "  Prometheus:   http://localhost:9090"
	@echo "  Grafana:      http://localhost:3000"

gateway: ## Start the development gateway, reloading on file changes (INFERROUTE_GATEWAY_HOST:INFERROUTE_GATEWAY_PORT, default 127.0.0.1:8070)
	$(PYTHON) server.py

serve: ## Start the gateway as production does (python -m app.serve: no reloader, one worker, bounded shutdown)
	$(PYTHON) -m app.serve

dev: ## Start everything — infra + gateway
	@echo "Run each in a separate terminal:"
	@echo "  Terminal 1: make infra"
	@echo "  Terminal 2: make gateway"
	@echo ""
	@echo "Then: curl http://localhost:8070/v1/health"

stop: ## Stop docker infrastructure
	docker compose down

clean: ## Stop and remove docker volumes
	docker compose down -v
