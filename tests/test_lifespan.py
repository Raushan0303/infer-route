"""app/main.py's lifespan as production runs it: with provider keys set.

Each hosted provider is registered only when its key is set, so no other
suite runs this wiring: a provider registered with the wrong catalog, alias
map or options would pass every other test. The keys here are fakes, the
network guard in tests/conftest.py keeps every provider unreachable, and
nothing is sent to one: routes are planned, never called.
"""
import asyncio
import logging
import time

import pytest
from fastapi.testclient import TestClient

from app.core import open_files
from app.core.config import settings
from app.gateway import usage_writer
from app.gateway.embeddings import ObservedEmbeddings
from app.gateway.models import InferRouteRequest
from app.main import _shutdown, app
from app.observability.metrics import dependency_up
from tests.gateway.test_attempt_journal import PostgresAwayAtFirst, _attempt, _dead_journal


@pytest.fixture
def production_keys(monkeypatch):
    for name, value in {
        "anthropic_api_key": "sk-ant-test-wiring", "anthropic_cheap_model": "claude-haiku-5-5",
        "openai_api_key": "sk-test-wiring", "groq_api_key": "gsk-test-wiring",
        "health_check_interval_s": 3600.0,  # one probe at startup, refused by the guard
    }.items():
        monkeypatch.setattr(settings, name, value)


@pytest.fixture
def client(production_keys):
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # The guard refused each startup probe, and a provider no probe has
        # passed is out of routing (RR-12). These tests check the wiring, so
        # each provider is taken as up, as a passing probe would leave it.
        for provider in app.state.registry.get_all():
            app.state.registry.mark_healthy(provider.provider_id)
        yield client


def registered() -> dict:
    return {p.provider_id: p for p in app.state.registry.get_all()}


def request_for(model: str) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": model, "messages": [{"role": "user", "content": "hi"}]})


def test_every_provider_with_a_key_is_registered_with_its_catalog(client):
    providers = registered()
    assert set(providers) == {"openai", "groq", "anthropic", "anthropic-cheap", "vllm"}
    assert providers["openai"].model_patterns == ("gpt-*", "chatgpt-*", "o1*", "o3*", "o4*")
    assert providers["groq"].model_patterns == (
        "llama-*", "meta-llama/*", "openai/gpt-oss-*", "qwen/*", "moonshotai/*", "gemma2-*")
    assert providers["anthropic"].model_patterns == providers["anthropic-cheap"].model_patterns == ("claude-*",)


@pytest.mark.parametrize("model, served_by", [
    ("gpt-4o", {"openai"}),
    ("llama-3.3-70b-versatile", {"groq"}),
    ("claude-opus-5-5", {"anthropic", "anthropic-cheap"}),
    ("email-classifier:latest", {"vllm"}),
])
def test_a_pinned_model_routes_only_to_the_providers_that_serve_it(client, model, served_by):
    plan = client.portal.call(app.state.routing_service.plan, request_for(model))
    assert {p.provider_id for p in plan.providers} == served_by


def test_every_rag_embedding_goes_through_the_attempt_observer(client):
    embeddings = app.state.rag_embedding  # /v1/embeddings and the RAG upsert
    assert isinstance(embeddings, ObservedEmbeddings)
    assert app.state.rag_service._retriever._embedding_service is embeddings  # /v1/rag/query and a chat's retrieval


def test_auto_reaches_each_provider_as_its_own_default_model(client):
    providers = registered()
    expected = {"openai": "gpt-4o-mini", "groq": "llama-3.3-70b-versatile", "anthropic": "claude-sonnet-5-5",
                "anthropic-cheap": "claude-haiku-5-5", "vllm": "email-classifier:latest"}
    for provider_id, model in expected.items():
        assert providers[provider_id].adapter.resolve_model("auto") == model, provider_id


def test_the_claude_adapters_get_the_production_options(client):
    for provider_id in ("anthropic", "anthropic-cheap"):
        adapter = registered()[provider_id].adapter
        params, _ = adapter.build_params(request_for("claude-opus-5-5"))
        assert params["cache_control"] == {"type": "ephemeral"}  # prompt caching on
        assert params["fallbacks"] == "default"  # refusal fallbacks on
        assert params["max_tokens"] == 16000  # not the old 4096 cut-off
        assert adapter._client.max_retries == 0  # the gateway's failover retries, not the SDK


def test_openai_gets_the_output_cap_its_reasoning_models_accept(client):
    providers = registered()
    assert providers["openai"].adapter._output_cap_field == "max_completion_tokens"
    assert providers["groq"].adapter._output_cap_field == "max_tokens"


def test_only_openai_is_sent_openais_own_fields(client):
    # G8: OpenAI gets service_tier and safety_identifier; Groq, which speaks the API but is not OpenAI, does not.
    for provider_id, forwarded in (("openai", True), ("groq", False)):
        request = request_for(registered()[provider_id].default_model).model_copy(
            update={"service_tier": "default", "safety_identifier": "user-1"})
        payload = registered()[provider_id].adapter.payload_for(request)
        assert ("service_tier" in payload, "safety_identifier" in payload) == (forwarded, forwarded), provider_id


def test_openai_and_groq_enforce_the_output_cap_the_budget_bound_assumes(client):
    # MON-10: the bound holds budget_assumed_output_tokens of output for a
    # request without max_tokens; the provider must be told the same cap.
    from app.budget.estimate import output_token_bound
    for provider_id, field in (("openai", "max_completion_tokens"), ("groq", "max_tokens")):
        adapter = registered()[provider_id].adapter
        request = request_for(registered()[provider_id].default_model)
        bound = output_token_bound(request, adapter, settings.budget_assumed_output_tokens)
        assert adapter.payload_for(request)[field] == bound == settings.budget_assumed_output_tokens, provider_id


def test_every_redis_user_waits_for_a_free_connection(monkeypatch, production_keys):
    # redis-py's default pool raised at once past 100 connections, and the
    # rate limit and the quota failed open on it (tests/ratelimit/test_gateway_redis_pool.py).
    from redis.asyncio import BlockingConnectionPool
    monkeypatch.setattr(settings, "budget_enabled", True)  # off for the other suites (tests/conftest.py)
    with TestClient(app, base_url="http://127.0.0.1"):
        state = app.state
        users = {"rate limiter": state.rate_limiter._redis, "quota": state.quota_enforcer._redis,
                 "budget ledger": state.budget_ledger._redis, "cache": state.redis,
                 "classifier cache": state.registry.strategy_instance._classifier._redis}
    for name, redis in users.items():
        assert isinstance(redis.connection_pool, BlockingConnectionPool), name
        assert redis.connection_pool.max_connections == settings.redis_max_connections, name


def test_money_and_caches_have_clients_of_their_own(monkeypatch, production_keys):
    # One client served the ledger, the quotas, the rate limits and every
    # cache (PERF-06): a burst of cache traffic took the connections a cap is
    # checked with, and the ledger could not have a Redis of its own.
    monkeypatch.setattr(settings, "budget_enabled", True)
    monkeypatch.setattr(settings, "ledger_redis_url", "redis://127.0.0.1:2/3")
    with TestClient(app, base_url="http://127.0.0.1"):
        state = app.state
        money = {state.rate_limiter._redis, state.quota_enforcer._redis, state.budget_ledger._redis}
        cache, classifier = state.redis, state.registry.strategy_instance._classifier._redis
    assert len(money) == 1 and money != {cache} and cache is not classifier
    ledger = money.pop()
    assert ledger.connection_pool.connection_kwargs["port"] == 2 and ledger.connection_pool.connection_kwargs["db"] == 3
    assert cache.connection_pool.breaker is not ledger.connection_pool.breaker
    # The cache and the classifier's cache share the gateway's Redis, so they share its breaker (SK-P21-2).
    assert (ledger.connection_pool.breaker.name, cache.connection_pool.breaker.name) == ("ledger", "classifier, cache")


def test_shutdown_with_mcp_off_runs_every_step(monkeypatch, production_keys):
    # mcp_gateway was only assigned when MCP was on: shutdown raised NameError
    # at its first line and skipped every close after it.
    monkeypatch.setattr(settings, "mcp_enabled", False)
    with TestClient(app, base_url="http://127.0.0.1"):
        checker = app.state.health_checker
    assert not checker._running


@pytest.mark.asyncio
async def test_a_failing_shutdown_step_does_not_skip_the_ones_after_it(caplog):
    ran = []

    async def close_pool():
        ran.append("postgres")

    def close_redis():
        raise ConnectionError("redis went away")

    with caplog.at_level(logging.WARNING, logger="inferroute"):
        await _shutdown([("Redis", close_redis), ("absent", None),
                         ("tracing flush", lambda: ran.append("flush")), ("Postgres", close_pool)])
    assert ran == ["flush", "postgres"]
    assert "'Redis' failed" in caplog.text and "redis went away" in caplog.text


def test_a_passing_health_probe_leaves_a_cooled_breaker_to_its_few_test_calls(client, monkeypatch):
    # A models-list probe passes while chat calls fail or hang (overload).
    # When it closed a breaker whose cooldown had just ended, every call went
    # to such a provider, where the breaker lets a few test calls through.
    checker = app.state.health_checker
    breaker = app.state.routing_service._circuit_breakers["openai"]
    now = [1_000.0]
    monkeypatch.setattr(breaker, "_clock", lambda: now[0])

    async def passing(provider) -> bool:
        return True

    monkeypatch.setattr(checker, "_probe", passing)

    async def opened_cooled_and_probed() -> list[bool]:
        for _ in range(settings.circuit_breaker_failure_threshold):
            await breaker.record_failure()
        now[0] += settings.circuit_breaker_cooldown_seconds
        await checker.check_once()
        return [await breaker.can_execute() for _ in range(5)]

    assert client.portal.call(opened_cooled_and_probed) == [True, True, True, False, False]


def test_every_provider_adapter_gets_the_upstream_timeouts_from_the_settings(production_keys, monkeypatch):
    # They were hard-coded (10 s to connect, 120 s of silence): an operator could not shorten either.
    monkeypatch.setattr(settings, "upstream_connect_timeout_s", 3.0)
    monkeypatch.setattr(settings, "upstream_read_timeout_s", 45.0)
    with TestClient(app, base_url="http://127.0.0.1"):
        for provider_id, provider in registered().items():
            timeout = provider.adapter._client.timeout
            assert (timeout.connect, timeout.read) == (3.0, 45.0), provider_id


def test_shutdown_drains_the_streams_still_finishing_before_anything_they_settle_through_closes(
        monkeypatch, production_keys):
    # Package 6: a stream whose client left is finished in the background; it needs its provider
    # client, the ledger Redis and the usage store to settle, so it is drained before any of them closes.
    from app import main
    order = []

    async def drain(grace_s):
        order.append(("drain", grace_s))

    monkeypatch.setattr(main, "drain_finishing_streams", drain)
    monkeypatch.setattr(settings, "finishing_streams_grace_s", 7.0)
    with TestClient(app, base_url="http://127.0.0.1"):
        close = app.state.routing_service.close

        async def close_providers():
            order.append("provider clients")
            await close()

        monkeypatch.setattr(app.state.routing_service, "close", close_providers)
    assert order == [("drain", 7.0), "provider clients"]


def test_the_drain_of_finishing_streams_gets_its_grace_beyond_a_step_s_limit(monkeypatch, production_keys):
    # Both default to 10 s: cut off at the step's limit, the drain could not settle the streams it ended.
    from app import main
    ended = []

    async def drain(grace_s):
        await asyncio.sleep(grace_s + 0.1)  # the grace runs out, then the streams left are ended and settled
        ended.append(grace_s)

    monkeypatch.setattr(main, "drain_finishing_streams", drain)
    monkeypatch.setattr(settings, "finishing_streams_grace_s", 0.4)
    monkeypatch.setattr(settings, "shutdown_step_timeout_s", 0.4)
    with TestClient(app, base_url="http://127.0.0.1"):
        pass
    assert ended == [0.4]


def test_a_start_with_postgres_away_still_bills_what_an_earlier_process_left(production_keys, monkeypatch):
    """The replay started only when Postgres answered at startup: an idle instance never billed it (RUN-P6)."""
    db = PostgresAwayAtFirst()
    monkeypatch.setattr(usage_writer, "db", db)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 0.01)
    journal = _dead_journal(usage_writer._outbox, _attempt())

    with TestClient(app, base_url="http://127.0.0.1"):
        assert app.state.db is None and journal.exists()  # Postgres did not answer, and nothing is lost
        db.up = True
        for _ in range(3000):  # the gateway's loop runs in a thread of its own
            if not journal.exists():
                break
            time.sleep(0.01)
    assert [row[8] for row in db.rows] == ["attempt:interrupted"]


def test_the_dependencies_are_checked_though_nobody_asks_for_readiness(production_keys):
    """The shipped deployment asks only liveness and /metrics, so InferRouteNotReady had no series to read (RUN-N6)."""
    dependency_up.clear()
    with TestClient(app, base_url="http://127.0.0.1") as client:
        checks = {check.name for check in app.state.readiness.checks}
        assert {"postgres", "schema"} <= checks
        deadline = time.monotonic() + 30
        while (seen := {name for name in checks
                        if f'inferroute_dependency_up{{dependency="{name}"}}' in client.get("/metrics").text}) != checks:
            assert time.monotonic() < deadline, f"no series for {checks - seen}"
            time.sleep(0.05)
        watch = app.state.readiness_watch
        assert not watch.done()
    assert watch.cancelled()


def test_the_limit_on_open_files_is_raised_at_the_start_and_shortages_are_looked_for(production_keys, monkeypatch):
    begun, looks = [], []
    monkeypatch.setattr(open_files, "begin", begun.append)
    monkeypatch.setattr(open_files, "LOOK_EVERY_S", 0.001)
    monkeypatch.setattr(open_files, "room_for_a_call", lambda: looks.append(1) or True)
    with TestClient(app, base_url="http://127.0.0.1"):
        until = time.monotonic() + 30
        while not looks and time.monotonic() < until:
            time.sleep(0.01)
    assert begun == [settings] and looks


def test_the_event_loop_s_delay_is_measured_while_the_app_runs(production_keys):
    """InferRouteLateLoop reads it, and an instance that is short of CPU has no caller who would measure it (RUN-R1)."""
    def looks(client) -> float:
        line = next(line for line in client.get("/metrics").text.splitlines()
                    if line.startswith("inferroute_event_loop_delay_seconds_count"))
        return float(line.split()[-1])

    with TestClient(app, base_url="http://127.0.0.1") as client:
        before, deadline = looks(client), time.monotonic() + 30
        while looks(client) < before + 2:
            assert time.monotonic() < deadline, "nobody measures it"
            time.sleep(0.05)
        watch = app.state.loop_watch
    assert watch.cancelled()
