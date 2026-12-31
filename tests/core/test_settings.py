"""Settings that cannot mean what they say are refused at startup (OP-10), and what was hard-coded can be set."""
import logging

import pytest
from pydantic import ValidationError

from app.core import database
from app.core.config import (
    RETIRED_SETTINGS,
    Settings,
    UnknownSettings,
    check_setting_names,
    unknown_setting_names,
)
from app.core.database import Database


def defaults(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_a_misspelt_setting_stops_the_start_and_names_the_one_it_meant():
    # INFERROUTE_BUDGET_DEFAULT_MONTLY_USD=5 used to leave every tenant uncapped, in silence.
    with pytest.raises(UnknownSettings) as refused:
        check_setting_names(defaults(), {"INFERROUTE_BUDGET_DEFAULT_MONTLY_USD": "5"})
    assert "INFERROUTE_BUDGET_DEFAULT_MONTLY_USD (did you mean INFERROUTE_BUDGET_DEFAULT_MONTHLY_USD?)" in \
        str(refused.value)


def test_a_misspelt_setting_is_only_logged_when_the_operator_says_so(caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    check_setting_names(defaults(unknown_settings="warn"), {"INFERROUTE_RATE_LIMIT_CAPACTY": "5"})
    assert "INFERROUTE_RATE_LIMIT_CAPACTY" in caplog.text


def test_only_inferroute_names_that_set_nothing_count():
    environ = {"INFERROUTE_REDIS_URL": "redis://x", "inferroute_redis_url": "redis://x",  # case-insensitive
               "INFERROUTE_TEST_REDIS_URL": "redis://y", "INFERROUTE_REQUIRE_MESHLOOP": "1", "INFERROUTE_BENCH_PORT": "8079",  # the test harness's, the benchmark's
               "PATH": "/bin", "INFERROUTE_NOT_A_SETTING": "1"}
    assert unknown_setting_names(environ) == ["INFERROUTE_NOT_A_SETTING"]


def test_a_client_s_names_for_the_gateway_do_not_stop_it():
    # README's quick start exports INFERROUTE_API_KEY, and meshloop's inferroute preset reads it:
    # a gateway sharing that shell (or a compose env) refused to start, pointing at INFERROUTE_GROQ_API_KEY.
    environ = {"INFERROUTE_API_KEY": "ir_x", "INFERROUTE_BASE_URL": "http://gateway:8070/v1",
               "INFERROUTE_API_KEYS": "1"}  # exact names only: a near miss is still reported
    assert unknown_setting_names(environ) == ["INFERROUTE_API_KEYS"]


def test_a_retired_setting_starts_with_a_warning_that_it_does_nothing(caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    check_setting_names(defaults(fair_queue_enabled=False), {"INFERROUTE_FAIR_QUEUE_ENABLED": "false"})
    assert "INFERROUTE_FAIR_QUEUE_ENABLED is set but has no effect" in caplog.text
    assert set(RETIRED_SETTINGS) == {"default_strategy", "fair_queue_enabled", "eval_sample_rate", "mcp_health_check_interval",
                                     "langsmith_api_key", "langsmith_project", "langsmith_endpoint"}


@pytest.mark.parametrize("values", [
    {"budget_default_monthly_usd": -5},
    {"budget_default_daily_usd": -0.01},
    {"rate_limit_capacity": -1},
    {"budget_reservation_ttl_s": 0},
    {"cache_similarity_threshold": 7},
    {"vllm_routing_policy": "bogus"},
    {"tracing_service": "zipkin"},
    {"rag_embedding_dim": 768},  # the column is vector(1536)
    {"rag_embedding_model": "x'; DROP TABLE usage_log; --"},  # it becomes a column default
    {"quota_daily_token_limit": 0},
    {"gateway_port": 70000},
    {"upstream_read_timeout_s": 0},
    {"postgres_connect_timeout_s": -1},
], ids=lambda values: next(iter(values)))
def test_a_value_that_cannot_mean_what_it_says_is_refused(values):
    with pytest.raises(ValidationError):
        defaults(**values)


def test_the_settings_class_uses_pydantic_s_current_configuration():
    # The class-based Config is deprecated and goes in pydantic V3.
    assert "Config" not in vars(Settings)
    assert Settings.model_config["env_prefix"] == "INFERROUTE_"


@pytest.mark.asyncio
async def test_the_postgres_timeouts_come_from_the_settings(monkeypatch):
    seen = {}

    async def create_pool(**kwargs):
        seen.update(kwargs)
        raise OSError("refused")

    monkeypatch.setattr(database.asyncpg, "create_pool", create_pool)
    monkeypatch.setattr(database.settings, "postgres_connect_timeout_s", 3.5)
    monkeypatch.setattr(database.settings, "postgres_command_timeout_s", 12.0)
    with pytest.raises(OSError):
        await Database().connect("postgresql://db.internal/inferroute")
    # asyncpg's own connect timeout is 60 s: a host that drops packets held a start for a minute.
    assert (seen["timeout"], seen["command_timeout"]) == (3.5, 12.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, smallest, largest", [(10, 2, 10), (40, 2, 40), (1, 1, 1)])
async def test_the_postgres_pool_follows_its_size_setting_also_when_it_reconnects(monkeypatch, setting, smallest, largest):
    opened = []

    async def create_pool(**kwargs):
        opened.append((kwargs["min_size"], kwargs["max_size"]))
        return object()

    monkeypatch.setattr(database.asyncpg, "create_pool", create_pool)
    monkeypatch.setattr(database.settings, "postgres_pool_max_size", setting)
    await Database().connect()
    await Database().get_pool()
    await Database().connect(max_size=3)  # a tool that names its own
    assert opened == [(smallest, largest), (smallest, largest), (2, 3)]
