"""Read timeouts per provider and model, and the deadline settings that bound them (package 6, RR-3)."""
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.resilience.timeouts import ReadTimeouts, parse_read_timeouts, read_timeouts_for


def test_an_empty_setting_leaves_every_call_on_the_default():
    assert parse_read_timeouts("") == {}
    assert read_timeouts_for("openai", "", 120.0) == ReadTimeouts(default_s=120.0)


def test_a_provider_entry_and_model_globs_with_the_first_matching_glob_winning():
    setting = " openai=300 , openai/o3*=900, openai/o3-mini=60, anthropic/claude-opus-*=600"
    openai = read_timeouts_for("openai", setting, 120.0)
    assert openai.for_model("o3-mini") == 900  # the first glob listed that matches
    assert openai.for_model("gpt-4o") == 300  # the provider's own
    anthropic = read_timeouts_for("anthropic", setting, 120.0)
    assert (anthropic.for_model("claude-opus-5-5"), anthropic.for_model("claude-sonnet-5-5")) == (600, 120)
    assert read_timeouts_for("groq", setting, 120.0).for_model("anything") == 120


@pytest.mark.parametrize("setting", ["openai", "openai=", "openai=0", "openai=-1", "openai=abc", "=30",
                                     "openai/=30", "openai=inf", "openai/o3*=nan"])
def test_a_malformed_entry_is_refused_by_name(setting):
    with pytest.raises(ValueError, match="INFERROUTE_UPSTREAM_READ_TIMEOUTS"):
        parse_read_timeouts(setting)


def test_the_gateway_refuses_to_start_with_a_malformed_read_timeout():
    with pytest.raises(ValidationError, match="upstream_read_timeouts"):
        Settings(upstream_read_timeouts="openai=soon")


def test_the_most_a_caller_may_ask_for_is_never_less_than_the_default_deadline():
    with pytest.raises(ValidationError, match="request_deadline_max_s"):
        Settings(request_deadline_s=600, request_deadline_max_s=300)
    defaults = Settings()
    assert (defaults.request_deadline_s, defaults.request_deadline_max_s, defaults.stream_max_s,
            defaults.stream_keepalive_s) == (300.0, 1800.0, 1800.0, 15.0)
