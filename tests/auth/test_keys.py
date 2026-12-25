"""API keys and the limits a key or tenant carries."""
import math
from datetime import datetime, timezone

import pytest

from app.auth.keys import (
    KeyRecord,
    Limits,
    TenantPolicy,
    check_key_name,
    check_model_patterns,
    check_tenant_name,
    hash_api_key,
    hashes_match,
    looks_like_api_key,
    model_allowed,
    new_api_key,
    new_key_id,
)


def test_a_key_is_ir_and_256_random_bits():
    keys = {new_api_key() for _ in range(200)}
    assert len(keys) == 200
    for key in keys:
        assert key.startswith("ir_") and len(key) == 46 and looks_like_api_key(key)
    assert 43 * math.log2(62) >= 256


@pytest.mark.parametrize("token", ["", "ir_", "ir_short", "sk-" + "a" * 43, "ir_" + "a" * 42 + "!", "ir_" + "a" * 44])
def test_malformed_tokens_are_not_keys(token):
    assert not looks_like_api_key(token)


def test_the_hash_is_sha256_hex_and_compared_in_constant_time():
    key = new_api_key()
    digest = hash_api_key(key)
    assert len(digest) == 64 and digest != key and key not in digest
    assert hashes_match(digest, hash_api_key(key))
    assert not hashes_match(digest, hash_api_key(new_api_key()))


def test_key_ids_are_public_handles_unrelated_to_the_key():
    assert new_key_id().startswith("key_") and new_key_id() != new_key_id()


@pytest.mark.parametrize("name", ["acme", "video-studio", "t.1_x", "a" * 64])
def test_valid_tenant_names(name):
    assert check_tenant_name(name) == name


@pytest.mark.parametrize("name", ["", "Acme", "-acme", "a" * 65, "acme corp", None, 7])
def test_invalid_tenant_names(name):
    with pytest.raises(ValueError):
        check_tenant_name(name)


def test_key_names_and_model_patterns_are_checked():
    assert check_key_name("  prod  ") == "prod"
    with pytest.raises(ValueError):
        check_key_name("   ")
    assert check_model_patterns([" claude-* ", "", "gpt-4o"]) == ("claude-*", "gpt-4o")
    assert check_model_patterns(None) == ()
    with pytest.raises(ValueError):
        check_model_patterns("claude-*")  # a string, not a list
    for pattern in ("claude-\ud800", "claude-\x00", "claude\n*"):  # the admin CLI reaches this check too
        with pytest.raises(ValueError):
            check_model_patterns([pattern])


def test_limits_validate_names_and_values():
    limits = Limits.from_dict({"requests_per_minute": 60, "monthly_usd": 50, "daily_tokens": None})
    assert limits.to_dict() == {"requests_per_minute": 60, "monthly_usd": 50.0}
    assert limits.has_usd_cap and not Limits(daily_tokens=5).has_usd_cap
    for bad in ({"rpm": 1}, {"requests_per_minute": 0}, {"daily_tokens": 1.5}, {"daily_tokens": True},
                {"monthly_usd": -1}, {"monthly_usd": float("inf")}, {"daily_usd": "5"}):
        with pytest.raises(ValueError):
            Limits.from_dict(bad)


def test_unset_limits_fall_back_to_the_defaults():
    plan = Limits(monthly_usd=50.0)
    defaults = Limits(daily_tokens=1000, monthly_tokens=9000, monthly_usd=10.0)
    assert plan.over(defaults) == Limits(daily_tokens=1000, monthly_tokens=9000, monthly_usd=50.0)


def test_a_record_round_trips_and_shows_its_hash_only_when_asked():
    record = KeyRecord(key_id="key_1", tenant="acme", name="prod", key_hash="h" * 64,
                       created_at=datetime(2026, 12, 25, tzinfo=timezone.utc),
                       limits=Limits(monthly_usd=5.0), allowed_models=("claude-*",))
    assert "key_hash" not in record.to_dict()
    assert KeyRecord.from_dict(record.to_dict(include_hash=True)) == record
    policy = TenantPolicy(tenant="acme", limits=Limits(requests_per_minute=10),
                          updated_at=datetime(2026, 12, 25, tzinfo=timezone.utc))
    assert TenantPolicy.from_dict(policy.to_dict()) == policy


def test_an_allowlist_matches_names_and_globs():
    assert model_allowed((), "anything")
    assert model_allowed(("claude-*", "gpt-4o"), "claude-haiku-5-5")
    assert model_allowed(("claude-*", "gpt-4o"), "gpt-4o")
    assert not model_allowed(("claude-*",), "gpt-4o")
    assert not model_allowed(("claude-*",), "Claude-opus-5")  # case-sensitive, like model ids
