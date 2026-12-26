"""What the admin API accepts for a key, a plan and a provisioning token, at the edge of each rule (Q-03).

Each check here turns a caller's bad value into a ValueError, which the admin API answers as a 400. A
planted bug (ci/mutate.py) that moved a limit by one, let a JSON object pass as a list, or let a number
through to a regex (a TypeError: a 500) survived the suite before these.
"""
import re
from datetime import datetime, timedelta, timezone

import pytest

from app.auth.keys import (
    Limits,
    check_key_name,
    check_model_patterns,
    check_scopes,
    check_tenant_prefix,
    new_key_id,
    new_token_id,
    parse_expiry,
    rotation_deadline,
    KEY_SCOPES,
)

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)


def test_a_key_name_may_be_128_characters_and_no_more():
    assert check_key_name("k" * 128) == "k" * 128
    with pytest.raises(ValueError, match="1-128 characters"):
        check_key_name("k" * 129)


def test_a_model_pattern_may_be_128_characters_and_no_more():
    assert check_model_patterns(["m" * 128]) == ("m" * 128,)
    with pytest.raises(ValueError, match="at most 128"):
        check_model_patterns(["m" * 129])


@pytest.mark.parametrize("scopes", [{"chat": True}, {"chat"}, "chat", None, 7])
def test_scopes_must_be_a_list(scopes):
    # A JSON object's keys are strings: read as a list, {"chat": true} would pass as ["chat"].
    with pytest.raises(ValueError, match="is a list of scope names"):
        check_scopes(scopes, KEY_SCOPES, what="scopes")


@pytest.mark.parametrize("prefix", [5, None, ["dos-"], "", "Dos-"])
def test_a_tenant_prefix_that_is_not_the_start_of_a_tenant_name_is_a_value_error(prefix):
    with pytest.raises(ValueError, match="tenant_prefix"):
        check_tenant_prefix(prefix)


def test_an_expiry_must_be_after_now_not_at_it():
    assert parse_expiry(NOW + timedelta(seconds=1), NOW) == NOW + timedelta(seconds=1)
    with pytest.raises(ValueError, match="in the future"):
        parse_expiry(NOW, NOW)


@pytest.mark.parametrize("name", ["quota_on_outage", "rate_limit_on_outage"])
def test_an_outage_choice_is_local_or_closed(name):
    assert getattr(Limits.from_dict({name: "local"}), name) == "local"
    assert getattr(Limits.from_dict({name: "closed"}), name) == "closed"
    for wrong in ("open", "LOCAL", 1, True):
        with pytest.raises(ValueError, match='"local" or "closed"'):
            Limits.from_dict({name: wrong})


@pytest.mark.parametrize("name", ["daily_usd", "monthly_usd"])
def test_a_usd_cap_is_above_zero(name):
    assert getattr(Limits.from_dict({name: 0.01}), name) == 0.01
    for wrong in (0, 0.0, -1, float("inf"), True):
        with pytest.raises(ValueError, match="positive number"):
            Limits.from_dict({name: wrong})


def test_ids_have_the_shape_the_readme_shows():
    # key_3751354b44358768: 64 random bits, in usage rows and listings.
    assert re.fullmatch(r"key_[0-9a-f]{16}", new_key_id())
    assert re.fullmatch(r"ptk_[0-9a-f]{16}", new_token_id())


@pytest.mark.parametrize("current, deadline", [
    (None, NOW + timedelta(hours=1)),  # no expiry: the grace period ends it
    (NOW + timedelta(days=30), NOW + timedelta(hours=1)),  # a later expiry is brought forward to the grace
    (NOW + timedelta(minutes=5), NOW + timedelta(minutes=5)),  # a sooner one is kept: rotating never extends a key
])
def test_a_rotated_key_stops_at_the_grace_period_or_its_own_expiry_whichever_is_first(current, deadline):
    assert rotation_deadline(NOW, 3600.0, current) == deadline
