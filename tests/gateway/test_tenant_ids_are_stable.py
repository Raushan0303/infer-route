"""A tenant's id is the same in every release, for the same secret (Q-03).

Every ledger, quota counter, cache key and usage_log row is filed under the tenant id, derived from the
tenant's name (or, in open mode, the bearer) and INFERROUTE_TENANT_ID_SECRET. A release that derived it
differently, a hex digit longer, say, would start every tenant afresh: caps reset, usage history orphaned.
ci/mutate.py found nothing pinned the derivation; these values were computed at fa0918a.
"""
from app.gateway.tenancy import ANONYMOUS, tenant_id_for_key, tenant_id_for_name

SECRET = "s" * 32


def test_a_named_tenants_id_is_the_one_every_release_derived():
    assert tenant_id_for_name("acme", secret=SECRET) == "t_6635332764feb46a"


def test_an_open_mode_bearers_id_is_the_one_every_release_derived():
    assert tenant_id_for_key("ir_test", secret=SECRET) == "t_8ff27a686e1dec4d"
    assert tenant_id_for_key("", secret=SECRET) == ANONYMOUS
