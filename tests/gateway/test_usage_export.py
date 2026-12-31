"""The admin export and period close refuse what they must before reading usage_log (MON-05)."""
from datetime import datetime, timezone

import pytest

from app.auth.authenticator import Authenticator
from app.gateway.usage_export import parse_period
from tests.gateway.app_harness import ADMIN_TOKEN, READONLY_ADMIN_TOKEN


@pytest.fixture
def operators(harness):
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         readonly_admin_token=READONLY_ADMIN_TOKEN))
    return harness


def _code(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def test_a_period_is_a_calendar_month_in_utc():
    assert parse_period("2026-12")[1:] == (datetime(2026, 12, 1, tzinfo=timezone.utc),
                                           datetime(2027, 1, 1, tzinfo=timezone.utc))


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["tenant=acme", "tenant=acme&period=2026-13", "tenant=acme&period=26-12",
                                   "tenant=acme&period=2026-12&format=xlsx", "period=2026-12"])
async def test_an_export_names_a_tenant_a_month_and_a_format(operators, query):
    r = await operators.request("GET", f"/v1/admin/usage/export?{query}", key=ADMIN_TOKEN)
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_a_tenant_key_reads_no_export_and_closes_no_period(operators):
    key = await operators.issue("acme")
    r = await operators.request("GET", "/v1/admin/usage/export?tenant=acme&period=2026-11", key=key)
    assert r.status_code == 403
    assert (await operators.request("POST", "/v1/admin/usage/periods/2026-11/close", key=key)).status_code == 403


@pytest.mark.asyncio
async def test_only_the_admin_closes_a_period(operators):
    r = await operators.request("POST", "/v1/admin/usage/periods/2026-11/close", key=READONLY_ADMIN_TOKEN)
    assert _code(r) == (403, "insufficient_scope")


@pytest.mark.asyncio
async def test_a_month_that_is_not_over_cannot_be_closed(operators):
    this_month = datetime.now(timezone.utc).strftime("%Y-%m")
    r = await operators.request("POST", f"/v1/admin/usage/periods/{this_month}/close", key=ADMIN_TOKEN)
    assert _code(r) == (409, "period_not_over")
