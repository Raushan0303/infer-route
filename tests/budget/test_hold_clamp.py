"""An unanswered attempt is charged its own bound, but never more than the hold reserved.

open_hold() reserves the dearest candidate's bound, so one attempt's bound
fits inside the reservation today and the clamp in BudgetHold._attempt_usd
never bites on that path. It is what keeps the cap a cap if the two ever
part (a reservation sized by another rule, a candidate priced above the one
reserved for), so it gets a test of its own.
"""
import pytest

from app.budget.estimate import attempt_bound_usd
from app.budget.hold import BoundSettings, BudgetHold
from app.budget.ledger import BudgetLedger, budget_scopes
from app.gateway.models import InferRouteRequest
from app.routing.strategies import ProviderHealth

SETTINGS = BoundSettings(bytes_per_token=2.0, tokens_per_image=5000, assumed_output_tokens=16384)
SONNET = ProviderHealth(provider_id="anthropic", adapter=object(), base_url="",
                        default_model="claude-sonnet-5-5", model_patterns=("claude-*",))


@pytest.mark.asyncio
async def test_an_unanswered_attempt_dearer_than_the_reservation_is_charged_the_reservation(redis):
    ledger = BudgetLedger(redis)
    scopes = budget_scopes("t1", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    request = InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "max_tokens": 64_000, "messages": [{"role": "user", "content": "hi"}]})
    attempt_usd = attempt_bound_usd(request, SONNET, "claude-sonnet-5-5", bytes_per_token=SETTINGS.bytes_per_token,
                                    tokens_per_image=SETTINGS.tokens_per_image,
                                    assumed_output_tokens=SETTINGS.assumed_output_tokens)
    reservation = await ledger.reserve(scopes, attempt_usd / 10)  # holds a tenth of what the attempt may cost
    hold = BudgetHold(ledger, scopes, reservation, "t1", providers=[SONNET], bound_settings=SETTINGS,
                      request=request)

    await hold.settle_unanswered("anthropic", "claude-sonnet-5-5")

    spent, reserved = await redis.hmget(scopes[0].ledger_key, ["spent", "reserved"])
    assert (int(spent), int(reserved or 0)) == (reservation.amount_nanos, 0)
