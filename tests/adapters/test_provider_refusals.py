"""What a caller reads when a provider refuses a request, and whose fault the refusal is (WIRE-P6, RUN-O2)."""
import httpx
import httpx2
import pytest

from app.adapters import errors
from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import (
    MAX_PASSED_ON_CHARS,
    FailureKind,
    ProviderError,
    is_hosted_api,
)
from app.adapters.openai import OpenAIAdapter
from app.core.config import settings
from app.gateway.errors import from_routing_failure
from app.gateway.models import InferRouteRequest
from tests.adapters.anthropic_fake import FakeAnthropic, error_response
from tests.gateway.app_harness import SONNET, FakeAdapter, reply
from tests.gateway.conftest import harness  # noqa: F401 - the fixture

KEY = "sk-the-gateways-own-key"
REQUEST = InferRouteRequest(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "hi"}])
BAD_FIELD = "tools.0.input_schema: JSON schema is invalid"
NO_CREDIT = "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing."


def _openai(status: int, body: object, base_url: str = "https://api.openai.com/v1") -> OpenAIAdapter:
    response = httpx.Response(status, json=body) if not isinstance(body, str) else httpx.Response(status, text=body)
    return OpenAIAdapter(base_url, KEY, transport=httpx.MockTransport(lambda request: response))


def _claude(status: int, message: str, error_type: str = "invalid_request_error",
            base_url: str = "https://api.anthropic.com/v1", **fields) -> AnthropicAdapter:
    fake = FakeAnthropic(error_response(status, error_type, message, **fields))
    return AnthropicAdapter(base_url, KEY, http_client=fake.http_client())


async def _error(adapter) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        await adapter.complete(REQUEST)
    return failed.value


async def _told(adapter) -> str:
    return from_routing_failure(await _error(adapter)).message


# --- Passed on --------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 413, 422])
async def test_a_hosted_provider_says_why_it_refused_the_request(status):
    assert await _told(_openai(status, {"error": {"message": BAD_FIELD}})) == f"openai refused the request: {BAD_FIELD}"
    assert await _told(_claude(status, BAD_FIELD)) == f"anthropic refused the request: {BAD_FIELD}"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404, 409, 500])
async def test_words_about_the_gateways_account_are_not_passed_on(status):
    for adapter in (_openai(status, {"error": {"message": "secret detail"}}), _claude(status, "secret detail")):
        assert "secret detail" not in await _told(adapter)


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", [
    "http://10.0.0.7:8000/v1", "https://vllm.internal/v1", "http://api.openai.com/v1",
    "https://api.openai.com.evil.test/v1", "https://proxy.test/api.openai.com/v1"])
async def test_a_self_hosted_servers_words_stay_in_the_log(base_url):
    body = {"error": {"message": "secret detail"}}
    assert "secret detail" not in await _told(_openai(400, body, base_url))
    assert "secret detail" not in await _told(_claude(400, "secret detail", base_url=base_url))
    assert not is_hosted_api(base_url)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["<html>proxy.internal refused</html>", {"detail": "proxy.internal"}, {}])
async def test_a_400_without_the_providers_error_object_keeps_the_fixed_text(body):
    message = await _told(_openai(400, body))
    assert "refused the request as invalid" in message and "proxy.internal" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("private", [
    KEY, "sk-proj-abcdefgh12345678", "gsk_abcdefgh12345678", "Bearer abc.def", "org-AbCdEfGhIjKl", "proj_a1b2c3d4e5",
    "3f2504e0-4f89-41d3-9a0c-0305e82c3301", "ops@company.test", "10.0.0.7"])
async def test_ids_of_the_gateways_account_are_cut_out(private):
    message = await _told(_openai(400, {"error": {"message": f"tools[0] is bad for {private}, see the docs"}}))
    assert private not in message
    assert message.endswith("tools[0] is bad for [redacted], see the docs")


@pytest.mark.asyncio
async def test_a_secret_of_the_gateway_that_no_pattern_knows_is_cut_out(monkeypatch):
    monkeypatch.setattr(settings, "metrics_token", "plain words nobody would match")
    assert "plain words" not in await _told(_openai(400, {"error": {"message": "x plain words nobody would match"}}))


@pytest.mark.asyncio
async def test_the_text_is_one_line_of_a_bounded_length():
    message = await _told(_openai(400, {"error": {"message": "a\r\nb\x00c " + "d" * 5000}}))
    text = message.removeprefix("openai refused the request: ")
    assert text.startswith("a b c ddd") and len(text) == MAX_PASSED_ON_CHARS + len("...")


def test_a_long_quote_of_the_callers_text_is_cut_before_the_patterns_run(monkeypatch):
    seen = []

    class Spy:
        def sub(self, replacement, line):
            seen.append(len(line))
            return line

    monkeypatch.setattr(errors, "_PRIVATE", Spy())
    ProviderError.from_status("openai", 400, "a" * 5_000_000, hosted=True)
    assert seen == [4 * MAX_PASSED_ON_CHARS]


@pytest.mark.asyncio
async def test_ordinary_field_names_are_left_alone():
    words = "metadata.user_identifier: project_settings and task-management are not allowed at 2023-06-01"
    assert (await _told(_openai(400, {"error": {"message": words}}))).endswith(words)


# --- The gateway's own account ----------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [
    lambda: _claude(400, NO_CREDIT),
    lambda: _claude(400, "You have reached your specified API usage limits. You will regain access on 2027-01-01."),
    lambda: _claude(400, "anything", error_type="billing_error"),
    lambda: _openai(400, {"error": {"message": "Billing hard limit has been reached"}}),
    lambda: _openai(400, {"error": {"message": "no", "code": "billing_hard_limit_reached"}}),
    lambda: _openai(429, {"error": {"message": "no", "code": "billing_not_active"}}),
])
async def test_no_credit_is_the_gateways_problem_not_the_callers(adapter):
    error = await _error(adapter())
    assert error.kind == FailureKind.PROVIDER and not error.billable
    told = from_routing_failure(error)
    assert (told.status, told.code, told.billed) == (502, "upstream_error", "no")
    assert "credit" not in told.message and "limits" not in told.message  # the account is not the caller's to read


@pytest.mark.asyncio
@pytest.mark.parametrize("quoted", [
    f"Invalid value: '{NO_CREDIT}'. Supported values are: 'a'.", f"tools.0.name: {NO_CREDIT}"])
async def test_a_caller_cannot_charge_the_provider_by_quoting_the_words(quoted):
    # Counted against the provider, five of these would open its breaker for every tenant.
    assert (await _error(_openai(400, {"error": {"message": quoted}}))).kind == FailureKind.CALLER


@pytest.mark.asyncio
async def test_an_account_without_credit_fails_over_and_charges_its_breaker(harness):  # noqa: F811
    second = FakeAdapter(reply(provider="anthropic_eu"))
    service = harness.providers(anthropic=(*SONNET, _claude(400, NO_CREDIT)), anthropic_eu=(*SONNET, second))
    r = await harness.chat()
    assert (r.status_code, r.json()["x_routing"]["provider"]) == (200, "anthropic_eu")
    assert service._circuit_breakers["anthropic"]._failure_count == 1


def test_only_these_addresses_are_hosted_apis():
    for url in ("https://api.openai.com/v1", "https://api.anthropic.com/v1/messages",
                "https://api.groq.com/openai/v1", httpx.URL("https://api.openai.com/v1"),
                httpx2.URL("https://api.anthropic.com/v1")):
        assert is_hosted_api(url)
    assert not is_hosted_api(settings.vllm_base_url)
