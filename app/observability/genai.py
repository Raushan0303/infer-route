"""Span attribute names from the OpenTelemetry semantic conventions, so trace tools read the gateway's spans as they are.

GenAI-aware tools (Langfuse's OTLP endpoint, Grafana, Datadog) key off the
gen_ai.* names: the operation, the provider, the model asked for and the
model that answered, the token counts and error.type (OBS-11). Names are
those of the GenAI conventions
(https://github.com/open-telemetry/semantic-conventions-genai, gen-ai-spans.md)
and the stable HTTP and error conventions. The installed semconv package
lists the GenAI names only as deprecated pointers to that repository, so
they are written out here. What the conventions have no name for (the
cost, the routing decision, the tenant) is under inferroute.*.

gen_ai.usage.input_tokens counts every input token, cached ones included,
as the conventions ask and as prompt_tokens does; the cache counts say how
much of it was cached.
"""
from typing import Any

CHAT = "chat"
EMBEDDINGS = "embeddings"
OPERATION_NAME = "gen_ai.operation.name"
PROVIDER_NAME = "gen_ai.provider.name"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
USAGE_CACHE_CREATION_INPUT_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
ERROR_TYPE = "error.type"
HTTP_REQUEST_METHOD = "http.request.method"
HTTP_ROUTE = "http.route"
HTTP_STATUS_CODE = "http.response.status_code"
URL_PATH = "url.path"
URL_SCHEME = "url.scheme"

# The gateway's own: what the conventions have no name for.
PROVIDER_ID = "inferroute.provider"  # the provider as registered here (gen_ai.provider.name is the vendor)
TENANT_ID = "inferroute.tenant_id"
REQUEST_ID = "inferroute.request_id"
COST_USD = "inferroute.cost_usd"
COST_STATUS = "inferroute.cost_status"
CACHE_HIT = "inferroute.cache_hit"
ROUTING_DECISION = "inferroute.routing_decision"
COMPLEXITY = "inferroute.complexity"
ERROR_CAUSE = "inferroute.error.cause"  # error_cause()'s word for why it failed (app/observability/access_log.py)

# gen_ai.provider.name's well-known values for the vendors the gateway calls.
# A provider id with no well-known value (a self-hosted vLLM) is used as it
# is, as the conventions allow.
_VENDOR = {"anthropic": "anthropic", "openai": "openai", "groq": "groq"}


def provider_name(provider_id: str) -> str:
    return _VENDOR.get(provider_id, provider_id)


def call_attributes(provider_id: str, model: str | None, operation: str = CHAT) -> dict[str, Any]:
    """What is known when a call starts: the operation, the provider and the model asked for."""
    attributes: dict[str, Any] = {
        OPERATION_NAME: operation, PROVIDER_NAME: provider_name(provider_id), PROVIDER_ID: provider_id,
    }
    if model:
        attributes[REQUEST_MODEL] = model
    return attributes


def usage_attributes(usage) -> dict[str, Any]:
    if usage is None:
        return {}
    return {
        USAGE_INPUT_TOKENS: usage.input_tokens,
        USAGE_OUTPUT_TOKENS: usage.output_tokens,
        USAGE_CACHE_READ_INPUT_TOKENS: usage.cache_read_tokens,
        USAGE_CACHE_CREATION_INPUT_TOKENS: usage.cache_write_tokens,
    }


def reply_attributes(result: Any) -> dict[str, Any]:
    """What a call came back with: a reply (InferRouteResponse), or a stream that started (its StreamStart)."""
    reply = getattr(result, "start", result)
    attributes: dict[str, Any] = {}
    model = getattr(reply, "model", None)
    if model:
        attributes[RESPONSE_MODEL] = model
    response_id = getattr(reply, "id", None) or getattr(reply, "response_id", None)
    if response_id:
        attributes[RESPONSE_ID] = response_id
    finish_reason = getattr(result, "finish_reason", None)
    if isinstance(finish_reason, str):
        attributes[RESPONSE_FINISH_REASONS] = [finish_reason]
    attributes.update(usage_attributes(getattr(reply, "usage", None)))
    return attributes
