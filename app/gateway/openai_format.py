"""The chat.completion body a client reads, in OpenAI's wire names.

OpenAI's own system_fingerprint, service_tier and
usage.completion_tokens_details appear when the provider sent them (OpenAI).
Besides the OpenAI fields, every reply carries InferRoute's own:
  cost_usd   what the call cost, or null when the price is unknown
  x_routing  who answered and why: provider, the model that actually
             answered, cache status, cost status, the raw stop reason,
             and adjusted_params when a field was sent as another value
"""
import uuid
from typing import Any

from app.gateway.models import InferRouteRequest, InferRouteResponse, OpenAIChatCompletionResponse
from app.routing.pricing import CallCost


def assistant_message(response: InferRouteResponse) -> dict:
    message: dict = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        message["tool_calls"] = [call.model_dump(mode="json") for call in response.tool_calls]
    if response.refusal:
        message["refusal"] = response.refusal
    if response.annotations:
        message["annotations"] = [annotation.model_dump(mode="json") for annotation in response.annotations]
    if response.reasoning_details:
        message["reasoning_details"] = reasoning_details_block(response)
    return message


def reasoning_details_block(response: InferRouteResponse) -> list[dict]:
    """The reply's reasoning, as the client must send it back: only the fields set, every value as it came."""
    return [detail.model_dump(mode="json", exclude_none=True) for detail in response.reasoning_details or ()]


def usage_block(response: InferRouteResponse) -> dict:
    usage = response.usage
    block: dict[str, Any] = {
        "prompt_tokens": usage.input_tokens,  # inclusive of cached tokens
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
        "prompt_tokens_details": {
            "cached_tokens": usage.cache_read_tokens,
            "cache_write_tokens": usage.cache_write_tokens,
        },
    }
    if response.completion_tokens_details is not None:
        block["completion_tokens_details"] = response.completion_tokens_details
    return block


def routing_block(
    request: InferRouteRequest,
    response: InferRouteResponse,
    *,
    cost: CallCost,
    cache_status: str,
    strategy: str,
    latency_ms: float,
    complexity: str | None,
    tier: str | None,
    ab_variant: str | None,
) -> dict:
    block: dict[str, Any] = {
        "provider": response.provider,
        "model": response.model,  # the model that actually answered
        "requested_model": request.model,
        "complexity": complexity,
        "tier": tier,
        "cache_status": cache_status,
        "strategy": strategy,
        "latency_ms": round(latency_ms, 1),
        "ab_variant": ab_variant,
        "cost_status": cost.status,
        "stop_reason": response.stop_reason,
        "dropped_params": response.dropped_params,
    }
    if response.refusal_category:
        block["refusal_category"] = response.refusal_category
    if response.fallback_from:
        block["fallback_from"] = response.fallback_from
    if response.adjusted_params:
        block["adjusted_params"] = response.adjusted_params
    return block


def chat_completion(response: InferRouteResponse, *, cost: CallCost, routing: dict,
                    rag: dict | None = None) -> dict:
    body = OpenAIChatCompletionResponse(
        id=response.id or f"chatcmpl-{uuid.uuid4().hex}",
        model=response.model,
        choices=[{
            "index": 0,
            "message": assistant_message(response),
            "finish_reason": response.finish_reason,
        }],
        usage=usage_block(response),
    ).model_dump()
    for field in ("system_fingerprint", "service_tier"):  # OpenAI's, when it served the call
        value = getattr(response, field)
        if value is not None:
            body[field] = value
    body["cost_usd"] = cost.usd
    body["x_routing"] = routing
    if rag:
        body["x_rag"] = rag
    return body
