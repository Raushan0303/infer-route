"""Billed tokens and cost as Prometheus counters, by tenant and by the model that billed.

Recorded once per billed upstream call, streamed or not; cache hits and
coalesced followers billed nothing and are not counted.
"""
from app.observability.metrics import (
    cache_read_tokens_total,
    cache_write_tokens_total,
    cost_unknown_total,
    cost_usd_total,
    input_tokens_total,
    output_tokens_total,
)
from app.routing.pricing import PricedPart


def record_billed_usage(tenant_id: str, parts: list[PricedPart]) -> None:
    for part in parts:
        labels = {"tenant_id": tenant_id, "model": part.model}
        usage = part.usage
        input_tokens_total.labels(**labels).inc(usage.input_tokens)
        output_tokens_total.labels(**labels).inc(usage.output_tokens)
        cache_read_tokens_total.labels(**labels).inc(usage.cache_read_tokens)
        cache_write_tokens_total.labels(**labels).inc(usage.cache_write_tokens)
        if part.usd is None:
            cost_unknown_total.labels(**labels).inc()
        else:
            cost_usd_total.labels(**labels).inc(part.usd)
