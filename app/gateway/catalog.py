"""GET /v1/models and GET /v1/models/{model}: OpenAI's model list, with what InferRoute knows besides.

Each entry is OpenAI's {"id", "object": "model", "created", "owned_by"} plus
the provider(s) serving it, its prices per 1M tokens (from the price table
that bills the calls), its context window and output limit, and what it can
take: tools, json_schema, vision, streaming. An unknown value is null.

A key with a model allowlist sees only the models it may call.
"""
from fastapi import APIRouter, Request

from app.gateway.access import current_principal
from app.gateway.errors import GatewayError
from app.routing.model_catalog import find_model, model_list

catalog_router = APIRouter()


def _providers(request: Request) -> list:
    registry = getattr(request.app.state, "registry", None)
    return registry.get_all() if registry is not None else []


@catalog_router.get("/v1/models")
async def list_models(request: Request) -> dict:
    principal = current_principal(request)
    entries = [entry for entry in model_list(_providers(request)) if principal.may_use_model(entry["id"])]
    return {"object": "list", "data": entries}


@catalog_router.get("/v1/models/{model:path}")
async def get_model(model: str, request: Request) -> dict:
    entry = find_model(model, _providers(request))
    if entry is None or not current_principal(request).may_use_model(model):
        raise GatewayError(404, f"The model {model!r} does not exist or is not served by this gateway",
                           code="model_not_found", param="model")
    return entry
