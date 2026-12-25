"""Admin HTTP endpoints for the key registry. Every one needs the admin token.

POST /v1/admin/keys                    issue a key; the response is the only time it is shown
GET  /v1/admin/keys?tenant=            list keys (records only: no key, no hash)
POST /v1/admin/keys/{key_id}/revoke    revoke a key (takes effect at once on this instance)
GET  /v1/admin/tenants                 list tenant policies
GET  /v1/admin/tenants/{tenant}        one tenant's policy and its effective limits
PUT  /v1/admin/tenants/{tenant}        set a tenant's limits (its plan)
"""
import json
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.auth.authenticator import default_tenant_limits
from app.auth.keys import Limits, TenantPolicy, check_tenant_name
from app.auth.registry import KeyRegistry
from app.auth.store import KeyStoreError
from app.gateway.access import require_admin
from app.gateway.errors import GatewayError
from app.gateway.middleware import get_authenticator
from app.gateway.tenancy import tenant_id_for_name

logger = logging.getLogger("inferroute")
admin_router = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_admin)])


def _registry(request: Request) -> KeyRegistry:
    registry = getattr(request.app.state, "key_registry", None)
    if registry is None:
        registry = get_authenticator(request.app).registry
    if registry is None:
        raise GatewayError(503, "The key registry is not configured", error_type="server_error",
                           code="key_registry_unavailable")
    return registry


async def _json_object(request: Request) -> dict:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise GatewayError(400, "The request body is not valid JSON", code="invalid_json") from None
    if not isinstance(body, dict):
        raise GatewayError(400, "The request body must be a JSON object", code="invalid_json")
    return body


def _bad_request(e: ValueError, param: str | None = None) -> GatewayError:
    return GatewayError(400, str(e), code="invalid_value", param=param)


def _registry_down(e: KeyStoreError) -> GatewayError:
    logger.error("Key registry error on an admin request: %s", e)
    return GatewayError(503, "The key registry is unavailable", error_type="server_error",
                        code="key_registry_unavailable")


def _limits(value, param: str = "limits") -> Limits:
    if value is not None and not isinstance(value, dict):
        raise GatewayError(400, "limits must be an object", code="invalid_value", param=param)
    try:
        return Limits.from_dict(value)
    except ValueError as e:
        raise _bad_request(e, param) from None


def _policy_view(policy: TenantPolicy | None, tenant: str) -> dict:
    own = policy.limits if policy else Limits()
    return {
        "tenant": tenant,
        "tenant_id": tenant_id_for_name(tenant),
        "limits": own.to_dict(),
        "effective_limits": own.over(default_tenant_limits()).to_dict(),
        "updated_at": policy.updated_at.isoformat() if policy else None,
    }


@admin_router.post("/keys")
async def issue_key(request: Request):
    body = await _json_object(request)
    unknown = set(body) - {"tenant", "name", "limits", "allowed_models"}
    if unknown:
        raise GatewayError(400, f"Unrecognized field(s): {', '.join(sorted(unknown))}",
                           code="unsupported_parameter", param=sorted(unknown)[0])
    limits = _limits(body.get("limits"))
    try:
        api_key, record = await _registry(request).issue(
            body.get("tenant"), body.get("name"), limits=limits, allowed_models=body.get("allowed_models"))
    except ValueError as e:
        raise _bad_request(e) from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    logger.info("Issued API key %s for tenant %s", record.key_id, record.tenant)  # never the key itself
    return JSONResponse(status_code=201, content={
        "key": api_key,
        "note": "Store this key now: it is not kept and cannot be shown again.",
        **record.to_dict(),
        "tenant_id": tenant_id_for_name(record.tenant),
    })


@admin_router.get("/keys")
async def list_keys(request: Request, tenant: str | None = None, include_revoked: bool = False):
    try:
        records = await _registry(request).keys(tenant)
    except ValueError as e:
        raise _bad_request(e, "tenant") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return {"keys": [r.to_dict() for r in records if include_revoked or not r.is_revoked]}


@admin_router.post("/keys/{key_id}/revoke")
async def revoke_key(key_id: str, request: Request):
    try:
        record = await _registry(request).revoke(key_id)
    except KeyStoreError as e:
        raise _registry_down(e) from None
    if record is None:
        raise GatewayError(404, f"No key {key_id!r}", code="key_not_found", param="key_id")
    get_authenticator(request.app).forget(record.key_hash)
    logger.info("Revoked API key %s of tenant %s", record.key_id, record.tenant)
    return record.to_dict()


@admin_router.get("/tenants")
async def list_tenants(request: Request):
    try:
        policies = await _registry(request).tenants()
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return {"tenants": [_policy_view(p, p.tenant) for p in policies]}


@admin_router.get("/tenants/{tenant}")
async def get_tenant(tenant: str, request: Request):
    try:
        check_tenant_name(tenant)
        policy = await _registry(request).tenant_policy(tenant)
    except ValueError as e:
        raise _bad_request(e, "tenant") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return _policy_view(policy, tenant)


@admin_router.put("/tenants/{tenant}")
async def set_tenant(tenant: str, request: Request):
    body = await _json_object(request)
    if set(body) - {"limits"}:
        raise GatewayError(400, "The body is {\"limits\": {...}}", code="unsupported_parameter",
                           param=sorted(set(body) - {"limits"})[0])
    limits = _limits(body.get("limits"))
    try:
        policy = await _registry(request).set_tenant_limits(tenant, limits)
    except ValueError as e:
        raise _bad_request(e, "tenant") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    get_authenticator(request.app).forget()  # every cached key of this tenant carries the old plan
    logger.info("Set limits for tenant %s: %s", tenant, limits.to_dict())
    return _policy_view(policy, tenant)
