"""Admin HTTP endpoints for the key registry.

Who may call them (app/auth/authenticator.py has the roles):
- the admin token (break-glass): everything;
- the read-only admin token: every GET here;
- a provisioning token: what its scopes allow, for tenants whose names start
  with its tenant_prefix only. It never sets a tenant's caps, deletes a
  tenant or reads the audit log, and it is not a tenant, so it cannot make a
  model call or read a tenant's documents itself;
- a tenant key: none (403 admin_required).

POST   /v1/admin/keys                          issue a key (keys:create); the response is the only time it is shown
GET    /v1/admin/keys?tenant=                  list keys (read): records only, no key, no hash
POST   /v1/admin/keys/{key_id}/revoke          revoke a key (keys:revoke); at once on this instance
POST   /v1/admin/keys/{key_id}/rotate          a new key; the old one works for the grace period (keys:create + keys:revoke)
POST   /v1/admin/tenants                       create a tenant on the default plan (tenants:create)
GET    /v1/admin/tenants                       list tenant policies (read)
GET    /v1/admin/tenants/{tenant}              one tenant's policy and its effective limits (read)
PUT    /v1/admin/tenants/{tenant}              set a tenant's limits, its plan (admin)
DELETE /v1/admin/tenants/{tenant}              delete the tenant and its data (admin)
POST   /v1/admin/provisioning-tokens           issue a provisioning token (admin); shown once
GET    /v1/admin/provisioning-tokens           list them (admin, read-only admin)
POST   /v1/admin/provisioning-tokens/{id}/revoke   revoke one (admin)
GET    /v1/admin/audit?tenant=&limit=          the audit log, newest first (admin, read-only admin)

Every change is stored with an audit entry naming who made it and the request id.
"""
import logging
import math

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.auth.audit import Actor
from app.auth.authenticator import ROLE_PROVISIONER, ROLE_READONLY_ADMIN, Principal, default_tenant_limits
from app.auth.keys import PROVISIONING_SCOPES, KeyRecord, Limits, TenantPolicy, check_tenant_name
from app.auth.registry import KeyNotActive, KeyRegistry
from app.auth.store import KeyStoreError, TenantDeleted
from app.core.config import settings
from app.core.foreign_text import is_storable
from app.gateway.access import current_principal, require_admin
from app.gateway.errors import GatewayError
from app.gateway.middleware import get_authenticator
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.tenant_deletion import CachePurgeFailed, TenantDataUnavailable, delete_tenant
from app.gateway.text_check import refuse_unstorable
from app.resilience.in_flight import large_plan_warning

logger = logging.getLogger("inferroute")


def require_operator(request: Request) -> Principal:
    """The admin, the read-only admin or a provisioning token. A tenant is refused as require_admin refuses it.

    Without INFERROUTE_ADMIN_TOKEN every admin surface is off, for every
    operator token too, as require_admin_reader keeps /v1/experiments off.
    """
    principal = current_principal(request)
    if principal.is_tenant or not get_authenticator(request.app).admin_enabled:
        return require_admin(request)  # 403 admin_disabled or admin_required, as before
    return principal


admin_router = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_operator)])

# Permissions beyond PROVISIONING_SCOPES. Only the admin holds ADMIN_ONLY;
# OPERATOR_READ is the admin's and the read-only admin's.
ADMIN_ONLY = "admin"
OPERATOR_READ = "operator:read"
_AUDIT_MAX_LIMIT = 1000


def _permit(request: Request, permission: str, tenant: str | None = None) -> Principal:
    """The caller, if it holds `permission` (for `tenant`, when the action is about one); a 403 otherwise."""
    principal = current_principal(request)
    if principal.is_admin:
        return principal
    if principal.role == ROLE_READONLY_ADMIN and permission in ("read", OPERATOR_READ):
        return principal
    if principal.role == ROLE_PROVISIONER and permission in PROVISIONING_SCOPES and principal.may_use_scope(permission):
        if tenant is None or tenant.startswith(principal.tenant_prefix or ""):
            return principal
        raise GatewayError(403, f"This provisioning token acts only on tenants whose names start with "
                                f"{principal.tenant_prefix!r}", error_type="permission_error", code="other_tenant",
                           param="tenant")
    raise GatewayError(403, f"This token may not do this: it needs {permission!r}", error_type="permission_error",
                       code="insufficient_scope")


def _covers(principal: Principal, tenant: str) -> bool:
    """Whether `principal` may see `tenant` at all: every tenant, or its own prefix for a provisioning token."""
    return principal.role != ROLE_PROVISIONER or tenant.startswith(principal.tenant_prefix or "")


def _actor(request: Request, principal: Principal) -> Actor:
    name = f"provisioner:{principal.key_id}" if principal.role == ROLE_PROVISIONER else "admin"
    return Actor(name, getattr(request.state, "request_id", None))


def _registry(request: Request) -> KeyRegistry:
    registry = getattr(request.app.state, "key_registry", None)
    if registry is None:
        registry = get_authenticator(request.app).registry
    if registry is None:
        raise GatewayError(503, "The key registry is not configured", error_type="server_error",
                           code="key_registry_unavailable")
    return registry


async def _json_object(request: Request, *, optional: bool = False) -> dict:
    if optional and not await request.body():
        return {}
    try:
        body = await request.json()
    except (ValueError, RecursionError):  # not JSON, not UTF-8, or past the parser's limits
        raise GatewayError(400, "The request body is not valid JSON", code="invalid_json") from None
    if not isinstance(body, dict):
        raise GatewayError(400, "The request body must be a JSON object", code="invalid_json")
    if _holds_unstorable_text(body):
        raise GatewayError(400, "The request body holds a NUL character or a lone surrogate (\\ud800-\\udfff), "
                                "which no key store can keep and no reply can carry", code="invalid_value")
    return body


# Text JSON can spell but nothing downstream can hold: Postgres refuses NUL in
# text and JSONB, and a lone surrogate fails the reply's UTF-8 encoding, after
# the change was stored and wherever it is listed later (keys, the audit log).
# Refused here once, in every field and every field name, so no admin route
# stores what it cannot send back.
def _holds_unstorable_text(value) -> bool:
    pending = [value]  # a loop, not recursion: the body may nest as deep as the parser allowed
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if not is_storable(item):
                return True
        elif isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _only(body: dict, allowed: set[str]) -> None:
    unknown = set(body) - allowed
    if unknown:
        raise GatewayError(400, f"Unrecognized field(s): {', '.join(sorted(unknown))}",
                           code="unsupported_parameter", param=sorted(unknown)[0])


def _tenant_name(value, param: str | None = "tenant") -> str:
    try:
        return check_tenant_name(value)
    except ValueError as e:
        raise _bad_request(e, param) from None


def _bad_request(e: ValueError, param: str | None = None) -> GatewayError:
    return GatewayError(400, str(e), code="invalid_value", param=param)


def _name_retired(e: TenantDeleted) -> GatewayError:
    return GatewayError(409, f"Tenant {e.tenant!r} was deleted, and a deleted tenant's name is not reused: its "
                             "usage history and spend stay under it. Choose another name", code="tenant_deleted",
                        param="tenant")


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
    """The plan as the admin API shows it, with `warnings` only when there is one."""
    own = policy.limits if policy else Limits()
    warning = large_plan_warning(own)
    return {
        "tenant": tenant,
        "tenant_id": tenant_id_for_name(tenant),
        "limits": own.to_dict(),
        "effective_limits": own.over(default_tenant_limits()).to_dict(),
        "updated_at": policy.updated_at.isoformat() if policy else None,
        **({"warnings": [warning]} if warning else {}),
    }


def _shown_once(secret: str, record: dict) -> dict:
    return {"key": secret, "note": "Store this key now: it is not kept and cannot be shown again.", **record}


# -- keys -----------------------------------------------------------------------


@admin_router.post("/keys")
async def issue_key(request: Request):
    body = await _json_object(request)
    _only(body, {"tenant", "name", "limits", "allowed_models", "expires_at", "scopes"})
    tenant = _tenant_name(body.get("tenant"), None)
    principal = _permit(request, "keys:create", tenant)
    # A key's own limits are checked on top of its tenant's plan, so they can
    # only lower what the key may spend: a provisioning token may set them.
    limits = _limits(body.get("limits"))
    try:
        api_key, record = await _registry(request).issue(
            tenant, body.get("name"), limits=limits, allowed_models=body.get("allowed_models"),
            expires_at=body.get("expires_at"), scopes=body.get("scopes"), actor=_actor(request, principal))
    except TenantDeleted as e:
        raise _name_retired(e) from None
    except ValueError as e:
        raise _bad_request(e) from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    logger.info("Issued API key %s for tenant %s", record.key_id, record.tenant)  # never the key itself
    return JSONResponse(status_code=201, content=_shown_once(
        api_key, {**record.to_dict(), "tenant_id": tenant_id_for_name(record.tenant)}))


@admin_router.get("/keys")
async def list_keys(request: Request, tenant: str | None = None, include_revoked: bool = False):
    principal = _permit(request, "read", _tenant_name(tenant) if tenant else None)
    try:
        records = await _registry(request).keys(tenant)
    except ValueError as e:
        raise _bad_request(e, "tenant") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return {"keys": [r.to_dict() for r in records
                     if (include_revoked or not r.is_revoked) and _covers(principal, r.tenant)]}


async def _managed_key(request: Request, principal: Principal, key_id: str) -> KeyRecord:
    """The key, if it exists and the caller may manage it. A key outside a provisioning token's tenants is
    a 404 like a missing one, so the token learns nothing about other tenants' keys."""
    refuse_unstorable(key_id, "key_id")  # %00 in the path: it read as an outage of the key store
    try:
        record = await _registry(request).find_key(key_id)
    except KeyStoreError as e:
        raise _registry_down(e) from None
    if record is None or not _covers(principal, record.tenant):
        raise GatewayError(404, f"No key {key_id!r}", code="key_not_found", param="key_id")
    return record


@admin_router.post("/keys/{key_id}/revoke")
async def revoke_key(key_id: str, request: Request):
    principal = _permit(request, "keys:revoke")
    await _managed_key(request, principal, key_id)
    try:
        record = await _registry(request).revoke(key_id, actor=_actor(request, principal))
    except KeyStoreError as e:
        raise _registry_down(e) from None
    if record is None:
        raise GatewayError(404, f"No key {key_id!r}", code="key_not_found", param="key_id")
    get_authenticator(request.app).forget(record.key_hash)
    logger.info("Revoked API key %s of tenant %s", record.key_id, record.tenant)
    return record.to_dict()


def _grace_s(value) -> float:
    """The old key's grace period: the setting, or a shorter one the caller asks for (0 for a leaked key)."""
    longest = settings.key_rotation_grace_s
    if value is None:
        return longest
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not (
            0 <= value <= longest):
        raise GatewayError(400, f"grace_s is a number of seconds from 0 to {longest:g}", code="invalid_value",
                           param="grace_s")
    return float(value)


@admin_router.post("/keys/{key_id}/rotate")
async def rotate_key(key_id: str, request: Request):
    body = await _json_object(request, optional=True)
    _only(body, {"grace_s", "expires_at"})
    grace_s = _grace_s(body.get("grace_s"))
    principal = _permit(request, "keys:create")
    _permit(request, "keys:revoke")
    old = await _managed_key(request, principal, key_id)
    try:
        rotated = await _registry(request).rotate(key_id, grace_s, expires_at=body.get("expires_at"),
                                                  actor=_actor(request, principal))
    except KeyNotActive:
        raise GatewayError(409, f"Key {key_id!r} is revoked or expired: issue a new key instead",
                           code="key_not_active", param="key_id") from None
    except TenantDeleted as e:  # deleted while this rotation waited for it
        raise _name_retired(e) from None
    except ValueError as e:
        raise _bad_request(e, "expires_at") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    if rotated is None:
        raise GatewayError(404, f"No key {key_id!r}", code="key_not_found", param="key_id")
    api_key, record, previous = rotated
    get_authenticator(request.app).forget(old.key_hash)  # its cached lookup has no expiry
    logger.info("Rotated API key %s of tenant %s to %s", key_id, record.tenant, record.key_id)
    return JSONResponse(status_code=201, content=_shown_once(api_key, {
        **record.to_dict(), "tenant_id": tenant_id_for_name(record.tenant), "replaces": previous.to_dict()}))


# -- tenants --------------------------------------------------------------------


@admin_router.post("/tenants")
async def create_tenant(request: Request):
    body = await _json_object(request)
    _only(body, {"tenant"})
    tenant = _tenant_name(body.get("tenant"))
    principal = _permit(request, "tenants:create", tenant)
    try:
        policy = await _registry(request).create_tenant(tenant, actor=_actor(request, principal))
    except TenantDeleted as e:
        raise _name_retired(e) from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    if policy is None:
        raise GatewayError(409, f"Tenant {tenant!r} exists", code="tenant_exists", param="tenant")
    logger.info("Created tenant %s", tenant)
    return JSONResponse(status_code=201, content=_policy_view(policy, tenant))


@admin_router.get("/tenants")
async def list_tenants(request: Request):
    principal = _permit(request, "read")
    try:
        policies = await _registry(request).tenants()
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return {"tenants": [_policy_view(p, p.tenant) for p in policies if _covers(principal, p.tenant)]}


@admin_router.get("/tenants/{tenant}")
async def get_tenant(tenant: str, request: Request):
    _permit(request, "read", _tenant_name(tenant))
    try:
        policy = await _registry(request).tenant_policy(tenant)
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return _policy_view(policy, tenant)


@admin_router.put("/tenants/{tenant}")
async def set_tenant(tenant: str, request: Request):
    principal = _permit(request, ADMIN_ONLY)  # a plan's caps are the operator's alone
    body = await _json_object(request)
    if set(body) - {"limits"}:
        raise GatewayError(400, "The body is {\"limits\": {...}}", code="unsupported_parameter",
                           param=sorted(set(body) - {"limits"})[0])
    limits = _limits(body.get("limits"))
    try:
        policy = await _registry(request).set_tenant_limits(tenant, limits, actor=_actor(request, principal))
    except TenantDeleted as e:
        raise _name_retired(e) from None
    except ValueError as e:
        raise _bad_request(e, "tenant") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    get_authenticator(request.app).forget()  # every cached key of this tenant carries the old plan
    logger.info("Set limits for tenant %s: %s", tenant, limits.to_dict())
    if warning := large_plan_warning(limits):
        logger.warning("Tenant %s: %s", tenant, warning)
    return _policy_view(policy, tenant)


@admin_router.delete("/tenants/{tenant}")
async def remove_tenant(tenant: str, request: Request):
    principal = _permit(request, ADMIN_ONLY)
    tenant = _tenant_name(tenant)
    try:
        summary = await delete_tenant(request.app.state, _registry(request), get_authenticator(request.app),
                                      tenant, _actor(request, principal))
    except TenantDataUnavailable as e:
        logger.error("Tenant %s not deleted: Postgres is unavailable (%s)", tenant, e)
        raise GatewayError(503, "Postgres, which holds the tenant's documents, routing configs and feedback, is "
                                "unavailable; nothing was deleted. Try again shortly", error_type="server_error",
                           code="tenant_data_unavailable") from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    except CachePurgeFailed:
        raise GatewayError(503, "The tenant's keys and data are deleted, but its cached replies could not all be "
                                "removed. Send the DELETE again to finish", error_type="server_error",
                           code="cache_purge_failed") from None
    return summary.to_dict()


# -- provisioning tokens --------------------------------------------------------


@admin_router.post("/provisioning-tokens")
async def issue_provisioning_token(request: Request):
    principal = _permit(request, ADMIN_ONLY)
    body = await _json_object(request)
    _only(body, {"name", "tenant_prefix", "scopes", "expires_at"})
    try:
        token, record = await _registry(request).issue_provisioning_token(
            body.get("name"), body.get("tenant_prefix"), body.get("scopes"), expires_at=body.get("expires_at"),
            actor=_actor(request, principal))
    except ValueError as e:
        raise _bad_request(e) from None
    except KeyStoreError as e:
        raise _registry_down(e) from None
    logger.info("Issued provisioning token %s (%s) for tenants %s*", record.token_id, record.name,
                record.tenant_prefix)
    return JSONResponse(status_code=201, content=_shown_once(token, record.to_dict()))


@admin_router.get("/provisioning-tokens")
async def list_provisioning_tokens(request: Request, include_revoked: bool = False):
    _permit(request, OPERATOR_READ)
    try:
        tokens = await _registry(request).provisioning_tokens()
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return {"provisioning_tokens": [t.to_dict() for t in tokens if include_revoked or t.revoked_at is None]}


@admin_router.post("/provisioning-tokens/{token_id}/revoke")
async def revoke_provisioning_token(token_id: str, request: Request):
    principal = _permit(request, ADMIN_ONLY)
    refuse_unstorable(token_id, "token_id")
    try:
        record = await _registry(request).revoke_provisioning_token(token_id, actor=_actor(request, principal))
    except KeyStoreError as e:
        raise _registry_down(e) from None
    if record is None:
        raise GatewayError(404, f"No provisioning token {token_id!r}", code="token_not_found", param="token_id")
    get_authenticator(request.app).forget(record.token_hash)
    logger.info("Revoked provisioning token %s", token_id)
    return record.to_dict()


# -- the audit log --------------------------------------------------------------


@admin_router.get("/audit")
async def read_audit(request: Request, tenant: str | None = None, limit: int = 100):
    _permit(request, OPERATOR_READ)
    if not 1 <= limit <= _AUDIT_MAX_LIMIT:
        raise GatewayError(400, f"limit is from 1 to {_AUDIT_MAX_LIMIT}", code="invalid_value", param="limit")
    try:
        entries = await _registry(request).audit(_tenant_name(tenant) if tenant else None, limit)
    except KeyStoreError as e:
        raise _registry_down(e) from None
    return {"entries": [entry.to_dict() for entry in entries]}
