"""Who may use an endpoint: route-level guards over the Principal the auth middleware set.

- require_admin: the operator's surfaces (key management, A/B promote, MCP
  and routing-config writes). They need the admin token in every auth mode:
  an "open" gateway on localhost can still be reached by a web page in the
  developer's browser, and these endpoints change routing for everyone or
  make the gateway connect to an address of the caller's choosing.
- require_tenant: endpoints that spend money on a tenant's behalf. The admin
  token administers the gateway; it is not a tenant and makes no model calls.
"""
from fastapi import Request

from app.auth.authenticator import Principal
from app.gateway.errors import GatewayError
from app.gateway.middleware import get_authenticator
from app.gateway.tenancy import ANONYMOUS, tenant_id_for_name


def current_principal(request: Request) -> Principal:
    principal = getattr(request.state, "principal", None)
    if principal is None:  # a stack without the auth middleware: treat as the open-mode default
        principal = Principal(tenant_id=getattr(request.state, "tenant_id", ANONYMOUS))
    return principal


def require_admin(request: Request) -> Principal:
    if not get_authenticator(request.app).admin_enabled:
        raise GatewayError(403, "Admin endpoints are disabled: set INFERROUTE_ADMIN_TOKEN to enable them",
                           error_type="permission_error", code="admin_disabled")
    principal = current_principal(request)
    if not principal.is_admin:
        raise GatewayError(403, "This endpoint needs the admin token", error_type="permission_error",
                           code="admin_required")
    return principal


def require_tenant(request: Request) -> Principal:
    principal = current_principal(request)
    if principal.is_admin:
        raise GatewayError(403, "The admin token administers the gateway and cannot make model calls; "
                                "use a tenant's API key", error_type="permission_error", code="admin_not_a_tenant")
    return principal


def admin_named_tenant_id(tenant: str | None, tenant_id: str | None) -> str:
    """The opaque ID of the tenant an admin request names: a registry name, or an ID as-is (open mode)."""
    if tenant and tenant_id:
        raise GatewayError(400, "Name the tenant once: tenant or tenant_id, not both", code="invalid_value",
                           param="tenant")
    if tenant:
        return tenant_id_for_name(tenant)
    if tenant_id:
        return tenant_id
    raise GatewayError(400, "The admin token is not a tenant: name one with tenant=<name> (or tenant_id=<id>)",
                       code="missing_required_parameter", param="tenant")


def readable_tenant_id(principal: Principal, tenant: str | None, tenant_id: str | None) -> str:
    """Whose data a read is about: the caller's own, or, for the admin token, the tenant it names.

    A tenant may name itself (harmless) but never another tenant.
    """
    if principal.is_admin:
        return admin_named_tenant_id(tenant, tenant_id)
    if (tenant and tenant != principal.tenant) or (tenant_id and tenant_id != principal.tenant_id):
        raise GatewayError(403, "A tenant can read only its own data", error_type="permission_error",
                           code="other_tenant")
    return principal.tenant_id
