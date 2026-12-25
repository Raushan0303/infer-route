"""The admin plane's audit log: who changed what in the key registry, and when.

Every change the registry makes (a key issued, rotated or revoked, a tenant
created, its plan set or the tenant deleted, a provisioning token issued or
revoked) is stored together with its AuditEntry, in one transaction
(app/auth/store.py): a change is never kept without its record, and a record
never names a change that did not happen. Entries hold public handles only
(key_id, token_id, tenant names), never a key, a token or a hash.
"""
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Actor:
    """Who made a change: "admin" (the break-glass admin token), "provisioner:<token_id>", or "cli".

    request_id ties an HTTP change to its access log line and X-Request-Id.
    """

    name: str
    request_id: str | None = None


# A process with direct access to the store: a test, or code that is not the
# CLI or the admin API. Its changes are audited like any other.
LOCAL = Actor("local")


@dataclass(frozen=True)
class AuditEntry:
    at: datetime
    actor: str
    action: str  # e.g. "key.issue", "key.rotate", "tenant.set_limits", "tenant.delete"
    tenant: str | None = None
    subject: str | None = None  # the key_id or token_id the change is about
    request_id: str | None = None
    detail: dict = field(default_factory=dict)

    def for_tenant(self, tenant: str) -> "AuditEntry":
        """This entry naming `tenant`: for a change whose tenant the store learns (a revoke by key_id)."""
        return AuditEntry(self.at, self.actor, self.action, tenant, self.subject, self.request_id, self.detail)

    def to_dict(self) -> dict:
        return {"at": self.at.isoformat(), "actor": self.actor, "action": self.action, "tenant": self.tenant,
                "subject": self.subject, "request_id": self.request_id, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: dict) -> "AuditEntry":
        return cls(at=datetime.fromisoformat(data["at"]), actor=data["actor"], action=data["action"],
                   tenant=data.get("tenant"), subject=data.get("subject"), request_id=data.get("request_id"),
                   detail=dict(data.get("detail") or {}))
