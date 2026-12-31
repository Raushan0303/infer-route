"""API keys, and the limits a key or a tenant carries.

A key is "ir_" plus 43 base-62 characters: 256 random bits. It is shown once,
when it is issued, and never stored or logged. The registry keeps only its
SHA-256. A plain hash is the right tool here, unlike for passwords: with 256
random bits there is nothing to guess, so a deliberately slow hash (bcrypt,
argon2) would only add latency to every request.

Lookups go by that hash, never by scanning and comparing keys. A dict or a
unique index finds the record in time that does not depend on how many keys
exist, and whatever timing leaks out of the lookup is about a hash, which
says nothing about any key.
"""
import hashlib
import hmac
import math
import re
import secrets
import string
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatchcase

KEY_PREFIX = "ir_"
# A provisioning token (an operator's, never a tenant's) looks different, so
# neither can be mistaken for the other, by the gateway or by a secret scanner.
PROVISIONING_TOKEN_PREFIX = "irp_"
_KEY_ALPHABET = string.ascii_letters + string.digits
_KEY_BODY_CHARS = 43  # 43 * log2(62) ~ 256 bits
_KEY_SHAPE = re.compile(rf"{KEY_PREFIX}[A-Za-z0-9]{{{_KEY_BODY_CHARS}}}")
_PROVISIONING_TOKEN_SHAPE = re.compile(rf"{PROVISIONING_TOKEN_PREFIX}[A-Za-z0-9]{{{_KEY_BODY_CHARS}}}")
_TENANT_SHAPE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_MAX_NAME_CHARS = 128
_CONTROL_OR_SURROGATE = re.compile(r"[\x00-\x1f\x7f\ud800-\udfff]")
_MAX_MODEL_PATTERN_CHARS = 128


# What a tenant key may be used for, checked by the route that spends it
# (app/gateway/access.py require_tenant). A key with no scopes (None) may do
# all of them: every key issued before scopes existed is one.
KEY_SCOPES = ("chat", "embeddings", "rag", "mcp")

# What a provisioning token may do on the admin API, and only for tenants
# whose names start with its tenant_prefix. None of them reads a tenant's
# data or changes a tenant's caps: those stay with the admin token.
PROVISIONING_SCOPES = ("tenants:create", "keys:create", "keys:revoke", "read")


def _random_body() -> str:
    return "".join(secrets.choice(_KEY_ALPHABET) for _ in range(_KEY_BODY_CHARS))


def new_api_key() -> str:
    return KEY_PREFIX + _random_body()


def new_provisioning_token() -> str:
    return PROVISIONING_TOKEN_PREFIX + _random_body()


def looks_like_provisioning_token(value: str) -> bool:
    return bool(_PROVISIONING_TOKEN_SHAPE.fullmatch(value))


def looks_like_api_key(value: str) -> bool:
    """A cheap shape check, so malformed tokens never cost a registry lookup."""
    return bool(_KEY_SHAPE.fullmatch(value))


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def hashes_match(stored: str, presented: str) -> bool:
    return hmac.compare_digest(stored.encode(), presented.encode())


def new_key_id() -> str:
    """The key's public handle: safe in logs, listings and usage rows."""
    return "key_" + secrets.token_hex(8)


def new_token_id() -> str:
    """A provisioning token's public handle, as key_id is a key's."""
    return "ptk_" + secrets.token_hex(8)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def check_tenant_name(tenant: str) -> str:
    if not isinstance(tenant, str) or not _TENANT_SHAPE.fullmatch(tenant):
        raise ValueError("a tenant name is 1-64 characters of a-z, 0-9, '.', '_' or '-', "
                         "starting with a letter or digit")
    return tenant


def check_key_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip() or len(name) > _MAX_NAME_CHARS:
        raise ValueError(f"a key name is 1-{_MAX_NAME_CHARS} characters")
    # Neither can be stored or sent back: Postgres refuses NUL in text, and a
    # lone surrogate fails the reply's UTF-8 encoding after the key was stored.
    if _CONTROL_OR_SURROGATE.search(name):
        raise ValueError("a key name holds no control characters and no lone surrogates")
    return name.strip()


def check_model_patterns(patterns, *, what: str = "model", field_name: str = "allowed_models") -> tuple[str, ...]:
    if patterns is None:
        return ()
    if isinstance(patterns, str) or not all(isinstance(p, str) for p in patterns):
        raise ValueError(f"{field_name} is a list of {what} names or globs")
    cleaned = tuple(p.strip() for p in patterns if p.strip())
    if any(len(p) > _MAX_MODEL_PATTERN_CHARS for p in cleaned):
        raise ValueError(f"a {what} pattern is at most {_MAX_MODEL_PATTERN_CHARS} characters")
    # Stored with the key and listed with it: the same rule as a key name.
    if any(_CONTROL_OR_SURROGATE.search(p) for p in cleaned):
        raise ValueError(f"a {what} pattern holds no control characters and no lone surrogates")
    return cleaned


def check_scopes(scopes, allowed: tuple[str, ...], *, what: str) -> tuple[str, ...]:
    """`scopes` as a sorted tuple of known scope names; an unknown one, or none at all, is a ValueError."""
    if isinstance(scopes, str) or not isinstance(scopes, (list, tuple)) or not all(
            isinstance(s, str) for s in scopes):
        raise ValueError(f"{what} is a list of scope names: {', '.join(allowed)}")
    unknown = sorted(set(scopes) - set(allowed))
    if unknown:
        raise ValueError(f"unknown {what}: {', '.join(unknown)} (known: {', '.join(allowed)})")
    if not scopes:
        raise ValueError(f"{what} must name at least one scope (leave it out for every scope)")
    return tuple(sorted(set(scopes)))


def check_tenant_prefix(prefix: str) -> str:
    """A provisioning token's tenant prefix: the start of a tenant name, such as "dos-"."""
    if not isinstance(prefix, str) or not prefix or not _TENANT_SHAPE.fullmatch(prefix):
        raise ValueError("tenant_prefix is the start of a tenant name (1-64 characters of a-z, 0-9, '.', '_' "
                         "or '-', starting with a letter or digit), such as \"dos-\"")
    return prefix


def parse_expiry(value, now: datetime) -> datetime | None:
    """An ISO-8601 time with a zone, in the future, or None for "never expires"."""
    if value is None:
        return None
    expires_at = value if isinstance(value, datetime) else None
    if isinstance(value, str):
        try:
            expires_at = datetime.fromisoformat(value)
        except ValueError:
            pass
    if expires_at is None or expires_at.tzinfo is None:
        raise ValueError("expires_at is an ISO-8601 time with a zone, such as 2027-01-31T00:00:00+00:00")
    if expires_at <= now:
        raise ValueError("expires_at must be in the future")
    return expires_at


def rotation_deadline(now: datetime, grace_s: float, current: datetime | None) -> datetime:
    """When a rotated key stops working: after the grace period, or sooner if it was to expire sooner."""
    deadline = now + timedelta(seconds=grace_s)
    return min(deadline, current) if current is not None else deadline


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _format_time(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


_INT_LIMITS = ("requests_per_minute", "daily_tokens", "monthly_tokens", "max_in_flight")
_USD_LIMITS = ("daily_usd", "monthly_usd")
# What a limit does while Redis cannot be asked: "local" or "closed" (app/ratelimit/outage.py).
_OUTAGE_CHOICES = ("rate_limit_on_outage", "quota_on_outage")
# Lists of names or globs. An empty list is a value of its own: "none".
_PATTERN_LIMITS = ("mcp_tools",)
# On or off. A plan's only: a key is refused one (KeyRegistry.issue).
_SWITCHES = ("semantic_cache",)
# Bytes a tenant may store. A plan's only, like the switches.
_STORAGE_LIMITS = ("rag_storage_bytes",)
PLAN_ONLY = _SWITCHES + _STORAGE_LIMITS
# Stored next to "limits", never in it: the key file's "mcp_tools" entry, and
# a column of its own in Postgres. 720cead and earlier refuse a stored limit
# they do not know, so one plan's grant inside "limits" made every key in a
# key file unreadable to them (and that tenant's keys 500s on Postgres), in a
# fleet part-way through an upgrade or after a rollback (SK18-1).
STORED_APART = _PATTERN_LIMITS + PLAN_ONLY


@dataclass(frozen=True)
class Limits:
    """Optional caps. None means "no cap at this level" (a tenant falls back to the defaults)."""

    requests_per_minute: int | None = None
    daily_tokens: int | None = None
    monthly_tokens: int | None = None
    daily_usd: float | None = None
    monthly_usd: float | None = None
    # Calls to a model route in flight at once. Unset: scaled from the plan's
    # rate limit, up to a share of the gateway (app/resilience/in_flight.py tenant_in_flight_limit).
    max_in_flight: int | None = None
    rate_limit_on_outage: str | None = None  # None: INFERROUTE_RATE_LIMIT_ON_STORE_OUTAGE
    quota_on_outage: str | None = None  # None: INFERROUTE_QUOTA_ON_STORE_OUTAGE
    # The MCP tools (names or globs) a caller may list and call (app/mcp/grants.py).
    # On a plan: what the tenant is granted; None there means INFERROUTE_MCP_DEFAULT_TOOLS.
    # On a key: a further filter, so a key never reaches a tool its plan does not grant.
    mcp_tools: tuple[str, ...] | None = None
    # A plan may turn on the semantic cache (app/cache/semantic_cache.py): an answer to
    # a similar question is then served to another. None is off.
    semantic_cache: bool | None = None
    # What the tenant's RAG documents may take of Postgres, and what it may write of them in an hour
    # (app/core/tenant_storage.py). None: INFERROUTE_RAG_STORAGE_MAX_BYTES_PER_TENANT.
    rag_storage_bytes: int | None = None

    @classmethod
    def from_dict(cls, data: dict | None) -> "Limits":
        """Validated limits; an unknown name or a non-positive value is a ValueError."""
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown limit(s): {', '.join(sorted(unknown))}")
        values: dict[str, int | float | str | tuple[str, ...]] = {}
        for name, value in data.items():
            if value is None:
                continue
            if name in _PATTERN_LIMITS:
                values[name] = _pattern_limit(name, value)
            elif name in _SWITCHES:
                values[name] = _switch(name, value)
            elif name in _OUTAGE_CHOICES:
                values[name] = _outage_choice(name, value)
            else:
                values[name] = _int_limit(name, value) if name in _INT_LIMITS + _STORAGE_LIMITS else _usd_limit(name, value)
        return cls(**values)  # type: ignore[arg-type]  # each value was checked for its field above

    def to_dict(self) -> dict:
        """Only the limits that are set, as JSON writes them."""
        return {f.name: list(value) if isinstance(value, tuple) else value
                for f in fields(self) if (value := getattr(self, f.name)) is not None}

    def stored_dict(self) -> dict:
        """to_dict without the limits STORED_APART: the "limits" a version that predates them can read."""
        return {name: value for name, value in self.to_dict().items() if name not in STORED_APART}

    @property
    def stored_mcp_tools(self) -> list[str] | None:
        """The MCP grant as stored next to "limits"; None when unset."""
        return None if self.mcp_tools is None else list(self.mcp_tools)

    @classmethod
    def from_stored(cls, data: dict | None, mcp_tools, semantic_cache=None, rag_storage_bytes=None) -> "Limits":
        """The limits a store holds: its "limits" and, next to them, those STORED_APART (None: not set)."""
        merged = dict(data or {})
        if mcp_tools is not None:
            merged["mcp_tools"] = mcp_tools
        if semantic_cache is not None:
            merged["semantic_cache"] = semantic_cache
        if rag_storage_bytes is not None:
            merged["rag_storage_bytes"] = rag_storage_bytes
        return cls.from_dict(merged)

    def over(self, defaults: "Limits") -> "Limits":
        """These limits, with `defaults` filling every one that is not set."""
        return Limits(**{
            f.name: getattr(defaults, f.name) if getattr(self, f.name) is None else getattr(self, f.name)
            for f in fields(self)
        })

    @property
    def has_usd_cap(self) -> bool:
        return self.daily_usd is not None or self.monthly_usd is not None


def _int_limit(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1")
    return value


def _pattern_limit(name: str, value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} is a list of tool names or globs")
    return check_model_patterns(value, what="tool", field_name=name)


def _switch(name: str, value) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _outage_choice(name: str, value) -> str:
    if value not in ("local", "closed"):
        raise ValueError(f'{name} must be "local" or "closed"')
    return value


def _usd_limit(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of US dollars")
    return float(value)


@dataclass(frozen=True)
class KeyRecord:
    key_id: str
    tenant: str
    name: str
    key_hash: str  # SHA-256 of the key; the key itself is never stored
    created_at: datetime
    revoked_at: datetime | None = None
    limits: Limits = field(default_factory=Limits)
    # Model names or globs this key may request. Empty = any model.
    allowed_models: tuple[str, ...] = ()
    # When the key stops working: set when it is issued, or by a rotation
    # (the old key's grace period). None = never.
    expires_at: datetime | None = None
    # KEY_SCOPES this key may use. None = all of them.
    scopes: tuple[str, ...] | None = None

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None

    def is_expired(self, now: datetime) -> bool:
        return self.expires_at is not None and self.expires_at <= now

    def is_active(self, now: datetime) -> bool:
        return not self.is_revoked and not self.is_expired(now)

    def to_dict(self, *, include_hash: bool = False) -> dict:
        data = {
            "key_id": self.key_id,
            "tenant": self.tenant,
            "name": self.name,
            "created_at": _format_time(self.created_at),
            "revoked_at": _format_time(self.revoked_at),
            "expires_at": _format_time(self.expires_at),
            "limits": self.limits.to_dict(),
            "allowed_models": list(self.allowed_models),
            "scopes": list(self.scopes) if self.scopes is not None else None,
        }
        if include_hash:
            data["key_hash"] = self.key_hash
        return data

    def to_stored(self) -> dict:
        """The key file's entry: the limits STORED_APART go next to "limits", where 720cead does not look."""
        data = {**self.to_dict(include_hash=True), "limits": self.limits.stored_dict()}
        if self.limits.mcp_tools is not None:
            data["mcp_tools"] = self.limits.stored_mcp_tools
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "KeyRecord":
        return cls(
            key_id=data["key_id"],
            tenant=data["tenant"],
            name=data["name"],
            key_hash=data["key_hash"],
            created_at=_parse_time(data["created_at"]),
            revoked_at=_parse_time(data.get("revoked_at")),
            limits=Limits.from_stored(data.get("limits"), data.get("mcp_tools")),
            allowed_models=tuple(data.get("allowed_models") or ()),
            expires_at=_parse_time(data.get("expires_at")),
            scopes=tuple(data["scopes"]) if data.get("scopes") is not None else None,
        )


@dataclass(frozen=True)
class ProvisioningToken:
    """An operator's token for the admin API: what distribution-os holds instead of the admin token.

    It may do what its scopes allow, for tenants whose names start with
    tenant_prefix only, so one product's provisioning token cannot reach
    another product's tenants. Only its hash is stored, as for a key.
    """

    token_id: str
    name: str
    token_hash: str
    tenant_prefix: str
    scopes: tuple[str, ...]
    created_at: datetime
    expires_at: datetime | None = None
    revoked_at: datetime | None = None

    def is_active(self, now: datetime) -> bool:
        return self.revoked_at is None and (self.expires_at is None or self.expires_at > now)

    def covers(self, tenant: str) -> bool:
        return tenant.startswith(self.tenant_prefix)

    def to_dict(self, *, include_hash: bool = False) -> dict:
        data = {
            "token_id": self.token_id,
            "name": self.name,
            "tenant_prefix": self.tenant_prefix,
            "scopes": list(self.scopes),
            "created_at": _format_time(self.created_at),
            "expires_at": _format_time(self.expires_at),
            "revoked_at": _format_time(self.revoked_at),
        }
        if include_hash:
            data["token_hash"] = self.token_hash
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ProvisioningToken":
        return cls(
            token_id=data["token_id"], name=data["name"], token_hash=data["token_hash"],
            tenant_prefix=data["tenant_prefix"], scopes=tuple(data["scopes"]),
            created_at=datetime.fromisoformat(data["created_at"]), expires_at=_parse_time(data.get("expires_at")),
            revoked_at=_parse_time(data.get("revoked_at")),
        )


@dataclass(frozen=True)
class TenantPolicy:
    """Limits shared by every key of one tenant (its plan)."""

    tenant: str
    limits: Limits
    updated_at: datetime

    def to_dict(self) -> dict:
        return {"tenant": self.tenant, "limits": self.limits.to_dict(),
                "updated_at": _format_time(self.updated_at)}

    def to_stored(self) -> dict:
        """The key file's entry: the limits STORED_APART go next to "limits", where 720cead does not look."""
        data = {**self.to_dict(), "limits": self.limits.stored_dict()}
        if self.limits.mcp_tools is not None:
            data["mcp_tools"] = self.limits.stored_mcp_tools
        if self.limits.semantic_cache is not None:
            data["semantic_cache"] = self.limits.semantic_cache
        if self.limits.rag_storage_bytes is not None:
            data["rag_storage_bytes"] = self.limits.rag_storage_bytes
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TenantPolicy":
        limits = Limits.from_stored(data.get("limits"), data.get("mcp_tools"), data.get("semantic_cache"),
                                    data.get("rag_storage_bytes"))
        return cls(tenant=data["tenant"], limits=limits,
                   updated_at=_parse_time(data["updated_at"]))


def model_allowed(patterns: tuple[str, ...], model: str) -> bool:
    """True when `model` matches one of `patterns`, or there are none."""
    return not patterns or any(fnmatchcase(model, pattern) for pattern in patterns)
