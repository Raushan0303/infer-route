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
from datetime import datetime, timezone
from fnmatch import fnmatchcase

KEY_PREFIX = "ir_"
_KEY_ALPHABET = string.ascii_letters + string.digits
_KEY_BODY_CHARS = 43  # 43 * log2(62) ~ 256 bits
_KEY_SHAPE = re.compile(rf"{KEY_PREFIX}[A-Za-z0-9]{{{_KEY_BODY_CHARS}}}")
_TENANT_SHAPE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_MAX_NAME_CHARS = 128
_MAX_MODEL_PATTERN_CHARS = 128


def new_api_key() -> str:
    return KEY_PREFIX + "".join(secrets.choice(_KEY_ALPHABET) for _ in range(_KEY_BODY_CHARS))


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
    return name.strip()


def check_model_patterns(patterns) -> tuple[str, ...]:
    if patterns is None:
        return ()
    if isinstance(patterns, str) or not all(isinstance(p, str) for p in patterns):
        raise ValueError("allowed_models is a list of model names or globs")
    cleaned = tuple(p.strip() for p in patterns if p.strip())
    if any(len(p) > _MAX_MODEL_PATTERN_CHARS for p in cleaned):
        raise ValueError(f"a model pattern is at most {_MAX_MODEL_PATTERN_CHARS} characters")
    return cleaned


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _format_time(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


_INT_LIMITS = ("requests_per_minute", "daily_tokens", "monthly_tokens", "max_in_flight")
_USD_LIMITS = ("daily_usd", "monthly_usd")
# What a limit does while Redis cannot be asked: "local" or "closed" (app/ratelimit/outage.py).
_OUTAGE_CHOICES = ("rate_limit_on_outage", "quota_on_outage")


@dataclass(frozen=True)
class Limits:
    """Optional caps. None means "no cap at this level" (a tenant falls back to the defaults)."""

    requests_per_minute: int | None = None
    daily_tokens: int | None = None
    monthly_tokens: int | None = None
    daily_usd: float | None = None
    monthly_usd: float | None = None
    # Calls to a model route in flight at once. Unset: scaled from the plan's
    # rate limit (app/resilience/in_flight.py tenant_in_flight_limit).
    max_in_flight: int | None = None
    rate_limit_on_outage: str | None = None  # None: INFERROUTE_RATE_LIMIT_ON_STORE_OUTAGE
    quota_on_outage: str | None = None  # None: INFERROUTE_QUOTA_ON_STORE_OUTAGE

    @classmethod
    def from_dict(cls, data: dict | None) -> "Limits":
        """Validated limits; an unknown name or a non-positive value is a ValueError."""
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown limit(s): {', '.join(sorted(unknown))}")
        values: dict[str, int | float | str] = {}
        for name, value in data.items():
            if value is None:
                continue
            if name in _OUTAGE_CHOICES:
                values[name] = _outage_choice(name, value)
            else:
                values[name] = _int_limit(name, value) if name in _INT_LIMITS else _usd_limit(name, value)
        return cls(**values)  # type: ignore[arg-type]  # each value was checked for its field above

    def to_dict(self) -> dict:
        """Only the limits that are set."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}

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

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None

    def to_dict(self, *, include_hash: bool = False) -> dict:
        data = {
            "key_id": self.key_id,
            "tenant": self.tenant,
            "name": self.name,
            "created_at": _format_time(self.created_at),
            "revoked_at": _format_time(self.revoked_at),
            "limits": self.limits.to_dict(),
            "allowed_models": list(self.allowed_models),
        }
        if include_hash:
            data["key_hash"] = self.key_hash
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
            limits=Limits.from_dict(data.get("limits")),
            allowed_models=tuple(data.get("allowed_models") or ()),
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

    @classmethod
    def from_dict(cls, data: dict) -> "TenantPolicy":
        return cls(tenant=data["tenant"], limits=Limits.from_dict(data.get("limits")),
                   updated_at=_parse_time(data["updated_at"]))


def model_allowed(patterns: tuple[str, ...], model: str) -> bool:
    """True when `model` matches one of `patterns`, or there are none."""
    return not patterns or any(fnmatchcase(model, pattern) for pattern in patterns)
