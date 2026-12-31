"""Per-tenant routing config registry — Redis-cached, Postgres-backed.

Developer creates configs (like Portkey), each config lists acceptable providers.
Gateway looks up config by (tenant_id, config_id), caches in Redis (TTL 5 min).
"""
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.auth.tenant_data import delete_keys_matching
from app.core.connection_share import PoolBusy, tenant_connection
from app.core.database import db
from app.core.foreign_text import is_storable

logger = logging.getLogger("inferroute")

CACHE_PREFIX = "routing:config"
CACHE_TTL = 300  # 5 minutes — configs rarely change

TIERS = ("cheap", "standard", "premium")
MAX_TARGETS = 16  # per list: a config is a short preference list, not a catalog
MAX_RETRY_ATTEMPTS = 10


class ConfigLookupFailed(RuntimeError):
    """The config could not be read (its store is unavailable): not the same as "there is no such config".

    The request is refused (a 503), not routed without its config: a tenant
    may list providers for data reasons, and default routing could send its
    prompt to one it left out.
    """

    retry_after_s = 1.0


class RoutingConfigNotFound(LookupError):
    """The X-Config-Id a request named is not one of its tenant's configs: the caller's 404."""

    def __init__(self, config_id: str):
        super().__init__(f"This tenant has no routing config {config_id!r} (X-Config-Id)")
        self.config_id = config_id


class RoutingConfigUnusable(ValueError):
    """The config lists no target this gateway has (no registered provider serves any): a 422, not a 503.

    Waiting fixes nothing: the config has a typo, names a provider the
    deployment has since removed, or lists no targets at all. As a 503 it
    looked like an outage, and a client retried it with a wait each time.
    A config whose targets exist but are down is still the 503.
    """

    def __init__(self, config_id: str):
        super().__init__(f"Routing config {config_id!r} (X-Config-Id) lists no target this gateway can route to: "
                         "no registered provider serves any of its models. An admin must fix the config.")
        self.config_id = config_id


class InvalidRoutingConfig(ValueError):
    """A config body the gateway cannot honour: the admin's 400, naming the field."""

    def __init__(self, message: str, param: str):
        super().__init__(message)
        self.param = param


@dataclass
class RoutingTarget:
    """A single provider/model target in a routing config."""
    provider: str
    model: str
    tier: str = "standard"  # cheap | standard | premium
    weight: float = 1.0


@dataclass
class RoutingConfig:
    """A per-tenant routing configuration."""
    config_id: str
    tenant_id: str
    name: str = ""
    targets: list[RoutingTarget] = field(default_factory=list)
    fallback_targets: list[RoutingTarget] = field(default_factory=list)
    latency_budget_ms: int | None = None
    cost_ceiling: float | None = None
    retry_attempts: int = 3

    def to_json(self) -> str:
        return json.dumps({
            "config_id": self.config_id,
            "tenant_id": self.tenant_id,
            "name": self.name,
            "targets": [{"provider": t.provider, "model": t.model, "tier": t.tier, "weight": t.weight} for t in self.targets],
            "fallback_targets": [{"provider": t.provider, "model": t.model, "tier": t.tier, "weight": t.weight} for t in self.fallback_targets],
            "latency_budget_ms": self.latency_budget_ms,
            "cost_ceiling": self.cost_ceiling,
            "retry_attempts": self.retry_attempts,
        })

    @classmethod
    def from_json(cls, data: str) -> "RoutingConfig":
        d = json.loads(data)
        return cls(
            config_id=d["config_id"],
            tenant_id=d["tenant_id"],
            name=d.get("name", ""),
            targets=[RoutingTarget(**t) for t in d.get("targets", [])],
            fallback_targets=[RoutingTarget(**t) for t in d.get("fallback_targets", [])],
            latency_budget_ms=d.get("latency_budget_ms"),
            cost_ceiling=d.get("cost_ceiling"),
            retry_attempts=d.get("retry_attempts", 3),
        )


_TARGET_FIELDS = frozenset({"provider", "model", "tier", "weight"})


def _text(value: Any, param: str, limit: int, *, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value) or len(value) > limit:
        raise InvalidRoutingConfig(f"{param} must be a{' non-empty' if required else ''} string of at most "
                                   f"{limit} characters", param)
    if not is_storable(value):  # it was a 500 that told the operator nothing
        raise InvalidRoutingConfig(f"{param} holds a NUL character or a lone surrogate, which Postgres cannot store", param)
    return value


def _positive(value: Any, param: str, *, integer: bool = False) -> Any:
    kinds = (int,) if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not math.isfinite(value) or value <= 0:
        raise InvalidRoutingConfig(f"{param} must be a positive {'integer' if integer else 'number'}", param)
    return value


def _targets(value: Any, param: str) -> list[RoutingTarget]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_TARGETS:
        raise InvalidRoutingConfig(f"{param} must be a list of at most {MAX_TARGETS} targets", param)
    targets = []
    for index, item in enumerate(value):
        where = f"{param}[{index}]"
        if not isinstance(item, dict):
            raise InvalidRoutingConfig(f"{where} must be an object with a provider and a model", where)
        unknown = sorted(set(item) - _TARGET_FIELDS)
        if unknown:
            raise InvalidRoutingConfig(f"Unrecognized field in {where}: {unknown[0]}", f"{where}.{unknown[0]}")
        tier = item.get("tier", "standard")
        if tier not in TIERS:
            raise InvalidRoutingConfig(f"{where}.tier must be one of {', '.join(TIERS)}", f"{where}.tier")
        targets.append(RoutingTarget(
            provider=_text(item.get("provider"), f"{where}.provider", 128),
            model=_text(item.get("model"), f"{where}.model", 256),
            tier=tier, weight=float(_positive(item.get("weight", 1.0), f"{where}.weight"))))
    return targets


def config_from_body(body: dict, tenant_id: str) -> RoutingConfig:
    """The config an admin's POST body describes, or InvalidRoutingConfig naming the first field it cannot honour.

    A target used to be built with RoutingTarget(**item), so a missing model
    or an unknown key was a TypeError and a 500.
    """
    latency_budget_ms = body.get("latency_budget_ms")
    cost_ceiling = body.get("cost_ceiling")
    retry_attempts = _positive(body.get("retry_attempts", 3), "retry_attempts", integer=True)
    if retry_attempts > MAX_RETRY_ATTEMPTS:
        raise InvalidRoutingConfig(f"retry_attempts must be at most {MAX_RETRY_ATTEMPTS}", "retry_attempts")
    return RoutingConfig(
        config_id=_text(body.get("config_id"), "config_id", 128),
        tenant_id=tenant_id,
        name=_text(body.get("name"), "name", 256, required=False),
        targets=_targets(body.get("targets"), "targets"),
        fallback_targets=_targets(body.get("fallback_targets"), "fallback_targets"),
        latency_budget_ms=None if latency_budget_ms is None else _positive(latency_budget_ms, "latency_budget_ms",
                                                                         integer=True),
        cost_ceiling=None if cost_ceiling is None else float(_positive(cost_ceiling, "cost_ceiling")),
        retry_attempts=retry_attempts,
    )


class ConfigRegistry:
    """Redis-cached, Postgres-backed routing config lookup.

    Lookup path: Redis (1ms) → Postgres (3-5ms) → cache miss.
    Cache hit rate ~99.9% (configs rarely change).
    """

    def __init__(self, redis_client=None, clock: Callable[[], float] = time.monotonic):
        self._redis = redis_client
        # This process's copy, read only while Redis cannot answer, and only for
        # CACHE_TTL: with no expiry, a config another instance changed or deleted
        # was served here until restart (RR-6).
        self._local_cache: dict[str, tuple[RoutingConfig, float]] = {}  # key -> (config, expires at)
        self._clock = clock

    def _cache_key(self, tenant_id: str, config_id: str) -> str:
        return f"{CACHE_PREFIX}:{tenant_id}:{config_id}"

    async def forget_tenant(self, tenant_id: str) -> int:
        """Drop a deleted tenant's cached configs, here and in Redis: how many Redis keys went.

        Its rows in Postgres go with the tenant's keys (app/auth/tenant_data.py).
        """
        prefix = self._cache_key(tenant_id, "")
        for key in [key for key in self._local_cache if key.startswith(prefix)]:
            del self._local_cache[key]
        return await delete_keys_matching(self._redis, prefix + "*") if self._redis else 0

    async def get(self, tenant_id: str, config_id: str) -> RoutingConfig | None:
        """The config, or None when there is none. Raises ConfigLookupFailed when it cannot be read.

        A failed read used to look like a missing config, so the request was
        quietly routed by default, perhaps to a provider the config leaves out.
        """
        cache_key = self._cache_key(tenant_id, config_id)
        redis_answered = False

        # 1. Try Redis cache (~1ms)
        if self._redis:
            try:
                cached = await self._redis.get(cache_key)
                redis_answered = True
                if cached:
                    return RoutingConfig.from_json(cached)
            except Exception as e:
                logger.debug("Redis config cache miss: %s", e)

        # 2. This process's copy, only while Redis cannot answer: a miss there
        # means the config may have changed (each write deletes the Redis copy).
        if not redis_answered:
            local = self._fresh_local(cache_key)
            if local is not None:
                return local

        # 3. Query Postgres (~3-5ms)
        try:
            config = await self._load(tenant_id, config_id)
        except Exception as e:
            logger.error("Failed to look up routing config: %s", e)
            raise ConfigLookupFailed("the routing config store is unavailable") from None
        if config is None:
            self._local_cache.pop(cache_key, None)
            return None
        if self._redis:
            try:
                await self._redis.setex(cache_key, CACHE_TTL, config.to_json())
            except Exception:
                pass
        self._local_cache[cache_key] = (config, self._clock() + CACHE_TTL)
        return config

    def _fresh_local(self, cache_key: str) -> RoutingConfig | None:
        entry = self._local_cache.get(cache_key)
        if entry is None:
            return None
        config, expires_at = entry
        if self._clock() >= expires_at:
            del self._local_cache[cache_key]
            return None
        return config

    @staticmethod
    async def _load(tenant_id: str, config_id: str) -> RoutingConfig | None:
        async with tenant_connection(db, tenant_id) as conn:
            row = await conn.fetchrow(
                """SELECT config_id, tenant_id, name, targets, fallback_targets,
                          latency_budget_ms, cost_ceiling, retry_attempts
                   FROM routing_configs
                   WHERE tenant_id = $1 AND config_id = $2""",
                tenant_id, config_id,
            )
        if row is None:
            return None
        return RoutingConfig(
            config_id=row["config_id"],
            tenant_id=row["tenant_id"],
            name=row["name"] or "",
            targets=[RoutingTarget(**t) for t in json.loads(row["targets"])],
            fallback_targets=[RoutingTarget(**t) for t in json.loads(row["fallback_targets"])] if row["fallback_targets"] else [],
            latency_budget_ms=row["latency_budget_ms"],
            cost_ceiling=float(row["cost_ceiling"]) if row["cost_ceiling"] else None,
            retry_attempts=row["retry_attempts"] or 3,
        )

    async def create(self, config: RoutingConfig) -> bool:
        """Create or update a routing config.

        In a transaction, though it is one statement: a write cancelled by its
        request's deadline (app/gateway/write_deadline.py) then never sends
        its COMMIT, where a cancelled autocommit statement could still complete.
        """
        try:
            async with tenant_connection(db, config.tenant_id) as conn, conn.transaction():
                await conn.execute(
                    """INSERT INTO routing_configs (config_id, tenant_id, name, targets, fallback_targets, latency_budget_ms, cost_ceiling, retry_attempts)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                       ON CONFLICT (tenant_id, config_id) DO UPDATE SET
                           name = EXCLUDED.name,
                           targets = EXCLUDED.targets,
                           fallback_targets = EXCLUDED.fallback_targets,
                           latency_budget_ms = EXCLUDED.latency_budget_ms,
                           cost_ceiling = EXCLUDED.cost_ceiling,
                           retry_attempts = EXCLUDED.retry_attempts,
                           updated_at = NOW()""",
                    config.config_id, config.tenant_id, config.name,
                    json.dumps([{"provider": t.provider, "model": t.model, "tier": t.tier, "weight": t.weight} for t in config.targets]),
                    json.dumps([{"provider": t.provider, "model": t.model, "tier": t.tier, "weight": t.weight} for t in config.fallback_targets]) if config.fallback_targets else "[]",
                    config.latency_budget_ms,
                    config.cost_ceiling,
                    config.retry_attempts,
                )

            # Invalidate cache
            cache_key = self._cache_key(config.tenant_id, config.config_id)
            if self._redis:
                try:
                    await self._redis.delete(cache_key)
                except Exception:
                    pass
            self._local_cache.pop(cache_key, None)

            logger.info("Routing config saved: tenant=%s config=%s", config.tenant_id, config.config_id)
            return True
        except PoolBusy:  # a 503 that says to try again, not a wrong answer
            raise
        except Exception as e:
            logger.error("Failed to save routing config: %s", e)
            return False

    async def list_configs(self, tenant_id: str) -> list[dict]:
        """List all configs for a tenant."""
        try:
            async with tenant_connection(db, tenant_id) as conn:
                rows = await conn.fetch(
                    """SELECT config_id, name, targets, latency_budget_ms, cost_ceiling, created_at, updated_at
                       FROM routing_configs WHERE tenant_id = $1 ORDER BY created_at DESC""",
                    tenant_id,
                )
                return [dict(row) for row in rows]
        except PoolBusy:  # a 503 that says to try again, not a wrong answer
            raise
        except Exception as e:
            logger.error("Failed to list routing configs: %s", e)
            return []

    async def delete(self, tenant_id: str, config_id: str) -> bool:
        """Delete a routing config."""
        try:
            async with tenant_connection(db, tenant_id) as conn:
                result = await conn.execute(
                    "DELETE FROM routing_configs WHERE tenant_id = $1 AND config_id = $2",
                    tenant_id, config_id,
                )
            # Invalidate cache
            cache_key = self._cache_key(tenant_id, config_id)
            if self._redis:
                try:
                    await self._redis.delete(cache_key)
                except Exception:
                    pass
            self._local_cache.pop(cache_key, None)
            return result.endswith("1") or "DELETE 1" in result
        except PoolBusy:  # a 503 that says to try again, not a wrong answer
            raise
        except Exception as e:
            logger.error("Failed to delete routing config: %s", e)
            return False
