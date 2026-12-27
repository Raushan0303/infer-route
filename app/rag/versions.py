"""Which version of its documents a tenant's namespace holds, so no cache answers from the ones before.

The RAG, exact and semantic caches put the version in their keys. An upsert
drops the version, the next reader names a new one, and everything cached
under the old one is never read again (it expires on its own). Before this, a
corrected document kept giving the old answer for up to an hour (PERF-09).

A version is a random token, not a count. The cache Redis may evict or lose
any key, and a count that restarted would come back to numbers whose cached
answers are still there. A new token never matches an old key.

Two instances may also find different documents at the same version: one took
an upsert that Postgres refused, or searches by keyword only, in an index of
its own. There the version names the instance too, or one that cannot find a
new document would cache its answer for the one that can (CACHE-SK7).
"""
import logging
import uuid
from collections.abc import Callable

from app.core.constants import RAG_KEY_PREFIX

logger = logging.getLogger("inferroute")

# Longer than anything is cached under it, so it seldom costs a miss. Losing one is always safe.
_KEPT_S = 7 * 24 * 3600


class DocumentVersions:

    def __init__(self, redis):
        self._redis = redis
        # Namespaces whose documents changed while Redis could not be told.
        # This process tells it before it trusts their version again. The value
        # is the last change: only telling Redis of that one clears the note.
        self._untold: dict[tuple[str, str], object] = {}
        self._instance = uuid.uuid4().hex
        self._kept_apart: Callable[[str, str], bool] = lambda tenant_id, namespace: False

    def keep_apart_when(self, kept_apart: Callable[[str, str], bool]) -> None:
        """Share nothing cached with the other instances for a (tenant, namespace) while `kept_apart` says so."""
        self._kept_apart = kept_apart

    @staticmethod
    def _key(tenant_id: str, namespace: str) -> str:
        # Under the tenant's RAG prefix, so deleting the tenant deletes it too.
        return f"{RAG_KEY_PREFIX}:{tenant_id}:version:{namespace}"

    async def current(self, tenant_id: str, namespace: str) -> str | None:
        """The version now, or None when Redis cannot say: then nothing may be read from, or put in, a cache.

        Read it before the documents: what is made from them while they
        change is then kept under the version that is about to go.
        """
        version = await self._shared_version(tenant_id, namespace)
        if version is None or not self._kept_apart(tenant_id, namespace):
            return version
        return f"{version}.{self._instance}"

    async def _shared_version(self, tenant_id: str, namespace: str) -> str | None:
        """The version every instance reads, or None when Redis cannot say."""
        if (tenant_id, namespace) in self._untold and not await self.outdate(tenant_id, namespace):
            return None
        key = self._key(tenant_id, namespace)
        try:
            version = await self._redis.get(key)
            if version is None:
                # nx, and read back: of several readers at once, the first names it.
                await self._redis.set(key, uuid.uuid4().hex, nx=True, ex=_KEPT_S)
                version = await self._redis.get(key)
            return version
        except Exception as e:
            logger.warning("The version of a RAG namespace could not be read; its caches are skipped: %s", e)
            return None

    async def outdate(self, tenant_id: str, namespace: str) -> bool:
        """The namespace's documents have changed: no answer cached before now is served. False: Redis was not told."""
        change = object()
        self._untold[tenant_id, namespace] = change  # first: a cancel or an outage below must not lose the change
        try:
            await self._redis.delete(self._key(tenant_id, namespace))
        except Exception as e:
            logger.warning("Redis was not told that a RAG namespace changed. This instance skips its caches until "
                           "it is; others may serve answers from the old documents until they expire: %s", e)
            return False
        # A change noted meanwhile stays noted: this delete may have reached Redis before it was made.
        if self._untold.get((tenant_id, namespace)) is change:
            del self._untold[tenant_id, namespace]
        return True
