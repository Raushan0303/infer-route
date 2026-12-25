"""Key registry operations, shared by the admin CLI, the admin HTTP endpoints and the authenticator."""
from app.auth.keys import (
    KeyRecord,
    Limits,
    TenantPolicy,
    check_key_name,
    check_model_patterns,
    check_tenant_name,
    hash_api_key,
    hashes_match,
    new_api_key,
    new_key_id,
    utc_now,
)
from app.auth.store import KeyStore


class KeyRegistry:

    def __init__(self, store: KeyStore):
        self.store = store

    async def issue(self, tenant: str, name: str, *, limits: Limits | None = None,
                    allowed_models=None) -> tuple[str, KeyRecord]:
        """A new key and its record. The caller shows the key once; nothing keeps it."""
        api_key = new_api_key()
        record = KeyRecord(
            key_id=new_key_id(),
            tenant=check_tenant_name(tenant),
            name=check_key_name(name),
            key_hash=hash_api_key(api_key),
            created_at=utc_now(),
            limits=limits or Limits(),
            allowed_models=check_model_patterns(allowed_models),
        )
        await self.store.add_key(record)
        return api_key, record

    async def verify(self, api_key: str) -> KeyRecord | None:
        """The record for a presented key (revoked ones included), or None for an unknown key."""
        return await self.lookup(hash_api_key(api_key))

    async def lookup(self, key_hash: str) -> KeyRecord | None:
        record = await self.store.find_by_hash(key_hash)
        # The store matched on the hash already; the constant-time compare is
        # a second check that costs nothing and keeps a careless store honest.
        if record is None or not hashes_match(record.key_hash, key_hash):
            return None
        return record

    async def revoke(self, key_id: str) -> KeyRecord | None:
        return await self.store.revoke_key(key_id, utc_now())

    async def keys(self, tenant: str | None = None) -> list[KeyRecord]:
        return await self.store.list_keys(check_tenant_name(tenant) if tenant else None)

    async def set_tenant_limits(self, tenant: str, limits: Limits) -> TenantPolicy:
        policy = TenantPolicy(tenant=check_tenant_name(tenant), limits=limits, updated_at=utc_now())
        await self.store.set_tenant(policy)
        return policy

    async def tenant_policy(self, tenant: str) -> TenantPolicy | None:
        return await self.store.get_tenant(tenant)

    async def tenants(self) -> list[TenantPolicy]:
        return await self.store.list_tenants()
