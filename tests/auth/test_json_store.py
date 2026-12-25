"""The JSON-file key store: hashes only, private to its owner, shared safely between processes."""
import asyncio
import json
import os
import stat

import pytest

from app.auth.audit import AuditEntry
from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, KeyStoreError


@pytest.fixture
def path(tmp_path):
    return tmp_path / "keys" / "keys.json"


@pytest.mark.asyncio
async def test_the_file_holds_the_hash_never_the_key(path):
    registry = KeyRegistry(JsonFileKeyStore(path))
    api_key, record = await registry.issue("acme", "prod", limits=Limits(monthly_usd=5.0))
    text = path.read_text()
    assert api_key not in text
    assert record.key_hash in text
    assert json.loads(text)["keys"][0]["limits"] == {"monthly_usd": 5.0}


@pytest.mark.asyncio
async def test_the_file_and_its_directory_are_private(path):
    await KeyRegistry(JsonFileKeyStore(path)).issue("acme", "prod")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700


@pytest.mark.asyncio
async def test_a_key_issued_by_one_process_is_seen_by_another(path):
    gateway = KeyRegistry(JsonFileKeyStore(path))
    assert await gateway.keys() == []  # loaded once, before the key existed
    api_key, record = await KeyRegistry(JsonFileKeyStore(path)).issue("acme", "prod")  # the CLI
    assert (await gateway.verify(api_key)).key_id == record.key_id


@pytest.mark.asyncio
async def test_concurrent_writers_lose_no_update(path):
    stores = [KeyRegistry(JsonFileKeyStore(path)) for _ in range(8)]
    await asyncio.gather(*(registry.issue("acme", f"key {i}") for i, registry in enumerate(stores)))
    assert len(await KeyRegistry(JsonFileKeyStore(path)).keys()) == 8
    assert not [p for p in path.parent.iterdir() if p.suffix == ".tmp"]  # no temp file left behind


@pytest.mark.asyncio
async def test_revocation_keeps_the_first_time(path):
    registry = KeyRegistry(JsonFileKeyStore(path))
    _, record = await registry.issue("acme", "prod")
    first = await registry.revoke(record.key_id)
    again = await registry.revoke(record.key_id)
    assert first.is_revoked and again.revoked_at == first.revoked_at
    assert await registry.revoke("key_missing") is None


@pytest.mark.asyncio
async def test_tenant_policies_are_upserted(path):
    registry = KeyRegistry(JsonFileKeyStore(path))
    await registry.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    await registry.set_tenant_limits("acme", Limits(requests_per_minute=30))
    assert (await registry.tenant_policy("acme")).limits == Limits(requests_per_minute=30)
    assert [p.tenant for p in await registry.tenants()] == ["acme"]
    assert await registry.tenant_policy("other") is None


@pytest.mark.asyncio
async def test_a_missing_file_is_an_empty_registry(path):
    store = JsonFileKeyStore(path)
    assert await store.list_keys() == [] and await store.find_by_hash("0" * 64) is None
    assert not path.exists()  # reading never creates it


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["{not json", json.dumps({"version": 99, "keys": [], "tenants": []}),
                                     json.dumps({"version": 1, "keys": [{"key_id": "x"}], "tenants": []})])
async def test_an_unreadable_file_is_a_store_error(path, content):
    path.parent.mkdir(parents=True)
    path.write_text(content)
    with pytest.raises(KeyStoreError):
        await JsonFileKeyStore(path).find_by_hash("0" * 64)


@pytest.mark.asyncio
async def test_duplicate_ids_are_refused(path):
    store = JsonFileKeyStore(path)
    registry = KeyRegistry(store)
    _, record = await registry.issue("acme", "prod")
    with pytest.raises(KeyStoreError):
        await store.add_key(record, AuditEntry(record.created_at, "test", "key.issue"))
