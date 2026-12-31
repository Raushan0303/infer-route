"""The money suites' `redis` fixture (tests/redis_server.py): its real case is a real server, and it
cleans up only the gateway's money keys."""
import uuid

import fakeredis
import pytest

from tests.redis_server import delete_money_keys


@pytest.mark.asyncio
async def test_each_case_is_the_redis_it_names(redis, request):
    if request.node.callspec.params["redis"] == "fakeredis":
        assert isinstance(redis, fakeredis.FakeAsyncRedis)
    else:
        # fakeredis answers INFO too, so its class is what tells the two apart.
        assert not isinstance(redis, fakeredis.FakeAsyncRedis)
        assert (await redis.info("server"))["redis_version"]


@pytest.mark.asyncio
async def test_cleanup_deletes_the_money_keys_and_nothing_else(redis):
    other = f"inferroute-test-other:{uuid.uuid4().hex}"
    money = ["budget:{t1}:tenant:month:202612", "quota:daily:t1:2026-12-25", "quota:monthly:t1:2026-12",
             "ratelimit:bucket:t1:tokens"]
    for key in [*money, other]:
        await redis.set(key, "1", ex=60)
    try:
        await delete_money_keys(redis)
        assert await redis.exists(*money) == 0
        assert await redis.exists(other) == 1
    finally:
        await redis.delete(other)
