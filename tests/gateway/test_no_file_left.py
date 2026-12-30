"""A process with no file left to open (RUN6-1): what callers, breakers and the bill hear of it.

It was taken for the provider's failure: at a limit of 1,024 a healthy provider's breaker opened, 25 callers got "no
provider available", and at 256 the outbox, which opened its file for each row, could not keep 7 of 116.
"""
import builtins
import errno
import fcntl
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import httpx
import httpx2
import pytest
from prometheus_client import REGISTRY
from redis.exceptions import ConnectionError as RedisConnectionError

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable, not_connected
from app.adapters.openai import OpenAIAdapter
from app.core import open_files
from app.core.redis_store import RedisUnavailable, redis_client
from app.gateway import usage_outbox
from app.gateway.models import InferRouteRequest
from app.gateway.usage_outbox import UsageOutbox
from app.rag.embeddings import RAGEmbeddingService
from app.resilience.circuit_breaker import CircuitBreakerState
from tests.core.test_open_files import files_as_they_were  # noqa: F401 - a fixture
from tests.dockerfile import REPO
from tests.gateway.app_harness import SONNET, FakeAdapter, reply
from tests.resilience.test_failover_answers import Chain

REQUEST = InferRouteRequest(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "hi"}])


def _full() -> OSError:
    return OSError(errno.EMFILE, os.strerror(errno.EMFILE))


def _moved(name: str, **labels):
    def now() -> float:
        return REGISTRY.get_sample_value(name, labels) or 0.0
    start = now()
    return lambda: now() - start


def _refused_connection(library, cause: OSError | None = None):
    def handler(request):
        raise library.ConnectError("All connection attempts failed") from cause or _full()
    return handler


def _openai(handler) -> OpenAIAdapter:
    return OpenAIAdapter("http://t/v1", "", model_mapping={"auto": "gpt-4o-mini"}, transport=httpx.MockTransport(handler))


def _claude(handler) -> AnthropicAdapter:
    return AnthropicAdapter("http://t/v1", "k", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))


async def _embeddings(handler) -> ProviderError:
    service = RAGEmbeddingService("http://t", "k", transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError) as failed:
        await service.embed_with_usage(["a"])
    return failed.value


async def _failure(adapter, stream: bool) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        if stream:
            async for _ in adapter.stream(REQUEST):
                pass
        else:
            await adapter.complete(REQUEST)
    return failed.value


def _assert_nothing_was_sent(error: ProviderError) -> None:
    assert (error.kind, error.status, error.code, error.retry_after_s, error.full) == \
        (FailureKind.HELD_BACK, 503, "gateway_overloaded", 1, "open_files")
    assert not error.unanswered


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_connection_there_was_no_file_for_is_no_failure_of_the_provider(stream):
    _assert_nothing_was_sent(await _failure(_openai(_refused_connection(httpx)), stream))
    _assert_nothing_was_sent(await _failure(_claude(_refused_connection(httpx2)), stream))
    _assert_nothing_was_sent(await _embeddings(_refused_connection(httpx)))


@pytest.mark.asyncio
async def test_a_connection_the_provider_refused_is_its_failure_as_before():
    refused = ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
    for error in (await _failure(_openai(_refused_connection(httpx, refused)), False),
                  await _failure(_claude(_refused_connection(httpx2, refused)), False),
                  await _embeddings(_refused_connection(httpx, refused)), not_connected("p", refused, "it said no")):
        assert isinstance(error, ProviderUnreachable) and (error.kind, error.status) == (FailureKind.PROVIDER, 502)
    assert error.message == "it said no"


@pytest.mark.asyncio
async def test_a_module_the_client_could_not_load_for_its_first_connection_is_told_apart_too():
    """httpx imports as it connects: with no file left that is a bare OSError, which no adapter knew."""
    def unloaded(request):
        raise _full()

    def broken(request):
        raise OSError(errno.EIO, "Input/output error")

    _assert_nothing_was_sent(await _failure(_openai(unloaded), False))
    with pytest.raises(OSError, match="Input/output"):
        await _openai(broken).complete(REQUEST)


@pytest.mark.asyncio
async def test_once_the_request_is_out_nobody_says_that_nothing_was_sent():
    async def sent_first(request):
        await request.extensions["trace"]("http11.send_request_headers.started", {})
        raise _full()

    with pytest.raises(OSError):
        await _openai(sent_first).complete(REQUEST)


@pytest.mark.asyncio
async def test_a_probe_there_was_no_file_for_has_no_result():
    assert await _openai(_refused_connection(httpx)).health_check() is None
    assert await _claude(_refused_connection(httpx2)).health_check() is None


@pytest.mark.asyncio
async def test_no_other_provider_is_tried_and_no_breaker_hears_of_it():
    chain = Chain(15, 15, 15, a=ProviderError.no_file_left("a"))
    counted = _moved("inferroute_gateway_overloaded_total", cause="open_files")
    failed_over = _moved("inferroute_failover_events_total", from_provider="a", to_provider="b")
    with pytest.raises(Exception) as failed:
        await chain.call()
    assert failed.value.errors == [chain.ends["a"]] and chain.sent == ["a"]
    assert {breaker.state for breaker in chain.breakers.values()} == {CircuitBreakerState.CLOSED}
    assert (counted(), failed_over()) == (1, 0)


@pytest.mark.asyncio
async def test_a_full_pool_still_sends_the_call_to_the_next_provider():
    chain = Chain(15, 15, a=ProviderError.pool_full("a"))
    assert await chain.call() == "from b"


@pytest.mark.asyncio
async def test_a_redis_there_was_no_file_for_keeps_its_breaker_shut(monkeypatch):
    client = redis_client("redis://127.0.0.1:1/0", name="test-no-file-left")
    refuse = [True]

    async def connect(self):
        if refuse[0]:
            raise _full()
        raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")

    monkeypatch.setattr("redis.asyncio.connection.Connection._connect", connect)
    try:
        for _ in range(10):
            with pytest.raises((RedisConnectionError, OSError)) as failed:
                await client.get("a")
            assert not isinstance(failed.value, RedisUnavailable)  # refused by the breaker, that would be
        refuse[0] = False
        for _ in range(3):
            with pytest.raises((RedisConnectionError, OSError)):
                await client.get("a")
        with pytest.raises(RedisUnavailable):
            await client.get("a")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_a_call_that_comes_when_no_file_is_left_is_told_so_and_costs_nothing(harness, monkeypatch):
    adapter = harness.sonnet(reply())
    harness.open_mode()
    counted = _moved("inferroute_gateway_overloaded_total", cause="open_files")
    monkeypatch.setattr(open_files, "room_for_a_call", lambda: False)
    refused = await harness.chat()
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "gateway_overloaded"
    assert (refused.headers["retry-after"], refused.headers["x-inferroute-billed"], refused.headers["connection"]) == \
        ("1", "no", "close")
    assert adapter.requests == [] and counted() == 1
    assert (await harness.request("GET", "/v1/models")).status_code == 200  # no call, and it needs no connection
    monkeypatch.undo()


@pytest.mark.asyncio
async def test_a_call_whose_provider_cannot_be_connected_to_gets_the_same_answer(harness):
    second = FakeAdapter(reply())
    harness.providers(anthropic=(*SONNET, FakeAdapter(ProviderError.no_file_left("anthropic"))),
                      other=("claude-sonnet-5-5", ("claude-*",), second))
    harness.open_mode()
    refused = await harness.chat()
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "gateway_overloaded"
    assert (refused.headers["retry-after"], refused.headers["x-inferroute-billed"]) == ("1", "no")
    assert second.requests == []


# The outbox.

def _row(number: int) -> dict:
    return {"row": {"request_id": f"req_{number}"}, "created_at": "2026-12-30T08:00:00+00:00"}


def _kept(outbox: UsageOutbox) -> list[str]:
    return [json.loads(line)["row"]["request_id"] for line in outbox.path.read_text().splitlines()]


@pytest.fixture
def outbox(tmp_path):
    outbox = UsageOutbox(tmp_path / "outbox.jsonl")
    yield outbox
    outbox.close()


@pytest.fixture
def no_file_left(monkeypatch):
    """open() in the outbox fails until it was asked `after` times."""
    def begin(after: float = float("inf")) -> list[str]:
        asked: list[str] = []

        def opened(path, *args, **kwargs):
            asked.append(str(path))
            if len(asked) <= after:
                raise _full()
            return builtins.open(path, *args, **kwargs)

        monkeypatch.setattr(usage_outbox, "open", opened, raising=False)
        monkeypatch.setattr(usage_outbox, "ONE_FILE_EVERY_S", 0)
        return asked
    return begin


def test_a_row_is_kept_when_no_file_can_be_opened(outbox, no_file_left):
    outbox.append(_row(1))
    no_file_left()
    outbox.append(_row(2))
    assert _kept(outbox) == ["req_1", "req_2"] and outbox.writable()


def test_after_a_pass_took_the_outbox_the_row_goes_into_the_new_one(outbox, no_file_left):
    """Another process's pass: this one still has the file that is a claim now, and that no pass reads again."""
    outbox.append(_row(1))
    outbox.path.rename(outbox.path.with_name("outbox.jsonl.replaying.1"))
    asked = no_file_left(after=3)
    outbox.append(_row(2))
    assert _kept(outbox) == ["req_2"] and len(asked) == 4


def test_a_pass_leaves_the_new_outbox_open_and_lets_go_of_the_old(outbox, no_file_left):
    """An open file keeps its room on the disk after it was removed, and a disk that looks full stops the calls."""
    outbox.append(_row(1))
    assert outbox._claim()
    assert os.fstat(outbox._kept.fileno()).st_ino == outbox.path.stat().st_ino
    no_file_left()
    outbox.append(_row(2))
    assert _kept(outbox) == ["req_2"]


def test_a_scrape_lets_go_of_an_outbox_another_process_took(outbox):
    outbox.append(_row(1))
    outbox.path.rename(outbox.path.with_name("outbox.jsonl.replaying.1"))
    assert outbox.writable()
    assert os.fstat(outbox._kept.fileno()).st_ino == outbox.path.stat().st_ino


def test_a_scrape_does_not_wait_for_an_append_on_a_disk_that_hangs(outbox):
    outbox.append(_row(1))
    with outbox._appending:
        assert outbox.writable()


def test_a_row_that_finds_no_file_in_time_goes_to_postgres(outbox, no_file_left, monkeypatch):
    monkeypatch.setattr(usage_outbox, "ONE_FILE_WAIT_S", 0)
    no_file_left()
    with pytest.raises(OSError, match="Too many open files"):
        outbox.append(_row(1))
    assert not outbox.writable()  # that one was refused: now it is true


def test_a_row_asks_for_two_seconds_and_first_lets_go_of_the_file_it_had(outbox, no_file_left, monkeypatch):
    """Its own old file is the one place it can free."""
    outbox.append(_row(1))
    outbox.path.rename(outbox.path.with_name("outbox.jsonl.replaying.1"))
    before, now, every = outbox._kept, [100.0], usage_outbox.ONE_FILE_EVERY_S
    asked = no_file_left()
    monkeypatch.setattr(usage_outbox, "ONE_FILE_EVERY_S", every)

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(usage_outbox, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    with pytest.raises(OSError, match="Too many open files"):
        outbox.append(_row(2))
    assert before.closed and outbox._kept is None
    assert 2.0 < now[0] - 100 < 2.1 and 90 < len(asked) < 110


def test_closing_the_outbox_lets_go_of_both_its_files(outbox):
    outbox.append(_row(1))
    outbox.attempts.begin({"row_id": "a"})
    kept, journal = outbox._kept, outbox.attempts._file
    outbox.close()
    assert kept.closed and journal.closed


def test_other_failures_to_open_it_are_not_waited_out(outbox, monkeypatch):
    outbox.append(_row(1))
    asked = []

    def denied(path, *args, **kwargs):
        asked.append(path)
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(usage_outbox, "open", denied, raising=False)
    with pytest.raises(PermissionError):
        outbox.append(_row(2))
    assert len(asked) == 1


@pytest.mark.asyncio
async def test_a_claim_no_file_could_be_opened_for_waits_and_is_not_said_to_be_unreadable(outbox, no_file_left, caplog):
    outbox.append(_row(1))
    assert outbox._claim()
    wrote = []

    async def write(rows):
        wrote.extend(rows)

    # The pass itself needs one, its lock; the claim finds none.
    lock = outbox.path.with_name("outbox.jsonl.replay.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    outbox._replay_lock = lambda: lock
    no_file_left()
    passed = await outbox.replay_batches(write, 10)
    assert (passed.written, passed.finished, wrote) == (0, False, [])
    assert outbox.unread() == {} and "passed over" not in caplog.text
    del outbox._replay_lock


def test_a_process_with_every_file_open_keeps_its_rows():
    """The real thing: 256 files, all of them open, and rows that come in all the same, before and after a pass."""
    code = """
import json, os, resource, sys, tempfile
from pathlib import Path
from app.gateway.usage_outbox import UsageOutbox
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
folder = Path(tempfile.mkdtemp())
outbox = UsageOutbox(folder / "outbox.jsonl")
outbox.append({"n": 0})
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
taken = []
def take_all():
    try:
        while True:
            taken.append(os.open(os.devnull, os.O_RDONLY))
    except OSError:
        pass
take_all()
for n in range(1, 50):
    outbox.append({"n": n})
os.close(taken.pop())  # one for the pass
assert outbox._claim()
take_all()
for n in range(50, 100):
    outbox.append({"n": n})
for file in taken:
    os.close(file)
print(json.dumps([json.loads(line)["n"] for path in (*outbox._claims(), outbox.path) for line in path.open()]))
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert json.loads(done.stdout) == list(range(100)), done.stderr
