"""A stop with calls still running: the real process, a provider that does not answer in time, the real OpenAI SDK.

A deploy stops one gateway while others serve. The SDK, at its defaults,
repeats a call that got a bare 500 or a dropped connection at whichever
gateway it reaches next, and the tenant paid the provider twice. So the count
here is the provider's: one call. (tests/gateway/test_stop_ends_calls.py has
every kind of call, in process.) The processes are started and stopped as in
tests/test_entrypoint.py, whose environment lets them call nothing beyond
this machine.
"""
from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path

import httpx2
import openai
import pytest

from app.observability.log_writer import FLUSH_S
from tests.adapters.loopback_server import Held, answer, loopback
from tests.test_entrypoint import EXIT_SLACK_S, _get, _wait_for_exit, start_gateway  # noqa: F401 - a fixture

MODEL = "slow-model"
MESSAGES = [{"role": "user", "content": "hi"}]
CHUNK = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
         "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}


def _slow_provider(served: int, body: dict | None):
    """Holds each chat for longer than any test; its list of models (the health probe) comes at once."""
    if body is None:
        return answer({"object": "list", "data": [{"id": MODEL, "object": "model"}]})
    if body.get("stream"):
        first = f"data: {json.dumps(CHUNK)}\n\n".encode()  # and then nothing: the promised length never comes
        return (b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: 100000\r\n\r\n" + first)
    return Held(600)


def _slow_once():
    """The first chat is held; one repeated is answered, so a caller that pays twice sees nothing of it."""
    seen = []

    def provider(served: int, body: dict | None):
        if body is None or not seen:
            seen.extend([body] if body else [])
            return _slow_provider(served, body)
        return answer({"id": "c2", "object": "chat.completion", "created": 1, "model": MODEL, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    return provider


def _chats(provider) -> int:
    return sum(body is not None for body in provider.received)


def _settings(provider, **extra: str) -> dict[str, str]:
    return {"INFERROUTE_VLLM_BASE_URL": f"{provider.url}/v1", "INFERROUTE_VLLM_DEFAULT_MODEL": MODEL,
            "INFERROUTE_SHUTDOWN_DRAIN_S": "0", "INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S": "1",
            "INFERROUTE_FINISHING_STREAMS_GRACE_S": "0",
            "INFERROUTE_QUOTA_ENABLED": "false",  # it refuses a call while Redis, which these have not, is away
            **extra}


class _LoadBalancer(httpx2.AsyncHTTPTransport):
    """The first try goes to the first gateway, every later one to the last, as when a deploy took the first away."""

    def __init__(self, *ports: int):
        super().__init__()
        self._ports = ports
        self.tries = 0

    async def handle_async_request(self, request):
        port = self._ports[0] if self.tries == 0 else self._ports[-1]
        self.tries += 1
        request.url = request.url.copy_with(port=port)
        return await super().handle_async_request(request)


def _sdk(*gateways) -> openai.AsyncOpenAI:
    port = gateways[0].port
    return openai.AsyncOpenAI(api_key="not-checked-in-open-mode", base_url=f"http://127.0.0.1:{port}/v1",
                              http_client=httpx2.AsyncClient(transport=_LoadBalancer(*(g.port for g in gateways))))


async def _until_asked(provider, call: asyncio.Task) -> None:
    async with asyncio.timeout(60):
        while not _chats(provider):
            assert not call.done(), call.exception()
            await asyncio.sleep(0.02)


async def _ended(gateway, within_s: float) -> None:
    assert await asyncio.to_thread(_wait_for_exit, gateway.process, within_s) is not None, "the stop did not end"


def _kept(outbox: Path) -> tuple[list[dict], int]:
    """The usage rows on disk (Postgres is away in these tests), and the attempts left open for the next start."""
    lines = [json.loads(line) for file in outbox.parent.glob(f"{outbox.name}.v3*") if not file.name.endswith(".lock")
             for line in file.read_text().splitlines()]  # the rows, those a last pass had taken up, and the attempts
    return ([line["row"] for line in lines if "row" in line],
            sum("begin" in line for line in lines) - sum("end" in line for line in lines))


@pytest.mark.asyncio
async def test_a_plain_call_cut_by_a_stop_is_paid_once(start_gateway, tmp_path):  # noqa: F811
    async with loopback(_slow_once()) as provider:
        first = start_gateway(**_settings(provider))
        other = start_gateway(**_settings(provider, INFERROUTE_USAGE_OUTBOX_PATH=str(tmp_path / "other.jsonl")))
        for gateway in (first, other):
            await asyncio.to_thread(gateway.wait_until_healthy)
        async with _sdk(first, other) as sdk:
            call = asyncio.create_task(sdk.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60))
            await _until_asked(provider, call)
            first.process.send_signal(signal.SIGTERM)
            [error] = await asyncio.gather(call, return_exceptions=True)
        assert _chats(provider) == 1, "the SDK repeated a call the provider may bill"
        assert isinstance(error, openai.InternalServerError)
        reply = error.response
        assert (reply.status_code, error.code) == (504, "gateway_stopped_maybe_billed")
        assert (reply.headers["x-inferroute-billed"], reply.headers["x-should-retry"]) == ("maybe", "false")
        await _ended(first, 5 + EXIT_SLACK_S)
    rows, open_attempts = _kept(tmp_path / "usage_outbox.jsonl")
    assert [(row["routing_decision"], row["request_id"]) for row in rows] == [
        ("attempt:unanswered", reply.headers["x-request-id"])]
    assert open_attempts == 0, "its bill waited for the next start"
    assert "Ended 1 calls" in first.output()


@pytest.mark.asyncio
async def test_a_stream_cut_by_a_stop_ends_with_an_error_the_sdk_raises(start_gateway):  # noqa: F811
    async with loopback(_slow_provider) as provider:
        gateway = start_gateway(**_settings(provider))
        await asyncio.to_thread(gateway.wait_until_healthy)
        said = []
        async with _sdk(gateway) as sdk:
            stream = await sdk.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True, timeout=60)
            with pytest.raises(openai.APIError, match="^The gateway stopped"):
                async for chunk in stream:
                    if chunk.choices[0].delta.content:
                        said.append(chunk.choices[0].delta.content)
                        gateway.process.send_signal(signal.SIGTERM)
        assert said == ["Hello"] and _chats(provider) == 1
        await _ended(gateway, 5 + EXIT_SLACK_S)


@pytest.mark.asyncio
@pytest.mark.parametrize("again", [signal.SIGINT, signal.SIGTERM])
async def test_a_second_signal_neither_hangs_the_stop_nor_loses_the_reply(start_gateway, again, tmp_path):  # noqa: F811
    # A second Ctrl-C ends the calls at once; a second SIGTERM changes nothing, and they end when their time is over.
    calls_get_s = 600 if again == signal.SIGINT else 2
    async with loopback(_slow_provider) as provider:
        gateway = start_gateway(**_settings(provider, INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S=str(calls_get_s)))
        await asyncio.to_thread(gateway.wait_until_healthy)
        async with _sdk(gateway) as sdk:
            call = asyncio.create_task(sdk.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60))
            await _until_asked(provider, call)
            gateway.process.send_signal(again)
            await asyncio.sleep(0.5)
            assert not call.done()
            gateway.process.send_signal(again)
            with pytest.raises(openai.InternalServerError) as raised:
                await call
        assert raised.value.code == "gateway_stopped_maybe_billed" and _chats(provider) == 1
        await _ended(gateway, 5 + EXIT_SLACK_S)
    rows, open_attempts = _kept(tmp_path / "usage_outbox.jsonl")
    assert len(rows) == 1 and open_attempts == 0


@pytest.mark.asyncio
async def test_a_stop_that_is_forced_still_gives_a_slow_reader_the_lines_that_wait(start_gateway):  # noqa: F811
    """SIGTERM, then Ctrl-C: uvicorn skips the lifespan's end, which writes the log out, and the raised SIGTERM ends the
    process on the spot. Of three usage rows a full disk had refused, whose only record was a line, none came out."""
    async with loopback(_slow_provider) as provider:
        gateway = start_gateway(**_settings(provider, INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S="600",
                                            INFERROUTE_RATE_LIMIT_ENABLED="false"))
        await asyncio.to_thread(gateway.wait_until_healthy)
        nowhere = gateway.url("/v1/" + "x" * 1000)  # nobody reads yet: this fills the pipe three times
        assert {await asyncio.to_thread(_get, nowhere) for _ in range(200)} == {404}
        async with _sdk(gateway) as sdk:
            call = asyncio.create_task(sdk.chat.completions.create(model=MODEL, messages=MESSAGES, timeout=60))
            await _until_asked(provider, call)
            gateway.process.send_signal(signal.SIGTERM)
            await asyncio.sleep(0.5)
            gateway.process.send_signal(signal.SIGINT)
            with pytest.raises(openai.InternalServerError):
                await call
        await asyncio.sleep(0.5)  # a reader that was away for a moment, and less than FLUSH_S
        log = await asyncio.wait_for(asyncio.to_thread(gateway.process.stdout.read), 60)
        await _ended(gateway, EXIT_SLACK_S)
    lines = [json.loads(line)["message"] for line in log.decode().splitlines()]
    assert "Finished server process" in lines[-1] and gateway.process.returncode == -signal.SIGTERM


AS_THE_FIRST_PROCESS_OF_A_CONTAINER = """
import signal
signal.signal(signal.SIGTERM, signal.SIG_IGN)  # so the signal that uvicorn raises at its end does nothing
from app import serve
raise SystemExit(serve.main([]))
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("argv, returncode", [
    (("-m", "app.serve"), -signal.SIGTERM), (("-c", AS_THE_FIRST_PROCESS_OF_A_CONTAINER), 0)], ids=["process", "container"])
async def test_a_stop_whose_log_nobody_reads_gives_each_call_its_reply_and_ends(
        start_gateway, tmp_path, argv, returncode):  # noqa: F811
    """It did not end in 75 s: SIGKILL, no reply for 8 calls, and each was billed at its bound (RUN6-4)."""
    reply = answer({"id": "c", "object": "chat.completion", "created": 1, "model": MODEL, "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    def provider_works(served: int, body: dict | None):
        return _slow_provider(served, body) if body is None else Held(2, reply)

    async with loopback(provider_works) as provider:
        gateway = start_gateway(argv, **_settings(provider, INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S="60",
                                                  INFERROUTE_RATE_LIMIT_ENABLED="false"))
        await asyncio.to_thread(gateway.wait_until_healthy)
        # start_gateway reads the log only once the process is over: this fills the pipe three times.
        nowhere = gateway.url("/v1/" + "x" * 1000)
        assert {await asyncio.to_thread(_get, nowhere) for _ in range(200)} == {404}
        async with _sdk(gateway) as sdk:
            calls = [asyncio.create_task(sdk.chat.completions.create(  # each its own: equal ones may share an answer
                model=MODEL, messages=[{"role": "user", "content": f"hi {number}"}], timeout=60)) for number in range(8)]
            async with asyncio.timeout(60):
                while _chats(provider) < 8:
                    assert not any(call.done() for call in calls)
                    await asyncio.sleep(0.02)
            gateway.process.send_signal(signal.SIGTERM)
            answers = await asyncio.gather(*calls)
        assert [one.choices[0].message.content for one in answers] == ["ok"] * 8 and _chats(provider) == 8
        await _ended(gateway, FLUSH_S + EXIT_SLACK_S)
    assert gateway.process.returncode == returncode
    rows, open_attempts = _kept(tmp_path / "usage_outbox.jsonl")
    assert len(rows) == 8 and open_attempts == 0


STUBBORN = '''
import asyncio
from app import serve
from app.main import app

async def stubborn():
    print("stubborn call began", flush=True)
    while True:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass

app.add_api_route("/v1/stubborn", stubborn)
serve.ENDING_S, serve.LEAVE_WITHIN_S = 1, 1.0
raise SystemExit(serve.main([]))
'''


@pytest.mark.asyncio
@pytest.mark.parametrize("forced", [False, True])
async def test_a_call_that_ignores_its_cancel_does_not_hold_the_stop(start_gateway, forced):  # noqa: F811
    # SIGINT: on a SIGTERM uvicorn ends by raising the signal, which the first process of a container ignores, so there
    # too the loop is closed, and closing waits for every task.
    async with loopback(_slow_provider) as provider:
        gateway = start_gateway(("-c", STUBBORN), **_settings(provider, INFERROUTE_SHUTDOWN_STEP_TIMEOUT_S="0.5"))
        await asyncio.to_thread(gateway.wait_until_healthy)
        async with httpx2.AsyncClient() as client:
            call = asyncio.create_task(client.get(gateway.url("/v1/stubborn"), timeout=60))
            await asyncio.sleep(0.5)
            gateway.process.send_signal(signal.SIGINT)
            if forced:
                await asyncio.sleep(0.5)
                gateway.process.send_signal(signal.SIGINT)
            await _ended(gateway, 5 + EXIT_SLACK_S)
            with pytest.raises(httpx2.HTTPError):
                await call
    said = gateway.output()
    assert "stubborn call began" in said
    assert forced or "'books of the calls cut off' took more than" in said  # a step of the lifespan's end
    assert "Something still runs 1 s after the last step of the stop" in said and gateway.process.returncode == 1
