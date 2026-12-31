"""A provider that costs next to nothing and answers when it is told to: for loading a gateway, not for timing it.

An OpenAI-compatible chat server, and a Claude (/v1/messages, which the
gateway always reads as a stream), in a process of its own on asyncio streams
(about 0.1 ms of CPU a call), so that a busy machine is busy with the
gateway. What a call waits for is in the last message of its prompt:

    "wait 3.5 ..."      answered after 3.5 s, as a model writing a reply takes
    "hold ..."          answered when somebody sends POST /release
    "write 500 20 ..."  a reply of 500 chunks ("w0 w1 ..."), one every 20 ms: as a stream
                        when the call asks for one, else whole once they would be written
    anything else       answered after --latency-ms

GET /held says how many calls are waiting for /release.

SlowProvider starts it and asks it those things. benchmarks/gateway_figures.py
and tests/smoke/test_busy_gateway.py use it.
"""
import argparse
import asyncio
import json
import subprocess
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import uvloop

ROOT = Path(__file__).resolve().parent.parent
MODEL = "llama-3.3-70b-versatile"  # Groq's: priced, so USD caps apply
CLAUDE_MODEL = "claude-haiku-5-5"


class _Server:

    def __init__(self, latency_s: float) -> None:
        self._latency_s = latency_s
        self._released = asyncio.Event()
        self._held = 0

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                               if line.lower().startswith(b"content-length:")), 0)
                path, body = head.split(b" ", 2)[1].partition(b"?")[0].decode(), await reader.readexactly(length)
                request = json.loads(body) if path in ("/v1/chat/completions", "/v1/messages") else {}
                if request.get("stream"):
                    await self._stream(writer, _claude_events(request) if path == "/v1/messages" else _chunks(request),
                                       request)
                    if b"\r\nconnection: close" in head.lower():
                        break
                    continue
                reply = await self._reply(path, request)
                body = json.dumps(reply).encode()
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
                await writer.drain()
                if b"\r\nconnection: close" in head.lower():
                    break
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _stream(self, writer: asyncio.StreamWriter, events: Iterator[tuple[int | None, bytes]],
                      request: dict) -> None:
        """Send each (number of the piece of text it holds, SSE event) when that piece is due."""
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
        clock = asyncio.get_running_loop().time
        _, gap_s = _length(_prompt(request))
        started = clock()
        for piece, event in events:
            if piece is not None and (early := started + piece * gap_s - clock()) > 0:
                await asyncio.sleep(early)
            writer.write(b"%x\r\n%b\r\n" % (len(event), event))
            await writer.drain()
        writer.write(b"0\r\n\r\n")
        await writer.drain()

    async def _reply(self, path: str, request: dict) -> dict:
        if path == "/held":
            return {"held": self._held}
        if path == "/release":
            self._released.set()
            self._released = asyncio.Event()  # the next ones are held again
            return {}
        if path.startswith("/v1/models"):
            return {"object": "list", "has_more": False, "data": [
                {"id": MODEL, "object": "model"},
                {"id": CLAUDE_MODEL, "type": "model", "display_name": "Claude", "created_at": "2025-01-01T00:00:00Z"}]}
        prompt = _prompt(request)
        await self._wait(prompt)
        text, tokens = "ok", 20
        if prompt.startswith("write "):
            tokens, _ = _length(prompt)
            text = "".join(f"w{piece} " for piece in range(tokens))
        return {"id": "chatcmpl-load", "object": "chat.completion", "created": 1, "model": request["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": _usage(tokens)}

    async def _wait(self, prompt: str) -> None:
        if prompt.startswith("hold "):
            self._held += 1
            try:
                await self._released.wait()
            finally:
                self._held -= 1
        elif prompt.startswith("write "):
            pieces, gap_s = _length(prompt)
            await asyncio.sleep(pieces * gap_s)
        else:
            await asyncio.sleep(float(prompt.split()[1]) if prompt.startswith("wait ") else self._latency_s)


def _prompt(request: dict) -> str:
    content = request["messages"][-1]["content"]
    return content if isinstance(content, str) else content[-1]["text"]  # Claude's is a list of blocks


def _length(prompt: str) -> tuple[int, float]:
    """(pieces of text, seconds between two) of a "write" prompt; one piece, at once, for any other."""
    if not prompt.startswith("write "):
        return 1, 0.0
    _, pieces, gap_ms, *_ = prompt.split()
    return int(pieces), float(gap_ms) / 1000


def _usage(tokens: int) -> dict:
    return {"prompt_tokens": 5, "completion_tokens": tokens, "total_tokens": 5 + tokens}


def _chunks(request: dict) -> Iterator[tuple[int | None, bytes]]:
    """A reply as OpenAI streams it, with its usage at the end."""
    def chunk(choices: list, **more) -> bytes:
        return b"data: " + json.dumps({"id": "chatcmpl-load", "object": "chat.completion.chunk", "created": 1,
                                       "model": request["model"], "system_fingerprint": "fp_load", "choices": choices,
                                       **more}).encode() + b"\n\n"

    pieces, _ = _length(_prompt(request))
    yield None, chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
    for piece in range(pieces):
        yield piece, chunk([{"index": 0, "delta": {"content": f"w{piece} "}, "finish_reason": None}])
    yield None, chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}])
    yield None, chunk([], usage=_usage(pieces)) + b"data: [DONE]\n\n"


def _claude_events(request: dict) -> Iterator[tuple[int | None, bytes]]:
    """The same reply as Claude streams it."""
    def event(kind: str, **fields) -> bytes:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n".encode()

    pieces, _ = _length(_prompt(request))
    yield None, event("message_start", message={
        "id": "msg_load", "type": "message", "role": "assistant", "model": request["model"], "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1}})
    yield None, event("content_block_start", index=0, content_block={"type": "text", "text": ""})
    for piece in range(pieces):
        yield piece, event("content_block_delta", index=0, delta={"type": "text_delta", "text": f"w{piece} "})
    yield None, event("content_block_stop", index=0)
    yield None, event("message_delta", delta={"stop_reason": "end_turn", "stop_sequence": None},
                      usage={"output_tokens": pieces})
    yield None, event("message_stop")


class SlowProvider:
    """The server in a process of its own while the context is open."""

    def __init__(self, latency_ms: float = 0) -> None:
        self._latency_ms = latency_ms

    def __enter__(self) -> "SlowProvider":
        self._process = subprocess.Popen(
            [sys.executable, "-m", "benchmarks.slow_provider", "--latency-ms", str(self._latency_ms)],
            cwd=ROOT, stdout=subprocess.PIPE, text=True)
        assert self._process.stdout is not None
        self._root = f"http://127.0.0.1:{int(self._process.stdout.readline())}"
        self.url = f"{self._root}/v1"
        return self

    def __exit__(self, *failure) -> None:
        self._process.terminate()
        self._process.communicate()

    def held(self) -> int:
        with urllib.request.urlopen(f"{self._root}/held", timeout=30) as reply:
            return json.loads(reply.read())["held"]

    def release(self) -> None:
        urllib.request.urlopen(urllib.request.Request(f"{self._root}/release", data=b""), timeout=30).close()


async def _main(latency_s: float) -> None:
    server = await asyncio.start_server(_Server(latency_s).serve, "127.0.0.1", 0, backlog=2048)
    print(server.sockets[0].getsockname()[1], flush=True)
    await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latency-ms", type=float, default=0)
    try:
        uvloop.run(_main(parser.parse_args().latency_ms / 1000))  # a stream is many small writes
    except KeyboardInterrupt:
        pass
