"""A provider that costs next to nothing and answers when it is told to: for loading a gateway, not for timing it.

An OpenAI-compatible chat server in a process of its own, on plain asyncio
streams (about 0.1 ms of CPU a call), so that a busy machine is busy with the
gateway. What a call waits for is in the last message of its prompt:

    "wait 3.5 ..."  answered after 3.5 s, as a model writing a reply takes
    "hold ..."      answered when somebody sends POST /release
    anything else   answered after --latency-ms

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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "llama-3.3-70b-versatile"  # Groq's: priced, so USD caps apply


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
                reply = await self._reply(head.split(b" ", 2)[1].decode(), await reader.readexactly(length))
                body = json.dumps(reply).encode()
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _reply(self, path: str, body: bytes) -> dict:
        if path == "/held":
            return {"held": self._held}
        if path == "/release":
            self._released.set()
            self._released = asyncio.Event()  # the next ones are held again
            return {}
        if path == "/v1/models":
            return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
        request = json.loads(body)
        await self._wait(request["messages"][-1]["content"])
        return {"id": "chatcmpl-load", "object": "chat.completion", "created": 1, "model": request["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 20, "total_tokens": 25}}

    async def _wait(self, prompt: str) -> None:
        if prompt.startswith("hold "):
            self._held += 1
            try:
                await self._released.wait()
            finally:
                self._held -= 1
        else:
            await asyncio.sleep(float(prompt.split()[1]) if prompt.startswith("wait ") else self._latency_s)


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
        asyncio.run(_main(parser.parse_args().latency_ms / 1000))
    except KeyboardInterrupt:
        pass
