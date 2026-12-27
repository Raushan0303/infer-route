"""An OpenAI-compatible provider that costs nothing, for ops/smoke_image.sh: a fixed reply and fixed usage.

Standard library only: it runs in the gateway's image, which has no test tools. A chat whose first
message is "slow" is answered after SLOW_S, so the smoke test can stop the gateway while a call is in flight.
SLOW_S is well past the drain (INFERROUTE_SHUTDOWN_DRAIN_S, 5 s), in which the gateway still serves as ever: a
call that ends inside it says nothing of the time the ones in flight are given afterwards.
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "llama-3.3-70b-versatile"
SLOW_S = 15.0


class Provider(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server's name; the gateway's health check asks /v1/models
        self._send({"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if body["messages"][0]["content"] == "slow":
            time.sleep(SLOW_S)
        self._send({"id": "chatcmpl-smoke", "object": "chat.completion", "created": int(time.time()),
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 20, "total_tokens": 25}})

    def _send(self, reply: dict) -> None:
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    address = (os.environ.get("FAKE_PROVIDER_HOST", "0.0.0.0"), int(os.environ.get("FAKE_PROVIDER_PORT", "8000")))
    ThreadingHTTPServer(address, Provider).serve_forever()
