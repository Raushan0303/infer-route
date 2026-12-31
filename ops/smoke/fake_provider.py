"""An OpenAI-compatible provider that costs nothing, for ops/smoke_image.sh and
ops/smoke_deploy.py: a fixed reply and fixed usage, streamed when asked.

Standard library only: it runs in the gateway's image, which has no test tools. A chat whose first
message is "slow" is answered after SLOW_S, so the smoke test can stop the gateway while a call is in flight.
SLOW_S is well past the drain (INFERROUTE_SHUTDOWN_DRAIN_S, 5 s), in which the gateway still serves as ever: a
call that ends inside it says nothing of the time the ones in flight are given afterwards. "fail" is answered 500
and "busy" 429, so that the dashboard has failures to show.
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "llama-3.3-70b-versatile"
SLOW_S = 15.0
FAILURES = {"fail": 500, "busy": 429}


class Provider(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server's name; the gateway's health check asks /v1/models
        self._send({"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        asked = body["messages"][0]["content"]
        if asked == "slow":
            time.sleep(SLOW_S)
        if asked in FAILURES:
            self._send({"error": {"message": asked, "type": "smoke"}}, FAILURES[asked])
            return
        reply = {"id": "chatcmpl-smoke", "created": int(time.time()), "model": body["model"]}
        usage = {"prompt_tokens": 5, "completion_tokens": 20, "total_tokens": 25}
        if body.get("stream"):
            reply["object"] = "chat.completion.chunk"
            chunks = [{**reply, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]},
                      {**reply, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                      {**reply, "choices": [], "usage": usage}]
            events = [json.dumps(chunk) for chunk in chunks] + ["[DONE]"]
            self._write(200, "text/event-stream", "".join(f"data: {event}\n\n" for event in events).encode())
            return
        choice = {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        self._send({**reply, "object": "chat.completion", "choices": [choice], "usage": usage})

    def _send(self, reply: dict, status: int = 200) -> None:
        self._write(status, "application/json", json.dumps(reply).encode())

    def _write(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    address = (os.environ.get("FAKE_PROVIDER_HOST", "0.0.0.0"), int(os.environ.get("FAKE_PROVIDER_PORT", "8000")))
    ThreadingHTTPServer(address, Provider).serve_forever()
