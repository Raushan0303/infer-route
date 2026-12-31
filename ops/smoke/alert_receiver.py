"""The person and the dead man's switch of ops/smoke_deploy.py: keeps each alert Alertmanager posts to it.

GET / answers all of them, oldest first: the path each came to (/inferroute/page, /ticket, /watchdog), when, its
name and whether it fires or is resolved. Standard library only: it runs in the gateway's image.
"""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

received: list[dict] = []


class Receiver(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        notification = json.loads(self.rfile.read(int(self.headers["content-length"])))
        for alert in notification["alerts"]:
            received.append({"path": self.path, "at": time.time(), "alert": alert["labels"]["alertname"],
                             "status": alert["status"], "summary": alert["annotations"].get("summary", "")})
        self._send([])

    def do_GET(self) -> None:  # noqa: N802
        self._send(received)

    def _send(self, reply: list[dict]) -> None:
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 80), Receiver).serve_forever()
