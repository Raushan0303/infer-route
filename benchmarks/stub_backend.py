"""OpenAI-compatible stub model server with a fixed, configurable latency.

Used by benchmarks/gateway_overhead.py: with a backend whose latency is known
and constant, any extra latency seen through the gateway is the gateway's own.

Usage: python -m benchmarks.stub_backend --port 9100 --latency-ms 50
"""
import argparse
import asyncio
import json
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


def build_app(latency_ms: float) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "stub", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        await asyncio.sleep(latency_ms / 1000)
        if body.get("stream"):
            async def gen():
                chunk = {"choices": [{"delta": {"content": "ok"}, "index": 0}]}
                yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        return {
            "id": "stub-1", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", "stub"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--latency-ms", type=float, default=50.0)
    args = ap.parse_args()
    uvicorn.run(build_app(args.latency_ms), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
