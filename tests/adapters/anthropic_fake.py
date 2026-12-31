"""A fake Claude Messages API for tests: no network, the official SDK on the other end.

The adapter streams every call (stream + get_final_message), so a reply is
served as the SSE event sequence the API sends: message_start, one
start/delta/stop group per content block, message_delta, message_stop.
The SDK accumulates it exactly as it would a real stream.

The SDK runs on httpx2, so the transport is httpx2.MockTransport (an httpx
transport is rejected by the SDK).
"""
import json

import httpx2


def message(*content: dict, model: str = "claude-sonnet-5-5", stop_reason: str = "end_turn",
            usage: dict | None = None, stop_details: dict | None = None, msg_id: str = "msg_1") -> dict:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": usage or {"input_tokens": 10, "output_tokens": 30},
    }


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def tool_use(call_id: str, name: str, arguments: dict) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def thinking(value: str) -> dict:
    return {"type": "thinking", "thinking": value, "signature": "sig"}


def fallback(from_model: str, to_model: str) -> dict:
    return {"type": "fallback", "from": {"model": from_model}, "to": {"model": to_model},
            "trigger": {"type": "refusal"}}


def _block_events(index: int, block: dict) -> list[dict]:
    kind = block["type"]
    if kind == "text":
        start, deltas = {"type": "text", "text": ""}, [{"type": "text_delta", "text": block["text"]}]
    elif kind == "tool_use":
        start = {**block, "input": {}}
        deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
    elif kind == "thinking":
        start = {"type": "thinking", "thinking": "", "signature": ""}
        deltas = [{"type": "thinking_delta", "thinking": block["thinking"]},
                  {"type": "signature_delta", "signature": block["signature"]}]
    else:  # fallback blocks (and other server blocks) arrive whole, without deltas
        start, deltas = block, []
    return (
        [{"type": "content_block_start", "index": index, "content_block": start}]
        + [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        + [{"type": "content_block_stop", "index": index}]
    )


def sse_events(reply: dict) -> list[dict]:
    start_usage = {"input_tokens": reply["usage"].get("input_tokens", 0), "output_tokens": 1}
    for field in ("inference_geo", "cache_creation", "service_tier"):  # message_start alone carries these
        if field in reply["usage"]:
            start_usage[field] = reply["usage"][field]
    first = {**reply, "content": [], "stop_reason": None, "stop_sequence": None, "stop_details": None,
             "usage": start_usage}
    events = [{"type": "message_start", "message": first}]
    for index, block in enumerate(reply["content"]):
        events += _block_events(index, block)
    events.append({
        "type": "message_delta",
        "delta": {"stop_reason": reply["stop_reason"], "stop_sequence": reply["stop_sequence"],
                  "stop_details": reply["stop_details"]},
        "usage": reply["usage"],
    })
    events.append({"type": "message_stop"})
    return events


def sse_body(events: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def sse_response(reply: dict) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body(sse_events(reply)))


def error_response(status: int, error_type: str, detail: str, headers: dict | None = None,
                   error_code: str | None = None) -> httpx2.Response:
    error = {"type": error_type, "message": detail}
    if error_code:
        error["details"] = {"error_code": error_code}
    return httpx2.Response(status, headers=headers or {}, json={"type": "error", "error": error})


def mid_stream_error(error_type: str, detail: str) -> httpx2.Response:
    """A stream that starts fine and then carries an error event (the HTTP status stays 200)."""
    events = sse_events(message(text("partial")))[:2]
    body = sse_body(events) + (
        f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': error_type, 'message': detail}})}\n\n"
    ).encode()
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


class FakeAnthropic:
    """Records each request and answers with the queued replies, the last one repeating.

    A reply is a message dict (served as SSE), an httpx2.Response, or an
    exception to raise from the transport.
    """

    def __init__(self, *replies):
        self.replies = list(replies) or [message(text("ok"))]
        self.requests: list[httpx2.Request] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx2.Response):
            return reply
        return sse_response(reply)

    def http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests if r.content]

    @property
    def last_body(self) -> dict:
        return self.bodies[-1]
