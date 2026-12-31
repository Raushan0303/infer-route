"""X-InferRoute-Billed: every error reply says whether a provider may have charged for the call (package 6).

The billing contract shared with meshloop: no (nothing was charged), maybe
(the request reached a provider and no answer came back), yes (a provider
charged and the reply was lost). The status stays what it was, so an older
client keeps working; the code says the same thing as the header. meshloop
retries 502 and 504 by status, and before this a "may still bill" 504 had the
same code as "nothing billed": one call could be paid for three times
(X-MAYBE-BILLED-CODE).
"""
import json

import httpx
import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamStart, TextDelta
from app.gateway import routes
from app.gateway.billing_signal import BILLED_HEADER, BilledHeaderMiddleware, mark_billed, most
from app.gateway.models import InferRouteUsage
from tests.gateway.app_harness import FakeAdapter, reply

SONNET = ("claude-sonnet-5-5", ("claude-*",))


def timed_out() -> ProviderError:
    return ProviderError.no_answer("anthropic", "timed out waiting for Anthropic", model="claude-sonnet-5-5")


def dropped() -> ProviderError:
    return ProviderError.no_answer("anthropic", "the connection dropped", model="claude-sonnet-5-5", status=502)


def failed() -> ProviderError:
    return ProviderError.unavailable("anthropic", "internal error", status=500)


def sse_errors(body: str) -> list[dict]:
    events = [json.loads(e[len("data: "):]) for e in body.split("\n\n") if e.startswith("data: {")]
    return [e["error"] for e in events if "error" in e]


@pytest.mark.parametrize("levels,expected", [
    ((), "no"), (("no",), "no"), (("maybe", "no"), "maybe"), (("no", "yes", "maybe"), "yes"),
    ((None, "maybe"), "maybe"), (("bogus",), "no"),
])
def test_the_stronger_level_wins_and_an_unknown_one_counts_as_no(levels, expected):
    assert most(*levels) == expected


def test_marking_outside_a_request_changes_nothing():
    mark_billed("yes")  # no request is being served: a no-op, not an error


@pytest.mark.asyncio
async def test_a_timeout_after_the_request_went_out_is_a_504_that_says_maybe_billed(harness):
    harness.open_mode()
    adapter = harness.sonnet(timed_out())
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 504  # unchanged, so an older client works as before
    assert r.headers[BILLED_HEADER] == "maybe"
    error = r.json()["error"]
    assert (error["code"], error["billed"]) == ("upstream_timeout_maybe_billed", "maybe")
    assert "billed again" in error["message"]
    assert len(adapter.requests) == 1  # never sent to a second provider


@pytest.mark.asyncio
async def test_a_connection_dropped_while_the_reply_was_awaited_is_a_502_that_says_maybe_billed(harness):
    harness.open_mode()
    harness.sonnet(dropped())
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (502, "maybe")
    assert r.json()["error"]["code"] == "upstream_disconnected_maybe_billed"


@pytest.mark.asyncio
async def test_a_billed_reply_that_must_not_be_used_says_billed_yes_and_keeps_its_own_code(harness):
    harness.open_mode()
    harness.sonnet(ProviderError.unusable_reply("anthropic", "the reply broke the schema",
                                                code="schema_validation_failed", billed=reply()))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (502, "yes")
    error = r.json()["error"]
    assert (error["code"], error["billed"]) == ("schema_validation_failed", "yes")


@pytest.mark.asyncio
async def test_providers_that_failed_without_running_the_call_say_not_billed_and_have_no_billed_field(harness):
    harness.open_mode()
    first, second = FakeAdapter(failed()), FakeAdapter(failed())
    harness.providers(anthropic=(*SONNET, first), backup=(*SONNET, second))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (502, "no")  # meshloop may retry it
    assert r.json()["error"]["code"] == "upstream_error" and "billed" not in r.json()["error"]
    assert len(first.requests) == len(second.requests) == 1  # the failover still ran


@pytest.mark.asyncio
async def test_a_gateway_bug_during_an_attempt_may_have_been_billed(harness):
    # Not a provider's answer: nothing says whether the request had gone out.
    harness.open_mode()
    harness.sonnet(RuntimeError("a bug in the adapter"))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (502, "maybe")


@pytest.mark.asyncio
async def test_every_provider_rate_limited_says_not_billed(harness):
    harness.open_mode()
    harness.sonnet(ProviderError.from_status("anthropic", 429, "slow down", retry_after_s=3))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (429, "no")


@pytest.mark.asyncio
async def test_errors_from_every_layer_carry_the_header(harness):
    harness.keys_mode()
    harness.sonnet()
    unauthenticated = await harness.chat("ir_not_a_real_key", max_tokens=50)  # auth middleware's 401
    assert (unauthenticated.status_code, unauthenticated.headers[BILLED_HEADER]) == (401, "no")
    key = await harness.issue()
    invalid = await harness.chat(key, max_tokens=50, bogus_field=1)  # the route's own 400
    assert (invalid.status_code, invalid.headers[BILLED_HEADER]) == (400, "no")
    missing = await harness.request("GET", "/v1/no-such-path", key=key)  # Starlette's 404
    assert (missing.status_code, missing.headers[BILLED_HEADER]) == (404, "no")


@pytest.mark.asyncio
async def test_a_success_carries_no_billed_header(harness):
    harness.open_mode()
    harness.sonnet()
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 200 and BILLED_HEADER not in r.headers


@pytest.mark.asyncio
async def test_a_crash_after_the_provider_billed_the_reply_says_billed_yes(harness, monkeypatch):
    # The reply arrived and was paid for; the gateway then failed. Its 500 knows nothing of the
    # reply, so the request's own record decides: a client that retries pays a second time.
    harness.open_mode()
    harness.sonnet()

    def crash(*args, **kwargs):
        raise RuntimeError("a bug while writing the reply")

    monkeypatch.setattr(routes, "chat_completion", crash)
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.json()["error"]["code"]) == (500, "internal_error")
    assert r.headers[BILLED_HEADER] == "yes"


@pytest.mark.asyncio
async def test_a_crash_before_any_provider_was_called_says_not_billed(harness, monkeypatch):
    harness.open_mode()
    adapter = harness.sonnet()

    async def crash(*args, **kwargs):
        raise RuntimeError("a bug before routing")

    monkeypatch.setattr(routes, "_serve", crash)
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (500, "no")
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_a_stream_that_times_out_before_its_reply_starts_has_the_header(harness):
    harness.open_mode()
    harness.sonnet(timed_out())
    r = await harness.chat(max_tokens=50, stream=True)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (504, "maybe")
    assert r.json()["error"]["code"] == "upstream_timeout_maybe_billed"


@pytest.mark.asyncio
async def test_a_stream_cut_off_after_its_200_says_maybe_billed_in_its_error_event(harness):
    harness.open_mode()
    harness.sonnet([StreamStart("msg_1", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=5, output_tokens=0)),
                    TextDelta("half"), ProviderError("anthropic", FailureKind.PROVIDER, 529, "Overloaded")])
    r = await harness.chat(max_tokens=50, stream=True)
    assert r.status_code == 200 and BILLED_HEADER not in r.headers  # the 200 went out before the failure
    [error] = sse_errors(r.text)
    assert (error["code"], error["billed"]) == ("stream_cut_off_maybe_billed", "maybe")


@pytest.mark.asyncio
async def test_a_streamed_reply_that_must_not_be_used_says_billed_yes_in_its_error_event(harness):
    harness.open_mode()
    harness.sonnet([StreamStart("msg_1", "claude-sonnet-5-5"), TextDelta("half"),
                    ProviderError.unusable_reply("anthropic", "the reply left out text already sent",
                                                 code="streamed_text_withdrawn", billed=reply())])
    r = await harness.chat(max_tokens=50, stream=True)
    [error] = sse_errors(r.text)
    assert (error["code"], error["billed"]) == ("streamed_text_withdrawn", "yes")


@pytest.mark.asyncio
async def test_the_header_keeps_the_stronger_of_the_error_s_and_the_request_s_own_record():
    async def app(scope, receive, send):
        scope["state"]["inferroute_billed"] = "maybe"  # what mark_billed records
        await send({"type": "http.response.start", "status": 502, "headers": [(b"x-inferroute-billed", b"no")]})
        await send({"type": "http.response.body", "body": b"{}"})

    async def ok(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    for inner, expected in ((app, "maybe"), (ok, None)):
        transport = httpx.ASGITransport(app=BilledHeaderMiddleware(inner))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/")
        assert r.headers.get(BILLED_HEADER) == expected


@pytest.mark.asyncio
async def test_a_maybe_or_yes_also_says_x_should_retry_false_and_a_no_leaves_retries_to_the_client(harness):
    # The OpenAI and Anthropic SDKs (and meshloop before it read X-InferRoute-Billed) honour
    # x-should-retry, so a client that knows nothing of the billing header still does not pay twice.
    harness.open_mode()
    harness.sonnet(timed_out())
    maybe = await harness.chat(max_tokens=50)
    assert (maybe.headers[BILLED_HEADER], maybe.headers["x-should-retry"]) == ("maybe", "false")
    harness.sonnet(ProviderError.unusable_reply("anthropic", "the reply broke the schema",
                                                code="schema_validation_failed", billed=reply()))
    yes = await harness.chat(max_tokens=50)
    assert (yes.headers[BILLED_HEADER], yes.headers["x-should-retry"]) == ("yes", "false")
    harness.sonnet(failed())
    no = await harness.chat(max_tokens=50)
    assert no.headers[BILLED_HEADER] == "no" and "x-should-retry" not in no.headers


@pytest.mark.asyncio
async def test_the_openai_sdk_does_not_retry_a_call_that_may_have_been_billed(harness):
    import httpx2
    import openai

    from app.main import app
    harness.open_mode()
    adapter = harness.sonnet(timed_out())
    client = openai.AsyncOpenAI(api_key="ir-test-key", base_url="http://test/v1", max_retries=2,
                                http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),
                                                               base_url="http://test"))
    with pytest.raises(openai.APIStatusError) as caught:
        await client.chat.completions.create(model="claude-sonnet-5-5", max_tokens=50,
                                             messages=[{"role": "user", "content": "hi"}])
    assert caught.value.status_code == 504 and caught.value.response.headers[BILLED_HEADER] == "maybe"
    assert len(adapter.requests) == 1  # one paid attempt, where the SDK's own rule would make three


@pytest.mark.parametrize("status,code,cause", [
    (504, "upstream_timeout_maybe_billed", "provider_timeout"),
    (502, "upstream_disconnected_maybe_billed", "provider_error"),
    (504, "request_deadline_exceeded", "deadline"),
    (499, "client_closed_request", "client_closed"),
])
def test_the_new_codes_keep_a_cause_from_the_fixed_list(status, code, cause):
    # Package 10's metrics and access line name a cause from a fixed list: the maybe-billed codes are
    # still a provider's failure, and the deadline gets a cause of its own.
    from app.observability.access_log import error_cause
    assert error_cause(status, code, provider_tried=True) == cause


class _EmbeddingNeverAnswers:
    """A RAG service whose query embedding gets no answer, through the real embeddings client."""

    def __init__(self, error: type[httpx.TransportError]):
        from app.rag.embeddings import RAGEmbeddingService

        def raise_it(request):
            raise error("no answer", request=request)

        self.embeddings = RAGEmbeddingService(api_key="sk-test", transport=httpx.MockTransport(raise_it))

    async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
        await self.embeddings.embed_with_usage([query])
        raise AssertionError("the embedding answered")


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.RemoteProtocolError], ids=["timeout", "dropped"])
@pytest.mark.asyncio
async def test_a_chat_retrieval_whose_embedding_got_no_answer_is_not_billed(harness, error, stream):
    # SK-P6-2: the header speaks of the model call, and none was made. A maybe here sent x-should-retry:
    # false and paused meshloop's runs over a model call nobody made. It is the 502 it was before package 6,
    # and a client may retry it. Changed on purpose (lane flow): the embedding, which its provider may have
    # billed, is booked on its own, as a billed retrieval is; its hold used to be given back whole.
    adapter = harness.sonnet(reply())
    harness.open_mode()
    harness.set_state(rag_service=_EmbeddingNeverAnswers(error))
    r = await harness.chat(max_tokens=50, namespace="docs", stream=stream)
    assert (r.status_code, r.headers[BILLED_HEADER]) == (502, "no")
    assert "x-should-retry" not in r.headers
    body = r.json()["error"]
    assert body["code"] == "upstream_error" and "billed" not in body
    assert "query embedding" in body["message"]
    assert adapter.requests == []
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["model"], row["cost_status"]) == (
        "attempt:unanswered", "text-embedding-3-small", "unknown")


@pytest.mark.asyncio
async def test_a_rag_query_whose_embedding_got_no_answer_still_says_maybe(harness):
    # On /v1/rag/query the embedding is the call itself: the API may have run it, so it stays a maybe.
    harness.open_mode()
    harness.set_state(rag_service=_EmbeddingNeverAnswers(httpx.ReadTimeout))
    r = await harness.request("POST", "/v1/rag/query", json={"query": "where is it"})
    assert (r.status_code, r.headers[BILLED_HEADER]) == (504, "maybe")
    assert r.json()["error"]["code"] == "upstream_timeout_maybe_billed"
