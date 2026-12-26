"""Each golden reply (tests/contract/golden/) is what today's gateway answers (Q-07).

meshloop's tests replay these files; a reply that changed here without its file changing would leave
meshloop testing against a gateway that no longer exists. On a change to the wire made on purpose, run
`python -m tests.contract.golden --write` and send the files to meshloop with it.
"""
import json

import pytest

from tests.contract.golden import CASES, GOLDEN, path_of, record, render


def test_every_golden_file_has_its_case_and_every_case_its_file():
    assert sorted(p.stem for p in GOLDEN.glob("*.json")) == sorted(c.name for c in CASES)


@pytest.mark.asyncio
@pytest.mark.parametrize("chosen", CASES, ids=[c.name for c in CASES])
async def test_the_gateway_still_answers_as_its_golden_file_says(chosen, monkeypatch, tmp_path):
    golden = await record(chosen, monkeypatch, tmp_path)
    recorded = path_of(chosen.name).read_text()
    assert render(golden) == recorded, (
        f"{chosen.name}: the reply changed. If on purpose, run python -m tests.contract.golden --write\n"
        f"now:  {json.dumps(golden['response'])[:1500]}\nfile: {json.dumps(json.loads(recorded)['response'])[:1500]}")


def test_the_files_cover_each_class_a_client_must_tell_apart():
    statuses = {json.loads(path_of(c.name).read_text())["response"]["status"] for c in CASES}
    assert {200, 400, 401, 402, 403, 404, 413, 429, 500, 502, 503, 504} <= statuses
    should = {c.client_should for c in CASES}
    assert should == {"use", "retry", "not retry"}


@pytest.mark.parametrize("chosen", CASES, ids=[c.name for c in CASES])
def test_each_file_is_the_reply_its_name_says(chosen):
    golden = json.loads(path_of(chosen.name).read_text())
    status = golden["response"]["status"]
    if chosen.name.startswith("error_"):
        _, number, code = chosen.name.split("_", 2)
        assert status == int(number)
        assert golden["response"]["body"]["error"]["code"] == code
    else:
        assert status == 200


# What a client retries (meshloop and the OpenAI SDKs), at most twice, honouring Retry-After.
RETRYABLE = frozenset({408, 409, 429, 500, 502, 503, 504})
BILLED = ("no", "maybe", "yes")
# Error replies a client must not retry although their status is one it retries: a provider may have
# billed them. Only X-InferRoute-Billed (package 6, the shared billing contract) tells a client so;
# until it is on the wire these fail, and strict xfail makes their passing a failure too, so the
# marker goes when the header arrives (re-record with `make golden`).
_AWAITING_BILLED_HEADER = {"error_502_schema_validation_failed", "error_504_upstream_error"}


def _billed_case(chosen):
    marks = [pytest.mark.xfail(strict=True, reason="X-InferRoute-Billed is not on the wire yet (package 6)")] \
        if chosen.name in _AWAITING_BILLED_HEADER else []
    return pytest.param(chosen, id=chosen.name, marks=marks)


@pytest.mark.parametrize("chosen", [_billed_case(c) for c in CASES if c.name.startswith("error_")])
def test_what_the_client_should_do_is_what_the_wire_tells_it(chosen):
    """A client decides from the status, Retry-After and X-InferRoute-Billed alone, never from the
    message: each file's client_should must follow from those, or meshloop's replay of it would
    teach meshloop a rule the wire does not carry."""
    golden = json.loads(path_of(chosen.name).read_text())
    status, headers = golden["response"]["status"], golden["response"]["headers"]
    billed = headers.get("x-inferroute-billed")
    assert billed is None or billed in BILLED, billed
    if status not in RETRYABLE:
        assert chosen.client_should == "not retry"
        assert "retry-after" not in headers  # a wait for a request that cannot succeed
    elif billed in ("maybe", "yes"):
        assert chosen.client_should == "not retry"
    else:
        assert chosen.client_should == "retry", (
            f"{chosen.name}: a {status} the client would retry, with nothing on the wire saying it may "
            "have been billed")


def test_once_the_billed_header_is_on_the_wire_every_error_reply_carries_it():
    errors = [json.loads(path_of(c.name).read_text()) for c in CASES if c.name.startswith("error_")]
    carrying = [g["case"] for g in errors if "x-inferroute-billed" in g["response"]["headers"]]
    assert carrying == [] or len(carrying) == len(errors), (
        f"only some error replies say whether a provider billed them: {carrying}")
