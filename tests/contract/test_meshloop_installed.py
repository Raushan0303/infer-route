"""The contract suite needs meshloop, at least as new as the commit CI pins (tests/contract/meshloop_pin.py).

tests/contract/test_meshloop_contract.py skips when meshloop is missing or
too old for it, so a build like that would pass having never checked the
contract. Missing fails here where the contract is required (CI sets
INFERROUTE_REQUIRE_MESHLOOP=1); too old fails everywhere, with one message
that says what to run.
"""
import importlib.util
import os

import pytest

from tests.contract import meshloop_pin


def test_meshloop_is_installed_wherever_the_contract_is_required():
    if importlib.util.find_spec("meshloop") is not None:
        return
    if os.environ.get("INFERROUTE_REQUIRE_MESHLOOP") != "1":
        pytest.skip("meshloop is not installed, so the meshloop contract does not run here (make meshloop)")
    pytest.fail("meshloop is not installed, so the meshloop contract (tests/contract) was skipped: install it "
                "with `make meshloop`")


def test_the_installed_meshloop_is_not_older_than_the_contract():
    problem = meshloop_pin.problem()
    if problem:
        pytest.fail(problem, pytrace=False)


def test_a_name_the_installed_meshloop_lacks_is_found_by_reading_the_tests():
    source = """
from json import dumps
from ast import NodeVisitor as Visitor
from meshloop import StopReason, tool as make
StopReason.COMPLETED; make.x; dumps.y; Visitor.z
"""
    assert meshloop_pin.names_used(source) == {("meshloop", "StopReason"), ("meshloop", "StopReason.COMPLETED"),
                                               ("meshloop", "tool"), ("meshloop", "tool.x")}
    used = {("json", "dumps"), ("json", "dumps.__name__"), ("json", "JSONDecoder.missing"), ("json", "later"),
            ("json.nowhere", "x")}
    assert meshloop_pin.missing_names(used) == ["json.JSONDecoder.missing", "json.later", "json.nowhere.x"]


def test_an_older_meshloop_gives_one_message_that_says_what_to_run(monkeypatch):
    pytest.importorskip("meshloop")
    monkeypatch.setattr(meshloop_pin, "missing_names", lambda used: ["meshloop.StopReason.PROVIDER_UNAVAILABLE"])
    problem = meshloop_pin.problem()
    assert "meshloop.StopReason.PROVIDER_UNAVAILABLE" in problem and "make meshloop" in problem
    assert meshloop_pin.pinned_commit()[:12] in problem


def test_make_installs_the_commit_ci_pins():
    makefile = (meshloop_pin.ROOT / "Makefile").read_text()
    assert ".github/workflows/ci.yml" in makefile  # MESHLOOP_SPEC is read from there: one pin, not two
    assert meshloop_pin.pinned_commit() not in makefile
