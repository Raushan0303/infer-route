"""Where the meshloop contract is required (CI sets INFERROUTE_REQUIRE_MESHLOOP=1), meshloop must be installed.

tests/contract/test_meshloop_contract.py skips when meshloop is missing, so
a build without it would pass having never checked the contract.
"""
import importlib.util
import os

import pytest


def test_meshloop_is_installed_wherever_the_contract_is_required():
    if importlib.util.find_spec("meshloop") is not None:
        return
    if os.environ.get("INFERROUTE_REQUIRE_MESHLOOP") != "1":
        pytest.skip("meshloop is not installed, so the meshloop contract does not run here")
    pytest.fail("meshloop is not installed, so the meshloop contract (tests/contract) was skipped: install it "
                'with pip install "$MESHLOOP_SPEC" (.github/workflows/ci.yml)')
