"""Tests marked `nightly` run only where INFERROUTE_TEST_NIGHTLY=1, or pytest is given --nightly.

They start real gateway processes (tests/smoke/), or check out an older release. The nightly CI job
(.github/workflows/nightly.yml) sets the variable. They are deselected elsewhere, not skipped: in the
services job a skip fails the run (tests/require_services.py), and pytest's summary still says how many
were left out ("N deselected"). tests/conftest.py loads these hooks.

--nightly is the same switch on the command line, so a command that means to run them says so itself
and does not depend on the shell it runs in (SK-P21-3): a run that deselects every test it names exits
5 with nothing run, which a tool reading "non-zero" as "a test failed" would take for a real failure.
"""
import os

FLAG = "INFERROUTE_TEST_NIGHTLY"
OPTION = "--nightly"


def pytest_addoption(parser) -> None:
    parser.addoption(OPTION, action="store_true", default=False,
                     help=f"run the tests marked nightly (as {FLAG}=1 does)")


def nightly_enabled(config=None) -> bool:
    return os.environ.get(FLAG) == "1" or bool(config is not None and config.getoption("nightly", default=False))


def pytest_collection_modifyitems(config, items) -> None:
    if nightly_enabled(config):
        return
    left_out = [item for item in items if item.get_closest_marker("nightly")]
    if left_out:
        config.hook.pytest_deselected(items=left_out)
        items[:] = [item for item in items if not item.get_closest_marker("nightly")]
