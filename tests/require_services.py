"""INFERROUTE_TEST_REQUIRE_SERVICES=1 turns every skipped test into a failed one.

The suites that need Redis, Postgres or meshloop skip when it is missing,
which suits a laptop. In CI every one of them runs, so a skip there only
means a service was lost (a container that never came up, a DSN that is not
set, a package not installed), and the run would go green with the billing-row,
migration and Lua tests unrun. CI sets this flag, so that run fails instead and
says which test skipped and why.

xfails are left alone: they are results, not tests that did not run. Skips at
collection (pytest.importorskip at module level) fail too, as collection errors.
tests/conftest.py loads these hooks.
"""
import os

import pytest

FLAG = "INFERROUTE_TEST_REQUIRE_SERVICES"


def services_required() -> bool:
    return os.environ.get(FLAG) == "1"


def _skip_reason(longrepr) -> str:
    """A skip's report carries (path, line, "Skipped: <reason>")."""
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2])
    return str(longrepr)


def _fail_instead(report) -> None:
    report.outcome = "failed"
    report.longrepr = f"{FLAG}=1, so this skip is a failure: {_skip_reason(report.longrepr)}"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if services_required() and report.skipped and not hasattr(report, "wasxfail"):
        _fail_instead(report)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    report = yield
    if services_required() and report.skipped:
        _fail_instead(report)
    return report
