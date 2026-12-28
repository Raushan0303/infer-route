"""Whatever took somebody else's words over writes only the known ones of them in the log.

A tool server's 404 that quoted a call's argument was cut in one line and stood whole in the next: the gateway had put
its text into an exception of its own, and those are written as they are. Two halves keep that from coming back. An
exception raised while the other error was handled is seen through when the line is written (told()). Text taken over
anywhere else is out of its reach, so the code is read for it here.
"""
import ast
import re
from pathlib import Path

import asyncpg
import pytest

from app.auth.store import KeyStoreError
from app.budget.ledger import BudgetStoreUnavailable
from app.mcp.gateway import MCPToolError
from app.observability.log_words import told, told_apart

SECRET = "PROMPTSECRET my HIV result"
APP = Path(__file__).parents[2] / "app"
# Where an error's text goes into other text without told(), and why no log line gets it uncut.
ALLOWED = {
    ("adapters/anthropic.py", "exc"): "a ProviderError, which knows whose words it has (provider_text)",
    ("adapters/openai.py", "error"): "the gateway's own _BadChunk, in a ProviderError",
    ("admin/cli.py", "e"): "the operator's own terminal",
    ("migrate.py", "e"): "the operator's own terminal",
    ("core/database.py", "status.error"): "a string that told() made",
    ("mcp/gateway.py", "attempt.error"): "an MCPToolError, whose words are the tool server's (foreign_text)",
    ("experiments/shadow_traffic.py", "e"): "a result kept in memory for the experiment",
    ("gateway/admin.py", "e"): "the reply to the administrator who sent the value",
    ("gateway/errors.py", "exc"): "the reply to the caller, of the gateway's own exceptions",
    ("ratelimit/quota.py", "e"): "the gateway's own StillRunning",
    ("observability/log_words.py", "error"): "told() itself",
}
_ERROR_NAME = re.compile(r"(^|_)(e|ex|exc|err|error)$")


class _TextTaken(ast.NodeVisitor):
    """The errors whose text is put into other text: f"{e}", str(e), repr(e). Not in a raise under the handler that
    caught it, since told() finds that one behind the new exception."""

    def __init__(self):
        self.found: set[str] = set()
        self._caught: list[str | None] = []
        self._in_raise = False

    def visit_ExceptHandler(self, node):
        self._caught.append(node.name)
        self.generic_visit(node)
        self._caught.pop()

    def visit_Raise(self, node):
        self._in_raise = True
        self.generic_visit(node)
        self._in_raise = False

    def visit_FormattedValue(self, node):
        self._take(node.value)
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in ("str", "repr") and node.args:
            self._take(node.args[0])
        self.generic_visit(node)

    def _take(self, value):
        name = value.id if isinstance(value, ast.Name) else value.attr if isinstance(value, ast.Attribute) else ""
        caught = isinstance(value, ast.Name) and name in self._caught
        if (caught or _ERROR_NAME.search(name)) and not (caught and self._in_raise):
            self.found.add(ast.unparse(value))


def _taken(source: str) -> set[str]:
    visitor = _TextTaken()
    visitor.visit(ast.parse(source))
    return visitor.found


def test_no_code_takes_over_an_errors_text_but_through_told():
    found = {(str(path.relative_to(APP)), name) for path in APP.rglob("*.py") for name in _taken(path.read_text())}
    assert not found - ALLOWED.keys(), "write told(error), or hand it to the logger"
    assert ALLOWED.keys() <= found, "nothing there takes an error's text any more: take the line out"


@pytest.mark.parametrize("source,taken", [
    ("raise MCPNoAnswer(f'no answer: {last_error}')", {"last_error"}),  # as it was: no handler, so nothing links the two
    ("logger.warning('failed: %s', str(attempt.error))", {"attempt.error"}),
    ("try: f()\nexcept ValueError as oops: state = f'{oops}'", {"oops"}),
    ("try: f()\nexcept ValueError as e: raise StoreDown(f'{type(e).__name__}: {e}') from None", set()),
    ("logger.warning('failed: %s', error)\nstate = f'{told(error)}'", set()),
])
def test_what_the_reading_finds(source, taken):
    assert _taken(source) == taken


def _raised(error: Exception, fold) -> Exception:
    try:
        try:
            raise error
        except Exception as e:
            raise fold(e) from None
    except Exception as e:
        return e


@pytest.mark.parametrize("fold", [
    lambda e: KeyStoreError(f"key registry query failed: {type(e).__name__}: {e}"),
    lambda e: BudgetStoreUnavailable(str(e)),
    lambda e: KeyStoreError(f"failed with {e!r}"),
    lambda e: BudgetStoreUnavailable(f"twice: {_raised(e, lambda e: KeyStoreError(f'once: {e}'))}"),
], ids=["the usual", "nothing else", "its repr", "through another"])
@pytest.mark.parametrize("error", [ValueError(f"bad value {SECRET}"), asyncpg.DataError(f"invalid input: '{SECRET}'"),
                                   ExceptionGroup("g", [TypeError(SECRET)])], ids=["value", "postgres", "group"])
def test_an_exception_of_ours_that_repeats_a_foreign_one_is_cut_there_and_only_there(fold, error):
    ours = _raised(error, fold)
    assert SECRET.split()[0] in str(ours) or isinstance(error, ExceptionGroup)
    said = told(ours)
    assert "PROMPTSECRET" not in said and "HIV" not in said
    for own in ("key registry query failed", "failed with", "twice: once"):
        assert (own in said) == (own in str(ours))


def test_an_exception_of_ours_keeps_its_own_words_and_a_stores_about_itself():
    down = _raised(asyncpg.TooManyConnectionsError("sorry, too many clients already"),
                   lambda e: KeyStoreError(f"key registry query failed for x: {type(e).__name__}: {e}"))
    assert told(down) == str(down)
    assert told(_raised(KeyError("x"), lambda e: KeyStoreError("max 'x' and xs"))) == "max … and xs"  # whole words only
    looped, other = KeyStoreError("a"), KeyStoreError("b")
    looped.__cause__, other.__cause__ = other, looped
    assert told(looped) == "a"


def test_an_error_two_steps_back_is_found_too():
    down = _raised(ValueError(SECRET), lambda e: KeyStoreError("the key store failed"))
    assert told(_raised(down, lambda e: BudgetStoreUnavailable(f"{e}: {e.__context__}"))) == "the key store failed: … result"


def test_an_exception_whose_words_are_somebody_elses_says_so():
    assert told(MCPToolError(f"no record found for {SECRET}")) == "no … found for … result"


def test_a_failure_of_several_tasks_names_each_innermost_error_once_and_nobodys_words():
    lost = ConnectionError(f"no record found for {SECRET}")
    lost.__cause__ = ConnectionRefusedError(61, "Connect call failed")
    group = ExceptionGroup(SECRET, [ExceptionGroup("in", [lost]), ValueError(f"connection closed, {SECRET}"), lost])
    said = told_apart(group)
    assert said == ("ConnectionError: no … found for … result (ConnectionRefusedError: [Errno 61] Connect call failed); "
                    "ValueError: connection closed, … result")
