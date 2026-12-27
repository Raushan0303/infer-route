"""ci/mutate.py, the nightly mutation test (Q-03): what it plants, what it leaves alone, and how it judges.

The nightly job trusts its verdict, so a tool that planted nothing, skipped code it should not, or let a
stale entry of tests/mutation/equivalent.json excuse a new survivor would pass a suite that bites nothing.
"""
import json
import re
import textwrap
from pathlib import Path

import pytest
import yaml

from ci import mutate

SOURCE = textwrap.dedent('''\
    """A module."""
    import logging

    logger = logging.getLogger("x")
    LIMIT = 10
    SCRIPT = """
    local used = tonumber(redis.call('GET', KEYS[1]) or '0')
    -- a comment: if used > 1 then
    if used >= tonumber(ARGV[1]) then return 0 end
    """


    def fits(used, tokens):
        """A docstring with 1 + 2 in it."""
        logger.warning("used %d of %d", used + 1, LIMIT)
        return used + tokens <= LIMIT and not used < 0
    ''')


@pytest.fixture
def tree(tmp_path, monkeypatch):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "m.py").write_text(SOURCE)
    monkeypatch.setattr(mutate, "ROOT", tmp_path)
    return tmp_path


def planted(tree) -> set[tuple[str, str, str]]:
    return {(m.kind, m.original, m.replacement) for m in mutate.mutants_of("app/m.py")}


def test_it_plants_the_bugs_it_says_and_none_in_logging_docstrings_or_lua_comments(tree):
    found = planted(tree)
    assert {("compare", "<=", "<"), ("arithmetic", "+", "-"), ("boolean", "and", "or"), ("drop-not", "not ", ""),
            ("compare", "<", "<="), ("constant", "10", "11"), ("lua", " >= ", " > "), ("lua", " or ", " and ")} \
        <= found
    assert ("lua", " > ", " >= ") not in found  # only in the Lua comment
    assert len([m for m in found if m[0] == "arithmetic"]) == 1  # not the logger call's used + 1
    assert all(m[1] != "1 + 2" for m in found)


def test_each_mutant_still_parses_and_its_id_survives_an_edit_elsewhere_in_the_file(tree):
    before = mutate.mutants_of("app/m.py")
    for mutant in before:
        compile(mutant.apply(SOURCE), "m.py", "exec")
    (tree / "app" / "m.py").write_text(SOURCE.replace("import logging\n", "import logging\n\n\n"))
    after = mutate.mutants_of("app/m.py")
    assert [m.id for m in after] == [m.id for m in before]  # equivalent.json keeps naming the same ones
    assert [m.line for m in after] != [m.line for m in before]


QUIET_BY_RECEIVER = textwrap.dedent('''\
    import logging

    from app.observability.metrics import drift, spent_total
    from app.observability import metrics as m

    log = logging.getLogger("x")


    class Book:
        async def run(self, lock, used):
            self._local.observe("daily", used)
            if not await self._redis.set(lock, "1", nx=True, ex=2 * 86_400):
                return
            spent_total.labels(limit="quota").inc(used + 1)
            drift.set(used * 2)
            m.rebuilds.labels(reason="x").inc()
            log.error("lost %d", used - 1)
    ''')


def test_a_call_is_quiet_by_its_receiver_not_by_its_method_name(tree):
    # SK-P21-4: `observe` and `set` are also the outage counters' and Redis's. Matched by name alone, the
    # call that seeds the local quota counters lost its drop-call mutant, and the reconcile lock's nx=True
    # and TTL lost theirs, while the docstring said only logging and metric calls are left alone.
    (tree / "app" / "m.py").write_text(QUIET_BY_RECEIVER)
    found = planted(tree)
    assert ("drop-call", 'self._local.observe("daily", used)', "pass") in found
    assert {("constant", "True", "False"), ("constant", "86_400", "86401"), ("arithmetic", "*", "/")} <= found
    # The metrics (imported by name or through their module) and the logger stay quiet.
    assert not [f for f in found if f[0] == "drop-call" and "observe" not in f[1]], found
    assert not [f for f in found if f[0] == "arithmetic" and f[1] != "*"] and ("constant", "1", "2") not in found
    assert len([f for f in found if f[0] == "arithmetic"]) == 1  # only the lock's 2 * 86_400


def test_a_function_nothing_calls_is_not_mutated_and_a_call_from_app_fails_the_run(tree, monkeypatch):
    monkeypatch.setattr(mutate, "UNCALLED", {"app/m.py": {"Gate.fits": "a test helper"}})
    (tree / "app" / "m.py").write_text(SOURCE.replace("def fits(", "class Gate:\n    def fits(").replace(
        '\n    """A docstring', '\n        """A docstring').replace("\n    logger.", "\n        logger.").replace(
        "\n    return used", "\n        return used"))
    assert all(not m.scope.startswith("Gate.fits") for m in mutate.mutants_of("app/m.py"))
    (tree / "app" / "caller.py").write_text("limiter.fits(1, 2)\n")  # another object's fits(): not a call
    mutate.check_uncalled()
    (tree / "app" / "caller.py").write_text("gate.fits(1, 2)\n")
    with pytest.raises(SystemExit, match="calls Gate.fits"):
        mutate.check_uncalled()


def result(id_: str, outcome: str) -> mutate.Result:
    return mutate.Result(id_, "app/m.py", 1, "compare", "<", "<=", outcome, 0.1)


def test_the_verdict_needs_the_bar_and_every_survivor_listed():
    killed = [result(f"k{i}", "killed") for i in range(9)]
    ok, _ = mutate.verdict([*killed, result("s", "survived")], {"s": "equivalent: why"})
    assert ok  # 9 of 10 killed, the survivor listed
    ok, summary = mutate.verdict([*killed, result("s", "survived")], {})
    assert not ok and "SURVIVOR" in summary  # listed nowhere
    ok, _ = mutate.verdict([*killed[:8], result("s", "survived"), result("t", "survived")],
                           {"s": "why", "t": "why"})
    assert not ok  # 80%: under the bar even with both listed


def test_every_listed_equivalent_is_a_mutant_the_tool_still_plants():
    # An entry whose code changed no longer names a mutant: it must go, not linger to excuse nothing (or,
    # after a later edit, the wrong thing). Each also says why.
    planted_ids = {m.id for path in mutate.TARGETS for m in mutate.mutants_of(path)}
    entries = json.loads(mutate.EQUIVALENT.read_text())
    assert [e["id"] for e in entries if e["id"] not in planted_ids] == []
    assert all(len(e["why"]) > 40 for e in entries)
    assert len({e["id"] for e in entries}) == len(entries)


def test_app_calls_none_of_the_functions_said_to_have_no_caller():
    mutate.check_uncalled()


def test_a_kill_names_the_test_that_failed(tmp_path):
    # So a mutant killed by a test unrelated to it (a flaky one, under a busy machine) shows in the report.
    (tmp_path / "test_x.py").write_text("def test_fine():\n    pass\n\ndef test_broken():\n    assert 1 == 2\n")
    outcome, _, killed_by = mutate._pytest(tmp_path, ["test_x.py"], {"PATH": "", "PYTHONDONTWRITEBYTECODE": "1"},
                                           timeout_s=60)
    assert (outcome, killed_by) == ("killed", "test_x.py::test_broken")


@pytest.mark.parametrize("url, first, second", [
    ("redis://127.0.0.1:6390/10", "redis://127.0.0.1:6390/11", "redis://127.0.0.1:6390/12"),
    ("redis://127.0.0.1:6390", "redis://127.0.0.1:6390/1", "redis://127.0.0.1:6390/2"),
])
def test_each_worker_has_a_redis_database_of_its_own_after_the_one_the_url_names(monkeypatch, url, first, second):
    # Every run used 1, 2, 3...: two at once on one server would delete each other's keys, and call that a kill.
    monkeypatch.setenv("INFERROUTE_TEST_REDIS_URL", url)
    assert [mutate._worker_env(worker)["INFERROUTE_TEST_REDIS_URL"] for worker in (0, 1)] == [first, second]


def test_the_shards_deal_out_every_module_once_and_about_evenly(monkeypatch):
    sizes = {"a": 530, "b": 280, "c": 250, "d": 210, "e": 100, "f": 20, "g": 1}
    monkeypatch.setattr(mutate, "mutants_of", lambda path: [None] * sizes[path])
    parts = [mutate.shard(list(sizes), f"{k}/3") for k in (1, 2, 3)]
    assert sorted(path for part in parts for path in part) == sorted(sizes)
    totals = [sum(sizes[path] for path in part) for part in parts]
    assert max(totals) == 530  # nothing was put beside the one that is a part by itself
    assert mutate.shard(list(sizes), "1/1") == sorted(sizes)


@pytest.mark.parametrize("spec", ["0/4", "5/4", "2", "x/4"])
def test_a_shard_that_does_not_exist_is_refused(spec):
    # Taken for an empty part it would test nothing, and pass.
    with pytest.raises(SystemExit, match="--shard"):
        mutate.shard(["app/budget/reset.py"], spec)


def test_the_nightly_jobs_run_every_shard():
    # A matrix of 1 to 3 beside "/4" would leave a quarter of the modules untested, and be green.
    workflow = yaml.safe_load((Path(__file__).parent.parent / ".github/workflows/nightly.yml").read_text())
    [job] = [job for job in workflow["jobs"].values() if any("make mutate" in s.get("run", "") for s in job["steps"])]
    [command] = [step["run"] for step in job["steps"] if "make mutate" in step.get("run", "")]
    of = int(re.fullmatch(r"make mutate PYTHON=python SHARD=\$\{\{ matrix\.shard \}\}/(\d+)", command)[1])
    assert job["strategy"]["matrix"]["shard"] == list(range(1, of + 1))
