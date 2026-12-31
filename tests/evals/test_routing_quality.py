"""Scoring code of benchmarks/routing_quality.py (no API calls)."""
import os
import pathlib
import shutil
import subprocess

import pytest

import benchmarks.routing_quality as routing_quality
from benchmarks.routing_quality import (
    CostCap,
    cheapest_passing_tier,
    medium_tier_verdict,
    paired_diff_ci,
    _sample_mmlu,
    extract_letter,
    extract_number,
    gsm8k_reference,
    is_correct,
    normalize_number,
    wilson_interval,
)


@pytest.mark.parametrize("text,expected", [
    ("so 3 + 4 = 7.\nAnswer: 7", "7"),
    ("Answer: 1,250", "1250"),
    ("Answer: $18.00", "18"),
    ("first 12, then 15, final 42", "42"),  # no tag: last number
    ("Answer: 3.5", "3.5"),
    ("answer = -4", "-4"),
    ("no numbers here", None),
])
def test_extract_number(text, expected):
    assert extract_number(text) == expected


def test_gsm8k_reference():
    assert gsm8k_reference("She has 5 + 3 = <<5+3=8>>8 apples.\n#### 8") == "8"
    assert gsm8k_reference("... \n#### 1,000") == "1000"


@pytest.mark.parametrize("text,expected", [
    ("Answer: B", "B"),
    ("The capital is Paris.\nAnswer: (c)", "C"),
    ("I think A is wrong. Answer: D", "D"),
    ("D", "D"),
    ("It must be C.", "C"),
    ("Absolutely no letter option", None),
])
def test_extract_letter(text, expected):
    assert extract_letter(text) == expected


def test_is_correct_dispatches_by_source():
    assert is_correct({"source": "gsm8k", "answer": "8"}, "Answer: 8")
    assert not is_correct({"source": "gsm8k", "answer": "8"}, "Answer: 9")
    assert is_correct({"source": "mmlu", "answer": "B"}, "Answer: B")


def test_normalize_number():
    assert normalize_number("8.0") == "8"
    assert normalize_number("abc") is None


def test_wilson_interval_known_value():
    # 80/100: Wilson 95% interval is about [0.711, 0.867].
    lo, hi = wilson_interval(80, 100)
    assert lo == pytest.approx(0.711, abs=0.002)
    assert hi == pytest.approx(0.867, abs=0.002)


def test_wilson_interval_edges():
    lo, hi = wilson_interval(0, 50)
    assert lo == 0.0 and 0 < hi < 0.1
    lo, hi = wilson_interval(50, 50)
    assert hi == 1.0 and 0.9 < lo < 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_paired_diff_identical_arms_is_zero():
    a = {i: i % 3 == 0 for i in range(300)}
    r = paired_diff_ci(a, a)
    assert r["diff_pts"] == 0.0 and r["ci95_pts"] == [0.0, 0.0]


def test_paired_diff_sign_and_interval():
    strong = {i: True for i in range(200)}
    routed = {i: i >= 20 for i in range(200)}  # routed misses 20 of 200
    r = paired_diff_ci(routed, strong)
    assert r["n"] == 200
    assert r["diff_pts"] == -10.0
    lo, hi = r["ci95_pts"]
    assert lo < -10.0 < hi < 0


def test_paired_diff_only_uses_shared_ids():
    r = paired_diff_ci({1: True, 2: False}, {2: True, 3: True})
    assert r["n"] == 1 and r["diff_pts"] == -100.0


class _FakeRowsAPI:
    """MMLU rows endpoint stand-in: row i has subject = i // 1000 (sorted, like the real split)."""
    TOTAL = 14_000

    def __init__(self):
        self.offsets = []

    async def get(self, url, params):
        off, length = params["offset"], params["length"]
        self.offsets.append(off)
        rows = [{"row": {"subject": f"s{i // 1000}", "i": i}}
                for i in range(off, min(off + length, self.TOTAL))]

        class R:
            def json(_self):
                return {"num_rows_total": self.TOTAL, "rows": rows}

            def raise_for_status(_self):
                pass
        return R()


@pytest.mark.asyncio
async def test_mmlu_sample_spans_whole_split():
    import random
    api = _FakeRowsAPI()
    rows = await _sample_mmlu(api, 200, random.Random(7))
    assert len(rows) == 200
    assert len({r["i"] for r in rows}) == 200  # no duplicates
    # 14 subjects in the fake split; the old first-1,500-rows reader saw only 2
    assert len({r["subject"] for r in rows}) >= 12


@pytest.mark.parametrize("ci95,tier", [
    ([-1.0, 1.8], "cheap"),  # strong at most 1.8 points ahead: cheap passes the 2-point margin
    ([0.5, 3.0], "premium"),
    ([None, None], "premium"),  # no paired data is no pass
])
def test_the_medium_tier_is_the_cheapest_that_passes(ci95, tier):
    assert cheapest_passing_tier({"ci95_pts": ci95}, margin_pts=2.0) == tier


@pytest.mark.asyncio
async def test_the_cost_cap_stops_new_calls_across_arms(monkeypatch):
    calls = []

    async def ask(client, url, model, key, prompt, gateway_key=None):
        calls.append(prompt)
        return {"choices": [{"message": {"content": "Answer: 1"}}], "cost_usd": 1.0,
                "x_routing": {"model": "claude-haiku-5-5"}}

    monkeypatch.setattr(routing_quality, "ask", ask)
    items = [{"id": i, "source": "gsm8k", "prompt": f"q{i}", "answer": "1"} for i in range(5)]
    cap = CostCap(2.5)
    out = await routing_quality.run_arm("routed", items, "http://gateway.invalid/v1", "auto", None, 1,
                                        routed=True, gateway_key="k", cap=cap)
    assert len(calls) == 3 and cap.spent_usd == 3.0  # the third call took it past the cap
    assert out["all"]["errors"] == 2
    again = await routing_quality.run_arm("routed", items, "http://gateway.invalid/v1", "auto", None, 1,
                                          routed=True, gateway_key="k", cap=cap)
    assert len(calls) == 3 and again["all"]["errors"] == 5  # a later arm makes none


@pytest.mark.asyncio
async def test_a_question_an_arm_did_not_answer_is_left_out_of_the_pairs():
    # The cap was reached before the strong arm began: nothing is sent, and no question is scored.
    # Each used to be scored wrong, so strong minus cheap came out at -90 points.
    items = [{"id": i, "source": "gsm8k", "prompt": "1+1?", "answer": "2"} for i in range(20)]
    cap = CostCap(2.5)
    cap.spent_usd = 2.5
    strong = await routing_quality.run_arm("always-strong", items, "http://strong.invalid/v1", "claude-sonnet-5-5",
                                           "k", 4, cap=cap)
    assert strong["all"]["errors"] == 20 and strong["per_item"] == {}
    assert paired_diff_ci(strong["per_item"], {i: i >= 2 for i in range(20)})["n"] == 0


@pytest.mark.parametrize("cheap_errors,strong_errors", [(0, 3), (5, 0)])
def test_no_medium_tier_verdict_from_an_arm_with_unanswered_questions(cheap_errors, strong_errors):
    passing = {"n": 497, "ci95_pts": [-1.0, 1.0]}  # would pass the 2-point margin
    verdict = medium_tier_verdict({"all": {"errors": cheap_errors}}, {"all": {"errors": strong_errors}}, passing,
                                  margin_pts=2.0)
    assert verdict["cheapest_passing"] is None and "inconclusive" in verdict


def test_a_complete_run_gives_its_medium_tier_verdict():
    verdict = medium_tier_verdict({"all": {"errors": 0}}, {"all": {"errors": 0}}, {"ci95_pts": [-1.0, 1.0]},
                                  margin_pts=2.0)
    assert verdict == {"margin_pts": 2.0, "cheapest_passing": "cheap"}


@pytest.mark.asyncio
@pytest.mark.parametrize("errors,code,written", [(0, 0, "routing_quality.json"),
                                                  (1, 1, "routing_quality.incomplete.json")])
async def test_a_run_with_unanswered_questions_exits_non_zero(monkeypatch, tmp_path, errors, code, written):
    async def load_items(n_gsm8k, n_mmlu, seed):
        return [{"id": 0, "source": "gsm8k", "prompt": "q", "answer": "1"}]

    async def run_arm(name, items, *args, **kwargs):
        return {"all": {"n": 1, "accuracy": 1.0, "cost_usd": 0.01, "errors": errors if name == "routed" else 0},
                "per_item": {0: True}}

    (tmp_path / "results").mkdir()
    recorded = tmp_path / "results" / "routing_quality.json"
    recorded.write_text('{"recorded": "run"}')
    monkeypatch.setattr(routing_quality, "HERE", tmp_path)  # not the recorded results file
    monkeypatch.setattr(routing_quality, "load_items", load_items)
    monkeypatch.setattr(routing_quality, "run_arm", run_arm)
    monkeypatch.setenv("BENCH_TEST_KEY", "k")
    monkeypatch.setattr("sys.argv", ["routing_quality", "--cheap", "u", "cheap", "BENCH_TEST_KEY", "--strong", "u",
                                     "strong", "BENCH_TEST_KEY", "--gateway", "http://gateway.invalid/v1"])
    assert await routing_quality.main() == code
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == sorted({"routing_quality.json", written})
    # A run that is not evidence never replaces the recorded one.
    assert (recorded.read_text() == '{"recorded": "run"}') == bool(errors)


RERUN_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "benchmarks" / "rerun_routing_quality.sh"


def _fake_tool(path: pathlib.Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)


def _run_the_rerun_script(tmp_path, *, curl: str, eval_exit: int = 0) -> tuple[subprocess.CompletedProcess, bool]:
    """The script, with fakes for everything it would reach, and whether the eval ran.

    The gateway is a sleep that never answers, `curl` is the health check's answer ("$url" is what it
    asked), the eval only leaves a mark and exits. Nothing leaves the machine.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_tool(bin_dir / "curl", 'url="${@: -1}"\n' + curl)
    _fake_tool(bin_dir / "sleep", "exit 0\n")  # the health loop's wait
    fake_python = bin_dir / "python"
    _fake_tool(fake_python, 'if [ "$2" = uvicorn ]; then exec /bin/sleep 30; fi\ntouch "$TMPDIR/eval_ran"\n'
                            'exit "$FAKE_EVAL_EXIT"\n')
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}", "TMPDIR": str(tmp_path),
           "PYTHON": str(fake_python), "FAKE_EVAL_EXIT": str(eval_exit),
           "INFERROUTE_ANTHROPIC_API_KEY": "not-a-real-key", "INFERROUTE_BENCH_PORT": "9"}
    done = subprocess.run(["bash", str(RERUN_SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=30)
    return done, (tmp_path / "eval_ran").exists()


def _gateway_log(done: subprocess.CompletedProcess) -> pathlib.Path:
    log_lines = [line for line in done.stderr.splitlines() if line.startswith("gateway log: ")]
    assert len(log_lines) == 1, done.stderr
    return pathlib.Path(log_lines[0].removeprefix("gateway log: "))


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("eval_exit", [0, 1])
def test_the_rerun_script_names_the_gateway_log_however_the_eval_ends(tmp_path, eval_exit):
    """An incomplete run (exit 1 under set -e) is the one whose gateway log matters most.

    The gateway here is one without Postgres or Redis: only /v1/health/live answers 200."""
    done, eval_ran = _run_the_rerun_script(
        tmp_path, curl='case "$url" in */v1/health/live) exit 0;; *) exit 22;; esac\n', eval_exit=eval_exit)
    assert (done.returncode, eval_ran) == (eval_exit, True), done.stderr
    log = _gateway_log(done)
    assert log.is_file()  # the path is the real log
    assert log.parent == tmp_path, "the script's log goes to TMPDIR, on macOS too"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_rerun_script_does_not_start_the_paid_eval_without_a_healthy_gateway(tmp_path):
    """The gateway stays up and never answers: the cheap and strong arms would be paid for all the same."""
    done, eval_ran = _run_the_rerun_script(tmp_path, curl="exit 7\n")
    assert (done.returncode, eval_ran) == (1, False), done.stderr
    assert "the paid eval was not started" in done.stderr
    assert _gateway_log(done).is_file()
