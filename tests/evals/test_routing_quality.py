"""Scoring code of benchmarks/routing_quality.py (no API calls)."""
import pytest

from benchmarks.routing_quality import (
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
