"""Run mypy and fail only on errors that are not in the recorded baseline.

    python ci/mypy_baseline.py           # check: exit 1 if mypy reports an error the baseline lacks
    python ci/mypy_baseline.py --write   # record today's errors as the baseline

mypy has no baseline of its own, and the tree had about 140 errors when type
checking was switched on. Fixing them all at once would touch most files
while other work edits the same ones, so they are recorded instead
(ci/mypy-baseline.txt), and new code is held to zero new errors.

An error is recorded without its line number ("path: error: message  [code]"),
so an edit that only moves code up or down keeps matching its entry. Errors
are counted, so a second copy of a recorded error in the same file is new.
Entries that no longer occur are reported, never fatal: run --write to drop
them once fixed.

mypy reads its settings (files, python_version) from pyproject.toml.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "ci" / "mypy-baseline.txt"

# path:line: error: message  [code]   (a column, when mypy prints one, follows the line)
_ERROR_LINE = re.compile(r"^(?P<path>[^:]+):\d+(?::\d+)?: error: (?P<message>.*)$")
# Messages that name a line elsewhere ("defined on line 12") would break on any edit above it.
_LINE_REFERENCE = re.compile(r"\bon line \d+\b")


def normalize(mypy_output: str) -> Counter[str]:
    """The errors in mypy's output, as line-free entries with how often each occurs."""
    entries: Counter[str] = Counter()
    for line in mypy_output.splitlines():
        match = _ERROR_LINE.match(line)
        if match:
            message = _LINE_REFERENCE.sub("on line N", match["message"])
            entries[f"{match['path']}: error: {message}"] += 1
    return entries


def read_baseline(path: Path) -> Counter[str]:
    lines = path.read_text().splitlines() if path.exists() else []
    return Counter(line for line in lines if line and not line.startswith("#"))


def write_baseline(entries: Counter[str], path: Path) -> None:
    header = ["# mypy errors accepted when type checking was switched on (ci/mypy_baseline.py).",
              "# Fix one, then run `python ci/mypy_baseline.py --write` to drop it. Never add to this by hand."]
    path.write_text("\n".join(header + sorted(entries.elements())) + "\n")


def run_mypy() -> str:
    result = subprocess.run([sys.executable, "-m", "mypy"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode not in (0, 1):  # 2 is mypy itself failing (bad settings, a crash)
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"mypy did not run (exit {result.returncode})")
    return result.stdout


def compare(current: Counter[str], baseline: Counter[str]) -> tuple[Counter[str], Counter[str]]:
    """(new errors, baseline entries that no longer occur)."""
    return current - baseline, baseline - current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="record the current errors as the baseline")
    args = parser.parse_args(argv)

    output = run_mypy()
    current = normalize(output)
    if args.write:
        write_baseline(current, BASELINE)
        print(f"mypy baseline: recorded {sum(current.values())} errors in {BASELINE.relative_to(ROOT)}")
        return 0

    new, fixed = compare(current, read_baseline(BASELINE))
    if fixed:
        print(f"mypy baseline: {sum(fixed.values())} recorded errors no longer occur; "
              "run `python ci/mypy_baseline.py --write` to drop them")
    if new:
        new_paths = {entry.split(": error: ", 1)[0] for entry in new}
        print(f"mypy baseline: {sum(new.values())} new errors (not in {BASELINE.relative_to(ROOT)}):")
        for line in output.splitlines():
            match = _ERROR_LINE.match(line)
            if match and match["path"] in new_paths and normalize(line) & new:
                print(f"  {line}")
        return 1
    print(f"mypy baseline: no new errors ({sum(current.values())} recorded ones remain)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
