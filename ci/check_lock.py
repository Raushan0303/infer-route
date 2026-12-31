"""Check that this Python has exactly the versions some lock files pin.

    python ci/check_lock.py [LOCK ...]    (default: requirements-dev.lock)

CI installs the lock (pip install --require-hashes); `make ci` runs on a
checkout's existing environment instead. This check is what makes the two
comparable: it fails when a pinned package is missing or at another version,
so a local run cannot pass on versions CI never installs. Pins whose marker
does not apply here (pywin32 off Windows, say) are passed over. Packages the
lock does not name (meshloop, installed from git) are not checked.
"""
from __future__ import annotations

import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.markers import Marker
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent

# "name==version ; marker \" at the start of a line; the hashes follow on lines of their own.
_PIN = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)\s*(?:;(?P<marker>[^\\]*))?")


def pins(lock_text: str) -> dict[str, str]:
    """{name: version} for every pin of the lock whose marker holds on this Python."""
    found: dict[str, str] = {}
    for line in lock_text.splitlines():
        match = _PIN.match(line)
        if match is None:
            continue
        marker = (match["marker"] or "").strip()
        if marker and not Marker(marker).evaluate():
            continue
        found[canonicalize_name(match["name"])] = match["version"]
    return found


def mismatches(expected: dict[str, str]) -> list[str]:
    problems = []
    for name, pinned in sorted(expected.items()):
        try:
            installed = version(name)
        except PackageNotFoundError:
            problems.append(f"{name}=={pinned} is not installed")
            continue
        if installed != pinned:
            problems.append(f"{name} is {installed}, the lock pins {pinned}")
    return problems


def check(lock: Path) -> bool:
    """Print how this environment compares with one lock; True when it matches."""
    expected = pins(lock.read_text())
    problems = mismatches(expected)
    for problem in problems:
        print(f"  {problem}")
    if problems:
        print(f"{lock.name}: this environment differs from the lock in {len(problems)} packages "
              f"(install it: python -m pip install --require-hashes -r {lock.name})")
        return False
    print(f"{lock.name}: all {len(expected)} pinned packages installed at their locked versions")
    return True


def main(argv: list[str]) -> int:
    locks = [Path(name) for name in argv] or [ROOT / "requirements-dev.lock"]
    results = [check(lock) for lock in locks]  # every lock reported, not only up to the first miss
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
