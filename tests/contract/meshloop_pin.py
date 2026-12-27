"""Which meshloop the contract suite was written against, and whether the installed one has what it uses.

CI installs one commit (MESHLOOP_SPEC in .github/workflows/ci.yml), and `make
venv` installs the same one. An environment made another way may hold an older
meshloop, and the suite then ended in an AttributeError deep in one test, which
says nothing about what to do. problem() says it in one sentence.

meshloop's version number is the same on every commit, so age is judged by
content: each name the contract tests take from meshloop must exist.
"""
import ast
import importlib
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACT_TESTS = Path(__file__).with_name("test_meshloop_contract.py")
_PIN = re.compile(r'^\s*MESHLOOP_SPEC:\s*"meshloop @ git\+\S+@([0-9a-f]{40})"', re.MULTILINE)


def pinned_commit() -> str:
    """The agent-mesh commit CI installs meshloop from."""
    found = _PIN.search((ROOT / ".github/workflows/ci.yml").read_text())
    assert found is not None, "ci.yml no longer pins meshloop as MESHLOOP_SPEC: tell this module and the Makefile"
    return found[1]


def names_used(source: str) -> set[tuple[str, str]]:
    """(module, dotted name) for everything `source` takes from meshloop: ("meshloop", "StopReason.COMPLETED")."""
    tree = ast.parse(source)
    imported = {alias.asname or alias.name: (node.module, alias.name)
                for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[0] == "meshloop" for alias in node.names}
    used = set(imported.values())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in imported:
            module, name = imported[node.value.id]
            used.add((module, f"{name}.{node.attr}"))
    return used


def missing_names(used: set[tuple[str, str]]) -> list[str]:
    """Those the installed meshloop does not have."""
    missing = []
    for module, dotted in sorted(used):
        try:
            value = importlib.import_module(module)
            for part in dotted.split("."):
                value = getattr(value, part)
        except (ImportError, AttributeError):
            missing.append(f"{module}.{dotted}")
    return missing


def problem() -> str | None:
    """Why the contract cannot run on the installed meshloop, and what to do; None when it can, or there is none."""
    spec = importlib.util.find_spec("meshloop")
    if spec is None:
        return None
    missing = missing_names(names_used(CONTRACT_TESTS.read_text()))
    if not missing:
        return None
    return (f"the meshloop at {spec.origin} is older than the contract suite (tests/contract): it has no "
            f"{', '.join(missing)}. Run `make meshloop` to install the commit CI pins ({pinned_commit()[:12]}), or "
            "name a newer checkout: `make test MESHLOOP_SRC=<agent-mesh>/src`")
