"""The docs' own links work, and README holds no figure that only a person can keep true."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ("README.md", "CONTRIBUTING.md", "OPERATIONS.md", "CHANGES-agents-gateway.md")
_LINK = re.compile(r"\]\((?!https?://|mailto:)([^)\s#]*)(?:#([^)\s]+))?\)")


def _prose(path: Path) -> str:
    """The document without its code blocks: `# a comment` in one is no heading."""
    return re.sub(r"^```.*?^```", "", path.read_text(), flags=re.M | re.S)


def _anchors(path: Path) -> set[str]:
    """The anchors GitHub gives the headings: lower case, punctuation dropped, a dash for each space."""
    titles = re.findall(r"^#+ (.+)$", _prose(path), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-") for title in titles}


@pytest.mark.parametrize("name", DOCS)
def test_every_link_to_the_repository_leads_somewhere(name):
    broken = []
    for target, anchor in _LINK.findall(_prose(ROOT / name)):
        path = ROOT / (target or name)
        if not path.exists() or (anchor and path.suffix == ".md" and anchor not in _anchors(path)):
            broken.append(f"{target}#{anchor}" if anchor else target)
    assert broken == []


def test_readme_counts_no_tests():
    """A count was wrong within days, three different ones in one file. `make test` prints the true one."""
    assert re.findall(r"\b\d+ tests\b|badge/tests-\d+", (ROOT / "README.md").read_text()) == []


@pytest.mark.parametrize("name", DOCS)
def test_no_figure_waits_to_be_filled_in(name):
    """`make figures` measures them on a quiet machine. This fails until its numbers stand where TO-FILL(...) does."""
    assert re.findall(r"TO-FILL\([^)]*\)", (ROOT / name).read_text()) == []
