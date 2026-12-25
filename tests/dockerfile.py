"""Read the repository's Dockerfile and .dockerignore as data, for the tests that check them.

No test builds the image (that needs Docker and the network). These read the
instructions the way the builder does: comments dropped, continued lines joined.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
DOCKERFILE = REPO / "Dockerfile"
DOCKERIGNORE = REPO / ".dockerignore"


class Instruction(NamedTuple):
    keyword: str  # upper case: FROM, RUN, COPY, ...
    arguments: str


def instructions(text: str | None = None) -> list[Instruction]:
    """The Dockerfile's instructions, in order, each on one line."""
    text = DOCKERFILE.read_text() if text is None else text
    found: list[Instruction] = []
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue  # a comment inside a continued instruction is dropped too, as the builder does
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        keyword, _, arguments = (pending + line).partition(" ")
        found.append(Instruction(keyword.upper(), arguments.strip()))
        pending = ""
    assert not pending, "the Dockerfile ends inside a continued instruction"
    return found


def exec_form(arguments: str) -> list[str] | None:
    """The argv of an exec-form CMD or HEALTHCHECK CMD (a JSON array), or None for the shell form."""
    try:
        argv = json.loads(arguments)
    except json.JSONDecodeError:
        return None
    return argv if isinstance(argv, list) and all(isinstance(part, str) for part in argv) else None


def healthcheck_argv() -> list[str]:
    """The command the image's HEALTHCHECK runs."""
    (check,) = [i.arguments for i in instructions() if i.keyword == "HEALTHCHECK"]
    _, separator, command = check.partition(" CMD ")
    argv = exec_form(command) if separator else None
    assert argv, f"HEALTHCHECK is not an exec-form CMD: {check}"
    return argv


def dockerignore_rules() -> list[str]:
    return [line.strip() for line in DOCKERIGNORE.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")]
