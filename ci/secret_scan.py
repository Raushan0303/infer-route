"""Find credentials in the tracked files, or in every line the history ever added (SEC-N5).

    python ci/secret_scan.py                  # the tracked files
    python ci/secret_scan.py --history        # every line any commit added: a deleted key is still leaked
    python ci/secret_scan.py -- app ops       # only these git pathspecs

It knows the shapes of the credentials this gateway handles. The gateway's own secrets (the admin and
metrics tokens, the tenant secret) are random text with no shape, so for those it goes by the name they are
given to: anything that ends in TOKEN, SECRET, KEY, PASSWORD, PASSPHRASE, CREDENTIAL (or a plural of these) or
PASS. The value is given to it as NAME=value, NAME: value or --name value; in Python also as a typed default
(NAME: str = "value"), the argument after the name (setenv("NAME", "value"), also as value="value"), a default
after `or`, bytes, an f-string, in triple quotes on one line, or first inside a call or bracket or two
(SecretStr("value"), ["value"]). It reports only values random enough to be real, so `sk-ant-test` in a test
is not a finding, and neither is a model's name. A finding is printed as its place, its kind and a fingerprint,
never the value: CI's log is as public as the repo. A made-up value that looks real goes into
ci/secret-scan-allow.txt by its fingerprint. A real one is revoked first: removing the line does not take it
back. Exits 1 on a finding and 2 when git cannot be read.

What it cannot see: a password made of words, or of letters alone; one that holds what reads as a template or
a call, such as ${NAME} or name(; a token in a URL's path; a random value with no telling name right before it
on its line (Kubernetes puts the name on the line above, and so does a call broken over two lines), or whose
name ends in another word; a value after the first in a list or tuple; a raw string (r"value"), since those are
patterns; a value whose type has a quoted text in it (Annotated[str, Field(description="...")]); a secret under
16 characters outside a URL; an unquoted one with symbols, unless NAME=value or name: value is all its line
holds; binary files; and commit messages.

A script of ours, not gitleaks: it needs no binary whose checksum somebody has to keep.
"""
import argparse
import hashlib
import math
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

ALLOW = Path(__file__).with_name("secret-scan-allow.txt")
_NAME = (r"(?:(?i:TOKENS?|SECRETS?|KEYS?|PASSWORDS?|PASSWD|PASSPHRASE|CREDENTIALS?|[_-]PASS)(?i:_VALUE)?"
         r"|(?<=[A-Z])PASS)")  # DBPASS; a compass is no password
# What Python puts between a name and a quoted value, besides = and :. In order: a type (NAME: str = "...", with
# calls in it: Annotated[str, Field(min_length=1)]), a comma (setenv("NAME", "...")) or a default (getenv("NAME")
# or "..."); then the argument's own name (value="..."); then what it is wrapped in, up to twice: a call
# (SecretStr("..."), Field(default="...")) or a bare bracket (["..."]); then the b of bytes, or
# the f of a string with no {field} in it: with one it is a template. Not r: a raw string is a pattern. Bounded,
# so that a long line costs no more than its length.
_ARGUMENT = r"(?:\w{1,40}\s{0,8}=\s{0,8})?"
_IN_CODE = (r"[\"'`]?[)\]]{0,3}\s{0,8}"
            r"(?::\s{0,8}(?:[\w.\[\], |]|\([\w.=, ]{0,40}\)){1,60}?=|:=|[=:,]|\bor\b)\s{0,8}"
            + _ARGUMENT + r"(?:[\w.]{0,40}[(\[{]\s{0,8}" + _ARGUMENT + r"){0,2}(?:[bB]|[fF](?=[\"'`]+[^\s\"'`{]+[\"'`]))?")
_QUOTE = r"(?:\"{3}|'{3}|[\"'`])"
# The first group is the value. The first kind to match a value names it, so the narrower come first.
KINDS: dict[str, re.Pattern[str]] = {kind: re.compile(pattern) for kind, pattern in {
    "Anthropic key": r"\b(sk-ant-[\w-]{20,})",
    "OpenRouter key": r"\b(sk-or-[\w-]{20,})",
    "Langfuse secret key": r"\b(sk-lf-[\w-]{20,})",
    "OpenAI key": r"\b(sk-[\w-]{20,})",
    "Google API key": r"\b(AIza[\w-]{35})",
    "Groq key": r"\b(gsk_\w{20,})",
    "AWS access key": r"\b((?:AKIA|ASIA)[A-Z0-9]{16})\b",
    "GitHub token": r"\b(gh[pousr]_\w{30,}|github_pat_\w{40,})",
    "Slack token or webhook": r"(xox[abprs]-[\w-]{20,}|hooks\.slack\.com/services/[\w/]{20,})",
    "InferRoute key": r"\b(irp?_[\w-]{20,})",
    "private key": r"(-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----)",
    "password in a URL": r"\b[a-z][\w+]*://[^\s:/@\"'`]*:([^\s@/\"'`]{8,})@",
    "JSON web token": r"\b(eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{16,})",
    "bearer token": r"\b[Bb]earer ([\w.~+/-]{20,}=*)",
    # NAME=value, NAME: value, "name": "value", --name value. Quoted, the value is anything without a space.
    # Unquoted, it ends its word: a call or an attribute (token = make_token(...), key=settings.api_key) is
    # code, not a value.
    "value of a secret's name": _NAME + r"[\"'`]?(?:\s*(?:[:=]=|[=:])\s*|\s+)"
                                r"(?:[\"'`]([^\s\"'`]{16,})[\"'`]|([\w~+/=-]{16,})(?!\.?[\w(\[~+/=-]))",
    # The same with Python in between: only a quoted value, since anything else there is code.
    "value of a secret's name, in code": _NAME + _IN_CODE + _QUOTE + r"([^\s\"'`]{16,})[\"'`]",
    # A line of an env file or of YAML, where an unquoted value may hold symbols.
    "value of a secret's name, on its own line":
        r"^\s*(?:-\s+)?(?:export\s+)?[\w.-]*" + _NAME + r"(?:=|:\s+)([^\s\"'`]{16,})\s*(?:#.*)?$",
}.items()}
# Bits per character: 20 random letters and digits have about 4; words and placeholders have less. Hex has 16
# characters to choose from, so at most 4 bits, and 32 random ones have about 3.6 but some of them 3.2.
RANDOM_ENOUGH = 3.5
RANDOM_HEX = 3.0
# A short value cannot reach 3.5 (10 different characters have 3.3), so it is held to this share of the most it can.
SHARE_OF_THE_MOST = 0.8
# Not a value: a place for one (${NAME}, $NAME, $(command), {name}, <name>), a call (make_token(...)), a
# constant's name (MAX_OUTPUT_TOKENS), a path or a query (/v1/admin/tenants, ?tenant_id=...), or a URL, whose
# password has a kind of its own.
_PLACEHOLDER = re.compile(r"^[a-z][\w+]*://|\$[{(]\w|^\$\w+$|\$[A-Z_]{3,}|\{\w+\}|<[A-Za-z][\w -]{2,}>"
                          r"|^[A-Za-z_][\w.]{2,}[(\[]|^_?[A-Z]+\d?(?:_[A-Z\d]{1,12})+$"
                          r"|^/[a-z\d_-]+(?:/[a-z\d_-]+)+$|^\?[a-z_]+=")
_DIGIT_OR_SYMBOL = re.compile(r"[\d!#%&*@^$?]")
# claude-haiku-4-5-20251001, text-embedding-3-small, meta-llama/Llama-3.3-70B-Instruct: words, versions, sizes and
# dates, and at least three of them. A gateway's KEY and TOKEN names have model names beside them all day.
_READABLE_PART = r"(?:[A-Za-z]?[a-z]{1,12}\d{0,2}|[A-Z]{1,5}|[a-z]?\d{1,3}[A-Za-z]?|20\d\d(?:[01]\d[0-3]\d)?)"
_READABLE = re.compile(rf"{_READABLE_PART}(?:[-_./:@]{_READABLE_PART}){{2,}}")


class Finding(NamedTuple):
    where: str
    kind: str
    fingerprint: str


def fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def _entropy(value: str) -> float:
    return -sum(n / len(value) * math.log2(n / len(value)) for n in Counter(value).values())


def _looks_real(kind: str, value: str) -> bool:
    if kind == "private key":
        return True  # its header is all the pattern sees
    enough = RANDOM_HEX if re.fullmatch(r"[0-9a-fA-F]+", value) else RANDOM_ENOUGH
    enough = min(enough, SHARE_OF_THE_MOST * math.log2(len(value)))
    random = _entropy(value) >= enough and _DIGIT_OR_SYMBOL.search(value)
    return bool(random) and not _PLACEHOLDER.search(value) and not _READABLE.fullmatch(value.rstrip(","))


def scan(lines: Iterable[tuple[str, str]], allowed: frozenset[str] = frozenset()) -> list[Finding]:
    """The findings in (place, line) pairs: each value once, at the first place it is seen."""
    found: dict[str, Finding] = {}
    for where, line in lines:
        for kind, pattern in KINDS.items():
            for match in pattern.finditer(line):
                value = next(group for group in match.groups() if group)
                mark = fingerprint(value)
                if mark not in allowed and mark not in found and _looks_real(kind, value):
                    found[mark] = Finding(where, kind, mark)
    return list(found.values())


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout.decode(errors="replace")


def tracked_lines(pathspecs: list[str]) -> Iterator[tuple[str, str]]:
    root = Path(_git("rev-parse", "--show-toplevel").strip())
    for name in _git("ls-files", "-z", "--full-name", "--", *pathspecs).split("\0"):
        if name and (root / name).is_file():
            for number, line in enumerate((root / name).read_text(errors="replace").splitlines(), 1):
                yield f"{name}:{number}", line


def history_lines(pathspecs: list[str]) -> Iterator[tuple[str, str]]:
    # A merge is compared with its first parent: a line typed while resolving a conflict is in no other commit.
    log = _git("log", "--all", "-p", "--diff-merges=first-parent", "--no-color", "--no-ext-diff", "--no-textconv",
               "--unified=0", "--format=commit %H", "--", *pathspecs)
    yield from added_lines(log)


_HUNK = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def added_lines(log: str) -> Iterator[tuple[str, str]]:
    """(commit and file, line) for each line `git log -p` shows as added.

    Lines are taken by the counts in each hunk's header, not by how they
    start: an added line "++ x" looks like a file's header. Split at
    newlines only: git does, and a form feed inside a line is not one.
    """
    commit = name = ""
    left = 0  # lines of the hunk still to come
    for line in log.split("\n"):
        if left:
            if line.startswith("+"):
                yield f"{commit} {name}", line[1:]
            left -= line[:1] in ("+", "-")  # not "\ No newline at end of file"
        elif hunk := _HUNK.match(line):
            left = sum(int(count or 1) for count in hunk.groups())
        elif line.startswith("commit "):
            commit = line[7:19]
        elif line.startswith("+++ "):
            name = line[4:].removeprefix("b/")


def _allowed(path: Path) -> frozenset[str]:
    lines = path.read_text().splitlines() if path.exists() else []
    return frozenset(line.split()[0] for line in lines if line.strip() and not line.startswith("#"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find credentials in the tracked files or the history.")
    parser.add_argument("--history", action="store_true", help="every line any commit added, not today's files")
    parser.add_argument("pathspecs", nargs="*", help="git pathspecs to keep to (default: everything)")
    args = parser.parse_args(argv)
    lines = history_lines(args.pathspecs) if args.history else tracked_lines(args.pathspecs)
    try:
        findings = scan(lines, _allowed(ALLOW))
    except subprocess.CalledProcessError as error:
        print(f"git failed: {error.stderr.decode(errors='replace').strip()}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"{finding.where}: {finding.kind}, fingerprint {finding.fingerprint}")
    if findings:
        print(f"{len(findings)} possible credentials. Real: revoke it first. Made up: add its fingerprint to "
              f"ci/{ALLOW.name}")
        return 1
    print("no credentials found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
