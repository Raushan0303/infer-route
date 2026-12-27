"""The process that runs a caller's strict JSON schema, so that it can be killed (WIRE-P1).

A schema is a program its caller wrote: a `pattern` can take the regex engine
exponential time, and so can a chain of `allOf` and `$ref`. Python cannot
stop that from inside: the engine holds the GIL for the whole match, so a
thread, or a timeout on the event loop, waits with everybody else. Only
another process can be ended on time. app/adapters/schema_check.py starts
this one, gives it one job at a time, and kills it when a job overruns.

It reads one JSON job per line and answers with one JSON line:

    {"schemas": [schema, ...]}             before the call: can each be run at all?
        -> {"index": 1, "problem": "..."}  or {"problem": null}
    {"replies": [[schema, text], ...]}     after it: does each reply keep its schema?
        -> {"violation": "..."}            or {"violation": null}
    either, when the validator raises
        -> {"failed": "RecursionError"}

It fetches nothing: the registry its validators resolve against is empty. It
gets none of the gateway's environment (which holds provider keys), and ends
itself when a job runs far past its limit, or when the gateway is gone.
"""
import json
import signal
import sys
from typing import Any

import jsonschema  # type: ignore[import-untyped]
from referencing import Registry, Specification
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012, specification_with

from app.gateway.schema_refs import REF_KEYWORDS

READY = {"ready": True}
MAX_PROBLEM_CHARS = 300
# Keywords whose subschemas judge the same value as the schema they are in.
_SAME_VALUE = ("not", "if", "then", "else")
_SAME_VALUE_LISTS = ("allOf", "anyOf", "oneOf", "extends")
_SAME_VALUE_NAMED = ("dependentSchemas", "dependencies")
# One value of each kind, for a trial run of a schema.
_TRIALS: tuple[Any, ...] = ({}, [], "", 0, None)


def _validator_class(schema: Any) -> Any:
    return jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)


def _specification(schema: Any) -> Specification:
    """Where the schema's dialect keeps its subschemas, anchors and ids, as its validator reads them."""
    validator = _validator_class(schema)
    return specification_with(validator.ID_OF(validator.META_SCHEMA), default=DRAFT202012)


def schema_problem(schema: Any) -> str | None:
    """Why `schema` cannot be run, or None. Its own text may be quoted: the caller wrote it."""
    validator = _validator_class(schema)
    try:
        validator.check_schema(schema)
    except jsonschema.exceptions.SchemaError as error:
        place = "/".join(str(part) for part in error.absolute_path)
        return f"{place + ': ' if place else ''}{error.message}"[:MAX_PROBLEM_CHARS]
    problem = _reference_problem(schema)
    if problem is None:
        # What is left shows only in a run: whatever this raises, or a run past the limit, is a refusal too.
        for value in _TRIALS:
            list(validator(schema, registry=Registry()).iter_errors(value))
    return problem


def _reference_problem(schema: Any) -> str | None:
    """A reference in `schema` that leads nowhere, or back to where it started, or None.

    Follows each reference the way the validator does: from the nearest $id,
    to a place ("#/$defs/item") or an anchor ("#item"), and on into whatever
    it finds there. Subschemas come from the dialect's own keywords, so a
    property that is called "id" or "$ref" is only a name.
    """
    specification = _specification(schema)
    root = specification.create_resource(schema)
    uri = root.id() or ""
    registry = Registry().with_resource(uri, root).crawl()  # every $id and anchor, found once
    waiting = [(root, registry.resolver(uri))]
    same_value: dict[int, list[int]] = {}  # a subschema -> those it judges the same value by; keyed by identity
    while waiting:
        resource, resolver = waiting.pop()
        contents = resource.contents
        if not isinstance(contents, dict) or id(contents) in same_value:
            continue
        same_value[id(contents)] = [id(part) for part in _same_value_parts(contents)]
        waiting.extend((part, resolver.in_subresource(part)) for part in resource.subresources())
        for ref in (contents.get(keyword) for keyword in REF_KEYWORDS):
            if not isinstance(ref, str):
                continue
            try:
                found = resolver.lookup(ref)
            except Unresolvable:
                return f"the reference {ref[:200]!r} points at nothing in the schema"
            if not isinstance(found.contents, (dict, bool)):
                return f"the reference {ref[:200]!r} points at something that is no schema"
            same_value[id(contents)].append(id(found.contents))
            waiting.append((specification.create_resource(found.contents), found.resolver))
    if _has_cycle(same_value):
        return "a reference leads back to itself without going into the value, so a check would never end"
    return None


def _same_value_parts(schema: dict) -> list[Any]:
    parts = [schema[keyword] for keyword in _SAME_VALUE if keyword in schema]
    for keyword in _SAME_VALUE_LISTS:
        held = schema.get(keyword)
        parts += held if isinstance(held, list) else []
    for keyword in _SAME_VALUE_NAMED:
        held = schema.get(keyword)
        parts += held.values() if isinstance(held, dict) else []
    return parts


def _has_cycle(leads_to: dict[int, list[int]]) -> bool:
    """Whether some path comes back to a node it went through. A loop, not recursion: the caller chose the depth."""
    left_to_enter = {node: 0 for node in leads_to}
    for nodes in leads_to.values():
        for node in nodes:
            if node in left_to_enter:
                left_to_enter[node] += 1
    free = [node for node, count in left_to_enter.items() if count == 0]
    ordered = 0
    while free:
        ordered += 1
        for node in leads_to[free.pop()]:
            if node in left_to_enter:
                left_to_enter[node] -= 1
                if left_to_enter[node] == 0:
                    free.append(node)
    return ordered < len(leads_to)


def schema_violation(schema: Any, text: str) -> str | None:
    """Which rule of `schema` the JSON document `text` breaks, or None when it matches.

    Named by its place in the schema ("properties/answer/maxLength"), which
    the caller wrote. Never by the reply's own text: jsonschema's message
    quotes the value, and a key can be the model's (additionalProperties), so
    an error would hand out part of an answer that is discarded.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return "not valid JSON"
    validator = _validator_class(schema)(schema, registry=Registry())  # an empty registry: nothing is fetched
    error = jsonschema.exceptions.best_match(validator.iter_errors(value))
    if error is None:
        return None
    rule = "/".join(str(part) for part in error.absolute_schema_path) or error.validator
    return f"it fails the schema's {rule}"


def answer(job: dict) -> dict:
    """The answer to one job. Whatever the validator raises on a caller's schema is an answer too."""
    try:
        if "schemas" in job:
            for index, schema in enumerate(job["schemas"]):
                problem = schema_problem(schema)
                if problem is not None:
                    return {"index": index, "problem": problem}
            return {"problem": None}
        violations = (schema_violation(schema, text) for schema, text in job["replies"])
        return {"violation": next((violation for violation in violations if violation is not None), None)}
    except Exception as error:
        return {"failed": type(error).__name__}


def _say(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def main(give_up_after_s: float) -> None:
    """Answer jobs until the gateway closes the pipe.

    The gateway kills a job at its limit. A gateway that was itself killed
    cannot, so each job also runs under an alarm of its own: nothing handles
    the signal, so the kernel ends the process whatever the regex engine holds.
    """
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    _say(READY)
    for line in sys.stdin:
        signal.setitimer(signal.ITIMER_REAL, give_up_after_s)
        reply = answer(json.loads(line))
        signal.setitimer(signal.ITIMER_REAL, 0)
        _say(reply)
