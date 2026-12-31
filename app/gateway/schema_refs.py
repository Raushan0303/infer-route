"""The references inside a caller's JSON schema, found without following any of them.

A `$ref` may name a URL. Whoever resolves it by fetching sends a request a
tenant wrote, from inside the network: jsonschema did that for a strict
schema on a Claude call, and held the event loop until the target answered
(WIRE-P1). So a schema the gateway or a provider enforces may refer only to
itself ("#/$defs/item"), and any other reference is the caller's 400, before
a call is paid for (InferRouteRequest in app/gateway/models.py).
"""
from collections.abc import Iterator

REF_KEYWORDS = frozenset({"$ref", "$dynamicRef", "$recursiveRef"})
# Keywords whose value is plain data: a "$ref" inside is a key like any other.
_DATA_KEYWORDS = frozenset({"const", "enum", "default", "examples", "example"})
# Keywords holding schemas under names the caller chose, which may spell a keyword.
_NAMED_SCHEMAS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas",
                            "dependencies"})


def references(schema: object) -> Iterator[str]:
    """Every reference in `schema`. A loop, not recursion: the caller chose how deep it nests."""
    waiting: list[tuple[object, bool]] = [(schema, False)]  # a value, and whether its keys are names
    while waiting:
        value, keys_are_names = waiting.pop()
        if isinstance(value, list):
            waiting.extend((item, False) for item in value)
        elif isinstance(value, dict):
            for key, inner in value.items():
                if keys_are_names:
                    waiting.append((inner, False))
                elif key in REF_KEYWORDS and isinstance(inner, str):
                    yield inner
                elif key not in _DATA_KEYWORDS:
                    waiting.append((inner, key in _NAMED_SCHEMAS))


def remote_reference(schema: object) -> str | None:
    """The first reference in `schema` that leaves it, or None when every one stays inside."""
    return next((ref for ref in references(schema) if not ref.startswith("#")), None)
