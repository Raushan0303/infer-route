"""Text somebody else chose (a caller, a provider), made safe to repeat to a third.

shortened(): an error names what was wrong with a request, and the name can
be as long as the request: one 28 MiB field name came back three times in its
own 400, 84 MB, free to send (EDGE-U1).

writable_text(): JSON can hold half of a letter ("\\ud83d"), and Python reads
it without a word. No UTF-8 text can, so a reply that holds one fails as it is
written: a 500 for an answer that was paid for (SK3-2).

is_storable(): JSON can also hold a NUL ("\\u0000"), and Postgres stores none:
the write it is part of fails, whole. So every text on its way there is asked
about first (SEC-R5-1).
"""

# Enough to recognize a field, a tool or a model by.
MAX_NAME_CHARS = 200
_CUT = "[...]"
REPLACEMENT_CHARACTER = "\ufffd"  # U+FFFD, what stands for a letter that could not be read


def is_unicode(text: str) -> bool:
    """False for a str that holds a lone surrogate."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def is_storable(text: str) -> bool:
    """Whether Postgres can keep `text`, in a text column or in JSONB: it takes neither a NUL nor a lone surrogate."""
    return "\0" not in text and is_unicode(text)


def shortened(text: str, most: int = MAX_NAME_CHARS) -> str:
    """`text` in at most `most` characters: whole, or its beginning and its end.

    The end too, for in a message it says what was expected ("..., which is not in tools").
    """
    if len(text) <= most:
        return text
    tail = (most - len(_CUT)) // 3
    return text[:most - len(_CUT) - tail] + _CUT + text[-tail:]


def writable_text(text: str) -> str:
    """`text` as UTF-8 can hold it: two halves of a letter that stand together joined, any other half as U+FFFD."""
    try:
        text.encode()
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def repeatable(text: str, most: int = MAX_NAME_CHARS) -> str:
    """`text` short enough, and whole enough, for an error reply."""
    return writable_text(shortened(text, most))
