"""Token counts as a provider sent them: read as anybody's JSON, and never larger than the books can hold.

A count that cannot be read makes the call's usage unknown, which has rules
of its own (InferRouteUsage.not_reported): it must not lose the answer beside
it, which is good, and paid for.
"""

# More tokens than any call uses: past it a count is a fault. Input and output, each up to it, and their total all
# fit the usage row's INTEGER columns (2,147,483,647).
MAX_COUNT = 1_000_000_000


def is_count(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and 0 <= value <= MAX_COUNT and value == value // 1


def token_count(value: object) -> int:
    """`value` as a token count, 0 when it was left out. Raises ValueError for anything that is not one."""
    if value is None:
        return 0
    if not isinstance(value, (int, float)) or not is_count(value):
        raise ValueError("not a token count")
    return int(value)


def total_count(*counts: int) -> int:
    """The sum of `counts`. Raises ValueError when it is past MAX_COUNT, though each of them was not (SK3-4)."""
    return token_count(sum(counts))
