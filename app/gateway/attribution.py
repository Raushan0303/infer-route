"""What a call was for, and which request it was: stored with its usage row.

Metadata comes from OpenAI's `metadata` body field, or from the
X-InferRoute-Metadata header (a JSON object) for clients that can set headers
but not body fields. Both obey OpenAI's limits: at most 16 string pairs, keys
up to 64 characters, values up to 512. When both name a key, the body wins.
Metadata attributes the call (campaign, run_id, lead, step) and is never sent
to a provider.

Every response carries X-Request-Id; the same id is the usage row's request_id.
"""
import json
import math
import time
import uuid
from collections.abc import Callable

from app.gateway.models import MAX_METADATA_KEYS, UnsupportedValue, check_metadata

METADATA_HEADER = "X-InferRoute-Metadata"
REQUEST_ID_HEADER = "X-Request-Id"


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex}"


def metadata_from_header(raw: str | None) -> dict[str, str]:
    if raw is None or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        raise UnsupportedValue(METADATA_HEADER, f"{METADATA_HEADER} must be a JSON object of string pairs, "
                                                'e.g. {"campaign": "q4"}', code="invalid_value") from None
    return check_metadata(value, param=METADATA_HEADER)


def merged_metadata(body: dict[str, str] | None, header_raw: str | None) -> dict[str, str]:
    """The call's metadata: the header's pairs, overridden by the body's."""
    merged = {**metadata_from_header(header_raw), **(body or {})}
    if len(merged) > MAX_METADATA_KEYS:
        raise UnsupportedValue("metadata", f"metadata from the body and {METADATA_HEADER} together hold "
                                           f"{len(merged)} keys; the limit is {MAX_METADATA_KEYS}",
                               code="invalid_value")
    return merged


# Default taken 2026-12-29, owner to confirm: 1 KB a call.
METADATA_BYTES_A_CALL = 1024
_DAY_S = 24 * 3600


class TooMuchMetadata(Exception):
    """The tenant's calls have carried as much metadata as its rows may take for now."""

    def __init__(self, a_day: int, retry_after_s: int):
        super().__init__(f"This tenant's calls have carried too much metadata lately: past the first "
                         f"{METADATA_BYTES_A_CALL} bytes of each call, they may carry {a_day} bytes a day in all")
        self.a_day, self.retry_after_s = a_day, retry_after_s


class MetadataAllowance:
    """How much of the shared disk a tenant's calls may take with their metadata.

    It is kept with each usage row, 400 days by default, and a cache hit has
    a row too, so it costs nothing: at the default rate, calls with the most
    that OpenAI's limits allow added 9 GB a day to usage_log, and 31 GB in
    characters of four bytes; without metadata, 0.7. So what a call carries
    past METADATA_BYTES_A_CALL is counted, and a tenant may have that same
    number for each call its plan's rate admits, a day's worth at once if it
    likes. Any one call may carry all that OpenAI allows. With rate limits off
    and none in the plan there is no allowance either: the default rate would
    be one the tenant never heard of. Counted in each process, as calls in
    flight are.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._carried: dict[str, tuple[float, float]] = {}  # tenant -> (bytes not yet made good, when)

    def take(self, tenant_id: str, metadata: dict[str, str], calls_per_minute: float) -> None:
        """Count one call's metadata, or raise TooMuchMetadata and count nothing."""
        size = sum(len(text.encode()) for pair in metadata.items() for text in pair) - METADATA_BYTES_A_CALL
        if size <= 0:
            return
        made_good_per_s = calls_per_minute / 60 * METADATA_BYTES_A_CALL
        now = self._clock()
        carried, at = self._carried.get(tenant_id, (0.0, now))
        carried = max(carried - (now - at) * made_good_per_s, 0.0)
        too_much = carried + size - made_good_per_s * _DAY_S
        if carried and too_much > 0:
            raise TooMuchMetadata(int(made_good_per_s * _DAY_S), math.ceil(min(too_much, carried) / made_good_per_s))
        self._carried[tenant_id] = (carried + size, now)


metadata_allowance = MetadataAllowance()
