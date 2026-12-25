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
import uuid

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
