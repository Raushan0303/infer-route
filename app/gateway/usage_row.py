"""One usage_log row, and the storable copy that goes in when Postgres refuses it as written.

usage_log is the billing and attribution record, so a billed call must
leave a row. Parsing keeps out what Postgres cannot store in what a caller
sends (control characters, over-long model names: app/gateway/models.py),
but a value can still arrive from elsewhere, such as a provider's name for
the model that answered, longer than its column. So a row Postgres refuses
goes in once more with every text field made storable, and `sanitized`
set: the token counts and the cost are the record, and a shortened label
is worth more than a lost row.

Each row carries its own id (row_id), fixed when the row is made, before
its first INSERT, and kept with it in the outbox. usage_log has a unique
index on it and the INSERT skips a row it has, so a row written again (an
outbox replay cut off after its INSERT went in) is written once. One request
can bill several rows (a RAG query's embedding, then the chat call), so the
request id cannot be that key.
"""
import json
import uuid
from dataclasses import asdict, dataclass, field, replace

# The text columns and their widths (VARCHAR(n), app/core/database.py).
TEXT_COLUMN_WIDTHS = {
    "tenant_id": 128,
    "provider": 64,
    "model": 128,
    "routing_decision": 128,
    "trace_id": 64,
    "request_id": 64,
    "key_id": 64,
    "requested_model": 256,
    "finish_reason": 32,
    "cost_status": 16,
    "purpose": 32,
    "price_version": 32,
    "region": 32,
}
REPLACEMENT_CHARACTER = "\ufffd"

# How an earlier build of this branch kept a row in the outbox: its INSERT's
# values in column order, {"args": [...], "created_at": ...}. None marks a
# value the row works out for itself (total_tokens, cost_usd_exact).
EARLIER_OUTBOX_ARGS = (
    "tenant_id", "provider", "model", "input_tokens", "output_tokens", None, "cost_usd", "cache_hit",
    "routing_decision", "trace_id", "request_id", "key_id", "requested_model", "cache_read_tokens",
    "cache_write_tokens", "finish_reason", "metadata", None,
)
# The namespace of the row ids derived for such rows (uuid5).
_EARLIER_ROW_IDS = uuid.UUID("5d0b2a3e-6c1f-4f7e-9a2b-0c8e4d6f1a37")

# The outbox's line formats (OP-07), oldest first: each one's row fields. A
# line is {"v": <format>, "row": {...}, "created_at": ...}; a line with no
# "v" was written before lines carried one, in its file's format. Each
# format has a file of its own, `<INFERROUTE_USAGE_OUTBOX_PATH>.v<n>` (format
# 1, the path itself: app/gateway/routes.py usage_outbox_at), and a build
# writes its newest and drains every older one, so an older build never
# claims a line it cannot read. A change to UsageRow's fields is a new
# format: tests/gateway/test_outbox_line_versions.py fails until it is listed
# here (C-OUTBOX-ROUND1-LINES was such a change, made without one).
OUTBOX_LINE_FIELDS: dict[int, tuple[str, ...]] = {
    1: ("tenant_id", "provider", "model", "input_tokens", "output_tokens", "cost_usd", "cache_hit",
        "routing_decision", "trace_id", "request_id", "key_id", "requested_model", "cache_read_tokens",
        "cache_write_tokens", "finish_reason", "metadata", "cost_status", "sanitized", "row_id"),
    # The bill of record (package 11).
    2: ("tenant_id", "provider", "model", "input_tokens", "output_tokens", "cost_usd", "cache_hit",
        "routing_decision", "trace_id", "request_id", "key_id", "requested_model", "cache_read_tokens",
        "cache_write_tokens", "finish_reason", "metadata", "cost_status", "sanitized", "row_id",
        "purpose", "part", "cache_write_1h_tokens", "unit_prices", "price_version", "region"),
    # What the caps were charged (MONEY-N4).
    3: ("tenant_id", "provider", "model", "input_tokens", "output_tokens", "cost_usd", "cache_hit",
        "routing_decision", "trace_id", "request_id", "key_id", "requested_model", "cache_read_tokens",
        "cache_write_tokens", "finish_reason", "metadata", "cost_status", "sanitized", "row_id",
        "purpose", "part", "cache_write_1h_tokens", "unit_prices", "price_version", "region", "charged_usd"),
}
OUTBOX_LINE_VERSION = max(OUTBOX_LINE_FIELDS)


class LineFromNewerBuild(Exception):
    """An outbox line in a format this build does not know: a newer build's row, never to be dropped here."""

    def __init__(self, version: int):
        super().__init__(f"an outbox line of format {version}; this build reads up to {OUTBOX_LINE_VERSION}")
        self.version = version


def outbox_file(path: str, version: int) -> str:
    """The outbox file that keeps lines of format `version`, for INFERROUTE_USAGE_OUTBOX_PATH `path`."""
    return path if version == 1 else f"{path}.v{version}"


def _unstorable(char: str) -> bool:
    # Postgres keeps neither NUL nor a lone UTF-16 surrogate, in text or in jsonb.
    return char == "\x00" or "\ud800" <= char <= "\udfff"


def storable_text(value: str, width: int | None = None) -> str:
    """`value` with each character Postgres cannot keep replaced by U+FFFD, cut to `width` characters."""
    cleaned = "".join(REPLACEMENT_CHARACTER if _unstorable(c) else c for c in value)
    return cleaned if width is None else cleaned[:width]


@dataclass(frozen=True)
class UsageRow:
    """The values of one usage_log row. `model` served the call; `requested_model` is the one the caller named.

    cost_usd None: the cost is unknown (NULL). cost_status says how the cost
    was arrived at, as x_routing.cost_status does: priced, estimated (the
    provider never reported the usage), unknown, not_billed (a cache hit), or
    unconfirmed (a call its process died during, billed at its bound:
    attempt:interrupted).

    The bill of record (MON-05): `purpose` is "tenant" for the tenant's own
    calls and "gateway_internal" for a call the gateway made for itself
    because of the tenant's request; `part` numbers the models that billed
    for one call (0 first); `unit_prices` are the rates each token was billed
    at (USD per 1M, region applied), `price_version` the price table's
    fingerprint and `region` where the provider ran it (usage.inference_geo).

    charged_usd: what the budget ledger was charged for the call, which a lost
    ledger is rebuilt from (app/budget/rebuild.py). It is not the cost where a
    capped tenant's cost was unknown or estimated: the cap is kept by charging
    the attempt's bound or the whole hold. None: the ledger was charged the
    cost, whatever that is (nothing, when it is unknown).
    """

    tenant_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = 0.0
    cache_hit: bool = False
    routing_decision: str = ""
    trace_id: str = ""
    request_id: str | None = None
    key_id: str | None = None
    requested_model: str | None = None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    finish_reason: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    cost_status: str | None = None
    # True when Postgres refused the row as written and this copy went in instead.
    sanitized: bool = False
    row_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    purpose: str = "tenant"
    part: int = 0
    cache_write_1h_tokens: int = 0
    unit_prices: dict[str, float | None] | None = None
    price_version: str | None = None
    region: str | None = None
    charged_usd: float | None = None

    def insert_args(self) -> list:
        """The values for _USAGE_INSERT (app/gateway/routes.py), in its column order."""
        return [
            self.tenant_id, self.provider, self.model, self.input_tokens, self.output_tokens,
            self.input_tokens + self.output_tokens, self.cost_usd, self.cache_hit, self.routing_decision,
            self.trace_id, self.request_id, self.key_id, self.requested_model, self.cache_read_tokens,
            self.cache_write_tokens, self.finish_reason, json.dumps(self.metadata),
            # cost_usd_exact: the same cost with ten decimals (cost_usd keeps six on older tables).
            self.cost_usd, self.sanitized, self.row_id, self.cost_status,
            self.purpose, self.part, self.cache_write_1h_tokens,
            None if self.unit_prices is None else json.dumps(self.unit_prices), self.price_version, self.region,
            self.charged_usd,
        ]

    def storable(self) -> tuple["UsageRow", list[str]]:
        """A copy whose text fields Postgres can keep, and the names of the fields that changed.

        No change: (self, []).
        """
        changes: dict = {}
        for name, width in TEXT_COLUMN_WIDTHS.items():
            value = getattr(self, name)
            if isinstance(value, str) and storable_text(value, width) != value:
                changes[name] = storable_text(value, width)
        metadata = {storable_text(key): storable_text(value) for key, value in self.metadata.items()}
        if metadata != self.metadata:
            changes["metadata"] = metadata
        if not changes:
            return self, []
        return replace(self, sanitized=True, **changes), sorted(changes)

    def to_outbox(self) -> dict:
        """The row as the outbox keeps it (JSON)."""
        return asdict(self)

    @classmethod
    def from_outbox(cls, data: dict, version: int | None = None) -> "UsageRow":
        """A row the outbox kept, in line format `version` (None: a line written before lines carried one).

        A field of a later format takes its default. Raises LineFromNewerBuild
        for a format this build does not know, and TypeError for a line that
        is not a row (or names a field its format does not have).
        """
        if version is not None and (not isinstance(version, int) or version < 1):
            raise TypeError(f"an outbox line's format is a positive number, not {version!r}")
        if version is not None and version > OUTBOX_LINE_VERSION:
            raise LineFromNewerBuild(version)
        if not isinstance(data, dict):
            raise TypeError("an outbox row is a JSON object")
        if version is not None and not data.keys() <= set(OUTBOX_LINE_FIELDS[version]):
            raise TypeError(f"fields format {version} does not have: {sorted(data.keys() - set(OUTBOX_LINE_FIELDS[version]))}")
        return cls(**data)

    @classmethod
    def from_earlier_outbox(cls, args: list, created_at: str) -> "UsageRow":
        """A row an earlier build kept as its INSERT's values (EARLIER_OUTBOX_ARGS).

        Raises TypeError or ValueError for a line that is not one. Its row_id
        is derived from the line, so a replay of it cut off after its INSERT
        still writes it once. cost_status stays NULL, as on every row that
        build wrote.
        """
        if not isinstance(args, list) or len(args) != len(EARLIER_OUTBOX_ARGS):
            raise TypeError(f"an earlier outbox row is a list of {len(EARLIER_OUTBOX_ARGS)} values")
        fields = {name: value for name, value in zip(EARLIER_OUTBOX_ARGS, args) if name is not None}
        fields["metadata"] = json.loads(fields["metadata"])  # kept as its JSON text
        line = json.dumps([args, created_at], separators=(",", ":"))
        return cls(**fields, row_id=str(uuid.uuid5(_EARLIER_ROW_IDS, line)))
