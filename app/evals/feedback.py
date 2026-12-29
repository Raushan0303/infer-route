import logging
from collections import deque
from dataclasses import dataclass, field
from app.observability.metrics import feedback_total
from app.core.config import settings
from app.core import tenant_storage
from app.core.connection_share import EVERY_TENANT, PoolBusy, tenant_connection
from app.core.database import DataError, db
from app.core.tenant_storage import DataRefused, StorageFull, Store, WrittenTooMuch

logger = logging.getLogger("inferroute")

# What an entry takes of the disk beside its texts: its row, and its places in four indexes.
_ENTRY_BYTES = 350
FEEDBACK_STORE = Store(
    "feedback", "feedback", "Ask the operator to raise INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT or remove old entries",
    f"SELECT COALESCE(sum({_ENTRY_BYTES} + 2 * octet_length(trace_id) + COALESCE(octet_length(comment), 0)), 0) "
    "FROM feedback WHERE tenant_id = $1")


@dataclass
class FeedbackEntry:
    trace_id: str
    thumbs: str
    comment: str = ""
    model: str = ""
    provider: str = ""
    variant: str = ""
    tenant_id: str = ""


class FeedbackStore:
    """Thumbs up and down on traces, each kept with the tenant that gave it.

    A tenant's stats count its own feedback only; tenant_id=None counts every
    tenant's (the admin token's view, GET /v1/feedback/stats).
    """

    def __init__(self, max_entries: int | None = None):
        # The newest entries only: Postgres is the record, and an unbounded
        # list let any caller grow the gateway's memory until it was killed.
        self._entries: deque[FeedbackEntry] = deque(maxlen=max_entries or settings.feedback_memory_max_entries)
        self._db = db

    async def record(
        self,
        trace_id: str,
        thumbs: str,
        comment: str = "",
        model: str = "",
        provider: str = "",
        variant: str = "",
        tenant_id: str = "",
    ) -> None:
        entry = FeedbackEntry(
            trace_id=trace_id,
            thumbs=thumbs,
            comment=comment,
            model=model,
            provider=provider,
            variant=variant,
            tenant_id=tenant_id,
        )
        # In a transaction, though it is one statement: a write cancelled by
        # its request's deadline (app/gateway/write_deadline.py) then never
        # sends its COMMIT, where a cancelled autocommit INSERT could still
        # complete on the server. Memory is written after Postgres, so a
        # cancelled write leaves no entry here either.
        try:
            # It is stored for free, 10 a second and 8 KB each at most: 6 GB a day of the disk all tenants share.
            size = _ENTRY_BYTES + 2 * len(trace_id.encode()) + len((comment or "").encode())
            async with tenant_connection(self._db, tenant_id) as conn, tenant_storage.counted(
                    self._db, conn, tenant_id, FEEDBACK_STORE, settings.feedback_max_bytes_per_tenant, size) as write:
                await tenant_storage.finish(conn, tenant_id, write, size, size)
                write.sending(size)
                await conn.execute(
                    """INSERT INTO feedback (trace_id, thumbs, comment, model, provider, variant, tenant_id)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)""",
                    trace_id, thumbs, comment, model, provider, variant, tenant_id,
                )
        except (PoolBusy, StorageFull, WrittenTooMuch):  # Postgres is well: an entry only this process has would be missing from every later count
            raise
        except DataError as e:
            raise DataRefused(e.sqlstate) from None
        except Exception as e:
            logger.warning("Failed to persist feedback to Postgres (in-memory only): %s", e)
        self._entries.append(entry)
        feedback_total.labels(thumbs=thumbs).inc()
        logger.info("Feedback recorded: trace_id=%s thumbs=%s", trace_id, thumbs)

    async def get_stats(self, model: str | None = None, tenant_id: str | None = None) -> dict:
        """Counts of the feedback on `model` (any model when None) given by `tenant_id` (every tenant when None)."""
        model = model or None
        try:
            async with tenant_connection(self._db, tenant_id or EVERY_TENANT) as conn:
                row = await conn.fetchrow(
                    """SELECT
                        COUNT(*) as total,
                        COUNT(*) FILTER (WHERE thumbs = 'up') as thumbs_up,
                        COUNT(*) FILTER (WHERE thumbs = 'down') as thumbs_down
                    FROM feedback
                    WHERE ($1::text IS NULL OR model = $1) AND ($2::text IS NULL OR tenant_id = $2)""",
                    model, tenant_id,
                )

                if row is None or row["total"] == 0:
                    return {"total": 0, "thumbs_up": 0, "thumbs_down": 0, "up_rate": 0.0}

                return {
                    "total": row["total"],
                    "thumbs_up": row["thumbs_up"],
                    "thumbs_down": row["thumbs_down"],
                    "up_rate": row["thumbs_up"] / row["total"] if row["total"] > 0 else 0.0,
                }
        except Exception as e:
            logger.warning("Failed to query feedback from Postgres (using in-memory): %s", e)
            filtered = [e for e in self._entries
                        if model in (None, e.model) and tenant_id in (None, e.tenant_id)]
            total = len(filtered)
            if total == 0:
                return {"total": 0, "thumbs_up": 0, "thumbs_down": 0, "up_rate": 0.0}
            up = sum(1 for e in filtered if e.thumbs == "up")
            down = sum(1 for e in filtered if e.thumbs == "down")
            return {
                "total": total,
                "thumbs_up": up,
                "thumbs_down": down,
                "up_rate": up / total,
            }

    def forget_tenant(self, tenant_id: str) -> int:
        """Drop a deleted tenant's feedback from memory: how many entries went. Its rows go from Postgres with its keys."""
        kept = [entry for entry in self._entries if entry.tenant_id != tenant_id]
        forgotten = len(self._entries) - len(kept)
        self._entries = deque(kept, maxlen=self._entries.maxlen)
        return forgotten

    def get_entries(self) -> list[FeedbackEntry]:
        return list(self._entries)
