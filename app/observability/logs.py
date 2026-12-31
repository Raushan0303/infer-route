"""The gateway's log lines: JSON by default, each stamped with the request it belongs to.

Nothing configured logging before, so under uvicorn the "inferroute" logger
had no handler and an effective level of WARNING: every INFO line was thrown
away, and WARNING lines reached stderr through Python's last-resort handler
as a bare message, with no time, level, logger or request id (OBS-02, OP-09).

configure_logging() puts one handler on the root logger, so the gateway's
lines, uvicorn's and every library's go out in one format, and sets the
gateway's level from the settings. Each line carries the ids of the request
it was written for (request_id, trace_id, span_id, tenant_id, key_id), read
from the request's state, which the outermost middleware binds for the whole
request (bind_request_state). A line written outside any request has none.

The ids are the gateway's own: the opaque tenant id (never a tenant's name)
and a key id (never a key). No line carries prompt or answer text, unless the
tenant is named in trace_content_tenants: the gateway's messages hold none, and
the text of an exception or of a library's line, which may quote it, is cut to
known words when the line is written (app/observability/log_words.py). Python's
warnings, which it would print past every logger, are lines too. The names a caller chooses do stand
in lines: the model, the path, a tool, a RAG namespace.
"""
import asyncio
import json
import logging
import sys
import threading
import warnings
from collections.abc import Coroutine
from contextvars import Context, ContextVar, Token
from datetime import datetime, timezone
from typing import Any

from app.observability import log_writer
from app.observability.log_words import without_foreign_text

GATEWAY_LOGGER = "inferroute"
LOG_FORMATS = ("json", "text")
# What each line may carry about its request, in this order.
REQUEST_FIELDS = ("request_id", "trace_id", "span_id", "tenant_id", "key_id")
# A record's structured fields, passed as logging's extra={EVENT_FIELDS: {...}}:
# the access line and the attempt lines put theirs here.
EVENT_FIELDS = "inferroute_fields"

# The request's state dict (Starlette's scope["state"], which request.state
# writes into), bound for the life of the request by the outermost middleware.
# Layers inside fill it in as they learn more (the tenant after auth), and
# every line written meanwhile reads it as it is then.
_request_state: ContextVar[dict | None] = ContextVar("inferroute_request_state", default=None)


def bind_request_state(state: dict) -> Token:
    return _request_state.set(state)


def unbind_request_state(token: Token) -> None:
    _request_state.reset(token)


def current_request_state() -> dict | None:
    """The state of the request being served, or None outside a request."""
    return _request_state.get()


def start_outside_request(work: Coroutine[Any, Any, Any]) -> asyncio.Task:
    """Run `work` as a task that belongs to no request, though a request may be what starts it.

    A task copies the context it was created in, and with it the request's
    state, which the task keeps after the request is over: every line it
    wrote, for as long as it ran, would carry that one request's and
    tenant's ids. An empty context also keeps its spans out of the
    request's trace. For work that outlives the request that happened to
    start it: the usage replay, a late migration.
    """
    return asyncio.get_running_loop().create_task(work, context=Context())


def request_fields(state: dict | None = None) -> dict[str, str]:
    """The ids of the request: those known so far, as strings."""
    state = current_request_state() if state is None else state
    if not state:
        return {}
    fields: dict[str, Any] = {"request_id": state.get("request_id")}
    trace = state.get("trace")
    if trace is not None:
        fields["trace_id"], fields["span_id"] = trace.trace_id, trace.span_id
    principal = state.get("principal")
    fields["tenant_id"] = getattr(principal, "tenant_id", None) or state.get("tenant_id")
    fields["key_id"] = getattr(principal, "key_id", None)
    return {name: str(fields[name]) for name in REQUEST_FIELDS if fields.get(name)}


class RequestContextFilter(logging.Filter):
    """Stamps each record with its request's ids. On the handler, so records from every logger get them."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request = request_fields()
        return True


def _fit_to_write(record: logging.LogRecord) -> logging.LogRecord:
    return without_foreign_text(record, (current_request_state() or {}).get("principal"), EVENT_FIELDS)


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, message, the request's ids, then the event's own fields."""

    def format(self, record: logging.LogRecord) -> str:
        record = _fit_to_write(record)
        line: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        line.update(getattr(record, "request", None) or {})
        line.update(getattr(record, EVENT_FIELDS, None) or {})
        if record.exc_info:
            line["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            line["traceback"] = record.exc_text or self.formatException(record.exc_info)
        # ASCII with escapes: a line holding a lone surrogate, or a stdout that is not UTF-8, still writes.
        # default=str: a field no JSON type holds (a datetime, an enum) is written as text, never dropped.
        return json.dumps(line, default=str)


class TextFormatter(logging.Formatter):
    """For local development: the same facts, one readable line."""

    def __init__(self):
        super().__init__("%(asctime)s %(levelname)s %(name)s %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        record = _fit_to_write(record)
        text = super().format(record)
        fields = {**(getattr(record, "request", None) or {}), **(getattr(record, EVENT_FIELDS, None) or {})}
        return text + "".join(f" {name}={value}" for name, value in fields.items() if value is not None)


class _StdoutHandler(logging.StreamHandler):
    """Writes to whatever sys.stdout is when the line is written.

    A handler holding the stream it was built with keeps writing to it after
    it is closed or replaced (a test runner's capture), as logging's own
    last-resort handler avoids for stderr.

    The process's own stdout gets its lines from a thread (app/observability/log_writer.py):
    whoever logs, the event loop most of all, never waits for its reader.
    """

    def __init__(self):
        super().__init__()

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):  # StreamHandler.__init__ sets it; the property decides
        pass

    def handle(self, record: logging.LogRecord) -> bool:
        if self.stream is not sys.__stdout__:
            return super().handle(record)
        # Without the handler's lock: the writer has its own, and two could be taken in either order.
        kept = bool(self.filter(record))
        if kept:
            self.emit(record)
        return kept

    def emit(self, record: logging.LogRecord) -> None:
        if self.stream is not sys.__stdout__:
            super().emit(record)
            return
        try:
            line = self.format(record) + self.terminator
        except RecursionError:  # as StreamHandler does
            raise
        except Exception:
            self.handleError(record)
            return
        log_writer.writer.put(line, record.created, getattr(record, log_writer.ONLY_RECORD, False))

    def flush(self) -> None:
        """Called by logging.shutdown as the process exits, whatever the reason: a refused start's line is the last."""
        if self.stream is not sys.__stdout__:
            super().flush()
        else:
            log_writer.writer.flush()

    def handleError(self, record: logging.LogRecord) -> None:
        """Say which line could not be written. logging prints its message and arguments to stderr, uncut."""
        kind = type(sys.exception()).__name__
        line = json.dumps({"level": "ERROR", "logger": GATEWAY_LOGGER, "message":
                           f"A log line could not be written: {record.pathname}:{record.lineno} "
                           f"({record.name}): {kind}"}) + self.terminator
        if self.stream is sys.__stdout__:
            log_writer.writer.put(line, record.created)
            return
        try:
            self.stream.write(line)
        except (OSError, ValueError):  # stdout is gone, and with it every line
            pass


def _log_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """warnings.showwarning. Python's own prints the text to stderr; as an exception it is cut like any other."""
    logging.getLogger(GATEWAY_LOGGER).warning("%s at %s:%s: %s", category.__name__, filename, lineno, message)


def log_crashes() -> None:
    """For the gateway's own process: an error that nothing catches is a log line too.

    Python's own hooks write it to stderr, uncut, on the thread it happened
    on. In a container that is one more pipe to the same reader: with that one
    stopped, an error in a destructor would hold up the event loop, and the
    traceback of a crash the exit.
    """
    def ended_by(kind, error, tb) -> None:
        if not issubclass(kind, KeyboardInterrupt):  # a second Ctrl-C: the server has said that it stops
            logging.getLogger(GATEWAY_LOGGER).critical("The process ends: nothing caught this error",
                                                       exc_info=(kind, error, tb))

    def thread_ended_by(args) -> None:
        if args.exc_type is not SystemExit:
            logging.getLogger(GATEWAY_LOGGER).error("The thread %s ended: nothing caught this error",
                                                    args.thread.name if args.thread else "?",
                                                    exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    def ignored(args) -> None:
        logging.getLogger(GATEWAY_LOGGER).error("Python went on after an error that nothing could catch, in a %s",
                                                type(args.object).__name__,
                                                exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook, threading.excepthook, sys.unraisablehook = ended_by, thread_ended_by, ignored


def configure_logging(level: str = "INFO", fmt: str = "json") -> logging.Handler:
    """Send every log line to stdout in `fmt`, with the gateway's lines from `level` up. Safe to call again.

    The root logger gets the one handler (a handler of an earlier call is
    replaced; others, a test's capture, are left alone) and stays at WARNING,
    so libraries say only what went wrong. uvicorn's own loggers write
    through it too. uvicorn's access line is turned off: the gateway writes
    its own, with the request's ids, status, latency, provider and cost
    (app/observability/access_log.py).
    """
    if fmt not in LOG_FORMATS:
        raise ValueError(f"log format must be one of {', '.join(LOG_FORMATS)}, got {fmt!r}")
    handler = _StdoutHandler()
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(RequestContextFilter())
    log_writer.writer.serve(handler.format)
    root = logging.getLogger()
    for old in [h for h in root.handlers if isinstance(h, _StdoutHandler)]:
        root.removeHandler(old)
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    logging.getLogger(GATEWAY_LOGGER).setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    logging.getLogger("uvicorn").setLevel(logging.INFO)  # its start and stop lines
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    access.disabled = True
    warnings.showwarning = _log_warning
    return handler
