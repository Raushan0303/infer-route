"""The suite exports no traces and reaches no network (tests/conftest.py)."""
import socket

import pytest

from app.core.config import settings
from app.observability import tracing
from app.observability.tracing_backend import NoopBackend


def test_otlp_export_is_off_in_tests(monkeypatch):
    assert settings.otlp_exporter_endpoint == ""
    built = []

    class Exporter:
        def __init__(self, *args, **kwargs):
            built.append(kwargs)

    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp
    monkeypatch.setattr(otlp, "OTLPSpanExporter", Exporter)
    tracing.TracingContext(backend=NoopBackend())
    assert built == []  # no exporter: nothing posts spans to localhost:4318


def test_non_loopback_connections_are_refused():
    with socket.socket() as s, pytest.raises(OSError, match="network access is disabled"):
        s.connect(("203.0.113.7", 443))  # TEST-NET-3: never routable anyway
    with pytest.raises(OSError, match="network access is disabled"):
        socket.getaddrinfo("api.anthropic.com", 443)
