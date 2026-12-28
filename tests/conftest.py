import atexit
import ipaddress
import os
import shutil
import socket
import tempfile

# Before any app import: Settings() is built at import time. An empty endpoint
# turns OTLP export off, so no test leaves a background exporter posting
# spans to localhost:4318 at interpreter exit.
os.environ["INFERROUTE_OTLP_EXPORTER_ENDPOINT"] = ""

# The gateway's default is auth_mode "keys". Most suites predate keys and
# drive the app as an open-mode loopback caller, so the process runs open on
# 127.0.0.1. The keys mode has its own suites (tests/auth/), which build an
# Authenticator over a test registry instead of reading these settings.
os.environ["INFERROUTE_AUTH_MODE"] = "open"
os.environ["INFERROUTE_GATEWAY_HOST"] = "127.0.0.1"
# Key files from any test that issues keys through the real app go to a
# throwaway directory, never the working tree.
_KEY_DIR = tempfile.mkdtemp(prefix="inferroute-test-keys-")
atexit.register(shutil.rmtree, _KEY_DIR, ignore_errors=True)
os.environ["INFERROUTE_KEY_STORE"] = "json"
os.environ["INFERROUTE_KEY_STORE_PATH"] = os.path.join(_KEY_DIR, "keys.json")
os.environ["INFERROUTE_USAGE_OUTBOX_PATH"] = os.path.join(_KEY_DIR, "usage_outbox.jsonl")
os.environ.pop("INFERROUTE_ADMIN_TOKEN", None)
os.environ.pop("INFERROUTE_METRICS_TOKEN", None)
# The host names test transports put in the Host header: open mode serves
# only the names this lists (app/gateway/middleware.py open_mode_refusal).
os.environ["INFERROUTE_OPEN_MODE_ALLOWED_HOSTS"] = "localhost,127.0.0.1,::1,test,t,testserver"
os.environ.pop("INFERROUTE_CORS_ALLOW_ORIGINS", None)
# No budget ledger from the real lifespan: it would talk to a Redis on
# localhost. The budget suites install a fakeredis ledger themselves.
os.environ["INFERROUTE_BUDGET_ENABLED"] = "false"
# The gateway's own Postgres and Redis at a closed loopback port, whatever the
# shell or a .env says. The defaults (localhost:5432 and :6379) are where a
# developer's own databases listen, and the real lifespan (tests/test_lifespan.py)
# would run its migration there. Suites that need a server name a throwaway
# one in INFERROUTE_TEST_* (tests/postgres_server.py).
os.environ["INFERROUTE_POSTGRES_DSN"] = "postgresql://inferroute-tests@127.0.0.1:1/inferroute-tests"
os.environ["INFERROUTE_REDIS_URL"] = "redis://127.0.0.1:1/0"

# No test may reach a real provider: only loopback and Unix sockets connect.
# A test that needs a provider uses a fake transport instead.
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo
_LOCAL_NAMES = {"localhost", "testserver", "test", "t"}


def _is_local(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode()
    if not isinstance(host, str) or host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _guard(address) -> None:
    if isinstance(address, tuple) and not _is_local(address[0]):
        raise OSError(f"network access is disabled in tests (tried {address[0]})")


def _guarded_connect(self, address):
    _guard(address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _guard(address)
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if not _is_local(host):
        raise socket.gaierror(f"network access is disabled in tests (tried to resolve {host})")
    return _real_getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
socket.getaddrinfo = _guarded_getaddrinfo

# In CI (INFERROUTE_TEST_REQUIRE_SERVICES=1) a test that skips fails instead.
from tests.require_services import pytest_make_collect_report, pytest_runtest_makereport  # noqa: F401
# Tests marked nightly (real gateway processes, an older release) are deselected, not skipped, unless
# INFERROUTE_TEST_NIGHTLY=1 or --nightly: the nightly job runs them, and a skip would fail the services job.
from tests.nightly import pytest_addoption, pytest_collection_modifyitems  # noqa: F401

# The service fixtures (redis; fresh_dsn and plain_dsn), for every test module, without an import
# in each. An imported fixture reads to pyflakes as a name the test's parameter redefines, and
# silencing that (F811) would also hide a duplicated test, whose first copy never runs.
pytest_plugins = ["tests.redis_server", "tests.postgres_server", "tests.loop_steps"]

import pytest
from unittest.mock import AsyncMock, MagicMock
from app.routing.strategies import ProviderHealth


@pytest.fixture(autouse=True)
def _usage_outbox_per_test(monkeypatch, tmp_path):
    """Each test its own usage outbox: rows one test keeps (its Postgres is
    unreachable) never replay into another test's database fake."""
    from app.gateway import usage_writer
    from app.gateway.usage_outbox import UsageOutbox
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    monkeypatch.setattr(usage_writer, "_writer", usage_writer.UsageWriter())  # each test its own batch writer
    monkeypatch.setattr(usage_writer, "_spooled", set())
    yield
    outbox.attempts.close()  # this process's journal lock, released


@pytest.fixture(autouse=True)
def _logging_as_it_was():
    """The real lifespan configures logging for the process (app/observability/logs.py): put it back after each
    test, so a test that ran it does not change which lines the tests after it see."""
    import logging
    names = ("", "inferroute", "uvicorn", "uvicorn.error", "uvicorn.access")
    saved = {name: (lambda lg: (list(lg.handlers), lg.level, lg.propagate, lg.disabled))(logging.getLogger(name))
             for name in names}
    yield
    for name, (handlers, level, propagate, disabled) in saved.items():
        logger = logging.getLogger(name)
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate, logger.disabled = propagate, disabled


@pytest.fixture
def mock_adapter():
    adapter = AsyncMock()
    adapter.complete.return_value = MagicMock(
        content="test response",
        model="test-model",
        usage=MagicMock(input_tokens=10, output_tokens=5),
        provider="test",
        latency_ms=100.0,
        id="test-id",
    )
    adapter.health_check.return_value = True
    return adapter


@pytest.fixture
def healthy_providers(mock_adapter):
    return [
        ProviderHealth(
            provider_id="anthropic", adapter=mock_adapter, base_url="",
            ewma_latency=850, in_flight=5, weight=0.5,
        ),
        ProviderHealth(
            provider_id="openai", adapter=mock_adapter, base_url="",
            ewma_latency=1500, in_flight=3, weight=0.3,
        ),
        ProviderHealth(
            provider_id="vllm", adapter=mock_adapter, base_url="",
            ewma_latency=2100, in_flight=8, weight=0.2,
        ),
    ]


@pytest.fixture
def every_close_is_soon(monkeypatch):
    """The server closes at once, however late a busy machine sees it. How long the window is: test_exchange.py."""
    monkeypatch.setattr("app.adapters.exchange.IDLE_CLOSE_WINDOW_S", 3600.0)
