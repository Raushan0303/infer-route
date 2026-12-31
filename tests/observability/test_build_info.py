"""Which build is running, on the metric, the traces and the settings (RUN-O4)."""
import pytest
from prometheus_client import REGISTRY
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.main import app
from app.observability.build import VERSION, build_details, service_version
from tests.dockerfile import instructions
from tests.gateway.app_harness import ADMIN_TOKEN

COMMIT = "35e04e5b9d1c4f6a8e2d7c3b5a9f1e0d6c8b4a72"


def test_the_metric_names_this_process_s_build():
    labels = build_details()
    assert REGISTRY.get_sample_value("inferroute_build_info", labels) == 1
    assert labels == {"version": VERSION, "commit": settings.build_commit or "unknown"}


def test_the_version_carries_the_commit_when_the_image_has_one(monkeypatch):
    monkeypatch.setattr(settings, "build_commit", "")
    assert (service_version(), build_details()["commit"]) == (VERSION, "unknown")
    monkeypatch.setattr(settings, "build_commit", COMMIT)
    assert service_version() == f"{VERSION}+35e04e5b9d1c"
    assert build_details()["commit"] == COMMIT


def test_the_traces_and_the_api_document_say_the_same_build(monkeypatch):
    from app.observability import tracing

    made = []
    monkeypatch.setattr(settings, "build_commit", COMMIT)
    monkeypatch.setattr(tracing.trace, "set_tracer_provider", made.append)
    tracing.TracingContext(backend=tracing.create_tracing_backend())
    [provider] = made
    assert provider.resource.attributes["service.version"] == service_version()
    assert app.version == VERSION


def test_the_image_passes_its_build_argument_to_that_setting():
    said = {(one.keyword, one.arguments) for one in instructions()}
    assert ("ARG", "BUILD_COMMIT=") in said
    assert ("ENV", "INFERROUTE_BUILD_COMMIT=${BUILD_COMMIT}") in said


@pytest.mark.parametrize("commit", ["a b", "x" * 65, 'a"b', "a\nb"])
def test_a_commit_that_is_not_one_word_is_refused(commit):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, build_commit=commit)


@pytest.mark.asyncio
async def test_the_operator_s_health_says_which_build_runs_and_nobody_else_is_told(harness):
    harness.keys_mode()
    harness.sonnet()
    operator = await harness.request("GET", "/v1/health", key=ADMIN_TOKEN)
    assert operator.json()["build"] == build_details()
    assert "build" not in (await harness.request("GET", "/v1/health")).json()
