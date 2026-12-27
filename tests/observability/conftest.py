import pytest


@pytest.fixture
def harness(monkeypatch, tmp_path):
    from tests.gateway.app_harness import Harness
    harness = Harness(monkeypatch, tmp_path)
    yield harness
    harness.restore()
