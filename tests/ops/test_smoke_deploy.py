"""ops/smoke_deploy.py, which CI runs each night against real containers: what of it can be wrong without one."""
import importlib.util
import json
import re
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "ops" / "smoke"


def _module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = _module(REPO / "ops" / "smoke_deploy.py")


class _Compose(yaml.SafeLoader):
    pass


_Compose.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))
DEPLOYED = yaml.safe_load((REPO / "ops/deploy/compose.yml").read_text())["services"]
ADDED_TEXT = (SMOKE / "monitoring.compose.yml").read_text()
ADDED = yaml.load(ADDED_TEXT, Loader=_Compose)["services"]  # noqa: S506 - a SafeLoader


@contextmanager
def _serving(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_every_port_it_publishes_is_a_free_one_on_loopback():
    """The deployment's own ports would clash with one that runs beside it, so each is replaced, not added to."""
    fixed = {name for name, service in DEPLOYED.items() if service.get("ports")} - {"gateway"}  # GATEWAY_PORT=
    assert fixed <= set(ADDED)
    for name, service in ADDED.items():
        for port in service.get("ports", []):
            assert re.fullmatch(r"127\.0\.0\.1::\d+", port), f"{name}: {port}"
    assert ADDED_TEXT.count("ports: !override [") == len(fixed)


def test_the_receiver_stands_where_the_shipped_alertmanager_file_sends():
    shipped = (REPO / "ops/alertmanager/alertmanager.yml").read_text()
    hosts = set(re.findall(r"^\s*- url: http://([^/\s]+)/", shipped, re.M))
    assert set(ADDED["alert-receiver"]["networks"]["default"]["aliases"]) == hosts
    assert "volumes" not in ADDED["alertmanager"], "it runs the shipped file, not one of its own"


def test_the_receiver_keeps_what_it_is_sent():
    receiver = _module(SMOKE / "alert_receiver.py")
    alert = {"labels": {"alertname": "InferRouteDown"}, "status": "resolved", "annotations": {"summary": "gone"}}
    with _serving(receiver.Receiver) as url:
        smoke.fetch(url + "/inferroute/page", {"alerts": [alert]})
        [kept] = json.loads(smoke.fetch(url))
    assert (kept["path"], kept["alert"], kept["status"]) == ("/inferroute/page", "InferRouteDown", "resolved")


def test_the_fake_provider_streams_and_fails_when_asked():
    provider = _module(SMOKE / "fake_provider.py")

    def ask(url: str, content: str, **more) -> str:
        return smoke.fetch(url, {"model": "m", "messages": [{"role": "user", "content": content}], **more})

    with _serving(provider.Provider) as url:
        assert json.loads(ask(url, "hello"))["choices"][0]["message"]["content"] == "ok"
        events = [line.removeprefix("data: ") for line in ask(url, "hello", stream=True).splitlines() if line]
        assert events[-1] == "[DONE]" and json.loads(events[-2])["usage"]["total_tokens"] == 25
        for content, status in (("fail", 500), ("busy", 429)):
            with pytest.raises(urllib.error.HTTPError) as error:
                ask(url, content)
            assert error.value.code == status


def test_it_looks_for_every_rule_of_the_file():
    text = smoke.RULES.read_text()
    rules = [rule for group in yaml.safe_load(text)["groups"] for rule in group["rules"]]
    assert smoke.rule_names(text) == sorted(rule.get("alert") or rule["record"] for rule in rules)


def test_it_waits_for_every_target_of_the_file():
    jobs = yaml.safe_load(smoke.PROMETHEUS.read_text())["scrape_configs"]
    assert smoke.job_names(smoke.PROMETHEUS.read_text()) == {job["job_name"] for job in jobs}


def test_an_empty_panel_fails_unless_it_is_excused():
    dashboard = json.loads(smoke.DASHBOARD.read_text())
    queries = {(panel["id"], place) for panel in dashboard["panels"] for place, _ in enumerate(panel.get("targets", []))}
    assert set(smoke.MAY_BE_EMPTY) < queries, "an excuse for a query that is gone"
    assert set(smoke.empty_queries(dashboard, lambda _: False)) == queries - set(smoke.MAY_BE_EMPTY)
    assert smoke.empty_queries(dashboard, lambda _: True) == {}


def test_a_beat_that_stopped_shows_in_the_time_since_the_last_one():
    assert smoke.longest_gap([0, 60, 120], 150) == 60
    assert smoke.longest_gap([0, 60], 600) == 540


def test_it_waits_out_what_is_not_there_yet_and_says_what_it_last_saw(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(smoke.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(smoke.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    answers = iter([urllib.error.URLError("refused"), None, 7])

    def ask():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert smoke.until(10, "it", ask) == 7

    def never():
        raise ValueError("half a target")

    with pytest.raises(smoke.Failed, match="it: not within 10 s .*half a target"):
        smoke.until(10, "it", never)


def test_it_uses_a_compose_project_of_its_own_and_leaves_no_secret_open(tmp_path):
    """Its cleanup removes volumes: under the deployment's own project name it would remove the bill."""
    run = smoke.Deployment("inferroute:x", tmp_path)
    assert run.project.startswith("inferroute-smoke-deploy-")
    token = tmp_path / "metrics_token"
    assert token.stat().st_mode & 0o004, "Prometheus runs as 65534"
    assert f"INFERROUTE_METRICS_TOKEN={token.read_text()}\n" in (tmp_path / "gateway").read_text()
    given = {line.partition("=")[0] for line in (tmp_path / "deploy").read_text().splitlines()}
    asked = "".join((REPO / file).read_text() for file in smoke.FILES)
    assert set(re.findall(r"(?<!\$)\$\{(\w+):\?", asked)) <= given


def test_ci_runs_it_each_night():
    jobs = yaml.safe_load((REPO / ".github/workflows/nightly.yml").read_text())["jobs"]
    assert any("make smoke-deploy" in step.get("run", "") for job in jobs.values() for step in job["steps"])
    assert "\nsmoke-deploy:" in (REPO / "Makefile").read_text()
