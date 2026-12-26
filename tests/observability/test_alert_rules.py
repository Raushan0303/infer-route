"""The alert rules and the dashboard name only what the gateway exports, and each alert has a runbook.

An alert on a metric the code never exports (a typo, a rename) never fires,
and nothing says so; neither does a panel. So every metric a rule or a panel
names is checked against the gateway's own registry, each label it matches
on against that metric's labels, and each label value it matches against the
code's own strings. Each alert's `runbook` must name a heading in
OPERATIONS.md, and each alert must have a case in promtool's unit tests,
which run here when promtool is on PATH (or INFERROUTE_TEST_PROMTOOL names it).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

import app.main  # noqa: F401 - registers every metric the gateway exports, the outbox gauge included

REPO = Path(__file__).resolve().parents[2]
RULES = REPO / "ops" / "prometheus" / "alerts.yml"
RULE_TESTS = REPO / "ops" / "prometheus" / "alerts.test.yml"
DASHBOARD = REPO / "ops" / "grafana" / "dashboards" / "inferroute.json"
OPERATIONS = REPO / "OPERATIONS.md"

# Series Prometheus makes itself, and labels it adds to every scraped series.
PROMETHEUS_SERIES = {"up"}
TARGET_LABELS = {"instance", "job", "le"}
SEVERITIES = {"page", "ticket"}

_METRIC = re.compile(r"\b(inferroute_[a-z0-9_]+|up|python_info)\b(\{[^}]*\})?")
_MATCHER = re.compile(r'(\w+)\s*(=~|!~|!=|=)\s*"([^"]*)"')
_GROUPING = re.compile(r"\b(?:by|without)\s*\(([^)]*)\)")


def _alerts() -> list[dict]:
    groups = yaml.safe_load(RULES.read_text())["groups"]
    return [rule for group in groups for rule in group["rules"]]


def _panel_exprs() -> list[tuple[str, str]]:
    dashboard = json.loads(DASHBOARD.read_text())
    return [(panel["title"], target["expr"]) for panel in dashboard["panels"] for target in panel.get("targets", [])]


def _every_expr() -> list[tuple[str, str]]:
    return [(rule["alert"], rule["expr"]) for rule in _alerts()] + _panel_exprs()


@cache
def exported() -> dict[str, frozenset[str]]:
    """Every series name the gateway exports (a counter's _total, a histogram's _bucket...), with its labels."""
    names: dict[str, frozenset[str]] = {}
    for collector in list(REGISTRY._collector_to_names):
        labels = frozenset(getattr(collector, "_labelnames", ()))
        for family in collector.describe() if hasattr(collector, "describe") else collector.collect():
            for suffix in {"counter": ("_total",), "histogram": ("_bucket", "_count", "_sum"),
                           "summary": ("_count", "_sum")}.get(family.type, ("",)):
                names[family.name + suffix] = labels | ({"le"} if suffix == "_bucket" else set())
    return names


@cache
def _code_strings() -> str:
    return "\n".join(path.read_text() for path in (REPO / "app").rglob("*.py"))


def _named(expr: str) -> list[tuple[str, dict[str, str]]]:
    """(metric, {label: value matched}) for each series the expression selects."""
    return [(name, {label: value for label, _, value in _MATCHER.findall(selector or "")})
            for name, selector in _METRIC.findall(expr)]


@pytest.mark.parametrize("where, expr", _every_expr(), ids=lambda value: value[:60])
def test_every_metric_named_is_one_the_gateway_exports(where, expr):
    for name, _ in _named(expr):
        assert name in PROMETHEUS_SERIES or name in exported(), f"{where}: {name} is not exported by the gateway"


@pytest.mark.parametrize("where, expr", _every_expr(), ids=lambda value: value[:60])
def test_every_label_matched_or_grouped_by_is_on_the_metric(where, expr):
    series = [(name, matched) for name, matched in _named(expr) if name not in PROMETHEUS_SERIES]
    labels_of_any = set().union(*(exported()[name] for name, _ in series)) | TARGET_LABELS if series else TARGET_LABELS
    for name, matched in series:
        for label in matched:
            assert label in exported()[name] | TARGET_LABELS, f"{where}: {name} has no label {label!r}"
    for grouping in _GROUPING.findall(expr):
        for label in filter(None, (part.strip() for part in grouping.split(","))):
            assert label in labels_of_any, f"{where}: no metric in it has the label {label!r}"


@pytest.mark.parametrize("where, expr", _every_expr(), ids=lambda value: value[:60])
def test_every_label_value_matched_is_one_the_code_writes(where, expr):
    """outcome="provider_error" must be a string the code sets: a renamed outcome would silence the alert."""
    for name, matched in _named(expr):
        for label, pattern in matched.items():
            if label in TARGET_LABELS:
                continue
            for value in pattern.split("|"):
                assert f'"{value}"' in _code_strings(), f"{where}: {name}{{{label}}} is never {value!r} in app/"


def _headings() -> set[str]:
    """GitHub's anchor for each Markdown heading of OPERATIONS.md."""
    anchors = set()
    for line in OPERATIONS.read_text().splitlines():
        if line.startswith("#"):
            text = line.lstrip("#").strip().lower()
            anchors.add(re.sub(r"[^\w\- ]", "", text).replace(" ", "-"))
    return anchors


@pytest.mark.parametrize("rule", _alerts(), ids=lambda rule: rule["alert"])
def test_every_alert_says_how_bad_it_is_and_where_its_runbook_is(rule):
    assert rule["labels"]["severity"] in SEVERITIES
    annotations = rule["annotations"]
    assert annotations["summary"] and annotations["description"]
    document, _, anchor = annotations["runbook"].partition("#")
    assert document == "OPERATIONS.md"
    assert anchor in _headings(), f"OPERATIONS.md has no heading for #{anchor}"


def test_every_alert_has_a_promtool_case():
    tested = {case["alertname"] for test in yaml.safe_load(RULE_TESTS.read_text())["tests"]
              for case in test.get("alert_rule_test", [])}
    assert {rule["alert"] for rule in _alerts()} - tested == set()


def test_the_dashboard_reads_the_provisioned_data_source():
    provisioned = yaml.safe_load((REPO / "ops/grafana/provisioning/datasources/prometheus.yml").read_text())
    uids = {source["uid"] for source in provisioned["datasources"]}
    for panel in json.loads(DASHBOARD.read_text())["panels"]:
        if panel["type"] != "row":
            assert panel["datasource"]["uid"] in uids, panel["title"]


def test_the_dashboard_has_a_panel_for_each_signal_the_plan_names():
    """OBS-08 and MON-09: provider errors, breakers, dropped rows, outbox depth, fail-open, budget store, spend."""
    exprs = " ".join(expr for _, expr in _panel_exprs())
    for metric in ("inferroute_provider_attempts_total", "inferroute_circuit_breaker_state",
                   "inferroute_usage_rows_dropped_total", "inferroute_usage_outbox_pending_bytes",
                   "inferroute_limit_checks_failed_open_total", "inferroute_budget_settle_failures_total",
                   "inferroute_cost_usd_total"):
        assert metric in exprs


def test_prometheus_loads_the_rules_and_compose_mounts_them():
    config = yaml.safe_load((REPO / "prometheus.yml").read_text())
    assert config["rule_files"] == ["/etc/prometheus/rules/*.yml"]
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())["services"]
    assert "./ops/prometheus/alerts.yml:/etc/prometheus/rules/inferroute.yml:ro" in compose["prometheus"]["volumes"]
    assert {"./ops/grafana/provisioning:/etc/grafana/provisioning:ro",
            "./ops/grafana/dashboards:/var/lib/grafana/dashboards:ro"} <= set(compose["grafana"]["volumes"])


# -- promtool --------------------------------------------------------------------


def _promtool() -> str:
    found = os.environ.get("INFERROUTE_TEST_PROMTOOL") or shutil.which("promtool")
    if not found:
        pytest.skip("promtool is not on PATH and INFERROUTE_TEST_PROMTOOL is not set (CI's lint job runs it)")
    return found


def test_promtool_finds_the_rules_valid_and_every_unit_test_passes():
    promtool = _promtool()
    for command in (["check", "rules", str(RULES)], ["test", "rules", str(RULE_TESTS)]):
        result = subprocess.run([promtool, *command], capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr


def test_promtool_parses_every_dashboard_query(tmp_path):
    """Each panel's query, written as a recording rule, so promtool's parser checks it."""
    promtool = _promtool()
    rules = {"groups": [{"name": "dashboard", "rules": [
        {"record": f"dashboard:panel_{index}", "expr": expr} for index, (_, expr) in enumerate(_panel_exprs())]}]}
    path = tmp_path / "dashboard.rules.yml"
    path.write_text(yaml.safe_dump(rules))
    result = subprocess.run([promtool, "check", "rules", str(path)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_link_inside_operations_md_names_one_of_its_headings():
    links = re.findall(r"\]\(#([^)]+)\)", OPERATIONS.read_text())
    assert links, "OPERATIONS.md links its own sections"
    assert set(links) - _headings() == set()
