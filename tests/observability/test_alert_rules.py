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
import tempfile
from functools import cache
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY, CollectorRegistry, ProcessCollector

import app.main  # noqa: F401 - registers every metric the gateway exports, the outbox gauge included
from app.observability.access_log import CALLER_CAUSES, _routes_of, error_cause
from app.observability.outbox_gauge import FREE_BYTES, MIN_FREE_BYTES

REPO = Path(__file__).resolve().parents[2]
RULES = REPO / "ops" / "prometheus" / "alerts.yml"
RULE_TESTS = sorted((REPO / "ops" / "prometheus").glob("*.test.yml"))
ALERTMANAGER = REPO / "ops" / "alertmanager" / "alertmanager.yml"
DASHBOARD = REPO / "ops" / "grafana" / "dashboards" / "inferroute.json"
OPERATIONS = REPO / "OPERATIONS.md"

# Series Prometheus makes itself, and labels it adds to every scraped series.
PROMETHEUS_SERIES = {"up"}
# Series the backup job writes, not the gateway (ops/backup/pg_backup.sh, through node_exporter).
BACKUP_SERIES = set(re.findall(r"^(inferroute_backup_\w+) ", (REPO / "ops/backup/pg_backup.sh").read_text(), re.M))
# Series of node_exporter, where ops/deploy/compose.yml turns the collector on (tests/ops/test_deploy_compose.py).
HOST_SERIES = {"node_filesystem_avail_bytes": {"device"}, "node_filesystem_size_bytes": {"device"},
               "node_memory_MemAvailable_bytes": set(), "node_memory_MemTotal_bytes": set()}
# Alertmanager's own, which both prometheus.yml files scrape (tests/ops/test_deploy_compose.py). Seen on v0.28.1, each
# at 0 from the start.
ALERTMANAGER_SERIES = {"alertmanager_notifications_failed_total": {"integration", "reason"}}
OTHERS_SERIES = PROMETHEUS_SERIES | BACKUP_SERIES | set(HOST_SERIES) | set(ALERTMANAGER_SERIES)
TARGET_LABELS = {"instance", "job", "le"}
SEVERITIES = {"page", "ticket", "none"}  # none: the watchdog, which always fires

_METRIC = re.compile(r"\b(inferroute_[a-z0-9_]+|process_[a-z0-9_]+|node_[A-Za-z0-9_]+|alertmanager_[a-z_]+|up|python_info)\b(\{[^}]*\})?")
_MATCHER = re.compile(r'(\w+)\s*(=~|!~|!=|=)\s*"([^"]*)"')
_GROUPING = re.compile(r"\b(?:by|without)\s*\(([^)]*)\)")


def _rules() -> list[dict]:
    """Every rule: the alerts, and the recorded ratios some of them read."""
    groups = yaml.safe_load(RULES.read_text())["groups"]
    return [rule for group in groups for rule in group["rules"]]


def _alerts() -> list[dict]:
    return [rule for rule in _rules() if "alert" in rule]


def _recorded() -> set[str]:
    return {rule["record"] for rule in _rules() if "record" in rule}


def _panel_exprs() -> list[tuple[str, str]]:
    dashboard = json.loads(DASHBOARD.read_text())
    return [(panel["title"], target["expr"]) for panel in dashboard["panels"] for target in panel.get("targets", [])]


def _rule_exprs() -> list[tuple[str, str]]:
    return [(rule.get("alert") or rule["record"], rule["expr"]) for rule in _rules()]


def _every_expr() -> list[tuple[str, str]]:
    return _rule_exprs() + _panel_exprs()


def _process_series() -> list:
    """What prometheus_client says of its own process on Linux, where the image runs: it reads /proc, so here a copy."""
    with tempfile.TemporaryDirectory() as proc:
        (Path(proc) / "self" / "fd").mkdir(parents=True)
        (Path(proc) / "stat").write_text("btime 1798000000\n")
        (Path(proc) / "self" / "stat").write_text("1 (python) S " + " ".join(["7"] * 40))
        (Path(proc) / "self" / "limits").write_text("Max open files            1024  4096  files\n")
        return list(ProcessCollector(proc=proc, pid=lambda: "self", registry=CollectorRegistry()).collect())


@cache
def exported() -> dict[str, frozenset[str]]:
    """Every series name the gateway exports (a counter's _total, a histogram's _bucket...), with its labels."""
    names = {family.name + ("_total" if family.type == "counter" else ""): frozenset()
             for family in _process_series()}
    for collector in list(REGISTRY._collector_to_names):
        for family in collector.describe() if hasattr(collector, "describe") else collector.collect():
            # A metric of the client's has them itself, a collector of the gateway's own on each family.
            labels = frozenset(getattr(collector, "_labelnames", None) or getattr(family, "_labelnames", ()))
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
        assert name in OTHERS_SERIES or name in exported(), f"{where}: {name} is not exported by the gateway"


@pytest.mark.parametrize("where, expr", _every_expr(), ids=lambda value: value[:60])
def test_every_recorded_series_read_is_one_a_rule_records(where, expr):
    assert set(re.findall(r"\binferroute:[a-z0-9_:]+", expr)) <= _recorded(), where


@pytest.mark.parametrize("where, expr", _every_expr(), ids=lambda value: value[:60])
def test_every_label_matched_or_grouped_by_is_on_the_metric(where, expr):
    series = [(name, matched) for name, matched in _named(expr) if name not in OTHERS_SERIES]
    labels_of_any = TARGET_LABELS.union(*(exported()[name] for name, _ in series),
                                        *(ALERTMANAGER_SERIES.get(name, set()) for name, _ in _named(expr)))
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


def test_the_failure_ratio_leaves_out_the_callers_causes_and_no_other():
    """CallerRequestsFailing counts a request as failed unless its cause is the caller's (CALLER_CAUSES)."""
    selectors = [matched for rule in _rules() if rule.get("record", "").startswith("inferroute:failed_requests:")
                 for _, matched in _named(rule["expr"])]
    assert selectors
    for matched in selectors:
        assert set(matched["cause"].split("|")) - {"none"} == CALLER_CAUSES


@pytest.mark.parametrize("record, expr", [(rule["record"], rule["expr"]) for rule in _rules() if "record" in rule])
def test_a_recorded_series_reads_the_window_its_name_says(record, expr):
    """ratio_rate5m could read two minutes, and ratio_rate1d three days, with every promtool case passing (OPS-T2)."""
    windows = re.findall(r"\[([^\]]+)\]", expr)
    assert set(windows) == {re.search(r"(?:rate|increase)(\d+[mhd])$", record).group(1)}


def test_health_checks_scrapes_and_unknown_paths_are_in_no_share_of_the_callers_requests():
    """A route left out of one of the lists only shows when that route goes wrong."""
    answers = [route.path for route in _routes_of(app.main.app) if getattr(route, "path", None)]
    nobodys = {path for path in answers if path.startswith("/v1/health") or path == "/metrics"} | {"unmatched"}
    assert len(nobodys) == 5
    selectors = [(where, matched) for where, expr in _rule_exprs() for name, matched in _named(expr)
                 if name == "inferroute_http_responses_total" and matched.get("cause") != "key_store_unavailable"]
    assert len(selectors) > 20
    for where, matched in selectors:
        assert set(matched["route"].split("|")) == nobodys, where


def _causes_in(alert: str) -> list[set[str]]:
    [rule] = [rule for rule in _alerts() if rule["alert"] == alert]
    return [set(matched["cause"].split("|")) for _, matched in _named(rule["expr"]) if "cause" in matched]


def test_every_cause_the_failure_ratio_leaves_out_has_an_alert_of_its_own():
    """An hour in which every call ended as a caller's cause fired nothing: a hang, or a 401 for every tenant."""
    for alert in ("CallersGivingUp", "CallersGivingUpOnInstance", "SomeCallersGivingUp"):
        gone, not_refused, counted = _causes_in(alert)
        assert gone == counted == {"client_closed"} and not_refused == CALLER_CAUSES - gone, alert
    for alert in ("CallersMostlyRefused", "CallersMostlyRefusedByInstance"):
        assert _causes_in(alert) == [CALLER_CAUSES - {"client_closed"}] * 2, alert


def test_the_promtool_cases_take_the_rule_groups_in_the_files_order():
    """promtool takes a group no list names in no fixed order: a case then passes on one run and fails on the next."""
    groups = [group["name"] for group in yaml.safe_load(RULES.read_text())["groups"]]
    for path in RULE_TESTS:
        assert yaml.safe_load(path.read_text())["group_eval_order"] == groups, path.name


@pytest.mark.parametrize("status", [500, 502, 503, 504, 507, 529])
@pytest.mark.parametrize("code", [None, "upstream_error", "gateway_overloaded", "limits_unavailable",
                                  "key_registry_unavailable", "a_code_nobody_listed"])
def test_a_5xx_is_never_the_callers_doing(status, code):
    for provider_tried in (True, False):
        assert error_cause(status, code, provider_tried=provider_tried) not in CALLER_CAUSES | {"none"}


def test_a_429_is_a_failure_only_when_a_provider_caused_it():
    assert error_cause(429, None, provider_tried=True) not in CALLER_CAUSES
    assert error_cause(429, None, provider_tried=False) in CALLER_CAUSES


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
    tested = {case["alertname"] for path in RULE_TESTS for test in yaml.safe_load(path.read_text())["tests"]
              for case in test.get("alert_rule_test", [])}
    assert {rule["alert"] for rule in _alerts()} - tested == set()


def _receiver_of(labels: dict[str, str]) -> dict:
    """The receiver Alertmanager's routes give an alert with these labels (equality matchers, one level)."""
    config = yaml.safe_load(ALERTMANAGER.read_text())
    root = config["route"]
    chosen = root["receiver"]
    for route in root["routes"]:
        if all(labels.get(name) == value for matcher in route["matchers"]
               for name, _, value in _MATCHER.findall(matcher)):
            chosen = route["receiver"]
            break
    [receiver] = [one for one in config["receivers"] if one["name"] == chosen]
    return receiver


def test_each_severity_goes_to_a_receiver_of_its_own_and_the_watchdog_never_to_a_person():
    names = {rule["alert"]: _receiver_of({"alertname": rule["alert"], **rule["labels"]})["name"] for rule in _alerts()}
    assert names["Watchdog"] == "watchdog" and names["CallerRequestsFailing"] == "on-call"
    assert names["CallersGivingUp"] == names["CallersGivingUpOnInstance"] == "on-call"
    assert names["OutboxNotWritable"] == "on-call"
    assert names["LatencyP95High"] == names["CallersMostlyRefused"] == names["SomeCallersGivingUp"] == "tickets"
    assert [alert for alert, name in names.items() if name == "watchdog"] == ["Watchdog"]


def test_the_alert_that_alerts_do_not_arrive_goes_a_way_of_its_own():
    """RUN5-2: sent to on-call it would be lost with the page it is about. No other alert shares that way, or its route."""
    names = {rule["alert"]: _receiver_of({"alertname": rule["alert"], **rule["labels"]})["name"] for rule in _alerts()}
    assert [alert for alert, name in names.items() if name == "second-way"] == ["AlertsNotDelivered"]


def test_no_receiver_s_secret_is_in_the_file_and_the_examples_read_the_mounted_folder():
    text = ALERTMANAGER.read_text()
    paths = re.findall(r"/etc/alertmanager/\S+?/(\w+)\b", text)
    assert {"slack_url", "pagerduty_key", "watchdog_url"} <= set(paths)
    readme = (ALERTMANAGER.parent / "secrets" / "README.md").read_text()
    assert all(f"`{name}`" in readme for name in paths)


def test_the_dashboard_shows_the_gateways_own_spend_beside_the_tenants():
    spend = [expr for title, expr in _panel_exprs() if title.startswith("Spend per hour")]
    assert {name for expr in spend for name, _ in _named(expr)} == {"inferroute_cost_usd_total",
                                                                    "inferroute_gateway_cost_usd_total"}


def _silenced_by(source: str) -> list[tuple[set[str], list[str]]]:
    """(the alerts, the labels that must be equal) for each inhibit rule this alert is the source of."""
    alert_named = re.compile(r'alertname=~?"([^"]+)"')
    return [({name for matcher in rule["target_matchers"] for name in alert_named.fullmatch(matcher)[1].split("|")},
             rule["equal"])
            for rule in yaml.safe_load(ALERTMANAGER.read_text())["inhibit_rules"]
            if any(source in alert_named.fullmatch(matcher)[1].split("|") for matcher in rule["source_matchers"])]


def test_a_hang_of_the_whole_route_pages_once_and_silences_no_other_route():
    assert _silenced_by("CallersGivingUp") == [({"CallersGivingUpOnInstance", "SomeCallersGivingUp"}, ["route"])]
    assert _silenced_by("CallersMostlyRefused") == [({"CallersMostlyRefusedByInstance"}, ["route", "cause"])]
    named = {rule["alert"] for rule in _alerts()}
    for source in ("CallersGivingUp", "CallersMostlyRefused"):
        assert {source}.union(*(targets for targets, _ in _silenced_by(source))) <= named


def test_nearly_gone_silences_running_low_for_the_same_instance_or_disk():
    assert _silenced_by("InferRouteMemoryAlmostOut") == [({"InferRouteMemoryHigh"}, ["instance"])]
    assert _silenced_by("InferRouteLateLoop") == [({"InferRouteLoopStalls"}, ["instance"])]
    assert _silenced_by("HostDiskAlmostFull") == [({"HostDiskFilling"}, ["instance", "device"])]
    assert _silenced_by("InferRouteOpenFilesAlmostOut") == [({"InferRouteOpenFilesHigh"}, ["instance"])]


def test_a_provider_that_fails_altogether_silences_its_models_and_no_other_provider_s():
    for source in ("ProviderErrorRatioHigh", "CircuitBreakerOpen"):
        assert _silenced_by(source) == [({"ModelFailing"}, ["provider"])]
    assert {"ProviderErrorRatioHigh", "CircuitBreakerOpen", "ModelFailing"} <= {rule["alert"] for rule in _alerts()}


def test_the_cpu_ticket_and_the_sizing_text_name_the_same_number():
    """OPERATIONS.md told the operator to watch the CPU by hand (RUN-R1)."""
    [rule] = [rule for rule in _alerts() if rule["alert"] == "InferRouteCpuHigh"]
    threshold = rule["expr"].rpartition(">")[2].strip()
    assert f"more than {threshold} a second" in " ".join(OPERATIONS.read_text().split())


def test_the_outbox_s_floor_pages_before_the_instance_is_not_ready():
    [rule] = [rule for rule in _alerts() if rule["alert"] == "OutboxDiskLow"]
    assert rule["expr"] == f"{FREE_BYTES} < on (instance, job) 2 * {MIN_FREE_BYTES}"


def test_the_watchdog_beats_often_and_never_reads_as_resolved():
    [route] = [one for one in yaml.safe_load(ALERTMANAGER.read_text())["route"]["routes"]
               if one["receiver"] == "watchdog"]
    # Alertmanager looks at a group again each group_interval, and sends what it last sent longer than
    # repeat_interval ago. With the two equal, a beat a moment under a minute old was skipped, and the next
    # came after two minutes (RUN-R4-8).
    assert (route["group_interval"], route["repeat_interval"]) == ("1m", "50s")
    assert _receiver_of({"severity": "none"})["webhook_configs"][0]["send_resolved"] is False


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


def test_the_dashboard_answers_the_runbook_s_first_questions():
    """RUN-N4: which failure, of whom, under which build, and is the gateway full. They were queries to type."""
    exprs = " ".join(expr for _, expr in _panel_exprs())
    for part in ("inferroute:failed_requests:ratio_rate5m", "by (cause, provider)", "by (commit)",
                 "inferroute_provider_held_back_total", "inferroute_gateway_calls_in_flight",
                 "inferroute_gateway_overloaded_total",
                 "inferroute_time_to_first_token_seconds_bucket"):  # RUN-R4-1: exported, and shown nowhere
        assert part in exprs
    recorded = {rule["record"] for rule in _rules() if "record" in rule}
    assert set(re.findall(r"\binferroute:[\w:]+", exprs)) <= recorded
    places = [(p["gridPos"]["x"], p["gridPos"]["y"]) for p in json.loads(DASHBOARD.read_text())["panels"]]
    assert len(places) == len(set(places))


def test_the_dashboard_shows_what_the_process_runs_on():
    """CPU, memory and disk were watched by no rule and shown on no panel (RUN-R1, RUN-R5)."""
    exprs = " ".join(expr for _, expr in _panel_exprs())
    for metric in ("process_cpu_seconds_total", "inferroute_event_loop_delay_seconds_sum",
                   "process_resident_memory_bytes", "inferroute_memory_limit_bytes",
                   "inferroute_usage_outbox_free_bytes", "node_filesystem_avail_bytes",
                   "node_memory_MemAvailable_bytes",
                   "process_open_fds", "inferroute_usage_outbox_writable", "inferroute_log_lines_lost_total",
                   "inferroute_provider_attempt_duration_seconds_bucket"):  # RUN6-1, RUN6-2, RUN6-4, RUN5-3
        assert metric in exprs


def test_a_slow_plain_call_is_sent_to_the_rule_that_sees_it():
    """LatencyP95High sent the reader to FirstTokenSlow for exactly what that one does not see (RUN5-3)."""
    text = " ".join(OPERATIONS.read_text().split())
    latency = text[text.index("### LatencyP95High"):text.index("### InferRouteCpuHigh")]
    assert "[FirstTokenSlow](#firsttokenslow) is for its streams, [ProviderCallsSlow](#providercallsslow) for its plain calls" in latency
    first_token = text[text.index("### FirstTokenSlow"):text.index("### ProviderCallsSlow")]
    assert "What it does not see: plain calls (no first token to time: [ProviderCallsSlow](#providercallsslow))" in first_token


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


@pytest.mark.parametrize("command", [["check", "rules", RULES], *(["test", "rules", path] for path in RULE_TESTS)],
                         ids=lambda command: command[-1].name)
def test_promtool_finds_the_rules_valid_and_every_unit_test_passes(command):
    result = subprocess.run([_promtool(), *map(str, command)], capture_output=True, text=True, timeout=120)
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
