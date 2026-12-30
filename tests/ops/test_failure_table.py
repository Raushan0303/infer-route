"""OPERATIONS.md's "Failure modes" table, tied to what proves each row (RUN-P4).

The table said for a release that quotas fail open while the ledger Redis is down, when every tenant was
refused, and nobody noticed: it was prose. Here each row names its proof, a test (most of them in
tests/chaos, on the assembled app) or an alert's promtool case. A row nobody proves, a proof that is
gone, an outage README has and the runbook lacks, an error code no proof expects, and a default the
gateway no longer has all fail.

SAYS holds the words of each row that an operator acts on, and ELSEWHERE those of the four other places
that were wrong with the table: who is refused, what is billed, what is lost. To change one, change the
gateway, its proof and this file together. A wrong sentence of a new kind added beside a right one is
still a reviewer's to see: this reads words, not meaning.
"""
import ast
import re
from pathlib import Path

import pytest
import yaml

from app.core.config import Settings
from tests.observability.test_alert_rules import exported

REPO = Path(__file__).resolve().parents[2]
RUNBOOK = (REPO / "OPERATIONS.md").read_text()
OUTAGES, ERRORS = "tests/chaos/test_outage_table.py", "tests/chaos/test_error_table.py"

# The start of each row's first cell -> what proves it: "file::test", or "alert:Name" for a promtool case.
PROOFS: dict[str, tuple[str, ...]] = {
    "Postgres down": (
        f"{OUTAGES}::test_postgres_down", f"{OUTAGES}::test_postgres_slow",
        f"{OUTAGES}::test_with_the_postgres_key_store_down_a_cached_key_is_served_and_an_uncached_one_is_refused",
        "tests/gateway/test_health_ready.py::test_ready_is_503_while_a_dependency_is_down_and_live_stays_200"),
    "The ledger Redis down, or hung": (
        f"{OUTAGES}::test_redis_down", f"{OUTAGES}::test_redis_hung", f"{OUTAGES}::test_redis_flushed",
        f"{OUTAGES}::test_a_request_on_a_hung_redis_waits_one_timeout_per_redis_step",
        "tests/ratelimit/test_outage_modes.py::test_a_token_quota_refuses_while_redis_is_away_by_default",
        "tests/budget/test_ledger_redis_check.py::"
        "test_the_gateway_in_keys_mode_will_not_start_on_a_ledger_redis_it_cannot_check"),
    "The cache Redis down": (
        "tests/cache/test_exact_cache.py::test_exact_cache_redis_error_returns_none",
        f"{OUTAGES}::test_redis_hung_with_the_caches_on_it_as_the_gateway_wires_them"),
    "The key store down": (f"{ERRORS}::test_503_nothing_could_be_tried",),
    "One provider down": ("tests/resilience/test_failover.py::test_failover_skips_open_breaker",
                          "tests/gateway/test_streaming.py::test_failover_happens_before_the_first_byte",
                          "tests/gateway/test_provider_share.py::"
                          "test_the_tenants_of_a_healthy_provider_are_served_while_another_provider_hangs"),
    "Every provider for a model down": (
        f"{OUTAGES}::test_a_provider_erroring_and_recovering", f"{OUTAGES}::test_a_provider_timing_out",
        f"{OUTAGES}::test_a_provider_cutting_a_stream_off"),
    "The outbox disk full": (
        "tests/gateway/test_usage_log.py::"
        "test_a_row_the_outbox_cannot_keep_while_postgres_is_away_counts_as_dropped",
        "alert:OutboxDiskLow", "alert:OutboxNotWritable", "alert:UsageRowsDropped",
        "tests/gateway/test_outbox_not_writable.py::"
        "test_keys_mode_refuses_a_folder_it_may_not_write_and_says_who_it_is",
        "tests/gateway/test_health_ready.py::"
        "test_rows_that_postgres_does_not_take_and_the_disk_has_no_room_for_are_not_ready"),
    "The host's disk filling": (
        "tests/gateway/test_health_ready.py::"
        "test_rows_that_postgres_does_not_take_and_the_disk_has_no_room_for_are_not_ready",
        "alert:HostDiskFilling", "alert:HostDiskAlmostFull", "alert:OutboxDiskLow"),
    "The gateway out of CPU": (
        "tests/core/test_late_loop.py::"
        "test_the_operator_s_metric_says_how_late_the_loop_is_and_nothing_of_an_idle_one",
        "alert:InferRouteCpuHigh", "alert:InferRouteLateLoop"),
    "The gateway out of memory": ("alert:InferRouteMemoryHigh", "alert:InferRouteMemoryAlmostOut",
                                  "alert:InferRouteRestarting"),
    "The gateway out of open files": (
        "tests/gateway/test_no_file_left.py::test_a_call_that_comes_when_no_file_is_left_is_told_so_and_costs_nothing",
        "tests/gateway/test_no_file_left.py::test_no_other_provider_is_tried_and_no_breaker_hears_of_it",
        "tests/gateway/test_no_file_left.py::test_no_tool_server_is_blamed_for_a_connection_there_was_no_file_for",
        "tests/gateway/test_no_file_left.py::test_a_process_with_every_file_open_keeps_its_rows",
        "alert:InferRouteOpenFilesHigh", "alert:InferRouteOpenFilesAlmostOut"),
    "Nobody reads the gateway's log": (
        "tests/observability/test_log_writer.py::test_a_gateway_whose_log_nobody_reads_serves_on_and_stops_in_time",
        "tests/test_stop_of_a_process.py::test_a_stop_whose_log_nobody_reads_gives_each_call_its_reply_and_ends",
        "tests/observability/test_log_writer.py::"
        "test_a_reader_that_stopped_holds_up_nobody_and_the_newest_lines_wait_for_it",
        "alert:LogLinesLost"),
    "One tenant's store full": (
        "tests/gateway/test_storage_limit_postgres.py::"
        "test_a_full_tenant_is_refused_before_its_embeddings_are_paid_for_and_makes_room_itself",
        "tests/gateway/test_storage_limit_postgres.py::"
        "test_a_tenant_that_replaces_its_documents_without_end_is_told_when_to_go_on",
        "tests/gateway/test_storage_limit_postgres.py::"
        "test_feedback_stops_at_its_limit_and_is_not_kept_in_memory_past_it"),
    "Postgres refusing rows": (
        "tests/gateway/test_usage_log.py::test_a_row_postgres_rejects_is_dropped_loudly_not_kept_to_fail_again",),
    "An instance killed with SIGKILL": (
        "tests/gateway/test_attempt_journal.py::test_a_process_killed_during_a_call_leaves_a_row_for_it",),
    "The gateway full": (f"{ERRORS}::test_503_the_gateway_is_full",),
    "A bug in the gateway": (f"{ERRORS}::test_500_a_component_the_gateway_depends_on_failed",),
    "Prometheus cannot scrape": ("alert:InferRouteDown", "alert:InferRouteAbsent"),
    "Prometheus, Alertmanager or their host down": ("alert:Watchdog",),
    "An alert receiver broken": ("alert:AlertsNotDelivered",),
    "The nightly backup not running": (
        "alert:BackupStale",
        "tests/ops/test_backups.py::"
        "test_a_good_backup_records_its_time_and_size_and_a_failed_one_leaves_them_as_they_were"),
    "The nightly reconcile not running": ("alert:BudgetReconcileStale",),
    "A model with no known price": (f"{ERRORS}::test_400_a_capped_tenant_names_a_model_with_no_price",),
    "Spend far above normal": ("alert:SpendPerHourHigh",),
}

# The start of each row's first cell -> words its "what callers see" and "what shows it" must keep.
SAYS: dict[str, tuple[str, ...]] = {
    "Postgres down": ("503 `key_registry_unavailable`", "outbox", "`/v1/usage`"),
    "The ledger Redis down, or hung": (
        "Every tenant's model calls: 503 `limits_unavailable`",
        "A tenant with a USD cap is refused whatever its plan says", "Rate limits go on, counted in each process"),
    "The cache Redis down": ("Nothing but latency", "every lookup misses"),
    "The key store down": ("503 `key_registry_unavailable`",),
    "One provider down": ("Failover to the next provider", "at most three quarters of the places the other backends' calls leave"),
    "Every provider for a model down": ("502 or 503 with Retry-After",),
    "The outbox disk full": ("Calls still served", "usage rows are lost while Postgres is also away",
                             "until the instance is unready", "where nothing reads readiness, for as long as it lasts",
                             "In keys mode a volume it cannot write stops the start", "OutboxNotWritable"),
    "The host's disk filling": ("Nothing until it is full", "calls go on and are not billed"),
    "The gateway out of CPU": ("Every call on the instance waits", "InferRouteLateLoop"),
    "The gateway out of memory": ("The kernel kills it", "calls in flight are cut off"),
    "The gateway out of open files": ("503 `gateway_overloaded`", "nothing was sent, and they may be sent again",
                                      "closed without an answer", "No breaker opens for it, a provider's or a tool server's",
                                      "no usage row is lost"),
    "Nobody reads the gateway's log": ("calls, health checks and scrapes go on, and a stop ends as usual", "8 MiB",
                                       "the oldest are dropped"),
    "One tenant's store full": ("403 `storage_full`", "nobody else notices", "`inferroute_storage_refused_total"),
    "Postgres refusing rows": ("UsageRowsDropped", "LOST"),
    "An instance killed with SIGKILL": (
        "Requests in flight on it are cut off", "`inferroute_usage_attempts_interrupted_total`",
        "each call a provider had is billed at its bound", "`attempt:interrupted`", "`unconfirmed`"),
    "The gateway full": ("503 `gateway_overloaded` with Retry-After",),
    "A bug in the gateway": ("500 `internal_error`",),
    "Prometheus cannot scrape": ("InferRouteDown", "InferRouteAbsent"),
    "Prometheus, Alertmanager or their host down": ("dead man's switch",),
    "An alert receiver broken": ("by the second way", "the watchdog's beats go on"),
    "The nightly backup not running": ("BackupStale",),
    "The nightly reconcile not running": ("ledger drift goes unnoticed",),
    "A model with no known price": ("`cost_usd` null", "a capped tenant is refused it (400 `model_price_unknown`)"),
    "Spend far above normal": ("caps hold where set",),
}
# The same facts where the runbook says them again: how the place starts -> (how it ends, the words it must keep).
ELSEWHERE: dict[str, tuple[str, tuple[str, ...]]] = {
    "| `redis` |": ("\n", ("every tenant's model calls get 503 `limits_unavailable`",)),
    "### LedgerRedisBreakerOpen": ("\n### ", ("every tenant's model calls now get 503 `limits_unavailable`",)),
    "**Stop grace period.**": ("\n\n", ("get no answer, and each call a provider already had is billed at its bound",)),
    # RUN6-5: the older image refused to start in the middle of an outage.
    "**Rollback**": ("\n2. ", ("First take the settings that you added for the release out of the environment",
                              "`INFERROUTE_UNKNOWN_SETTINGS=warn`", "does not start")),
    "What readiness cannot tell you": ("\n\n", ("every tenant has a token quota, and the quota refuses while Redis is away",
                                             "`INFERROUTE_QUOTA_ON_STORE_OUTAGE=local`",
                                             "A tenant with a USD cap is refused either way")),
}
# What the runbook used to say, in any place: false while a quota refuses (closed) and attempts are journalled.
FALSE = {
    "an outage of the ledger Redis refuses only capped tenants":
        r"\bonly\b[^.|]{0,40}\bcapped tenants|\bcapped tenants only|\bcapped tenants get 503",
    "uncapped tenants are served through it":
        r"\buncapped tenants?\b[^.|]{0,40}\b(?:served|go on|carry on|unaffected)|\bserving uncapped tenants",
    "a killed instance loses the usage of its calls":
        r"\b(?:lose|loses|losing|lost)\b[^.|]{0,20}\busage rows?\b|\busage rows? (?:is|are|go) missing",
}


def _plain(text: str) -> str:
    return " ".join(text.split())  # wrapped lines are one sentence


def _rows() -> dict[str, tuple[str, str]]:
    """Each row of the table: its first cell -> (what callers see, what shows it)."""
    section = RUNBOOK[RUNBOOK.index("## Failure modes"):]
    lines = [line for line in section.split("\n## ", 1)[0].splitlines() if line.startswith("|")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    return {row[0]: (row[1], row[2]) for row in cells}


ROWS = _rows()


def _proof_of(row: str) -> tuple[str, ...]:
    [key] = [key for key in PROOFS if row.startswith(key)]
    return PROOFS[key]


def _tests_in(path: str) -> dict[str, str]:
    """Each test function of the file -> its source, decorators included (they name the cases)."""
    text = (REPO / path).read_text()
    lines = text.splitlines()
    return {node.name: "\n".join(lines[min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1:node.end_lineno])
            for node in ast.parse(text).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _fired_in_promtool_cases() -> set[str]:
    cases = [case for path in (REPO / "ops/prometheus").glob("*.test.yml")
             for case in yaml.safe_load(path.read_text())["tests"]]
    return {check["alertname"] for case in cases for check in case.get("alert_rule_test", []) if check.get("exp_alerts")}


def test_every_row_has_its_proof_and_every_proof_its_row():
    for row in ROWS:
        assert len([key for key in PROOFS if row.startswith(key)]) == 1, f"nothing here proves the row {row!r}"
    for key in PROOFS:
        assert any(row.startswith(key) for row in ROWS), f"the table has no row {key!r}"


@pytest.mark.parametrize("key", PROOFS)
def test_each_proof_is_there(key):
    for proof in PROOFS[key]:
        kind, _, name = proof.partition(":")
        if kind == "alert":
            assert name in _fired_in_promtool_cases(), f"no promtool case sees {name} fire"
        else:
            path, _, name = proof.partition("::")
            assert name in _tests_in(path), proof


def test_every_outage_in_readme_is_in_the_runbook():
    """tests/chaos holds README's outage table to its own tests; each of those outages has a row here."""
    named = {proof.partition("::")[2] for proofs in PROOFS.values() for proof in proofs if proof.startswith(OUTAGES)}
    proven = {}
    for name, source in _tests_in(OUTAGES).items():
        for outage in re.findall(r'^@proves\("([^"]+)"\)', source, re.M):
            proven.setdefault(outage, set()).add(name)
    assert len(proven) >= 8
    for outage, tests in proven.items():
        assert tests & named, f"README's outage {outage!r} has no row in OPERATIONS.md's failure table"


@pytest.mark.parametrize("row", ROWS)
def test_each_error_code_a_row_promises_is_one_its_proof_expects(row):
    seen, _ = ROWS[row]
    promised = re.findall(r"\b[45]\d\d `(\w+)`", seen)
    sources = "\n".join(_tests_in(proof.partition("::")[0])[proof.partition("::")[2]]
                        for proof in _proof_of(row) if not proof.startswith("alert:"))
    if any(proof.startswith(OUTAGES) for proof in _proof_of(row)):
        sources += (REPO / OUTAGES).read_text()  # its tests share the helpers that check the answers
    for code in promised:
        assert code in sources, f"{row!r} promises {code}, which its proof never mentions"


@pytest.mark.parametrize("row", ROWS)
def test_each_alert_a_row_names_fires_in_a_promtool_case(row):
    _, shown_by = ROWS[row]
    alerts = set(re.findall(r"- alert: (\w+)", (REPO / "ops/prometheus/alerts.yml").read_text()))
    named = set(re.findall(r"\[(\w+)\]\(#", shown_by)) | (alerts & set(re.findall(r"\w+", shown_by)))
    for name in named:
        assert name in alerts and name in _fired_in_promtool_cases(), f"{row!r}: {name}"


def test_the_runbook_states_the_defaults_the_gateway_has():
    """The outage's answer is a setting. The runbook's words were true of an earlier default."""
    stated = re.findall(r"`INFERROUTE_(\w+_ON_STORE_OUTAGE)=(\w+)`, the default", RUNBOOK)
    assert "QUOTA_ON_STORE_OUTAGE" in dict(stated)
    for name, value in stated:
        assert Settings.model_fields[name.lower()].default == value, name
    assert Settings.model_fields["rate_limit_on_store_outage"].default == "local"
    assert "Rate limits go on, counted in each process" in RUNBOOK


def test_nothing_says_a_limit_fails_open():
    """No limit does: each is counted in the process or refuses. LimitChecksFailingOpen says so too."""
    section = RUNBOOK.index("### LimitChecksFailingOpen")
    elsewhere = RUNBOOK[:section] + RUNBOOK[RUNBOOK.index("\n### ", section + 4):]
    assert not re.findall(r"(?:quota|limit)s?[^.|]{0,60}\bfails? open", elsewhere)


@pytest.mark.parametrize("key", PROOFS)
def test_each_row_still_says_what_its_proof_shows(key):
    [(seen, shown_by)] = [cells for row, cells in ROWS.items() if row.startswith(key)]
    for words in SAYS[key]:
        assert words in f"{seen} | {shown_by}", f"the row {key!r} no longer says {words!r}"


@pytest.mark.parametrize("start", ELSEWHERE)
def test_the_places_that_repeat_a_row_agree_with_it(start):
    end, said = ELSEWHERE[start]
    assert RUNBOOK.count(start) == 1
    place = RUNBOOK[RUNBOOK.index(start):]
    place = _plain(place[:place.index(end, len(start))])
    for words in said:
        assert words in place, f"{start!r} no longer says {words!r}"


def test_what_is_said_of_a_killed_instance_is_what_the_journal_does():
    source = _tests_in("tests/gateway/test_attempt_journal.py")[
        "test_a_process_killed_during_a_call_leaves_a_row_for_it"]
    assert '"attempt:interrupted", "unconfirmed"' in source and "billed at the attempt's bound" in source


@pytest.mark.parametrize("claim", FALSE)
def test_nothing_says_again_what_was_wrong(claim):
    assert Settings.model_fields["quota_on_store_outage"].default == "closed"
    found = re.search(FALSE[claim], _plain(RUNBOOK))
    assert found is None, f"{found.group()!r}: the runbook says that {claim}"


def test_no_advice_drops_the_redis_check_without_the_setting_that_makes_it_work():
    """Without it every tenant with a quota is refused, ready or not."""
    sentences = [one for one in re.split(r"(?<=[.:]) ", _plain(RUNBOOK)) if re.search(r"[Dd]rop\w* the `redis` check", one)]
    assert sentences
    for sentence in sentences:
        assert "serve nobody" in sentence or "INFERROUTE_QUOTA_ON_STORE_OUTAGE=local" in sentence, sentence


def test_every_metric_the_runbook_names_is_exported():
    named = set(re.findall(r"`(inferroute_[a-z_]+)", RUNBOOK))
    assert len(named) > 15
    assert {name for name in named if not {name, f"{name}_bucket"} & set(exported())} == set()
