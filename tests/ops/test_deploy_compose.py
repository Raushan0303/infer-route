"""ops/deploy/compose.yml, the deployment the smoke test starts: held to what OPERATIONS.md asks of one.

ops/smoke_image.sh proves the gateway half of it runs, and ops/smoke_deploy.py the rest. These are the
mistakes a run would not show: a port open to the network, a grace period shorter than the drain, a
ledger that may evict, a password with a default, an image that moves under a restart.
"""
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from app.budget.startup import REQUIRED
from app.core.config import Settings, unknown_setting_names
from app.core.open_files import WANTED, files_needed
from app.serve import ENDING_S

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "ops" / "deploy" / "compose.yml"
SERVICES = yaml.safe_load(DEPLOY.read_text())["services"]
SMOKE_SERVICES = yaml.safe_load((REPO / "ops" / "smoke" / "compose.yml").read_text())["services"]
_VARIABLE = re.compile(r"(?<!\$)\$\{(\w+)([^}]*)\}")


def _variables() -> dict[str, set[str]]:
    """Each ${NAME...} the file reads, with what follows the name (":?message", a default, or nothing)."""
    settings = "\n".join(line for line in DEPLOY.read_text().splitlines() if not line.lstrip().startswith("#"))
    found: dict[str, set[str]] = {}
    for name, rest in _VARIABLE.findall(settings):
        found.setdefault(name, set()).add(rest)
    return found


@pytest.mark.parametrize("name", sorted(SERVICES))
def test_every_service_is_on_loopback_or_not_published_and_comes_back_after_a_reboot(name):
    service = SERVICES[name]
    for port in service.get("ports", []):
        assert port.startswith("127.0.0.1:"), f"{name} publishes {port} beyond this host"
    assert service["restart"] == "unless-stopped"
    assert service["logging"]["options"]["max-size"], "a log with no bound fills the host's disk, the outbox's too"


def test_no_image_moves_under_a_restart():
    for name, service in SERVICES.items():
        assert ":" in service["image"] and not service["image"].endswith(":latest"), f"{name}: {service['image']}"


def test_every_password_and_the_image_must_be_given():
    optional = {"GATEWAY_PORT", "BACKUP_HOUR_UTC"}
    for name, forms in _variables().items():
        for rest in forms:
            assert name in optional or rest.startswith(":?"), f"${{{name}{rest}}} starts with it unset"


def test_the_header_names_every_variable_and_none_the_gateway_would_refuse():
    header = DEPLOY.read_text().partition("\nname:")[0]
    for name in _variables():
        assert name in header, f"the header does not say what {name} is"
        assert not name.startswith("INFERROUTE_"), "it would reach the gateway's environment, and stop its start"


@pytest.mark.parametrize("services", [SERVICES, SMOKE_SERVICES], ids=["deploy", "smoke"])
def test_every_gateway_setting_it_gives_exists(services):
    given = services["gateway"]["environment"]
    assert given and unknown_setting_names(given) == []


def test_the_gateway_has_time_to_drain_and_its_outbox_outlives_it():
    gateway = SERVICES["gateway"]
    defaults = {name: field.default for name, field in Settings.model_fields.items()}
    grace = int(gateway["stop_grace_period"].removesuffix("s"))
    assert grace > (defaults["shutdown_drain_s"] + defaults["graceful_shutdown_timeout_s"]
                    + ENDING_S + defaults["finishing_streams_grace_s"] + 2 * defaults["shutdown_step_timeout_s"])
    dockerfile = (REPO / "Dockerfile").read_text()
    [outbox] = re.findall(r"INFERROUTE_USAGE_OUTBOX_PATH=(\S+)", dockerfile)
    assert gateway["volumes"] == [f"outbox:{Path(outbox).parent}"]
    assert gateway["read_only"] is True and gateway["cap_drop"] == ["ALL"]


def test_the_gateway_may_open_the_files_its_calls_need():
    """Nothing set the limit, and 512 calls need more than the 1,024 a host may give a container (RUN6-3)."""
    limits = SERVICES["gateway"]["ulimits"]["nofile"]
    assert limits["hard"] == limits["soft"] == WANTED > files_needed(Settings.model_construct())
    runbook = " ".join((REPO / "OPERATIONS.md").read_text().split())
    assert f"With the default settings a process needs up to {files_needed(Settings.model_construct()):,}:" in runbook
    assert f"--ulimit nofile={WANTED}" in runbook and f"LimitNOFILE={WANTED}" in runbook


def test_the_probes_give_a_slow_start_its_time():
    """A start took up to 81 s on an overloaded machine, and the liveness probe alone kills a process after 30 (RUN-N8)."""
    runbook = (REPO / "OPERATIONS.md").read_text()
    probes = yaml.safe_load(runbook[runbook.index("```yaml\nstartupProbe:") + len("```yaml\n"):].partition("```")[0])
    assert set(probes) == {"startupProbe", "livenessProbe", "readinessProbe"}
    start = probes["startupProbe"]
    assert start["httpGet"] == probes["livenessProbe"]["httpGet"] and start["periodSeconds"] * start["failureThreshold"] > 2 * 81


def test_docker_may_not_throw_the_gateways_lines_away_uncounted():
    """The gateway bears a driver that hangs and counts what it cannot keep; `non-blocking` drops in silence (RUN6-4)."""
    assert "mode" not in SERVICES["gateway"]["logging"]["options"]


def test_the_gateways_log_lasts_hours_at_its_most():
    """It was gone after half an hour, and the runbook sends people to it for a lost usage row (RUN-R4-6)."""
    options = SERVICES["gateway"]["logging"]["options"]
    kept = int(options["max-size"].removesuffix("m")) * 1_000_000 * int(options["max-file"])
    assert kept / (200 * 700) > 3.5 * 3600  # 200 calls a second (OPERATIONS.md, Sizing), some 700 bytes each


def test_the_ledger_redis_is_one_the_gateway_agrees_to_start_on():
    command = SERVICES["ledger"]["command"][-1]
    for setting, value in REQUIRED.items():
        assert f"--{setting} {value}" in command
    assert SERVICES["gateway"]["environment"]["INFERROUTE_LEDGER_REDIS_URL"].endswith("@ledger:6379/0")
    assert "allkeys-lru" in SERVICES["cache"]["command"][-1]


def _config(path: str) -> dict:
    return yaml.safe_load((REPO / path).read_text())


def test_prometheus_scrapes_the_services_by_the_names_and_the_job_the_rules_use():
    jobs = {job["job_name"]: job for job in _config("ops/deploy/prometheus.yml")["scrape_configs"]}
    rules = (REPO / "ops/prometheus/alerts.yml").read_text()
    assert set(re.findall(r'job="([^"]+)"', rules)) <= set(jobs)
    for job in jobs.values():
        for target in job["static_configs"][0]["targets"]:
            assert target.partition(":")[0] in SERVICES
    token = jobs["inferroute"]["authorization"]["credentials_file"]
    mounts = SERVICES["prometheus"]["volumes"]
    assert any(token in mount for mount in mounts)
    assert "../prometheus/alerts.yml:/etc/prometheus/rules/inferroute.yml:ro" in mounts


@pytest.mark.parametrize("compose, prometheus", [("ops/deploy/compose.yml", "ops/deploy/prometheus.yml"),
                                                 ("docker-compose.yml", "prometheus.yml")])
def test_alertmanager_is_scraped_and_has_a_folder_for_its_receivers_secrets(compose, prometheus):
    """RUN-P5b: the file told the owner to keep them under a path nothing was mounted at, and each page then failed."""
    alertmanager = _config(compose)["services"]["alertmanager"]
    [folder] = [mount.split(":")[0] for mount in alertmanager["volumes"] if mount.endswith(":/etc/alertmanager/secrets:ro")]
    folder = ((REPO / compose).parent / folder).resolve()
    assert folder == REPO / "ops/alertmanager/secrets"
    assert (folder / "README.md").is_file(), "in git, so the folder is there before the owner puts anything in it"
    asked = subprocess.run(["git", "check-ignore", "--no-index", "--verbose", "--non-matching", folder / "slack_url",
                            folder / "README.md"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
    assert "ops/alertmanager/secrets/*" in asked[0] and "!ops/alertmanager/secrets/README.md" in asked[1]
    # RUN5-2: nobody read its count of what it could not deliver.
    [job] = [job for job in _config(prometheus)["scrape_configs"] if job["job_name"] == "inferroute-alertmanager"]
    [target] = _config(prometheus)["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    assert job["static_configs"][0]["targets"] == [target]


def test_the_backup_runs_every_night_and_its_metric_reaches_prometheus():
    backup, exporter = SERVICES["backup"], SERVICES["backup-metrics"]
    assert backup["image"] == SERVICES["postgres"]["image"], "pg_dump must be at least the server's version"
    environment = backup["environment"]
    assert ":" not in environment["BACKUP_DSN"].split("@")[0].removeprefix("postgresql://"), "no password in the DSN"
    metrics_folder = str(Path(environment["BACKUP_METRICS_FILE"]).parent)
    assert f"backup_metrics:{metrics_folder}" in backup["volumes"]
    assert f"backup_metrics:{metrics_folder}:ro" in exporter["volumes"]
    assert f"--collector.textfile.directory={metrics_folder}" in exporter["command"]
    assert environment["BACKUP_METRICS_FILE"].endswith(".prom"), "the textfile collector reads no other name"


def test_the_rules_about_the_host_have_a_collector_that_answers_them():
    """The exporter ran with its default collectors off: a disk or memory rule would have read nothing (RUN-R5)."""
    command = SERVICES["backup-metrics"]["command"]
    asked = set(re.findall(r"\bnode_([a-z]+)_\w+", (REPO / "ops/prometheus/alerts.yml").read_text()))
    assert asked == {"filesystem", "memory"}
    assert {"--collector.filesystem", "--collector.meminfo"} <= set(command)
    [excluded] = [flag.partition("=")[2].replace("$$", "$") for flag in command if "mount-points-exclude" in flag]
    [mounted] = [volume.split(":")[1] for volume in SERVICES["backup-metrics"]["volumes"]]
    assert not re.search(excluded, mounted), "the one mount that lies on the host's disk"
    assert re.search(excluded, "/etc/hosts")  # Docker's own mounts: the same disk again, once for each


def test_the_most_the_gateway_can_take_stays_under_the_memory_ticket_and_the_ticket_under_its_limit():
    """OPERATIONS.md, Sizing: at 1 GiB the sum was the limit, so a full instance would have been killed unannounced."""
    mib = 2**20
    itself, small_bodies, rag_documents, one_call_written = 200 * mib, 128 * mib, 128 * mib, 250 * mib
    most = itself + Settings.model_fields["max_body_bytes_in_flight"].default + small_bodies + rag_documents + one_call_written
    [share] = re.findall(r"inferroute_memory_limit_bytes > (0\.\d+)\n(?:.*\n){1,3}.*severity: ticket",
                         (REPO / "ops/prometheus/alerts.yml").read_text())
    limit = SERVICES["gateway"]["mem_limit"]
    assert limit.endswith("m") and most < float(share) * int(limit[:-1]) * mib


def test_the_dashboard_the_runbook_starts_from_is_there():
    """OPERATIONS.md sent people to a dashboard only the development compose file had (RUN-R6)."""
    grafana = SERVICES["grafana"]
    targets = {mount.split(":")[0]: mount.split(":")[1] for mount in grafana["volumes"]}
    provider = _config("ops/grafana/provisioning/dashboards/inferroute.yml")["providers"][0]
    assert targets["../grafana/dashboards"] == provider["options"]["path"]
    assert targets["../grafana/provisioning"] == "/etc/grafana/provisioning"
    [source] = _config("ops/grafana/provisioning/datasources/prometheus.yml")["datasources"]
    assert source["url"] == "http://prometheus:9090" and "prometheus" in SERVICES


def test_grafana_fetches_nothing_when_it_starts():
    """The image installs a plugin from grafana.com at each start unless it is told not to (RUN-R4-5)."""
    environment = SERVICES["grafana"]["environment"]
    assert environment["GF_PLUGINS_PREINSTALL_DISABLED"] == "true"
    assert {name: value for name, value in environment.items() if name.startswith("GF_ANALYTICS_")} == {
        "GF_ANALYTICS_REPORTING_ENABLED": "false", "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false"}


def test_every_file_it_mounts_from_the_repo_is_there():
    mounts = [mount for service in SERVICES.values() for mount in service.get("volumes", []) if mount.startswith(".")]
    assert mounts
    for mount in mounts:
        assert (DEPLOY.parent / mount.partition(":")[0]).exists(), mount
    assert (REPO / "ops/backup/nightly.sh").stat().st_mode & 0o111, "the backup service runs it as its entrypoint"
