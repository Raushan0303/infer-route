#!/usr/bin/env python3
"""Starts all of ops/deploy/compose.yml and proves its monitoring half works: `make smoke-deploy`, and CI each night.

    python3 ops/smoke_deploy.py     needs docker (compose v2.24.4 or later) and Python 3.11; costs nothing

ops/smoke_image.sh proves the gateway half. This one asks what only a run can say of the rest:

1. Prometheus reads its targets, Alertmanager too (its user can read the token file), and every rule of ops/prometheus/alerts.yml
   is loaded and evaluates; the disk and memory of the host are there, and nothing fires but the watchdog.
2. The first backup, made at the start, holds the tables. Its time reaches Prometheus and moves with the next
   backup, and that dump holds every row of usage_log.
3. After a few calls through a fake provider, each panel of the dashboard has data when asked through Grafana.
4. With the gateway stopped, InferRouteDown reaches the on-call receiver through Alertmanager, and its end does
   once the gateway is back; the watchdog's beat never stops for as long as a dead man's switch waits.

The receiver is a container of this run's own at the address ops/alertmanager/alertmanager.yml has as a placeholder,
so that file runs unchanged, with its real waits: the whole takes about 12 minutes. It does not prove that a phone
rings: that is the owner's receiver.

It removes the containers, volumes and network of its own project whatever happens, and touches no other.
SMOKE_IMAGE names the image it builds (inferroute:smoke); SMOKE_SKIP_BUILD=1 tests one that is already there.
"""
import base64
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RULES = REPO / "ops" / "prometheus" / "alerts.yml"
PROMETHEUS = REPO / "ops" / "deploy" / "prometheus.yml"
DASHBOARD = REPO / "ops" / "grafana" / "dashboards" / "inferroute.json"
FILES = ("ops/deploy/compose.yml", "ops/smoke/compose.yml", "ops/smoke/monitoring.compose.yml")
MODEL = "llama-3.3-70b-versatile"
# The dead man's switch is to alarm after about 5 minutes without a beat (ops/alertmanager/alertmanager.yml).
LONGEST_WITHOUT_A_BEAT_S = 150

# (panel id, which of its queries): why it has nothing to show after this run's calls.
MAY_BE_EMPTY = {
    (13, 1): "the gateway itself paid for no call (no classifier, embedding or judge ran)",
    (15, 0): "every call was at a known price",
    (20, 0): "the nightly reconcile has not run yet",
    (26, 0): "the gateway was never full",
    (31, 1): "a provider's normal needs 100 streams, an hour old or older",
}


class Failed(Exception):
    pass


def say(text: str) -> None:
    print(f"== {text}", flush=True)


def fetch(url: str, body: dict | None = None, **headers: str) -> str:
    request = urllib.request.Request(url, headers={"content-type": "application/json", **headers},
                                     data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(request, timeout=60) as reply:
        return reply.read().decode()


def until(within_s: float, what: str, ask: Callable[[], object]) -> object:
    """What `ask` returns, once that is true; it is asked again each second. A refused connection is a no."""
    deadline = time.monotonic() + within_s
    while True:
        last: object = None
        try:
            if last := ask():
                return last
        except (OSError, ValueError) as error:  # URLError is an OSError; ValueError: half an answer
            last = error
        if time.monotonic() > deadline:
            raise Failed(f"{what}: not within {within_s:.0f} s (last: {last!r})")
        time.sleep(1)


def job_names(text: str) -> set[str]:
    return set(re.findall(r"^ *- job_name: (\S+)$", text, re.M))


def rule_names(text: str) -> list[str]:
    return sorted(re.findall(r"^ *- (?:alert|record): (\S+)$", text, re.M))


def empty_queries(dashboard: dict, has_data: Callable[[str], bool]) -> dict[tuple[int, int], str]:
    """The queries with no data that MAY_BE_EMPTY does not excuse, by the panel's id and the query's place in it."""
    return {(panel["id"], place): f"{panel['title']}: {target['expr']}"
            for panel in dashboard["panels"] for place, target in enumerate(panel.get("targets", []))
            if (panel["id"], place) not in MAY_BE_EMPTY and not has_data(target["expr"])}


def longest_gap(times: list[float], until_time: float) -> float:
    return max(later - earlier for earlier, later in zip(times, [*times[1:], until_time], strict=True))


class Deployment:
    def __init__(self, image: str, work: Path) -> None:
        self.project, self.work = f"inferroute-smoke-deploy-{os.getpid()}", work
        self.admin_token, metrics_token, self.grafana_password = (secrets.token_hex(32) for _ in range(3))
        (work / "gateway").write_text(f"INFERROUTE_ADMIN_TOKEN={self.admin_token}\n"
                                      f"INFERROUTE_TENANT_ID_SECRET={secrets.token_hex(32)}\n"
                                      f"INFERROUTE_METRICS_TOKEN={metrics_token}\n")
        # Prometheus's user is neither this one nor root. The folder is closed to others (mkdtemp makes it 0700).
        (work / "metrics_token").write_text(metrics_token)
        (work / "metrics_token").chmod(0o644)
        (work / "deploy").write_text("\n".join([
            f"GATEWAY_IMAGE={image}", f"GATEWAY_ENV_FILE={work}/gateway", "GATEWAY_PORT=",
            f"POSTGRES_PASSWORD={secrets.token_hex(32)}", f"REDIS_PASSWORD={secrets.token_hex(32)}",
            f"METRICS_TOKEN_FILE={work}/metrics_token", f"GRAFANA_ADMIN_PASSWORD={self.grafana_password}",
            f"SMOKE_DIR={REPO}/ops/smoke", ""]))

    def compose(self, *arguments: str, check: bool = True, quiet: bool = True) -> str:
        files = [part for file in FILES for part in ("-f", str(REPO / file))]
        result = subprocess.run(["docker", "compose", "--project-name", self.project, "--env-file",
                                 str(self.work / "deploy"), *files, *arguments],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE if quiet else None, text=True)
        if check and result.returncode != 0:
            raise Failed(f"docker compose {arguments[0]} ended with {result.returncode}: {(result.stderr or '')[-2000:]}")
        return result.stdout

    def url(self, service: str, port: int) -> str:
        """Asked each time: a container that is started again gets another port."""
        return "http://" + self.compose("port", service, str(port)).strip()

    # -- the gateway

    def is_ready(self) -> bool:
        return bool(fetch(self.url("gateway", 8070) + "/v1/health/ready"))

    def make_key(self) -> str:
        return json.loads(fetch(self.url("gateway", 8070) + "/v1/admin/keys", {"tenant": "smoke", "name": "smoke"},
                                Authorization=f"Bearer {self.admin_token}"))["key"]

    def chat(self, key: str, content: str, stream: bool = False) -> int:
        """The status it was answered with."""
        body = {"model": MODEL, "max_tokens": 50, "stream": stream, "messages": [{"role": "user", "content": content}]}
        try:
            fetch(self.url("gateway", 8070) + "/v1/chat/completions", body, Authorization=f"Bearer {key}")
        except urllib.error.HTTPError as error:
            return error.code
        return 200

    # -- Prometheus, Grafana and the receiver

    def prometheus(self, path: str, **query: str) -> dict:
        asked = f"{self.url('prometheus', 9090)}/api/v1/{path}?{urllib.parse.urlencode(query)}"
        return json.loads(fetch(asked))["data"]

    def value(self, expression: str) -> float | None:
        series = self.prometheus("query", query=expression)["result"]
        return float(series[0]["value"][1]) if series else None

    def grafana(self, path: str, body: dict | None = None) -> dict:
        login = base64.b64encode(f"admin:{self.grafana_password}".encode()).decode()
        return json.loads(fetch(self.url("grafana", 3000) + path, body, Authorization=f"Basic {login}"))

    def panel_has_data(self, expression: str) -> bool:
        query = {"refId": "A", "datasource": {"type": "prometheus", "uid": "prometheus"}, "expr": expression,
                 "range": True, "intervalMs": 15_000, "maxDataPoints": 200}
        frames = self.grafana("/api/ds/query", {"from": "now-15m", "to": "now", "queries": [query]})["results"]["A"]["frames"]
        return any(value is not None for frame in frames for column in frame["data"]["values"][1:] for value in column)

    def received(self, path: str, alert: str, status: str) -> list[dict]:
        alerts = json.loads(fetch(self.url("alert-receiver", 80)))
        return [one for one in alerts if (one["path"], one["alert"], one["status"]) == (path, alert, status)]


def check_prometheus(run: Deployment) -> None:
    say("Prometheus: every target, every rule, the host's disk and memory")

    jobs = job_names(PROMETHEUS.read_text())

    def targets_up() -> bool:
        targets = {one["labels"]["job"]: one for one in run.prometheus("targets")["activeTargets"]}
        if all(one["health"] == "up" for one in targets.values()) and set(targets) == jobs:
            return True
        raise ValueError({job: (one["health"], one["lastError"]) for job, one in targets.items()})

    until(90, f"{len(jobs)} targets up", targets_up)
    expected = rule_names(RULES.read_text())

    def rules_evaluated() -> bool:
        loaded = [rule for group in run.prometheus("rules")["groups"] for rule in group["rules"]]
        if (names := sorted(rule["name"] for rule in loaded)) != expected:
            raise ValueError(f"{len(names)} rules loaded, {len(expected)} in the file")
        if bad := {rule["name"]: rule.get("lastError") for rule in loaded if rule["health"] != "ok"}:
            raise ValueError(bad)
        return True

    until(60, "every rule evaluated without an error", rules_evaluated)
    for name in ("node_filesystem_avail_bytes", "node_filesystem_size_bytes"):
        if not run.value(f'{name}{{job="inferroute-backup", mountpoint="/metrics"}}'):
            raise Failed(f"no {name} of /metrics, the volume on Docker's disk")
    if not run.value('node_memory_MemAvailable_bytes{job="inferroute-backup"}'):
        raise Failed("no memory of the host")
    print(f"{len(expected)} rules")


def check_first_backup(run: Deployment) -> float:
    say("the first backup, made at the start")
    first = until(120, "the first backup in Prometheus",
                  lambda: run.value("inferroute_backup_last_success_timestamp_seconds"))
    held = run.compose("exec", "-T", "backup", "bash", "-c", 'pg_restore --list /backups/inferroute-*.dump')
    if " usage_log " not in held:
        raise Failed("the first backup holds no usage_log: it was made before the gateway had its tables")
    # What fires on a new deployment that works would be dismissed on a day it is true. The host's are the laptop's.
    firing = {one["labels"]["alertname"] for one in run.prometheus("alerts")["alerts"] if one["state"] == "firing"}
    if unexpected := {name for name in firing if not name.startswith("Host")} ^ {"Watchdog"}:
        raise Failed(f"on a new deployment that works, only Watchdog is to fire: {sorted(unexpected)}")
    assert isinstance(first, float)
    return first


def check_dashboard(run: Deployment) -> int:
    """The number of calls it had answered."""
    say("a few calls, and the dashboard's panels")
    key = run.make_key()
    answered = 0
    for turn in range(2):  # a counter's first sight is no increase: each series needs a scrape before it rises
        for number in range(5):
            status = run.chat(key, f"hello {turn} {number}", stream=number > 2)
            if status != 200:
                raise Failed(f"a chat was answered {status}")
            answered += 1
        for failure in ("fail", "busy"):
            if (status := run.chat(key, failure)) < 429:
                raise Failed(f"a chat the provider failed was answered {status}")
        time.sleep(35)  # two scrapes, and the time a provider that failed is left alone
    if run.grafana("/api/datasources/uid/prometheus/health")["status"] != "OK":
        raise Failed("Grafana does not reach its data source")
    dashboard = run.grafana("/api/dashboards/uid/inferroute")["dashboard"]
    if len(dashboard["panels"]) != len(json.loads(DASHBOARD.read_text())["panels"]):
        raise Failed("Grafana's dashboard is not the one in the repository")

    def every_panel() -> bool:
        if empty := empty_queries(dashboard, run.panel_has_data):
            raise ValueError(empty)
        return True

    until(60, "data in every panel", every_panel)
    print(f"{sum(len(panel.get('targets', [])) for panel in dashboard['panels'])} queries, {len(MAY_BE_EMPTY)} excused")
    return answered


def check_second_backup(run: Deployment, first: float, answered: int) -> None:
    say("a second backup, and what is in the dump")

    def rows() -> int:
        return int(run.compose("exec", "-T", "postgres", "psql", "-U", "postgres", "-d", "inferroute", "-Atc",
                               "SELECT count(*) FROM usage_log"))

    until(30, "the calls in usage_log", lambda: rows() >= answered)
    wanted = rows()
    run.compose("exec", "-T", "backup", "/backup/pg_backup.sh")
    data = run.compose("exec", "-T", "backup", "bash", "-c",
                       'dumps=(/backups/inferroute-*.dump); pg_restore --data-only --table=usage_log --file=- "${dumps[-1]}"')
    copied = data[data.index("\nCOPY "):data.index("\n\\.\n")].count("\n") - 1
    if copied != wanted:
        raise Failed(f"the dump has {copied} rows of usage_log, Postgres {wanted}")
    until(60, "the second backup's time in Prometheus",
          lambda: (run.value("inferroute_backup_last_success_timestamp_seconds") or 0) > first)
    print(f"{copied} rows of usage_log in it")


def check_alerts_arrive(run: Deployment) -> None:
    say("stop the gateway: the page arrives (about 3 minutes)")
    began = time.monotonic()
    run.compose("stop", "gateway")
    until(300, "InferRouteDown at the on-call receiver",
          lambda: run.received("/inferroute/page", "InferRouteDown", "firing"))
    print(f"after {time.monotonic() - began:.0f} s")
    say("start it again: the page is resolved (up to 6 minutes)")
    began = time.monotonic()
    run.compose("start", "gateway")
    until(120, "the gateway ready again", run.is_ready)
    until(420, "the end of InferRouteDown at the on-call receiver",
          lambda: run.received("/inferroute/page", "InferRouteDown", "resolved"))
    print(f"after {time.monotonic() - began:.0f} s")
    beats = [one["at"] for one in run.received("/inferroute/watchdog", "Watchdog", "firing")]
    if not beats or (gap := longest_gap(beats, time.time())) > LONGEST_WITHOUT_A_BEAT_S:
        raise Failed(f"the watchdog's beat stopped: {len(beats)} beats, {beats and round(gap)} s without one")
    print(f"{len(beats)} beats of the watchdog, at most {gap:.0f} s apart")


def main() -> int:
    image = os.environ.get("SMOKE_IMAGE", "inferroute:smoke")
    if os.environ.get("SMOKE_SKIP_BUILD") != "1":
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True).stdout.strip()
        say(f"build {image} at {commit}")
        subprocess.run(["docker", "build", "--build-arg", f"BUILD_COMMIT={commit}", "--tag", image, str(REPO)], check=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that `finally` runs
    work = Path(tempfile.mkdtemp())
    run = Deployment(image, work)
    try:
        say("start the whole deployment, a fake provider and a receiver")
        run.compose("up", "--detach", quiet=False)
        until(120, "the gateway ready", run.is_ready)
        check_prometheus(run)
        first = check_first_backup(run)
        answered = check_dashboard(run)
        check_second_backup(run, first, answered)
        check_alerts_arrive(run)
        say("the deployment works")
        return 0
    except Exception as error:
        print("-- the last lines of each container", file=sys.stderr)
        print(run.compose("logs", "--no-color", "--tail", "40", check=False), file=sys.stderr)
        print(f"FAILED: {error if isinstance(error, Failed) else repr(error)}", file=sys.stderr)
        return 1
    finally:
        run.compose("down", "--volumes", "--remove-orphans", "--timeout", "10", check=False)
        if run.compose("ps", "--all", "--quiet", check=False):
            print(f"could not remove the compose project {run.project}: remove it by hand", file=sys.stderr)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
