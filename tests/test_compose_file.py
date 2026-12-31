"""The development docker-compose.yml: nothing on the network, and no password it makes up.

Redis and Postgres hold every tenant's cached replies, documents, usage and
budget counters. Published on every interface with a well-known password (as
the file once was), anyone who can reach the machine can read them, or set a
tenant's spend back to zero.
"""
import re
from pathlib import Path

import pytest
import yaml

COMPOSE = yaml.safe_load((Path(__file__).parent.parent / "docker-compose.yml").read_text())
SERVICES = COMPOSE["services"]
# ${NAME:?message}: compose stops, naming NAME, when it is unset or empty.
REQUIRED_VARIABLE = re.compile(r"\$\{(\w+):\?[^}]*\}")


def _published(port) -> tuple[str | None, str]:
    """(host address or None for every interface, the whole entry) of a short or long port entry."""
    if isinstance(port, dict):
        return port.get("host_ip"), str(port)
    parts = str(port).split(":")
    return (parts[0] if len(parts) == 3 else None), str(port)


def _environment(service: dict) -> dict[str, str]:
    environment = service.get("environment") or {}
    if isinstance(environment, list):
        environment = dict(entry.split("=", 1) for entry in environment)
    return {name: str(value) for name, value in environment.items()}


@pytest.mark.parametrize("name", sorted(SERVICES))
def test_every_published_port_is_on_loopback_only(name):
    for port in SERVICES[name].get("ports", []):
        host, entry = _published(port)
        assert host == "127.0.0.1", f"{name} publishes {entry} beyond this machine"


@pytest.mark.parametrize("service,variable,required", [
    ("postgres", "POSTGRES_PASSWORD", "POSTGRES_PASSWORD"),
    ("redis", "REDIS_ARGS", "REDIS_PASSWORD"),
    ("grafana", "GF_SECURITY_ADMIN_PASSWORD", "GRAFANA_ADMIN_PASSWORD"),
])
def test_every_password_comes_from_a_required_variable(service, variable, required):
    value = _environment(SERVICES[service]).get(variable, "")
    match = REQUIRED_VARIABLE.search(value)
    assert match and match[1] == required, f"{service}'s {variable} must be ${{{required}:?...}}, with no default"
    if variable == "REDIS_ARGS":
        assert value.startswith("--requirepass ${"), "Redis must require a password"


def test_no_service_sets_a_password_of_its_own():
    for name, service in SERVICES.items():
        for variable, value in _environment(service).items():
            if "PASSWORD" in variable or "requirepass" in value:
                assert REQUIRED_VARIABLE.search(value), f"{name} sets {variable} to a fixed value"


def test_the_redis_that_holds_the_ledger_keeps_an_append_only_file_and_never_evicts():
    # Keys mode refuses to start on a ledger Redis without both (app/budget/startup.py).
    args = _environment(SERVICES["redis"])["REDIS_ARGS"].split()
    assert args[args.index("--appendonly") + 1] == "yes"
    assert args[args.index("--maxmemory-policy") + 1] == "noeviction"
