"""How much memory this process may use before the kernel kills it.

- inferroute_memory_limit_bytes: the smallest limit set on its control group
  or one above it (Docker's mem_limit, Kubernetes' limits.memory, systemd's
  MemoryMax), and the machine's memory when none is set.

InferRouteMemoryHigh divides process_resident_memory_bytes by it. The gateway
reads the limit itself because only it knows the right one everywhere: a
number in the rule is wrong for the next instance size, and a setting is a
second copy of the limit, wrong the day one of the two changes. It is read at
each scrape, since a limit can change while the process runs. No series where
it cannot be read; without a limit of its own the process shares the machine's
memory with its neighbours, and the machine can run out first.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import REGISTRY, Collector, CollectorRegistry

MEMORY_LIMIT = "inferroute_memory_limit_bytes"
_HELP = ("The most memory this process may use: the smallest limit of its control groups, or the machine's memory "
         "when none is set; read at each scrape")


def _group_limits(root: Path) -> Iterator[int]:
    """Every memory limit from this process's control group up to the top one, cgroup v2 and v1."""
    try:
        groups = (root / "proc/self/cgroup").read_text().splitlines()
    except OSError:  # not Linux
        return
    for line in groups:
        _, controllers, group = line.split(":", 2)
        if controllers == "":
            top, name = root / "sys/fs/cgroup", "memory.max"
        elif "memory" in controllers.split(","):
            top, name = root / "sys/fs/cgroup/memory", "memory.limit_in_bytes"
        else:
            continue
        # In a container the group's path may be the host's, which is not mounted here: the top is then its own.
        here = top / group.lstrip("/")
        for folder in (here, *here.parents):
            try:
                yield int((folder / name).read_text())
            except (OSError, ValueError):  # no such group here, or "max": no limit
                pass
            if folder == top:
                break


def memory_limit_bytes(root: Path = Path("/")) -> int | None:
    try:
        machine = [os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")]
    except (OSError, ValueError):
        machine = []
    # v1 writes "no limit" as a number larger than any machine, so the smallest is right there too.
    return min([*machine, *_group_limits(root)], default=None)


class MemoryLimitGauge(Collector):
    def describe(self) -> Iterator[GaugeMetricFamily]:
        yield GaugeMetricFamily(MEMORY_LIMIT, _HELP)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        limit = memory_limit_bytes()
        if limit:
            yield GaugeMetricFamily(MEMORY_LIMIT, _HELP, value=limit)


def register_memory_limit_gauge(registry: CollectorRegistry = REGISTRY) -> None:
    registry.register(MemoryLimitGauge())
