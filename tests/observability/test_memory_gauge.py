"""inferroute_memory_limit_bytes: what InferRouteMemoryHigh divides by, wherever the gateway runs.

No rule watched memory: a process on its way to an out-of-memory kill said nothing until it was dead.
"""
import os

import pytest
from prometheus_client import REGISTRY
from prometheus_client.registry import CollectorRegistry

import app.main  # noqa: F401 - registers the gauge on the gateway's registry
from app.observability import memory_gauge
from app.observability.memory_gauge import MEMORY_LIMIT, memory_limit_bytes, register_memory_limit_gauge

GIB = 1024 ** 3
MACHINE = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
V1_NO_LIMIT = 9223372036854771712


@pytest.mark.parametrize("cgroup, limits, expected", [
    ("0::/\n", {"sys/fs/cgroup/memory.max": "536870912\n"}, GIB // 2),  # a container, cgroup v2
    ("0::/\n", {"sys/fs/cgroup/memory.max": "max\n"}, MACHINE),
    ("0::/system.slice/gw.service\n", {"sys/fs/cgroup/system.slice/gw.service/memory.max": "max\n",
                                       "sys/fs/cgroup/system.slice/memory.max": "268435456\n"}, GIB // 4),
    # cgroup v1 names the host's path, which a container does not have: the top of its mount is its own group
    ("5:cpu,cpuacct:/docker/ab\n4:memory:/docker/ab\n",
     {"sys/fs/cgroup/memory/memory.limit_in_bytes": "536870912\n"}, GIB // 2),
    ("4:memory:/\n", {"sys/fs/cgroup/memory/memory.limit_in_bytes": f"{V1_NO_LIMIT}\n"}, MACHINE),
    ("0::/\n", {}, MACHINE),  # nothing mounted there
    (None, {}, MACHINE),  # not Linux
], ids=["v2", "v2-no-limit", "v2-limit-on-a-parent", "v1", "v1-no-limit", "unreadable", "no-cgroups"])
def test_the_limit_is_the_smallest_that_holds(tmp_path, cgroup, limits, expected):
    files = limits | ({} if cgroup is None else {"proc/self/cgroup": cgroup})
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert memory_limit_bytes(tmp_path) == expected


def test_the_gateway_exports_it_and_no_series_where_it_cannot_be_read(monkeypatch):
    assert 0 < REGISTRY.get_sample_value(MEMORY_LIMIT) <= MACHINE
    registry = CollectorRegistry()
    register_memory_limit_gauge(registry)
    monkeypatch.setattr(memory_gauge, "memory_limit_bytes", lambda: None)
    assert registry.get_sample_value(MEMORY_LIMIT) is None
