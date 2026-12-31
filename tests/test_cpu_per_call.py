"""The arithmetic and the file behind the nightly CPU test (tests/smoke/test_load.py), without a gateway."""
import json

import pytest

from benchmarks import cpu_per_call


def test_a_doubled_cost_fails_and_a_busy_machine_does_not():
    figure = cpu_per_call.recorded("arm64")
    quiet, overloaded = 0.355, 0.414  # what the same code measured (benchmarks/cpu_per_call.py)
    assert cpu_per_call.too_dear(2 * quiet, figure)
    assert not cpu_per_call.too_dear(overloaded, figure)


def test_each_kind_of_processor_has_its_own_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_per_call, "RESULT", tmp_path / "cpu.json")
    machine = "arm64"
    monkeypatch.setattr(cpu_per_call.platform, "machine", lambda: machine)
    cpu_per_call.record(0.4, 3.4)
    machine = "x86_64"
    assert cpu_per_call.recorded() is None  # never another processor's
    cpu_per_call.record(0.6, 5.0)
    cpu_per_call.record(0.7, 5.5)
    assert (cpu_per_call.recorded("arm64"), cpu_per_call.recorded()) == (0.4, 0.7)
    assert set(json.loads(cpu_per_call.RESULT.read_text())) == {"arm64", "x86_64"}


def test_a_processor_without_a_figure_gets_this_run_s_and_the_next_run_is_held_to_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_per_call, "RESULT", tmp_path / "cpu.json")
    monkeypatch.setattr(cpu_per_call.platform, "machine", lambda: "x86_64")
    passed, told = cpu_per_call.judged(0.4, 3.4)
    assert passed and "NOTHING COMPARED" in told and "x86_64" in told and "commit" in told
    assert cpu_per_call.recorded() == 0.4
    assert cpu_per_call.judged(0.59, 3.4)[0]
    passed, told = cpu_per_call.judged(0.61, 5.2)
    assert not passed and "0.6100" in told and "0.4000" in told
    assert cpu_per_call.recorded() == 0.4  # a dearer run never becomes the figure


def test_a_call_and_a_chunk_have_figures_of_their_own(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_per_call, "RESULT", tmp_path / "cpu.json")
    cpu_per_call.record(0.4, 3.4)
    assert cpu_per_call.recorded(of="claude_chunk") is None
    passed, told = cpu_per_call.judged(0.008, 0.08, of="claude_chunk")
    assert passed and "NOTHING COMPARED: one claude chunk costs" in told
    assert (cpu_per_call.recorded(), cpu_per_call.recorded(of="claude_chunk")) == (0.4, 0.008)
    assert not cpu_per_call.judged(0.016, 0.16, of="claude_chunk")[0]


def test_a_round_is_compared_with_the_reference_of_its_own_seconds():
    # The lowest of each side alone would be 4 against 8: a quiet reference beside busy calls.
    assert cpu_per_call.in_reference_units([(9.0, 10.0), (4.0, 5.0), (6.0, 8.0)]) == pytest.approx(0.75)


def test_the_reference_runs_beside_the_calls_and_ends_with_them():
    with cpu_per_call.Reference() as reference:
        assert reference.ms() > 0 and reference.ms() > 0  # each about new work: it waits for some
        process = reference._process
    assert process.returncode == 0
