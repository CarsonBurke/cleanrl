"""Synthetic event histories for the matched-step and wall-time reports."""
import importlib
from pathlib import Path

import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("compare_sbopo_runs")


def record(report, root, name, timestamps):
    writer = EventFileWriter(str(root / f"HalfCheetah-v4__{name}__1__100"))
    try:
        for i, timestamp in enumerate(timestamps):
            values = dict.fromkeys(report.TAGS, 1.0)
            values["charts/SPS"] = 1 if not i else 100 / (timestamp - timestamps[i - 1])
            writer.add_event(Event(step=100 * (i+1), wall_time=timestamp, summary=Summary(value=[
                Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()
            ])))
        # The trailing interval has started logging but lacks the phase timers.
        writer.add_event(Event(step=100 * (len(timestamps)+1), wall_time=timestamps[-1]+1,
                               summary=Summary(value=[Summary.Value(tag="charts/SPS", simple_value=999)])))
    finally:
        writer.close()
    return report.read_run(root, "HalfCheetah-v4", name)


def test_uses_elapsed_time_and_complete_intervals(report, tmp_path):
    run, steps = record(report, tmp_path, "first", [10, 11, 15])
    assert steps.tolist() == [100, 200, 300]
    assert report.summarize(run, steps) == pytest.approx(40.0)


def test_overlap_excludes_partial_boundary_rollouts(report, tmp_path, capsys):
    first = record(report, tmp_path, "first", [10, 11, 15, 16])
    second = record(report, tmp_path, "second", [11, 13, 15])
    report.concurrent_rates([first, second])
    assert "Concurrent second / first SPS 2.000x" in capsys.readouterr().out
