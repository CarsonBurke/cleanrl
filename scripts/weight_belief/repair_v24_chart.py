"""Rebuild a completed v24 event stream with measured native headline returns.

Archive originals outside the watched repository. Preserve all other tags,
use a TensorBoard restart marker for cached histories and never interpolate.
"""
from pathlib import Path
import os
import shutil
import time

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event, SessionLog
from tensorboard.summary.writer.record_writer import RecordWriter


def repair(folder):
    native = np.load(folder / "native_episodes.npz")
    scores = np.load(folder / "scores.npy")
    files = sorted(folder.glob("events.out.tfevents.*"))
    if not files or len(native["steps"]) != len(scores)//5:
        raise ValueError("Incomplete v24 run")
    native_returns = dict(zip(native["steps"], native["returns"][-1].mean(1), strict=True))
    archive = Path.home() / ".local/state/cleanrl/original-events" / folder.name
    archive.mkdir(parents=True, exist_ok=False)
    for path in files:
        shutil.copy2(path, archive / path.name)
    tmp = folder / ".chart-rebuild"
    seen, lengths = [], []
    with tmp.open("xb") as f:
        writer = RecordWriter(f)
        writer.write(Event(wall_time=time.time(), file_version="brain.Event:2").SerializeToString())
        writer.write(Event(wall_time=time.time(), step=0, session_log=SessionLog(status=SessionLog.START)).SerializeToString())
        for path in files:
            for event in LegacyEventFileLoader(str(path)).Load():
                if event.file_version:
                    continue
                for value in list(event.summary.value):
                    if value.tag not in ("charts/episodic_return", "charts/episodic_length"):
                        continue
                    is_return = value.tag.endswith("return")
                    (seen if is_return else lengths).append(value.simple_value)
                    value.tag = "short64/final_episode_return" if is_return else "short64/episode_length"
                    if event.step in native_returns:
                        event.summary.value.add(
                            tag="charts/episodic_return" if is_return else "charts/episodic_length",
                            simple_value=native_returns[event.step] if is_return else 1000)
                writer.write(event.SerializeToString())
    np.testing.assert_allclose(seen, scores[:, -1, -16:].mean(1), rtol=1e-6)
    np.testing.assert_array_equal(lengths, np.full(len(scores), 64))
    events = list(LegacyEventFileLoader(str(tmp)).Load())
    for tag, expected in [("charts/episodic_return", list(native_returns.values())),
                          ("charts/episodic_length", np.full(len(native_returns), 1000))]:
        points = [(e.step, v.simple_value) for e in events for v in e.summary.value if v.tag == tag]
        np.testing.assert_array_equal([p[0] for p in points], native["steps"])
        np.testing.assert_allclose([p[1] for p in points], expected, rtol=1e-6)
    os.replace(tmp, folder / f"events.out.tfevents.{int(time.time())}.native-chart")
    for path in files:
        path.unlink()
    print(folder, len(seen), len(native_returns), archive)


if __name__ == "__main__":
    import sys
    for run in sys.argv[1:]:
        repair(Path(run))
