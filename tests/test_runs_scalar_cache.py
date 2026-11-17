"""The tfevents reader and per-run scalar cache must be indistinguishable from TensorBoard."""

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

from google.protobuf.message import DecodeError
import numpy as np
import pytest
from tensorboard.backend.event_processing.directory_watcher import DirectoryDeletedError
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.event_pb2 import Event, SessionLog
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.compat.proto.tensor_pb2 import TensorProto
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c

REPO = Path(__file__).resolve().parents[1]
FILE_A = "events.out.tfevents.1.host.1.0"
FILE_B = "events.out.tfevents.2.host.1.0"
TAG = "charts/episodic_return"


@pytest.fixture
def runs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    monkeypatch.setenv("CLEANRL_SCALAR_CACHE", str(tmp_path / "cache"))
    return importlib.import_module("_runs")


@pytest.fixture
def run_dir(tmp_path):
    directory = tmp_path / "HalfCheetah-v4__cache__1__100"
    directory.mkdir()
    return directory


def record(event) -> bytes:
    data = event.SerializeToString() if isinstance(event, Event) else event
    header = struct.pack("<Q", len(data))
    return (
        header + struct.pack("<I", masked_crc32c(header))
        + data + struct.pack("<I", masked_crc32c(data))
    )


def scalars(step, **values):
    return Event(wall_time=float(step) + 0.5, step=step, summary=Summary(value=[
        Summary.Value(tag=tag.replace("__", "/"), simple_value=value) for tag, value in values.items()
    ]))


VERSION = Event(wall_time=1.0, file_version="brain.Event:2")


def start(step):
    return Event(wall_time=2.0, step=step, session_log=SessionLog(status=SessionLog.START))


def append(directory, name, *events):
    with open(directory / name, "ab") as f:
        for event in events:
            f.write(record(event))


def assert_matches_tensorboard(runs, directory, expect_any=True):
    """Compare every tag against a fresh accumulator; it is the specification here."""
    accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0})
    accumulator.Reload()
    expected = accumulator.Tags()["scalars"]
    actual = runs.load_scalars(directory)
    assert set(actual) == set(expected)
    assert not expect_any or expected
    for tag in expected:
        events = accumulator.Scalars(tag)
        np.testing.assert_array_equal(actual[tag][0], [e.step for e in events])
        np.testing.assert_array_equal(actual[tag][1], [e.value for e in events])
        assert actual[tag][0].dtype == np.int64 and actual[tag][1].dtype == np.float64
    return actual


def forbid_reading_records(runs, monkeypatch):
    def fail(*args):
        raise AssertionError("a cache hit must not read event records")
    monkeypatch.setattr(runs, "_valid_records", fail)


def bytes_read_from(runs, monkeypatch):
    """Record the size of every buffer the reader parses."""
    sizes = []
    original = runs._valid_records

    def spy(buf):
        sizes.append(len(buf))
        return original(buf)
    monkeypatch.setattr(runs, "_valid_records", spy)
    return sizes


@pytest.mark.parametrize("length", [0, 1, 8, 31, 4096, 4097, 20000])
def test_batched_crc_matches_tensorboards(runs, length):
    payload = bytes((i * 37 + length) & 0xFF for i in range(length))
    data = np.frombuffer(b"xx" + payload + payload[:3], dtype=np.uint8)
    offsets = np.array([2, 2 + length // 2], dtype=np.int64)
    lengths = np.array([length, length - length // 2], dtype=np.int64)
    actual = runs._masked_crc32c(data, offsets, lengths)
    assert actual.tolist() == [masked_crc32c(payload), masked_crc32c(payload[length // 2:])]


LONG_TAG = "x" * 300
SCENARIOS = {
    "canonical": [VERSION, scalars(1, **{TAG: 1.5}), scalars(300, **{TAG: -2.0, "b": 3.0}), scalars(2 ** 40, b=4.0)],
    "step_zero_and_negative": [VERSION, scalars(0, **{TAG: 1.0}), scalars(-5, **{TAG: 2.0})],
    "non_finite": [VERSION, scalars(1, a=float("nan")), scalars(2, a=float("inf")), scalars(3, a=float("-inf"))],
    "float32_round_trip": [VERSION, scalars(1, a=0.1), scalars(2, a=1e-30), scalars(3, a=0.0)],
    "long_tag": [VERSION, scalars(1, **{LONG_TAG: 1.0}), scalars(2, **{LONG_TAG: 2.0})],
    "many_values_long_summary": [VERSION, scalars(1, **{f"t{i}": float(i) for i in range(40)})],
    "non_scalar_records": [
        VERSION,
        Event(wall_time=1.0, step=1, summary=Summary(value=[
            Summary.Value(tag="text", tensor=TensorProto(dtype=7, string_val=[b"hello"])),
            Summary.Value(tag="mixed", simple_value=5.0),
        ])),
        Event(wall_time=1.0, step=1, graph_def=b"\x00" * 5000),
        scalars(2, mixed=6.0),
    ],
    "restart_purges_every_tag": [
        VERSION, scalars(10, a=1.0, b=2.0), scalars(20, a=3.0, b=4.0), scalars(30, b=5.0),
        start(20), scalars(20, a=6.0), scalars(40, a=7.0),
    ],
    "restart_empties_a_tag": [VERSION, scalars(50, a=1.0), start(10), scalars(60, b=2.0)],
    "no_file_version_purges_out_of_order_tags": [
        scalars(10, a=1.0), scalars(20, a=2.0, b=3.0), scalars(15, a=4.0), scalars(30, b=5.0), scalars(25, b=6.0),
    ],
    "old_file_version_purges_out_of_order_tags": [
        Event(wall_time=1.0, file_version="brain.Event:1"), scalars(10, a=1.0), scalars(5, a=2.0),
    ],
    "unparsable_file_version": [Event(wall_time=1.0, file_version="brain.Event:x"), scalars(10, a=1.0), scalars(5, a=2.0)],
    "out_of_order_is_not_a_purge_in_v2": [VERSION, scalars(20, a=1.0), scalars(10, a=2.0)],
    "empty_tag_out_of_order_purges_every_tag": [
        scalars(10, a=1.0), scalars(20, b=2.0),
        Event(wall_time=1.0, step=5, summary=Summary(value=[Summary.Value(tag="", simple_value=3.0)])),
    ],
    "no_wall_time": [VERSION, Event(step=3, summary=Summary(value=[Summary.Value(tag="a", simple_value=1.0)]))],
    "empty_record": [VERSION, Event(), scalars(1, a=1.0)],
}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_cold_and_cached_reads_match_tensorboard(runs, run_dir, monkeypatch, scenario):
    append(run_dir, FILE_A, *SCENARIOS[scenario])
    cold = assert_matches_tensorboard(runs, run_dir)
    forbid_reading_records(runs, monkeypatch)
    cached = assert_matches_tensorboard(runs, run_dir)
    assert cold.keys() == cached.keys()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_resuming_at_every_record_boundary_matches_a_fresh_read(runs, run_dir, scenario):
    # Purge state (file version, most recent step) must survive the cache round trip.
    for event in SCENARIOS[scenario]:
        append(run_dir, FILE_A, event)
        assert_matches_tensorboard(runs, run_dir, expect_any=False)


def test_crc_valid_overlong_length_varints_match_protobuf(runs, run_dir):
    # Lengths >= 0x80 written as raw bytes: malformed, yet framed and CRC-valid.
    tag = b"t" * 140
    value = b"\x0a" + bytes([len(tag)]) + tag + b"\x15" + struct.pack("<f", 2.0)
    summary = b"\x0a" + bytes([len(value)]) + value
    event = b"\x09" + struct.pack("<d", 1.0) + b"\x10\x01\x2a" + bytes([len(summary)]) + summary
    append(run_dir, FILE_A, VERSION, event)
    try:
        expected = assert_matches_tensorboard(runs, run_dir, expect_any=False)
    except DecodeError:
        with pytest.raises(DecodeError):
            runs.load_scalars(run_dir)
    else:
        assert expected is not None


def test_restart_spanning_files_matches_tensorboard(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(10, a=1.0), scalars(20, a=2.0))
    assert_matches_tensorboard(runs, run_dir)
    append(run_dir, FILE_B, VERSION, start(15), scalars(15, a=3.0))
    actual = assert_matches_tensorboard(runs, run_dir)
    assert actual["a"][0].tolist() == [10, 15]


def test_appended_events_read_only_the_new_bytes(runs, run_dir, monkeypatch):
    append(run_dir, FILE_A, VERSION, *[scalars(step, a=float(step)) for step in range(1, 200)])
    runs.load_scalars(run_dir)
    sizes = bytes_read_from(runs, monkeypatch)
    new = record(scalars(500, a=9.0))
    append(run_dir, FILE_A, scalars(500, a=9.0))
    actual = assert_matches_tensorboard(runs, run_dir)
    assert sizes == [len(new)]
    assert actual["a"][0][-1] == 500


@pytest.mark.parametrize("cut", [1, 7, 11, 12, 13, -5, -4, -1])
def test_partial_trailing_record_is_invisible_until_completed(runs, run_dir, cut):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    torn = record(scalars(2, a=2.0))
    with open(run_dir / FILE_A, "ab") as f:
        f.write(torn[:cut])
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1]
    # Unchanged, then still torn after more bytes, then completed.
    assert runs.load_scalars(run_dir)["a"][0].tolist() == [1]
    with open(run_dir / FILE_A, "ab") as f:
        f.write(torn[cut:])
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1, 2]


def test_torn_record_ends_a_file_but_later_files_still_load(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    with open(run_dir / FILE_A, "ab") as f:
        f.write(record(scalars(2, a=2.0))[:9])
    append(run_dir, FILE_B, VERSION, scalars(3, a=3.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1, 3]
    assert runs.load_scalars(run_dir)["a"][0].tolist() == [1, 3]


@pytest.mark.parametrize("corrupt_at", ["header_crc", "payload", "data_crc", "zeroed_tail"])
def test_crc_failure_stops_at_the_bad_record_like_tensorboard(runs, run_dir, corrupt_at):
    good = record(VERSION) + record(scalars(1, a=1.0))
    bad = bytearray(record(scalars(2, a=2.0)))
    if corrupt_at == "zeroed_tail":
        bad = bytearray(len(bad))
    else:
        bad[{"header_crc": 9, "payload": 14, "data_crc": -1}[corrupt_at]] ^= 0x01
    (run_dir / FILE_A).write_bytes(good + bad + record(scalars(3, a=3.0)))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1]
    # Growth retries from the bad record and still stops there.
    append(run_dir, FILE_A, scalars(4, a=4.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1]


def rewrite(path, *events):
    path.write_bytes(b"".join(record(event) for event in events))


def test_shrunk_file_is_rebuilt(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0), scalars(2, a=2.0))
    runs.load_scalars(run_dir)
    rewrite(run_dir / FILE_A, VERSION, scalars(7, a=7.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [7]


def test_same_size_rewrite_is_caught_by_mtime(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    runs.load_scalars(run_dir)
    before = (run_dir / FILE_A).stat()
    rewrite(run_dir / FILE_A, VERSION, scalars(1, a=5.0))
    os.utime(run_dir / FILE_A, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    assert assert_matches_tensorboard(runs, run_dir)["a"][1].tolist() == [5.0]


def test_replaced_file_that_grew_is_rebuilt_rather_than_resumed(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    runs.load_scalars(run_dir)
    rewrite(run_dir / FILE_A, VERSION, scalars(1, a=5.0), scalars(2, a=6.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][1].tolist() == [5.0, 6.0]


def test_growth_of_a_non_final_file_is_rebuilt_in_file_order(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    append(run_dir, FILE_B, VERSION, scalars(10, a=10.0))
    runs.load_scalars(run_dir)
    append(run_dir, FILE_A, scalars(2, a=2.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1, 2, 10]


def test_file_sorting_before_the_cached_ones_is_rebuilt(runs, run_dir):
    append(run_dir, FILE_B, VERSION, scalars(10, a=10.0))
    runs.load_scalars(run_dir)
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1, 10]


def test_removed_file_is_rebuilt(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    append(run_dir, FILE_B, VERSION, scalars(10, a=10.0))
    runs.load_scalars(run_dir)
    (run_dir / FILE_B).unlink()
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1]


def settle(directory):
    """Age a directory's mtime past the racy window, so a cache entry may trust it."""
    stat = os.stat(directory)
    os.utime(directory, ns=(stat.st_atime_ns, stat.st_mtime_ns - 10_000_000_000))


def forbid_listing(runs, monkeypatch):
    def fail(*args):
        raise AssertionError("a settled directory must not be listed")
    monkeypatch.setattr(runs, "_list_event_files", fail)


def test_settled_directory_is_not_listed_yet_growth_is_seen(runs, run_dir, monkeypatch):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    settle(run_dir)
    runs.load_scalars(run_dir)
    with monkeypatch.context() as patch:
        forbid_listing(runs, patch)
        append(run_dir, FILE_A, scalars(2, a=2.0))
        assert runs.load_scalars(run_dir)["a"][0].tolist() == [1, 2]


def test_file_added_to_a_settled_directory_is_seen(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    settle(run_dir)
    runs.load_scalars(run_dir)
    append(run_dir, FILE_B, VERSION, scalars(2, a=2.0))
    assert assert_matches_tensorboard(runs, run_dir)["a"][0].tolist() == [1, 2]


def test_recently_changed_directory_mtime_is_not_trusted(runs, run_dir, monkeypatch):
    # A file created in the same timestamp tick as the listing would not move the mtime.
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    runs.load_scalars(run_dir)
    listed = []
    original = runs._list_event_files
    monkeypatch.setattr(runs, "_list_event_files", lambda d: listed.append(d) or original(d))
    runs.load_scalars(run_dir)
    assert listed == [run_dir]


def test_entry_gains_trust_once_the_directory_settles(runs, run_dir, monkeypatch):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    runs.load_scalars(run_dir)
    settle(run_dir)
    runs.load_scalars(run_dir)
    forbid_listing(runs, monkeypatch)
    forbid_reading_records(runs, monkeypatch)
    assert runs.load_scalars(run_dir)["a"][0].tolist() == [1]


@pytest.mark.parametrize("damage", ["truncate", "flip_payload", "garbage", "empty"])
def test_damaged_cache_entry_is_rebuilt(runs, run_dir, damage):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    runs.load_scalars(run_dir)
    entry = runs._cache_path(run_dir)
    blob = bytearray(entry.read_bytes())
    if damage == "truncate":
        blob = blob[:-3]
    elif damage == "flip_payload":
        blob[-1] ^= 0xFF
    elif damage == "garbage":
        blob = bytearray(b"not a cache file at all")
    else:
        blob = bytearray()
    entry.write_bytes(blob)
    assert_matches_tensorboard(runs, run_dir)
    assert runs._read_cache(entry) is not None


def test_older_schema_entry_is_a_miss_not_a_crash(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    entry = runs._cache_path(run_dir)
    entry.parent.mkdir(parents=True)
    header = json.dumps({"files": [], "tags": {}}).encode()
    body = struct.pack("<I", len(header)) + header
    entry.write_bytes(struct.pack("<8sI", runs._CACHE_MAGIC, zlib.crc32(body)) + body)
    assert_matches_tensorboard(runs, run_dir)
    assert runs._read_cache(entry)[0]["schema"] == runs._CACHE_SCHEMA


def test_interrupted_write_leaves_no_temp_file(runs, run_dir, tmp_path, monkeypatch):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))

    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(runs.os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runs.load_scalars(run_dir)
    assert list((tmp_path / "cache").glob("*.tmp")) == []


def test_only_old_temp_files_are_swept(runs, run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "_tmp_swept", False)
    cache = tmp_path / "cache"
    cache.mkdir()
    old, recent = cache / "old.tmp", cache / "recent.tmp"
    old.write_bytes(b"x")
    recent.write_bytes(b"x")
    os.utime(old, (1, 1))
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    runs.load_scalars(run_dir)
    assert not old.exists() and recent.exists()


def test_unwritable_cache_only_costs_speed(runs, run_dir, tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("")
    monkeypatch.setenv("CLEANRL_SCALAR_CACHE", str(blocker))
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    assert_matches_tensorboard(runs, run_dir)


def test_same_run_name_under_two_roots_does_not_collide(runs, tmp_path):
    first = tmp_path / "root_a" / "run"
    second = tmp_path / "root_b" / "run"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    append(first, FILE_A, VERSION, scalars(1, a=1.0))
    append(second, FILE_A, VERSION, scalars(1, a=2.0))
    assert runs.load_scalars(first)["a"][1].tolist() == [1.0]
    assert runs.load_scalars(second)["a"][1].tolist() == [2.0]


def test_concurrent_readers_and_a_live_writer_stay_consistent(runs, run_dir, tmp_path):
    append(run_dir, FILE_A, VERSION)

    def read(_):
        scalar = runs.load_scalars(run_dir).get("a")
        return [] if scalar is None else scalar[0].tolist()

    with ThreadPoolExecutor(8) as pool:
        for step in range(1, 40):
            append(run_dir, FILE_A, scalars(step, a=float(step)))
            for steps in pool.map(read, range(8)):
                assert steps == list(range(1, len(steps) + 1)) and len(steps) >= step
    assert_matches_tensorboard(runs, run_dir)
    assert [p.name for p in (tmp_path / "cache").iterdir() if p.suffix == ".tmp"] == []


def test_missing_directory_raises_tensorboards_error(runs, tmp_path):
    with pytest.raises(DirectoryDeletedError):
        runs.RunScalars(tmp_path / "gone")


def test_directory_without_event_files_is_empty(runs, run_dir):
    (run_dir / "unrelated.txt").write_text("x")
    (run_dir / "events.out.tfevents.1.profile-empty").write_bytes(b"junk")
    assert runs.RunScalars(run_dir).tags == set()


def test_selected_tags_hide_the_rest_but_a_later_selection_is_a_hit(runs, run_dir, monkeypatch):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0, b=2.0))
    assert runs.RunScalars(run_dir, tags={"a"}).tags == {"a"}
    forbid_reading_records(runs, monkeypatch)
    selected = runs.RunScalars(run_dir, tags={"b", "absent"})
    assert selected.tags == {"b"}
    assert selected.series("a")[0].size == 0


def test_canonical_log_needs_no_tensorboard_import(run_dir, tmp_path):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0))
    code = (
        "import sys; from pathlib import Path; import _runs; "
        f"assert _runs.load_scalars(Path({str(run_dir)!r}))['a'][0].tolist() == [1]; "
        "assert not [m for m in sys.modules if m.startswith(('tensorboard', 'google.protobuf'))]"
    )
    env = {**os.environ, "CLEANRL_SCALAR_CACHE": str(tmp_path / "cache"), "PYTHONPATH": str(REPO / "scripts")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_refresh_extends_without_bumping_generation(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=float("nan")))
    scalar_run = runs.RunScalars(run_dir, tags={"a"})
    scalar_run.series("a")
    assert scalar_run.refresh() is False
    append(run_dir, FILE_A, scalars(2, a=2.0))
    assert scalar_run.refresh() is False
    assert scalar_run.generation == 0
    assert scalar_run.series("a")[0].tolist() == [1, 2]


def test_refresh_reports_a_restart_as_rebuilt(runs, run_dir):
    append(run_dir, FILE_A, VERSION, scalars(1, a=1.0), scalars(2, a=2.0))
    scalar_run = runs.RunScalars(run_dir, tags={"a"})
    scalar_run.series("a")
    append(run_dir, FILE_A, start(2), scalars(2, a=9.0))
    assert scalar_run.refresh() is True
    assert scalar_run.generation == 1
    assert scalar_run.series("a")[1].tolist() == [1.0, 9.0]


def test_watch_status_survives_a_growing_log_with_a_torn_tail(runs, run_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    watch_run = importlib.import_module("watch_run")
    append(run_dir, FILE_A, VERSION, scalars(1000, **{TAG: 5.0, "charts/SPS": 100.0}))
    with open(run_dir / FILE_A, "ab") as f:
        f.write(record(scalars(2000, **{TAG: 7.0}))[:10])
    step, _, line = watch_run.status_line(run_dir)
    assert step == 1000 and "sps=100" in line
    with open(run_dir / FILE_A, "ab") as f:
        f.write(record(scalars(2000, **{TAG: 7.0}))[10:])
    assert watch_run.status_line(run_dir)[0] == 2000


def test_autocull_curves_follow_growth_and_restart_through_a_torn_tail(runs, run_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    autocull = importlib.import_module("autocull")
    cache = autocull.CurveCache()
    append(run_dir, FILE_A, VERSION, *[scalars(step, **{TAG: float(step)}) for step in range(1, 6)])
    assert autocull.RunView(run_dir, 100, cache).max_step == 5
    with open(run_dir / FILE_A, "ab") as f:
        f.write(record(scalars(6, **{TAG: 6.0}))[:5])
    assert autocull.RunView(run_dir, 100, cache).max_step == 5
    with open(run_dir / FILE_A, "ab") as f:
        f.write(record(scalars(6, **{TAG: 6.0}))[5:])
    assert autocull.RunView(run_dir, 100, cache).max_step == 6
    generation = cache.scalars(run_dir).generation
    append(run_dir, FILE_A, start(3), scalars(3, **{TAG: 30.0}))
    view = autocull.RunView(run_dir, 100, cache)
    assert view.max_step == 3 and cache.scalars(run_dir).generation == generation + 1


def test_find_runs_does_not_stat_names_that_cannot_match(runs, tmp_path, monkeypatch):
    (tmp_path / "wanted_run").mkdir()
    (tmp_path / "wanted_file").write_text("")
    (tmp_path / "other").mkdir()
    checked = []
    original = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: checked.append(self.name) or original(self))
    assert [d.name for d in runs.find_runs([tmp_path], ["wanted"])] == ["wanted_run"]
    assert sorted(checked) == ["wanted_file", "wanted_run"]
