"""Shared helpers for TensorBoard run analysis tools (score_runs.py, tb.py).

Centralizes the bits that were previously hand-written over and over:
  - run-dir discovery / globbing from a name pattern
  - loading scalar series through a persistent per-run cache (see below)
  - human-readable step parsing ("500k", "1M", "1000000")
  - windowed-mean of a scalar tag around a target step

Run dirs follow the CleanRL convention:
    runs/{env_id}__{exp_name}__{seed}__{timestamp}/
each containing a tfevents file with scalar tags.
"""
from __future__ import annotations

import array
import datetime as dt
import hashlib
import json
import os
import struct
import tempfile
import time
import zlib
from pathlib import Path

# NumPy's import spawns one OpenBLAS thread per core: on 24 cores measured ~0.15-0.6 s of
# sys CPU per process, about half a whole cached scan, for a pool these tools never use.
# Only effective when this module is imported before NumPy, so the CLIs import it first.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

# Default episodic-return tag, shared everywhere.
RETURN_TAG = "charts/episodic_return"


# --------------------------------------------------------------------------- #
# Run-dir discovery
# --------------------------------------------------------------------------- #
def run_timestamp(run_dir: Path) -> float | None:
    """Return trailing run timestamp from 'env__variant__seed__timestamp'."""
    try:
        return float(run_dir.name.rsplit("__", 1)[1])
    except (IndexError, ValueError):
        return None


def last_active(run_dir: Path) -> float:
    """Wall-clock mtime (epoch secs) of the newest tfevents file in a run dir.

    A run still being written has a recent mtime; this is how `live` decides
    liveness without tracking PIDs. Returns 0.0 if no event files are found.

    Tolerates files that disappear between the listing and the stat: archiving a run
    (`mv runs/<x> runs/_dead/`) while another process walks `runs/` is routine here, and the
    raised FileNotFoundError propagated all the way out of autocull's supervisor loop.
    """
    files = list(run_dir.glob("events.out.tfevents.*")) or [
        f for f in run_dir.rglob("*") if f.is_file()
    ]
    mtimes = []
    for f in files:
        try:
            mtimes.append(f.stat().st_mtime)
        except OSError:
            continue
    return max(mtimes, default=0.0)


def parse_run_name(dirname: str) -> tuple[str, str]:
    """Parse 'env__variant__seed__timestamp' into (env, variant)."""
    parts = dirname.split("__")
    if len(parts) >= 2:
        return parts[0], parts[1]
    return "", dirname


def find_runs(
    runs_dirs: list[Path],
    patterns: list[str],
    env_filter: str | None = None,
    before: float | None = None,
) -> list[Path]:
    """Find run directories matching any substring pattern across dirs.

    A pattern may match MULTIPLE run dirs (different timestamps/seeds); all
    matches are returned sorted by directory name (callers may dedupe).
    """
    matched = []
    for runs_dir in runs_dirs:
        if not runs_dir.exists():
            continue
        for d in sorted(runs_dir.iterdir()):
            name = d.name
            if env_filter and env_filter not in name:
                continue
            if before is not None:
                started = run_timestamp(d)
                if started is None or started >= before:
                    continue
            # The stat comes last: runs/ holds thousands of dirs and few ever match.
            if any(p in name for p in patterns) and d.is_dir():
                matched.append(d)
    return matched


def latest_per_variant(run_dirs: list[Path]) -> list[Path]:
    """Collapse multiple matching dirs to the latest run per (env, variant).

    When a pattern matches several timestamps for the same variant, keep the
    one with the largest trailing timestamp (most recent run).
    """
    best: dict[tuple[str, str], tuple[float, Path]] = {}
    for d in run_dirs:
        key = parse_run_name(d.name)
        ts = run_timestamp(d) or 0.0
        if key not in best or ts > best[key][0]:
            best[key] = (ts, d)
    # Preserve a stable, name-sorted order.
    return [d for _, d in sorted((v for v in best.values()), key=lambda x: x[1].name)]


# --------------------------------------------------------------------------- #
# Scalar loading (persistent per-run cache over a fast tfevents reader)
#
# Reading a log through TensorBoard costs ~1.4 CPU-s per run, nearly all of it
# per-record Python: a byte-at-a-time CRC32C in its TF stub, buffered reads and
# accumulator dispatch. So finished runs are parsed once, and live runs only for
# their appended bytes, into one cache file per run holding every simple_value
# tag. A hit costs a directory scan and one small read, and needs no TensorBoard
# import. The semantics reproduced from a fresh EventAccumulator.Reload():
#   - files are read in sorted order; a torn or CRC-failing record ends that file
#     (a later file is still read), and is retried when a live file grows
#   - file_version >= 2: SessionLog.START purges every tag at steps >= its step
#   - otherwise: an out-of-order summary purges its own tags the same way
# Only records with the exact layout SummaryWriter gives a single scalar take the
# fast path; anything else goes through the real protobuf.
#
# Known limits, all needing a log rewritten rather than appended to: a replacement
# with the same size and mtime is not noticed, nor is one that grows and keeps the
# bytes just before the resume point, nor a file added with the directory's mtime
# then restored. Delete the entry (or .cache/tfevents_scalars) after such surgery.
# --------------------------------------------------------------------------- #
_CACHE_ENV = "CLEANRL_SCALAR_CACHE"
_CACHE_MAGIC = b"RUNSCAL1"
_CACHE_SCHEMA = 1  # Bump when the header changes: an older entry is then a plain miss.
_STALE_TMP_SECONDS = 86_400
_CACHE_PREFIX = struct.Struct("<8sII")  # magic, crc32 of the rest, header length
_FINGERPRINT_BYTES = 32  # Consumed tail compared on resume, to catch a replaced file.
_FILE_VERSION_2 = b"\x1a\x0dbrain.Event:2"
_RECORD_LENGTH = struct.Struct("<Q").unpack_from
_DIR_MTIME_SETTLE_NS = 2_000_000_000
_LONG_RECORD = 4096  # Beyond this, NumPy per-byte overhead exceeds a Python loop's.


def _cache_path(run_dir: Path) -> Path:
    # Hashed on the full path: the same run name can exist under several roots, and
    # a run name plus any suffix can exceed the filesystem's name limit.
    override = os.environ.get(_CACHE_ENV)
    root = Path(override) if override else Path(__file__).resolve().parents[1] / ".cache" / "tfevents_scalars"
    return root / f"{hashlib.sha1(os.path.abspath(run_dir).encode()).hexdigest()}.scalars"


def _crc_table() -> np.ndarray:
    table = np.arange(256, dtype=np.uint32)
    for _ in range(8):
        table = (table >> 1) ^ (0x82F63B78 * (table & 1))
    return table.astype(np.uint32)


_CRC_TABLE = _crc_table()


def _masked_crc32c(data: np.ndarray, offsets: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """TFRecord masked CRC32C of many byte ranges of `data`, one vectorized byte at a time.

    Ranges sorted longest first let each pass work on a shrinking prefix, so the cost
    is one array operation per byte of the longest range, not per record.
    """
    order = np.argsort(-lengths, kind="stable")
    offs, lens = offsets[order], lengths[order]
    crc = np.full(offs.size, 0xFFFFFFFF, dtype=np.uint32)
    table = _CRC_TABLE
    n_long = int(np.searchsorted(-lens, -_LONG_RECORD, side="left"))
    py_table = table.tolist()
    for i in range(n_long):
        state = 0xFFFFFFFF
        for byte in data[offs[i]:offs[i] + lens[i]].tobytes():
            state = py_table[(state ^ byte) & 0xFF] ^ (state >> 8)
        crc[i] = state
    if n_long < offs.size:
        short_lens = lens[n_long:]
        active = np.searchsorted(-short_lens, -np.arange(int(short_lens[0])), side="left") + n_long
        for i, k in enumerate(active.tolist()):
            state = crc[n_long:k]
            state[:] = table[(state ^ data[offs[n_long:k] + i]) & 0xFF] ^ (state >> 8)
    crc ^= 0xFFFFFFFF
    masked = ((crc >> 15) | (crc << 17)) + 0xA282EAD8
    out = np.empty_like(masked)
    out[order] = masked
    return out


def _valid_records(buf: bytes) -> tuple[list[int], list[int]]:
    """Frame `buf` into TFRecords; return (starts, lengths) up to the first bad one.

    Framing trusts lengths before their CRCs are checked. That is safe: the batched
    check that follows discards everything from the first bad record on, however the
    garbage after it happened to frame.
    """
    starts, lengths = [], []
    pos, size = 0, len(buf)
    while size - pos >= 12:
        n = _RECORD_LENGTH(buf, pos)[0]
        stop = pos + n + 16
        if stop > size:
            break
        starts.append(pos)
        lengths.append(n)
        pos = stop
    if not starts:
        return starts, lengths
    data = np.frombuffer(buf, dtype=np.uint8)
    offs = np.array(starts, dtype=np.int64)
    lens = np.array(lengths, dtype=np.int64)

    def stored_crc(at: np.ndarray) -> np.ndarray:
        b = data[np.stack([at, at + 1, at + 2, at + 3])].astype(np.uint32)
        return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)

    good = _masked_crc32c(data, offs, np.full(offs.size, 8, dtype=np.int64)) == stored_crc(offs + 8)
    good &= _masked_crc32c(data, offs + 12, lens) == stored_crc(offs + 12 + lens)
    if not good.all():
        first_bad = int(np.argmin(good))
        return starts[:first_bad], lengths[:first_bad]
    return starts, lengths


class _ScalarLog:
    """The accumulator state a resumed read needs: scalar history plus purge state."""

    def __init__(self):
        self.base: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # tag -> (<i8 steps, <f4 values)
        self.pending: dict[str, tuple[array.array, array.array]] = {}
        self.file_version: float | None = None
        self.most_recent_step = -1

    def _appender(self, tag: str) -> tuple[array.array, array.array]:
        out = self.pending.get(tag)
        if out is None:
            out = self.pending[tag] = (array.array("q"), array.array("f"))
        return out

    def flush(self) -> None:
        for tag, (steps, vals) in self.pending.items():
            new_steps = np.frombuffer(steps, dtype=np.int64)
            new_vals = np.frombuffer(vals, dtype=np.float32)
            old = self.base.get(tag)
            self.base[tag] = (
                (new_steps, new_vals) if old is None
                else (np.concatenate([old[0], new_steps]), np.concatenate([old[1], new_vals]))
            )
        self.pending = {}

    def _purge(self, step: int, tags=None) -> None:
        self.flush()
        for tag in self.base if tags is None else tags:
            if tag in self.base:
                steps, vals = self.base[tag]
                keep = steps < step
                self.base[tag] = (steps[keep], vals[keep])

    def apply_event(self, event) -> None:
        """Process one parsed Event, as EventAccumulator._ProcessEvent does for scalars."""
        if event.HasField("file_version"):
            try:
                self.file_version = float(event.file_version.split("brain.Event:")[-1])
            except ValueError:
                self.file_version = -1
        if self.file_version and self.file_version >= 2:
            # event_pb2.SessionLog.START == 1
            if event.HasField("session_log") and event.session_log.status == 1:
                self._purge(event.step)
        elif event.step < self.most_recent_step and event.HasField("summary"):
            purged = [value.tag for value in event.summary.value]
            # Reservoir.FilterItems tests its key for truthiness: an empty tag means every tag.
            self._purge(event.step, None if "" in purged else purged)
        else:
            self.most_recent_step = event.step
        if event.HasField("summary"):
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    steps, vals = self._appender(value.tag)
                    steps.append(event.step)
                    vals.append(value.simple_value)

    def apply_records(self, buf: bytes, starts: list[int], lengths: list[int]) -> None:
        """Replay framed records: the hot loop of a cold scan."""
        appenders: dict[bytes, tuple] = {}  # Raw tag -> bound appends; reset by a purge's flush.
        for start, n in zip(starts, lengths):
            p = start + 12
            end = p + n
            if self.file_version is not None and self.file_version >= 2 and n > 18 and buf[p] == 0x09 and buf[p + 9] == 0x10:
                # 09 wall_time:8  10 step:varint  2a L [ 0a L [ 0a L tag  15 value:4 ] ]
                q = p + 11
                step = buf[q - 1]
                if step >= 0x80:
                    step &= 0x7F
                    shift = 7
                    while shift < 63 and q < end:
                        byte = buf[q]
                        q += 1
                        step |= (byte & 0x7F) << shift
                        shift += 7
                        if byte < 0x80:
                            break
                    else:
                        q = end  # Unterminated, or a 10-byte (negative) step: not the fast shape.
                # Single-byte lengths only: the outer is < 0x80 and the inner two are smaller,
                # as the sum check enforces. A CRC-valid malformed varint goes to protobuf.
                if q + 6 < end and buf[q] == 0x2A and buf[q + 1] < 0x80 and buf[q + 2] == 0x0A and buf[q + 4] == 0x0A:
                    tag_len = buf[q + 5]
                    value_at = q + 6 + tag_len
                    if (
                        buf[q + 1] == end - q - 2 and buf[q + 3] == end - q - 4
                        and value_at + 5 == end and buf[value_at] == 0x15
                    ):
                        raw_tag = buf[q + 6:value_at]
                        slot = appenders.get(raw_tag)
                        if slot is None:
                            try:
                                steps, vals = self._appender(raw_tag.decode())
                            except UnicodeDecodeError:
                                self.apply_event(_parse_event(buf[p:end]))
                                continue
                            slot = appenders[raw_tag] = (steps.append, vals.frombytes)
                        slot[0](step)
                        slot[1](buf[value_at + 1:end])
                        continue
            elif n == 24 and buf[p] == 0x09 and buf.startswith(_FILE_VERSION_2, p + 9):
                self.file_version = 2.0
                continue
            pending_before = self.pending
            self.apply_event(_parse_event(buf[p:end]))
            if self.pending is not pending_before:
                appenders = {}  # A purge flushed the arrays those bound appends write to.


def _parse_event(record: bytes):
    # Deferred: non-scalar records are rare, and most invocations never reach one.
    from tensorboard.compat.proto.event_pb2 import Event

    return Event.FromString(record)


def _directory_deleted(run_dir: Path) -> Exception:
    # Archiving a run while another process walks runs/ is routine; callers have
    # always seen TensorBoard's exception type for it.
    from tensorboard.backend.event_processing.directory_watcher import DirectoryDeletedError

    return DirectoryDeletedError(f"Directory {run_dir} has been permanently deleted")


def _list_event_files(run_dir: Path) -> list[tuple[str, int, int]]:
    """(name, size, mtime_ns) of the event files TensorBoard would load, in its order."""
    try:
        entries = list(os.scandir(run_dir))
    except FileNotFoundError:
        raise _directory_deleted(run_dir) from None
    files = []
    for entry in entries:
        if "tfevents" in entry.name and not entry.name.endswith(".profile-empty"):
            try:
                stat = entry.stat()
            except FileNotFoundError:
                continue
            files.append((entry.name, stat.st_size, stat.st_mtime_ns))
    files.sort()
    return files


def _current_files(run_dir: Path, header: dict | None) -> tuple[int | None, list[tuple[str, int, int]]]:
    """(trustworthy directory mtime or None, current event files) for a run.

    Appends do not touch a directory's mtime; adding a file does. So an unchanged
    mtime lets a hit stat the known files instead of listing the directory, which
    on this btrfs is what blocks under load (measured over 95 runs: 47-601 ms for
    the listings against ~1 ms for the stats).

    Timestamps are coarser than the operations they order, so a file created just
    after the listing could leave the mtime unchanged. An mtime only counts once it
    is comfortably in the past, as with git's racy-clean index entries.
    """
    try:
        mtime_ns = os.stat(run_dir).st_mtime_ns
    except FileNotFoundError:
        raise _directory_deleted(run_dir) from None
    trusted = mtime_ns if time.time_ns() - mtime_ns > _DIR_MTIME_SETTLE_NS else None
    if header is not None and trusted is not None and header["dir_mtime_ns"] == trusted:
        try:
            return trusted, [
                (name, stat.st_size, stat.st_mtime_ns)
                for name, stat in ((f[0], os.stat(run_dir / f[0])) for f in header["files"])
            ]
        except FileNotFoundError:
            pass  # Removed without the mtime saying so (a replaced dir, say): list it.
    return trusted, _list_event_files(run_dir)


def _read_cache(path: Path) -> tuple[dict, bytes] | None:
    """(header, whole file) of an intact cache entry, else None."""
    try:
        blob = path.read_bytes()
        magic, crc, header_len = _CACHE_PREFIX.unpack_from(blob)
        if magic != _CACHE_MAGIC or zlib.crc32(memoryview(blob)[_CACHE_PREFIX.size - 4:]) != crc:
            return None
        header = json.loads(blob[_CACHE_PREFIX.size:_CACHE_PREFIX.size + header_len])
        return (header, blob) if isinstance(header, dict) and header.get("schema") == _CACHE_SCHEMA else None
    except (OSError, struct.error, ValueError):
        return None


def _write_cache(path: Path, files: list[list], log: _ScalarLog, dir_mtime_ns: int | None) -> None:
    """Atomically replace one entry; concurrent readers see the old file or the new one.

    Racing writers each publish a complete, self-consistent snapshot, so whichever
    lands last is at worst behind the logs and gets resumed on the next read. The
    cache is an optimization: failing to write it must not fail the analysis.
    """
    blobs: list[bytes] = []
    offsets: dict[bytes, int] = {}  # Tags logged together share one steps array on disk.
    size = 0

    def place(raw: bytes) -> int:
        nonlocal size
        at = offsets.get(raw)
        if at is None:
            at = offsets[raw] = size
            blobs.append(raw)
            size += len(raw)
        return at

    tags = {
        tag: [int(steps.size), place(steps.tobytes()), place(vals.tobytes())]
        for tag, (steps, vals) in log.base.items()
    }
    header = json.dumps({
        "schema": _CACHE_SCHEMA, "files": files, "dir_mtime_ns": dir_mtime_ns, "file_version": log.file_version,
        "most_recent_step": log.most_recent_step, "tags": tags,
    }).encode()
    length = struct.pack("<I", len(header))
    crc = zlib.crc32(length)
    for chunk in (header, *blobs):
        crc = zlib.crc32(chunk, crc)
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _sweep_stale_tmp(path.parent)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(struct.pack("<8sI", _CACHE_MAGIC, crc) + length)
            f.write(header)
            f.writelines(blobs)
        os.replace(tmp, path)
        tmp = None
    except OSError:
        pass
    finally:  # Also on Ctrl-C.
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


_tmp_swept = False


def _sweep_stale_tmp(root: Path) -> None:
    """Once per process, drop temp files a killed writer left; `finally` cannot cover SIGKILL."""
    global _tmp_swept
    if _tmp_swept:
        return
    _tmp_swept = True
    cutoff = time.time() - _STALE_TMP_SECONDS
    for entry in os.scandir(root):
        if entry.name.endswith(".tmp"):
            try:
                if entry.stat().st_mtime < cutoff:
                    os.unlink(entry.path)
            except OSError:
                pass


def _resume_point(run_dir: Path, current: list[tuple[str, int, int]], cached: list[list]) -> tuple[int, int] | None:
    """(file index, byte offset) to continue reading from, or None to rebuild the entry.

    Only the last cached file may have grown, and only by appending. A fresh read
    interleaves anything else differently (or sees data the entry does not reflect).
    """
    if not cached or len(cached) > len(current):
        return None
    last = len(cached) - 1
    for i, (name, size, mtime_ns, _, _) in enumerate(cached):
        if current[i][0] != name:
            return None
        if i != last and current[i][1:] != (size, mtime_ns):
            return None
    name, size, mtime_ns, consumed, tail = cached[last]
    if current[last][1:] == (size, mtime_ns):
        return last + 1, 0
    if current[last][1] <= size:
        return None
    expected = bytes.fromhex(tail)
    try:
        with open(run_dir / name, "rb") as f:
            f.seek(consumed - len(expected))
            if f.read(len(expected)) != expected:
                return None
    except OSError:
        return None
    return last, consumed


def _read_event_files(run_dir: Path, files: list[tuple[str, int, int]], offset: int, log: _ScalarLog) -> list[list] | None:
    """Replay `files` into `log`, the first from `offset`. Returns cache entries, None if cut short."""
    entries = []
    for name, size, mtime_ns in files:
        # The stat predates this read, so bytes appended since only look "new" next time.
        prefix_at = max(0, offset - _FINGERPRINT_BYTES)
        try:
            with open(run_dir / name, "rb") as f:
                f.seek(prefix_at)
                prefix = f.read(offset - prefix_at)
                buf = f.read()
        except FileNotFoundError:
            if not run_dir.exists():
                raise _directory_deleted(run_dir) from None
            return None
        starts, lengths = _valid_records(buf)
        log.apply_records(buf, starts, lengths)
        consumed = starts[-1] + lengths[-1] + 16 if starts else 0
        tail = (prefix + buf[max(0, consumed - _FINGERPRINT_BYTES):consumed])[-_FINGERPRINT_BYTES:]
        entries.append([name, size, mtime_ns, offset + consumed, tail.hex()])
        offset = 0
    return entries


def load_scalars(run_dir: Path, tags: set[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Scalar history of a run as {tag: (int64 steps, float64 values)}, fresh as of now.

    Equivalent to a fresh EventAccumulator.Reload() restricted to `tags` (None: all),
    including tags left present-but-empty by a purge. Reads only what the cache lacks.
    Holds no state between calls, so callers retain just the tags they asked for.
    """
    cache_path = _cache_path(run_dir)
    cached = _read_cache(cache_path)
    dir_mtime_ns, current = _current_files(run_dir, None if cached is None else cached[0])
    resume = None if cached is None else _resume_point(run_dir, current, cached[0]["files"])
    log = _ScalarLog()
    kept: list[list] = []
    first, offset = 0, 0
    if resume is not None:
        header, blob = cached
        first, offset = resume
        kept = header["files"][:first]
        log.file_version = header["file_version"]
        log.most_recent_step = header["most_recent_step"]
        data_at = _CACHE_PREFIX.size + _CACHE_PREFIX.unpack_from(blob)[2]
        for tag, (n, steps_at, vals_at) in header["tags"].items():
            log.base[tag] = (
                np.frombuffer(blob, dtype="<i8", count=n, offset=data_at + steps_at),
                np.frombuffer(blob, dtype="<f4", count=n, offset=data_at + vals_at),
            )
        if first == len(current) and header["dir_mtime_ns"] == dir_mtime_ns:
            return _select(log, tags)
    entries = _read_event_files(run_dir, current[first:], offset, log)
    log.flush()
    if entries is not None and current:
        _write_cache(cache_path, kept + entries, log, dir_mtime_ns)
    return _select(log, tags)


def _select(log: _ScalarLog, tags: set[str] | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        tag: (steps.astype(np.int64), vals.astype(np.float64))
        for tag, (steps, vals) in log.base.items()
        if tags is None or tag in tags
    }


class RunScalars:
    """Scalar accessor for one run, optionally retaining only requested tags.

    Keeps exact TensorBoard scalar history as NumPy series. Callers processing many
    runs should reduce each accessor to results before moving on.
    """

    def __init__(self, run_dir: Path, tags: set[str] | None = None):
        self.run_dir = run_dir
        self.env, self.variant = parse_run_name(run_dir.name)
        self._selected = tags
        self._scalars = load_scalars(run_dir, tags)
        self._tags = set(self._scalars)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Incremented by refresh() whenever a handed-out series changed its prefix.
        self.generation = 0

    @property
    def tags(self) -> set[str]:
        return self._tags

    def refresh(self) -> bool:
        """Bring every series handed out so far up to date with the event files.

        Loading is incremental (see load_scalars), so a long-lived watcher pays for
        new records only. Series not yet requested are left alone until first use.

        A run restart (SessionLog.START or an out-of-order step) purges events past
        the restart step, so "more events than before" does not imply "the old prefix
        is intact". A series whose handed-out prefix changed counts as rebuilt and
        bumps `generation`, so derived state (an EMA extended from a prefix, say)
        knows it can no longer trust its prefix. Returns True when any was rebuilt.
        """
        self._scalars = load_scalars(self.run_dir, self._selected)
        self._tags = set(self._scalars)
        rebuilt = False
        for tag, (steps, vals) in self._cache.items():
            new_steps, new_vals = self._stored(tag)
            n = steps.size
            # NaN-tolerant: a run whose values are non-finite must not look misaligned
            # (and force a full rebuild) on every refresh.
            if not (
                new_steps.size >= n
                and np.array_equal(new_steps[:n], steps)
                and np.array_equal(new_vals[:n], vals, equal_nan=True)
            ):
                rebuilt = True
            self._cache[tag] = (new_steps, new_vals)
        if rebuilt:
            self.generation += 1
        return rebuilt

    def _stored(self, tag: str) -> tuple[np.ndarray, np.ndarray]:
        out = self._scalars.get(tag)
        if out is None:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
        return out

    def series(self, tag: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (steps, values) arrays for a tag, empty arrays if absent."""
        out = self._cache.get(tag)
        if out is None:
            out = self._cache[tag] = self._stored(tag)
        return out

    def max_step(self, tag: str = RETURN_TAG) -> int:
        steps, _ = self.series(tag)
        return int(steps[-1]) if steps.size else 0

    def latest(self, tag: str) -> float | None:
        """Latest (last-by-step) value of a tag, or None if absent/empty."""
        steps, vals = self.series(tag)
        return float(vals[-1]) if vals.size else None

    def first(self, tag: str) -> float | None:
        """First value of a tag, or None if absent/empty."""
        _, vals = self.series(tag)
        return float(vals[0]) if vals.size else None

    def value_near(self, tag: str, step: int) -> float | None:
        """Latest value of a tag at-or-before `step`; nearest if all later."""
        steps, vals = self.series(tag)
        if not steps.size:
            return None
        idx = np.searchsorted(steps, step, side="right") - 1
        if idx < 0:
            idx = 0  # all recorded steps are after the target; use the first.
        return float(vals[idx])

    def window_mean(self, tag: str, step: int, window: int) -> float | None:
        """Mean of a tag over [step-window, step+window].

        Falls back to the single value nearest `step` if no samples land in the
        window (e.g. sparse logging or a step beyond the run's data).
        """
        steps, vals = self.series(tag)
        if not steps.size:
            return None
        lo, hi = step - window, step + window
        mask = (steps >= lo) & (steps <= hi)
        if mask.any():
            return float(np.mean(vals[mask]))
        return self.value_near(tag, step)

    def window_stats(self, tag: str, step: int, window: int) -> tuple[float, float, int] | None:
        """(mean, ci95, n) of a tag over [step-window, step+window].

        Exposes the SAMPLE COUNT so a cell backed by three episodes cannot look
        identical to one backed by a hundred. ``n == 0`` means the value came
        from the nearest-sample fallback and is a point read, not an average.
        """
        steps, vals = self.series(tag)
        if not steps.size:
            return None
        mask = (steps >= step - window) & (steps <= step + window)
        n = int(mask.sum())
        if n == 0:
            near = self.value_near(tag, step)
            return None if near is None else (near, float("nan"), 0)
        sel = vals[mask]
        ci = (1.96 * float(np.std(sel, ddof=1)) / np.sqrt(n)) if n > 1 else float("nan")
        return float(np.mean(sel)), ci, n


def load_run(run_dir: Path) -> RunScalars:
    return RunScalars(run_dir)


# --------------------------------------------------------------------------- #
# Step-string parsing
# --------------------------------------------------------------------------- #
_SUFFIX = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def parse_step(text: str) -> int:
    """Parse a human-readable step like '500k', '1M', '2.5m', '1000000'."""
    s = str(text).strip().lower().replace("_", "").replace(",", "")
    if not s:
        raise ValueError("empty step string")
    if s[-1] in _SUFFIX:
        return int(round(float(s[:-1]) * _SUFFIX[s[-1]]))
    return int(round(float(s)))


def parse_steps(text: str) -> list[int]:
    """Parse a comma-separated list of step strings into ints."""
    return [parse_step(p) for p in text.split(",") if p.strip()]


def fmt_step(step: int) -> str:
    """Compact human label for a step count (e.g. 1500000 -> '1.5M')."""
    for suffix, scale in (("B", 1_000_000_000), ("M", 1_000_000), ("k", 1_000)):
        if abs(step) >= scale:
            v = step / scale
            return f"{v:.0f}{suffix}" if v == int(v) else f"{v:.1f}{suffix}"
    return str(step)


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
def parse_cutoff(value: str) -> float:
    """Parse a --before cutoff as epoch seconds or ISO local date/datetime."""
    try:
        return float(value)
    except ValueError:
        pass
    text = value.strip()
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            "cutoff must be an epoch timestamp or ISO date/datetime "
            "(for example 1780625004 or 2026-06-04T18:00:00)"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.datetime.now().astimezone().tzinfo)
    return parsed.timestamp()
