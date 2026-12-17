"""Small operational progress records, separate from validated scientific results."""

from collections import deque
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import threading
import time
import uuid

from .store import IntegrityError, StopRequested, locked


def process_memory():
    """Parent process only. No scheduler queries or worker polling."""
    current = None
    if sys.platform.startswith("linux"):
        try:
            current = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    return {"rss_bytes": current, "peak_rss_bytes": max(current or 0, peak_bytes)}


def validate_progress_config(*, total=None, unit="items", interval_seconds=15, stale_seconds=300):
    if total is not None and (type(total) is not int or total < 0):
        raise ValueError("progress total must be a nonnegative integer or null when unknown")
    if not isinstance(unit, str) or not unit.strip() or len(unit) > 128:
        raise ValueError("progress unit must be a nonempty label up to 128 characters")
    for value in (interval_seconds, stale_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("progress intervals must be finite and positive")
    if stale_seconds < interval_seconds:
        raise ValueError("stale_seconds must be at least interval_seconds")


class Progress:
    """Report from the owning parent after saving/validating each item.

    Counts reset each session. Reused items must be validated and reported again.
    A heartbeat proves the reporter ran, not that a model request made progress.
    """

    def __init__(self, run, *, total=None, unit="items", interval_seconds=15, stale_seconds=300):
        validate_progress_config(total=total, unit=unit, interval_seconds=interval_seconds, stale_seconds=stale_seconds)
        self.run = run
        self.total, self.unit = total, unit
        self.interval, self.stale = interval_seconds, stale_seconds
        self._mutex = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._ownership = None
        self._error = None
        self._counts = dict(processed=0, usable=0, failed=0, unjudged=0, reused=0)
        self._samples = deque(maxlen=256)
        self._state = "running"

    def __enter__(self):
        if self._ownership is not None or hasattr(self, "_session"):
            raise RuntimeError("use a new progress reporter for each session")
        self.run._require_owner()
        self.run.check(reserve_bytes=8192, reserve_files=2)
        self._ownership = locked(self.run.control / "progress-owner.lock", blocking=False)
        try:
            self._ownership.__enter__()
            self._pid = os.getpid()
            self._session = uuid.uuid4().hex
            self._started = self._last_progress = time.time()
            self._samples.append((time.monotonic(), 0))
            self._publish()
            self._thread = threading.Thread(target=self._heartbeat, name="research-progress", daemon=True)
            self._thread.start()
            return self
        except BaseException:
            self._ownership.__exit__(None, None, None)
            self._ownership = None
            raise

    def _heartbeat(self):
        while not self._stop.wait(self.interval):
            try:
                self._publish()
            except BaseException as error:
                self._error = error
                return

    def advance(self, count=1, *, outcome="usable", reused=False):
        if self._ownership is None or os.getpid() != self._pid:
            raise RuntimeError("only the active parent reporter may record progress")
        if self._error:
            raise RuntimeError("progress record could not be written") from self._error
        if type(count) is not int or count <= 0 or outcome not in {"usable", "failed", "unjudged"} or type(reused) is not bool:
            raise ValueError("declare a positive item count and usable/failed/unjudged outcome")
        with self._mutex:
            if self.total is not None and self._counts["processed"] + count > self.total:
                raise ValueError("reported progress exceeds declared total")
            self._counts["processed"] += count
            self._counts[outcome] += count
            self._counts["reused"] += count if reused else 0
            self._last_progress = time.time()
            self._samples.append((time.monotonic(), self._counts["processed"] - self._counts["reused"]))
            # The heartbeat coalesces frequent item updates into bounded small writes.

    def _publish(self):
        self.run._require_owner()
        with self._mutex:
            now, monotonic = time.time(), time.monotonic()
            while len(self._samples) > 1 and monotonic - self._samples[0][0] > 300:
                self._samples.popleft()
            elapsed = monotonic - self._samples[0][0]
            fresh = self._counts["processed"] - self._counts["reused"] - self._samples[0][1]
            rate = fresh / elapsed if elapsed > 0 and fresh > 0 else None
            state = self._state
            if state == "running" and (self.run.stopped or (self.run.root / "STOP").exists()):
                state = "stop_requested"
            row = dict(schema=1, run_id=self.run.run_id, session_id=self._session,
                       pid=self._pid, host=platform.node(),
                       job_id=os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID"),
                       state=state, unit=self.unit, total=self.total, reported=dict(self._counts),
                       session_started_at=self._started, heartbeat_at=now, progress_at=self._last_progress,
                       stale_seconds=self.stale, rate_items_per_second=rate,
                       rate_basis="fresh processed items in this session, recent <=300 seconds; excludes reuse",
                       parent_memory=process_memory(), storage=self.run.growth.snapshot, counts_verified=False)
            self.run._persist_json(self.run.control / "progress.json", row)

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._state = ("stopped" if self.run.stopped or (self.run.root / "STOP").exists() or
                       exc_type and issubclass(exc_type, StopRequested) else
                       "failed" if exc_type else "exited")
        try:
            try:
                self._publish()
            except Exception as error:
                if exc is None:
                    raise
                exc.add_note(f"final progress record could not be written: {error}")
            if self._error and exc_type is None:
                raise RuntimeError("progress reporter failed") from self._error
        finally:
            self._ownership.__exit__(exc_type, exc, traceback)
            self._ownership = None


def read_progress(root, *, now=None, stale_seconds=None):
    """Read small metadata only; never scan item files or claim receipt validation."""
    def small_json(path):
        if path.is_symlink():
            raise IntegrityError("symlink progress metadata")
        with path.open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("monitoring metadata exceeds 64 KiB; use an allocation for full validation")
        return json.loads(data)

    root = Path(root)
    path = root / ".runtime" / "progress.json"
    if not path.exists():
        return dict(monitoring_status="missing", counts_verified=False, eta_seconds=None)
    try:
        row = small_json(path)
        identity = small_json(root / ".runtime" / "identity.json")
        if row.get("schema") != 1 or row.get("run_id") != identity["run_id"]:
            raise ValueError("progress identity differs")
        validate_progress_config(total=row["total"], unit=row["unit"], interval_seconds=row["stale_seconds"],
                                 stale_seconds=row["stale_seconds"])
        counts = row["reported"]
        if (any(type(counts[key]) is not int or counts[key] < 0 for key in ("processed", "usable", "failed", "unjudged", "reused")) or
                counts["usable"] + counts["failed"] + counts["unjudged"] != counts["processed"] or counts["reused"] > counts["processed"] or
                row["total"] is not None and counts["processed"] > row["total"]):
            raise ValueError("invalid progress counts")
        threshold = row["stale_seconds"] if stale_seconds is None else stale_seconds
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("stale_seconds must be finite and positive")
        current = time.time() if now is None else now
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in
               (current, row["heartbeat_at"], row["progress_at"])):
            raise ValueError("progress timestamps must be finite")
        heartbeat_age, progress_age = current - row["heartbeat_at"], current - row["progress_at"]
        state = row["state"]
        if state not in {"running", "stop_requested", "stopped", "failed", "exited"}:
            raise ValueError("invalid reporter state")
        status = ("clock_skew" if min(heartbeat_age, progress_age) < -1 else
                  state if state != "running" else "stale_heartbeat" if heartbeat_age > threshold else
                  "no_recent_progress" if progress_age > threshold else "active")
        remaining = None if row["total"] is None else row["total"] - counts["processed"]
        rate = row["rate_items_per_second"]
        if rate is not None and (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
            raise ValueError("invalid recent throughput")
        return dict(row, monitoring_status=status, heartbeat_age_seconds=max(0, heartbeat_age),
                    progress_age_seconds=max(0, progress_age), remaining=remaining,
                    eta_seconds=remaining / rate if status == "active" and remaining is not None and rate else None,
                    eta_basis="recent fresh-item throughput; excludes queue, staging and result collection",
                    counts_verified=False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return dict(monitoring_status="invalid", error=str(error), counts_verified=False, eta_seconds=None)
