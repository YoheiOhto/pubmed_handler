"""Read-only estimates. A forecast is never a reservation or an admission waiver."""
import fcntl
import os
from pathlib import Path

from .storage import EXPERIMENT_FILES, checked_path
from .store import read_json


def forecast(base, *, tasks=None, retained=None, transient=None, parallel=None,
             smoke=None, retries=None, figures=None):
    """All counts are *additional*, including tasks that have not yet started."""
    base = Path(base).absolute()
    if base.resolve() != base or (base.exists() and not base.is_dir()):
        raise ValueError("expected a real experiment output directory")
    files, active = [], {}
    def fail(error):
        raise error
    for directory, dirs, names in (os.walk(base, onerror=fail) if base.exists() else ()):
        folder = Path(directory)
        files.extend(folder / n for n in names)
        files.extend(folder / n for n in dirs if (folder / n).is_symlink())
        if folder.name == ".runtime" and "owner.lock" in names:
            with checked_path(folder / "owner.lock", base=base).open("rb") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    cap = read_json(checked_path(folder / "storage.json", base=base)).get("max_files")
                    if type(cap) is not int or cap < 1:
                        raise ValueError("unknown active reservation")
                    active[folder.parent] = cap
    for path in files:
        for parent in path.parents:
            if parent in active:
                active[parent] = max(0, active[parent] - 1)
                break
    counts = dict(tasks=tasks, retained=retained, transient=transient, parallel=parallel,
                  smoke=smoke, retries=retries, figures=figures)
    if any(n is not None and (type(n) is not int or n < 0) for n in counts.values()) or parallel == 0:
        raise ValueError("invalid file forecast")
    result = dict(existing=len(files), active_headroom=sum(active.values()), limit=EXPERIMENT_FILES,
                  additional=counts, unknown=[k for k, n in counts.items() if n is None], status="unknown")
    if tasks is not None and retained is not None:
        minimum = len(files) + tasks * retained + sum(n or 0 for n in (smoke, retries, figures))
        result["minimum_final"] = minimum
        if minimum > EXPERIMENT_FILES:
            result["status"] = "aggregate"
    if result["unknown"]:
        return result
    peak = minimum + sum(active.values()) + min(parallel, tasks) * transient
    single = minimum + sum(active.values()) + min(1, tasks) * transient
    result.update(final=minimum, peak=peak, single=single,
                  status="aggregate" if minimum > EXPERIMENT_FILES else
                  "fits" if peak <= EXPERIMENT_FILES else
                  "reduce_parallelism" if single <= EXPERIMENT_FILES else "review_reservations")
    return result
