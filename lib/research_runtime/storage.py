"""Storage policy for runx jobs. No background services, model calls or network."""
from collections import deque
import fcntl
import gzip
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from .store import IntegrityError, StopRequested, read_json


DEFAULT_RUN_FILES = 32
EXPERIMENT_FILES = 512


def check_admission(base, root, limit):
    """Under the experiment lock, count existing files and reserve active writers' headroom."""
    def fail(error):
        raise error

    reserved = limit
    for directory, dirs, names in os.walk(base, onerror=fail):
        folder = Path(directory)
        if folder == root:
            dirs.clear()
            continue
        # Count aliases such as latest once, without walking their targets.
        reserved += sum((folder / d).is_symlink() for d in dirs)
        reserved += len(names)
        # Other writers own their run lock through completion. Overcount their
        # existing files conservatively rather than race an in-progress save.
        if folder.name == ".runtime" and "owner.lock" in names:
            try:
                fd = os.open(folder / "owner.lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
            except BlockingIOError:
                policy = checked_path(folder / "storage.json", base=base)
                cap = read_json(policy).get("max_files") if policy.exists() else None
                if type(cap) is not int or cap <= 0:
                    raise StopRequested("active writer without a file limit")
                reserved += cap
        if reserved > EXPERIMENT_FILES:
            raise StopRequested(f"experiment output file budget: {reserved} > {EXPERIMENT_FILES}")


def experiment_base(kind, environ=None):
    env = os.environ if environ is None else environ
    project, experiment = env.get("PROJECT_ROOT"), env.get("EXP_NAME")
    if not project and not experiment:
        return None
    if (not project or not Path(project).is_absolute() or not experiment
            or not re.fullmatch(r"[\w-]+", experiment) or kind not in ("outputs", "logs")):
        raise IntegrityError("invalid project or experiment for storage")
    project = Path(project).resolve(strict=True)
    base = project / kind
    if base.is_symlink():
        # Accept only the exact managed link to the main worktree.
        match = re.fullmatch(r"(.+)-exec([0-9]{4})-[a-f0-9]{40}", project.name)
        if not match or not experiment.startswith(match[2] + "_"):
            raise IntegrityError("unmanaged storage link")
        listing = subprocess.check_output(["git", "-C", str(project), "worktree", "list",
                                           "--porcelain", "-z"], timeout=10)
        main = Path(os.fsdecode(listing.split(b"\0", 1)[0].removeprefix(b"worktree ")))
        parent = main.parent.parent if main.parent.name == "github" else main.parent
        if (main.name != match[1] or main.resolve(strict=True) != main
                or project.parent not in (main.parent, parent / "research-worktrees" / main.name / "runs")
                or base.readlink() != main / kind or (main / kind).is_symlink()):
            raise IntegrityError("unexpected frozen storage owner")
        base = main / kind
    return base / experiment


def checked_path(path, kind="outputs", *, base=None):
    """Validate the actual path before creating parents or writing a file."""
    path = Path(path).absolute()
    if ".." in path.parts:
        raise IntegrityError("parent traversal in storage path")
    if base is None:
        base = experiment_base(kind)
    if base is not None:
        project = os.environ.get("PROJECT_ROOT")
        if project:
            alias = Path(project).resolve() / kind / base.name
            if alias != base and path.is_relative_to(alias) and alias.parent.resolve() == base.parent:
                path = base / path.relative_to(alias)
        if not path.is_relative_to(base) or path == base:
            raise IntegrityError(f"write must be below {kind}/{base.name}/")
    for component in (path, *path.parents):
        if component.is_symlink():
            raise IntegrityError(f"symlink in storage path: {component}")
    if path.is_file() and path.stat().st_nlink != 1:
        raise IntegrityError("refusing shared file for writing")
    return path


def local_storage(path):
    """Do not assume SQLite locks work on shared or unidentified mounts."""
    try:
        rows = Path("/proc/self/mountinfo").read_text().splitlines()
        mounts = {}
        for row in rows:
            before, after = row.split(" - ", 1)
            mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), before.split()[4])
            if path.is_relative_to(mount):
                mounts[len(mount)] = after.split()[0]
        return mounts[max(mounts)] in {"ext4", "ext3", "xfs", "btrfs", "tmpfs", "f2fs"}
    except (ValueError, OSError, IndexError):
        return False


class Growth:
    """Use existing quota scans, not a traversal for each progress query."""
    def __init__(self):
        self.samples = deque(maxlen=62)
        self.snapshot = {}
        self.last_warning = None

    def observe(self, root, files, size):
        now = time.monotonic()
        if (self.samples and now - self.samples[-1][0] < 1
                and files - self.samples[-1][1] < 1000 and size - self.samples[-1][2] < 1 << 30):
            return
        fs = os.statvfs(root)
        free = fs.f_bavail * fs.f_frsize
        inodes = fs.f_favail if fs.f_files else None
        row = dict(files=files, bytes=size, free_bytes=free, free_inodes=inodes)
        alerts = []
        while len(self.samples) > 1 and self.samples[1][0] <= now - 60:
            self.samples.popleft()
        if self.samples:
            start, count, total = self.samples[0]
            minutes = max(1, (now - start) / 60)
            row.update(delta_files=files-count, delta_bytes=size-total, seconds=round(now-start, 2))
            if files-count >= 1000 * minutes:
                alerts.append("file-growth")
            if size-total >= (1 << 30) * minutes:
                alerts.append("byte-growth")
        if free < 1 << 30 or (inodes is not None and inodes < 1000):
            alerts.append("low-space")
        self.samples.append((now, files, size))
        if alerts:
            if not self.last_warning or now - self.last_warning["time"] >= 300:
                print(f"storage warning {alerts}: files={files} bytes={size} free={free}", file=sys.stderr)
                self.last_warning = dict(time=now, at=time.time(), reasons=alerts)
        if self.last_warning:
            row["last_alert"] = {k: v for k, v in self.last_warning.items() if k != "time"}
        self.snapshot = row
        if (fs.f_blocks and free == 0) or inodes == 0:
            raise StopRequested("storage exhausted")


class RunLog(logging.Handler):
    """Single writer. Append gzip members and rotate without removing old evidence."""
    def __init__(self, path, *, interval=60, segment_bytes=8 << 20, total_bytes=64 << 20):
        super().__init__()
        if not 0 < segment_bytes <= total_bytes or interval <= 0:
            raise ValueError("invalid log policy")
        self.path = checked_path(path, "logs")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.interval, self.segment, self.limit = interval, segment_bytes, total_bytes
        self.session = uuid.uuid4().hex
        self.next_info = self.skipped = self.size = self.total = self.part = 0
        self.recent = {}
        self.stream = None
        self.exhausted = False

    def emit(self, record):
        now = time.monotonic()
        important = record.levelno >= logging.WARNING
        if important:
            key = (record.levelno, str(record.msg)[:256])
            if now < self.recent.get(key, 0):
                self.skipped += 1
                return
            if len(self.recent) >= 256:
                self.recent.pop(next(iter(self.recent)))
            self.recent[key] = now + self.interval
        else:
            if now < self.next_info:
                self.skipped += 1
                return
            self.next_info = now + self.interval
        try:
            self.write(self.format(record)[:8192])
        except (OSError, IntegrityError, TypeError, ValueError) as exc:
            if not self.exhausted:
                print(f"log unavailable: {exc}", file=sys.stderr)
            self.exhausted = True

    def write(self, message):
        if self.exhausted:
            return
        prefix = f"[{self.skipped} messages coalesced] " if self.skipped else ""
        data = gzip.compress((prefix + message + "\n").encode("utf-8", "replace"), compresslevel=2)
        if self.total + len(data) > self.limit or len(data) > self.segment:
            self.exhausted = True
            print("diagnostic log limit reached; item failures remain in RunStore", file=sys.stderr)
            return
        if not self.stream or self.size + len(data) > self.segment:
            if self.stream:
                self.stream.close()
            self.part += 1
            path = self.path.with_name(f"{self.path.name}.{self.session}.{self.part:04d}.gz")
            self.stream = checked_path(path, "logs").open("xb")
            self.size = 0
        self.stream.write(data)
        self.stream.flush()
        self.size += len(data)
        self.total += len(data)
        self.skipped = 0

    def close(self):
        try:
            if self.stream and not self.stream.closed:
                try:
                    if self.skipped:
                        self.write("session ended")
                finally:
                    self.stream.close()
        except (OSError, ValueError) as exc:
            print(f"diagnostic log close failed: {exc}", file=sys.stderr)
        finally:
            super().close()
