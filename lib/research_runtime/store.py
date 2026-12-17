"""Exclusive run ownership, validated item reuse, and persistent request reservations."""

import contextlib
import dataclasses
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import uuid

COMPLETION_NAME = "completion.json"
MANIFEST_NAME = "MANIFEST.sha256"
LIFECYCLE_NAME = "lifecycle.json"
VARIANT_KEY_ORIGINAL_NAME = ".variant_key_original.txt"
PROVENANCE_KEYS = ("job_id", "plan_sha256", "code_commit", "input_sha256", "manifest_sha256")
LIFECYCLE_STATES = ("active", "superseded", "archived", "rejected")
JOB_ID_VARIABLES = ("JOB_ID", "SLURM_JOB_ID", "PBS_JOBID")
PLAN_STATUS_HEADING = re.compile(r"(?m)^## 実行状況\s*$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
_PENDING_PREFIX = ".pending-"
# Bookkeeping at the run root that never belongs to the artifact manifest.
_MANIFEST_EXCLUDED = frozenset({COMPLETION_NAME, LIFECYCLE_NAME, MANIFEST_NAME, VARIANT_KEY_ORIGINAL_NAME})
_COMPLETION_CORE = ("schema", "status", "run_id", "expected_ids", "files")


class IntegrityError(ValueError):
    pass


class StopRequested(RuntimeError):
    pass


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read_json(path):
    path = Path(path)
    if path.is_symlink():
        raise IntegrityError(f"symlink is not a receipt: {path}")
    return json.loads(path.read_text())


def atomic_json(path, value):
    from .storage import checked_path
    path = checked_path(path) if os.environ.get("EXP_NAME") else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise IntegrityError(f"refusing symlink: {path}")
    data = encode(value)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextlib.contextmanager
def locked(path, *, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield
    finally:
        os.close(fd)


def file_digest(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise IntegrityError(f"invalid artifact path: {relative}")
    path = root / relative
    for parent in [path, *path.parents]:
        if parent == root:
            break
        if parent.is_symlink():
            raise IntegrityError(f"symlink artifact: {path}")
    if not path.is_file():
        raise IntegrityError(f"missing regular artifact: {path}")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise IntegrityError(f"artifact changed while reading: {path}")
    return value


def _now():
    """Current local time as ISO-8601 with an explicit UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def plan_sha256(plan_path):
    """Digest of the approved plan portion; identical to experiment_gate.plan_digest.

    The approved portion is the text before the ``## 実行状況`` heading, right-stripped
    and terminated by one newline, encoded as UTF-8.
    """
    path = Path(plan_path)
    if not path.is_file():
        raise FileNotFoundError(f"plan.md not found: {path}")
    approved = PLAN_STATUS_HEADING.split(path.read_text(encoding="utf-8"), maxsplit=1)[0].rstrip() + "\n"
    return hashlib.sha256(approved.encode("utf-8")).hexdigest()


def _scheduler_job_id():
    for name in JOB_ID_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _layout(root):
    """Return (project_root, exp_name) for an outputs/<exp>/<variant> run directory."""
    resolved = Path(root).resolve()
    if resolved.parent.parent.name != "outputs":
        raise ValueError(f"run root is not outputs/<exp>/<variant>: {root}")
    return resolved.parent.parent.parent, resolved.parent.name


def _git_head(project_root):
    try:
        result = subprocess.run(["git", "-C", str(project_root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"cannot determine code_commit from git in {project_root}; "
                         f"pass finish(..., code_commit=...): {error}") from error
    return result.stdout.strip()


def _execution_record(root):
    """Operational metadata the experiment template writes before work (may be absent)."""
    path = Path(root) / ".runtime" / "execution.json"
    return read_json(path) if path.exists() else {}


def resolve_provenance(root, identity, *, input_sha256=None, job_id=None, plan_sha256_value=None,
                       code_commit=None):
    """Resolve completion provenance, failing fast before anything is written.

    Priority: explicit arguments; ``job_id`` from JOB_ID/SLURM_JOB_ID/PBS_JOBID, then
    ``.runtime/execution.json`` ``job_id``; ``input_sha256`` from identity ``input_sha256``;
    ``plan_sha256`` from ``experiments/<exp>/plan.md``; ``code_commit`` from
    ``.runtime/execution.json`` ``git_commit`` (commit at run start), then git HEAD.
    """
    root = Path(root)
    execution = None
    if input_sha256 is None:
        input_sha256 = identity.get("input_sha256")
        if input_sha256 is None:
            raise ValueError("input_sha256 is required: pass run.finish(..., input_sha256=<sha256 of the frozen "
                             "input, e.g. its manifest digest>) or put input_sha256 in the run identity")
    if job_id is None:
        job_id = _scheduler_job_id()
        if job_id is None:
            execution = _execution_record(root)
            job_id = str(execution.get("job_id") or "").strip() or None
        if job_id is None:
            raise ValueError("job_id is unknown: run through the scheduler entry (JOB_ID/SLURM_JOB_ID/PBS_JOBID) "
                             "or pass run.finish(..., job_id=...)")
    if code_commit is None:
        if execution is None:
            execution = _execution_record(root)
        code_commit = execution.get("git_commit") or None
        submitted = os.environ.get("RUNX_CODE_COMMIT")
        if submitted:
            if code_commit and code_commit != submitted:
                raise IntegrityError("execution metadata disagrees with the submitted revision")
            code_commit = submitted
    if plan_sha256_value is None or code_commit is None:
        try:
            project_root, exp_name = _layout(root)
        except ValueError as error:
            raise ValueError(f"{error}; pass run.finish(..., plan_sha256=..., code_commit=...) explicitly") from error
        if plan_sha256_value is None:
            plan = project_root / "experiments" / exp_name / "plan.md"
            if not plan.is_file():
                raise ValueError(f"plan_sha256 is unknown: {plan} is missing; pass run.finish(..., plan_sha256=...)")
            plan_sha256_value = plan_sha256(plan)
        if code_commit is None:
            code_commit = _git_head(project_root)
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError(f"job_id must be a nonempty string, got {job_id!r}")
    for key, value in (("plan_sha256", plan_sha256_value), ("input_sha256", input_sha256)):
        if not isinstance(value, str) or not _SHA256_HEX.match(value):
            raise ValueError(f"{key} must be a lowercase 64-character hex SHA-256, got {value!r}")
    if not isinstance(code_commit, str) or not _GIT_COMMIT.match(code_commit):
        raise ValueError(f"code_commit must be a full lowercase git commit hash, got {code_commit!r}")
    return {"job_id": job_id.strip(), "plan_sha256": plan_sha256_value,
            "code_commit": code_commit, "input_sha256": input_sha256}


def _manifest_skipped(relative):
    """Bookkeeping and live runtime control files are not artifacts."""
    parts = relative.split("/")
    if relative in _MANIFEST_EXCLUDED or relative.endswith(".log"):
        return True
    if parts[0] == ".runtime":
        # Locks and the progress heartbeat keep changing after completion.
        name = parts[-1]
        return name.endswith(".lock") or name == "progress.json" or name.startswith(_PENDING_PREFIX)
    return False


def manifest_entries(root, known=None):
    """``[(sha256, posix relative path)]`` for ``MANIFEST.sha256``, sorted by path.

    Covers every regular file except completion.json, lifecycle.json, the manifest,
    .variant_key_original.txt, ``*.log`` and live ``.runtime`` locks/progress. ``known``
    maps relative paths to digests already computed in the same locked completion.
    """
    root = Path(root)
    known = known or {}
    entries = []
    def fail(error):
        raise error

    for directory, dirs, names in os.walk(root, followlinks=False, onerror=fail):
        for name in [*dirs, *names]:
            if (Path(directory) / name).is_symlink():
                raise IntegrityError(f"symlink in run directory: {Path(directory) / name}")
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if _manifest_skipped(relative):
                continue
            if name.startswith(_PENDING_PREFIX):
                raise IntegrityError(f"stale temporary from an interrupted write; inspect: {path}")
            if any(ch in relative for ch in "\n\r\\"):
                raise IntegrityError(f"artifact name cannot be listed in a sha256sum manifest: {relative!r}")
            entries.append((known.get(relative) or file_digest(root, relative), relative))
    return sorted(entries, key=lambda item: item[1])


def _atomic_bytes(path, data):
    path = Path(path)
    if path.is_symlink():
        raise IntegrityError(f"refusing symlink: {path}")
    fd, temporary = tempfile.mkstemp(prefix=_PENDING_PREFIX, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def manifest_matches(root, marker):
    """Check MANIFEST.sha256 against the completion digest and its ``files`` receipt."""
    root = Path(root)
    manifest = root / MANIFEST_NAME
    if manifest.is_symlink() or not manifest.is_file():
        return False
    if file_digest(root, MANIFEST_NAME) != marker["manifest_sha256"]:
        return False
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        sha, separator, name = line.partition("  ")
        if not separator or not _SHA256_HEX.match(sha) or name in entries:
            return False
        entries[name] = sha
    return all(entries.get(Path(name).as_posix()) == sha for name, sha in marker["files"].items())


def write_lifecycle(run_dir, state, reason, superseded_by=None):
    """Record an operator decision in ``lifecycle.json``; only that file is replaced.

    Allowed on completed runs: completion receipts and the manifest ignore this file.
    ``superseded`` requires ``superseded_by`` naming an existing sibling variant.
    """
    root = Path(run_dir)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {root}")
    if state not in LIFECYCLE_STATES:
        raise ValueError(f"state must be one of {LIFECYCLE_STATES}, got {state!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a nonempty string")
    if state == "superseded":
        if (not isinstance(superseded_by, str) or superseded_by in {"", ".", ".."}
                or "/" in superseded_by or "\\" in superseded_by):
            raise ValueError("superseded state requires superseded_by=<sibling variant directory name>")
        if superseded_by == root.name:
            raise ValueError("a run cannot supersede itself")
        sibling = root.parent / superseded_by
        if sibling.is_symlink() or not sibling.is_dir():
            raise FileNotFoundError(f"superseding variant does not exist: {sibling}")
    elif superseded_by is not None:
        raise ValueError(f"superseded_by is only valid with state='superseded', not {state!r}")
    record = {"state": state, "reason": reason.strip(), "decided_at": _now(), "superseded_by": superseded_by}
    atomic_json(root / LIFECYCLE_NAME, record)
    return record


@dataclasses.dataclass(frozen=True)
class Limits:
    # External calls are disabled until an explicit budget is provided.
    max_requests: int = 0
    max_tokens: int = 0
    max_in_flight: int = 1
    max_attempts_per_item: int = 1
    max_output_bytes: int = 104857600
    deadline_epoch: float | None = None

    def __post_init__(self):
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name == "deadline_epoch":
                if value is not None and (not isinstance(value, (float, int)) or
                                          not math.isfinite(value)):
                    raise ValueError("deadline_epoch must be finite")
            elif type(value) is not int or value < 0:
                raise ValueError(f"{field.name} must be a nonnegative integer")
        if not self.max_in_flight or not self.max_attempts_per_item or not self.max_output_bytes:
            raise ValueError("concurrency, attempts and output bounds must be positive")


class RunStore:
    """One owning process per output root; threads share serialized reservations.

    Identity is strict JSON and must include input/code/model/prompt/settings/runtime
    identities. Job IDs belong in operational metadata, never in this identity.
    """

    def __init__(self, root, identity, limits=None, *, backend=None, max_files=None):
        from .storage import DEFAULT_RUN_FILES, Growth, checked_path, experiment_base, local_storage
        if not isinstance(identity, dict) or not identity:
            raise ValueError("identity must be a nonempty scientific-identity mapping")
        self.root = Path(root)
        self.growth = Growth()
        self.identity = identity
        self.run_id = digest(identity)
        self.limits = limits or Limits()
        self.experiment = None
        if backend is None:
            self.experiment = experiment_base("outputs")
            self.root = checked_path(self.root)
            control = self.root / ".runtime"
            if control.is_symlink():
                raise IntegrityError("indirect runtime directory")
            if (control / "storage.json").exists():
                policy = read_json(control / "storage.json")
                backend = policy["backend"]
                if max_files is None:
                    max_files = policy["max_files"]
            elif (control / "identity.json").exists() or not self.experiment:
                backend = "json"
            else:
                backend = "sqlite" if local_storage(self.root) else "jsonl"
        elif os.environ.get("EXP_NAME"):
            # inspect_run also opens upstream results by explicit backend. Only
            # constrain those paths on entry to a writer, never on readback.
            if not (self.root / ".runtime/identity.json").exists():
                self.experiment = experiment_base("outputs")
                self.root = checked_path(self.root)
            policy_path = self.root / ".runtime/storage.json"
            if max_files is None and policy_path.exists():
                max_files = read_json(policy_path)["max_files"]
        if (self.experiment and max_files is None and not (self.root / ".runtime/identity.json").exists()
                and not (self.root / ".runtime/storage.json").exists()):
            max_files = DEFAULT_RUN_FILES
        if backend not in ("json", "sqlite", "jsonl"):
            raise ValueError("backend must be json, sqlite or jsonl")
        if max_files is not None and (type(max_files) is not int or max_files <= 0):
            raise ValueError("max_files must be a positive integer or None")
        self.backend, self.max_files = backend, max_files
        self.storage_policy = {"schema": 1, "backend": backend, "max_files": max_files}
        self.control = self.root / ".runtime"
        self.stopped = False
        self._owner = None
        self._signals = {}
        self._packed = None
        if backend == "sqlite":
            from .packed_store import PackedStore
            self._packed = PackedStore(self.root, self.run_id)
        elif backend == "jsonl":
            from .line_store import LineStore
            self._packed = LineStore(self.root, self.run_id)

    def _packed_files(self):
        return (self._packed.path.name, ".runtime/storage.json", f".runtime/{self.backend}-initialized.json")

    def _packed_receipt(self):
        return {"schema": 1, "run_id": self.run_id, "database": self._packed.path.name}

    def _safe_root(self):
        for path in (self.root.absolute(), *self.root.absolute().parents):
            if path.is_symlink():
                raise IntegrityError(f"symlink output root/ancestor: {path}")
        for path in (self.control, self.root / "records", self.control / "receipts"):
            if path.is_symlink():
                raise IntegrityError(f"symlink runtime directory: {path}")

    def _file_guard(self, reserve=0):
        if self.max_files is not None and self.output_file_count() + reserve > self.max_files:
            raise StopRequested("output file-count limit reached (including control/temporary files)")

    def _persist_json(self, path, value):
        self._file_guard(1)  # atomic_json needs one temporary directory entry.
        atomic_json(path, value)

    @contextlib.contextmanager
    def _write_lock(self):
        path = self.control / "write.lock"
        self._file_guard(int(not path.exists()))
        with locked(path):
            yield

    def _packed_write_guard(self, payload_bytes):
        if self.backend == "jsonl":
            self._file_guard(int(not self._packed.path.exists()))
            if self.output_bytes() + payload_bytes > self.limits.max_output_bytes:
                raise StopRequested("not enough output budget for JSONL")
            return
        # SQLite uses one DELETE rollback journal. A task ID can occur in the
        # JSON record, its table column and its UNIQUE index. Reserve all those
        # copies, overflow/B-tree pages and old-page journal headroom before a
        # transaction, rather than discovering excess only after committing.
        database = self._packed.path
        size = database.stat().st_size if database.exists() else 0
        journal = Path(str(database) + "-journal")
        self._file_guard(int(not database.exists()) + int(not journal.exists()))
        reserve = max(65536, size + 4 * payload_bytes + 65536)
        if self.output_bytes() + reserve > self.limits.max_output_bytes:
            raise StopRequested("not enough output budget for packed data and rollback journal")

    def _location(self):
        # A shared directory can be used from different compute nodes. Do not
        # bind it to a hostname, mount device number or scheduler job ID.
        return digest([str(self.root.resolve(strict=True)), self.root.stat().st_ino])

    def _check_identity(self, *, transferred=False):
        saved = read_json(self.control / "identity.json")
        if not isinstance(saved, dict):
            raise IntegrityError("invalid run identity")
        location = saved.pop("location_sha256", None)
        if saved != {"schema": 1, "run_id": self.run_id, "identity": self.identity}:
            raise IntegrityError("output identity differs; use a new output root")
        if location is not None and not transferred and location != self._location():
            raise IntegrityError("output directory moved or copied; verify with resume_from before writing")

    def _handoff(self, *, plan_path, code_commit, input_sha256, environment_sha256):
        if (not _GIT_COMMIT.fullmatch(code_commit)
                or not all(_SHA256_HEX.fullmatch(x) for x in (input_sha256, environment_sha256))):
            raise ValueError("expected full commit and SHA-256 fingerprints")
        for name in ("STOP", COMPLETION_NAME, LIFECYCLE_NAME, MANIFEST_NAME):
            if os.path.lexists(self.root / name):
                raise IntegrityError("cannot transfer a stopped or finalized run for resume")
        entries = manifest_entries(self.root)
        budget = self.control / "budget.json"
        if budget.exists() and read_json(budget)["active"]:
            raise IntegrityError("unsettled requests remain; inspect before transfer")
        storage = self.control / "storage.json"
        policy = (read_json(storage) if storage.exists() else
                  {"schema": 1, "backend": "json", "max_files": None})
        if (read_json(self.control / "limits.json") != dataclasses.asdict(self.limits)
                or policy != self.storage_policy):
            raise IntegrityError("handoff identity or policy mismatch")
        if any(name.endswith(("-journal", "-wal", "-shm")) for _, name in entries):
            raise IntegrityError("inspect unfinished database transactions before transfer")
        return {"schema": 1, "run_id": self.run_id, "plan_sha256": plan_sha256(plan_path),
                "code_commit": code_commit, "input_sha256": input_sha256,
                "environment_sha256": environment_sha256, "files": len(entries),
                "checkpoint_sha256": digest(entries)}

    def handoff(self, **fingerprints):
        """Fingerprint an idle run in the allocation, after its writer has exited."""
        self._safe_root()
        if self._owner is not None or not self.control.is_dir():
            raise IntegrityError("expected an existing idle run")
        with locked(self.control / "owner.lock", blocking=False):
            self._check_identity()
            return self._handoff(**fingerprints)

    @contextlib.contextmanager
    def resume_from(self, receipt, **fingerprints):
        """Verify copied state under the destination writer lock before initializing it."""
        if self._owner is not None or not self.control.is_dir():
            raise IntegrityError("expected an existing idle run")
        self._enter((receipt, fingerprints))
        try:
            yield self
        finally:
            self.__exit__(None, None, None)

    def __enter__(self):
        return self._enter(None)

    def _enter(self, transfer):
        from .storage import check_admission, checked_path, experiment_base
        self.experiment = experiment_base("outputs")
        canonical = checked_path(self.root)
        if self.experiment and canonical != self.root:
            self.root = canonical
            self.control = canonical / ".runtime"
            if self._packed is not None:
                self._packed = type(self._packed)(canonical, self.run_id)
        self._safe_root()
        if self.experiment and self.backend == "json" and not (self.control / "identity.json").exists():
            raise IntegrityError("new experiment outputs require SQLite or JSONL")
        if self.experiment and self.max_files and not (self.root / COMPLETION_NAME).exists():
            # Serialize admission through publication of storage.json and ownership.
            # Never hold this lock during computation.
            with contextlib.ExitStack() as admission:
                admission.enter_context(locked(checked_path(self.experiment / ".admission.lock")))
                check_admission(self.experiment, self.root, self.max_files)
                return self._open_run(transfer, admission)
        return self._open_run(transfer)

    def _open_run(self, transfer, admission=None):
        from .storage import local_storage
        if transfer and self.backend == "sqlite" and not local_storage(self.root.absolute()):
            raise IntegrityError("resume copied SQLite on verified local storage")
        for path in (self.control, self.root / "records", self.control / "receipts"):
            if path.is_symlink():
                raise IntegrityError(f"symlink runtime directory: {path}")
        self._file_guard(int(not (self.control / "owner.lock").exists()))
        self._owner = locked(self.control / "owner.lock", blocking=False)
        self._owner.__enter__()
        try:
            if transfer is not None:
                receipt, fingerprints = transfer
                if self._handoff(**fingerprints) != receipt:
                    raise IntegrityError("transferred checkpoint or fingerprints differ")
            path = self.control / "identity.json"
            record = {"schema": 1, "run_id": self.run_id, "identity": self.identity,
                      "location_sha256": self._location()}
            if not path.exists() and any(p.name != ".runtime" for p in self.root.iterdir()):
                raise IntegrityError("nonempty output has no runtime identity")
            storage = self.control / "storage.json"
            if storage.exists():
                if read_json(storage) != self.storage_policy:
                    raise IntegrityError("storage backend/file limit changed; use a new output root")
            elif self.backend != "json" or self.max_files is not None:
                if path.exists():
                    raise IntegrityError("legacy JSON outputs cannot be migrated or receive a new file policy implicitly")
                self._persist_json(storage, self.storage_policy)
            if admission is not None:
                admission.close()  # Other jobs need not wait for JSONL readback.
            if path.exists():
                self._check_identity(transferred=transfer is not None)
            else:
                # Do not silently adopt legacy/unreceipted outputs.
                self._persist_json(path, record)
            policy_path = self.control / "limits.json"
            policy = dataclasses.asdict(self.limits)
            if policy_path.exists() and read_json(policy_path) != policy:
                raise IntegrityError("limits changed on resume; inspect and use a new run")
            if not policy_path.exists():
                self._persist_json(policy_path, policy)
            if self._packed is not None:
                for directory in (self.root / "records", self.control / "receipts"):
                    if directory.exists() and any(directory.iterdir()):
                        raise IntegrityError("JSON and SQLite item representations cannot be mixed")
                initialized = self.root / self._packed_files()[2]
                initialization = self._packed_receipt()
                if initialized.exists() and (read_json(initialized) != initialization or not self._packed.path.is_file()):
                    raise IntegrityError("initialized packed database is missing or identity differs")
                if (self.root / "completion.json").exists():
                    if not initialized.exists():
                        raise IntegrityError("completed packed output has no initialization receipt")
                    if self.backend == "sqlite":
                        with self._packed.connection() as connection:
                            self._packed.validate_schema(connection)
                    else:
                        self._packed.task_ids()
                else:
                    self._packed.initialize(self._packed_write_guard, allow_empty=not initialized.exists())
                    if not initialized.exists():
                        if self._packed.task_ids() or self._packed.failure_count():
                            raise IntegrityError("packed initialization receipt is missing from a nonempty database")
                        self._persist_json(initialized, initialization)
            self.check()
            if transfer is not None:
                self._persist_json(path, record)
            return self
        except BaseException:
            self._owner.__exit__(None, None, None)
            self._owner = None
            raise

    def __exit__(self, *exc):
        for number, handler in self._signals.items():
            signal.signal(number, handler)
        self._signals.clear()
        if self._owner:
            self._owner.__exit__(*exc)
            self._owner = None

    def _require_owner(self):
        if self._owner is None:
            raise RuntimeError("use RunStore as a context manager")

    def install_signal_handlers(self):
        self._require_owner()
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            if number not in self._signals:
                self._signals[number] = signal.getsignal(number)
                signal.signal(number, lambda *_: setattr(self, "stopped", True))

    def output_bytes(self):
        total = 0
        count = 0
        for directory, dirs, names in os.walk(self.root, followlinks=False):
            count += len(names)
            for name in [*dirs, *names]:
                path = Path(directory) / name
                if path.is_symlink():
                    raise IntegrityError(f"symlink in run output: {path}")
            for name in names:
                try:
                    total += (Path(directory) / name).stat().st_size
                except FileNotFoundError:
                    # Atomic writers may have renamed a temporary file since walk.
                    # Its destination is checked on the next guard; this is no FS quota.
                    continue
        self.growth.observe(self.root, count, total)
        return total

    def output_file_count(self):
        total = 0
        for directory, dirs, names in os.walk(self.root, followlinks=False):
            for name in [*dirs, *names]:
                if (Path(directory) / name).is_symlink():
                    raise IntegrityError("symlink in run output")
            total += len(names)
        return total

    def check(self, reserve_bytes=0, *, reserve_files=0):
        self._require_owner()
        if self.stopped or (self.root / "STOP").exists():
            raise StopRequested("stop requested")
        if self.limits.deadline_epoch is not None and time.time() >= self.limits.deadline_epoch:
            raise StopRequested("deadline reached")
        if self.output_bytes() + reserve_bytes > self.limits.max_output_bytes:
            raise StopRequested("output budget reached (including temporary/failure files)")
        if type(reserve_files) is not int or reserve_files < 0:
            raise ValueError("reserve_files must be a nonnegative integer")
        self._file_guard(reserve_files)

    def _paths(self, task_id):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a nonempty string")
        key = digest(task_id)
        return self.root / "records" / f"{key}.json", self.control / "receipts" / f"{key}.json"

    def load(self, task_id):
        self._paths(task_id)  # Keep task identity validation identical for both backends.
        if self._packed is not None:
            return self._packed.load(task_id)
        data, receipt = self._paths(task_id)
        if not data.exists() and not receipt.exists():
            return None
        expected = read_json(receipt)
        relative = str(data.relative_to(self.root))
        if expected != {"task_id": task_id, "run_id": self.run_id,
                        "sha256": file_digest(self.root, relative)}:
            raise IntegrityError(f"invalid item receipt: {task_id}")
        record = read_json(data)
        if record.get("task_id") != task_id or record.get("run_id") != self.run_id:
            raise IntegrityError(f"item identity mismatch: {task_id}")
        return record

    def save(self, task_id, value, *, raw=None):
        self._require_owner()
        data, receipt = self._paths(task_id)
        with self._write_lock():
            self._save_item(task_id, value, raw=raw)

    def _save_item(self, task_id, value, *, raw=None):
        if (self.root / "completion.json").exists():
            raise IntegrityError("completed outputs are immutable")
        data, receipt = self._paths(task_id)
        record = {"task_id": task_id, "run_id": self.run_id, "value": value, "raw": raw}
        old = self.load(task_id)
        if old is not None:
            if old != record:
                raise IntegrityError("refusing to overwrite an existing result")
            return
        if self._packed is not None:
            self._packed.save(task_id, record, self._packed_write_guard)
            return
        # Check space even when draining a request after a stop signal.
        receipt_value = {"task_id": task_id, "run_id": self.run_id,
                         "sha256": hashlib.sha256(encode(record)).hexdigest()}
        if self.output_bytes() + len(encode(record)) + len(encode(receipt_value)) > self.limits.max_output_bytes:
            raise StopRequested("not enough output budget to save item and receipt")
        self._file_guard(2)
        self._persist_json(data, record)
        self._persist_json(receipt, receipt_value)

    def reserve(self, task_id, *, input_tokens, output_tokens):
        """Reserve the complete request's upper bound BEFORE launching each attempt."""
        self.check(reserve_bytes=2048)
        if (self.root / "completion.json").exists():
            raise IntegrityError("cannot launch new requests for completed outputs")
        self._paths(task_id)
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
            raise ValueError("token bounds must be nonnegative integers")
        bound = input_tokens + output_tokens
        if bound <= 0:
            raise ValueError("request needs a positive token bound")
        with self._write_lock():
            if (self.root / "completion.json").exists():
                raise IntegrityError("cannot launch requests for completed outputs")
            path = self.control / "budget.json"
            state = read_json(path) if path.exists() else {
                "requests": 0, "tokens": 0, "active": {}, "attempts": {}}
            limits = self.limits
            if (state["requests"] >= limits.max_requests or
                    state["tokens"] + bound > limits.max_tokens or
                    len(state["active"]) >= limits.max_in_flight or
                    any(request["task_id"] == task_id for request in state["active"].values()) or
                    state["attempts"].get(task_id, 0) >= limits.max_attempts_per_item):
                raise StopRequested("request/token/concurrency/attempt limit reached")
            self.check(reserve_bytes=2048)
            ticket = uuid.uuid4().hex
            state["requests"] += 1
            state["tokens"] += bound
            state["attempts"][task_id] = state["attempts"].get(task_id, 0) + 1
            state["active"][ticket] = {"task_id": task_id, "reserved_tokens": bound}
            self.check(reserve_bytes=len(encode(state)))
            self._persist_json(path, state)
            return ticket

    def save_failure(self, task_id, error, *, raw=None):
        """Preserve failed evidence separately; it never counts as a negative result."""
        self._require_owner()
        with self._write_lock():
            self._save_failure(task_id, error, raw=raw)

    def _save_failure(self, task_id, error, *, raw=None):
        if (self.root / "completion.json").exists():
            raise IntegrityError("completed outputs are immutable")
        self._paths(task_id)
        record = {"run_id": self.run_id, "task_id": task_id, "error": str(error), "raw": raw}
        if self._packed is not None:
            self._packed.save_failure(task_id, record, self._packed_write_guard)
            return
        if self.output_bytes() + len(encode(record)) > self.limits.max_output_bytes:
            raise StopRequested("not enough output budget for failure evidence")
        self._persist_json(self.root / "failures" / f"{digest(task_id)}-{uuid.uuid4().hex}.json", record)

    def settle(self, ticket, *, actual_tokens=None):
        """Unknown usage retains its full reservation; failed attempts still count."""
        self._require_owner()
        if actual_tokens is not None and (type(actual_tokens) is not int or actual_tokens < 0):
            raise ValueError("actual_tokens must be a nonnegative integer or None")
        with self._write_lock():
            path = self.control / "budget.json"
            state = read_json(path)
            reserved = state["active"].pop(ticket)["reserved_tokens"]
            if actual_tokens is not None:
                state["tokens"] += actual_tokens - reserved
            self._persist_json(path, state)
            if actual_tokens is not None and actual_tokens > reserved:
                # Reservation contract was violated: latch a stop across resumes.
                self._persist_json(self.root / "STOP", {"reason": "reported usage exceeded reservation"})
                raise StopRequested("provider usage exceeded reserved upper bound")

    def preflight(self, *, input_sha256=None, job_id=None, plan_sha256=None, code_commit=None):
        """Resolve finish metadata without writing a completion marker."""
        return resolve_provenance(self.root, self.identity, input_sha256=input_sha256, job_id=job_id,
                                  plan_sha256_value=plan_sha256, code_commit=code_commit)

    def finish_saved(self, expected_ids, *, validate, review, job_id, code_commit,
                     plan_sha256, input_sha256, artifacts=()):
        """Finish only. Supply the original job's verified provenance, never the repair job's."""
        ids = list(expected_ids)
        if not ids or len(set(ids)) != len(ids) or not all((job_id, code_commit, plan_sha256, input_sha256)):
            raise IntegrityError("missing original provenance or invalid frozen IDs")
        if self.identity.get("input_sha256", input_sha256) != input_sha256:
            raise IntegrityError("saved input identity differs")
        provenance = self.preflight(input_sha256=input_sha256, job_id=job_id,
                                    code_commit=code_commit, plan_sha256=plan_sha256)
        execution = _execution_record(self.root)
        for field, expected in (("job_id", job_id), ("git_commit", code_commit),
                                ("plan_sha256", plan_sha256), ("input_sha256", input_sha256)):
            if execution.get(field) and str(execution[field]) != expected:
                raise IntegrityError(f"original execution differs: {field}")
        receipt = self.root / COMPLETION_NAME
        if receipt.exists():
            existing = read_json(receipt)
            if any(existing.get(k) != v for k, v in provenance.items()):
                raise IntegrityError("completed run has different provenance")
        for key in ids:
            row = self.load(key)
            if row is None or validate(key, row["value"]) is not True:
                raise IntegrityError(f"missing or invalid saved item: {key}")
        return self.finish(ids, artifacts=artifacts, review=review, **provenance)

    async def generate_async(self, engine, items, **options):
        """Persist individual local vLLM answers as they finish. See llm.generate_async."""
        from .llm import generate_async
        return await generate_async(engine, items, run=self, **options)

    def process_items(self, items, expected_ids, progress, *, compute, validate, review, **finish_options):
        """Process (ID, input) pairs against an independent, frozen ID inventory.

        compute returns (output ID, JSON value). validate must explicitly accept
        each output. review consumes the saved rows, including resumed ones.
        """
        if finish_options.get("provenance", True):
            resolved = self.preflight(**{k: finish_options[k] for k in
                                        ("job_id", "input_sha256", "plan_sha256", "code_commit") if k in finish_options})
            finish_options.update(resolved)
        expected = set()
        for key in expected_ids:
            self._paths(key)
            if key in expected:
                raise IntegrityError(f"duplicate manifest ID: {key}")
            expected.add(key)
        if not expected or (progress.total is not None and progress.total != len(expected)):
            raise IntegrityError("empty manifest or progress total differs from input inventory")
        seen = {}
        for key, item in items:
            self.check()
            self._paths(key)
            stage = "input"
            try:
                if key not in expected or key in seen:
                    raise IntegrityError(f"unexpected or duplicate input ID: {key}")
                stage = "read"
                saved = self.load(key)
                if saved is None:
                    stage = "compute"
                    output_id, value = compute(key, item)
                    stage = "output_id"
                    if output_id != key:
                        raise IntegrityError(f"output ID differs from input ID: {key}")
                else:
                    value = saved["value"]
                # Strict JSON encoding also rejects nested NaN and infinities.
                stage = "finite_json"
                encode(value)
                stage = "validation"
                if validate(key, value) is not True:
                    raise IntegrityError(f"invalid output: {key}")
                if saved is None:
                    stage = "save"
                    self.save(key, value)
            except StopRequested:
                raise
            except Exception as error:
                self.save_failure(key, f"{stage}: {type(error).__name__}")
                if key in expected and key not in seen:
                    progress.advance(outcome="failed")
                raise
            seen[key] = None
            progress.advance(reused=saved is not None)
        if len(seen) != len(expected):
            missing = next(key for key in expected if key not in seen)
            self.save_failure(missing, "missing input")
            raise IntegrityError(f"missing {len(expected) - len(seen)} inputs; first: {missing}")

        def evaluate(rows):
            checked = 0

            def verified():
                nonlocal checked
                for key, value in rows:
                    if validate(key, value) is not True:
                        raise IntegrityError(f"saved output failed validation: {key}")
                    checked += 1
                    yield key, value

            result = review(verified())
            if checked != len(expected):
                raise IntegrityError("not all saved outputs were reviewed")
            return result

        return self.finish(seen, review=evaluate, **finish_options)

    def finish(self, expected_ids, *, artifacts=(), input_sha256=None, job_id=None, plan_sha256=None,
               code_commit=None, provenance=True, review=None):
        """Validate items and write MANIFEST.sha256, lifecycle.json and completion.json.

        With ``provenance=True`` (experiment runs) completion.json also records
        ``job_id``, ``plan_sha256``, ``code_commit``, ``input_sha256`` and
        ``manifest_sha256``; see ``resolve_provenance`` for defaults. A missing value
        raises before anything is written. ``provenance=False`` keeps the original
        receipt only and is meant for pipeline stages outside ``outputs/<exp>/<variant>``.
        Optional review consumes every saved (ID, value) and returns a JSON assessment.
        Re-finishing a completed run returns the existing receipt unchanged.
        """
        self._require_owner()
        with self._write_lock():
            return self._finish(expected_ids, artifacts=artifacts, provenance=provenance, review=review,
                                overrides={"input_sha256": input_sha256, "job_id": job_id,
                                           "plan_sha256_value": plan_sha256, "code_commit": code_commit})

    def _finish(self, expected_ids, *, artifacts=(), provenance=True, overrides=None, review=None):
        self.check()
        expected_ids = list(expected_ids)
        if len(set(expected_ids)) != len(expected_ids):
            raise IntegrityError("duplicate expected item IDs")
        files = []

        verified_count = 0

        def saved_rows():
            nonlocal verified_count
            for task_id in expected_ids:
                saved = self.load(task_id)
                if saved is None:
                    raise IntegrityError(f"missing item: {task_id}")
                if self._packed is None:
                    files.extend(str(p.relative_to(self.root)) for p in self._paths(task_id))
                verified_count += 1
                yield task_id, saved["value"]

        rows = saved_rows()
        if review is None:
            for _ in rows:
                pass
        else:
            if not expected_ids:
                raise IntegrityError("cannot review an empty run")
            assessment = review(rows)
            if verified_count != len(expected_ids):
                raise IntegrityError("review did not consume all saved outputs")
            if not isinstance(assessment, dict):
                raise IntegrityError("review must return a mapping")
            mode = self.identity.get("run_mode")
            if isinstance(mode, dict) and mode.get("mode") == "smoke":
                if assessment.get("criteria_met") is not None or assessment.get("readback_ok") is not True:
                    raise IntegrityError("smoke requires successful readback without a scientific decision")
            elif type(assessment.get("criteria_met")) is not bool:
                raise IntegrityError("review must report a boolean criteria_met")
            report = dict(run_id=self.run_id, verified_items=len(expected_ids), evaluation=assessment)
            encoded = encode(report)
            if len(encoded) > 65536:
                raise IntegrityError("keep evaluation summary within 64 KiB")
        if self._packed is not None:
            actual = set(self._packed.task_ids())
            self._packed.failure_count()  # Failure evidence must validate before sealing its DB hash.
            expected = set(expected_ids)
            files.extend(self._packed_files())
        else:
            actual = {str(p.relative_to(self.root)) for p in (self.root / "records").glob("*.json")}
            expected = {p for p in files if p.startswith("records/")}
            if self.max_files is not None:
                files.append(".runtime/storage.json")
        if actual != expected:
            raise IntegrityError("unexpected result items")
        budget_path = self.control / "budget.json"
        if budget_path.exists() and read_json(budget_path)["active"]:
            raise IntegrityError("unsettled requests remain; inspect before completion")
        if review is not None:
            path = self.root / "run-evaluation.json"
            if path.exists() or path.is_symlink():
                if encode(read_json(path)) != encoded:
                    raise IntegrityError("review differs from saved evaluation")
            elif (self.root / COMPLETION_NAME).exists():
                raise IntegrityError("cannot add an evaluation to completed outputs")
            else:
                self.check(reserve_bytes=len(encoded))
                self._persist_json(path, report)
            files.append(path.name)
        for relative in artifacts:
            if (str(relative) in (COMPLETION_NAME, MANIFEST_NAME, LIFECYCLE_NAME) or
                    str(relative).startswith(".runtime/")):
                raise IntegrityError("artifact path is reserved")
            files.append(str(relative))
        hashes = {p: file_digest(self.root, p) for p in sorted(set(files))}
        marker = {"schema": 1, "status": "completed", "run_id": self.run_id,
                  "expected_ids": expected_ids, "files": hashes}
        path = self.root / COMPLETION_NAME
        if path.exists():
            # Older receipts lack provenance; the core receipt alone decides identity.
            existing = read_json(path)
            if {key: existing.get(key) for key in _COMPLETION_CORE} != marker:
                raise IntegrityError("refusing to replace completion receipt")
            return existing
        if not provenance:
            self.check(reserve_bytes=len(encode(marker)))
            self._persist_json(path, marker)
            return marker
        resolved = resolve_provenance(self.root, self.identity, **(overrides or {}))
        entries = manifest_entries(self.root, known=hashes)
        if not entries:
            raise IntegrityError("cannot write a manifest without output artifacts")
        manifest = "".join(f"{sha}  {name}\n" for sha, name in entries).encode("utf-8")
        marker.update(resolved, manifest_sha256=hashlib.sha256(manifest).hexdigest(), completed_at=_now())
        lifecycle_path = self.root / LIFECYCLE_NAME
        self.check(reserve_bytes=len(manifest) + len(encode(marker)) + 512)
        # MANIFEST, completion and a first lifecycle.json, each with a temporary entry.
        self._file_guard(2 * (2 + int(not lifecycle_path.exists())))
        _atomic_bytes(self.root / MANIFEST_NAME, manifest)
        if not lifecycle_path.exists():
            write_lifecycle(self.root, "active", "initial state at completion")
        atomic_json(path, marker)
        return marker


def inspect_run(root):
    """Read-only validation; scheduler success alone never creates usable results."""
    root = Path(root)
    for path in (root.absolute(), *root.absolute().parents, root / ".runtime", root / "records", root / ".runtime/receipts"):
        if path.is_symlink():
            raise IntegrityError(f"symlink inspection target: {path}")
    identity = read_json(root / ".runtime" / "identity.json")
    if identity["run_id"] != digest(identity["identity"]):
        raise IntegrityError("invalid run identity")
    storage_path = root / ".runtime/storage.json"
    policy = read_json(storage_path) if storage_path.exists() else {"schema": 1, "backend": "json", "max_files": None}
    if not isinstance(policy, dict) or set(policy) != {"schema", "backend", "max_files"} or policy["schema"] != 1:
        raise IntegrityError("invalid storage policy")
    store = RunStore(root, identity["identity"], backend=policy["backend"], max_files=policy["max_files"])
    valid, invalid = [], []
    failures = 0
    if store._packed is not None:
        try:
            initialized = root / store._packed_files()[2]
            if read_json(initialized) != store._packed_receipt():
                raise IntegrityError("invalid packed initialization receipt")
            for directory in (root / "records", root / ".runtime/receipts"):
                if directory.exists() and any(directory.iterdir()):
                    raise IntegrityError("unexpected JSON representation in packed run")
            for row in store._packed.rows():
                try:
                    valid.append(store._packed.decode_item(row)["task_id"])
                except (ValueError, KeyError, TypeError) as exc:
                    invalid.append({"path": store._packed.path.name, "error": str(exc)})
            failures = store._packed.failure_count()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            invalid.append({"path": store._packed.path.name, "error": str(exc)})
    else:
        for path in sorted((root / "records").glob("*.json")):
            try:
                record = read_json(path)
                task_id = record["task_id"]
                expected, _ = store._paths(task_id)
                if expected != path or store.load(task_id) is None:
                    raise IntegrityError("unexpected item path")
                valid.append(task_id)
            except (ValueError, KeyError, OSError) as exc:
                invalid.append({"path": str(path), "error": str(exc)})
        failures = len(list((root / "failures").glob("*.json")))
    complete, error = False, None
    marker_path = root / "completion.json"
    if marker_path.exists():
        try:
            marker = read_json(marker_path)
            if (marker["schema"] != 1 or marker["status"] != "completed" or
                    marker["run_id"] != store.run_id or invalid or
                    len(set(marker["expected_ids"])) != len(marker["expected_ids"]) or
                    set(valid) != set(marker["expected_ids"])):
                raise IntegrityError("completion item coverage differs")
            required = (set(store._packed_files()) if store._packed is not None
                        else {str(p.relative_to(root)) for task in valid for p in store._paths(task)})
            if storage_path.exists():
                required.add(".runtime/storage.json")
            if not required.issubset(marker["files"]):
                raise IntegrityError("completion is missing item hashes")
            for relative, sha in marker["files"].items():
                if file_digest(root, relative) != sha:
                    raise IntegrityError(f"completion hash differs: {relative}")
            # Receipts written before manifests existed remain valid without one.
            if "manifest_sha256" in marker and not manifest_matches(root, marker):
                raise IntegrityError("MANIFEST.sha256 differs from the completion receipt")
            complete = True
        except (ValueError, KeyError, OSError) as exc:
            error = str(exc)
    budget = root / ".runtime" / "budget.json"
    evaluation = None
    if complete and "run-evaluation.json" in marker["files"]:
        report = read_json(root / "run-evaluation.json")
        if isinstance(report, dict) and report.get("run_id") == store.run_id:
            evaluation = report.get("evaluation")
    return {"run_id": store.run_id, "completed": complete, "usable_items": len(valid),
            "evaluation": evaluation,
            "unit": "unique task IDs", "invalid_items": invalid, "completion_error": error,
            "failed_attempts": failures,
            "budget": read_json(budget) if budget.exists() else None}
