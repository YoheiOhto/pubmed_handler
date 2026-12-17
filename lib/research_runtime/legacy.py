"""Offline import from an explicitly approved inventory. Originals remain in place."""
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

from .store import IntegrityError, digest, encode, plan_sha256
from .storage import EXPERIMENT_FILES, experiment_base


def inventory(source, *, _locked=False):
    """Return stable relative names, owners and hashes, never follow links."""
    def fail(error):
        raise error
    root = Path(source).absolute()
    if not root.is_dir() or root.resolve() != root or root.stat().st_uid != os.getuid():
        raise IntegrityError("invalid source")
    files = {}
    for directory, dirs, names in os.walk(root, onerror=fail):
        folder = Path(directory)
        if any((folder / name).is_symlink() for name in dirs):
            raise IntegrityError("linked directory")
        for name in names:
            path = folder / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                raise IntegrityError("unowned or indirect evidence")
            with path.open("rb") as stream:
                if not _locked and name in ("owner.lock", ".admission.lock"):
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                files[path.relative_to(root).as_posix()] = dict(uid=info.st_uid, bytes=info.st_size,
                                                              sha256=hash_stream(stream))
    return files


def hash_stream(stream):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def verify(archive, manifest):
    entries = manifest["files"]
    expected = {"files/" + name for name in entries} | {"inventory.json"}
    if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
        raise IntegrityError("archive inventory mismatch")
    if archive.read("inventory.json") != encode(manifest):
        raise IntegrityError("archive identity mismatch")
    for name, data in entries.items():
        with archive.open("files/" + name) as stream:
            if hash_stream(stream) != data["sha256"]:
                raise IntegrityError("legacy file digest mismatch")


def reference(source, *, owner, evidence):
    """Record every file, without interpreting any of them as predictions."""
    root = Path(source).absolute()
    files = inventory(root)
    if not owner or not evidence or not files:
        raise IntegrityError("missing legacy owner, evidence or files")
    return dict(source=str(root), experiment=root.name, owner=owner, evidence=evidence,
                mode="reference", files=files, items={})


def _reference_only(manifest):
    mode = manifest.get("mode", "import")
    if mode not in ("reference", "import") or (mode == "reference" and manifest["items"] != {}):
        raise IntegrityError("invalid legacy import mode")
    return mode == "reference"


def _scope(source, archive, manifest, approved_digest):
    root = Path(source).absolute()
    dest = Path(archive).absolute()
    if (not manifest["files"] or digest(manifest) != approved_digest or manifest["experiment"] != root.name
            or manifest["source"] != str(root) or not manifest["owner"] or not manifest["evidence"]
            or dest.resolve() != dest or dest.is_relative_to(root) or dest.exists() or "outputs" in dest.parts
            or dest.suffix != ".zip" or not dest.parent.is_dir()):
        raise IntegrityError("invalid scope or archive destination")
    for name in manifest["files"]:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise IntegrityError("invalid evidence name")
    return root, dest


def freeze(source, archive, manifest, *, approved_digest):
    """Called only after human approval and independent scheduler quiescence checks."""
    root, dest = _scope(source, archive, manifest, approved_digest)
    entries = manifest["files"]
    if ((not _reference_only(manifest) and not manifest["items"])
            or any(not isinstance(k, str) or not k for k in manifest["items"])
            or set(manifest["items"].values()) - entries.keys()
            or len(set(manifest["items"].values())) != len(manifest["items"])):
        raise IntegrityError("unregistered or duplicate prediction")
    _archive(root, dest, manifest, lambda locked: inventory(root, _locked=locked))


def _archive(root, dest, manifest, snapshot, held=()):
    """Hash before, write a new ZIP, verify it, hash again, publish without overwriting, verify."""
    entries = manifest["files"]
    with contextlib.ExitStack() as locks:
        for handle in held:
            locks.enter_context(handle)
        if snapshot(False) != entries:
            raise IntegrityError("unregistered or changed output")
        for name in sorted(entries):
            if Path(name).name in (".admission.lock", "owner.lock"):
                handle = locks.enter_context((root / name).open("rb"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        needed = sum(row["bytes"] + 1024 + len(name.encode()) * 2 for name, row in entries.items())
        if shutil.disk_usage(dest.parent).free < needed + len(encode(manifest)) + (1 << 20):
            raise IntegrityError("insufficient archive capacity")
        with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
            stage = Path(temporary) / "archive"
            with zipfile.ZipFile(stage, "x") as output:
                output.writestr("inventory.json", encode(manifest))
                for name in entries:
                    output.write(root / name, "files/" + name)
            with zipfile.ZipFile(stage) as saved:
                verify(saved, manifest)
            if snapshot(True) != entries:
                raise IntegrityError("source changed while archiving")
            stage.chmod(0o400)
            with stage.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(stage, dest)
        with zipfile.ZipFile(dest) as saved:
            verify(saved, manifest)


LOCKS = ("owner.lock", ".admission.lock")


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def paired_inventory(source, peer, *, _locked=False):
    """Like inventory, but accept a file with exactly two links when the other link is
    peer/<same relative name> on the same device and inode. Any other link is refused."""
    def fail(error):
        raise error
    root, peer = Path(source).absolute(), Path(peer).absolute()
    if not root.is_dir() or root.resolve() != root or root.stat().st_uid != os.getuid():
        raise IntegrityError("invalid source")
    files = {}
    for directory, dirs, names, fd in os.fwalk(root, onerror=fail):
        folder = Path(directory)
        if folder.resolve() != folder or os.fstat(fd).st_uid != os.getuid():
            raise IntegrityError("invalid source directory")
        if any((folder / name).is_symlink() for name in dirs):
            raise IntegrityError("linked directory")
        for name in names:
            path = folder / name
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            shared = info.st_nlink == 2
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or (info.st_nlink != 1 and not shared)):
                raise IntegrityError("unowned or indirect evidence")
            relative = path.relative_to(root)
            alias = peer / relative
            if shared and (name in LOCKS or not os.path.lexists(alias) or alias.resolve(strict=True) != alias
                           or alias.parent.samefile(folder) or _identity(alias.lstat()) != _identity(info)):
                raise IntegrityError("unregistered hard link")
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as stream:
                if _identity(os.fstat(stream.fileno())) != _identity(info):
                    raise IntegrityError("file changed before inventory")
                if not _locked and name in LOCKS:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                row = dict(uid=info.st_uid, bytes=info.st_size, sha256=hash_stream(stream))
                if (_identity(path.lstat()) != _identity(info)
                        or (shared and (alias.resolve(strict=True) != alias
                                        or _identity(alias.lstat()) != _identity(info)))):
                    raise IntegrityError("file changed during inventory")
                row.update(device=info.st_dev, inode=info.st_ino, links=info.st_nlink, ctime_ns=info.st_ctime_ns)
                files[relative.as_posix()] = row
    return files


def _paired_scope(root, peer, links):
    """The peer is a different experiment below the same outputs directory."""
    if (type(links) is not int or links < 1 or not peer.is_dir() or peer.resolve() != peer
            or peer.stat().st_uid != os.getuid() or not peer.is_relative_to(root.parent)
            or peer == root.parent or peer.relative_to(root.parent).parts[0] == root.name
            or root.is_relative_to(peer)):
        raise IntegrityError("invalid paired scope")


def _paired_snapshot(root, peer, links, locked=False):
    """Inventory both sides: every multiply linked file in the peer tree must be a declared partner."""
    def fail(error):
        raise error
    files = paired_inventory(root, peer, _locked=locked)
    count = 0
    for directory, _, names in os.walk(peer, onerror=fail):
        for name in names:
            path = Path(directory) / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink == 1:
                continue
            row = files.get(path.relative_to(peer).as_posix())
            if (info.st_nlink != 2 or row is None or row["links"] != 2
                    or (row["device"], row["inode"]) != (info.st_dev, info.st_ino)):
                raise IntegrityError("unregistered hard link in peer")
            count += 1
    if count != links or sum(row["links"] == 2 for row in files.values()) != links:
        raise IntegrityError("unexpected shared file count")
    return files


def paired_reference(source, *, peer, links, owner, evidence):
    """Manifest for freeze_paired: `links` files of source are shared with peer/<same name>."""
    root, peer = Path(source).absolute(), Path(peer).absolute()
    if not owner or not evidence:
        raise IntegrityError("missing legacy owner or evidence")
    _paired_scope(root, peer, links)
    return dict(mode="paired", source=str(root), peer=str(peer), links=links, experiment=root.name,
                owner=owner, evidence=evidence, files=_paired_snapshot(root, peer, links), items={})


def freeze_paired(source, archive, manifest, *, peer, links, approved_digest):
    """Freeze a tree sharing exactly `links` files with the approved peer tree into a new ZIP.

    Called only after human approval and independent scheduler quiescence checks for both
    experiments. Neither tree is modified. Pairing, ownership, link counts and every hash are
    checked before and after writing; the published ZIP is verified again. Not importable."""
    root, dest = _scope(source, archive, manifest, approved_digest)
    peer = Path(peer).absolute()
    _paired_scope(root, peer, links)
    if (manifest.get("mode") != "paired" or manifest["items"] != {} or manifest["peer"] != str(peer)
            or manifest["links"] != links or dest.is_relative_to(peer)):
        raise IntegrityError("invalid paired manifest")
    held = []
    try:
        for parent in peer.parents:
            if parent == root.parent:
                break
            for name in (".admission.lock", ".runtime/owner.lock", "owner.lock"):
                if os.path.lexists(parent / name):
                    held.append(_shared_lock(parent / name))
        for directory, _, names in os.walk(peer, onerror=_raise):
            for name in sorted(set(LOCKS).intersection(names)):
                held.append(_shared_lock(Path(directory) / name))
    except BaseException:
        for handle in held:
            handle.close()
        raise
    _archive(root, dest, manifest, lambda locked: _paired_snapshot(root, peer, links, locked), held)


def _raise(error):
    raise error


def _shared_lock(path):
    """Hold a shared lock so that no peer writer can take its exclusive lock meanwhile."""
    handle = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
    try:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise IntegrityError("invalid peer writer lock")
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def restore(run, archive, manifest, expected_ids, *, approved_digest, decode, validate):
    """Import verified predictions under RunStore ownership. Return IDs still absent."""
    expected = list(expected_ids)
    items = manifest["items"]
    if (_reference_only(manifest) or digest(manifest) != approved_digest or run.identity.get("legacy_sha256") != approved_digest
            or run.root.parent.name != manifest["experiment"] or run.root.resolve().is_relative_to(Path(manifest["source"]))
            or len(expected) != len(set(expected)) or not set(items) <= set(expected)
            or not run.experiment or run.backend not in ("sqlite", "jsonl")):
        raise IntegrityError("wrong migration destination or item identity")
    return _import(run, [(archive, manifest)], expected, decode, validate)


def migration(sources, project, experiment, variant, expected_ids):
    """Build a reviewable ledger. No writes, grants, or redirection of outputs."""
    project = Path(project).absolute()
    if (not re.fullmatch(r"[0-9]{4}_[A-Za-z0-9_-]+", experiment)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", variant) or variant == "reports"
            or not sources or project.resolve(strict=True) != project or project.stat().st_uid != os.getuid()):
        raise IntegrityError("invalid migration checkout or experiment")
    plan = project / "experiments" / experiment / "plan.md"
    target = project / "outputs" / experiment / variant
    if (plan.resolve(strict=True) != plan or target.resolve() != target
            or any(p.exists() and (not p.is_dir() or p.stat().st_uid != os.getuid())
                   for p in (target, target.parent, target.parent.parent))):
        raise IntegrityError("use an independent physical checkout and output store")
    ids = list(expected_ids)
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise IntegrityError("invalid migration IDs")
    seen, roots, records = set(), set(), {}
    for label, manifest in sources.items():
        root = Path(manifest["source"])
        items = manifest["items"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", label) or manifest["experiment"] != experiment
                or not manifest["owner"] or not manifest["evidence"] or root.stat().st_uid != os.getuid()
                or root.name != experiment or root.resolve(strict=True) != root
                or any(root.is_relative_to(other) or other.is_relative_to(root)
                       for other in [*roots, target.parent])
                or not manifest["files"] or (not _reference_only(manifest) and not items)
                or seen.intersection(items) or set(items.values()) - manifest["files"].keys()
                or len(set(items.values())) != len(items)):
            raise IntegrityError("overlapping stores, unknown files or duplicate legacy IDs")
        roots.add(root)
        seen.update(items)
        count = len(manifest["files"])
        records[label] = dict(source=str(root), manifest_sha256=digest(manifest),
                              files=count, over_limit=count > EXPERIMENT_FILES)
        if _reference_only(manifest):
            records[label]["mode"] = "reference"
    if seen - set(ids):
        raise IntegrityError("unknown migration ID")
    return dict(schema=1, sources=records, project=str(project), experiment=experiment, variant=variant,
                destination=str(target), plan_sha256=plan_sha256(plan), expected_sha256=digest(ids),
                file_limit=EXPERIMENT_FILES)


def migration_root(ledger, *, approved_digest):
    """Use the same binding when opening the writer and when reading its results."""
    if (digest(ledger) != approved_digest or ledger.get("schema") != 1
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", ledger["variant"])
            or os.environ.get("PROJECT_ROOT") != ledger["project"]
            or os.environ.get("EXP_NAME") != ledger["experiment"] or ledger["file_limit"] != EXPERIMENT_FILES):
        raise IntegrityError("migration approval, checkout or experiment mismatch")
    project = Path(ledger["project"])
    plan = project / "experiments" / ledger["experiment"] / "plan.md"
    root = experiment_base("outputs") / ledger["variant"]
    if (str(root) != ledger["destination"] or root.resolve() != root
            or root.parent != project / "outputs" / ledger["experiment"]
            or plan.resolve(strict=True) != plan or plan_sha256(plan) != ledger["plan_sha256"]):
        raise IntegrityError("migration output or approved plan changed")
    return root


def restore_many(run, archives, sources, ledger, expected_ids, *, approved_digest, decode, validate):
    """Validate every origin and every ID before saving anything into one RunStore."""
    expected = list(expected_ids)
    target = migration_root(ledger, approved_digest=approved_digest)
    if (set(archives) != set(sources) or run.root != target or run.experiment != target.parent
            or run.backend not in ("sqlite", "jsonl") or run.identity.get("legacy_sha256") != approved_digest
            or migration(sources, ledger["project"], ledger["experiment"], ledger["variant"], expected) != ledger):
        raise IntegrityError("wrong archive set, ledger or destination")
    for label, manifest in sources.items():
        if inventory(manifest["source"]) != manifest["files"]:
            raise IntegrityError("legacy source changed: " + label)
    return _import(run, [(archives[k], sources[k]) for k in sorted(sources)], expected, decode, validate)


def _import(run, bundles, expected, decode, validate):
    run.check()
    if set(run._packed.task_ids()) - set(expected):
        raise IntegrityError("unregistered output in migration destination")
    with contextlib.ExitStack() as stack:
        opened = []
        for archive, manifest in bundles:
            saved = stack.enter_context(zipfile.ZipFile(archive))
            verify(saved, manifest)
            opened.append((saved, manifest["items"]))
        for writing in (False, True):
            for saved, items in opened:
                for key, name in items.items():
                    run.check()
                    actual, value = decode(saved.read("files/" + name))
                    if actual != key or validate(key, value) is not True:
                        raise IntegrityError("legacy prediction ID or validation mismatch")
                    previous = run.load(key)
                    if previous is not None and digest(previous["value"]) != digest(value):
                        raise IntegrityError("conflicting resumed prediction")
                    if writing and previous is None:
                        run.save(key, value)
                        if digest(run.load(key)["value"]) != digest(value):
                            raise IntegrityError("restored value mismatch")
    missing = []
    for key in expected:
        saved = run.load(key)
        if saved is None:
            missing.append(key)
        elif validate(key, saved["value"]) is not True:
            raise IntegrityError("invalid resumed output")
    return missing
