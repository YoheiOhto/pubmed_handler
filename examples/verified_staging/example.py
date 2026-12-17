"""割当後に固定入力を scratch にコピーし、SHA-256 と実行環境を照合する"""
import hashlib
from pathlib import Path

from lib.research_runtime.checks import input_paths, preflight, runtime_snapshot


def stage(root, manifest, names, scratch, packages, expected):
    """Caller supplies an allocated node's fresh scratch directory and fixed manifest."""
    observed = runtime_snapshot(packages)
    check = preflight(observed, expected)
    if not check["passed"]:
        raise ValueError(check)
    paths = input_paths(root, manifest, names)
    scratch = Path(scratch)
    if scratch.resolve(strict=True) != scratch or any(scratch.iterdir()):
        raise ValueError("use a fresh, absolute scratch directory")
    for name, src in paths.items():
        dest = Path(scratch) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256()
        with src.open("rb") as reader, dest.open("xb") as writer:
            while block := reader.read(1024 * 1024):
                writer.write(block)
        with dest.open("rb") as reader:
            while block := reader.read(1024 * 1024):
                sha.update(block)
        if sha.hexdigest() != next(row["sha256"] for row in manifest["files"] if row["path"] == name):
            raise ValueError(name)
    return check
