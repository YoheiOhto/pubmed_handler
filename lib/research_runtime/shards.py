"""Plan and verify contiguous shards for zero-based Slurm arrays."""

from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import os
import re


def shard_bounds(n_items: int, n_shards: int, index: int) -> tuple[int, int]:
    """Find the half-open range of a balanced contiguous shard.

    Args:
        n_items: Total number of items, which may be zero.
        n_shards: Positive number of shards.
        index: Zero-based shard index.

    Returns:
        Start and stop offsets. The first shards receive any remainder.

    Raises:
        ValueError: An argument is not an integer or is out of range.
    """
    if type(n_items) is not int or n_items < 0:
        raise ValueError("n_items must be a nonnegative integer")
    if type(n_shards) is not int or n_shards < 1:
        raise ValueError("n_shards must be a positive integer")
    if type(index) is not int or not 0 <= index < n_shards:
        raise ValueError("index must be an integer in the shard range")
    size, remainder = divmod(n_items, n_shards)
    start = index * size + min(index, remainder)
    return start, start + size + (index < remainder)


def _copy_ids(ids: Sequence[str]) -> list[str]:
    if (not isinstance(ids, Sequence) or isinstance(ids, (str, bytes))
            or any(not isinstance(item, str) or not item for item in ids)):
        raise ValueError("IDs must be a sequence of non-empty strings")
    return list(ids)


def _ids_sha256(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def shard_plan(item_ids: Sequence[str], n_shards: int) -> dict:
    """Build a deterministic, JSON-serializable shard plan.

    Args:
        item_ids: Ordered unique non-empty IDs.
        n_shards: Positive number of shards.

    Returns:
        Plan with bounds, ordered IDs for exact verification, and SHA-256
        hashes of the full and per-shard sequences joined by LF and encoded
        as UTF-8, with no added trailing delimiter.

    Raises:
        ValueError: Invalid shard count, invalid IDs, or duplicate IDs.
    """
    ids = _copy_ids(item_ids)
    shard_bounds(len(ids), n_shards, 0)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item IDs")
    shards = []
    for index in range(n_shards):
        start, stop = shard_bounds(len(ids), n_shards, index)
        shards.append(dict(index=index, start=start, stop=stop,
                           ids_sha256=_ids_sha256(ids[start:stop])))
    return dict(schema_version=1, n_items=len(ids), n_shards=n_shards,
                ids_sha256=_ids_sha256(ids), shards=shards, item_ids=ids)


def _array_int(environ: Mapping[str, str], name: str) -> int:
    value = environ.get(name)
    if not isinstance(value, str) or re.fullmatch(r"[+-]?[0-9]+", value) is None:
        raise ValueError(f"{name} must be an integer")
    return int(value)


def current_shard(plan: dict, environ: Mapping[str, str] | None = None) -> dict:
    """Look up the planned shard for the current Slurm task.

    Args:
        plan: Frozen plan returned by shard_plan.
        environ: Slurm environment. Defaults to the process environment.

    Returns:
        The selected entry in the plan.

    Raises:
        ValueError: The task ID is missing or invalid, or Slurm array metadata
            or the selected plan entry is inconsistent with the plan.
    """
    environ = os.environ if environ is None else environ
    index = _array_int(environ, "SLURM_ARRAY_TASK_ID")
    n_shards = plan["n_shards"]
    if not 0 <= index < n_shards:
        raise ValueError("SLURM_ARRAY_TASK_ID is outside the plan range")
    for name, expected in (("SLURM_ARRAY_TASK_MIN", 0),
                           ("SLURM_ARRAY_TASK_COUNT", n_shards)):
        if name in environ and _array_int(environ, name) != expected:
            raise ValueError(f"{name} does not match the shard plan")
    start, stop = shard_bounds(plan["n_items"], n_shards, index)
    shards = plan["shards"]
    if len(shards) != n_shards:
        raise ValueError("shard entry count does not match the plan")
    entry = shards[index]
    if (entry["index"], entry["start"], entry["stop"]) != (index, start, stop):
        raise ValueError("selected shard entry does not match the plan bounds")
    return entry


def verify_shards(plan: dict, observed: Mapping[int, Sequence[str]]) -> dict:
    """Check that every shard produced its planned IDs in order.

    Args:
        plan: Frozen plan returned by shard_plan.
        observed: Produced ID sequences keyed by the shard indices that ran.
            Include completed empty shards with an empty sequence.

    Returns:
        Completeness and sorted shard and ID diagnostics. Missing and extra
        IDs are measured across all outputs. Shard assignment and ID order
        also affect completeness.

    Raises:
        ValueError: The plan is inconsistent or the observations are malformed.
    """
    expected_ids = plan.get("item_ids")
    if shard_plan(expected_ids, plan.get("n_shards")) != plan:
        raise ValueError("inconsistent shard plan")
    if not isinstance(observed, Mapping) or any(type(index) is not int for index in observed):
        raise ValueError("observed shards must be a mapping with integer indices")
    actual = {index: _copy_ids(ids) for index, ids in observed.items()}
    planned_indices = set(range(plan["n_shards"]))
    missing_shards = sorted(planned_indices - actual.keys())
    unexpected_shards = sorted(actual.keys() - planned_indices)
    counts = Counter(item for ids in actual.values() for item in ids)
    expected = set(expected_ids)
    return dict(
        complete=not missing_shards and not unexpected_shards and all(
            actual[entry["index"]] == expected_ids[entry["start"]:entry["stop"]]
            for entry in plan["shards"]
        ),
        missing_shards=missing_shards,
        unexpected_shards=unexpected_shards,
        missing_ids=sorted(expected - counts.keys()),
        duplicate_ids=sorted(item for item, count in counts.items() if count > 1),
        extra_ids=sorted(counts.keys() - expected),
    )
