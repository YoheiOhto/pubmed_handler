"""Allocation-aware worker planning and bounded submission to an existing executor."""

from concurrent.futures import FIRST_COMPLETED, wait
from collections.abc import Mapping, MutableMapping
import math
import os
from typing import Any


def validate_worker_config(*, approved_workers, threads_per_worker=1, allocated_cpus=None,
                           allocated_memory_bytes=None, measured_worker_memory_bytes=None,
                           baseline_memory_bytes=0, memory_headroom=1.25):
    """Validate policy shape without treating the login host as the execution machine."""
    for name, value in (("approved_workers", approved_workers), ("threads_per_worker", threads_per_worker)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if allocated_cpus is not None and (type(allocated_cpus) is not int or allocated_cpus <= 0):
        raise ValueError("allocated_cpus must be a positive per-process allocation")
    if type(baseline_memory_bytes) is not int or baseline_memory_bytes < 0:
        raise ValueError("baseline memory must be nonnegative")
    if type(memory_headroom) not in (int, float) or not math.isfinite(memory_headroom) or memory_headroom < 1:
        raise ValueError("memory_headroom must be finite and at least one")
    if (allocated_memory_bytes is None) != (measured_worker_memory_bytes is None):
        raise ValueError("memory planning needs both allocation memory and measured per-worker memory")
    if allocated_memory_bytes is not None and any(type(value) is not int or value <= 0 for value in
                                                 (allocated_memory_bytes, measured_worker_memory_bytes)):
        raise ValueError("allocation and measured worker memory must be positive integers")


def plan_workers(*, approved_workers, threads_per_worker=1, allocated_cpus=None,
                 allocated_memory_bytes=None, measured_worker_memory_bytes=None,
                 baseline_memory_bytes=0, memory_headroom=1.25):
    """Memory inputs must come from the allocation/plan and a representative probe."""
    validate_worker_config(approved_workers=approved_workers, threads_per_worker=threads_per_worker,
                           allocated_cpus=allocated_cpus, allocated_memory_bytes=allocated_memory_bytes,
                           measured_worker_memory_bytes=measured_worker_memory_bytes,
                           baseline_memory_bytes=baseline_memory_bytes, memory_headroom=memory_headroom)
    cpu_bounds = []
    slurm_cpus_per_task = None
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        scheduler_cpus = os.environ["SLURM_CPUS_PER_TASK"]
        if not scheduler_cpus.isdigit() or int(scheduler_cpus) <= 0:
            raise ValueError("invalid SLURM_CPUS_PER_TASK")
        slurm_cpus_per_task = int(scheduler_cpus)
        cpu_bounds.append(slurm_cpus_per_task)
    if allocated_cpus is not None:
        cpu_bounds.append(allocated_cpus)
    if not cpu_bounds:
        raise ValueError("need SLURM_CPUS_PER_TASK or explicit per-process allocated_cpus; do not use host CPU count")
    affinity_cpus = None
    if hasattr(os, "sched_getaffinity"):
        affinity_cpus = len(os.sched_getaffinity(0))
        cpu_bounds.append(affinity_cpus)
    cpu_limit = min(cpu_bounds)
    workers = min(approved_workers, cpu_limit // threads_per_worker)
    memory_checked = allocated_memory_bytes is not None and measured_worker_memory_bytes is not None
    if memory_checked:
        available = max(0, allocated_memory_bytes - baseline_memory_bytes)
        workers = min(workers, int(available // (measured_worker_memory_bytes * memory_headroom)))
    if not workers:
        raise ValueError("allocation has no room for one worker with the declared threads/memory")
    thread_environment = {
        name: str(threads_per_worker)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "POLARS_MAX_THREADS",
                     "ARROW_NUM_THREADS")
    }
    thread_environment["TOKENIZERS_PARALLELISM"] = (
        "false" if workers > 1 or threads_per_worker == 1 else "true"
    )
    return dict(workers=workers, approved_workers=approved_workers, threads_per_worker=threads_per_worker,
                cpu_limit=cpu_limit, total_worker_threads=workers * threads_per_worker,
                memory_checked=memory_checked, affinity_cpus=affinity_cpus,
                slurm_cpus_per_task=slurm_cpus_per_task, thread_environment=thread_environment)


def apply_thread_environment(
    plan: Mapping[str, Any],
    environ: MutableMapping[str, str] | None = None,
    *,
    override: bool = False,
) -> dict:
    """Apply planned thread settings before importing libraries or starting workers.

    Args:
        plan: Worker allocation returned by plan_workers.
        environ: Mapping to update. Defaults to the process environment.
        override: Whether to replace existing values that differ from the plan.

    Returns:
        Allocation and applied settings for run metadata.

    Raises:
        ValueError: A setting conflicts with the plan and override is false.
    """
    target = os.environ if environ is None else environ
    settings = dict(plan["thread_environment"])
    if not override:
        for name, value in settings.items():
            if name in target and target[name] != value:
                raise ValueError(f"conflicting thread setting: {name}")
    record = {
        "workers": plan["workers"],
        "threads_per_worker": plan["threads_per_worker"],
        "cpu_limit": plan["cpu_limit"],
        "affinity_cpus": plan.get("affinity_cpus"),
        "slurm_cpus_per_task": plan.get("slurm_cpus_per_task"),
        "environment": settings,
    }
    target.update(settings)
    return record


def bounded_map(executor, function, items, *, max_pending, check=lambda: None, poll_seconds=0.25):
    """Yield (item, result) in completion order, with a bounded number of futures.

    Caller owns executor shutdown; use the process supervisor for uncooperative workers.
    This bounds local work, not external-model requests. Reserve those separately.
    """
    if type(max_pending) is not int or max_pending <= 0:
        raise ValueError("max_pending must be a positive integer")
    if type(poll_seconds) not in (int, float) or not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("poll_seconds must be finite and positive")
    source = iter(items)
    pending = {}
    exhausted = False
    try:
        while pending or not exhausted:
            check()
            while not exhausted and len(pending) < max_pending:
                check()
                try:
                    item = next(source)
                except StopIteration:
                    exhausted = True
                    break
                check()  # No new work after a stop noticed during input preparation.
                pending[executor.submit(function, item)] = item
            if not pending:
                break
            finished, _ = wait(pending, timeout=poll_seconds, return_when=FIRST_COMPLETED)
            check()
            for future in finished:
                item = pending.pop(future)
                yield item, future.result()
    finally:
        for future in pending:
            future.cancel()
