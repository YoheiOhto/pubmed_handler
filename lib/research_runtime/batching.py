"""Record-keeping wrapper around accelerate's out-of-memory batch-size back-off.

Imports only the standard library at module import time; accelerate is imported
lazily when the wrapper runs.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
from typing import Any, TypeVar

T = TypeVar("T")


class BatchSizeFloorError(RuntimeError):
    """The batch size dropped below the approved minimum after out-of-memory errors."""


def run_with_oom_backoff(function: Callable[[int], T], *, starting_batch_size: int,
                         minimum_batch_size: int = 1) -> tuple[T, dict[str, Any]]:
    """Run ``function(batch_size)`` with ``accelerate.utils.find_executable_batch_size``.

    accelerate detects out-of-memory errors, clears the device cache and decides
    the next smaller batch size; this wrapper only records the attempts and
    enforces a floor. Non-OOM errors propagate unchanged.

    Use this only for inference or scoring whose per-item results do not depend
    on batch composition. For training, a changed batch size changes the
    effective batch size, which is a scientific condition: do not use it there
    without an approved plan that allows it.

    Args:
        function: Callable taking the batch size as its only argument.
        starting_batch_size: First batch size to try (positive int).
        minimum_batch_size: Smallest acceptable batch size (positive int, at most
            ``starting_batch_size``).

    Returns:
        ``(result, record)`` where record is ``{"starting_batch_size",
        "final_batch_size", "attempted_batch_sizes"}`` for the run metadata.

    Raises:
        ValueError: On invalid batch-size arguments.
        ModuleNotFoundError: If accelerate is not installed.
        BatchSizeFloorError: If accelerate proposes a size below ``minimum_batch_size``.
    """
    for name, value in (("starting_batch_size", starting_batch_size), ("minimum_batch_size", minimum_batch_size)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if minimum_batch_size > starting_batch_size:
        raise ValueError("minimum_batch_size must not exceed starting_batch_size")
    if not callable(function):
        raise ValueError("function must be callable")
    try:
        utils = importlib.import_module("accelerate.utils")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError("run_with_oom_backoff needs the optional package 'accelerate' in the experiment "
                                  "environment (this runtime does not install packages)") from error
    attempted: list[int] = []

    def attempt(batch_size: int) -> T:
        if batch_size < minimum_batch_size:
            raise BatchSizeFloorError(f"batch size {batch_size} is below the minimum {minimum_batch_size}; "
                                      f"attempted {attempted}")
        attempted.append(batch_size)
        return function(batch_size)

    result = utils.find_executable_batch_size(attempt, starting_batch_size=starting_batch_size)()
    return result, {"starting_batch_size": starting_batch_size, "final_batch_size": attempted[-1],
                    "attempted_batch_sizes": list(attempted)}
