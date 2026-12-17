"""Seed available random number generators and record the settings."""

from __future__ import annotations

import importlib
import os
import random
from types import ModuleType
from typing import TypedDict


class SeedRecord(TypedDict):
    """Metadata describing the seed and the generators reached."""

    seed: int
    deterministic: bool
    seeded: list[str]
    skipped: dict[str, str]
    pythonhashseed: str | None


def _optional_import(name: str, skipped: dict[str, str]) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ImportError as error:
        skipped[name] = f"Import failed: {error}"
        return None


def seed_everything(seed: int, *, deterministic: bool = False) -> SeedRecord:
    """Seed Python, NumPy, and torch generators available in this process.

    Args:
        seed: An integer in the range [0, 2**32).
        deterministic: Enable deterministic torch algorithms when torch is available.

    Returns:
        Run metadata including seeded generators, skips, and PYTHONHASHSEED.

    Raises:
        ValueError: The seed is outside the supported integer range.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in the range [0, 2**32)")

    random.seed(seed)
    seeded = ["random"]
    skipped: dict[str, str] = {}
    numpy = _optional_import("numpy", skipped)
    if numpy is not None:
        numpy.random.seed(seed)
        seeded.append("numpy")

    torch = _optional_import("torch", skipped)
    if torch is not None:
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        seeded.append("torch")
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            seeded.append("torch.cuda")
        else:
            skipped["torch.cuda"] = "CUDA is unavailable"

    return {
        "seed": seed,
        "deterministic": deterministic,
        "seeded": seeded,
        "skipped": skipped,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
