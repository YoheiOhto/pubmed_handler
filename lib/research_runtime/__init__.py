"""Portable, stdlib-only research execution controls (Linux Slurm/PBS)."""

from .store import (IntegrityError, Limits, RunStore, StopRequested, digest, inspect_run, plan_sha256,
                    write_lifecycle)
from .batching import BatchSizeFloorError, run_with_oom_backoff
from .llm import generate_async, generate_batched, parse_structured, structured_output_params, structured_outputs_config
from .process import supervise
from .progress import Progress, read_progress
from .queue import inspect_queue
from .shards import current_shard, shard_bounds, shard_plan, verify_shards
from .workers import apply_thread_environment, bounded_map, plan_workers
from .config import ConfigError, LoadedConfig, check_upstream, expand_variables, load_config
from .seeds import seed_everything

__all__ = ["IntegrityError", "Limits", "RunStore", "StopRequested", "digest", "inspect_run", "plan_sha256",
           "write_lifecycle", "supervise",
           "Progress", "read_progress", "inspect_queue", "bounded_map", "plan_workers",
           "apply_thread_environment", "shard_bounds", "shard_plan", "current_shard", "verify_shards",
           "ConfigError", "LoadedConfig", "load_config", "expand_variables", "check_upstream", "seed_everything",
           "BatchSizeFloorError", "run_with_oom_backoff",
           "generate_async", "generate_batched", "parse_structured", "structured_output_params", "structured_outputs_config"]
