"""Measured runtime identity, full-request token allowance, and migration gates."""

from datetime import datetime, timezone
import importlib.metadata
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys

from .store import digest


def input_paths(root, manifest, required):
    """Resolve a frozen artifact_manifest selection before the runner's own smoke read.

    Check paths and sizes only. Transfer verification is responsible for SHA-256.
    """
    base = Path(root).resolve(strict=True)
    if not base.is_dir() or manifest.get("schema_version") != 1 or manifest.get("algorithm") != "sha256":
        raise ValueError("expected an existing input root and a SHA-256 artifact manifest")
    sizes = {}
    for item in manifest["files"]:
        name = item["path"]
        path = PurePosixPath(name)
        if (name in sizes or not path.parts or path.is_absolute() or ".." in path.parts
                or path.as_posix() != name or "\\" in name or type(item["bytes"]) is not int
                or item["bytes"] < 0 or not re.fullmatch("[0-9a-f]{64}", item["sha256"])):
            raise ValueError("invalid or duplicate input manifest entry")
        sizes[name] = item["bytes"]
    resolved = {}
    for name in required:
        if name not in sizes or name in resolved:
            raise ValueError(f"missing or duplicate input reference: {name}")
        path = base / name
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size != sizes[name]:
            raise ValueError(f"redirected input or size mismatch: {name}")
        resolved[name] = path
    if not resolved:
        raise ValueError("provide the relative input paths required by the experiment")
    return resolved


def runtime_snapshot(packages=()):
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"architecture": platform.machine(), "python": platform.python_version(),
            "executable": sys.executable, "packages": versions,
            "visible_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "host": platform.node()}


def preflight(observed, expected):
    """Compare explicitly required fields; unavailable evidence is a failed check."""
    if not expected:
        raise ValueError("preflight needs explicit expected runtime fields")
    mismatches = {key: {"expected": value, "observed": observed.get(key)}
                  for key, value in expected.items() if observed.get(key) != value or value is None}
    return {"passed": not mismatches, "mismatches": mismatches,
            "observed": observed, "expected": expected}


def token_allowance(runtime, request_token_ids, *, output_tokens, safety_tokens):
    """Caller supplies IDs from the actual runtime tokenizer, including chat/schema."""
    for key in ("model", "runtime", "tokenizer", "context_window_source"):
        if not runtime.get(key):
            raise ValueError(f"missing runtime evidence: {key}")
    if runtime.get("request_includes_template") is not True:
        raise ValueError("count the complete templated request, including instructions/schema")
    context = runtime.get("context_window")
    cap = runtime.get("input_limit", context)
    if (any(type(x) is not int or x <= 0 for x in (context, cap)) or
            type(output_tokens) is not int or output_tokens <= 0 or
            type(safety_tokens) is not int or safety_tokens < 0):
        raise ValueError("context/input/output limits must be known positive integers")
    if "input_limit" in runtime and not runtime.get("input_limit_source"):
        raise ValueError("input limit needs its runtime source")
    if not isinstance(request_token_ids, list) or any(type(x) is not int or x < 0 for x in request_token_ids):
        raise ValueError("provide actual request token IDs")
    allowance = min(cap, context - output_tokens - safety_tokens)
    return {"fits": len(request_token_ids) <= allowance, "input_tokens": len(request_token_ids),
            "input_allowance": allowance, "output_reservation": output_tokens,
            "safety_tokens": safety_tokens, "request_token_sha256": digest(request_token_ids),
            "runtime": runtime}


def representation_error(reference, candidate):
    """For a small pilot only; large hidden-state analysis belongs to the experiment."""
    if (not reference or len(reference) != len(candidate) or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in [*reference, *candidate])):
        raise ValueError("representations must be finite nonempty vectors of equal length")
    norm_a = math.sqrt(math.fsum(x*x for x in reference))
    norm_b = math.sqrt(math.fsum(x*x for x in candidate))
    if not norm_a or not norm_b:
        raise ValueError("zero-norm representation cannot establish relative/cosine agreement")
    relative = math.sqrt(math.fsum((a-b)**2 for a, b in zip(reference, candidate))) / norm_a
    cosine = 1 - math.fsum(a*b for a, b in zip(reference, candidate)) / (norm_a*norm_b)
    return {"relative_l2": relative, "cosine_distance": max(0.0, cosine)}


def calibration(baseline, candidate, *, score_atol, max_answer_mismatches=0, representation_limits=None):
    """Paired pilot gate. Compare declared answer/score fields; no automatic adoption."""
    if (not isinstance(score_atol, (int, float)) or not math.isfinite(score_atol) or score_atol < 0 or
            type(max_answer_mismatches) is not int or max_answer_mismatches < 0):
        raise ValueError("declare finite nonnegative calibration tolerances")
    if representation_limits is not None:
        if (not representation_limits or set(representation_limits) - {"relative_l2", "cosine_distance"} or
                any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in representation_limits.values())):
            raise ValueError("declare finite nonnegative representation limits")
    errors = []

    def indexed(rows):
        result = {}
        for row in rows:
            key = row["task_id"]
            if not isinstance(key, str) or not key or key in result:
                raise ValueError("pilot IDs must be unique nonempty strings")
            result[key] = row
        return result

    a, b = indexed(baseline), indexed(candidate)
    if not a or set(a) != set(b):
        errors.append("paired pilot coverage differs or is empty")
    mismatches, differences, representation_max = 0, [], {}
    for key in sorted(set(a) & set(b)):
        left, right = a[key], b[key]
        if any(row.get("status") != "ok" for row in (left, right)):
            errors.append(f"{key}: missing/failed judgment")
            continue
        if (not left.get("input_token_sha256") or
                left["input_token_sha256"] != right.get("input_token_sha256")):
            errors.append(f"{key}: full input token IDs differ")
        if any("answer" not in row or "score" not in row for row in (left, right)):
            errors.append(f"{key}: missing answer/score")
            continue
        mismatches += left["answer"] != right["answer"]
        scores = [left["score"], right["score"]]
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in scores):
            errors.append(f"{key}: nonfinite/non-numeric score")
            continue
        differences.append(abs(scores[0] - scores[1]))
        if representation_limits is not None:
            left_layers, right_layers = left.get("representations", {}), right.get("representations", {})
            if not left_layers or set(left_layers) != set(right_layers):
                errors.append(f"{key}: missing/unpaired representation layers")
                continue
            for layer in left_layers:
                try:
                    measured = representation_error(left_layers[layer], right_layers[layer])
                    for metric, limit in representation_limits.items():
                        representation_max[metric] = max(representation_max.get(metric, 0), measured[metric])
                        if measured[metric] > limit:
                            errors.append(f"{key}/{layer}: {metric} exceeds declared limit")
                except ValueError as exc:
                    errors.append(f"{key}/{layer}: {exc}")
    maximum = max(differences, default=None)
    passed = (not errors and mismatches <= max_answer_mismatches and
              maximum is not None and maximum <= score_atol)
    return {"passed": passed, "paired_items": len(set(a) & set(b)),
            "unit": "paired task IDs", "answer_mismatches": mismatches,
            "max_score_abs_difference": maximum, "errors": errors,
            "max_representation_errors": representation_max,
            "policy": {"score_atol": score_atol, "max_answer_mismatches": max_answer_mismatches,
                       "representation_limits": representation_limits},
            # Serialize NaN strictly: invalid pilot cannot produce a passing identity.
            "pilot_sha256": digest([baseline, candidate]) if not errors else None}


def validate_job_id(scheduler, job_id):
    patterns = {"slurm": r"[0-9]+(?:_[0-9]+)?", "pbs": r"[0-9]+(?:\[[0-9]*\])?(?:\.[A-Za-z0-9_.-]+)?"}
    if scheduler not in patterns or not re.fullmatch(patterns[scheduler], job_id):
        raise ValueError(f"invalid {scheduler} job ID: {job_id!r}")
    return job_id


def pbs_text_observation(text):
    """Convert `qstat -f` text into the `qstat -xf -F json` shape ({"Jobs": {id: row}}).

    Miyabi's qstat wrapper rejects `-x`/`-u`/`-F json` and prints only text
    (`qstat -f [-H] [-t] JOB...`). Values stay strings; `Resource_List.*` and
    `resources_used.*` are nested like the JSON output. `Variable_List` holds the
    submitting environment and is never kept. Continuation lines start with a tab.
    """
    jobs, row, key = {}, None, None
    for line in text.splitlines():
        match = re.match(r"^Job Id:\s*(\S+)\s*$", line)
        if match:
            row, key = jobs.setdefault(match[1], {}), None
            continue
        if row is None:
            continue
        match = re.match(r"^\s+([A-Za-z_][A-Za-z0-9_.]*) = (.*)$", line)
        if match:
            key, value = match[1], match[2].strip()
            if key == "Variable_List":
                key = None
                continue
            prefix, _, name = key.partition(".")
            if prefix in ("Resource_List", "resources_used") and name:
                row.setdefault(prefix, {})[name] = value
            else:
                row[key] = value
        elif key is not None and line.startswith("\t"):
            prefix, _, name = key.partition(".")
            if prefix in ("Resource_List", "resources_used") and name:
                row[prefix][name] += line.strip()
            else:
                row[key] += line.strip()
        elif not line.startswith("\t"):
            key = None
    return {"Jobs": jobs}


def scheduler_status(scheduler, job_id, observation):
    """Offline adapters: sacct parsable rows or PBS qstat -xf -F json response.

    Slurm fields: JobIDRaw,State,ElapsedRaw,AllocCPUS,MaxRSS,ExitCode.
    Missing records and finished PBS records without exit evidence stay unknown.
    """
    validate_job_id(scheduler, job_id)
    raw, accounting, exit_code, node, requested = "UNKNOWN", {}, None, None, {}
    elapsed_minutes, max_rss, total_cpu = None, None, None
    if scheduler == "slurm":
        for line in observation.splitlines():
            parts = line.split("|")
            if parts[0] == job_id and len(parts) >= 6:
                raw = parts[1].split()[0].rstrip("+")
                accounting = dict(zip(("elapsed_seconds", "allocated_cpus", "max_rss", "exit_code"), parts[2:6]))
                exit_code = parts[5]
                elapsed_minutes = int(parts[2]) / 60 if parts[2].isdigit() else None
                max_rss = parts[4] or None
                node = parts[6] if len(parts) > 6 else None
                requested = {"cpus": int(parts[3]) if parts[3].isdigit() else None,
                             "memory": parts[7] if len(parts) > 7 else None}
                total_cpu = parts[8] if len(parts) > 8 else None
                break
        states = {"PENDING": "queued", "RUNNING": "running", "COMPLETING": "running",
                  "CONFIGURING": "queued", "SUSPENDED": "held", "COMPLETED": "needs_review",
                  "FAILED": "failed", "TIMEOUT": "failed", "OUT_OF_MEMORY": "failed",
                  "NODE_FAIL": "failed", "CANCELLED": "cancelled", "PREEMPTED": "failed"}
        state = states.get(raw, "unknown")
        if state == "needs_review" and exit_code != "0:0":
            state = "failed" if exit_code else "unknown"
    else:
        row = observation.get("Jobs", {}).get(job_id, {})
        raw = row.get("job_state", "UNKNOWN")
        accounting = row.get("resources_used", {})
        requested = {"cpus": row.get("Resource_List", {}).get("ncpus"),
                     "memory": row.get("Resource_List", {}).get("mem")}
        hosts = row.get("exec_host", "").split("+")
        node = hosts[0].split("/")[0] if len(hosts) == 1 and hosts[0] else None
        walltime = accounting.get("walltime", "")
        if re.fullmatch(r"[0-9]+:[0-9]{2}:[0-9]{2}", walltime):
            hours, minutes, seconds = map(int, walltime.split(":"))
            elapsed_minutes = (hours*3600 + minutes*60 + seconds) / 60
        memory = re.fullmatch(r"([0-9.]+)([kmgt])b?", str(accounting.get("mem", "")), re.I)
        if memory:
            factors = {"k": 1/1024, "m": 1, "g": 1024, "t": 1024*1024}
            max_rss = str(float(memory[1]) * factors[memory[2].lower()]) + "M"
        total_cpu = accounting.get("cput")
        exit_code = row.get("Exit_status")
        state = {"Q": "queued", "W": "queued", "H": "held", "S": "held", "R": "running", "E": "running"}.get(raw, "unknown")
        if raw in {"F", "C"} and exit_code is not None:
            state = "needs_review" if str(exit_code) == "0" else "failed"
    return {"scheduler": scheduler, "job_id": job_id, "state": state,
            "raw_state": raw, "exit_code": exit_code, "accounting": accounting,
            "node": node, "requested": requested,
            "observed": {"elapsed_minutes": elapsed_minutes, "max_rss": max_rss,
                         "peak_vram_gb": None, "total_cpu": total_cpu,
                         "state": raw, "exit_code": exit_code},
            "observed_at": datetime.now(timezone.utc).isoformat()}
