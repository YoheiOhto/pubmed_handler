"""Read-only queue diagnosis; missing parents never imply successful completion."""

from collections import Counter
from datetime import datetime, timezone
import re

from .checks import scheduler_status, validate_job_id


def inspect_queue(scheduler, observation):
    """Slurm text: %i|%T|%r|%E|%j|%Z with --array; PBS: qstat JSON."""
    jobs = {}
    if scheduler == "slurm":
        for line in observation.splitlines():
            if not line.strip():
                continue
            parts = line.split("|", 5)
            if len(parts) != 6:
                raise ValueError("queue input needs job ID, state, reason, dependency, name, workdir")
            job_id, raw, reason, dependency, name, workdir = (part.strip() for part in parts)
            validate_job_id(scheduler, job_id)
            state = {"PENDING": "queued", "RUNNING": "running", "COMPLETING": "running",
                     "CONFIGURING": "queued", "SUSPENDED": "held", "COMPLETED": "needs_review",
                     "FAILED": "failed", "CANCELLED": "cancelled", "TIMEOUT": "failed",
                     "OUT_OF_MEMORY": "failed", "NODE_FAIL": "failed", "PREEMPTED": "failed"}.get(raw, "unknown")
            if state == "queued" and reason.startswith("JobHeld"):
                state = "held"
            if state == "queued" and reason == "DependencyNeverSatisfied":
                state = "blocked"
            row = dict(job_id=job_id, raw_state=raw, state=state, reason=reason,
                       dependency=dependency, name=name, workdir=workdir)
            if job_id in jobs:
                raise ValueError("duplicate queue job ID")
            jobs[job_id] = row
    elif scheduler == "pbs":
        if not isinstance(observation, dict) or not isinstance(observation.get("Jobs"), dict):
            raise ValueError("PBS queue input needs a Jobs mapping")
        for job_id, source in observation["Jobs"].items():
            if not isinstance(source, dict):
                raise ValueError("PBS queue job must be a mapping")
            status = scheduler_status(scheduler, job_id, observation)
            jobs[job_id] = dict(job_id=job_id, raw_state=status["raw_state"], state=status["state"],
                                reason=source.get("comment") or source.get("Hold_Types") or "unknown",
                                dependency=source.get("depend", ""), name=source.get("Job_Name"),
                                workdir=source.get("init_work_dir"))
    else:
        raise ValueError("unsupported scheduler")

    for row in jobs.values():
        text = row["dependency"]
        if not isinstance(text, str):
            raise ValueError("dependency must be text")
        row["dependency_mode"] = "any" if "?" in text else "all"
        dependencies = []
        for group in re.split(r"[,?]", text):
            condition, _, references = group.partition(":")
            for reference in references.split(":"):
                match = re.fullmatch(r"([^()]+)(?:\(([^()]+)\))?", reference)
                if not match:
                    continue
                parent, hint = match.groups()
                try:
                    validate_job_id(scheduler, parent)
                except ValueError:
                    continue  # singleton and unsupported expressions remain unresolved.
                dependencies.append(dict(job_id=parent, condition=condition, hint=hint))
        row["dependencies"] = dependencies
        row["missing_parents"] = sorted({dep["job_id"] for dep in dependencies if dep["job_id"] not in jobs})

    complete_cache = {}
    visits = 0
    visit_limit = max(512, len(jobs) * 64)

    def causes(job_id, trail=()):
        nonlocal visits
        visits += 1
        row = jobs[job_id]
        if job_id in trail or len(trail) >= 32 or visits > visit_limit:
            return [], True
        if job_id in complete_cache:
            if any(len(trail) + len(cause["path"]) > 33 for cause in complete_cache[job_id]):
                return [], True
            return [dict(cause, path=[*trail, *cause["path"]]) for cause in complete_cache[job_id]], False
        path = [*trail, job_id]
        result = []
        if row["state"] in {"held", "blocked"}:
            result.append(dict(job_id=job_id, state=row["state"], reason=row["reason"], path=path))
        incomplete = row["dependency_mode"] == "any" and bool(row["dependencies"])
        # For an OR expression one blocked alternative does not block the job.
        if row["state"] in {"queued", "blocked", "held"} and row["dependency_mode"] == "all":
            for dep in row["dependencies"]:
                if dep["condition"] != "afterok":
                    continue
                parent = dep["job_id"]
                if parent in jobs:
                    if jobs[parent]["state"] in {"failed", "cancelled"}:
                        result.append(dict(job_id=parent, state=jobs[parent]["state"],
                                           reason="afterok parent did not succeed", path=[*path, parent]))
                    else:
                        found, limited = causes(parent, tuple(path))
                        result.extend(found)
                        incomplete |= limited
                elif dep["hint"] == "failed":
                    result.append(dict(job_id=parent, state="failed", reason="scheduler dependency hint: failed",
                                       path=[*path, parent]))
                else:
                    incomplete = True
                if len(result) > 32:
                    result = result[:32]
                    incomplete = True
                    break
        if not incomplete:
            complete_cache[job_id] = [dict(cause, path=cause["path"][len(trail):]) for cause in result]
        return result, incomplete

    # Resolve against the original snapshot so results do not depend on row order.
    diagnostics = {job_id: causes(job_id) for job_id in jobs}
    for job_id, row in jobs.items():
        row["blocking_causes"], row["diagnosis_incomplete"] = diagnostics[job_id]
        if row["state"] == "queued" and row["blocking_causes"]:
            row["state"] = "blocked"
    return dict(scheduler=scheduler, observed_at=datetime.now(timezone.utc).isoformat(),
                counts=dict(Counter(row["state"] for row in jobs.values())),
                jobs=list(jobs.values()), automatic_actions=False)
