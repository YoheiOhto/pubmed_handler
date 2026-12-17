"""A small DAG runner: plan read-only, explicit submission, receipt-gated stages."""

import hashlib
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import time

from .checks import validate_job_id
from .process import supervise
from .store import (IntegrityError, Limits, RunStore, atomic_json, digest, file_digest,
                    inspect_run, locked, read_json)


def validate_resource_args(scheduler, args):
    values = ({"--partition", "-p", "--nodes", "-N", "--ntasks", "-n", "--cpus-per-task", "-c",
               "--mem", "--mem-per-cpu", "--time", "-t", "--gres", "--gpus", "--gpus-per-node",
               "--qos", "--account", "-A", "--constraint", "-C", "--signal", "--reservation"}
              if scheduler == "slurm" else {"-l", "-q", "-A", "-r"})
    flags = {"--requeue", "--no-requeue", "--exclusive"} if scheduler == "slurm" else set()
    index = 0
    while index < len(args):
        option, separator, value = args[index].partition("=")
        if option in flags and not separator:
            index += 1
            continue
        if option not in values:
            raise ValueError(f"not a permitted resource option: {option}")
        if not separator:
            index += 1
            value = args[index] if index < len(args) else ""
        if not value or value.startswith("-"):
            raise ValueError(f"missing resource value: {option}")
        index += 1


def runtime_digest():
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(Path(__file__).parent.glob("*.py"))})


def load_pipeline(path):
    spec = read_json(path)
    if spec.get("schema") != 1 or not spec.get("identity"):
        raise ValueError("pipeline needs schema=1 and a frozen scientific identity")
    for relative, expected in spec.get("code_files", {}).items():
        if file_digest(Path(path).resolve().parent, relative) != expected:
            raise IntegrityError(f"frozen pipeline code changed: {relative}")
    stages, ordered = {}, []
    for stage in spec["stages"]:
        name = stage["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in stages:
            raise ValueError("stage names must be unique safe path segments")
        if stage.get("scheduler") not in {"slurm", "pbs"}:
            raise ValueError("each stage needs an explicit scheduler")
        command = stage["command"]
        if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
            raise ValueError("stage command must be a nonempty argv array")
        if not isinstance(stage.get("submission_host"), str) or not stage["submission_host"]:
            raise ValueError("each stage needs a submission_host")
        args = stage.get("resource_args", [])
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError("resource_args must be an argv array")
        validate_resource_args(stage["scheduler"], args)
        Limits(**stage.get("limits", {}))
        artifacts = stage.get("artifacts", [])
        if not isinstance(artifacts, list) or not artifacts or not all(isinstance(p, str) for p in artifacts):
            raise ValueError("declare at least one output artifact for every stage")
        for relative in artifacts:
            item = Path(relative)
            if item.is_absolute() or ".." in item.parts or relative == "completion.json" or relative.startswith(".runtime/"):
                raise ValueError("artifacts must be unreserved relative paths under RESEARCH_STAGE_ROOT")
        stages[name] = stage
    for name, stage in stages.items():
        dependencies = stage.get("depends_on", [])
        if len(set(dependencies)) != len(dependencies) or any(d not in stages for d in dependencies):
            raise ValueError("unknown/duplicate dependency")
        for gate in stage.get("requires_reports", []):
            if gate["stage"] not in dependencies or gate.get("required", {}).get("passed") is not True:
                raise ValueError("report gates need a declared dependency and passed=true")
    while len(ordered) < len(stages):
        ready = [name for name in stages if name not in ordered and
                 all(d in ordered for d in stages[name].get("depends_on", []))]
        if not ready:
            raise ValueError("pipeline contains a dependency cycle")
        ordered.extend(ready)
    return spec, stages, ordered


def pipeline_id(spec):
    return digest({"pipeline": spec, "runtime_sha256": runtime_digest()})


def _stage_root(state, name):
    return Path(state) / name


def _submission(path, expected_id):
    record = read_json(path)
    if record["pipeline_id"] != expected_id:
        raise IntegrityError("pipeline or runtime changed; use a new state root")
    return record


def _check_hold(state, stage):
    if stage.get("held") or (Path(state) / "STOP").exists():
        raise IntegrityError("pipeline/stage is held or stopped")
    deadline = stage.get("limits", {}).get("deadline_epoch")
    if deadline is not None and time.time() >= deadline:
        raise IntegrityError("stage deadline reached")


def stage_script(cli, pipeline, state, name, frozen_id):
    command = [sys.executable, str(Path(cli).resolve()), "stage", "--pipeline", str(Path(pipeline).resolve()),
               "--state", str(Path(state).resolve()), "--name", name,
               "--expected-id", frozen_id, "--apply"]
    return "#!/usr/bin/env bash\nset -euo pipefail\nexec " + shlex.join(command) + "\n"


def plan_pipeline(path, state, cli):
    spec, stages, ordered = load_pipeline(path)
    pid = pipeline_id(spec)
    result = []
    for name in ordered:
        stage = stages[name]
        job_ids, gates = [], []
        for dep in stage.get("depends_on", []):
            record_path = _stage_root(state, dep) / "submission.json"
            same_domain = all(stage[k] == stages[dep][k] for k in ("scheduler", "submission_host"))
            if same_domain and record_path.exists():
                record = _submission(record_path, pid)
                if record.get("state") == "submitted":
                    job_ids.append(validate_job_id(stage["scheduler"], record["job_id"]))
                    continue
            gates.append(dep)
        scheduler = stage["scheduler"]
        argv = (["sbatch", "--parsable"] if scheduler == "slurm" else ["qsub"])
        argv += stage.get("resource_args", [])
        if job_ids:
            dependency = "afterok:" + ":".join(job_ids)
            argv += ["--dependency=" + dependency] if scheduler == "slurm" else ["-W", "depend=" + dependency]
        argv.append(str((_stage_root(state, name) / "stage.sh").resolve()))
        result.append({"name": name, "scheduler": scheduler, "submission_host": stage["submission_host"],
                       "held": bool(stage.get("held", False)), "receipt_gates": gates,
                       "submission_argv": argv,
                       "script": stage_script(cli, path, state, name, pid)})
    return {"pipeline_id": pid, "stages": result}


def dependency_receipts(path, state, name):
    spec, stages, _ = load_pipeline(path)
    receipts = {}
    for dep in stages[name].get("depends_on", []):
        root = _stage_root(state, dep) / "run"
        status = inspect_run(root)
        if not status["completed"]:
            raise IntegrityError(f"dependency is not validated complete: {dep}")
        identity = read_json(root / ".runtime" / "identity.json")["identity"]
        if identity.get("pipeline_id") != pipeline_id(spec) or identity.get("stage") != dep:
            raise IntegrityError(f"dependency belongs to another pipeline: {dep}")
        receipts[dep] = file_digest(root, "completion.json")
    return receipts


def validate_reports(path, state, name):
    spec, stages, _ = load_pipeline(path)
    for gate in stages[name].get("requires_reports", []):
        root = _stage_root(state, gate["stage"]) / "run"
        status = inspect_run(root)
        if not status["completed"]:
            raise IntegrityError("pilot/preflight report dependency is not validated complete")
        identity = read_json(root / ".runtime" / "identity.json")["identity"]
        if identity.get("pipeline_id") != pipeline_id(spec) or identity.get("stage") != gate["stage"]:
            raise IntegrityError("report belongs to a different pipeline or stage")
        marker = read_json(root / "completion.json")
        relative = gate["artifact"]
        if relative not in marker["files"]:
            raise IntegrityError("gate report is not covered by the completion receipt")
        report = read_json(root / relative)
        for field, expected in gate["required"].items():
            if field not in report or digest(report[field]) != digest(expected):
                raise IntegrityError(f"preflight/calibration gate failed: {gate['stage']}/{field}")


def submit_stage(path, state, name, cli):
    """Caller must authorize submission. An ambiguous failure never auto-retries."""
    spec, stages, _ = load_pipeline(path)
    stage = stages[name]
    _check_hold(state, stage)
    validate_reports(path, state, name)
    if platform.node() != stage["submission_host"]:
        raise IntegrityError("run submission on the explicitly configured submission_host")
    plan = plan_pipeline(path, state, cli)
    selected = next(s for s in plan["stages"] if s["name"] == name)
    # Cross-scheduler/host dependencies must already have collected receipts.
    for dep in selected["receipt_gates"]:
        root = _stage_root(state, dep) / "run"
        status = inspect_run(root)
        identity = read_json(root / ".runtime" / "identity.json")["identity"]
        if (not status["completed"] or identity.get("pipeline_id") != plan["pipeline_id"] or
                identity.get("stage") != dep):
            raise IntegrityError(f"dependency receipt unavailable: {dep}")
    root = _stage_root(state, name)
    with locked(root / "submission.lock", blocking=False):
        receipt = root / "submission.json"
        if receipt.exists():
            raise IntegrityError("submission already claimed; inspect scheduler before any retry")
        record = {"pipeline_id": plan["pipeline_id"], "stage": name, "scheduler": stage["scheduler"],
                  "submission_host": stage["submission_host"], "state": "submitting",
                  "argv": selected["submission_argv"]}
        # Lease exists before calling the scheduler. Crash -> ambiguous, never duplicate.
        atomic_json(receipt, record)
        script = root / "stage.sh"
        script.write_text(selected["script"])
        try:
            _check_hold(state, stage)  # collection/planning may have taken time
            completed = subprocess.run(selected["submission_argv"], capture_output=True, text=True, check=True)
            output = completed.stdout.strip()
            job_id = output.split(";", 1)[0] if stage["scheduler"] == "slurm" else output
            validate_job_id(stage["scheduler"], job_id)
        except BaseException:
            record["state"] = "unknown"
            atomic_json(receipt, record)
            raise
        record.update(state="submitted", job_id=job_id)
        atomic_json(receipt, record)
        return record


def run_stage(path, state, name, expected_id):
    spec, stages, _ = load_pipeline(path)
    pid = pipeline_id(spec)
    if pid != expected_id:
        raise IntegrityError("pipeline/runtime changed after plan or submission")
    stage = stages[name]
    _check_hold(state, stage)
    job = os.environ.get("SLURM_JOB_ID" if stage["scheduler"] == "slurm" else "PBS_JOBID")
    if not job:
        raise IntegrityError("execute stages inside the declared scheduler allocation")
    validate_job_id(stage["scheduler"], job)
    inputs = dependency_receipts(path, state, name)
    validate_reports(path, state, name)
    identity = {"pipeline_id": pid, "stage": name, "dependency_receipts": inputs}
    root = _stage_root(state, name) / "run"
    with RunStore(root, identity, Limits(**stage.get("limits", {}))) as run:
        run.install_signal_handlers()
        if (root / "completion.json").exists():
            status = inspect_run(root)
            if not status["completed"]:
                raise IntegrityError("invalid previous completion")
            return status
        environment = dict(os.environ, RESEARCH_STAGE_ROOT=str(root.resolve()))
        def check():
            _check_hold(state, stage)
            run.check()
        code = supervise(stage["command"], check, cwd=stage.get("cwd"), env=environment)
        if code:
            raise RuntimeError(f"stage exited with {code}; preserved outputs are not completed")
        run.save("stage", {"exit_code": code})
        # Stage outputs must be explicit regular files under the run root.
        # Pipeline stages are not outputs/<exp>/<variant> runs: their identity binds
        # dependency receipts, and no plan.md or input digest applies.
        run.finish(["stage"], artifacts=stage.get("artifacts", []), provenance=False)
        return inspect_run(root)
