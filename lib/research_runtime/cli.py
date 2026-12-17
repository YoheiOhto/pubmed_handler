"""Read-only inspection and explicitly applied scheduler/stage actions."""

import argparse
import getpass
import json
from pathlib import Path
import re
import subprocess
import sys
import signal

from .checks import (calibration, pbs_text_observation, preflight, runtime_snapshot, scheduler_status,
                     token_allowance, validate_job_id)
from .store import encode, inspect_run, locked, read_json
from .workflow import plan_pipeline, run_stage, submit_stage
from .process import supervise
from .store import StopRequested
from .progress import read_progress
from .queue import inspect_queue


def pbs_observation(text):
    """PBS input as `qstat -xf -F json` JSON, or Miyabi's `qstat -f` text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if re.search(r"^Job Id:", text, re.M) or re.search(r"No (unfinished|matching) job found", text):
            return pbs_text_observation(text)
        raise


def read_pbs(job_id=None):
    """Query PBS read-only: JSON where supported, else Miyabi's text-only qstat wrapper.

    Without a job ID this covers the current user's unfinished jobs (Miyabi's plain
    `qstat` lists only one's own jobs); with one, finished jobs are read from history (-H).
    """
    command = ["qstat", "-xf", "-F", "json"] + (["-u", getpass.getuser()] if job_id is None else [job_id])
    try:
        return json.loads(subprocess.run(command, capture_output=True, text=True, check=True, timeout=15).stdout)
    except subprocess.CalledProcessError as error:
        if "unrecognized arguments" not in (error.stderr or ""):
            raise

    def text(argv):
        return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=30).stdout

    if job_id is None:
        ids = re.findall(r"^([0-9]+(?:\[[0-9]*\])?)\s", text(["qstat"]), re.M)
        return pbs_text_observation(text(["qstat", "-f", "-t", *ids])) if ids else {"Jobs": {}}
    observation = pbs_text_observation(text(["qstat", "-f", "-t", job_id]))
    if not observation["Jobs"]:
        observation = pbs_text_observation(text(["qstat", "-f", "-H", "-t", job_id]))
    if job_id not in observation["Jobs"]:
        # `3692855` names the record `3692855.opbs`; alias only an unambiguous match.
        matches = [key for key in observation["Jobs"] if key.split(".", 1)[0] == job_id]
        if len(matches) == 1:
            observation["Jobs"][job_id] = observation["Jobs"][matches[0]]
    return observation


def main(argv=None, *, launcher=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    budget = commands.add_parser("budget", help="read-only forecast for all remaining tasks")
    budget.add_argument("base")
    for key in ("tasks", "retained", "transient", "parallel", "smoke", "retries", "figures"):
        budget.add_argument("--" + key, type=int)
    command = commands.add_parser("exec", help="forward stop signals to a child process group and wait")
    command.add_argument("--grace-seconds", type=float, default=20)
    command.add_argument("--apply", action="store_true")
    command.add_argument("command", nargs=argparse.REMAINDER)
    command = commands.add_parser("status", help="validate saved outputs (read-only)")
    command.add_argument("run")
    command = commands.add_parser("progress", help="read small heartbeat/counters; does not validate outputs")
    command.add_argument("run")
    command.add_argument("--stale-seconds", type=float)
    command = commands.add_parser("queue", help="diagnose held jobs and blocking dependencies; read-only")
    command.add_argument("--scheduler", choices=["slurm", "pbs"], required=True)
    command.add_argument("--input", help="saved squeue text or qstat JSON; default reads current user's queue")
    command = commands.add_parser("preflight", help="compare runtime metadata; no GPU/model load")
    command.add_argument("--expected", required=True)
    command.add_argument("--observed")
    command.add_argument("--package", action="append", default=[])
    command = commands.add_parser("tokens", help="check complete request IDs against actual-runtime evidence")
    command.add_argument("spec", help="JSON: runtime, request_token_ids, output_tokens, safety_tokens")
    command = commands.add_parser("calibrate", help="paired answer/score pilot gate")
    command.add_argument("spec", help="JSON: baseline, candidate, score_atol, max_answer_mismatches")
    command = commands.add_parser("observe", help="normalize live or saved Slurm/PBS observations")
    command.add_argument("--scheduler", choices=["slurm", "pbs"], required=True)
    command.add_argument("--job-id", required=True)
    command.add_argument("--input", help="saved sacct text or qstat JSON; default queries scheduler read-only")
    command.add_argument("--run", help="also validate saved output counts")
    command.add_argument("--workload", help="JSON with a workload mapping for placement-history matching")
    command.add_argument("--append-to", help="explicitly append accounting JSONL; omit for read-only")
    for name in ("plan", "submit", "stage"):
        command = commands.add_parser(name)
        command.add_argument("--pipeline", required=True)
        command.add_argument("--state", required=True, help="external repo-specific operational artifact root")
        if name != "plan":
            command.add_argument("--name", required=True)
            command.add_argument("--apply", action="store_true", help="requires prior authorization for this action")
        if name == "stage":
            command.add_argument("--expected-id", required=True)
    args = parser.parse_args(argv)
    if args.operation == "budget":
        from .budget import forecast
        result = forecast(**{k: v for k, v in vars(args).items() if k != "operation"})
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "fits" else 1
    failed = False
    if args.operation == "exec":
        if not args.apply:
            parser.error("exec requires --apply")
        stopped = False
        def stop(*_):
            nonlocal stopped
            stopped = True
        def check():
            if stopped:
                raise StopRequested("batch stop received")
        previous = {number: signal.signal(number, stop) for number in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)}
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        try:
            return supervise(command, check, grace_seconds=args.grace_seconds)
        except StopRequested:
            return 75  # incomplete/resumable; never success
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
    elif args.operation == "status":
        result = inspect_run(args.run)
        failed = not result["completed"]
    elif args.operation == "progress":
        result = read_progress(args.run, stale_seconds=args.stale_seconds)
        failed = result["monitoring_status"] in {"missing", "invalid"}
    elif args.operation == "queue":
        try:
            if args.input:
                observation = Path(args.input).read_text()
                if args.scheduler == "pbs":
                    observation = pbs_observation(observation)
            elif args.scheduler == "slurm":
                command = ["squeue", "--noheader", "--array", "--user", getpass.getuser(), "--format=%i|%T|%r|%E|%j|%Z"]
                observation = subprocess.run(command, capture_output=True, text=True, check=True, timeout=15).stdout
            else:
                observation = read_pbs()
            result = inspect_queue(args.scheduler, observation)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, subprocess.SubprocessError) as error:
            result = dict(scheduler=args.scheduler, jobs=[], counts={}, observation_error=str(error), automatic_actions=False)
            failed = True
    elif args.operation == "preflight":
        observed = read_json(args.observed) if args.observed else runtime_snapshot(args.package)
        result = preflight(observed, read_json(args.expected))
        failed = not result["passed"]
    elif args.operation == "tokens":
        result = token_allowance(**read_json(args.spec))
        failed = not result["fits"]
    elif args.operation == "calibrate":
        result = calibration(**read_json(args.spec))
        failed = not result["passed"]
    elif args.operation == "observe":
        validate_job_id(args.scheduler, args.job_id)
        error = None
        if args.input:
            observation = Path(args.input).read_text()
        elif args.scheduler == "slurm":
            command = ["sacct", "-j", args.job_id, "--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,MaxRSS,ExitCode,NodeList,ReqMem,TotalCPU", "--parsable2", "--noheader"]
            try:
                observation = subprocess.run(command, capture_output=True, text=True, check=True).stdout
            except (OSError, subprocess.CalledProcessError) as exc:
                observation, error = "", str(exc)
        else:
            try:
                observation = read_pbs(args.job_id)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                observation, error = {}, str(exc)
        if args.scheduler == "pbs" and isinstance(observation, str):
            try:
                observation = pbs_observation(observation)
            except json.JSONDecodeError as exc:
                observation, error = {}, f"unsupported PBS JSON observation: {exc}"
        result = scheduler_status(args.scheduler, args.job_id, observation)
        result["workload"] = read_json(args.workload).get("workload", {}) if args.workload else {}
        result["observation_error"] = error
        if args.run:
            result["outputs"] = inspect_run(args.run)
        if args.append_to:
            destination = Path(args.append_to)
            with locked(destination.with_suffix(destination.suffix + ".lock")):
                with destination.open("ab") as stream:
                    stream.write(encode(result) + b"\n")
        failed = error is not None
    elif args.operation == "plan":
        result = plan_pipeline(args.pipeline, args.state, launcher or sys.argv[0])
    else:
        if not args.apply:
            parser.error("execution requires --apply and prior authorization; plan is read-only")
        if args.operation == "submit":
            result = submit_stage(args.pipeline, args.state, args.name, launcher or sys.argv[0])
        else:
            result = run_stage(args.pipeline, args.state, args.name, args.expected_id)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return int(failed)
