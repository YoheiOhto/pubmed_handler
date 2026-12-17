"""Portable runtime contract tests: no SSH, scheduler, GPU, model or real data."""
import contextlib
from datetime import datetime
import hashlib
import importlib.util
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import io
import json
import multiprocessing
import os
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

try:
    from lib.research_runtime import IntegrityError, Limits, RunStore, StopRequested, digest, inspect_run, supervise
    from lib.research_runtime import checks, workflow
    from lib.research_runtime.cli import main
    from lib.research_runtime.store import atomic_json, read_json
    from lib.research_runtime import Progress, bounded_map, inspect_queue, plan_workers, read_progress
    from lib.research_runtime import apply_thread_environment, current_shard, shard_bounds, shard_plan, verify_shards
    from lib.research_runtime import progress as progress_module
    from lib.research_runtime import store as store_module
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "research" / "runtime"))
    from research_runtime import IntegrityError, Limits, RunStore, StopRequested, digest, inspect_run, supervise
    from research_runtime import checks, workflow
    from research_runtime.cli import main
    from research_runtime.store import atomic_json, read_json
    from research_runtime import Progress, bounded_map, inspect_queue, plan_workers, read_progress
    from research_runtime import apply_thread_environment, current_shard, shard_bounds, shard_plan, verify_shards
    from research_runtime import progress as progress_module
    from research_runtime import store as store_module

# Explicit provenance for fixture runs outside outputs/<exp>/<variant>.
PROV = {"input_sha256": "1" * 64, "job_id": "fixture-job", "plan_sha256": "3" * 64, "code_commit": "2" * 40}


class ShardTests(unittest.TestCase):
    def test_balanced_bounds(self):
        for n_items, expected in ((8, [(0, 3), (3, 6), (6, 8)]),
                                  (2, [(0, 1), (1, 2), (2, 2)]),
                                  (0, [(0, 0)] * 3)):
            with self.subTest(n_items=n_items):
                self.assertEqual([shard_bounds(n_items, 3, index) for index in range(3)], expected)

    def test_invalid_bounds_and_ids(self):
        for args in ((-1, 1, 0), (0, 0, 0), (0, 1, -1), (0, 1, 1),
                     (True, 1, 0), (0, 1.0, 0), (0, 1, "0")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                shard_bounds(*args)
        for ids in (["a", "a"], [""], [1], "abc"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                shard_plan(ids, 2)
        with self.assertRaises(ValueError):
            shard_plan([], 0)

    def test_plan_is_deterministic_and_json_serializable(self):
        plan = shard_plan(["b", "a", "c"], 2)
        self.assertEqual(plan, json.loads(json.dumps(plan)))
        self.assertEqual(plan, shard_plan(("b", "a", "c"), 2))
        self.assertEqual(plan["ids_sha256"], hashlib.sha256(b"b\na\nc").hexdigest())
        self.assertEqual(plan["shards"][0]["ids_sha256"], hashlib.sha256(b"b\na").hexdigest())

    def test_current_shard_checks_array_metadata(self):
        plan = shard_plan(["a", "b"], 2)
        environ = {"SLURM_ARRAY_TASK_ID": "1", "SLURM_ARRAY_TASK_MIN": "0",
                   "SLURM_ARRAY_TASK_COUNT": "2"}
        self.assertEqual(current_shard(plan, environ), plan["shards"][1])
        for invalid in ({}, {"SLURM_ARRAY_TASK_ID": "1.0"}, {"SLURM_ARRAY_TASK_ID": "2"},
                        dict(environ, SLURM_ARRAY_TASK_MIN="1"),
                        dict(environ, SLURM_ARRAY_TASK_COUNT="1")):
            with self.subTest(environ=invalid), self.assertRaisesRegex(ValueError, "SLURM_ARRAY_TASK_"):
                current_shard(plan, invalid)

    def test_verify_shards(self):
        plan = json.loads(json.dumps(shard_plan(["b", "a", "c"], 2)))
        self.assertEqual(
            verify_shards(plan, {0: ["b", "a"], 1: ["c"]}),
            dict(complete=True, missing_shards=[], unexpected_shards=[],
                 missing_ids=[], duplicate_ids=[], extra_ids=[]),
        )
        self.assertEqual(
            verify_shards(plan, {0: ["b", "b", "d"], 3: ["e"]}),
            dict(complete=False, missing_shards=[1], unexpected_shards=[3],
                 missing_ids=["a", "c"], duplicate_ids=["b"], extra_ids=["d", "e"]),
        )
        self.assertFalse(verify_shards(plan, {0: ["a", "b"], 1: ["c"]})["complete"])
        self.assertFalse(verify_shards(plan, {0: ["b", "c"], 1: ["a"]})["complete"])
        self.assertFalse(verify_shards(shard_plan([], 1), {})["complete"])
        self.assertTrue(verify_shards(shard_plan([], 1), {0: []})["complete"])
        ambiguous_hash = shard_plan(["a\nb", "c"], 1)
        self.assertFalse(verify_shards(ambiguous_hash, {0: ["a", "b\nc"]})["complete"])


def temporary_directory() -> tempfile.TemporaryDirectory[str]:
    """Create a real-path fixture in this standalone runtime contract test."""
    return tempfile.TemporaryDirectory(dir=os.path.realpath(tempfile.gettempdir()))


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "run"
        self.identity = {"input_sha": "fixture-input", "code_sha": "fixture-code", "model": "fixture",
                         "prompt": "fixture", "settings": {"seed": 1}, "runtime": "fixture-v1"}

    def test_queue_tracks_blocked_chain_and_preserves_hold(self):
        source = "\n".join([
            "4|PENDING|Dependency|afterok:3(unfulfilled)|final|/repo",
            "3|PENDING|Dependency|afterok:2(unfulfilled)|scan|/repo",
            "2|PENDING|DependencyNeverSatisfied|afterok:1(failed)|pilot|/repo",
            "5|PENDING|JobHeldAdmin|afterok:1(failed)|held|/repo",
            "6|RUNNING|None|(null)|working|/repo"])
        result = inspect_queue("slurm", source)
        self.assertEqual(result["counts"], {"blocked": 3, "held": 1, "running": 1})
        jobs = {row["job_id"]: row for row in result["jobs"]}
        self.assertIn(["4", "3", "2", "1"], [row["path"] for row in jobs["4"]["blocking_causes"]])
        self.assertEqual(jobs["5"]["state"], "held")
        self.assertFalse(result["automatic_actions"])

    def test_queue_missing_or_alternative_parent_is_not_assumed_failed(self):
        source = "\n".join([
            "2|PENDING|Dependency|afterok:1|unknown-parent|/repo",
            "3|PENDING|Dependency|afterok:1(failed)?afterok:8|alternative|/repo",
            "4|PENDING|Dependency|afterany:1(failed)|afterany|/repo"])
        jobs = inspect_queue("slurm", source)["jobs"]
        self.assertTrue(all(row["state"] == "queued" for row in jobs))
        self.assertTrue(jobs[0]["diagnosis_incomplete"])
        self.assertTrue(jobs[1]["diagnosis_incomplete"])
        self.assertEqual(jobs[0]["missing_parents"], ["1"])

    def test_queue_cycle_and_duplicate_ids(self):
        source = "1|PENDING|Dependency|afterok:2|a|/repo\n2|PENDING|Dependency|afterok:1|b|/repo"
        jobs = inspect_queue("slurm", source)["jobs"]
        self.assertTrue(all(row["diagnosis_incomplete"] for row in jobs))
        self.assertTrue(all(row["state"] == "queued" for row in jobs))
        with self.assertRaises(ValueError):
            inspect_queue("slurm", source + "\n1|RUNNING|None|(null)|a|/repo")

    def test_queue_pbs_hold_and_failed_dependency(self):
        source = {"Jobs": {
            "1.server": {"job_state": "F", "Exit_status": 1},
            "2.server": {"job_state": "Q", "depend": "afterok:1.server"},
            "3.server": {"job_state": "H", "Hold_Types": "u"}}}
        jobs = {row["job_id"]: row for row in inspect_queue("pbs", source)["jobs"]}
        self.assertEqual(jobs["2.server"]["state"], "blocked")
        self.assertEqual(jobs["3.server"]["state"], "held")
        with self.assertRaises(ValueError):
            inspect_queue("pbs", {})

    def test_queue_shared_dependency_graph_is_bounded_and_order_independent(self):
        rows = ["1|RUNNING|None|(null)|root|/repo", "2|PENDING|Dependency|afterok:1|second|/repo"]
        rows.extend(f"{item}|PENDING|Dependency|afterok:{item-1}:{item-2}|branch|/repo" for item in range(3, 25))
        forward = inspect_queue("slurm", "\n".join(rows))
        reverse = inspect_queue("slurm", "\n".join(reversed(rows)))
        for result in (forward, reverse):
            self.assertEqual(result["counts"], {"running": 1, "queued": 23})
            self.assertFalse(any(row["diagnosis_incomplete"] for row in result["jobs"]))

    def test_queue_cli_queries_only_current_user_without_mutation(self):
        with mock.patch("subprocess.run") as command, contextlib.redirect_stdout(io.StringIO()) as output:
            command.return_value.stdout = "1|RUNNING|None|(null)|demo|/repo"
            self.assertEqual(main(["queue", "--scheduler", "slurm"]), 0)
            argv = command.call_args.args[0]
            self.assertEqual(argv[0], "squeue")
            self.assertIn("--array", argv)
            self.assertIn("--user", argv)
            self.assertFalse(json.loads(output.getvalue())["automatic_actions"])
        with mock.patch("subprocess.run") as command, contextlib.redirect_stdout(io.StringIO()) as output:
            command.return_value.stdout = '{"Jobs":{"1.server":{"job_state":"Q","Resource_List":null}}}'
            self.assertEqual(main(["queue", "--scheduler", "pbs"]), 1)
            self.assertIn("observation_error", json.loads(output.getvalue()))

    def test_progress_reports_reuse_and_recent_eta_without_result_scan(self):
        with RunStore(self.root, self.identity) as run:
            with mock.patch.object(progress_module.time, "time", return_value=100), \
                    mock.patch.object(progress_module.time, "monotonic", return_value=10):
                reporter = Progress(run, total=10, unit="documents", interval_seconds=100, stale_seconds=300)
                reporter.__enter__()
            try:
                with mock.patch.object(progress_module.time, "time", return_value=110), \
                        mock.patch.object(progress_module.time, "monotonic", return_value=20):
                    reporter.advance(2, reused=True)
                    reporter.advance(3)
                    reporter._publish()
                with mock.patch.object(Path, "glob", side_effect=AssertionError("must not scan results")):
                    result = read_progress(self.root, now=111)
                self.assertEqual(result["reported"], dict(processed=5, usable=5, failed=0, unjudged=0, reused=2))
                self.assertEqual(result["remaining"], 5)
                self.assertAlmostEqual(result["eta_seconds"], 5 / 0.3)
                self.assertFalse(result["counts_verified"])
                self.assertEqual(read_progress(self.root, now=500)["monitoring_status"], "stale_heartbeat")
                row = read_json(run.control / "progress.json")
                row["heartbeat_at"] = 500
                atomic_json(run.control / "progress.json", row)
                idle = read_progress(self.root, now=501)
                self.assertEqual(idle["monitoring_status"], "no_recent_progress")
                self.assertIsNone(idle["eta_seconds"])
            finally:
                reporter.__exit__(None, None, None)
        self.assertEqual(inspect_run(self.root)["usable_items"], 0)
        self.assertFalse(inspect_run(self.root)["completed"])

    def test_heartbeat_runs_during_work_and_stops_on_context_exit(self):
        heartbeat = threading.Event()
        original = store_module.atomic_json  # progress.json goes through RunStore._persist_json since 1bb1eed
        def write(path, row):
            original(path, row)
            if threading.current_thread().name == "research-progress":
                heartbeat.set()
        with RunStore(self.root, self.identity) as run, mock.patch.object(store_module, "atomic_json", side_effect=write):
            with Progress(run, total=2, interval_seconds=0.01, stale_seconds=1) as progress:
                progress.advance(outcome="failed")
                self.assertTrue(heartbeat.wait(1), "heartbeat did not run independently")
                self.assertEqual(read_progress(self.root)["reported"]["failed"], 1)
            self.assertFalse(progress._thread.is_alive())
            self.assertEqual(read_progress(self.root)["monitoring_status"], "exited")

    def test_progress_unknown_total_stop_resume_and_invalid_metadata(self):
        with RunStore(self.root, self.identity) as run:
            with self.assertRaises(StopRequested):
                with Progress(run) as progress:
                    progress.advance(outcome="unjudged")
                    raise StopRequested("fixture stop")
            result = read_progress(self.root)
            self.assertEqual(result["monitoring_status"], "stopped")
            self.assertEqual(result["reported"]["unjudged"], 1)
            self.assertIsNone(result["remaining"])
            first_session = result["session_id"]
            with Progress(run, total=2) as progress:
                progress.advance(reused=True)
            result = read_progress(self.root)
            self.assertNotEqual(result["session_id"], first_session)
            self.assertEqual(result["reported"]["processed"], 1)
            row = read_json(run.control / "progress.json")
            row["run_id"] = "wrong-run"
            atomic_json(run.control / "progress.json", row)
            self.assertEqual(read_progress(self.root)["monitoring_status"], "invalid")

    def test_progress_ownership_invalid_policy_and_total(self):
        self.assertEqual(read_progress(self.root)["monitoring_status"], "missing")
        with RunStore(self.root, self.identity) as run, Progress(run, total=1) as progress:
            with self.assertRaises(BlockingIOError):
                with Progress(run):
                    pass
            with self.assertRaises(ValueError):
                progress.advance(2)
            for options in ({"total": -1}, {"interval_seconds": float("nan")},
                            {"stale_seconds": 1, "interval_seconds": 2}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    Progress(run, **options)

    def test_spawned_cpu_workers_with_parent_heartbeat(self):
        with RunStore(self.root, self.identity) as run, Progress(run, total=2) as progress:
            with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
                for item, result in bounded_map(pool, abs, [-1, -2], max_pending=2, check=run.check):
                    run.save(str(item), result)
                    progress.advance()
            run.finish(["-1", "-2"], **PROV)
        self.assertTrue(inspect_run(self.root)["completed"])
        self.assertEqual(read_progress(self.root)["reported"]["usable"], 2)

    def test_worker_plan_caps_cpu_memory_and_approved_workers(self):
        with mock.patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "8"}, clear=True), \
                mock.patch.object(os, "sched_getaffinity", return_value=set(range(64))):
            plan = plan_workers(approved_workers=12, threads_per_worker=2, allocated_cpus=16,
                                allocated_memory_bytes=1000, measured_worker_memory_bytes=200,
                                baseline_memory_bytes=100)
            self.assertEqual(plan["workers"], 3)
            self.assertEqual(plan["cpu_limit"], 8)
            self.assertTrue(plan["memory_checked"])
            self.assertEqual(plan["thread_environment"], dict(
                OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                NUMEXPR_NUM_THREADS="2", RAYON_NUM_THREADS="2", POLARS_MAX_THREADS="2",
                ARROW_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
            ))
            serial = plan_workers(approved_workers=1)
            self.assertEqual(serial["workers"], 1)
            self.assertEqual(serial["thread_environment"]["TOKENIZERS_PARALLELISM"], "false")
            threaded = plan_workers(approved_workers=1, threads_per_worker=2)
            self.assertEqual(threaded["thread_environment"]["TOKENIZERS_PARALLELISM"], "true")

    def test_apply_thread_environment_checks_conflicts_before_writing(self):
        with mock.patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "8"}, clear=True), \
                mock.patch.object(os, "sched_getaffinity", return_value=set(range(4))):
            plan = plan_workers(approved_workers=2, threads_per_worker=2)
        environ = {"RAYON_NUM_THREADS": "9"}
        with self.assertRaisesRegex(ValueError, "RAYON_NUM_THREADS"):
            apply_thread_environment(plan, environ)
        self.assertEqual(environ, {"RAYON_NUM_THREADS": "9"})
        record = apply_thread_environment(plan, environ, override=True)
        self.assertEqual(record, dict(workers=2, threads_per_worker=2, cpu_limit=4,
                                      affinity_cpus=4, slurm_cpus_per_task=8,
                                      environment=plan["thread_environment"]))
        self.assertEqual(environ, record["environment"])
        self.assertEqual(apply_thread_environment(plan, environ), record)

    def test_worker_plan_needs_allocation_and_does_not_invent_memory_evidence(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                plan_workers(approved_workers=2)
            plan = plan_workers(approved_workers=1, allocated_cpus=1)
            self.assertFalse(plan["memory_checked"])
            with self.assertRaises(ValueError):
                plan_workers(approved_workers=2, allocated_cpus=1, threads_per_worker=2)
            with self.assertRaises(ValueError):
                plan_workers(approved_workers=2, allocated_cpus=2, allocated_memory_bytes=1024)

    def test_bounded_map_streams_without_materializing_input(self):
        consumed = []
        def items():
            for item in range(20):
                consumed.append(item)
                yield item
        with ThreadPoolExecutor(max_workers=2) as pool:
            stream = bounded_map(pool, lambda item: item * 2, items(), max_pending=3)
            results = [next(stream)]
            self.assertEqual(len(consumed), 3)
            results.extend(stream)
        self.assertEqual(dict(results), {item: item * 2 for item in range(20)})

    def test_bounded_map_cancels_pending_and_checks_stop_before_submit(self):
        class Executor:
            def __init__(self):
                self.futures = []
            def submit(self, function, item):
                future = Future()
                self.futures.append(future)
                return future
        calls = 0
        def check():
            nonlocal calls
            calls += 1
            if calls == 4:
                raise StopRequested("fixture stop")
        executor = Executor()
        with self.assertRaises(StopRequested):
            next(bounded_map(executor, lambda value: value, range(1000), max_pending=2, check=check))
        self.assertEqual(len(executor.futures), 1)
        self.assertTrue(executor.futures[0].cancelled())

    def test_bounded_map_does_not_silently_drop_worker_failure(self):
        def fail(value):
            raise ValueError("fixture worker failure")
        with ThreadPoolExecutor(max_workers=1) as pool, self.assertRaisesRegex(ValueError, "fixture worker failure"):
            list(bounded_map(pool, fail, [1, 2], max_pending=1))

    def test_bounded_work_resume_reuses_only_validated_items_and_reports_reuse(self):
        def execute(stop_after=None):
            with RunStore(self.root, self.identity) as run, Progress(run, total=5, unit="chunks") as progress:
                pending = []
                for item in range(5):
                    if run.load(str(item)) is not None:
                        progress.advance(reused=True)
                    else:
                        pending.append(item)
                saved = 0
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for item, value in bounded_map(pool, lambda number: number * number, pending,
                                                   max_pending=2, check=run.check):
                        run.save(str(item), value)
                        progress.advance()
                        saved += 1
                        if saved == stop_after:
                            raise StopRequested("fixture preemption")
                run.finish([str(item) for item in range(5)], **PROV)
        with self.assertRaises(StopRequested):
            execute(stop_after=2)
        before = {path.name: path.read_bytes() for path in (self.root / "records").glob("*.json")}
        execute()
        self.assertTrue(inspect_run(self.root)["completed"])
        self.assertEqual(inspect_run(self.root)["usable_items"], 5)
        self.assertEqual(read_progress(self.root)["reported"]["reused"], 2)
        for name, content in before.items():
            self.assertEqual((self.root / "records" / name).read_bytes(), content)

    def test_resume_validates_records_and_completion(self):
        with RunStore(self.root, self.identity) as run:
            run.save("doc-1", {"answer": "yes"}, raw={"response": "yes"})
        with RunStore(self.root, self.identity) as run:
            self.assertEqual(run.load("doc-1")["value"]["answer"], "yes")
            run.save("doc-2", {"answer": "no"})
            run.finish(["doc-1", "doc-2"], **PROV)
        result = inspect_run(self.root)
        self.assertTrue(result["completed"])
        self.assertEqual(result["usable_items"], 2)

    def test_identity_change_refused(self):
        with RunStore(self.root, self.identity):
            pass
        for field in ("input_sha", "code_sha", "model", "prompt", "settings", "runtime"):
            with self.subTest(field=field), self.assertRaises(IntegrityError):
                with RunStore(self.root, dict(self.identity, **{field: "changed"})):
                    pass

    def test_legacy_output_not_adopted(self):
        self.root.mkdir()
        (self.root / "old.json").write_text("{}")
        with self.assertRaises(IntegrityError), RunStore(self.root, self.identity):
            pass

    def test_duplicate_owner_rejected_and_released(self):
        with RunStore(self.root, self.identity):
            with self.assertRaises(BlockingIOError), RunStore(self.root, self.identity):
                pass
        with RunStore(self.root, self.identity):
            pass

    def test_result_tampering_rejected(self):
        with RunStore(self.root, self.identity) as run:
            run.save("doc", 1)
            run.finish(["doc"], **PROV)
            path, _ = run._paths("doc")
            record = read_json(path)
            record["value"] = 2
            atomic_json(path, record)
            with self.assertRaises(IntegrityError):
                run.load("doc")
        self.assertFalse(inspect_run(self.root)["completed"])
        self.assertEqual(inspect_run(self.root)["usable_items"], 0)

    def test_declared_artifact_tampering_rejected(self):
        with RunStore(self.root, self.identity) as run:
            (self.root / "final.txt").write_text("original")
            run.finish([], artifacts=["final.txt"], **PROV)
        (self.root / "final.txt").write_text("altered")
        self.assertFalse(inspect_run(self.root)["completed"])

    def test_completed_outputs_cannot_be_overwritten(self):
        with RunStore(self.root, self.identity) as run:
            run.save("x", 1)
            run.finish(["x"], **PROV)
            with self.assertRaises(IntegrityError):
                run.save("x", 2)
            with self.assertRaises(IntegrityError):
                run.reserve("x", input_tokens=1, output_tokens=1)

    def test_large_item_id_cannot_overflow_receipt_budget(self):
        with RunStore(self.root, self.identity, Limits(max_output_bytes=4096)) as run:
            with self.assertRaises(StopRequested):
                run.save("x" * 3000, 1)
            self.assertFalse((self.root / "records").exists())

    def test_missing_extra_duplicate_or_unreceipted_results_not_completed(self):
        with RunStore(self.root, self.identity) as run:
            run.save("x", 1)
            for expected in (["missing"], [], ["x", "x"]):
                with self.assertRaises(IntegrityError):
                    run.finish(expected, **PROV)
            data, receipt = run._paths("x")
            receipt.unlink()
            with self.assertRaises(OSError):
                run.load("x")

    def test_output_temp_files_count_toward_budget(self):
        with RunStore(self.root, self.identity, Limits(max_output_bytes=4096)) as run:
            (self.root / "unfinished.tmp").write_bytes(b"x" * 4096)
            with self.assertRaises(StopRequested):
                run.check()

    def test_stop_file_deadline_and_signal(self):
        with RunStore(self.root, self.identity) as run:
            run.install_signal_handlers()
            os.kill(os.getpid(), signal.SIGUSR1)
            with self.assertRaises(StopRequested):
                run.check()
        with self.assertRaises(StopRequested), RunStore(self.base / "expired", self.identity, Limits(deadline_epoch=time.time()-1)):
            pass
        (self.root / "STOP").touch()
        with self.assertRaises(StopRequested), RunStore(self.root, self.identity):
            pass

    def test_request_reservations_persist_and_retries_count(self):
        limits = Limits(max_requests=2, max_tokens=30, max_attempts_per_item=2)
        with RunStore(self.root, self.identity, limits) as run:
            ticket = run.reserve("doc", input_tokens=10, output_tokens=5)
            with self.assertRaises(StopRequested):
                run.reserve("other", input_tokens=1, output_tokens=1)
            run.settle(ticket)  # failed/unknown response: full charge, no refund
        with RunStore(self.root, self.identity, limits) as run:
            ticket = run.reserve("doc", input_tokens=10, output_tokens=5)
            run.settle(ticket, actual_tokens=12)
            with self.assertRaises(StopRequested):
                run.reserve("doc", input_tokens=1, output_tokens=1)
            self.assertEqual(read_json(run.control / "budget.json")["tokens"], 27)

    def test_unknown_inflight_after_crash_is_not_refunded(self):
        limits = Limits(max_requests=4, max_tokens=100)
        with RunStore(self.root, self.identity, limits) as run:
            run.reserve("doc", input_tokens=5, output_tokens=5)
        with RunStore(self.root, self.identity, limits) as run:
            with self.assertRaises(StopRequested):
                run.reserve("other", input_tokens=5, output_tokens=5)
            with self.assertRaises(IntegrityError):
                run.finish([], **PROV)

    def test_usage_above_reservation_latches_stop(self):
        limits = Limits(max_requests=3, max_tokens=100)
        with RunStore(self.root, self.identity, limits) as run:
            ticket = run.reserve("doc", input_tokens=5, output_tokens=5)
            with self.assertRaises(StopRequested):
                run.settle(ticket, actual_tokens=11)
            with self.assertRaises(StopRequested):
                run.check()
        self.assertTrue((self.root / "STOP").exists())

    def test_budget_change_does_not_resume_held_work(self):
        with RunStore(self.root, self.identity):
            pass
        with self.assertRaises(IntegrityError), RunStore(self.root, self.identity, Limits(max_requests=100)):
            pass

    def test_concurrent_reservations_cannot_overspend(self):
        limits = Limits(max_requests=3, max_tokens=30, max_in_flight=10)
        tickets = []
        errors = []
        with RunStore(self.root, self.identity, limits) as run:
            def reserve(index):
                try:
                    tickets.append(run.reserve(str(index), input_tokens=5, output_tokens=5))
                except StopRequested:
                    pass
                except BaseException as exc:
                    errors.append(exc)
            threads = [threading.Thread(target=reserve, args=(i,)) for i in range(12)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(len(tickets), 3)
            self.assertEqual(errors, [])
            for ticket in tickets:
                run.settle(ticket)

    def test_same_item_cannot_have_two_active_attempts(self):
        limits = Limits(max_requests=3, max_tokens=100, max_in_flight=3, max_attempts_per_item=3)
        with RunStore(self.root, self.identity, limits) as run:
            run.reserve("doc", input_tokens=5, output_tokens=5)
            with self.assertRaises(StopRequested):
                run.reserve("doc", input_tokens=5, output_tokens=5)

    def test_failure_evidence_is_not_a_negative_or_usable_result(self):
        with RunStore(self.root, self.identity) as run:
            run.save_failure("doc", "parse failed", raw="incomplete response")
            self.assertIsNone(run.load("doc"))
        result = inspect_run(self.root)
        self.assertEqual(result["usable_items"], 0)
        self.assertEqual(result["failed_attempts"], 1)

    def test_symlink_artifacts_and_parent_traversal_rejected(self):
        with RunStore(self.root, self.identity) as run:
            external = self.base / "external"
            external.write_text("fixture")
            (self.root / "link").symlink_to(external)
            with self.assertRaises(IntegrityError):
                run.finish([], artifacts=["link"], **PROV)
            (self.root / "link").unlink()
            with self.assertRaises(IntegrityError):
                run.finish([], artifacts=["../external"], **PROV)

    def test_stop_before_spawn_prevents_launch(self):
        def check():
            raise StopRequested("stop")
        with mock.patch.object(subprocess, "Popen") as popen, self.assertRaises(StopRequested):
            supervise(["unused"], check)
        popen.assert_not_called()

    def test_stop_after_spawn_kills_and_waits_child(self):
        calls = 0
        child_pid = self.base / "pid"
        def check():
            nonlocal calls
            calls += 1
            if calls >= 2 and child_pid.exists():
                raise StopRequested("stop after spawn")
        code = "import os,time,pathlib; pathlib.Path(" + repr(str(child_pid)) + ").write_text(str(os.getpid())); time.sleep(30)"
        with self.assertRaises(StopRequested):
            supervise([sys.executable, "-c", code], check, grace_seconds=0.1)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(child_pid.read_text()), 0)

    def test_post_spawn_race_check_cleans_child(self):
        child = mock.Mock(pid=99999999)
        checks_count = 0
        def check():
            nonlocal checks_count
            checks_count += 1
            if checks_count == 2:
                raise StopRequested("raced spawn")
        with mock.patch.object(subprocess, "Popen", return_value=child), self.assertRaises(StopRequested):
            supervise(["unused"], check)
        child.wait.assert_called()

    def test_stop_kills_descendant_that_ignores_term(self):
        pidfile = self.base / "grandchild.pid"
        descendant = ("import os,signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                      "pathlib.Path(" + repr(str(pidfile)) + ").write_text(str(os.getpid())); time.sleep(30)")
        parent = "import subprocess,sys; subprocess.Popen([sys.executable,'-c'," + repr(descendant) + "]).wait()"
        def check():
            if pidfile.exists():
                raise StopRequested("stop group")
        with self.assertRaises(StopRequested):
            supervise([sys.executable, "-c", parent], check, grace_seconds=0.1)
        pid = int(pidfile.read_text())
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            stat = Path(f"/proc/{pid}/stat")
            if not stat.exists() or stat.read_text().split()[2] == "Z":
                break
            time.sleep(0.02)
        else:
            self.fail("descendant is still running after stop")


class CheckTest(unittest.TestCase):
    def test_runtime_unknown_or_mismatch_fails(self):
        with self.assertRaises(ValueError):
            checks.preflight({}, {})
        self.assertFalse(checks.preflight({"architecture": "x86_64"}, {"architecture": "aarch64"})["passed"])
        self.assertFalse(checks.preflight({}, {"model_limit": None})["passed"])

    def test_token_allowance_uses_complete_ids_and_output_reservation(self):
        runtime = {"model": "actual", "runtime": "fixture", "tokenizer": "fixture-sha",
                   "context_window": 20, "context_window_source": "local config fixture", "request_includes_template": True}
        result = checks.token_allowance(runtime, list(range(12)), output_tokens=5, safety_tokens=3)
        self.assertTrue(result["fits"])
        self.assertEqual(result["input_allowance"], 12)
        self.assertFalse(checks.token_allowance(runtime, list(range(13)), output_tokens=5, safety_tokens=3)["fits"])
        runtime["request_includes_template"] = False
        with self.assertRaises(ValueError):
            checks.token_allowance(runtime, [], output_tokens=5, safety_tokens=3)

    def pilot(self):
        return [{"task_id": "d1", "status": "ok", "input_token_sha256": "same-ids", "answer": "yes", "score": 0.5}]

    def test_paired_calibration_pass_and_fail(self):
        a, b = self.pilot(), self.pilot()
        self.assertTrue(checks.calibration(a, b, score_atol=0.001)["passed"])
        b[0]["score"] = 0.6
        self.assertFalse(checks.calibration(a, b, score_atol=0.001)["passed"])
        b[0]["score"] = float("nan")
        self.assertFalse(checks.calibration(a, b, score_atol=0.001)["passed"])
        b[0]["status"] = "failed"
        self.assertFalse(checks.calibration(a, b, score_atol=0.001)["passed"])

    def test_calibration_rejects_coverage_token_mismatch_duplicates(self):
        a, b = self.pilot(), self.pilot()
        self.assertFalse(checks.calibration(a, [], score_atol=0)["passed"])
        b[0]["input_token_sha256"] = "different"
        self.assertFalse(checks.calibration(a, b, score_atol=0)["passed"])
        with self.assertRaises(ValueError):
            checks.calibration(a+a, b, score_atol=0)

    def test_answer_agreement_does_not_override_hidden_state_failure(self):
        a, b = self.pilot(), self.pilot()
        a[0]["representations"] = {"layer32": [1.0, 0.0]}
        b[0]["representations"] = {"layer32": [1.0, 0.02]}
        result = checks.calibration(a, b, score_atol=0, representation_limits={"relative_l2": 0.005})
        self.assertEqual(result["answer_mismatches"], 0)
        self.assertFalse(result["passed"])
        b[0]["representations"] = {"layer32": [1.0, 0.001]}
        self.assertTrue(checks.calibration(a, b, score_atol=0, representation_limits={"relative_l2": 0.005})["passed"])

    def test_slurm_and_pbs_never_infer_completion_from_absence(self):
        self.assertEqual(checks.scheduler_status("slurm", "123", "")["state"], "unknown")
        result = checks.scheduler_status("slurm", "123", "123|COMPLETED|90|2|100M|0:0\n")
        self.assertEqual(result["state"], "needs_review")
        self.assertEqual(result["accounting"]["allocated_cpus"], "2")
        self.assertEqual(result["observed"]["elapsed_minutes"], 1.5)
        self.assertEqual(checks.scheduler_status("pbs", "42.server", {})["state"], "unknown")
        result = checks.scheduler_status("pbs", "42.server", {"Jobs": {"42.server": {"job_state": "F"}}})
        self.assertEqual(result["state"], "unknown")
        result = checks.scheduler_status("pbs", "42.server", {"Jobs": {"42.server": {"job_state": "F", "Exit_status": 0}}})
        self.assertEqual(result["state"], "needs_review")

    def test_pbs_accounting_uses_placement_history_units(self):
        row = {"job_state": "F", "Exit_status": 0, "exec_host": "node1/0",
               "resources_used": {"walltime": "00:02:30", "mem": "2048kb", "cput": "00:03:00"}}
        result = checks.scheduler_status("pbs", "42.server", {"Jobs": {"42.server": row}})
        self.assertEqual(result["observed"]["elapsed_minutes"], 2.5)
        self.assertEqual(result["observed"]["max_rss"], "2.0M")
        self.assertEqual(result["node"], "node1")

    def test_scheduler_job_ids_reject_injection(self):
        for scheduler, job in (("slurm", "123;touch x"), ("pbs", "-42"), ("pbs", "42.server\nother")):
            with self.assertRaises(ValueError):
                checks.validate_job_id(scheduler, job)
        self.assertEqual(checks.validate_job_id("pbs", "42[3].server"), "42[3].server")

    # Trimmed from a real Miyabi `qstat -f -H 3692855` (2026-11-17); Variable_List shortened.
    MIYABI_QSTAT_F = (
        "Miyabi scheduled stop time: 2026/11/25(Wed) 09:00:00 (Remain: 7days 14:14:56)\n\n"
        "Job Id: 3692855.opbs\n"
        "    Job_Name = exp_0038\n"
        "    Job_Owner = a97006@miyabi-g3\n"
        "    resources_used.cput = 00:02:34\n"
        "    resources_used.mem = 8441728kb\n"
        "    resources_used.ncpus = 72\n"
        "    resources_used.walltime = 00:30:08\n"
        "    job_state = F\n"
        "    queue = debug-g\n"
        "    Error_Path = miyabi-g3:/work/gg17/a97006/00-agent/261024/Inhouse-answer-dot\n"
        "\t-ai_ModernBERT-85618f644868/work/0038-execution-c4fb708/logs/0038_compa\n"
        "\tre_gliner_zero_shot_supervised/submit.H93lU2Ff/pbs.err\n"
        "    exec_host = mg0046/0*72\n"
        "    group_list = gg17\n"
        "    Resource_List.mem = 100gb\n"
        "    Resource_List.ncpus = 72\n"
        "    Resource_List.select = 1:mpiprocs=1:ompthreads=4:mem=100gb\n"
        "    Resource_List.walltime = 00:30:00\n"
        "    Variable_List = PBS_O_HOME=/work/gg17/a97006,HF_TOKEN=not-a-real-token,\n"
        "\tPBS_O_WORKDIR=/work/gg17/a97006\n"
        "    comment = Job run at Sat Oct 24 at 20:19 on (mg0046:mem=104857600kb:ncpus=7\n"
        "\t2:ngpus=1:nvnodes-g=1) and finished\n"
        "    Exit_status = 0\n")

    def test_miyabi_qstat_text_matches_the_json_shape_and_drops_the_environment(self):
        observation = checks.pbs_text_observation(self.MIYABI_QSTAT_F)
        row = observation["Jobs"]["3692855.opbs"]
        self.assertNotIn("Variable_List", row)
        self.assertNotIn("not-a-real-token", json.dumps(observation))
        self.assertTrue(row["Error_Path"].endswith("/submit.H93lU2Ff/pbs.err"))
        self.assertEqual(row["comment"], "Job run at Sat Oct 24 at 20:19 on (mg0046:mem=104857600kb:ncpus=72:ngpus=1:nvnodes-g=1) and finished")
        self.assertEqual(row["Resource_List"]["select"], "1:mpiprocs=1:ompthreads=4:mem=100gb")
        result = checks.scheduler_status("pbs", "3692855.opbs", observation)
        self.assertEqual((result["state"], result["node"]), ("needs_review", "mg0046"))
        self.assertAlmostEqual(result["observed"]["elapsed_minutes"], 30 + 8 / 60)
        self.assertEqual(checks.pbs_text_observation("No matching job found.\n"), {"Jobs": {}})

    def test_miyabi_qstat_wrapper_falls_back_to_text_for_observe_and_queue(self):
        rejected = subprocess.CalledProcessError(2, ["qstat"], "", "qstat: error: unrecognized arguments: -F\n")
        calls = []

        def fake(argv, **kwargs):
            calls.append(argv)
            if "-F" in argv:
                raise rejected
            if argv == ["qstat"]:
                return subprocess.CompletedProcess(argv, 0, "JOB_ID JOB_NAME STATUS\n3692855  exp_0038 RUNNING\n", "")
            if "-H" in argv:
                return subprocess.CompletedProcess(argv, 0, self.MIYABI_QSTAT_F, "")
            return subprocess.CompletedProcess(argv, 0, "No unfinished job found.\n", "")

        with mock.patch("subprocess.run", side_effect=fake), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["observe", "--scheduler", "pbs", "--job-id", "3692855"]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual((result["state"], result["exit_code"]), ("needs_review", "0"))
        self.assertIn(["qstat", "-f", "-H", "-t", "3692855"], calls)
        calls.clear()
        with mock.patch("subprocess.run", side_effect=fake), contextlib.redirect_stdout(io.StringIO()) as output:
            main(["queue", "--scheduler", "pbs"])
        self.assertIn(["qstat", "-f", "-t", "3692855"], calls)
        self.assertNotIn("observation_error", json.loads(output.getvalue()))
        with temporary_directory() as directory:
            path = Path(directory) / "qstat.txt"
            path.write_text(self.MIYABI_QSTAT_F)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["observe", "--scheduler", "pbs", "--job-id", "3692855.opbs", "--input", str(path)]), 0)
            self.assertEqual(json.loads(output.getvalue())["state"], "needs_review")

    def test_unsupported_pbs_observation_returns_unknown(self):
        with temporary_directory() as directory:
            path = Path(directory) / "qstat.txt"
            path.write_text("this site returned text instead of JSON")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(["observe", "--scheduler", "pbs", "--job-id", "42.server", "--input", str(path)])
            result = json.loads(output.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(result["state"], "unknown")


class ProvenanceTest(unittest.TestCase):
    """RunStore completion provenance, MANIFEST.sha256 and lifecycle.json (env #57/#59)."""

    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.exp = self.project / "experiments" / "0001_20261027_demo"
        self.exp.mkdir(parents=True)
        (self.exp / "plan.md").write_text("# plan\n\napproved\n\n## 実行状況\n\nlater notes\n", encoding="utf-8")
        self.root = self.project / "outputs" / self.exp.name / "v-1"
        self.identity = {"input_sha256": "1" * 64, "code_sha": "fixture-code", "settings": {"seed": 1}}

    def complete(self, environment=None, **kwargs):
        environment = {"JOB_ID": "777"} if environment is None else environment
        with mock.patch.dict(os.environ, environment, clear=True), mock.patch.object(
                store_module, "_git_head", return_value="a" * 40) as head:
            with RunStore(self.root, self.identity) as run:
                run.save("doc", {"answer": "yes"})
                (self.root / "results.parquet").write_bytes(b"rows")
                (self.root / "experiment.log").write_text("growing")
                (self.root / ".variant_key_original.txt").write_text("raw/key\n")
                marker = run.finish(["doc"], artifacts=["results.parquet"], **kwargs)
        return marker, head

    def test_derived_provenance_manifest_and_lifecycle(self):
        marker, head = self.complete()
        head.assert_called_once_with(self.project.resolve())
        completion = read_json(self.root / "completion.json")
        self.assertEqual(completion, marker)
        self.assertEqual(completion["job_id"], "777")
        self.assertEqual(completion["code_commit"], "a" * 40)
        self.assertEqual(completion["input_sha256"], "1" * 64)
        self.assertEqual(completion["plan_sha256"], store_module.plan_sha256(self.exp / "plan.md"))
        for key in store_module.PROVENANCE_KEYS:
            self.assertTrue(completion[key], key)
        manifest = (self.root / "MANIFEST.sha256").read_bytes()
        self.assertEqual(completion["manifest_sha256"], hashlib.sha256(manifest).hexdigest())
        lines = manifest.decode().splitlines()
        names = [line[66:] for line in lines]
        self.assertEqual(names, sorted(names))
        self.assertIn("results.parquet", names)
        for relative, sha in completion["files"].items():
            self.assertIn(f"{sha}  {relative}", lines)
        for excluded in ("completion.json", "lifecycle.json", "MANIFEST.sha256", ".variant_key_original.txt",
                         "experiment.log", ".runtime/owner.lock", ".runtime/write.lock"):
            self.assertNotIn(excluded, names)
        lifecycle = read_json(self.root / "lifecycle.json")
        self.assertEqual((lifecycle["state"], lifecycle["superseded_by"]), ("active", None))
        self.assertIsNotNone(datetime.fromisoformat(lifecycle["decided_at"]).tzinfo)
        self.assertTrue(inspect_run(self.root)["completed"])

    @unittest.skipUnless(shutil.which("sha256sum") or shutil.which("shasum"), "no sha256sum/shasum")
    def test_manifest_verifies_with_sha256sum(self):
        self.complete()
        command = ["sha256sum", "-c"] if shutil.which("sha256sum") else ["shasum", "-a", "256", "-c"]
        result = subprocess.run([*command, "MANIFEST.sha256"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_execution_record_maps_job_and_commit(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(store_module, "_git_head") as head:
            with RunStore(self.root, self.identity) as run:
                atomic_json(self.root / ".runtime" / "execution.json", {"job_id": "55", "git_commit": "b" * 40})
                run.save("doc", 1)
                marker = run.finish(["doc"])
        head.assert_not_called()
        self.assertEqual((marker["job_id"], marker["code_commit"]), ("55", "b" * 40))

    def test_job_id_priority(self):
        cases = [({"JOB_ID": "1", "SLURM_JOB_ID": "2", "PBS_JOBID": "3"}, {}, "1"),
                 ({"SLURM_JOB_ID": "2", "PBS_JOBID": "3"}, {}, "2"),
                 ({"PBS_JOBID": "3.server"}, {}, "3.server"),
                 ({"JOB_ID": "1"}, {"job_id": "explicit"}, "explicit")]
        for environment, explicit, expected in cases:
            with self.subTest(environment=environment), mock.patch.dict(os.environ, environment, clear=True):
                result = store_module.resolve_provenance(self.root, self.identity, code_commit="c" * 40,
                                                         plan_sha256_value="d" * 64, **explicit)
                self.assertEqual(result["job_id"], expected)

    def test_missing_values_fail_before_writing(self):
        cases = [({"input_sha256": None}, {"JOB_ID": "1"}, "input_sha256"),
                 ({}, {}, "job_id")]
        for identity_change, environment, needle in cases:
            with self.subTest(needle=needle):
                shutil.rmtree(self.project / "outputs", ignore_errors=True)
                identity = {k: v for k, v in dict(self.identity, **identity_change).items() if v is not None}
                with mock.patch.dict(os.environ, environment, clear=True), mock.patch.object(
                        store_module, "_git_head", return_value="a" * 40):
                    with RunStore(self.root, identity) as run:
                        run.save("doc", 1)
                        with self.assertRaisesRegex(ValueError, needle):
                            run.finish(["doc"])
                for name in ("completion.json", "MANIFEST.sha256", "lifecycle.json"):
                    self.assertFalse((self.root / name).exists(), name)
        (self.exp / "plan.md").unlink()
        shutil.rmtree(self.project / "outputs")
        with mock.patch.dict(os.environ, {"JOB_ID": "1"}, clear=True), RunStore(self.root, self.identity) as run:
            run.save("doc", 1)
            with self.assertRaisesRegex(ValueError, "plan_sha256"):
                run.finish(["doc"], code_commit="a" * 40)
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            store_module.resolve_provenance(self.root, {}, input_sha256="not-a-sha", job_id="1",
                                            plan_sha256_value="d" * 64, code_commit="a" * 40)

    def test_unsafe_names_and_symlinks_rejected(self):
        for name in ("bad\nname.txt", "bad\\name.txt"):
            with self.subTest(name=name):
                shutil.rmtree(self.project / "outputs", ignore_errors=True)
                with RunStore(self.root, self.identity) as run:
                    run.save("doc", 1)
                    (self.root / name).write_text("x")
                    with self.assertRaises(IntegrityError):
                        run.finish(["doc"], **PROV)
                self.assertFalse((self.root / "completion.json").exists())
        shutil.rmtree(self.project / "outputs")
        with RunStore(self.root, self.identity) as run:
            run.save("doc", 1)
            (self.root / "link").symlink_to(self.exp / "plan.md")
            with self.assertRaises(IntegrityError):
                run.finish(["doc"], **PROV)

    def test_manifest_tampering_invalidates_completion(self):
        self.complete()
        path = self.root / "MANIFEST.sha256"
        path.write_text(path.read_text().replace("results.parquet", "results2.parquet"))
        self.assertFalse(inspect_run(self.root)["completed"])

    def test_legacy_receipt_without_provenance_still_valid_and_not_rewritten(self):
        with RunStore(self.root, self.identity) as run:
            run.save("doc", 1)
            legacy = run.finish(["doc"], provenance=False)
        self.assertEqual(set(legacy), {"schema", "status", "run_id", "expected_ids", "files"})
        self.assertFalse((self.root / "MANIFEST.sha256").exists())
        self.assertTrue(inspect_run(self.root)["completed"])
        with mock.patch.dict(os.environ, {}, clear=True), RunStore(self.root, self.identity) as run:
            self.assertEqual(run.finish(["doc"]), legacy)  # no provenance needed to re-confirm
        self.assertFalse((self.root / "MANIFEST.sha256").exists())
        self.assertFalse((self.root / "lifecycle.json").exists())

    def test_refinish_is_idempotent_even_if_job_changes(self):
        marker, _ = self.complete()
        before = (self.root / "MANIFEST.sha256").read_bytes()
        with mock.patch.dict(os.environ, {"JOB_ID": "999"}, clear=True), RunStore(self.root, self.identity) as run:
            self.assertEqual(run.finish(["doc"], artifacts=["results.parquet"]), marker)
        self.assertEqual((self.root / "MANIFEST.sha256").read_bytes(), before)

    def test_reserved_artifact_names(self):
        with RunStore(self.root, self.identity) as run:
            run.save("doc", 1)
            for name in ("MANIFEST.sha256", "lifecycle.json", "completion.json"):
                with self.subTest(name=name), self.assertRaises(IntegrityError):
                    run.finish(["doc"], artifacts=[name], **PROV)

    def test_write_lifecycle_on_completed_run(self):
        self.complete()
        completion = (self.root / "completion.json").read_bytes()
        manifest = (self.root / "MANIFEST.sha256").read_bytes()
        sibling = self.root.parent / "v-2"
        with self.assertRaises(FileNotFoundError):
            store_module.write_lifecycle(self.root, "superseded", "newer run", superseded_by="v-2")
        sibling.mkdir()
        for args in (("unknown", "x"), ("archived", " "), ("superseded", "x"), ("archived", "x", "v-2"),
                     ("superseded", "x", "v-1"), ("superseded", "x", "../v-2")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                store_module.write_lifecycle(self.root, *args)
        record = store_module.write_lifecycle(self.root, "superseded", "newer run", superseded_by="v-2")
        self.assertEqual(read_json(self.root / "lifecycle.json"), record)
        self.assertEqual(record["superseded_by"], "v-2")
        for state in ("archived", "rejected", "active"):
            self.assertEqual(store_module.write_lifecycle(self.root, state, "decision")["state"], state)
        self.assertEqual((self.root / "completion.json").read_bytes(), completion)
        self.assertEqual((self.root / "MANIFEST.sha256").read_bytes(), manifest)
        self.assertTrue(inspect_run(self.root)["completed"])

    def test_plan_digest_matches_experiment_gate(self):
        gate_path = Path(__file__).resolve().parents[2] / "tools" / "agents" / "experiment_gate.py"
        if not gate_path.is_file():
            self.skipTest("experiment_gate.py is only present in the env repository")
        spec = importlib.util.spec_from_file_location("experiment_gate_for_runtime_test", gate_path)
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        plans = ["# p\n\nbody\n\n## 実行状況\n\nresults\n", "# p\nno status heading\n\n\n",
                 "# p\r\nwindows\r\n## 実行状況  \r\nx\r\n", "", "## 実行状況\nonly status\n",
                 "# p\n## 実行状況したい\nnot a heading\n"]
        for index, text in enumerate(plans):
            path = self.project / f"plan-{index}.md"
            path.write_bytes(text.encode("utf-8"))
            with self.subTest(text=text):
                self.assertEqual(store_module.plan_sha256(path), gate.plan_digest(path))

    def test_outputs_audit_accepts_runstore_completion(self):
        audit_path = Path(__file__).resolve().parents[2] / "tools" / "research" / "audit" / "outputs_audit.py"
        if not audit_path.is_file():
            self.skipTest("outputs_audit.py is only present in the env repository")
        spec = importlib.util.spec_from_file_location("outputs_audit_for_runtime_test", audit_path)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        self.assertEqual(tuple(audit.PROVENANCE_KEYS), store_module.PROVENANCE_KEYS)
        self.complete()
        runs = audit.audit(self.project, max_files=1000, candidate_days=30, job_states=None)["runs"]
        self.assertEqual([(run["path"], run["state"], run["findings"], run["notes"]) for run in runs],
                         [(f"outputs/{self.exp.name}/v-1", "active", [], [])])


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.path = self.base / "pipeline.json"
        self.state = self.base / "state"
        command = [sys.executable, "-c", "import os,pathlib; pathlib.Path(os.environ['RESEARCH_STAGE_ROOT'],'artifact.txt').write_text('validated fixture')"]
        self.spec = {"schema": 1, "identity": {"dataset": "fixture", "code": "inline-v1"}, "stages": [
            {"name": name, "scheduler": "slurm", "submission_host": "fixture-host", "command": command,
             "depends_on": deps, "artifacts": ["artifact.txt"]}
            for name, deps in (("prepare", []), ("compute", ["prepare"]))]}
        self.write()

    def write(self):
        atomic_json(self.path, self.spec)

    def run_stage(self, name):
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "123"}):
            return workflow.run_stage(self.path, self.state, name, workflow.pipeline_id(self.spec))

    def test_plan_is_read_only_and_dag_ordered(self):
        result = workflow.plan_pipeline(self.path, self.state, "fixture-cli.py")
        self.assertFalse(self.state.exists())
        self.assertEqual([s["name"] for s in result["stages"]], ["prepare", "compute"])
        self.assertEqual(result["stages"][1]["receipt_gates"], ["prepare"])

    def test_dependencies_require_validated_receipts_and_resume(self):
        with self.assertRaises(OSError):
            self.run_stage("compute")
        self.assertTrue(self.run_stage("prepare")["completed"])
        self.assertTrue(self.run_stage("compute")["completed"])
        with mock.patch.object(workflow, "supervise") as child:
            self.assertTrue(self.run_stage("compute")["completed"])
        child.assert_not_called()
        (self.state / "prepare" / "run" / "artifact.txt").write_text("changed")
        with self.assertRaises(IntegrityError):
            self.run_stage("compute")

    def test_stage_requires_allocation_and_frozen_pipeline(self):
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(IntegrityError):
            self.run_stage_without_env()
        with self.assertRaises(IntegrityError):
            workflow.run_stage(self.path, self.state, "prepare", "wrong-sha")

    def run_stage_without_env(self):
        return workflow.run_stage(self.path, self.state, "prepare", workflow.pipeline_id(self.spec))

    def test_cycle_or_reserved_resource_options_rejected(self):
        self.spec["stages"][0]["depends_on"] = ["compute"]
        self.write()
        with self.assertRaises(ValueError):
            workflow.load_pipeline(self.path)
        self.spec["stages"][0]["depends_on"] = []
        self.spec["stages"][0]["resource_args"] = ["--wrap=unsafe"]
        self.write()
        with self.assertRaises(ValueError):
            workflow.load_pipeline(self.path)

    def test_duplicate_submission_rejected_and_afterok_generated(self):
        with mock.patch.object(workflow.platform, "node", return_value="fixture-host"), mock.patch.object(
                workflow.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "123;cluster\n", "")) as submit:
            first = workflow.submit_stage(self.path, self.state, "prepare", "fixture-cli.py")
            self.assertEqual(first["job_id"], "123")
            with self.assertRaises(IntegrityError):
                workflow.submit_stage(self.path, self.state, "prepare", "fixture-cli.py")
            self.assertEqual(submit.call_count, 1)
        plan = workflow.plan_pipeline(self.path, self.state, "fixture-cli.py")
        self.assertIn("--dependency=afterok:123", plan["stages"][1]["submission_argv"])

    def test_ambiguous_submission_never_automatically_retries(self):
        with mock.patch.object(workflow.platform, "node", return_value="fixture-host"), mock.patch.object(
                workflow.subprocess, "run", side_effect=OSError("fixture disconnected")) as submit:
            with self.assertRaises(OSError):
                workflow.submit_stage(self.path, self.state, "prepare", "fixture-cli.py")
            with self.assertRaises(IntegrityError):
                workflow.submit_stage(self.path, self.state, "prepare", "fixture-cli.py")
            self.assertEqual(submit.call_count, 1)
        self.assertEqual(read_json(self.state / "prepare" / "submission.json")["state"], "unknown")

    def test_pbs_submission_preserves_server_suffix(self):
        for stage in self.spec["stages"]:
            stage["scheduler"] = "pbs"
        self.write()
        with mock.patch.object(workflow.platform, "node", return_value="fixture-host"), mock.patch.object(
                workflow.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "42.server\n", "")):
            result = workflow.submit_stage(self.path, self.state, "prepare", "fixture-cli.py")
        self.assertEqual(result["job_id"], "42.server")
        plan = workflow.plan_pipeline(self.path, self.state, "fixture-cli.py")
        self.assertIn("depend=afterok:42.server", plan["stages"][1]["submission_argv"])

    def test_code_bundle_changes_and_short_dependency_override_are_rejected(self):
        source = self.base / "worker.py"
        source.write_text("print('frozen')")
        self.spec["code_files"] = {"worker.py": workflow.file_digest(self.base, "worker.py")}
        self.write()
        workflow.load_pipeline(self.path)
        source.write_text("print('changed')")
        with self.assertRaises(IntegrityError):
            workflow.load_pipeline(self.path)
        self.spec.pop("code_files")
        self.spec["stages"][0]["resource_args"] = ["-d", "afterany:123"]
        self.write()
        with self.assertRaises(ValueError):
            workflow.load_pipeline(self.path)

    def test_held_stage_or_wrong_host_never_submits(self):
        self.spec["stages"][0]["held"] = True
        self.write()
        with mock.patch.object(workflow.subprocess, "run") as submit, self.assertRaises(IntegrityError):
            workflow.submit_stage(self.path, self.state, "prepare", "fixture-cli.py")
        submit.assert_not_called()

    def test_cli_requires_apply_for_submission(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["submit", "--pipeline", str(self.path), "--state", str(self.state), "--name", "prepare"])

    def test_failed_calibration_blocks_bulk_submission(self):
        command = [sys.executable, "-c", "import os,pathlib; pathlib.Path(os.environ['RESEARCH_STAGE_ROOT'],'calibration.json').write_text('{\"passed\": false, \"policy\": {\"score_atol\": 0.01}}')"]
        self.spec["stages"][0].update(command=command, artifacts=["calibration.json"])
        self.spec["stages"][1]["requires_reports"] = [{"stage": "prepare", "artifact": "calibration.json",
            "required": {"passed": True, "policy": {"score_atol": 0.01}}}]
        self.write()
        self.run_stage("prepare")
        with mock.patch.object(workflow.platform, "node", return_value="fixture-host"), mock.patch.object(
                workflow.subprocess, "run") as submit, self.assertRaises(IntegrityError):
            workflow.submit_stage(self.path, self.state, "compute", "fixture-cli.py")
        submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
