"""Opt-in packing and file bounds: synthetic records, no jobs or real-data scans."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

try:
    from lib.research_runtime import IntegrityError, Limits, RunStore, StopRequested, inspect_run
    from lib.research_runtime.store import digest, encode
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/research/runtime"))
    from research_runtime import IntegrityError, Limits, RunStore, StopRequested, inspect_run
    from research_runtime.store import digest, encode


def snapshot(root):
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file() and not path.is_symlink()}


class PackedRuntimeStoreTests(unittest.TestCase):
    def setUp(self):
        # This test is also distributed without the env test helpers.
        temporary = tempfile.TemporaryDirectory(dir=os.path.realpath(tempfile.gettempdir()))
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "run"
        self.identity = {"input": "fixed-fixture", "code": "fixture-v1", "model": "none"}

    def run_store(self, **options):
        return RunStore(self.root, self.identity, backend="sqlite", **options)

    def test_hundred_items_and_failures_use_constant_file_count_and_preserve_api(self):
        with self.run_store(max_files=12) as run:
            for index in range(10):
                run.save(str(index), {"answer": index}, raw="raw fixture")
            initial_files = run.output_file_count()
            for index in range(10, 100):
                run.save(str(index), {"answer": index}, raw="raw fixture")
            for _ in range(3):
                run.save_failure("ambiguous", "unresolved", raw={"response": "unknown"})
            self.assertEqual(run.output_file_count(), initial_files)
            self.assertLess(initial_files, 12)
            self.assertEqual(run.load("52")["value"], {"answer": 52})
            run.finish([str(index) for index in range(100)], provenance=False)
        before = snapshot(self.root)
        report = inspect_run(self.root)
        self.assertTrue(report["completed"])
        self.assertEqual((report["usable_items"], report["failed_attempts"]), (100, 3))
        self.assertEqual(snapshot(self.root), before)
        self.assertFalse((self.root / "records").exists())
        self.assertFalse((self.root / ".runtime/receipts").exists())

    def test_duplicate_is_idempotent_and_different_payload_is_rejected(self):
        task = "x'); DROP TABLE items; --/日本語"
        with self.run_store() as run:
            run.save(task, {"value": 1}, raw="source")
            before = (self.root / "records.sqlite3").read_bytes()
            run.save(task, {"value": 1}, raw="source")
            self.assertEqual((self.root / "records.sqlite3").read_bytes(), before)
            with self.assertRaises(IntegrityError):
                run.save(task, {"value": 2}, raw="source")
            self.assertEqual(run.load(task)["raw"], "source")

    def test_abrupt_uncommitted_writer_recovers_without_duplicate_or_partial_item(self):
        with self.run_store(max_files=12) as run:
            run.save("saved", 1)
        record = {"task_id": "uncommitted", "run_id": digest(self.identity), "value": 2, "raw": None}
        script = """import hashlib,json,os,sqlite3,sys
db=sqlite3.connect(sys.argv[1],isolation_level=None)
db.execute('PRAGMA cache_size=1')
db.execute('PRAGMA cache_spill=ON')
db.execute('BEGIN IMMEDIATE')
record=json.loads(bytes.fromhex(sys.argv[5])); record['value']='x'*131072
data=json.dumps(record,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
db.execute('INSERT INTO items VALUES (?,?,?,?,?)',(sys.argv[2],sys.argv[3],sys.argv[4],data,hashlib.sha256(data).hexdigest()))
os._exit(17)
"""
        data = encode(record)
        process = subprocess.run([sys.executable, "-c", script, str(self.root / "records.sqlite3"),
                                  digest("uncommitted"), "uncommitted", record["run_id"], data.hex(), hashlib.sha256(data).hexdigest()],
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 17, process.stderr)
        self.assertGreater((self.root / "records.sqlite3-journal").stat().st_size, 0)
        before = snapshot(self.root)
        try:
            inspect_run(self.root)  # A hot journal may instead require owning-writer recovery.
        except IntegrityError:
            pass
        self.assertEqual(snapshot(self.root), before)
        with self.run_store(max_files=12) as run:
            self.assertEqual(run.load("saved")["value"], 1)
            self.assertIsNone(run.load("uncommitted"))
            run.save("uncommitted", 2)
            run.finish(["saved", "uncommitted"], provenance=False)
        self.assertTrue(inspect_run(self.root)["completed"])

    def test_reservation_limits_and_unknown_usage_survive_packed_resume(self):
        limits = Limits(max_requests=2, max_tokens=20, max_attempts_per_item=2)
        with self.run_store(limits=limits) as run:
            ticket = run.reserve("task", input_tokens=4, output_tokens=5)
            run.save("task", "result")
        with self.run_store(limits=limits) as run:
            with self.assertRaises(StopRequested):
                run.reserve("task", input_tokens=1, output_tokens=1)
            run.settle(ticket)
            self.assertEqual(inspect_run(self.root)["budget"]["tokens"], 9)
            run.finish(["task"], provenance=False)

    def test_storage_and_existing_limits_policy_are_strict_on_resume(self):
        with self.run_store(max_files=12) as run:
            run.save("one", 1)
        before = snapshot(self.root)
        for options in ({"backend": "json", "max_files": 12}, {"backend": "sqlite", "max_files": 13},
                        {"backend": "sqlite", "max_files": 12, "limits": Limits(max_tokens=1)}):
            with self.subTest(options=options), self.assertRaises(IntegrityError):
                with RunStore(self.root, self.identity, **options):
                    pass
        self.assertEqual(snapshot(self.root), before)

    def test_legacy_json_run_is_never_adopted_or_given_a_new_file_quota(self):
        with RunStore(self.root, self.identity) as run:
            run.save("legacy", 1)
            run.finish(["legacy"], provenance=False)
        before = snapshot(self.root)
        for options in ({"backend": "sqlite"}, {"max_files": 12}):
            with self.subTest(options=options), self.assertRaises(IntegrityError):
                with RunStore(self.root, self.identity, **options):
                    pass
        self.assertEqual(snapshot(self.root), before)
        self.assertFalse((self.root / ".runtime/storage.json").exists())
        self.assertTrue(inspect_run(self.root)["completed"])

    def test_byte_guard_rejects_growth_without_corrupting_prior_item(self):
        with self.run_store(limits=Limits(max_output_bytes=200000)) as run:
            run.save("saved", 1)
            before = (self.root / "records.sqlite3").read_bytes()
            with self.assertRaises(StopRequested):
                run.save("large", "x" * 100000)
            self.assertEqual((self.root / "records.sqlite3").read_bytes(), before)
            self.assertEqual(run.load("saved")["value"], 1)
            self.assertIsNone(run.load("large"))
            self.assertLessEqual(run.output_bytes(), 200000)

    def test_long_identifier_index_copies_are_reserved_before_transaction(self):
        with self.run_store(limits=Limits(max_output_bytes=300000)) as run:
            run.save("saved", 1)
            before = (self.root / "records.sqlite3").read_bytes()
            task_id = "x" * 100000
            with self.assertRaisesRegex(StopRequested, "packed data and rollback journal"):
                run.save(task_id, 0)
            self.assertEqual((self.root / "records.sqlite3").read_bytes(), before)
            self.assertIsNone(run.load(task_id))
            self.assertEqual(run.load("saved")["value"], 1)
            self.assertLessEqual(run.output_bytes(), 300000)

    def test_opt_in_file_guard_counts_atomic_temporary_and_control_files(self):
        with RunStore(self.root, self.identity, max_files=7) as run:
            run.save("saved", 1)
            before = snapshot(self.root)
            with self.assertRaises(StopRequested):
                run.save("not-saved", 2)
            with self.assertRaises(StopRequested):
                run.finish(["saved"], provenance=False)
            self.assertEqual(snapshot(self.root), before)
            self.assertLessEqual(run.output_file_count(), 7)
        self.assertEqual(inspect_run(self.root)["usable_items"], 1)
        tiny = self.base / "tiny"
        with self.assertRaises(StopRequested), RunStore(tiny, self.identity, max_files=1):
            pass
        self.assertLessEqual(sum(path.is_file() for path in tiny.rglob("*")), 1)

    def test_tampered_row_or_schema_is_not_reused(self):
        with self.run_store() as run:
            run.save("item", 1)
        with sqlite3.connect(self.root / "records.sqlite3") as connection:
            connection.execute("UPDATE items SET record=?", (b'{"tampered":true}',))
        with self.run_store() as run:
            with self.assertRaises(IntegrityError):
                run.load("item")
        result = inspect_run(self.root)
        self.assertEqual(result["usable_items"], 0)
        self.assertEqual(len(result["invalid_items"]), 1)
        with sqlite3.connect(self.root / "records.sqlite3") as connection:
            connection.execute("CREATE VIEW unexpected AS SELECT * FROM items")
        with self.assertRaises(IntegrityError), self.run_store():
            pass

    def test_corrupt_failure_evidence_blocks_completion_without_losing_valid_items(self):
        with self.run_store() as run:
            run.save("ok", 1)
            run.save_failure("unresolved", "fixture failure", raw="source")
            with sqlite3.connect(self.root / "records.sqlite3") as connection:
                connection.execute("UPDATE failures SET record=?", (b'{"tampered":true}',))
            with self.assertRaisesRegex(IntegrityError, "failure receipt"):
                run.finish(["ok"], provenance=False)
            self.assertFalse((self.root / "completion.json").exists())
            self.assertEqual(run.load("ok")["value"], 1)

    def test_completion_covers_database_receipts_and_artifacts_and_is_immutable(self):
        with self.run_store() as run:
            run.save("item", 1)
            (self.root / "result.txt").write_text("original")
            marker = run.finish(["item"], artifacts=["result.txt"], provenance=False)
            self.assertIn("records.sqlite3", marker["files"])
            for operation in (lambda: run.save("item", 2), lambda: run.save_failure("item", "failure")):
                with self.assertRaises(IntegrityError):
                    operation()
        before = snapshot(self.root)
        with self.run_store() as run:
            self.assertEqual(run.finish(["item"], artifacts=["result.txt"], provenance=False), marker)
        self.assertEqual(snapshot(self.root), before)
        (self.root / "result.txt").write_text("changed")
        self.assertFalse(inspect_run(self.root)["completed"])

    def test_changing_payload_and_its_row_sha_still_breaks_completed_database_hash(self):
        with self.run_store() as run:
            run.save("item", 1)
            run.finish(["item"], provenance=False)
        record = {"task_id": "item", "run_id": digest(self.identity), "value": 2, "raw": None}
        data = encode(record)
        with sqlite3.connect(self.root / "records.sqlite3") as connection:
            connection.execute("UPDATE items SET record=?,sha256=?", (data, hashlib.sha256(data).hexdigest()))
        result = inspect_run(self.root)
        self.assertFalse(result["completed"])
        self.assertIn("completion hash differs", result["completion_error"])

    def test_symlink_database_journal_and_root_are_rejected_without_target_writes(self):
        for suffix in ("", "-journal", "-wal", "-shm"):
            with self.subTest(suffix=suffix):
                self.root = self.base / ("run" + (suffix or "-db"))
                with self.run_store() as run:
                    run.save("item", 1)
                target = self.base / ("target" + (suffix or "-db"))
                target.write_text("preserve")
                path = self.root / ("records.sqlite3" + suffix)
                if path.exists():
                    path.unlink()
                path.symlink_to(target)
                with self.assertRaises(IntegrityError), self.run_store():
                    pass
                self.assertEqual(target.read_text(), "preserve")
        actual = self.base / "actual"
        actual.mkdir()
        alias = self.base / "alias"
        alias.symlink_to(actual, target_is_directory=True)
        with self.assertRaises(IntegrityError), RunStore(alias / "run", self.identity, backend="sqlite"):
            pass
        self.assertEqual(list(actual.iterdir()), [])

    def test_missing_initialized_database_is_not_silently_recreated(self):
        with self.run_store() as run:
            run.save("item", 1)
        (self.root / "records.sqlite3").unlink()
        with self.assertRaises(IntegrityError), self.run_store():
            pass
        self.assertFalse((self.root / "records.sqlite3").exists())

    def test_interrupted_initial_schema_can_resume_but_initialized_empty_db_is_rejected(self):
        with self.run_store():
            pass
        initialized = self.root / ".runtime/sqlite-initialized.json"
        initialized.unlink()
        (self.root / "records.sqlite3").write_bytes(b"")
        with self.run_store() as run:
            run.save("item", 1)
        self.assertTrue(initialized.is_file())
        (self.root / "records.sqlite3").write_bytes(b"")
        with self.assertRaises(IntegrityError), self.run_store():
            pass

    def test_json_opt_in_policy_is_in_completed_hashes_without_changing_legacy_limits(self):
        with RunStore(self.root, self.identity, max_files=12) as run:
            run.save("item", 1)
            marker = run.finish(["item"], provenance=False)
        self.assertIn(".runtime/storage.json", marker["files"])
        path = self.root / ".runtime/storage.json"
        value = json.loads(path.read_text())
        value["max_files"] = 13
        path.write_bytes(encode(value))
        self.assertFalse(inspect_run(self.root)["completed"])


if __name__ == "__main__":
    unittest.main()
