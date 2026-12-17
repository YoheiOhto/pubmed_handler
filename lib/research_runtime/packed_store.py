"""Opt-in SQLite item/receipt storage; no migration and no inspection writes."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import uuid

from .store import IntegrityError, digest, encode

DATABASE = "records.sqlite3"
SCHEMA = {
    "metadata": "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "items": "CREATE TABLE items (task_key TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE, run_id TEXT NOT NULL, record BLOB NOT NULL, sha256 TEXT NOT NULL)",
    "failures": "CREATE TABLE failures (failure_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, run_id TEXT NOT NULL, record BLOB NOT NULL, sha256 TEXT NOT NULL)",
}


class PackedStore:
    def __init__(self, root, run_id):
        self.root, self.run_id = Path(root), run_id
        self.path = self.root / DATABASE

    def safe_paths(self):
        for path in (self.path, *(Path(str(self.path) + suffix) for suffix in ("-journal", "-wal", "-shm"))):
            if path.is_symlink():
                raise IntegrityError(f"symlink packed store or journal: {path}")
            if path.exists():
                info = path.stat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise IntegrityError(f"packed store must be an unshared regular file: {path}")
        if any(Path(str(self.path) + suffix).exists() for suffix in ("-wal", "-shm")):
            raise IntegrityError("WAL sidecars are unsupported; do not alter the journal mode")

    @contextlib.contextmanager
    def connection(self, *, write=False):
        self.safe_paths()
        connection = None
        try:
            target = str(self.path) if write else self.path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(target, uri=not write, timeout=5, isolation_level=None)
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA temp_store=MEMORY")
            connection.execute("PRAGMA cache_spill=OFF")
            if write:
                connection.execute("PRAGMA synchronous=FULL")
            if connection.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise IntegrityError("packed store requires DELETE journal mode")
            if connection.execute("PRAGMA page_size").fetchone()[0] != 4096:
                raise IntegrityError("packed store requires 4096-byte pages")
            yield connection
        except sqlite3.Error as error:
            raise IntegrityError(f"packed store cannot be validated: {error}") from error
        finally:
            if connection is not None:
                connection.close()

    def validate_schema(self, connection):
        objects = {name: (kind, sql) for name, kind, sql in connection.execute(
            "SELECT name,type,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'")}
        if objects != {name: ("table", sql) for name, sql in SCHEMA.items()}:
            raise IntegrityError("packed store schema differs")
        if dict(connection.execute("SELECT key,value FROM metadata")) != {"schema": "1", "run_id": self.run_id}:
            raise IntegrityError("packed store identity differs")

    def initialize(self, before_write, *, allow_empty=False):
        fresh = not self.path.exists() or self.path.stat().st_size == 0
        if fresh and not allow_empty:
            raise IntegrityError("initialized packed database is empty or missing")
        before_write(0)
        with self.connection(write=True) as connection:
            # An interrupted first schema transaction can recover to an empty
            # DB. Only a run without its initialization receipt may create it.
            empty = connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == 0
            if fresh or empty:
                if not allow_empty:
                    raise IntegrityError("initialized packed database has no schema")
                connection.execute("BEGIN IMMEDIATE")
                try:
                    for sql in SCHEMA.values():
                        connection.execute(sql)
                    connection.executemany("INSERT INTO metadata VALUES (?,?)", (("schema", "1"), ("run_id", self.run_id)))
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
            self.validate_schema(connection)
            if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise IntegrityError("packed store structural integrity check failed")
        # Preserve directory entries too, not just SQLite's database fsync.
        descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def decode_item(self, row, *, task_id=None):
        key, identifier, run_id, data, sha = row
        if not isinstance(identifier, str) or not identifier or key != digest(identifier) or run_id != self.run_id:
            raise IntegrityError("packed item identity differs")
        if task_id is not None and identifier != task_id:
            raise IntegrityError("packed task identity differs")
        if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != sha:
            raise IntegrityError(f"invalid packed item receipt: {identifier}")
        try:
            record = json.loads(data)
        except (ValueError, UnicodeError) as error:
            raise IntegrityError(f"invalid packed item JSON: {identifier}") from error
        if (not isinstance(record, dict) or record.get("task_id") != identifier or record.get("run_id") != self.run_id
                or encode(record) != data):
            raise IntegrityError(f"packed result identity/content differs: {identifier}")
        return record

    def load(self, task_id):
        with self.connection() as connection:
            self.validate_schema(connection)
            row = connection.execute("SELECT task_key,task_id,run_id,record,sha256 FROM items WHERE task_key=?",
                                     (digest(task_id),)).fetchone()
            return None if row is None else self.decode_item(row, task_id=task_id)

    def rows(self):
        with self.connection() as connection:
            self.validate_schema(connection)
            yield from connection.execute("SELECT task_key,task_id,run_id,record,sha256 FROM items ORDER BY task_key")

    def task_ids(self):
        return [self.decode_item(row)["task_id"] for row in self.rows()]

    def save(self, task_id, record, before_write):
        data = encode(record)
        before_write(len(data))
        with self.connection(write=True) as connection:
            self.validate_schema(connection)
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("INSERT INTO items VALUES (?,?,?,?,?)", (
                    digest(task_id), task_id, self.run_id, data, hashlib.sha256(data).hexdigest()))
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def save_failure(self, task_id, record, before_write):
        data = encode(record)
        before_write(len(data))
        with self.connection(write=True) as connection:
            self.validate_schema(connection)
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("INSERT INTO failures VALUES (?,?,?,?,?)", (
                    uuid.uuid4().hex, task_id, self.run_id, data, hashlib.sha256(data).hexdigest()))
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def failure_count(self):
        count = 0
        with self.connection() as connection:
            self.validate_schema(connection)
            for task_id, run_id, data, sha in connection.execute("SELECT task_id,run_id,record,sha256 FROM failures"):
                if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != sha or run_id != self.run_id:
                    raise IntegrityError("invalid packed failure receipt")
                try:
                    record = json.loads(data)
                except (ValueError, UnicodeError) as error:
                    raise IntegrityError("invalid packed failure JSON") from error
                if (not isinstance(record, dict) or record.get("task_id") != task_id or
                        record.get("run_id") != self.run_id or encode(record) != data):
                    raise IntegrityError("packed failure identity differs")
                count += 1
        return count
