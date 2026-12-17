"""Single-owner, append-only checksummed JSONL for filesystems without SQLite guarantees."""
import json
import os
import stat

from .store import IntegrityError, digest, encode


class LineStore:
    def __init__(self, root, run_id):
        self.path = root / "records.jsonl"
        self.run_id = run_id
        self.offsets = {}
        self.failures = 0
        self.end = None

    def _size(self):
        info = self.path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise IntegrityError("invalid shared record file")
        return info.st_size

    def decode_item(self, line):
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("record"), dict):
            raise IntegrityError("invalid packed row")
        record = row["record"]
        if (not line.endswith(b"\n") or line != encode(row) + b"\n"
                or row.get("sha256") != digest(record) or record.get("run_id") != self.run_id
                or not isinstance(record.get("task_id"), str) or not record["task_id"]
                or ("value" in record) == ("error" in record)):
            raise IntegrityError("incomplete or invalid packed record")
        return record

    def rows(self):
        size = self._size()
        self.offsets.clear()
        self.end = None
        self.failures = 0
        offset = 0
        with self.path.open("rb") as stream:
            for line in stream:
                item = self.decode_item(line)
                if "error" in item:
                    self.failures += 1
                else:
                    key = item["task_id"]
                    if key in self.offsets:
                        raise IntegrityError("duplicate packed record")
                    self.offsets[key] = offset
                    yield line
                offset += len(line)
        if size != offset or self._size() != size:
            raise IntegrityError("record file changed during scan")
        self.end = size

    def initialize(self, before_write, *, allow_empty):
        if not self.path.exists():
            if not allow_empty:
                raise IntegrityError("missing record file")
            before_write(0)
            self.path.open("xb").close()
        for _ in self.rows():
            pass

    def load(self, task_id):
        if self.end is None:
            for _ in self.rows():
                pass
        if self._size() != self.end:
            raise IntegrityError("unexpected record file change")
        if task_id not in self.offsets:
            return None
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[task_id])
            item = self.decode_item(stream.readline())
        if item["task_id"] != task_id or "value" not in item:
            raise IntegrityError("packed item identity changed")
        return item

    def save(self, task_id, record, before_write):
        if self.end is None or self._size() != self.end:
            raise IntegrityError("record file changed; inspect before resume")
        data = encode({"record": record, "sha256": digest(record)}) + b"\n"
        before_write(len(data))
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "ab") as stream:
            if os.fstat(fd).st_size != self.end:
                raise IntegrityError("another writer modified the record file")
            stream.write(data)
            stream.flush()
            os.fsync(fd)
        if "error" in record:
            self.failures += 1
        else:
            self.offsets[task_id] = self.end
        self.end += len(data)

    save_failure = save

    def task_ids(self):
        for _ in self.rows():
            pass
        return self.offsets.keys()

    def failure_count(self):
        return self.failures
