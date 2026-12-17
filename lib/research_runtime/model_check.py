"""Read a fixed Hugging Face weight index without loading the model or using the network."""
import json
import os
import re
import sys
from pathlib import Path
import stat


def check_index(index):
    index = Path(index)
    if not index.is_file() or index.stat().st_size > 64 << 20:
        raise ValueError("missing or oversized model index")
    data = json.loads(index.read_bytes())
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ValueError("expected a nonempty weight_map")
    names = set()
    for name in weights.values():
        if (not isinstance(name, str) or Path(name).name != name
                or not name.endswith((".safetensors", ".bin"))):
            raise ValueError("invalid weight shard name")
        names.add(name)
    missing = []
    size = 0
    for name in sorted(names):
        try:
            path = index.parent / name
            if not path.is_file():
                raise ValueError("missing shard")
            with path.open("rb", buffering=0) as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode) or not stream.read(1):
                    raise ValueError("empty shard")
                size += os.fstat(stream.fileno()).st_size
        except (OSError, ValueError):
            missing.append(name)
    return dict(total=len(names), readable=len(names) - len(missing), missing=missing, weight_bytes=size)


def require_index(index, memory=""):
    report = check_index(index)
    print(json.dumps(report))
    if report["missing"]:
        raise SystemExit(1)
    match = re.fullmatch(r"(\d+)([KMGT]?)B?", memory.upper())
    if match:
        limit = int(match[1]) * 1024 ** ("KMGT".index(match[2] or "M") + 1)
        if 0 < limit < report["weight_bytes"]:
            print(f"警告: 要求メインメモリ {memory} が重み {report['weight_bytes']} bytes より小さいため、"
                  "読み込み時のメモリ使用量を確認してください。", file=sys.stderr)
