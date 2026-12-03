"""Append-only, versioned JSON records for a small research library."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def canonical(value):
    """Numeric identity is independent of JSON int/float spelling, never approximate."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("Finite numbers required")
        return {"$rational": str(Fraction(str(value)))}
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    raise TypeError(type(value).__name__)


def identity(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def task_key(task):
    return identity({k: v for k, v in task.items()
                     if k not in {"task_id", "max_candidate_validations"}})


def source_locator(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Evidence must remain within the research workspace")
    return path.relative_to(root).as_posix()


def evidence(paths, root):
    return {source_locator(p, root): digest(p) for p in sorted(set(map(Path, paths)))}


def evidence_current(hashes, root):
    for name, expected in hashes.items():
        path = (Path(root) / name).resolve()
        if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
            return False
        if digest(path) != expected:
            return False
    return bool(hashes)


class Library:
    """One local disposable library; no shared workspace database is edited."""
    kinds = {"topologies", "instances", "cases"}

    def __init__(self, path):
        self.path = Path(path).resolve()
        if read(self.path / "library.json")["schema"] != "folding-dual-route-library/v1":
            raise ValueError("Unsupported library")

    @classmethod
    def create(cls, path):
        path = Path(path).resolve()
        path.mkdir(parents=True, exist_ok=False)
        write_new(path / "library.json", {
            "schema": "folding-dual-route-library/v1", "storage": "APPEND_ONLY_JSON",
            "scope": "Tiered topology, mechanism instance and task-specific evidence"})
        for kind in cls.kinds | {"runs"}:
            (path / kind).mkdir()
        return cls(path)

    def put(self, kind, record_identity, payload):
        if kind not in self.kinds:
            raise ValueError(kind)
        key = identity(record_identity)
        path = self.path / kind / f"{key}.json"
        if path.exists():
            existing = self.get(kind, key)
            if canonical(existing["identity"]) != canonical(record_identity):
                raise ValueError("Identity collision")
            return key, False
        record = {"schema": f"folding-dual-route-{kind}/v1", "id": key,
                  "identity": record_identity, **payload}
        record["record_sha256"] = identity(record)
        write_new(path, record)
        return key, True

    def get(self, kind, key):
        if kind not in self.kinds or not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("Invalid record address")
        record = read(self.path / kind / f"{key}.json")
        seal = record.pop("record_sha256")
        if identity(record) != seal or identity(record["identity"]) != key:
            raise ValueError("Corrupt library record")
        record["record_sha256"] = seal
        return record

    def records(self, kind):
        return [self.get(kind, path.stem) for path in sorted((self.path / kind).glob("*.json"))]

    def snapshot(self):
        rows = {kind: [row["record_sha256"] for row in self.records(kind)]
                for kind in sorted(self.kinds)}
        return {"id": identity(rows), "counts": {k: len(v) for k, v in rows.items()}}

    def new_run(self, run_id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
            raise ValueError("Invalid run id")
        path = self.path / "runs" / run_id
        path.mkdir(exist_ok=False)
        return path
