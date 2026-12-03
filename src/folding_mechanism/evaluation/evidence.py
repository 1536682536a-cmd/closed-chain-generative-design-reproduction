"""Read the row-level evidence distributed with the private reproduction package."""
import gzip
import hashlib
import json
from collections import defaultdict

from folding_mechanism.paths import CHECKPOINTS_DIR, DATA_DIR


def records(group):
    path = DATA_DIR / "evidence" / (group + ".jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets():
    archives = json.loads((DATA_DIR/"evidence"/"manifest.json").read_text(encoding="utf-8"))
    weights = json.loads((CHECKPOINTS_DIR/"manifest.json").read_text(encoding="utf-8"))
    expected = {**archives, **{name: info["sha256"] for name, info in weights.items()}}
    for name, sha in expected.items():
        destination, relative = name.split("/", 1)
        root = CHECKPOINTS_DIR if destination == "checkpoints" else DATA_DIR
        path = root / relative
        if digest(path) != sha:
            raise ValueError(f"bundled file digest mismatch: {name}")
    return {"protected_files": len(expected)}


def online_rows():
    primary = ("main_online", "neural_initialization", "blind_online")
    yield from (item["run"] for group in primary for item in records(group))


def main_rows():
    groups = defaultdict(list)
    for group in ("main_online", "neural_initialization", "historical_physics"):
        for item in records(group):
            row = item["run"]
            groups[row["arm"]].append(row)
    return {arm: sorted(rows, key=run_key) for arm, rows in groups.items()}


def run_key(row):
    return (*row["task"], row["seed"])


def blind_rows():
    tracks = {1: defaultdict(list), 2: defaultdict(list)}
    counts = {1: 0, 2: 0}
    for item in records("blind_online"):
        row = item["run"]
        tracks[row["track"]][row["arm"]].append(row)
        counts[row["track"]] += 1
    if counts != {1: 24, 2: 36}:
        raise ValueError(f"incomplete blind runs: {counts}")
    main = main_rows()
    for arm in ("neural_init_physics", "always_flow"):
        tracks[1][arm] = main[arm]
    return {track: {arm: sorted(rows, key=run_key) for arm, rows in arms.items()}
            for track, arms in tracks.items()}
