"""Round-robin family budgets and shared sampled evidence without first-hit bias."""
from __future__ import annotations

import copy
from pathlib import Path
import time

import numpy as np

from spatial_folding_wing.dual_route.storage import (evidence, evidence_current, identity,
    read, write_new)
from .adapters import FOURBAR_SOURCE, registry, topology_code
from .model import Environment, ROOT, check, task_key, validate_task

ACCEPTED = "ACCEPTED_SAMPLED_TASK"


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def cases(library, task):
    return [c for c in library.records("cases") if c.get("task_key") == task_key(task)
            and c.get("checker") == "COMMON_FINITE_SAMPLED_V3"
            and evidence_current(c["evidence_sha256"], ROOT)]


def selected(library, task, policy):
    groups = {}
    for case in sorted(cases(library, task), key=lambda c: (c["family"], c.get("instance_id") or "", c["id"])):
        if case["status"] != ACCEPTED or case["family"] not in policy["families"]:
            continue
        bucket = groups.setdefault(case["topology_id"], {})
        bucket.setdefault(case["instance_id"], {"family": case["family"], "topology_id": case["topology_id"],
                                               "instance_id": case["instance_id"], "case_id": case["id"]})
    return [item for bucket in groups.values() for item in list(bucket.values())[:policy["representatives_per_topology"]]]


def evaluate(library, environment, adapter, spec, folder, index, channel):
    started = time.perf_counter()
    topology = library.put("topologies", {"canonical_code": topology_code(adapter.bodies, adapter.pairs)},
        {"body_ids": adapter.bodies, "joint_pairs": adapter.pairs,
         "family": adapter.family, "level": "COMMON_SAMPLED_ADAPTER_AVAILABLE"})[0]
    built = None
    try:
        for key in ("x0_mm", "s"):
            low, high = environment.task["cut_bounds"][key]
            if not low <= spec["cut"][key] <= high:
                raise ValueError("CUT_OUTSIDE_TASK_DOMAIN")
        built = adapter.build(environment, spec)
        record = check(environment.task, built, built["frames"], built["skins"], built["mounts"], adapter.owner_joints)
    except ValueError as error:
        record = {"status": "UNKNOWN", "reason": str(error)}
    instance = None
    if built is not None:
        instance = library.put("instances", {"family": adapter.family, "topology_id": topology,
            "geometry": jsonable(built["intrinsic"])}, {"family": adapter.family,
            "topology_id": topology, "level": "FINITE_GEOMETRY_AND_MOTION_AVAILABLE",
            "members": jsonable(built["members"]), "units": {"length": "mm", "angle": "degree"}})[0]
    raw_path = folder / f"candidate_{index:04d}.json"
    raw = {"task": environment.task, "spec": spec, "family": adapter.family,
           "channel": channel, "result": record,
           "built": jsonable(built), "owner_joints": adapter.owner_joints,
           "elapsed_seconds": time.perf_counter() - started}
    write_new(raw_path, raw)
    provenance = {**environment.provenance, **evidence([FOURBAR_SOURCE, raw_path], ROOT)}
    key, fresh = library.put("cases", {"task_key": task_key(environment.task),
        "spec_key": identity(spec), "evidence": provenance}, {
        "task_key": task_key(environment.task), "task": environment.task, "spec": spec,
        "spec_key": identity(spec), "family": adapter.family, "topology_id": topology,
        "instance_id": instance, "status": record["status"], "reason": record.get("reason"),
        "checker": "COMMON_FINITE_SAMPLED_V3", "evidence_sha256": provenance,
        "metrics": {k: v for k, v in record.items() if k not in {"pair_records", "witness"}}})
    return {"case_id": key, "instance_id": instance, "topology_id": topology,
            "family": adapter.family, "status": record["status"], "reason": record.get("reason"),
            "spec_key": identity(spec), "channel": channel, "new_case": fresh,
            "elapsed_seconds": time.perf_counter() - started}


def run(library, task, policy, run_id, mode="task", resume=None):
    validate_task(task)
    adapters = registry()
    if mode not in {"task", "discovery"} or not policy["families"] or not set(policy["families"]) <= set(adapters):
        raise ValueError("Explicit supported families and mode required")
    if len(policy["families"]) != len(set(policy["families"])):
        raise ValueError("Duplicate family budgets are not allowed")
    identity(policy)
    for field in ("wanted_topologies", "wanted_instances", "representatives_per_topology", "retrieval_per_family"):
        if type(policy[field]) is not int or policy[field] < 1:
            raise ValueError(f"Positive integer {field} required")
    if not policy["stages"]:
        raise ValueError("At least one stage required")
    for stage in policy["stages"]:
        if (type(stage["validations_per_family"]) is not int or stage["validations_per_family"] < 1
                or isinstance(stage["seconds_per_family"], bool) or stage["seconds_per_family"] <= 0):
            raise ValueError("Finite positive per-family stage budget required")
    folder = library.new_run(run_id)
    environment, started = Environment(task), time.perf_counter()
    environment.provenance.update(evidence([FOURBAR_SOURCE], ROOT))
    if resume:
        old = read(resume)
        if old["task_key"] != task_key(task) or old["model_key"] != identity(environment.provenance):
            raise ValueError("Resume task/model identity mismatch")
    write_new(folder / "frozen.json", {"task": task, "policy": policy, "mode": mode,
        "library_before": library.snapshot(), "input_code_sha256": environment.provenance,
        "resume": str(resume) if resume else None})
    attempts, seen, progress = [], set(), []

    def enough():
        rows = selected(library, task, policy)
        return len(rows) >= policy["wanted_instances"] and len({r["topology_id"] for r in rows}) >= policy["wanted_topologies"]

    def family_filled(name):
        return sum(r["family"] == name for r in selected(library, task, policy)) >= policy["representatives_per_topology"]

    def current(spec):
        return next((c for c in cases(library, task) if c["spec_key"] == identity(spec)
                     and c["status"] in {ACCEPTED, "SAMPLED_TASK_REJECTED"}), None)

    def execute(name, spec, channel):
        key = identity(spec)
        if key in seen or current(spec) is not None:
            return False
        seen.add(key)
        attempts.append(evaluate(library, environment, adapters[name], spec, folder, len(attempts), channel))
        return True

    def finish(reason):
        assert evidence_current(environment.provenance, ROOT)
        rows = selected(library, task, policy)
        checkpoint = {"task_key": task_key(task), "model_key": identity(environment.provenance),
            "resumable": True, "seen_spec_keys": sorted(seen), "selected": rows,
            "note": "Known conclusive checks are reused; deterministic proposal generation can be replayed; UNKNOWN remains pending."}
        write_new(folder / "checkpoint.json", checkpoint)
        result = {"task": task, "mode": mode, "state": "FEASIBLE_CANDIDATES_AVAILABLE" if rows else "SEARCH_INCOMPLETE",
            "stop_reason": reason, "selected": rows, "found_instances": len(rows),
            "found_topologies": len({r["topology_id"] for r in rows}), "diversity_target_met": enough(),
            "candidate_validations": len(attempts), "attempts": attempts, "stages": progress,
            "validation_counts": {name: {channel: sum(a["family"] == name and a["channel"] == channel for a in attempts)
                for channel in ("retrieval", "targeted", "discovery")} for name in policy["families"]},
            "elapsed_seconds": time.perf_counter() - started,
            "input_code_sha256": environment.provenance, "checkpoint": checkpoint,
            "scope": "Same finite-sampling checker and physical task for all adapters; not continuous/CAD validation or complete mechanism search"}
        write_new(folder / "result.json", result)
        return result

    try:
        if mode == "task" and enough():
            return finish("CACHED_DIVERSE_CANDIDATES_AVAILABLE")
        if mode == "task":
            for name in policy["families"]:
                if family_filled(name):
                    continue
                pool = [c for c in library.records("cases") if c.get("family") == name
                        and c.get("checker") == "COMMON_FINITE_SAMPLED_V3" and c["status"] == ACCEPTED
                        and evidence_current(c["evidence_sha256"], ROOT)]
                pool.sort(key=lambda c: (abs(c["task"]["target_angle_deg"] - task["target_angle_deg"])
                    + abs(c["task"]["ordinary_clearance_mm"] - task["ordinary_clearance_mm"]), c["spec_key"]))
                count = 0
                for case in pool:
                    if count >= policy["retrieval_per_family"] or family_filled(name):
                        break
                    if execute(name, copy.deepcopy(case["spec"]), "retrieval"):
                        count += 1
                if enough():
                    return finish("DIVERSE_CANDIDATES_AVAILABLE")
        streams = {name: iter(adapters[name].proposals(environment, policy["cuts"])) for name in policy["families"]}
        exhausted = set()
        for stage_index, budget in enumerate(policy["stages"]):
            counts = {name: 0 for name in streams}
            seconds = {name: 0. for name in streams}
            while True:
                advanced = False
                for name, stream in streams.items():
                    if name in exhausted or (mode == "task" and family_filled(name)):
                        continue
                    if counts[name] >= budget["validations_per_family"] or seconds[name] >= budget["seconds_per_family"]:
                        continue
                    tick = time.perf_counter()
                    try:
                        spec = next(stream)
                    except StopIteration:
                        exhausted.add(name)
                    else:
                        advanced = True
                        if execute(name, spec, "targeted" if mode == "task" else "discovery"):
                            counts[name] += 1
                    seconds[name] += time.perf_counter() - tick
                    if mode == "task" and enough():
                        progress.append({"stage": stage_index, "validations": counts, "seconds": seconds})
                        return finish("DIVERSE_CANDIDATES_AVAILABLE")
                if not advanced:
                    break
            progress.append({"stage": stage_index, "validations": counts, "seconds": seconds})
            write_new(folder / f"stage_{stage_index:02d}.json", progress[-1])
            if all(name in exhausted or (mode == "task" and family_filled(name)) for name in streams):
                return finish("DECLARED_STREAMS_EXHAUSTED_OR_REPRESENTATIVES_FILLED")
        return finish("ROUND_BUDGET_EXHAUSTED")
    except Exception as error:
        write_new(folder / "failure.json", {"type": type(error).__name__, "message": str(error),
            "attempts": attempts, "stages": progress, "task_feasibility": "UNKNOWN"})
        raise
