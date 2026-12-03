"""Task geometry, kinematic trace evaluation, and non-interference observation helpers (0 CAD calls)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from folding_mechanism.paths import DATA_DIR
from spatial_folding_wing.dual_route.storage import identity, task_key
from spatial_folding_wing.task_topology import CAD_STARTS_ALLOWED, constructor, physical_review, refiner
from spatial_folding_wing.task_topology.driven_review import trace_driven
from spatial_folding_wing.task_topology.shared_geometry import (
    _distances,
    build_geometry,
    declare_port_paths,
)
from spatial_folding_wing.unit_moment.evaluation import angle_series

from .embodiment import compute_exact_3d_layer_assignment, compute_geometric_compactness_extended

assert CAD_STARTS_ALLOWED is False

STANDARD = (140, 320)
TRAIN_TASKS = ((130, 320), (145, 320), (140, 290), (135, 275), (125, 305), (145, 280))
VALIDATION_TASK = (135, 300)
TEST_TASKS = frozenset({(120, 320), (150, 320), (140, 260), (150, 260)})
SCHEMA = "planar-trajectory/1"
MAX_FRAMES = 16
_TASK_CACHE: dict[str, object] = {}
NUMERIC_GEOMETRY_REJECTIONS = {
    "SOLID_PLATE_OUTLINE_NUMERICALLY_UNRESOLVED",
    "SOLID_PLATE_INTERIOR_PORT_OUTSIDE_OUTLINE",
    "SOLID_PLATE_PORTS_MUST_TRACE_CONVEX_BOUNDARY",
    "UNKNOWN_COINCIDENT_DISTINCT_PORTS",
}


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def standard_task():
    path = DATA_DIR / "task_prototype_140_H320.json"
    task = read_json(path)["task"]
    assert (task["target_fold_angle_deg"], task["aircraft"]["H"]) == STANDARD
    assert not task.get("internal_keepout_boxes")
    return task


def task_at(angle, height, base=None):
    task = deepcopy(base if base is not None else standard_task())
    aircraft = task["aircraft"]
    aircraft["H"] = height
    lower = -155.0 + (320.0 - height) / 2.0
    aircraft["lower_normal_level"] = lower
    ratio = aircraft["r"]
    cosine = (1 - ratio**2) / (1 + ratio**2)
    sine = 2 * ratio / (1 + ratio**2)
    left, right = -aircraft["LG"], aircraft["LW"]
    vertices = [
        [x, 150.0 + (level + sine * x) / cosine]
        for x, level in ((left, lower), (right, lower), (right, lower + height), (left, lower + height))
    ]
    task["installation_center_zones"] = {body: deepcopy(vertices) for body in ("G", "W")}
    task["target_fold_angle_deg"] = angle
    task["task_id"] = f"fold-{angle:g}-height-{height:g}"
    return task


def role_atlas():
    rows = read_json(DATA_DIR / "topology_atlas.json")["accepted_roles"]
    roles = {r["role_graph_id"]: r for r in rows}
    assert len(roles) == 134
    return roles


def refine_seed(record, src_id, *, seed, max_evals, qualify=False):
    result, audit = refiner.refine_candidate(
        {**record, "lineage": {"origin": "SAME_BRANCH_REFINEMENT", "independent_root_id": src_id}},
        max_evals=max_evals,
        seed=seed,
        allow_tier2_wing_drive=False,
        qualify=qualify,
    )
    if audit["evaluations_run"] <= 0:
        raise RuntimeError("same-branch refinement performed zero evaluations")
    return result, audit


def initial_drive(record, constructor_diagnostic):
    graph = record["spec"]["graph"]
    guides = constructor_diagnostic["guide_poses"]
    last = guides[-1]["poses"]
    options = []
    for pair in graph["joint_pairs"]:
        if "G" in pair:
            body = next(b for b in pair if b != "G")
            pose = last[body]
            rotation = pose["rotation"] if isinstance(pose, dict) else pose[0]
            travel = math.degrees(math.atan2(rotation[1][0], rotation[0][0]))
            options.append((abs(travel), body, travel))
    _, body, travel = max(options)
    return ["G", body], travel


def canonical_record(record):
    spec = declare_port_paths(record["task"], record["spec"])
    return {**record, "spec": spec}


def observe(record, *, compactness=True):
    """Evaluate input-driven closed-chain motion at the dense resolution."""
    geom = build_geometry(record["task"], record["spec"])
    pair, delta = record["drive_pair"], record["delta_deg"]
    frames, certificate, failure = trace_driven(
        geom, pair, delta, step_deg=0.25, fold_step_deg=0.25
    )
    review = physical_review.review_frames(
        record, frames, certificate=certificate, trace_failure=failure
    )
    safe_frames = frames[: review["last_sampled_clear_pose_index"] + 1]
    transmission = review["transmission"]
    status = review["displayStatus"]
    reducible = review["structural_reduction"]["reducible"]
    contact = next(iter(review["first_interference_witnesses"]), None)
    qualified = status == "TWO_D_QUALIFIED" and reducible is False
    rejected = status == "DEGENERATE_REFERENCE" or contact is not None
    mechanics = {
        "F_max_N": transmission.get("peak_joint_reaction_N") if qualified else None,
        "kappa_max": transmission.get("velocity_condition_number_peak") if qualified else None,
        "T_max_Nm": transmission.get("kinematically_derived_unit_load_input_torque_Nm") if qualified else None,
        "D_lug_max_mm": None,
        "N_layer": None,
    }
    if qualified and compactness:
        mechanics["D_lug_max_mm"] = compute_geometric_compactness_extended(geom, safe_frames)["d_lug_max_mm"]
        layers = compute_exact_3d_layer_assignment(geom, safe_frames)
        mechanics["N_layer"] = layers["min_3d_layers"]
    return {
        "geom": geom,
        "frames": safe_frames,
        "label": {
            "status": status,
            "reducible": reducible,
            "qualified": True if qualified else False if rejected else None,
            "safe_angle_exact": qualified,
            "last_clear_angle_deg": review["maximum_checked_noninterfering_angle_deg"],
            "first_contact_witness": contact,
            **mechanics,
        },
    }


def keyframes(observation):
    frames, geom = observation["frames"], observation["geom"]
    if not frames:
        return []
    indices = np.linspace(0, len(frames) - 1, min(len(frames), MAX_FRAMES), dtype=int)
    result = []
    for i in indices:
        frame = frames[i]
        rotations = frame["poses"]
        values, _, _ = _distances(geom, rotations, i == 0)
        gaps = {}
        for pair, gap in zip(geom.pair_indices, values):
            if math.isfinite(gap):
                for ix in pair:
                    s = geom.shapes[ix]
                    key = s["owner"] if s["id"].startswith("line:") else s["id"]
                    gaps[key] = min(gaps.get(key, math.inf), float(gap))
        result.append(
            {
                "angle_deg": frame["angle_deg"],
                "input_angle_deg": frame["input_angle_deg"],
                "poses": {b: [R.tolist(), T.tolist()] for b, (R, T) in rotations.items()},
                "gaps_mm": gaps,
            }
        )
    return result


def geometry_payload(record):
    spec = record["spec"]
    return {
        "initial_joints": spec["joint_positions_mm"],
        "cut": spec["cut"],
        "delta_deg": record["delta_deg"],
        "drive_pair": record["drive_pair"],
        "physical_members": spec.get("physical_members", {}),
    }


def measured_row(parent, candidate, before, after, role, *, kind, evaluations=0, parent_task=None):
    task = candidate["task"]
    aircraft = task["aircraft"]
    before_geometry, after_geometry = geometry_payload(parent), geometry_payload(candidate)
    points = np.asarray(after_geometry["initial_joints"]) - np.asarray(before_geometry["initial_joints"])
    cut_update = [after_geometry["cut"][key] - before_geometry["cut"][key] for key in ("x0_mm", "s")]
    action = [*points.ravel().tolist(), *cut_update, candidate["delta_deg"] - parent["delta_deg"]]
    return {
        "schema": SCHEMA,
        "record_id": identity({"parent": parent["id"], "candidate": candidate["id"], "kind": kind, "task": task_key(task)}),
        "source_id": parent["id"],
        "task_fingerprint": task_key(task),
        "target_fold_angle_deg": task["target_fold_angle_deg"],
        **{key: aircraft[key] for key in ("H", "LG", "LW", "r")},
        **{key: role[key] for key in ("role_graph_id", "body_count", "joint_count", "deg_G", "deg_W")},
        "bodies": role["graph"]["body_ids"],
        "pairs": role["graph"]["joint_pairs"],
        "drive_pair": parent["drive_pair"],
        "drive_tier": "FIXED_WING_G",
        **before_geometry,
        "keyframes": keyframes(before),
        "last_clear_angle_deg": before["label"]["last_clear_angle_deg"],
        "first_contact_witness": before["label"]["first_contact_witness"],
        "terminal": after_geometry,
        "action_delta": action,
        "refinement_evaluations": evaluations,
        "outcome": after["label"],
        "parent_outcome": before["label"],
        "kind": kind,
        "parent_task": list(parent_task or (task["target_fold_angle_deg"], aircraft["H"])),
        "example_weight": 0.5 if kind == "prefix" else 1.0,
    }


def prefix_row(record, observation, role):
    label = observation["label"]
    original = record["task"]["target_fold_angle_deg"], record["task"]["aircraft"]["H"]
    if label["qualified"] is not False or not label["first_contact_witness"]:
        return None
    reached = math.floor(label["last_clear_angle_deg"])
    if reached <= 0 or (reached, original[1]) in TEST_TASKS | {VALIDATION_TASK}:
        return None
    candidate = {**record, "task": task_at(reached, original[1], record["task"])}
    checked = observe(candidate)
    if checked["label"]["qualified"] is True:
        return measured_row(candidate, candidate, checked, checked, role, kind="prefix", parent_task=original)
    return None


def draw_attempt(task, role, index, seed, refine_evals):
    fingerprint = task_key(task)
    cache = _TASK_CACHE.get(fingerprint)
    if cache is None:
        cache = _TASK_CACHE[fingerprint] = constructor.prepare_task_cache(task)
    address = [seed, int(fingerprint[:8], 16), int(role["role_graph_id"][:8], 16), index]
    strategy = (
        "uniform",
        "rotation_conditioned",
        "assembly_guided_fourbar" if role["body_count"] == 4 else "installation_guided",
    )[index % 3]
    src, diag = constructor.construct_layout(
        task,
        role,
        rng=np.random.default_rng(address),
        seed_address=address,
        proposal_strategy=strategy,
        task_cache=cache,
        initial_only=True,
    )
    if src is None:
        return [], str(diag["reason"])
    pair, travel = initial_drive(src, diag)
    try:
        parent = canonical_record({**src, "drive_pair": pair, "delta_deg": travel})
        before = observe(parent)
    except ValueError as exc:
        if str(exc) in NUMERIC_GEOMETRY_REJECTIONS:
            return [], str(exc)
        raise
    rows = [measured_row(parent, parent, before, before, role, kind="initial")]
    if refine_evals and (index % 4 == 2 or role["body_count"] == 4):
        try:
            repaired, audit = refine_seed(parent, src["id"], seed=seed, max_evals=refine_evals)
        except ValueError as exc:
            if str(exc) in NUMERIC_GEOMETRY_REJECTIONS:
                return rows, "refinement:" + str(exc)
            raise
        if repaired["spec"] != parent["spec"]:
            spec = repaired["spec"]
            drive = repaired.get("drive_pair")
            if repaired["feasible"] and drive == pair:
                repaired_travel = repaired["delta_deg"]
            else:
                frames, _, _ = refiner._trace(task, spec, 0.25, 5.0)
                series = angle_series(frames, pair) if frames else ()
                repaired_travel = math.degrees(float(series[-1] - series[0])) if len(series) > 1 else travel
            candidate = canonical_record({**repaired, "drive_pair": pair, "delta_deg": repaired_travel})
            after = observe(candidate)
            rows.append(
                measured_row(
                    parent,
                    candidate,
                    before,
                    after,
                    role,
                    kind="refinement",
                    evaluations=audit["evaluations_run"],
                )
            )
    if index % 3 == 0:
        prefix = prefix_row(parent, before, role)
        if prefix is not None:
            rows.append(prefix)
    return rows, "closed"
