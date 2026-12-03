"""Shared task, finite-solid distance, installation and opening checks."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from spatial_folding_wing.collision import envelope2d as distance
from spatial_folding_wing.dual_route import family as inherited
from spatial_folding_wing.dual_route.storage import evidence, identity

ROOT = inherited.ROOT


def number(value):
    return float(Fraction(str(value)))


def rotation(degrees):
    angle = math.radians(degrees)
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def transform(points, pose):
    matrix, translation = pose
    return np.asarray(points, dtype=float) @ matrix.T + translation


def task_key(task):
    return identity({k: v for k, v in task.items() if k not in {"task_id", "search_seed_transform"}})


def validate_task(task):
    if task["schema"] != "folding-wing-multifamily-task/v3":
        raise ValueError("Unsupported task schema")
    identity(task)
    for key in ("target_angle_deg", "ordinary_clearance_mm", "seam_opening_mm"):
        if isinstance(task[key], bool) or not 0 < task[key]:
            raise ValueError(f"Positive {key} required")
    if not 0 < task["sampling"]["step_deg"] <= task["target_angle_deg"]:
        raise ValueError("Invalid angular step")
    if not 0 < task["sampling"]["tolerance_mm"] < min(task["ordinary_clearance_mm"], task["seam_opening_mm"]):
        raise ValueError("Invalid geometric tolerance")
    if task["collision_policy"]["rod_rod"] not in {"PROJECTION_OVERLAP_ALLOWED", "NONINCIDENT_ONLY"}:
        raise ValueError("Declare rod/rod projection policy")
    if task["installation_boundary_mode"] != "OPEN":
        raise ValueError("Current installation-center contract requires OPEN boundaries")
    for key in ("closure_tolerance_mm", "singularity_floor"):
        if isinstance(task["sampling"][key], bool) or task["sampling"][key] <= 0:
            raise ValueError(f"Positive {key} required")
    if set(task["installation_center_zones"]) != {"G", "W"}:
        raise ValueError("Ground/wing mounting-center zones required")
    for polygon in task["installation_center_zones"].values():
        normal, error = distance._normalise_objects([distance.PolygonObstacle("zone", polygon)])
        if error:
            raise ValueError(error)
    for value in task["fourbar_section"].values():
        if isinstance(value, bool) or value <= 0:
            raise ValueError("Positive fourbar section sizes required")


def pose_angles(task):
    target, step = task["target_angle_deg"], task["sampling"]["step_deg"]
    angles = {0., float(target)}
    angles.update(round(i * step, 10) for i in range(1, math.ceil(target / step)) if i * step < target)
    angles.update(float(x) for x in task["sampling"]["startup_angles_deg"] if 0 < x < target)
    return sorted(angles)


class Environment:
    """Reuse the declared cavity and finite skin builder; no alternate wing geometry."""
    def __init__(self, task):
        validate_task(task)
        self.task = task
        old_task = {"schema": "folding-wing-compatible-layout-task/v1", "task_id": task["task_id"],
            "family": inherited.FAMILY, "aircraft": task["aircraft"],
            "target_angle_deg": task["target_angle_deg"],
            "ordinary_clearance_mm": task["ordinary_clearance_mm"],
            "seam_opening_mm": task["seam_opening_mm"], "max_candidate_validations": 1}
        self.context = inherited.Context(old_task)
        self.provenance = {**self.context.provenance,
            **evidence(list(Path(__file__).parent.glob("*.py")) +
                [Path(distance.__file__), ROOT / "src/spatial_folding_wing/planar/fourbar.py"], ROOT)}

    def geometry(self, cut, parameters=None):
        parameters = list(parameters or [0, 0, cut["x0_mm"], .583])
        spec = self.context.spec(parameters, "common_geometry")
        spec["cut"] = dict(cut)
        spec["cut_x0_delta_mm"] = cut["x0_mm"]
        return self.context.legacy.study.rebuild(spec, self.context.reference, self.context.config), spec


def solid(obj, pose):
    points = transform([[number(v) for v in p] for p in obj["points"]], pose)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite geometry")
    if obj["shape"] == "CAPSULE":
        radius = number(obj["radius"])
        if radius <= 0 or len(points) != 2:
            raise ValueError("Positive finite capsule required")
        # Existing primitive distance formulas handle a zero-length segment
        # exactly as a disk. The public polyline validator excludes it, hence
        # the deliberate use of its lower-level solid type here.
        return distance._PolylineSolid(obj["id"], tuple(map(tuple, points)), radius)
    if obj["shape"] != "POLYGON":
        raise ValueError("Unsupported material primitive")
    return distance._PolygonSolid(obj["id"], tuple(map(tuple, points)))


PERMISSIONS = distance.ContactPermissionMatrix()


def gap(first, second):
    return distance._pair_clearance(first, second, PERMISSIONS).minimum_gap


def check(task, candidate, frames, skins, mounts, owner_joints):
    """One common sampled checker; filled capsules conservatively include bores."""
    tolerance = task["sampling"]["tolerance_mm"]
    clearance, opening = task["ordinary_clearance_mm"], task["seam_opening_mm"]
    members = candidate["members"]
    if not frames:
        return {"status": "UNKNOWN", "reason": "NO_MOTION_FRAMES"}
    initial = frames[0]
    for mount in mounts:
        zone = tuple(map(tuple, task["installation_center_zones"][mount["owner"]]))
        point = tuple(mount["point"])
        boundary_gap = min(math.dist(point, distance._nearest_point_on_segment(point, edge))
                           for edge in distance._polygon_segments(zone))
        if not distance._point_in_polygon(point, zone) or boundary_gap <= tolerance:
            return {"status": "SAMPLED_TASK_REJECTED", "reason": "MOUNT_CENTER_OUTSIDE_ZONE", "mount": mount}
    all_skin_points = np.array([[number(v) for v in p] for skin in skins for p in skin["points"]])
    hull = ConvexHull(all_skin_points)
    for member in members:
        points = transform([[number(v) for v in p] for p in member["points"]], initial["poses"][member["owner"]])
        margin = points @ hull.equations[:, :2].T + hull.equations[:, 2] + number(member["radius"])
        if float(margin.max()) > tolerance:
            return {"status": "SAMPLED_TASK_REJECTED", "reason": "INITIAL_FINITE_ENVELOPE_OUTSIDE_CAVITY", "object": member["id"]}
    mating = {frozenset(("skin:G:0", "skin:W:0")), frozenset(("skin:G:2", "skin:W:2"))}
    rows, minimum, seam_rows = [], float("inf"), {tuple(sorted(pair)): [] for pair in mating}
    max_residual, min_singularity = 0., 1.
    # Check deployed/target poses first for inexpensive rejection; opening
    # histories are evaluated in angle order after all poses pass.
    ordered = [frames[0], frames[-1], *frames[1:-1]] if len(frames) > 1 else frames
    for frame in ordered:
        angle = frame["angle_deg"]
        max_residual = max(max_residual, frame["closure_residual_mm"])
        min_singularity = min(min_singularity, frame["singularity_measure"])
        if frame["closure_residual_mm"] > task["sampling"]["closure_tolerance_mm"]:
            return {"status": "UNKNOWN", "reason": "CLOSURE_RESIDUAL", "angle_deg": angle}
        if frame["singularity_measure"] < task["sampling"]["singularity_floor"]:
            return {"status": "UNKNOWN", "reason": "NEAR_SINGULAR", "angle_deg": angle}
        material = {o["id"]: solid(o, frame["poses"][o["owner"]]) for o in members + skins}
        pairs = [(m["id"], s["id"], clearance, "ROD_SKIN") for m, s in product(members, skins)]
        fixed, moving = [s for s in skins if s["owner"] == "G"], [s for s in skins if s["owner"] == "W"]
        pairs += [(a["id"], b["id"], 0., "MATING" if frozenset((a["id"], b["id"])) in mating else "SKIN_SKIN") for a, b in product(fixed, moving)]
        if task["collision_policy"]["rod_rod"] == "NONINCIDENT_ONLY":
            pairs += [(a["id"], b["id"], clearance, "NONINCIDENT_RODS")
                for i, a in enumerate(members) for b in members[i + 1:]
                if a["owner"] != b["owner"] and not (set(owner_joints[a["owner"]]) & set(owner_joints[b["owner"]]))]
        for first, second, required, kind in pairs:
            value = gap(material[first], material[second])
            row = {"angle_deg": angle, "pair": [first, second], "kind": kind,
                   "gap_mm": value, "required_mm": required}
            rows.append(row)
            if kind in {"ROD_SKIN", "NONINCIDENT_RODS"}:
                minimum = min(minimum, value)
                if value < required - tolerance:
                    return {"status": "SAMPLED_TASK_REJECTED", "reason": "FINITE_ENVELOPE_CLEARANCE", "witness": row, "pair_records": rows}
                if abs(value - required) <= tolerance:
                    return {"status": "UNKNOWN", "reason": "CLEARANCE_WITHIN_NUMERICAL_TOLERANCE", "witness": row, "pair_records": rows}
            elif kind == "MATING":
                key = tuple(sorted((first, second)))
                seam_rows[key].append((angle, value))
                if angle == 0 and value > tolerance:
                    return {"status": "SAMPLED_TASK_REJECTED", "reason": "INITIAL_SEAM_NOT_CLOSED", "witness": row, "pair_records": rows}
                if angle > 0 and value <= tolerance:
                    return {"status": "SAMPLED_TASK_REJECTED", "reason": "SEAM_NOT_STRICTLY_SEPARATED", "witness": row, "pair_records": rows}
            elif value <= tolerance:
                return {"status": "SAMPLED_TASK_REJECTED", "reason": "UNPERMITTED_SKIN_CONTACT", "witness": row, "pair_records": rows}
    opening_records = []
    for key, values in seam_rows.items():
        values.sort()
        reached = next((i for i, (angle, value) in enumerate(values) if angle > 0 and value >= opening + tolerance), None)
        if reached is None or min(v for _, v in values[reached:]) < opening - tolerance:
            return {"status": "SAMPLED_TASK_REJECTED", "reason": "OPENING_THRESHOLD_NOT_REACHED_OR_RELOST", "seam": list(key), "pair_records": rows}
        opening_records.append({"pair": list(key), "sampled_first_opening_angle_deg": values[reached][0],
                                "sampled_minimum_after_opening_mm": min(v for _, v in values[reached:])})
    return {"status": "ACCEPTED_SAMPLED_TASK", "pose_count": len(frames),
        "minimum_sampled_ordinary_gap_mm": minimum, "max_closure_residual_mm": max_residual,
        "minimum_sampled_singularity_measure": min_singularity,
        "opening": opening_records, "pair_records": rows,
        "scope": "Common finite 2D envelope sampling; holes conservatively filled; rod projection policy is task-declared; not continuous or CAD verification"}
