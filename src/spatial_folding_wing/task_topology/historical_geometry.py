"""Extended legacy-compatible geometry & keep-out obstacle checks (0 CAD).

Preserves exact ``ideal_planar_v38.model`` semantics for positive-angle tasks
without keep-out boxes, while adding symmetric support for:
1. Downward negative-angle folding tasks (``target_fold_angle_deg < 0``);
2. Internal rectangular keep-out zones inside the wing cavity
   (``task["internal_keepout_boxes"]``).
"""

from __future__ import annotations

import math
from itertools import product
from typing import Any

import numpy as np

from spatial_folding_wing.dual_route_v3.model import transform
from spatial_folding_wing.ideal_planar_v38.model import (
    ACCEPTED,
    PROFILE,
    REJECTED,
    check as v38_check,
    geometric_opening_status,
    initial_geometry,
    noncontact_status,
    ray_ray_gap,
    segment_gap,
    segment_ray_gap,
    static_screen as v38_static_screen,
    validate,
)


def pose_angles_kernel(task: dict[str, Any], *, step_deg: float | None = None) -> list[float]:
    """Generate signed 0 -> target_fold_angle_deg sequence including startup angles."""
    target = float(task["target_fold_angle_deg"])
    step = float(step_deg if step_deg is not None else task["sampling"]["step_deg"])
    sgn = 1.0 if target >= 0.0 else -1.0
    mag = abs(target)
    angles = {0.0, target}
    n_steps = math.ceil(mag / step)
    for i in range(1, n_steps):
        if i * step < mag:
            angles.add(round(sgn * i * step, 10))
    for x in task["sampling"].get("startup_angles_deg", ()):
        if 0.0 < float(x) < mag:
            angles.add(sgn * float(x))
    return sorted(angles, reverse=(target < 0.0))


def _box_edges(box: dict[str, float]) -> list[np.ndarray]:
    x0, x1 = float(box["xmin"]), float(box["xmax"])
    y0, y1 = float(box["ymin"]), float(box["ymax"])
    c0, c1, c2, c3 = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
    return [np.array([c0, c1]), np.array([c1, c2]), np.array([c2, c3]), np.array([c3, c0])]


def _point_in_or_on_box(pt: np.ndarray, box: dict[str, float], tol: float) -> bool:
    return (
        float(box["xmin"]) - tol <= float(pt[0]) <= float(box["xmax"]) + tol
        and float(box["ymin"]) - tol <= float(pt[1]) <= float(box["ymax"]) + tol
    )


def segment_box_gap(seg: np.ndarray, box: dict[str, float]) -> float:
    """Exact minimum Euclidean distance from segment to axis-aligned keep-out rectangle (0 if inside/crossing)."""
    p, q = np.asarray(seg[0], dtype=float), np.asarray(seg[1], dtype=float)
    if _point_in_or_on_box(p, box, 0.0) or _point_in_or_on_box(q, box, 0.0):
        return 0.0
    return min(segment_gap(seg, edge) for edge in _box_edges(box))


def static_screen_kernel(task: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Run legacy static_screen plus initial-pose keep-out obstacle checks if declared."""
    res = v38_static_screen(task, spec)
    if not res["allowed"]:
        return res
    boxes = task.get("internal_keepout_boxes") or []
    if not boxes:
        return res
    tol = float(task["sampling"]["tolerance_mm"])
    _, built = initial_geometry(task, spec)
    for box in boxes:
        for j_name, pt in built["initial_joints"].items():
            if _point_in_or_on_box(pt, box, tol):
                return {"allowed": False, "reason": "INITIAL_JOINT_IN_KEEPOUT_BOX", "joint": j_name, "box": box.get("id")}
        for m in built["members"]:
            d = segment_box_gap(np.asarray(m["points"], dtype=float), box)
            if noncontact_status(d, tol) == "REJECTED":
                return {"allowed": False, "reason": "INITIAL_ROD_IN_KEEPOUT_BOX", "member": m["id"], "box": box.get("id")}
    return res


def check_task_geometry_kernel(task: dict[str, Any], spec: dict[str, Any], built: dict[str, Any]) -> dict[str, Any]:
    """Verify full legacy non-contact + signed seam opening + optional keep-out boxes."""
    boxes = task.get("internal_keepout_boxes") or []
    target = float(task["target_fold_angle_deg"])
    if target > 0.0 and not boxes:
        return v38_check(task, spec, built)

    validate(task, spec, built)
    static = static_screen_kernel(task, spec)
    if not static["allowed"]:
        return {"status": REJECTED, "model_profile": PROFILE, **{k: v for k, v in static.items() if k != "allowed"}}

    tol = float(task["sampling"]["tolerance_mm"])
    bad: list[dict[str, Any]] = []
    count = 0
    near = False
    minimum = float("inf")
    opening: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    counts: dict[str, int] = {}

    def record(frame: dict[str, Any], pair: list[str], value: float, kind: str) -> None:
        nonlocal count, minimum, near
        minimum = min(minimum, value)
        decision = noncontact_status(value, tol)
        if decision == "UNKNOWN":
            near = True
        elif decision == "REJECTED":
            count += 1
            counts[kind] = counts.get(kind, 0) + 1
            if len(bad) < 100:
                bad.append({"angle_deg": frame["angle_deg"], "pair": pair, "gap_mm": float(value), "kind": kind})

    for f in built["frames"]:
        P = f["poses"]
        lines = {m["id"]: transform(m["points"], P[m["owner"]]) for m in built["members"] + built["skins"]}
        rays = {r["id"]: (P[r["owner"]][0] @ r["origin"] + P[r["owner"]][1], P[r["owner"]][0] @ r["direction"]) for r in built["rays"]}
        for m, s in product(built["members"], built["skins"]):
            record(f, [m["id"], s["id"]], segment_gap(lines[m["id"]], lines[s["id"]]), "LINE_CONTOUR")
        for m, r in product(built["members"], built["rays"]):
            record(f, [m["id"], r["id"]], segment_ray_gap(lines[m["id"]], *rays[r["id"]]), "LINE_INFINITE_CONTOUR")
        for g, w in product([s for s in built["skins"] if s["owner"] == "G"], [s for s in built["skins"] if s["owner"] == "W"]):
            d = segment_gap(lines[g["id"]], lines[w["id"]])
            level = int(g["id"][-1])
            matching = g["id"][-1] == w["id"][-1]
            if matching:
                # Use abs(angle_deg) so negative downward folds map cleanly to positive opening check
                opening[level].append((abs(float(f["angle_deg"])), d))
            if matching and f["angle_deg"] == 0:
                if d > tol:
                    record(f, [g["id"], w["id"]], -d, "INITIAL_SEAM_NOT_CLOSED")
            else:
                record(f, [g["id"], w["id"]], d, "CONTOUR_CONTOUR")
        for s, r in product(built["skins"], built["rays"]):
            if s["owner"] != r["owner"]:
                record(f, [s["id"], r["id"]], segment_ray_gap(lines[s["id"]], *rays[r["id"]]), "CONTOUR_INFINITE_CONTOUR")
        for g, w in product([r for r in built["rays"] if r["owner"] == "G"], [r for r in built["rays"] if r["owner"] == "W"]):
            record(f, [g["id"], w["id"]], ray_ray_gap(*rays[g["id"]], *rays[w["id"]]), "INFINITE_CONTOUR_INFINITE_CONTOUR")
        for box in boxes:
            bid = str(box.get("id", "keepout"))
            for m in built["members"]:
                record(f, [m["id"], f"keepout:{bid}"], segment_box_gap(np.asarray(lines[m["id"]]), box), "LINE_KEEPOUT_OBSTACLE")

    opening_audits = {level: geometric_opening_status(values, tol) for level, values in opening.items()}
    for audit in opening_audits.values():
        if audit["status"] == "REJECTED":
            count += 1
            counts["GEOMETRIC_SEAM_OPENING"] = counts.get("GEOMETRIC_SEAM_OPENING", 0) + 1
        elif audit["status"] == "UNKNOWN":
            near = True
    status = REJECTED if count else ("UNKNOWN" if near else ACCEPTED)
    return {
        "status": status,
        "reason": "NONCONTACT_GEOMETRY_VIOLATIONS" if count else ("NUMERICAL_NONCONTACT_UNRESOLVED" if near else None),
        "model_profile": PROFILE,
        "pose_count": len(built["frames"]),
        "violation_count": count,
        "violations_by_kind": counts,
        "witnesses": bad,
        "minimum_sampled_margin_mm": float(minimum),
        "opening_history": opening,
        "geometric_opening_audits": opening_audits,
    }
