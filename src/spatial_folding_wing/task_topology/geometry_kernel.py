"""Shared sampled geometry for deployed, guide and continued poses."""

from __future__ import annotations

import math
from itertools import product
from typing import Any

import numpy as np

from .shared_geometry import prepared_geometry as initial_geometry

from spatial_folding_wing.dual_route_v3.model import transform
from spatial_folding_wing.ideal_planar_v38.model import (
    ACCEPTED, PROFILE, REJECTED, geometric_opening_status, noncontact_status,
    ray_ray_gap, segment_gap, segment_ray_gap, static_screen as v38_static_screen, validate,
)

GEOMETRY_RULE = "DECLARED_MEMBERS_AND_WING_OUTLINES_20261124"


def pose_angles_kernel(task: dict[str, Any], *, step_deg: float | None = None) -> list[float]:
    target = float(task["target_fold_angle_deg"])
    step = float(step_deg if step_deg is not None else task["sampling"]["step_deg"])
    sign = math.copysign(1., target)
    magnitude = abs(target)
    angles = {0., target}
    angles.update(round(sign * i * step, 10) for i in range(1, math.ceil(magnitude / step)) if i * step < magnitude)
    angles.update(sign * float(a) for a in task["sampling"].get("startup_angles_deg", ()) if 0 < a < magnitude)
    return sorted(angles, reverse=target < 0)


def _box_edges(box):
    x0, x1, y0, y1 = (float(box[k]) for k in ("xmin", "xmax", "ymin", "ymax"))
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [np.array([a, b]) for a, b in zip(corners, corners[1:] + corners[:1])]


def _point_in_or_on_box(pt, box, tol):
    return box["xmin"] - tol <= pt[0] <= box["xmax"] + tol and box["ymin"] - tol <= pt[1] <= box["ymax"] + tol


def segment_box_gap(seg, box):
    if any(_point_in_or_on_box(p, box, 0.) for p in seg):
        return 0.
    return min(segment_gap(seg, edge) for edge in _box_edges(box))


def _ray_box_gap(origin, direction, box):
    if _point_in_or_on_box(origin, box, 0.):
        return 0.
    return min(segment_ray_gap(edge, origin, direction) for edge in _box_edges(box))


def geometric_gap_checks(built, poses, boxes=()):
    """Check the same rod, wing and keepout pairs as the engineering reviewer."""
    from .shared_geometry import sample_shape_distances

    yield from sample_shape_distances(built,poses,boxes)


def static_screen_kernel(task, spec):
    if "physical_members" in spec or "member_segments" in spec:
        from .shared_geometry import build_geometry, screen_deployment

        return screen_deployment(build_geometry(task,spec))
    base = v38_static_screen(task, spec)
    if not base["allowed"]:
        return base
    _, built = initial_geometry(task, spec)
    identity = {name: (np.eye(2), np.zeros(2)) for name in spec.get("graph", {}).get("body_ids", ())}
    if not identity:
        identity = {v["owner"]: (np.eye(2), np.zeros(2)) for v in [*built["members"], *built["skins"]]}
    boxes = task.get("internal_keepout_boxes", ())
    tolerance = task["sampling"]["tolerance_mm"]
    for i, box in enumerate(boxes):
        for joint, point in built["initial_joints"].items():
            if _point_in_or_on_box(point, box, 0):
                return {"allowed": False, "reason": "INITIAL_JOINT_IN_KEEPOUT_BOX", "joint": joint,
                        "box": box.get("id", i), "angle_deg": 0.}
    for a, b, kind, distance in geometric_gap_checks(built, identity, boxes):
        if kind == "CONTOUR_CONTOUR" and a[-1] == b[-1]:
            continue
        decision = noncontact_status(distance, tolerance)
        if decision != "PASSED":
            return {"allowed": False, "reason": "INITIAL_POSE_CONTACT" if decision == "REJECTED" else "INITIAL_POSE_UNRESOLVED",
                    "decision": decision, "angle_deg": 0., "pair": [a, b], "kind": kind, "gap_mm": distance}
    return base


def check_task_geometry_kernel(task, spec, built):
    validate(task, spec, built)
    tolerance = task["sampling"]["tolerance_mm"]
    static = static_screen_kernel(task, spec)
    if not static["allowed"]:
        return {"status": "UNKNOWN" if static.get("decision") == "UNKNOWN" else REJECTED,
                "model_profile": PROFILE, "rule_version": GEOMETRY_RULE, "violation_count": 1,
                "witnesses": [static], "first_failure_witness": static, "last_clear_angle_deg": None,
                **{k: v for k, v in static.items() if k != "allowed"}}

    boxes = task.get("internal_keepout_boxes", ())
    opening = {0: [], 1: []}
    witnesses, unknown = [], []
    count = {}
    minimum = float("inf")
    last_clear = None
    last_frame = None
    first_failure = None
    for frame in built["frames"]:
        angle = float(frame["angle_deg"])
        for a, b, kind, gap in geometric_gap_checks(built, frame["poses"], boxes):
            matching_seam = kind == "CONTOUR_CONTOUR" and a[-1] == b[-1]
            if matching_seam:
                opening[int(a[-1])].append((abs(angle), gap))
                if angle == 0.:
                    if gap <= tolerance:
                        continue
                    kind = "INITIAL_SEAM_NOT_CLOSED"
                    gap = -gap
            minimum = min(minimum, gap)
            decision = noncontact_status(gap, tolerance)
            if decision == "PASSED":
                continue
            witness = {"angle_deg": angle, "pair": [a, b], "gap_mm": gap, "kind": kind,
                       "decision": decision, "angle_bracket_deg": [last_frame, angle]}
            if first_failure is None:
                first_failure = witness
            if decision == "REJECTED":
                count[kind] = count.get(kind, 0) + 1
                if len(witnesses) < 100:
                    witnesses.append(witness)
            elif len(unknown) < 100:
                unknown.append(witness)
        if first_failure is None:
            last_clear = angle
        last_frame = angle

    opening_audits = {level: geometric_opening_status(rows, tolerance) for level, rows in opening.items()}
    for state in opening_audits.values():
        if state["status"] == "REJECTED":
            count["GEOMETRIC_SEAM_OPENING"] = count.get("GEOMETRIC_SEAM_OPENING", 0) + 1
    unresolved = bool(unknown) or any(v["status"] == "UNKNOWN" for v in opening_audits.values())
    status = REJECTED if count else "UNKNOWN" if unresolved else ACCEPTED
    return {
        "status": status, "model_profile": PROFILE, "rule_version": GEOMETRY_RULE,
        "reason": "NONCONTACT_GEOMETRY_VIOLATIONS" if count else ("NUMERICAL_NONCONTACT_UNRESOLVED" if unresolved else None),
        "pose_count": len(built["frames"]), "violation_count": sum(count.values()), "violations_by_kind": count,
        "witnesses": witnesses, "unresolved_witnesses": unknown, "first_failure_witness": first_failure,
        "first_contact_witness": next(iter(witnesses), None),
        "last_clear_angle_deg": last_clear, "minimum_sampled_margin_mm": minimum if math.isfinite(minimum) else None,
        "opening_history": opening, "geometric_opening_audits": opening_audits,
        "check_scope": "SAMPLED_DEPLOYED_BRANCH",
    }
