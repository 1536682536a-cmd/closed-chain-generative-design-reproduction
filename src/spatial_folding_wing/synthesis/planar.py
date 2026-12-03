"""Deterministic S02.1 planar synthesis producer and independent proof kernel.

The first profile is deliberately narrow: one moving polygon, an axis-aligned
rectangular envelope, disk or rectangular keep-out zones, a single revolute
hinge, and a nonnegative half-angle coordinate ``q`` contained in ``[0, 1]``.
All interval calculations use :class:`fractions.Fraction`.  An unsupported
geometry or contact policy is ``UNKNOWN``; it is never relaxed into ``SAFE``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Any

JsonObject = Mapping[str, Any]
Point = tuple[Fraction, Fraction]
Interval = tuple[Fraction, Fraction]


class SynthesisState(StrEnum):
    INVALID = "INVALID"
    UNKNOWN = "UNKNOWN"
    POINT_FAIL = "POINT_FAIL"
    BOX_FAIL = "BOX_FAIL"
    SAFE = "SAFE"


@dataclass(frozen=True)
class CandidateProof:
    state: SynthesisState
    reason: str
    full_input_domain: Interval | None = None
    checked_obligations: tuple[str, ...] = ()
    checked_entity_pairs: tuple[tuple[str, str], ...] = ()
    global_margin_lower_bound: Fraction | None = None
    witness_q: Fraction | None = None
    witness_margin_upper_bound: Fraction | None = None
    violating_entity_pair: tuple[str, str] | None = None
    terminal_rotation_error_upper_bound_q: Fraction | None = None


@dataclass(frozen=True)
class PlanarSynthesisResult:
    task_id: str
    task_sha256: str
    state: SynthesisState
    is_feasible: bool
    reason: str
    candidate: dict[str, Any] | None
    evaluated_candidate_count: int
    proof: CandidateProof | None = None
    invalid_reason_code: str | None = None


def _rational_text(value: Fraction) -> str:
    return (
        str(value.numerator)
        if value.denominator == 1
        else f"{value.numerator}/{value.denominator}"
    )


def synthesis_result_payload(result: PlanarSynthesisResult) -> dict[str, Any]:
    """Convert a synthesis result to the strict S02.1 result contract."""

    result_id = f"S021-RESULT-{result.task_sha256[:16].upper()}"
    payload: dict[str, Any] = {
        "schema_version": "0.1",
        "result_id": result_id,
        "task_id": result.task_id,
        "task_sha256": result.task_sha256,
        "state": result.state.value,
        "is_feasible": result.is_feasible,
        "unknown_semantics": "UNKNOWN_IS_NOT_SAFE",
        "scope_limit": "PLANAR_SINGLE_MOVING_WING_1DOF_1R_OR_SPECIFIC_NONPARALLEL_4R",
    }
    if result.state is SynthesisState.SAFE and result.proof is not None:
        if (
            result.candidate is None
            or result.proof.full_input_domain is None
            or result.proof.global_margin_lower_bound is None
            or result.proof.terminal_rotation_error_upper_bound_q is None
        ):
            raise ValueError("SAFE result has incomplete proof evidence")
        payload["candidate"] = result.candidate
        payload["evidence"] = {
            "kind": "SAFE",
            "checked_input_rotation_q_domain": [
                _rational_text(value) for value in result.proof.full_input_domain
            ],
            "proof_obligations": {
                "closure_exists": "PROVED",
                "branch_continuous": "PROVED",
                "nonsingular": "PROVED",
                "continuous_collision_free": "PROVED",
                "local_contacts_legal": "PROVED",
                "terminal_angle_satisfied": "PROVED",
            },
            "checked_entity_pairs": [list(pair) for pair in result.proof.checked_entity_pairs],
            "global_margin_lower_bound": _rational_text(result.proof.global_margin_lower_bound),
            "terminal_rotation_error_upper_bound_q": _rational_text(
                result.proof.terminal_rotation_error_upper_bound_q
            ),
            "second_path_verifier": "S021_1R_EXACT_RECOMPUTATION_V0.1",
        }
    elif result.state is SynthesisState.POINT_FAIL and result.proof is not None:
        if (
            result.candidate is None
            or result.proof.witness_q is None
            or result.proof.witness_margin_upper_bound is None
            or result.proof.violating_entity_pair is None
        ):
            raise ValueError("POINT_FAIL result has incomplete witness evidence")
        witness_geometry = {
            "candidate": result.candidate,
            "pair": result.proof.violating_entity_pair,
            "q": None
            if result.proof.witness_q is None
            else _rational_text(result.proof.witness_q),
        }
        payload["candidate"] = result.candidate
        payload["evidence"] = {
            "kind": "POINT_FAIL",
            "witness_input_rotation_q": _rational_text(result.proof.witness_q),
            "violated_obligation": "CONTINUOUS_COLLISION_FREE",
            "violating_entity_pair": list(result.proof.violating_entity_pair),
            "signed_margin_upper_bound": _rational_text(
                result.proof.witness_margin_upper_bound
            ),
            "witness_geometry_sha256": _canonical_sha256(witness_geometry),
            "second_path_verifier": "S021_1R_EXACT_RECOMPUTATION_V0.1",
        }
    elif result.state is SynthesisState.INVALID:
        payload["evidence"] = {
            "kind": "INVALID",
            "reason_code": result.invalid_reason_code or "TASK_SEMANTICS_INVALID",
            "diagnostics": [result.reason],
        }
    else:
        unresolved = (
            list(result.proof.checked_obligations)
            if result.proof is not None and result.proof.checked_obligations
            else ["CONTINUOUS_COLLISION_FREE"]
        )
        payload["state"] = "UNKNOWN"
        payload["is_feasible"] = False
        payload["evidence"] = {
            "kind": "UNKNOWN",
            "reason_code": "COLLISION_BOUND_INCONCLUSIVE",
            "unresolved_obligations": unresolved,
            "unresolved_input_rotation_q_cells": []
            if result.proof is None or result.proof.full_input_domain is None
            else [[_rational_text(value) for value in result.proof.full_input_domain]],
            "second_path_verifier": "S021_1R_EXACT_RECOMPUTATION_V0.1",
        }
    return payload


@dataclass(frozen=True)
class _Box:
    x: Interval
    y: Interval


class _UnsupportedProfile(ValueError):
    pass


def _fraction(value: object, label: str) -> Fraction:
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError(f"{label} must be an exact rational string or integer")
    try:
        rational = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{label} is not an exact rational") from error
    if isinstance(value, str) and value != _rational_text(rational):
        raise ValueError(f"{label} is not in canonical rational form")
    return rational


def _interval(value: object, label: str) -> Interval:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{label} must have two endpoints")
    lower = _fraction(value[0], f"{label} lower")
    upper = _fraction(value[1], f"{label} upper")
    if lower > upper:
        raise ValueError(f"{label} is reversed")
    return lower, upper


def _point(value: object, label: str) -> Point:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{label} must have two coordinates")
    return _fraction(value[0], f"{label} x"), _fraction(value[1], f"{label} y")


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mul(interval: Interval, scalar: Fraction) -> Interval:
    products = (interval[0] * scalar, interval[1] * scalar)
    return min(products), max(products)


def _add(*intervals: Interval) -> Interval:
    return sum(value[0] for value in intervals), sum(value[1] for value in intervals)


def _neg(interval: Interval) -> Interval:
    return -interval[1], -interval[0]


def _rotation_intervals(q_domain: Interval) -> tuple[Interval, Interval]:
    q_lower, q_upper = q_domain
    if not Fraction(0) <= q_lower <= q_upper <= Fraction(1):
        raise _UnsupportedProfile("S02.1 exact 1R profile requires 0 <= q <= 1")

    def cosine(q: Fraction) -> Fraction:
        return (1 - q * q) / (1 + q * q)

    def sine(q: Fraction) -> Fraction:
        return 2 * q / (1 + q * q)

    return (cosine(q_upper), cosine(q_lower)), (sine(q_lower), sine(q_upper))


def _rotate_point_box(point: Point, hinge: Point, q_domain: Interval) -> _Box:
    cosine, sine = _rotation_intervals(q_domain)
    x, y = point
    return _Box(
        _add((hinge[0], hinge[0]), _mul(cosine, x), _neg(_mul(sine, y))),
        _add((hinge[1], hinge[1]), _mul(sine, x), _mul(cosine, y)),
    )


def _rotate_point_exact(point: Point, hinge: Point, q: Fraction) -> Point:
    denominator = 1 + q * q
    cosine = (1 - q * q) / denominator
    sine = 2 * q / denominator
    return (
        hinge[0] + cosine * point[0] - sine * point[1],
        hinge[1] + sine * point[0] + cosine * point[1],
    )


def _polygon_vertices(record: object, label: str) -> tuple[Point, ...]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} must be an object")
    polygon = record.get("geometry", record.get("polygon", record))
    if not isinstance(polygon, Mapping):
        raise ValueError(f"{label} polygon must be an object")
    raw_vertices = polygon.get("vertices")
    if not isinstance(raw_vertices, list) or len(raw_vertices) < 3:
        raise ValueError(f"{label} requires at least three vertices")
    vertices = tuple(_point(value, f"{label} vertex") for value in raw_vertices)
    _validate_simple_polygon(vertices, label)
    return vertices


def _orientation(a: Point, b: Point, c: Point) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, point: Point) -> bool:
    return (
        _orientation(a, b, point) == 0
        and min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    if (o1 > 0 > o2 or o2 > 0 > o1) and (o3 > 0 > o4 or o4 > 0 > o3):
        return True
    return any(
        orientation == 0 and _on_segment(start, end, point)
        for orientation, start, end, point in (
            (o1, a, b, c),
            (o2, a, b, d),
            (o3, c, d, a),
            (o4, c, d, b),
        )
    )


def _validate_simple_polygon(vertices: tuple[Point, ...], label: str) -> None:
    if len(set(vertices)) != len(vertices):
        raise ValueError(f"{label} has repeated vertices")
    doubled_area = sum(
        left[0] * right[1] - left[1] * right[0]
        for left, right in zip(vertices, vertices[1:] + vertices[:1], strict=True)
    )
    if doubled_area == 0:
        raise ValueError(f"{label} has zero signed area")
    size = len(vertices)
    for first in range(size):
        first_next = (first + 1) % size
        for second in range(first + 1, size):
            second_next = (second + 1) % size
            if first in {second, second_next} or first_next in {second, second_next}:
                continue
            if _segments_intersect(
                vertices[first],
                vertices[first_next],
                vertices[second],
                vertices[second_next],
            ):
                raise ValueError(f"{label} is self-intersecting")


def _rectangle(vertices: tuple[Point, ...], label: str) -> _Box:
    xs = sorted({point[0] for point in vertices})
    ys = sorted({point[1] for point in vertices})
    expected = {(x, y) for x in xs for y in ys}
    if len(xs) != 2 or len(ys) != 2 or set(vertices) != expected:
        raise _UnsupportedProfile(f"{label} is not an axis-aligned rectangle")
    return _Box((xs[0], xs[1]), (ys[0], ys[1]))


def _hull(boxes: Sequence[_Box]) -> _Box:
    return _Box(
        (min(box.x[0] for box in boxes), max(box.x[1] for box in boxes)),
        (min(box.y[0] for box in boxes), max(box.y[1] for box in boxes)),
    )


def _polygon_box(vertices: tuple[Point, ...]) -> _Box:
    return _Box(
        (min(point[0] for point in vertices), max(point[0] for point in vertices)),
        (min(point[1] for point in vertices), max(point[1] for point in vertices)),
    )


def _axis_separation(left: Interval, right: Interval) -> Fraction:
    return max(left[0] - right[1], right[0] - left[1], Fraction(0))


def _box_separation_lower(left: _Box, right: _Box) -> Fraction:
    dx = _axis_separation(left.x, right.x)
    dy = _axis_separation(left.y, right.y)
    return max(dx, dy)


def _task_q_domain(task: JsonObject) -> tuple[Interval, Fraction, Fraction]:
    angle = task.get("angle_requirement")
    if not isinstance(angle, Mapping) or angle.get("representation") != "Q_HALF_ANGLE":
        raise _UnsupportedProfile("angle representation is not Q_HALF_ANGLE")
    domain = _interval(angle.get("input_rotation_q_domain"), "input q domain")
    initial = _fraction(angle.get("initial_rotation_q"), "initial q")
    terminal = _fraction(angle.get("terminal_rotation_q"), "terminal q")
    tolerance = _fraction(angle.get("terminal_tolerance_q"), "terminal q tolerance")
    if tolerance < 0:
        raise ValueError("terminal q tolerance is negative")
    if initial != domain[0] or not domain[0] <= terminal <= domain[1]:
        raise ValueError("initial/terminal q is inconsistent with the input domain")
    if abs(domain[1] - terminal) > tolerance:
        raise ValueError("terminal q is not reached by the input-domain endpoint")
    return domain, terminal, tolerance


def _installation_points(task: JsonObject) -> tuple[Point, ...]:
    raw_zones = task.get("installation_zones")
    if not isinstance(raw_zones, list) or not raw_zones:
        raise ValueError("task requires an installation zone")
    points: set[Point] = set()
    moving = task.get("moving_wing")
    pose = moving.get("initial_pose_in_world") if isinstance(moving, Mapping) else None
    initial_translation = (
        _point(pose.get("translation"), "moving-wing initial translation")
        if isinstance(pose, Mapping)
        else None
    )
    for zone in raw_zones:
        if not isinstance(zone, Mapping) or zone.get("owner") != "FIXED_WING":
            continue
        rectangle = _rectangle(
            _polygon_vertices(zone, "installation zone"), "installation zone"
        )
        center = ((rectangle.x[0] + rectangle.x[1]) / 2, (rectangle.y[0] + rectangle.y[1]) / 2)
        points.add(center)
        points.update(
            {
                (rectangle.x[0], rectangle.y[0]),
                (rectangle.x[0], rectangle.y[1]),
                (rectangle.x[1], rectangle.y[0]),
                (rectangle.x[1], rectangle.y[1]),
            }
        )
        if (
            initial_translation is not None
            and rectangle.x[0] <= initial_translation[0] <= rectangle.x[1]
            and rectangle.y[0] <= initial_translation[1] <= rectangle.y[1]
        ):
            points.add(initial_translation)
    if not points:
        raise _UnsupportedProfile("no fixed-wing rectangular hinge installation zone")
    return tuple(sorted(points))


def _moving_initial_pose(task: JsonObject) -> tuple[Point, Fraction]:
    moving = task.get("moving_wing")
    if not isinstance(moving, Mapping):
        raise ValueError("moving wing is missing")
    if moving.get("coordinate_frame_id") != "moving-wing-local":
        raise _UnsupportedProfile("moving wing must use moving-wing-local coordinates")
    pose = moving.get("initial_pose_in_world")
    if not isinstance(pose, Mapping):
        raise ValueError("moving-wing initial pose is missing")
    return _point(pose.get("translation"), "moving-wing initial translation"), _fraction(
        pose.get("rotation_q"), "moving-wing initial rotation q"
    )


def _moving_origin_is_installable(task: JsonObject) -> bool:
    raw_zones = task.get("installation_zones")
    if not isinstance(raw_zones, list):
        return False
    for zone in raw_zones:
        if not isinstance(zone, Mapping) or zone.get("owner") != "MOVING_WING":
            continue
        zone_box = _rectangle(_polygon_vertices(zone, "installation zone"), "installation zone")
        if zone_box.x[0] <= 0 <= zone_box.x[1] and zone_box.y[0] <= 0 <= zone_box.y[1]:
            return True
    return False


def _basic_task_semantics(task: JsonObject) -> None:
    if task.get("unknown_semantics") != "UNKNOWN_IS_NOT_SAFE":
        raise ValueError("task must use UNKNOWN_IS_NOT_SAFE")
    mechanism_scope = task.get("mechanism_scope")
    if not isinstance(mechanism_scope, Mapping):
        raise ValueError("mechanism scope is missing")
    if (
        mechanism_scope.get("dimension") != "2D"
        or mechanism_scope.get("moving_wing_count") != 1
        or mechanism_scope.get("dof") != 1
    ):
        raise _UnsupportedProfile("mechanism scope is outside the S02.1 MVP")
    topologies = mechanism_scope.get("allowed_topologies")
    if not isinstance(topologies, list) or "1R" not in topologies:
        raise _UnsupportedProfile("1R is not in the allowed topology library")
    gap = _fraction(task.get("minimum_gap"), "minimum gap")
    if gap < 0:
        raise ValueError("minimum gap is negative")
    q_domain, _, _ = _task_q_domain(task)
    initial_translation, initial_q = _moving_initial_pose(task)
    if initial_q != q_domain[0]:
        raise ValueError("moving-wing initial rotation differs from the requested initial q")
    if task.get("fixed_wing", {}).get("coordinate_frame_id") != "world":
        raise _UnsupportedProfile("fixed wing must use world coordinates")
    envelope = task.get("allowed_envelope")
    if not isinstance(envelope, Mapping) or envelope.get("coordinate_frame_id") != "world":
        raise _UnsupportedProfile("allowed envelope must use world coordinates")
    fixed_wing = task.get("fixed_wing")
    moving_wing = task.get("moving_wing")
    if not isinstance(fixed_wing, Mapping) or not isinstance(moving_wing, Mapping):
        raise ValueError("fixed and moving wing records are required")
    fixed_id = fixed_wing.get("entity_id")
    moving_id = moving_wing.get("entity_id")
    if not isinstance(fixed_id, str) or not isinstance(moving_id, str) or fixed_id == moving_id:
        raise ValueError("fixed and moving wing entity IDs must be distinct")
    fixed_vertices = _polygon_vertices(fixed_wing, "fixed wing")
    _polygon_vertices(moving_wing, "moving wing")
    envelope_box = _rectangle(
        _polygon_vertices(task.get("allowed_envelope"), "allowed envelope"), "allowed envelope"
    )
    if any(
        vertex[0] < envelope_box.x[0] + gap
        or vertex[0] > envelope_box.x[1] - gap
        or vertex[1] < envelope_box.y[0] + gap
        or vertex[1] > envelope_box.y[1] - gap
        for vertex in fixed_vertices
    ):
        raise ValueError("fixed wing is outside the allowed envelope clearance")

    design_bounds = task.get("design_bounds")
    if not isinstance(design_bounds, Mapping):
        raise ValueError("design bounds are missing")
    for field in ("link_length_interval", "link_radius_interval"):
        interval = _interval(design_bounds.get(field), field)
        if interval[0] <= 0:
            raise ValueError(f"{field} must be strictly positive")
    control_box = design_bounds.get("bezier_control_point_box")
    if not isinstance(control_box, Mapping):
        raise ValueError("Bezier control-point box is missing")
    _interval(control_box.get("x"), "Bezier control x interval")
    _interval(control_box.get("y"), "Bezier control y interval")
    if _fraction(design_bounds.get("maximum_curve_deviation"), "maximum curve deviation") < 0:
        raise ValueError("maximum curve deviation is negative")

    raw_zones = task.get("installation_zones")
    if not isinstance(raw_zones, list):
        raise ValueError("installation zones must be an array")
    zone_ids: set[str] = set()
    for zone in raw_zones:
        if not isinstance(zone, Mapping):
            raise ValueError("installation zone must be an object")
        zone_id = zone.get("zone_id")
        if not isinstance(zone_id, str) or zone_id in zone_ids:
            raise ValueError("installation zone IDs must be unique")
        zone_ids.add(zone_id)
        owner = zone.get("owner")
        expected_frame = "world" if owner == "FIXED_WING" else "moving-wing-local"
        if (
            owner not in {"FIXED_WING", "MOVING_WING"}
            or zone.get("coordinate_frame_id") != expected_frame
        ):
            raise ValueError("installation-zone owner and coordinate frame disagree")
        _rectangle(_polygon_vertices(zone, "installation zone"), "installation zone")
    # A task may intentionally exclude the 1R origin while remaining valid for
    # a later 4R attachment.  The 1R generator then emits no candidate.

    keep_out = task.get("keep_out_zones")
    if not isinstance(keep_out, list):
        raise ValueError("keep-out zones must be an array")
    entity_ids = {fixed_id, moving_id}
    for zone in keep_out:
        if not isinstance(zone, Mapping):
            raise ValueError("keep-out zone must be an object")
        zone_id = zone.get("zone_id")
        if not isinstance(zone_id, str) or zone_id in entity_ids:
            raise ValueError("task entity and keep-out IDs must be unique")
        entity_ids.add(zone_id)

    installation_points = _installation_points(task)
    if initial_translation not in installation_points:
        raise _UnsupportedProfile(
            "the moving-wing initial translation is not in the deterministic hinge set"
        )


def generate_1r_candidates(task: JsonObject) -> tuple[dict[str, Any], ...]:
    """Enumerate a deterministic finite 1R hinge set derived from installation zones."""

    _basic_task_semantics(task)
    if not _moving_origin_is_installable(task):
        return ()
    task_id = task.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a nonempty string")
    task_sha256 = _canonical_sha256(task)
    candidates = []
    initial_translation, _ = _moving_initial_pose(task)
    for index, hinge in enumerate(
        point for point in _installation_points(task) if point == initial_translation
    ):
        candidates.append(
            {
                "candidate_id": f"S021-CAND-1R-{task_sha256[:12].upper()}-{index:02d}",
                "topology": "1R",
                "proof_profile": "S021_1R_EXACT_V1",
                "design_parameters": [
                    {
                        "parameter_id": "HINGE-X",
                        "kind": "JOINT_COORDINATE_X",
                        "value": _rational_text(hinge[0]),
                    },
                    {
                        "parameter_id": "HINGE-Y",
                        "kind": "JOINT_COORDINATE_Y",
                        "value": _rational_text(hinge[1]),
                    },
                ],
                "joints": [
                    {
                        "joint_id": "A",
                        "type": "R",
                        "frame_id": "world",
                        "position": [_rational_text(hinge[0]), _rational_text(hinge[1])],
                    }
                ],
                "links": [],
                "moving_wing_attachment": {
                    "owner_link_id": "MOVING-WING-RIGID-BODY",
                    "local_origin": ["0", "0"],
                    "local_rotation_q": "0",
                },
                "generation_trace": {
                    "generator_id": "S021-DETERMINISTIC-FINITE-1R-V0.1",
                    "template_id": "S021-1R-HINGE-INSTALLATION-GRID",
                    "seed": 0,
                    "evaluated_design_box_ids": [f"HINGE-GRID-{index:02d}"],
                },
            }
        )
    return tuple(candidates)


def _point_fail_witness(
    task: JsonObject,
    hinge: Point,
    moving_vertices: tuple[Point, ...],
    q_domain: Interval,
    envelope: _Box,
    gap: Fraction,
) -> tuple[Fraction, Fraction, tuple[str, str]] | None:
    moving_record = task.get("moving_wing")
    envelope_record = task.get("allowed_envelope")
    moving_id = (
        str(moving_record.get("entity_id"))
        if isinstance(moving_record, Mapping)
        else "moving-wing"
    )
    envelope_id = (
        str(envelope_record.get("envelope_id"))
        if isinstance(envelope_record, Mapping)
        else "allowed-envelope"
    )
    raw_keep_out = task.get("keep_out_zones")
    keep_out = raw_keep_out if isinstance(raw_keep_out, list) else []
    for q in q_domain:
        for vertex in moving_vertices:
            world = _rotate_point_exact(vertex, hinge, q)
            if (
                world[0] < envelope.x[0] + gap
                or world[0] > envelope.x[1] - gap
                or world[1] < envelope.y[0] + gap
                or world[1] > envelope.y[1] - gap
            ):
                margin = min(
                    world[0] - envelope.x[0] - gap,
                    envelope.x[1] - world[0] - gap,
                    world[1] - envelope.y[0] - gap,
                    envelope.y[1] - world[1] - gap,
                )
                return q, margin, (moving_id, envelope_id)
            for zone in keep_out:
                if not isinstance(zone, Mapping):
                    continue
                geometry = zone.get("geometry")
                if not isinstance(geometry, Mapping) or geometry.get("type") != "DISK":
                    continue
                center = _point(geometry.get("center"), "keep-out center")
                radius = _fraction(geometry.get("radius"), "keep-out radius")
                threshold = radius + gap
                l1_upper = abs(world[0] - center[0]) + abs(world[1] - center[1])
                if l1_upper < threshold:
                    return (
                        q,
                        l1_upper - threshold,
                        (
                            moving_id,
                            str(zone.get("zone_id", "keep-out")),
                        ),
                    )
    return None


def _candidate_hinge(candidate: JsonObject) -> Point:
    joints = candidate.get("joints")
    if not isinstance(joints, list) or len(joints) != 1:
        raise ValueError("1R candidate requires exactly one joint")
    joint = joints[0]
    if (
        not isinstance(joint, Mapping)
        or joint.get("joint_id") != "A"
        or joint.get("type") != "R"
        or joint.get("frame_id") != "world"
    ):
        raise ValueError("1R candidate joint A is malformed")
    hinge = _point(joint.get("position"), "candidate hinge")
    parameters = candidate.get("design_parameters")
    if not isinstance(parameters, list):
        raise ValueError("candidate design parameters are missing")
    values = {
        item.get("parameter_id"): _fraction(item.get("value"), "candidate parameter")
        for item in parameters
        if isinstance(item, Mapping)
    }
    if values != {"HINGE-X": hinge[0], "HINGE-Y": hinge[1]}:
        raise ValueError("candidate hinge parameters disagree with joint geometry")
    if candidate.get("links") != []:
        raise ValueError("the 1R rigid-wing profile does not permit explicit links")
    attachment = candidate.get("moving_wing_attachment")
    if not isinstance(attachment, Mapping) or dict(attachment) != {
        "owner_link_id": "MOVING-WING-RIGID-BODY",
        "local_origin": ["0", "0"],
        "local_rotation_q": "0",
    }:
        raise ValueError("moving-wing attachment is inconsistent with the 1R profile")
    return hinge


def prove_1r_candidate(task: JsonObject, candidate: JsonObject) -> CandidateProof:
    """Recompute a candidate proof from task and candidate source fields."""

    try:
        _basic_task_semantics(task)
        q_domain, terminal_q, _ = _task_q_domain(task)
    except _UnsupportedProfile as error:
        return CandidateProof(SynthesisState.UNKNOWN, str(error))
    except ValueError as error:
        return CandidateProof(SynthesisState.INVALID, str(error))

    if (
        candidate.get("topology") != "1R"
        or candidate.get("proof_profile") != "S021_1R_EXACT_V1"
    ):
        return CandidateProof(SynthesisState.INVALID, "candidate proof profile is unsupported")
    try:
        hinge = _candidate_hinge(candidate)
        if not _moving_origin_is_installable(task):
            raise ValueError(
                "candidate attachment is outside the moving-wing installation zones"
            )
        if hinge not in _installation_points(task):
            raise ValueError("candidate hinge is outside the deterministic installation set")
        moving_vertices = _polygon_vertices(task.get("moving_wing"), "moving wing")
        fixed_vertices = _polygon_vertices(task.get("fixed_wing"), "fixed wing")
        envelope = _rectangle(
            _polygon_vertices(task.get("allowed_envelope"), "allowed envelope"),
            "allowed envelope",
        )
        gap = _fraction(task.get("minimum_gap"), "minimum gap")
        raw_contacts = task.get("allowed_contact_zones")
        if not isinstance(raw_contacts, list):
            raise ValueError("allowed contact zones must be an array")

        moving_box = _hull(
            tuple(_rotate_point_box(vertex, hinge, q_domain) for vertex in moving_vertices)
        )
        margins = (
            moving_box.x[0] - envelope.x[0] - gap,
            envelope.x[1] - moving_box.x[1] - gap,
            moving_box.y[0] - envelope.y[0] - gap,
            envelope.y[1] - moving_box.y[1] - gap,
        )
        witness = _point_fail_witness(task, hinge, moving_vertices, q_domain, envelope, gap)
        if witness is not None:
            return CandidateProof(
                SynthesisState.POINT_FAIL,
                "an exact endpoint witness violates the envelope or a disk keep-out",
                q_domain,
                witness_q=witness[0],
                witness_margin_upper_bound=witness[1],
                violating_entity_pair=witness[2],
            )
        if raw_contacts:
            raise _UnsupportedProfile("localized task contact proof is not implemented")
        if min(margins) <= 0:
            return CandidateProof(
                SynthesisState.UNKNOWN,
                "continuous envelope margin is not strictly positive",
                q_domain,
            )

        fixed_box = _polygon_box(fixed_vertices)
        fixed_margin = _box_separation_lower(moving_box, fixed_box) - gap
        if fixed_margin <= 0:
            return CandidateProof(
                SynthesisState.UNKNOWN,
                "fixed-wing separation is not proved by the conservative box",
                q_domain,
            )

        keep_out_margins: list[Fraction] = []
        fixed_id = str(task.get("fixed_wing", {}).get("entity_id"))
        moving_id = str(task.get("moving_wing", {}).get("entity_id"))
        checked_pairs: list[tuple[str, str]] = [(fixed_id, moving_id)]
        raw_keep_out = task.get("keep_out_zones")
        if not isinstance(raw_keep_out, list):
            raise ValueError("keep-out zones must be an array")
        for zone in raw_keep_out:
            if not isinstance(zone, Mapping):
                raise ValueError("keep-out zone must be an object")
            geometry = zone.get("geometry")
            if not isinstance(geometry, Mapping):
                raise ValueError("keep-out geometry must be an object")
            if geometry.get("type") == "DISK":
                center = _point(geometry.get("center"), "keep-out center")
                radius = _fraction(geometry.get("radius"), "keep-out radius")
                if radius <= 0:
                    raise ValueError("keep-out disk radius must be positive")
                obstacle_box = _Box(
                    (center[0] - radius, center[0] + radius),
                    (center[1] - radius, center[1] + radius),
                )
            elif geometry.get("type") == "POLYGON":
                obstacle_box = _polygon_box(_polygon_vertices(geometry, "keep-out polygon"))
            else:
                raise _UnsupportedProfile("keep-out geometry type is unsupported")
            separation_margin = _box_separation_lower(moving_box, obstacle_box) - gap
            if separation_margin <= 0:
                return CandidateProof(
                    SynthesisState.UNKNOWN,
                    "continuous keep-out separation is not proved by the conservative box",
                    q_domain,
                )
            stationary_margin = _box_separation_lower(fixed_box, obstacle_box) - gap
            if stationary_margin <= 0:
                return CandidateProof(
                    SynthesisState.INVALID,
                    "fixed wing intersects a keep-out zone in the task source",
                    q_domain,
                )
            keep_out_margins.extend((separation_margin, stationary_margin))
            checked_pairs.append((moving_id, str(zone.get("zone_id", "keep-out"))))
            checked_pairs.append((fixed_id, str(zone.get("zone_id", "keep-out"))))

        global_margin = min((*margins, fixed_margin, *keep_out_margins))
        return CandidateProof(
            SynthesisState.SAFE,
            "all obligations in the bounded exact 1R profile are proved",
            q_domain,
            (
                "TASK_BINDING",
                "TERMINAL_ANGLE",
                "CONTINUOUS_ENVELOPE",
                "CONTINUOUS_KEEP_OUT",
                "FIXED_WING_SEPARATION",
            ),
            tuple(checked_pairs),
            global_margin,
            terminal_rotation_error_upper_bound_q=abs(q_domain[1] - terminal_q),
        )
    except _UnsupportedProfile as error:
        return CandidateProof(SynthesisState.UNKNOWN, str(error), q_domain)
    except ValueError as error:
        return CandidateProof(SynthesisState.INVALID, str(error), q_domain)


def synthesize_planar_task(task: JsonObject) -> PlanarSynthesisResult:
    """Generate and verify a bounded set of candidates, selecting only proven SAFE."""

    raw_task_id = task.get("task_id")
    task_id = (
        raw_task_id if isinstance(raw_task_id, str) and raw_task_id else "S021-TASK-INVALID"
    )
    task_sha256 = _canonical_sha256(task)
    try:
        candidates = generate_1r_candidates(task)
    except _UnsupportedProfile as error:
        return PlanarSynthesisResult(
            task_id, task_sha256, SynthesisState.UNKNOWN, False, str(error), None, 0
        )
    except ValueError as error:
        return PlanarSynthesisResult(
            task_id, task_sha256, SynthesisState.INVALID, False, str(error), None, 0
        )

    proofs: list[tuple[dict[str, Any], CandidateProof]] = []
    for candidate in candidates:
        proof = prove_1r_candidate(task, candidate)
        proofs.append((candidate, proof))
        if proof.state is SynthesisState.SAFE:
            return PlanarSynthesisResult(
                task_id,
                task_sha256,
                SynthesisState.SAFE,
                True,
                "a candidate is independently proved SAFE",
                candidate,
                len(proofs),
                proof,
            )

    if proofs and all(proof.state is SynthesisState.POINT_FAIL for _, proof in proofs):
        candidate, proof = proofs[0]
        return PlanarSynthesisResult(
            task_id,
            task_sha256,
            SynthesisState.POINT_FAIL,
            False,
            "every enumerated 1R candidate has an exact point failure; this is not a general no-solution claim",
            candidate,
            len(proofs),
            proof,
        )
    invalid = next(
        (proof for _, proof in proofs if proof.state is SynthesisState.INVALID), None
    )
    if invalid is not None:
        return PlanarSynthesisResult(
            task_id,
            task_sha256,
            SynthesisState.INVALID,
            False,
            invalid.reason,
            None,
            len(proofs),
            invalid,
        )
    return PlanarSynthesisResult(
        task_id,
        task_sha256,
        SynthesisState.UNKNOWN,
        False,
        "the finite 1R library did not produce a proven SAFE candidate",
        None,
        len(proofs),
        proofs[0][1] if proofs else None,
    )
