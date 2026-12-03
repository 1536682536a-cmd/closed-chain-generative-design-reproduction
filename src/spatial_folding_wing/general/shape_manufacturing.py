"""Deterministic manufacturing metrics and fail-closed polyline shape audit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import acos, atan2, ceil, cos, degrees, hypot, isfinite, radians, sin, tan
from typing import Any

Point = tuple[float, float]
_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class PolylineManufacturingMetrics:
    arc_length: float
    chord_length: float
    arc_to_chord_ratio: float
    inflection_count: int
    backtracking_ratio: float
    maximum_turn_angle_deg: float
    minimum_segment_length: float
    maximum_supported_fillet_radius: float

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PolylineManufacturingAudit:
    status: str
    metrics: PolylineManufacturingMetrics
    declared_fillet_radius: float | None
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "metrics": self.metrics.payload(),
            "declared_fillet_radius": self.declared_fillet_radius,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True, slots=True)
class CircularArc:
    """An exact tangent circular-arc primitive in a filleted centreline."""

    start: Point
    end: Point
    center: Point
    radius: float
    sweep_angle_rad: float

    def payload(self) -> dict[str, Any]:
        return {
            "type": "CIRCULAR_ARC",
            "start": list(self.start),
            "end": list(self.end),
            "center": list(self.center),
            "radius": self.radius,
            "sweep_angle_rad": self.sweep_angle_rad,
        }


@dataclass(frozen=True, slots=True)
class FilletedCenterline:
    """Exact line/arc intent plus a Hausdorff-bounded collision polyline."""

    guide_points: tuple[Point, ...]
    points: tuple[Point, ...]
    arcs: tuple[CircularArc, ...]
    fillet_radius: float
    maximum_sagitta: float

    def payload(self) -> dict[str, Any]:
        return {
            "type": "FILLETED_POLYLINE",
            "guide_points": [list(point) for point in self.guide_points],
            "points": [list(point) for point in self.points],
            "arcs": [arc.payload() for arc in self.arcs],
            "minimum_curvature_radius": self.fillet_radius,
            "connections": "TANGENT_LINE_ARC",
        }

    def collision_payload(self) -> dict[str, Any]:
        return {
            "type": "HAUSDORFF_BOUNDED_POLYLINE",
            "control_points": [list(point) for point in self.points],
            "maximum_centerline_error": self.maximum_sagitta,
            "required_radius_inflation": self.maximum_sagitta,
        }


@dataclass(frozen=True, slots=True)
class RecordedCollisionShapes:
    """Collision-ready geometry reconstructed from persisted shape choices."""

    centerlines: Mapping[str, tuple[Point, ...]]
    deviation_bounds: Mapping[str, float]
    shape_records: Mapping[str, Mapping[str, Any]]


def materialize_recorded_collision_shapes(
    selected_shapes: Mapping[str, Mapping[str, Any]],
    *,
    fillet_radius: float,
    maximum_sagitta: float,
) -> RecordedCollisionShapes:
    """Rebuild binary curved links while preserving straight/branched records."""
    if not selected_shapes:
        raise ValueError("selected_shapes must not be empty")
    centerlines: dict[str, tuple[Point, ...]] = {}
    bounds: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    for body_id, shape in sorted(selected_shapes.items()):
        controls = shape.get("control_points", ())
        if not isinstance(controls, Sequence) or len(controls) < 2:
            raise ValueError(f"{body_id} has no valid control_points")
        points = tuple((float(point[0]), float(point[1])) for point in controls)
        kind = str(shape.get("kind", "UNKNOWN"))
        if kind in {"SINGLE_BEND", "U_BEND"}:
            filleted = build_filleted_centerline(
                points,
                fillet_radius=fillet_radius,
                maximum_sagitta=maximum_sagitta,
            )
            centerlines[str(body_id)] = filleted.points
            bounds[str(body_id)] = filleted.maximum_sagitta
            records[str(body_id)] = {
                "kind": kind,
                "geometry_type": "FILLETED_POLYLINE",
                "centerline_geometry": filleted.payload(),
                "collision_geometry": filleted.collision_payload(),
            }
        else:
            collision = shape.get("collision_geometry")
            if collision is not None:
                points, bound = _preserved_collision_geometry(collision)
                collision_record = dict(collision)
            else:
                if shape.get("centerline_geometry", {}).get("type") == "FILLETED_POLYLINE":
                    raise ValueError(f"{body_id} filleted shape is missing collision geometry")
                bound = 0.0
                collision_record = {
                    "type": "EXACT_RECORDED_POLYLINE",
                    "control_points": [list(point) for point in points],
                    "maximum_centerline_error": 0.0,
                    "required_radius_inflation": 0.0,
                }
            centerlines[str(body_id)] = points
            bounds[str(body_id)] = bound
            records[str(body_id)] = {
                "kind": kind,
                "geometry_type": (
                    "BRANCH_TRAVERSAL_FOR_COLLISION_ONLY"
                    if float((shape.get("descriptor") or {}).get("branched_star", 0.0)) == 1.0
                    else "RECORDED_POLYLINE"
                ),
                "collision_geometry": collision_record,
            }
    return RecordedCollisionShapes(centerlines, bounds, records)


def _preserved_collision_geometry(
    geometry: Mapping[str, Any],
) -> tuple[tuple[Point, ...], float]:
    """Retain non-refilleted bodies' published envelopes without shrinking them."""
    if not isinstance(geometry, Mapping) or geometry.get("type") not in {
        "HAUSDORFF_BOUNDED_POLYLINE", "EXACT_RECORDED_POLYLINE",
    }:
        raise ValueError("invalid preserved collision geometry type")
    try:
        bound = float(geometry["required_radius_inflation"])
        error = float(geometry["maximum_centerline_error"])
        points = tuple(tuple(float(value) for value in point)
                       for point in geometry["control_points"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid preserved collision geometry contract") from exc
    if not isfinite(bound) or not isfinite(error) or error < 0 or bound < error:
        raise ValueError("preserved collision inflation must cover finite nonnegative error")
    if len(points) < 2 or any(len(point) != 2 or not all(map(isfinite, point)) for point in points):
        raise ValueError("invalid preserved collision centerline")
    return points, bound


def build_filleted_centerline(
    control_points: Sequence[Point],
    *,
    fillet_radius: float,
    maximum_sagitta: float = 0.01,
) -> FilletedCenterline:
    """Replace every non-collinear guide corner by a tangent circular fillet.

    The returned collision polyline samples each exact arc and records the
    maximum chord sagitta.  Expanding the solid radius by that bound makes a
    collision screen conservative with respect to the exact line/arc path.
    """
    points = tuple((float(point[0]), float(point[1])) for point in control_points)
    metrics = measure_polyline_manufacturing(points)
    radius = float(fillet_radius)
    sagitta_limit = float(maximum_sagitta)
    if not isfinite(radius) or radius <= 0.0:
        raise ValueError("fillet_radius must be positive and finite")
    if not isfinite(sagitta_limit) or sagitta_limit <= 0.0:
        raise ValueError("maximum_sagitta must be positive and finite")
    if radius > metrics.maximum_supported_fillet_radius + _EPSILON:
        raise ValueError("fillet_radius does not fit adjacent segments")

    output: list[Point] = [points[0]]
    arcs: list[CircularArc] = []
    realised_sagitta = 0.0
    for previous, corner, following in zip(points, points[1:-1], points[2:], strict=False):
        incoming = _unit(_subtract(corner, previous))
        outgoing = _unit(_subtract(following, corner))
        cosine = max(-1.0, min(1.0, _dot(incoming, outgoing)))
        angle = acos(cosine)
        cross = _cross(incoming, outgoing)
        if angle <= _EPSILON or abs(cross) <= _EPSILON:
            _append_distinct(output, corner)
            continue
        tangent_distance = radius * tan(angle / 2.0)
        arc_start = _subtract(corner, _scale(incoming, tangent_distance))
        arc_end = _add(corner, _scale(outgoing, tangent_distance))
        turn_sign = 1.0 if cross > 0.0 else -1.0
        normal = (-incoming[1] * turn_sign, incoming[0] * turn_sign)
        center = _add(arc_start, _scale(normal, radius))
        start_angle = atan2(arc_start[1] - center[1], arc_start[0] - center[0])
        sweep = turn_sign * angle
        segment_count = _arc_segment_count(radius, angle, sagitta_limit)
        segment_sagitta = radius * (1.0 - cos(angle / (2.0 * segment_count)))
        realised_sagitta = max(realised_sagitta, segment_sagitta)
        _append_distinct(output, arc_start)
        for index in range(1, segment_count + 1):
            parameter = index / segment_count
            theta = start_angle + sweep * parameter
            _append_distinct(
                output,
                (center[0] + radius * cos(theta), center[1] + radius * sin(theta)),
            )
        arcs.append(CircularArc(arc_start, arc_end, center, radius, sweep))
    _append_distinct(output, points[-1])
    return FilletedCenterline(
        points,
        tuple(output),
        tuple(arcs),
        radius,
        realised_sagitta,
    )


def measure_polyline_manufacturing(
    control_points: tuple[Point, ...],
) -> PolylineManufacturingMetrics:
    """Measure geometry-only complexity without granting manufacturing approval."""
    if len(control_points) < 2:
        raise ValueError("a centerline requires at least two points")
    points = tuple((float(point[0]), float(point[1])) for point in control_points)
    if not all(isfinite(value) for point in points for value in point):
        raise ValueError("centerline coordinates must be finite")
    vectors = tuple(
        (second[0] - first[0], second[1] - first[1])
        for first, second in zip(points, points[1:], strict=False)
    )
    lengths = tuple(hypot(*vector) for vector in vectors)
    if any(length <= _EPSILON for length in lengths):
        raise ValueError("centerline segments must have positive length")
    chord = (points[-1][0] - points[0][0], points[-1][1] - points[0][1])
    chord_length = hypot(*chord)
    if chord_length <= _EPSILON:
        raise ValueError("centerline endpoints must be distinct")
    arc_length = sum(lengths)
    chord_unit = (chord[0] / chord_length, chord[1] / chord_length)
    backward_length = sum(
        max(0.0, -(vector[0] * chord_unit[0] + vector[1] * chord_unit[1])) for vector in vectors
    )

    signed_turns: list[float] = []
    supported_radii: list[float] = []
    for first, second, first_length, second_length in zip(
        vectors, vectors[1:], lengths, lengths[1:], strict=False
    ):
        cosine = (first[0] * second[0] + first[1] * second[1]) / (first_length * second_length)
        angle = acos(max(-1.0, min(1.0, cosine)))
        cross = first[0] * second[1] - first[1] * second[0]
        if angle <= _EPSILON or abs(cross) <= _EPSILON:
            continue
        signed_turns.append(angle if cross > 0.0 else -angle)
        tangent_factor = tan(angle / 2.0)
        supported_radii.append(
            float("inf")
            if tangent_factor <= _EPSILON
            else 0.5 * min(first_length, second_length) / tangent_factor
        )
    signs = tuple(1 if value > 0.0 else -1 for value in signed_turns)
    inflections = sum(first != second for first, second in zip(signs, signs[1:], strict=False))
    return PolylineManufacturingMetrics(
        arc_length=arc_length,
        chord_length=chord_length,
        arc_to_chord_ratio=arc_length / chord_length,
        inflection_count=inflections,
        backtracking_ratio=backward_length / arc_length,
        maximum_turn_angle_deg=max(
            (degrees(abs(value)) for value in signed_turns), default=0.0
        ),
        minimum_segment_length=min(lengths),
        maximum_supported_fillet_radius=min(supported_radii, default=float("inf")),
    )


def audit_polyline_manufacturing(
    control_points: tuple[Point, ...],
    *,
    minimum_curve_radius: float | None = None,
    declared_fillet_radius: float | None = None,
    maximum_inflection_count: int = 0,
    maximum_backtracking_ratio: float = 0.0,
    maximum_arc_to_chord_ratio: float | None = None,
) -> PolylineManufacturingAudit:
    """Apply explicit manufacturing limits; missing bend-radius evidence fails closed."""
    metrics = measure_polyline_manufacturing(control_points)
    if minimum_curve_radius is not None and minimum_curve_radius <= 0.0:
        raise ValueError("minimum_curve_radius must be positive")
    if declared_fillet_radius is not None and declared_fillet_radius <= 0.0:
        raise ValueError("declared_fillet_radius must be positive")
    if maximum_inflection_count < 0 or maximum_backtracking_ratio < 0.0:
        raise ValueError("shape complexity limits must be non-negative")
    reasons: list[str] = []
    bent = metrics.maximum_turn_angle_deg > 1e-9
    if bent and declared_fillet_radius is None:
        reasons.append("BENT_POLYLINE_FILLET_RADIUS_NOT_DECLARED")
    if (
        declared_fillet_radius is not None
        and minimum_curve_radius is not None
        and declared_fillet_radius + _EPSILON < minimum_curve_radius
    ):
        reasons.append("MINIMUM_CURVE_RADIUS_VIOLATION")
    if (
        bent
        and declared_fillet_radius is not None
        and declared_fillet_radius > metrics.maximum_supported_fillet_radius + _EPSILON
    ):
        reasons.append("FILLET_DOES_NOT_FIT_ADJACENT_SEGMENTS")
    if metrics.inflection_count > maximum_inflection_count:
        reasons.append("INFLECTION_LIMIT_EXCEEDED")
    if metrics.backtracking_ratio > maximum_backtracking_ratio + _EPSILON:
        reasons.append("BACKTRACKING_LIMIT_EXCEEDED")
    if (
        maximum_arc_to_chord_ratio is not None
        and metrics.arc_to_chord_ratio > maximum_arc_to_chord_ratio + _EPSILON
    ):
        reasons.append("ARC_TO_CHORD_RATIO_EXCEEDED")
    only_missing_unspecified_fillet = (
        reasons == ["BENT_POLYLINE_FILLET_RADIUS_NOT_DECLARED"] and minimum_curve_radius is None
    )
    return PolylineManufacturingAudit(
        status=(
            "PASS"
            if not reasons
            else "NOT_PROVEN"
            if only_missing_unspecified_fillet
            else "FAIL"
        ),
        metrics=metrics,
        declared_fillet_radius=declared_fillet_radius,
        reason_codes=tuple(reasons),
    )


def audit_shape_selection(
    selected_shapes: Mapping[str, Mapping[str, Any]],
    *,
    minimum_curve_radius: float | None = None,
    fillet_radius_override: float | None = None,
    maximum_sagitta: float = 0.01,
) -> dict[str, Any]:
    """Audit every selected rigid-body centerline without hiding unsupported bodies."""
    if not selected_shapes:
        raise ValueError("selected_shapes must not be empty")
    links: dict[str, dict[str, Any]] = {}
    for body_id, shape in sorted(selected_shapes.items()):
        controls = shape.get("control_points", ())
        if not isinstance(controls, Sequence) or len(controls) < 2:
            raise ValueError(f"{body_id} has no valid control_points")
        points = tuple((float(point[0]), float(point[1])) for point in controls)
        descriptor = shape.get("descriptor", {})
        descriptor = descriptor if isinstance(descriptor, Mapping) else {}
        if float(descriptor.get("branched_star", 0.0)) == 1.0:
            branch_audit = _audit_branched_star(
                points,
                hub_model=descriptor.get("branch_hub"),
            )
            links[str(body_id)] = {
                "status": branch_audit["status"],
                "kind": str(shape.get("kind", "ANCHOR_POLYLINE")),
                "reason_codes": list(branch_audit["reason_codes"]),
                "branch_arm_audit": branch_audit,
            }
            continue
        kind = str(shape.get("kind", "UNKNOWN"))
        fillet = descriptor.get("fillet_radius")
        if fillet is None and kind in {"SINGLE_BEND", "U_BEND"}:
            fillet = fillet_radius_override
        audit = audit_polyline_manufacturing(
            points,
            minimum_curve_radius=minimum_curve_radius,
            declared_fillet_radius=float(fillet) if fillet is not None else None,
        )
        links[str(body_id)] = {
            "status": audit.status,
            "kind": kind,
            "metrics": audit.metrics.payload(),
            "declared_fillet_radius": audit.declared_fillet_radius,
            "reason_codes": list(audit.reason_codes),
        }
        if (
            fillet is not None
            and audit.status == "PASS"
            and audit.metrics.maximum_turn_angle_deg > 0
        ):
            geometry = build_filleted_centerline(
                points,
                fillet_radius=float(fillet),
                maximum_sagitta=maximum_sagitta,
            )
            links[str(body_id)]["centerline_geometry"] = geometry.payload()
            links[str(body_id)]["collision_geometry"] = geometry.collision_payload()
    statuses = {record["status"] for record in links.values()}
    status = (
        "FAIL" if "FAIL" in statuses else "NOT_PROVEN" if "NOT_PROVEN" in statuses else "PASS"
    )
    return {
        "status": status,
        "verification_authority": "GEOMETRY_ONLY_MANUFACTURING_AUDIT",
        "links": links,
        "reason_codes": (
            ["ALL_SELECTED_LINK_SHAPES_AUDITED"]
            if status == "PASS"
            else ["MANUFACTURING_APPROVAL_WITHHELD"]
        ),
    }


def _audit_branched_star(
    points: tuple[Point, ...], *, hub_model: Any = None
) -> dict[str, Any]:
    """Audit a straight-arm star under a complete circular-hub contract.

    ``points`` is a collision traversal ``arm, hub, arm, hub, ... arm``.  It is
    not itself manufacturing evidence.  A PASS therefore requires a complete
    declared contract for connection radius, arm count/length, branch angle,
    local return and finite-width arm separation.  Missing declarations remain
    NOT_PROVEN; declared geometric violations are FAIL.

    For the supported radial straight-arm model, the closest points of two arm
    centreline rays outside the circular hub occur at the hub boundary.  The
    boundary chord check therefore proves that the constant-width arm solids do
    not intersect outside the allowed hub union.  This body-only result does not
    certify process/material/load suitability or the hub motion envelope.
    """
    repeated = {
        point for point in points if sum(candidate == point for candidate in points) > 1
    }
    if len(repeated) != 1:
        return {
            "status": "NOT_PROVEN",
            "reason_codes": ["BRANCH_HUB_NOT_UNAMBIGUOUS"],
            "arm_count": 0,
            "arms": [],
        }
    hub = next(iter(repeated))
    anchors = tuple(dict.fromkeys(point for point in points if point != hub))
    canonical_traversal = (
        len(points) == 2 * len(anchors) - 1
        and tuple(points[0::2]) == anchors
        and all(point == hub for point in points[1::2])
    )
    arms = [
        {
            "anchor": list(anchor),
            "hub": list(hub),
            "length": hypot(anchor[0] - hub[0], anchor[1] - hub[1]),
        }
        for anchor in anchors
    ]
    directions = tuple(_unit(_subtract(anchor, hub)) for anchor in anchors)
    pair_geometry: list[dict[str, Any]] = []
    for first_index in range(len(directions)):
        for second_index in range(first_index + 1, len(directions)):
            cosine = max(
                -1.0,
                min(1.0, _dot(directions[first_index], directions[second_index])),
            )
            included_angle = degrees(acos(cosine))
            pair_geometry.append(
                {
                    "arm_indices": [first_index, second_index],
                    "included_angle_deg": included_angle,
                    "local_return_angle_deg": 180.0 - included_angle,
                }
            )
    minimum_included_angle = min(
        (pair["included_angle_deg"] for pair in pair_geometry), default=0.0
    )
    maximum_local_return = max(
        (pair["local_return_angle_deg"] for pair in pair_geometry), default=180.0
    )
    measurements = {
        "arm_count": len(arms),
        "minimum_arm_length": min((arm["length"] for arm in arms), default=0.0),
        "minimum_included_angle_deg": minimum_included_angle,
        "maximum_local_return_angle_deg": maximum_local_return,
        "canonical_alternating_hub_traversal": canonical_traversal,
    }
    if not isinstance(hub_model, Mapping):
        for arm in arms:
            arm["status"] = "GEOMETRY_MEASURED_MANUFACTURING_NOT_CERTIFIED"
        return {
            "status": "NOT_PROVEN",
            "reason_codes": ["BRANCHED_BODY_MANUFACTURING_NOT_CERTIFIED"],
            "arm_count": len(arms),
            "arms": arms,
            "arm_pair_geometry": pair_geometry,
            **measurements,
        }

    required_keys = (
        "radius",
        "arm_half_width",
        "minimum_arm_clearance",
        "expected_arm_count",
        "minimum_connection_radius",
        "minimum_branch_angle_deg",
        "maximum_local_return_angle_deg",
        "minimum_arm_length",
    )
    missing_keys = [key for key in required_keys if key not in hub_model]
    if missing_keys:
        for arm in arms:
            arm["status"] = "GEOMETRY_MEASURED_MANUFACTURING_NOT_CERTIFIED"
        return {
            "status": "NOT_PROVEN",
            "reason_codes": ["BRANCH_CERTIFICATION_CONSTRAINTS_MISSING"],
            "missing_model_parameters": missing_keys,
            "arm_count": len(arms),
            "arms": arms,
            "arm_pair_geometry": pair_geometry,
            **measurements,
        }

    try:
        hub_radius = float(hub_model["radius"])
        arm_half_width = float(hub_model["arm_half_width"])
        minimum_arm_clearance = float(hub_model["minimum_arm_clearance"])
        expected_arm_count_float = float(hub_model["expected_arm_count"])
        expected_arm_count = int(expected_arm_count_float)
        minimum_connection_radius = float(hub_model["minimum_connection_radius"])
        minimum_branch_angle_deg = float(hub_model["minimum_branch_angle_deg"])
        maximum_local_return_angle_deg = float(
            hub_model["maximum_local_return_angle_deg"]
        )
        minimum_arm_length = float(hub_model["minimum_arm_length"])
    except (TypeError, ValueError, OverflowError):
        return {
            "status": "NOT_PROVEN",
            "reason_codes": ["BRANCH_HUB_MODEL_PARAMETERS_INVALID_OR_MISSING"],
            "arm_count": len(arms),
            "arms": arms,
            "arm_pair_geometry": pair_geometry,
            **measurements,
        }
    if not all(
        isfinite(value)
        for value in (
            hub_radius,
            arm_half_width,
            minimum_arm_clearance,
            expected_arm_count_float,
            minimum_connection_radius,
            minimum_branch_angle_deg,
            maximum_local_return_angle_deg,
            minimum_arm_length,
        )
    ) or not (
        hub_radius > 0.0
        and arm_half_width > 0.0
        and minimum_arm_clearance >= 0.0
        and expected_arm_count_float == expected_arm_count
        and expected_arm_count >= 2
        and minimum_connection_radius > 0.0
        and 0.0 <= minimum_branch_angle_deg <= 180.0
        and 0.0 <= maximum_local_return_angle_deg <= 180.0
        and minimum_arm_length > 0.0
    ):
        return {
            "status": "FAIL",
            "reason_codes": ["BRANCH_HUB_MODEL_PARAMETERS_OUT_OF_RANGE"],
            "arm_count": len(arms),
            "arms": arms,
            "arm_pair_geometry": pair_geometry,
            **measurements,
        }

    required_separation = 2.0 * arm_half_width + minimum_arm_clearance
    pair_records: list[dict[str, Any]] = []
    reasons: list[str] = []
    if not canonical_traversal:
        reasons.append("BRANCH_TRAVERSAL_NOT_CANONICAL")
    if len(arms) != expected_arm_count:
        reasons.append("BRANCH_ARM_COUNT_MISMATCH")
    if hub_radius + _EPSILON < minimum_connection_radius:
        reasons.append("BRANCH_CONNECTION_RADIUS_BELOW_MINIMUM")
    if minimum_included_angle + _EPSILON < minimum_branch_angle_deg:
        reasons.append("BRANCH_ANGLE_BELOW_MINIMUM")
    if maximum_local_return > maximum_local_return_angle_deg + _EPSILON:
        reasons.append("BRANCH_LOCAL_RETURN_LIMIT_EXCEEDED")
    for pair in pair_geometry:
        angle = radians(pair["included_angle_deg"])
        separation = 2.0 * hub_radius * sin(angle / 2.0)
        solid_disjoint = separation + _EPSILON >= required_separation
        pair_records.append(
            {
                **pair,
                "centerline_separation_at_hub_boundary": separation,
                "required_centerline_separation": required_separation,
                "solid_self_intersection_outside_hub": not solid_disjoint,
                "status": "PASS" if solid_disjoint else "FAIL",
            }
        )
        if not solid_disjoint:
            reasons.append("BRANCH_ARM_NECK_CLEARANCE_VIOLATION")
            reasons.append("BRANCH_ARM_SOLID_SELF_INTERSECTION_OUTSIDE_HUB")
    for arm in arms:
        arm["free_length_after_hub"] = arm["length"] - hub_radius
        arm_reaches_outside_hub = arm["length"] > hub_radius + _EPSILON
        arm_meets_minimum = arm["length"] + _EPSILON >= minimum_arm_length
        arm["status"] = "PASS" if arm_reaches_outside_hub and arm_meets_minimum else "FAIL"
        if not arm_reaches_outside_hub:
            reasons.append("BRANCH_HUB_EXCEEDS_ARM_LENGTH")
        if not arm_meets_minimum:
            reasons.append("BRANCH_ARM_LENGTH_BELOW_MINIMUM")
    unique_reasons = list(dict.fromkeys(reasons))
    return {
        "status": "PASS" if not unique_reasons else "FAIL",
        "model": {
            "type": "CIRCULAR_HUB_TANGENT_ARMS",
            "hub": list(hub),
            "radius": hub_radius,
            "arm_half_width": arm_half_width,
            "minimum_arm_clearance": minimum_arm_clearance,
            "required_centerline_separation": required_separation,
            "expected_arm_count": expected_arm_count,
            "minimum_connection_radius": minimum_connection_radius,
            "minimum_branch_angle_deg": minimum_branch_angle_deg,
            "maximum_local_return_angle_deg": maximum_local_return_angle_deg,
            "minimum_arm_length": minimum_arm_length,
        },
        "reason_codes": unique_reasons,
        "arm_count": len(arms),
        "arms": arms,
        "arm_pair_geometry": pair_geometry,
        "arm_pair_clearance": pair_records,
        "solid_self_intersection_outside_hub": any(
            pair["solid_self_intersection_outside_hub"] for pair in pair_records
        ),
        "solid_self_intersection_proof": "TRUNCATED_RADIAL_TUBE_MINIMUM_AT_HUB_BOUNDARY",
        **measurements,
    }


def _arc_segment_count(radius: float, angle: float, maximum_sagitta: float) -> int:
    if maximum_sagitta >= radius:
        return 1
    maximum_half_angle = acos(max(-1.0, min(1.0, 1.0 - maximum_sagitta / radius)))
    return max(1, ceil(angle / (2.0 * maximum_half_angle)))


def _append_distinct(points: list[Point], point: Point) -> None:
    if hypot(points[-1][0] - point[0], points[-1][1] - point[1]) > _EPSILON:
        points.append(point)


def _subtract(first: Point, second: Point) -> Point:
    return first[0] - second[0], first[1] - second[1]


def _add(first: Point, second: Point) -> Point:
    return first[0] + second[0], first[1] + second[1]


def _scale(point: Point, factor: float) -> Point:
    return point[0] * factor, point[1] * factor


def _dot(first: Point, second: Point) -> float:
    return first[0] * second[0] + first[1] * second[1]


def _cross(first: Point, second: Point) -> float:
    return first[0] * second[1] - first[1] * second[0]


def _unit(point: Point) -> Point:
    length = hypot(*point)
    if length <= _EPSILON:
        raise ValueError("centerline segments must have positive length")
    return point[0] / length, point[1] / length
