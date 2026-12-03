"""Numerical exploratory 4R synthesis for arbitrary adjacent planar wing regions.

This module intentionally produces no safety release.  It is a deterministic
candidate generator used by the local workbench before a future rigorous,
layer-aware verifier is available.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin
from typing import Any

Point = tuple[float, float]
_EPSILON = 1e-8
_SAMPLES = 32
_CURVE_SAMPLES = 20
_DEFAULT_TERMINAL_TOLERANCE_DEGREES = 5.0


def _number(value: object) -> float:
    numerator, separator, denominator = str(value).partition("/")
    return float(numerator) / float(denominator) if separator else float(numerator)


def _point(value: object) -> Point:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("point must contain two coordinates")
    return (_number(value[0]), _number(value[1]))


def _polygon(record: object) -> list[Point]:
    if not isinstance(record, Mapping):
        raise ValueError("polygon record must be an object")
    geometry = record.get("geometry", record)
    if not isinstance(geometry, Mapping) or geometry.get("type") != "POLYGON":
        raise ValueError("only polygon regions are supported for generic 4R synthesis")
    vertices = geometry.get("vertices")
    if not isinstance(vertices, list) or len(vertices) < 3:
        raise ValueError("polygon needs at least three vertices")
    return [_point(vertex) for vertex in vertices]


def _q_angle_degrees(value: object) -> float:
    from math import atan

    return 2 * atan(_number(value)) * 180 / pi


def _rotate(point: Point, degrees: float) -> Point:
    angle = degrees * pi / 180
    return (
        point[0] * cos(angle) - point[1] * sin(angle),
        point[0] * sin(angle) + point[1] * cos(angle),
    )


def _moving_to_world(point: Point, pose: Mapping[str, Any]) -> Point:
    translation = _point(pose.get("translation"))
    rotated = _rotate(point, _q_angle_degrees(pose.get("rotation_q")))
    return (translation[0] + rotated[0], translation[1] + rotated[1])


def _edges(polygon: list[Point]) -> list[tuple[Point, Point]]:
    return list(zip(polygon, polygon[1:] + polygon[:1], strict=True))


def _cross(origin: Point, first: Point, second: Point) -> float:
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (
        second[0] - origin[0]
    )


def _distance_to_segment(point: Point, start: Point, end: Point) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    denominator = dx * dx + dy * dy
    if denominator <= _EPSILON:
        return hypot(point[0] - start[0], point[1] - start[1])
    ratio = max(
        0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denominator)
    )
    return hypot(point[0] - start[0] - ratio * dx, point[1] - start[1] - ratio * dy)


def _point_in_polygon(point: Point, polygon: list[Point]) -> bool:
    inside = False
    for start, end in _edges(polygon):
        if _distance_to_segment(point, start, end) <= _EPSILON:
            return False
        if (start[1] > point[1]) != (end[1] > point[1]):
            x = (end[0] - start[0]) * (point[1] - start[1]) / (end[1] - start[1]) + start[0]
            if point[0] < x:
                inside = not inside
    return inside


def _boundary_distance(point: Point, polygon: list[Point]) -> float:
    return min(_distance_to_segment(point, start, end) for start, end in _edges(polygon))


def _segment_distance(first: Point, second: Point, third: Point, fourth: Point) -> float:
    def orientation(start: Point, end: Point, point: Point) -> float:
        return _cross(start, end, point)

    first_orientation = orientation(first, second, third)
    second_orientation = orientation(first, second, fourth)
    third_orientation = orientation(third, fourth, first)
    fourth_orientation = orientation(third, fourth, second)

    def on_segment(start: Point, end: Point, point: Point) -> bool:
        return (
            min(start[0], end[0]) - _EPSILON <= point[0] <= max(start[0], end[0]) + _EPSILON
            and min(start[1], end[1]) - _EPSILON <= point[1] <= max(start[1], end[1]) + _EPSILON
        )

    if (
        abs(first_orientation) <= _EPSILON
        and on_segment(first, second, third)
        or abs(second_orientation) <= _EPSILON
        and on_segment(first, second, fourth)
        or abs(third_orientation) <= _EPSILON
        and on_segment(third, fourth, first)
        or abs(fourth_orientation) <= _EPSILON
        and on_segment(third, fourth, second)
        or first_orientation * second_orientation < -_EPSILON
        and third_orientation * fourth_orientation < -_EPSILON
    ):
        return 0.0
    return min(
        _distance_to_segment(first, third, fourth),
        _distance_to_segment(second, third, fourth),
        _distance_to_segment(third, first, second),
        _distance_to_segment(fourth, first, second),
    )


def _polygon_clearance(first: list[Point], second: list[Point]) -> float:
    if any(_point_in_polygon(point, second) for point in first) or any(
        _point_in_polygon(point, first) for point in second
    ):
        return -_EPSILON
    return min(
        _segment_distance(a, b, c, d) for a, b in _edges(first) for c, d in _edges(second)
    )


def _same_point(first: Point, second: Point) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) <= _EPSILON


def _full_shared_edges(first: list[Point], second: list[Point]) -> list[tuple[int, int]]:
    """Return only complete, endpoint-matched common edges.

    A partial collinear overlap is not a legal initial hinge boundary.  It leaves
    an extra boundary contact and cannot define the single transition channel
    specified by the general task contract.
    """

    matches: list[tuple[int, int]] = []
    for first_index, (start_a, end_a) in enumerate(_edges(first)):
        for second_index, (start_b, end_b) in enumerate(_edges(second)):
            if (_same_point(start_a, start_b) and _same_point(end_a, end_b)) or (
                _same_point(start_a, end_b) and _same_point(end_a, start_b)
            ):
                matches.append((first_index, second_index))
    return matches


def _polygons_have_other_contact(
    first: list[Point], second: list[Point], shared: tuple[int, int]
) -> bool:
    shared_endpoints = _edges(first)[shared[0]]
    for first_index, (start_a, end_a) in enumerate(_edges(first)):
        for second_index, (start_b, end_b) in enumerate(_edges(second)):
            if (first_index, second_index) == shared:
                continue
            if _segment_distance(start_a, end_a, start_b, end_b) <= _EPSILON:
                contact_pairs = (
                    (start_a, start_b),
                    (start_a, end_b),
                    (end_a, start_b),
                    (end_a, end_b),
                )
                if any(
                    _same_point(left, right)
                    and any(_same_point(left, endpoint) for endpoint in shared_endpoints)
                    for left, right in contact_pairs
                ):
                    continue
                return True
    return False


def _is_simple_polygon(polygon: list[Point]) -> bool:
    edges = _edges(polygon)
    if any(hypot(end[0] - start[0], end[1] - start[1]) <= _EPSILON for start, end in edges):
        return False
    for first_index, (start_a, end_a) in enumerate(edges):
        for second_index, (start_b, end_b) in enumerate(
            edges[first_index + 1 :], first_index + 1
        ):
            if (first_index + 1) % len(edges) == second_index or (second_index + 1) % len(
                edges
            ) == first_index:
                continue
            if _segment_distance(start_a, end_a, start_b, end_b) <= _EPSILON:
                return False
    return True


def _polygon_interior_overlap(first: list[Point], second: list[Point]) -> bool:
    return any(_point_in_polygon(point, second) for point in first) or any(
        _point_in_polygon(point, first) for point in second
    )


def _validate_initial_wings(
    fixed_wing: list[Point], moving_initial: list[Point]
) -> tuple[set[int], set[int]]:
    if not _is_simple_polygon(fixed_wing) or not _is_simple_polygon(moving_initial):
        raise ValueError("fixed and moving wings must be simple polygons with nonzero edges")
    matches = _full_shared_edges(fixed_wing, moving_initial)
    if len(matches) != 1:
        raise ValueError("fixed and moving wings must share exactly one complete edge")
    shared = matches[0]
    if _polygon_interior_overlap(fixed_wing, moving_initial):
        raise ValueError("fixed and moving wing interiors overlap at the initial pose")
    if _polygons_have_other_contact(fixed_wing, moving_initial, shared):
        raise ValueError(
            "fixed and moving wings have a boundary contact outside their common edge"
        )
    return {shared[0]}, {shared[1]}


def _interior_points(polygon: list[Point], gap: float) -> list[Point]:
    min_x, max_x = min(point[0] for point in polygon), max(point[0] for point in polygon)
    min_y, max_y = min(point[1] for point in polygon), max(point[1] for point in polygon)
    candidates: list[Point] = []
    centroid = (
        sum(point[0] for point in polygon) / len(polygon),
        sum(point[1] for point in polygon) / len(polygon),
    )
    for point in (
        [centroid]
        + [
            (min_x + (max_x - min_x) * x_fraction, min_y + (max_y - min_y) * y_fraction)
            for x_fraction in (0.1, 0.5, 0.9)
            for y_fraction in (0.1, 0.5, 0.9)
        ]
        + [
            (min_x + (max_x - min_x) * x_fraction, min_y + (max_y - min_y) * y_fraction)
            for x_fraction in (0.2, 0.4, 0.6, 0.8)
            for y_fraction in (0.2, 0.4, 0.6, 0.8)
        ]
    ):
        if _point_in_polygon(point, polygon) and _boundary_distance(point, polygon) > gap:
            if all(
                hypot(point[0] - prior[0], point[1] - prior[1]) > gap for prior in candidates
            ):
                candidates.append(point)
    # A compact, spatially distributed seed set keeps the deterministic scan
    # practical while avoiding the old one-sided grid bias.
    return candidates[:11]


def _circle_intersection(
    first: Point, first_radius: float, second: Point, second_radius: float, previous: Point
) -> Point | None:
    dx, dy = second[0] - first[0], second[1] - first[1]
    distance = hypot(dx, dy)
    if (
        distance <= _EPSILON
        or distance > first_radius + second_radius
        or distance < abs(first_radius - second_radius)
    ):
        return None
    along = (
        first_radius * first_radius - second_radius * second_radius + distance * distance
    ) / (2 * distance)
    height_squared = first_radius * first_radius - along * along
    if height_squared < -_EPSILON:
        return None
    height = max(0.0, height_squared) ** 0.5
    midpoint = (first[0] + along * dx / distance, first[1] + along * dy / distance)
    choices = (
        (midpoint[0] - height * dy / distance, midpoint[1] + height * dx / distance),
        (midpoint[0] + height * dy / distance, midpoint[1] - height * dx / distance),
    )
    return min(choices, key=lambda point: hypot(point[0] - previous[0], point[1] - previous[1]))


@dataclass(frozen=True)
class _Candidate:
    a: Point
    b: Point
    c: Point
    d: Point
    min_clearance: float
    min_curve_clearance: float
    terminal_error: float
    curve_deviation: float

    @property
    def score(self) -> float:
        return (
            self.terminal_error
            - min(0.25, min(self.min_clearance, self.min_curve_clearance)) * 0.1
        )


def _world_wing(
    local_wing: list[Point], local_b: Point, local_c: Point, current_b: Point, current_c: Point
) -> list[Point]:
    local_heading = atan2(local_c[1] - local_b[1], local_c[0] - local_b[0])
    current_heading = atan2(current_c[1] - current_b[1], current_c[0] - current_b[0])
    rotation = (current_heading - local_heading) * 180 / pi
    return [
        (
            current_b[0] + _rotate((point[0] - local_b[0], point[1] - local_b[1]), rotation)[0],
            current_b[1] + _rotate((point[0] - local_b[0], point[1] - local_b[1]), rotation)[1],
        )
        for point in local_wing
    ]


def _to_local(point: Point, pose: Mapping[str, Any]) -> Point:
    translation = _point(pose.get("translation"))
    return _rotate(
        (point[0] - translation[0], point[1] - translation[1]),
        -_q_angle_degrees(pose.get("rotation_q")),
    )


def _quadratic_bezier(start: Point, end: Point, deviation: float) -> list[Point]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length <= _EPSILON:
        return [start, end]
    control = (
        (start[0] + end[0]) / 2 - deviation * dy / length,
        (start[1] + end[1]) / 2 + deviation * dx / length,
    )
    return [
        (
            (1 - ratio) ** 2 * start[0]
            + 2 * (1 - ratio) * ratio * control[0]
            + ratio**2 * end[0],
            (1 - ratio) ** 2 * start[1]
            + 2 * (1 - ratio) * ratio * control[1]
            + ratio**2 * end[1],
        )
        for ratio in (sample / _CURVE_SAMPLES for sample in range(_CURVE_SAMPLES + 1))
    ]


def _curve_length(points: list[Point]) -> float:
    return sum(
        hypot(end[0] - start[0], end[1] - start[1])
        for start, end in zip(points, points[1:], strict=True)
    )


def _quadratic_min_radius(points: list[Point]) -> float:
    """Conservatively estimate the minimum curvature radius of a quadratic.

    The exact quadratic curvature is smooth on ``[0, 1]``.  Evaluating the
    endpoints and midpoint is intentionally conservative for the bounded
    generator: it rejects clearly tight bends while leaving the rigorous
    continuous manufacturing verifier as a separate future stage.
    """
    if len(points) < 3:
        return float("inf")
    minimum = float("inf")
    for first, current, last in zip(points, points[1:], points[2:], strict=False):
        tangent_a = (current[0] - first[0], current[1] - first[1])
        tangent_b = (last[0] - current[0], last[1] - current[1])
        chord = hypot(last[0] - first[0], last[1] - first[1])
        cross = abs(tangent_a[0] * tangent_b[1] - tangent_a[1] * tangent_b[0])
        speed = hypot(*tangent_a) + hypot(*tangent_b)
        if cross > _EPSILON and speed > _EPSILON:
            # Circumradius of the local three-point osculating triangle.
            minimum = min(minimum, hypot(*tangent_a) * hypot(*tangent_b) * chord / (2.0 * cross))
    return minimum


def _manufacturing_rejection(
    links: list[tuple[float, list[Point]]],
    constraints: Mapping[str, Any] | None,
) -> str | None:
    """Return a stable reason code when a candidate violates a requested limit."""
    if not constraints:
        return None
    lengths = [length for length, _ in links]
    minimum = constraints.get("minimum_link_length")
    maximum = constraints.get("maximum_link_length")
    spacing = constraints.get("minimum_hinge_spacing")
    radius = constraints.get("minimum_curve_radius")
    extent = constraints.get("maximum_envelope_extent")
    if minimum is not None and min(lengths) < _number(minimum) - _EPSILON:
        return "MANUFACTURING_MINIMUM_LINK_LENGTH"
    if maximum is not None and max(lengths) > _number(maximum) + _EPSILON:
        return "MANUFACTURING_MAXIMUM_LINK_LENGTH"
    if spacing is not None:
        hinge_points = [points[0] for _, points in links] + [links[-1][1][-1]]
        required = _number(spacing)
        if any(
            hypot(first[0] - second[0], first[1] - second[1]) < required - _EPSILON
            for index, first in enumerate(hinge_points)
            for second in hinge_points[index + 1 :]
        ):
            return "MANUFACTURING_MINIMUM_HINGE_SPACING"
    if radius is not None:
        required = _number(radius)
        if any(_quadratic_min_radius(points) < required - _EPSILON for _, points in links):
            return "MANUFACTURING_MINIMUM_CURVE_RADIUS"
    if extent is not None:
        all_points = [point for _, curve in links for point in curve]
        span = max(
            max(point[0] for point in all_points) - min(point[0] for point in all_points),
            max(point[1] for point in all_points) - min(point[1] for point in all_points),
        )
        if span > _number(extent) + _EPSILON:
            return "MANUFACTURING_MAXIMUM_ENVELOPE_EXTENT"
    return None


def _manufacturing_checks(
    links: list[tuple[float, list[Point]]],
    constraints: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return measured values and margins for the bounded manufacturing screen."""
    if not constraints:
        return []
    lengths = [length for length, _ in links]
    hinge_points = [points[0] for _, points in links] + [links[-1][1][-1]]
    all_points = [point for _, curve in links for point in curve]
    span = max(
        max(point[0] for point in all_points) - min(point[0] for point in all_points),
        max(point[1] for point in all_points) - min(point[1] for point in all_points),
    )
    minimum_spacing = min(
        (hypot(a[0] - b[0], a[1] - b[1])
         for index, a in enumerate(hinge_points)
         for b in hinge_points[index + 1:]),
        default=float("inf"),
    )
    minimum_radius = min((_quadratic_min_radius(curve) for _, curve in links), default=float("inf"))
    records: list[dict[str, Any]] = []
    definitions = (
        ("minimum_link_length", min(lengths), "MINIMUM_LINK_LENGTH"),
        ("maximum_link_length", max(lengths), "MAXIMUM_LINK_LENGTH"),
        ("minimum_hinge_spacing", minimum_spacing, "MINIMUM_HINGE_SPACING"),
        ("minimum_curve_radius", minimum_radius, "MINIMUM_CURVE_RADIUS"),
        ("maximum_envelope_extent", span, "MAXIMUM_ENVELOPE_EXTENT"),
    )
    for key, measured, suffix in definitions:
        if key not in constraints:
            continue
        required = _number(constraints[key])
        lower_bound = key in {"minimum_link_length", "minimum_hinge_spacing", "minimum_curve_radius"}
        margin = measured - required if lower_bound else required - measured
        records.append({
            "constraint": key,
            "status": "PASS" if margin >= -_EPSILON else "FAIL",
            "required": required,
            "measured": measured,
            "margin": margin,
            "reason_code": f"MANUFACTURING_{suffix}" if margin < -_EPSILON else None,
            "evidence_scope": "DISCRETE_INITIAL_AND_SAMPLED_POSES",
        })
    return records


def _curve_boundary_clearance(
    curves: list[list[Point]],
    fixed_wing: list[Point],
    moving_wing: list[Point],
    fixed_passages: set[int],
    moving_passages: set[int],
) -> float:
    distances: list[float] = []
    for curve in curves:
        for point in curve:
            distances.extend(
                _distance_to_segment(point, start, end)
                for index, (start, end) in enumerate(_edges(fixed_wing))
                if index not in fixed_passages
            )
            distances.extend(
                _distance_to_segment(point, start, end)
                for index, (start, end) in enumerate(_edges(moving_wing))
                if index not in moving_passages
            )
    return min(distances) if distances else float("inf")


def _polygon_contains_polygon(container: list[Point], inner: list[Point], gap: float) -> bool:
    return all(
        _point_in_polygon(point, container) and _boundary_distance(point, container) > gap
        for point in inner
    )


def _zone_points(zone: list[Point], owner_wing: list[Point], gap: float) -> list[Point]:
    if not _polygon_contains_polygon(owner_wing, zone, gap):
        raise ValueError(
            "installation zone must lie inside its owner wing with the requested edge margin"
        )
    return _interior_points(zone, gap)


KeepOut = tuple[str, list[Point] | tuple[Point, float]]


def _keep_out_geometries(task: Mapping[str, Any]) -> list[KeepOut]:
    records = task.get("keep_out_zones", [])
    if not isinstance(records, list):
        raise ValueError("keep_out_zones must be a list")
    keep_outs: list[KeepOut] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("keep-out zone must be an object")
        geometry = record.get("geometry", record)
        if not isinstance(geometry, Mapping):
            raise ValueError("keep-out geometry must be an object")
        if geometry.get("type") == "POLYGON":
            keep_outs.append(("POLYGON", _polygon(record)))
            continue
        if geometry.get("type") == "DISK":
            center = _point(geometry.get("center"))
            radius = _number(geometry.get("radius"))
            if radius <= 0:
                raise ValueError("keep-out disk radius must be positive")
            keep_outs.append(("DISK", (center, radius)))
            continue
        raise ValueError("keep-out geometry must be a polygon or disk")
    return keep_outs


def _curve_keep_out_clearance(curves: list[list[Point]], keep_outs: list[KeepOut]) -> float:
    if not keep_outs:
        return float("inf")
    minimum = float("inf")
    for curve in curves:
        for point in curve:
            for kind, geometry in keep_outs:
                if kind == "DISK":
                    center, radius = geometry  # type: ignore[misc]
                    minimum = min(
                        minimum, hypot(point[0] - center[0], point[1] - center[1]) - radius
                    )
                else:
                    polygon = geometry  # type: ignore[assignment]
                    if _point_in_polygon(point, polygon):
                        return -_EPSILON
                    minimum = min(minimum, _boundary_distance(point, polygon))
    return minimum


def _evaluate_candidate(
    a: Point,
    b: Point,
    c: Point,
    d: Point,
    fixed_wing: list[Point],
    moving_local: list[Point],
    pose: Mapping[str, Any],
    target_sweep: float,
    gap: float,
    fixed_passages: set[int],
    moving_passages: set[int],
    curve_deviation: float,
    keep_outs: list[KeepOut],
    manufacturing_constraints: Mapping[str, Any] | None = None,
) -> _Candidate | None:
    input_length, coupler_length, output_length = (
        hypot(b[0] - a[0], b[1] - a[1]),
        hypot(c[0] - b[0], c[1] - b[1]),
        hypot(d[0] - c[0], d[1] - c[1]),
    )
    if (
        min(input_length, coupler_length, output_length, hypot(d[0] - a[0], d[1] - a[1]))
        <= 2 * gap
    ):
        return None
    curves_at_initial = [
        _quadratic_bezier(a, b, curve_deviation),
        _quadratic_bezier(b, c, -curve_deviation),
        _quadratic_bezier(d, c, curve_deviation),
    ]
    manufacturing_reason = _manufacturing_rejection(
        [
            (input_length, curves_at_initial[0]),
            (coupler_length, curves_at_initial[1]),
            (output_length, curves_at_initial[2]),
        ],
        manufacturing_constraints,
    )
    if manufacturing_reason is not None:
        return None
    input_heading = atan2(b[1] - a[1], b[0] - a[0])
    local_b, local_c = _to_local(b, pose), _to_local(c, pose)
    initial_heading = atan2(c[1] - b[1], c[0] - b[0])
    previous_c = c
    minimum = float("inf")
    curve_minimum = float("inf")
    terminal_heading = initial_heading
    for sample in range(_SAMPLES + 1):
        progress = sample / _SAMPLES
        angle = input_heading + target_sweep * progress * pi / 180
        current_b = (a[0] + input_length * cos(angle), a[1] + input_length * sin(angle))
        current_c = _circle_intersection(
            current_b, coupler_length, d, output_length, previous_c
        )
        if current_c is None:
            return None
        previous_c = current_c
        moving_wing = _world_wing(moving_local, local_b, local_c, current_b, current_c)
        clearance = _polygon_clearance(fixed_wing, moving_wing)
        if sample and clearance <= gap:
            return None
        if sample:
            minimum = min(minimum, clearance)
        curves = [
            _quadratic_bezier(a, current_b, curve_deviation),
            _quadratic_bezier(current_b, current_c, -curve_deviation),
            _quadratic_bezier(d, current_c, curve_deviation),
        ]
        if _manufacturing_rejection(
            [
                (input_length, curves[0]),
                (coupler_length, curves[1]),
                (output_length, curves[2]),
            ],
            manufacturing_constraints,
        ) is not None:
            return None
        curve_clearance = _curve_boundary_clearance(
            curves,
            fixed_wing,
            moving_wing,
            fixed_passages,
            moving_passages,
        )
        if curve_clearance <= gap:
            return None
        if (
            _curve_keep_out_clearance(
                curves,
                keep_outs,
            )
            <= gap
        ):
            return None
        curve_minimum = min(curve_minimum, curve_clearance)
        terminal_heading = atan2(current_c[1] - current_b[1], current_c[0] - current_b[0])
    terminal_rotation = (terminal_heading - initial_heading) * 180 / pi
    return _Candidate(
        a,
        b,
        c,
        d,
        minimum,
        curve_minimum,
        abs(terminal_rotation - target_sweep),
        curve_deviation,
    )


def _point_text(point: Point) -> list[str]:
    return [f"{point[0]:.6g}", f"{point[1]:.6g}"]


def _candidate_raw_record(
    candidate: _Candidate,
    fixed_wing: list[Point],
    moving_local: list[Point],
    pose: Mapping[str, Any],
    target_sweep: float,
    terminal_tolerance: float,
    curves: Mapping[str, list[Point]],
    lengths: Mapping[str, float],
    manufacturing_constraints: Mapping[str, Any] | None,
) -> dict[str, Any]:
    local_b, local_c = _to_local(candidate.b, pose), _to_local(candidate.c, pose)
    return {
        "state": "PRELIMINARY",
        "is_feasible": False,
        "reason": "Generated a curved-link four-bar candidate.",
        "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
        "checks": {
            "common_edge": "PASS",
            "initial_joint_locations": "PASS",
            "wing_clearance_samples": "PASS",
            "manufacturing_constraints": "PASS" if manufacturing_constraints else "NOT_REQUESTED",
        },
        "mechanism_summary": {
            "type": "generic planar 4R exploratory candidate",
            "active_member": "input-link",
            "actuated_joint": "A",
            "links": [
                {
                    "link_id": link_id,
                    "role": role,
                    "length": f"{lengths[link_id]:.6g}",
                    "geometry": {
                        "type": "QUADRATIC_BEZIER",
                        "centerline_initial": [_point_text(point) for point in curves[link_id]],
                    },
                }
                for link_id, role in (("input-link", "INPUT"), ("coupler-link", "COUPLER"), ("output-link", "OUTPUT"))
            ],
            "motion": {
                "input_sweep_degrees": target_sweep,
                "initial_joints": {name: _point_text(point) for name, point in (("A", candidate.a), ("B", candidate.b), ("C", candidate.c), ("D", candidate.d))},
                "moving_attachment_local": {"B": _point_text(local_b), "C": _point_text(local_c)},
            },
        },
        "metrics": {
            "minimum_sampled_wing_clearance": f"{candidate.min_clearance:.6g}",
            "minimum_sampled_curve_clearance": f"{candidate.min_curve_clearance:.6g}",
            "terminal_fold_angle_error_degrees": f"{candidate.terminal_error:.6g}",
            "terminal_fold_angle_tolerance_degrees": f"{terminal_tolerance:.6g}",
            "motion_samples": _SAMPLES,
        },
        "manufacturing_checks": _manufacturing_checks(
            [(lengths["input-link"], curves["input-link"]), (lengths["coupler-link"], curves["coupler-link"]), (lengths["output-link"], curves["output-link"])],
            manufacturing_constraints,
        ),
    }


def synthesize_generic_fourbar_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Generate a numerically screened 4R candidate without safety authority."""

    try:
        fixed_wing = _polygon(task.get("fixed_wing"))
        moving_record = task.get("moving_wing")
        if not isinstance(moving_record, Mapping):
            raise ValueError("moving_wing must be an object")
        moving_local = _polygon(moving_record)
        pose = moving_record.get("initial_pose_in_world")
        if not isinstance(pose, Mapping):
            raise ValueError("moving wing needs an initial pose")
        moving_initial = [_moving_to_world(point, pose) for point in moving_local]
        zones = task.get("installation_zones")
        if not isinstance(zones, list):
            raise ValueError("two installation zones are required")
        fixed_zone_records = [
            zone
            for zone in zones
            if isinstance(zone, Mapping) and zone.get("owner") == "FIXED_WING"
        ]
        moving_zone_records = [
            zone
            for zone in zones
            if isinstance(zone, Mapping) and zone.get("owner") == "MOVING_WING"
        ]
        if len(fixed_zone_records) != 1 or len(moving_zone_records) != 1:
            raise ValueError(
                "exactly one fixed-wing and one moving-wing installation zone are required"
            )
        fixed_zone_record = fixed_zone_records[0]
        moving_zone_record = moving_zone_records[0]
        if fixed_zone_record.get("coordinate_frame_id", "world") != "world":
            raise ValueError("fixed-wing installation zone must use the world coordinate frame")
        if (
            moving_zone_record.get("coordinate_frame_id", "moving-wing-local")
            != "moving-wing-local"
        ):
            raise ValueError(
                "moving-wing installation zone must use the moving-wing-local coordinate frame"
            )
        fixed_zone = _polygon(fixed_zone_record)
        moving_zone = [_moving_to_world(point, pose) for point in _polygon(moving_zone_record)]
        gap = _number(task.get("minimum_gap", "0"))
        if gap < 0:
            raise ValueError("minimum_gap must be nonnegative")
        keep_outs = _keep_out_geometries(task)
        manufacturing_constraints = task.get("manufacturing_constraints", {})
        if not isinstance(manufacturing_constraints, Mapping):
            raise ValueError("manufacturing_constraints must be an object")
        angle = task.get("angle_requirement")
        if not isinstance(angle, Mapping):
            raise ValueError("angle_requirement must be an object")
        target_sweep = _q_angle_degrees(angle.get("terminal_rotation_q")) - _q_angle_degrees(
            angle.get("initial_rotation_q")
        )
    except (KeyError, TypeError, ValueError, StopIteration) as error:
        return {
            "state": "INVALID",
            "is_feasible": False,
            "reason": f"Invalid four-bar input ({error}).",
            "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
        }

    try:
        fixed_passages, moving_passages = _validate_initial_wings(fixed_wing, moving_initial)
        fixed_points = _zone_points(fixed_zone, fixed_wing, gap)
        moving_points = _zone_points(moving_zone, moving_initial, gap)
    except ValueError as error:
        return {
            "state": "INVALID",
            "is_feasible": False,
            "reason": f"Invalid four-bar input ({error}).",
            "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
        }
    if (
        task.get("boundary_contact_policy", "PROHIBIT_ALL_BOUNDARY_CONTACT")
        == "PROHIBIT_ALL_BOUNDARY_CONTACT"
    ):
        return {
            "state": "NO_CANDIDATE",
            "is_feasible": False,
            "reason": (
                "The two closed wing regions share an edge and all joints lie strictly inside their respective regions. "
                "A straight or curved link connecting the regions must cross at least one wing boundary."
            ),
            "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
            "checks": {
                "common_edge": "PASS",
                "initial_joint_locations": "REQUESTED_STRICT_INTERIOR",
                "wing_clearance_samples": "NOT_RUN",
                "mechanism_to_boundary": "TOPOLOGICALLY_INCOMPATIBLE",
            },
            "next_required_model_input": "designated_common_edge_opening_or_permitted_attachment_passage",
        }
    if len(fixed_points) < 2 or len(moving_points) < 2:
        return {
            "state": "NO_CANDIDATE",
            "is_feasible": False,
            "reason": "Each installation region requires at least two interior joint sites that meet the boundary clearance.",
            "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
        }

    design_bounds = task.get("design_bounds")
    maximum_deviation = 0.25
    if isinstance(design_bounds, Mapping):
        try:
            maximum_deviation = max(
                gap * 2, _number(design_bounds.get("maximum_curve_deviation", "1/4"))
            )
        except (TypeError, ValueError):
            pass
    candidate_limit = 8
    if isinstance(task.get("maximum_candidates"), (int, float, str)):
        try:
            candidate_limit = max(1, min(100, int(task["maximum_candidates"])))
        except (TypeError, ValueError):
            pass
    candidate_pool: list[_Candidate] = []
    rejection_counts: dict[str, int] = {}
    for a in fixed_points:
        for d in fixed_points:
            if hypot(a[0] - d[0], a[1] - d[1]) <= 2 * gap:
                continue
            for b in moving_points:
                for c in moving_points:
                    if hypot(b[0] - c[0], b[1] - c[1]) <= 2 * gap:
                        continue
                    chord_limit = (
                        min(
                            hypot(b[0] - a[0], b[1] - a[1]),
                            hypot(c[0] - b[0], c[1] - b[1]),
                            hypot(d[0] - c[0], d[1] - c[1]),
                        )
                        / 3
                    )
                    for deviation in (
                        -min(maximum_deviation, chord_limit),
                        min(maximum_deviation, chord_limit),
                    ):
                        candidate = _evaluate_candidate(
                            a,
                            b,
                            c,
                            d,
                            fixed_wing,
                            moving_local,
                            pose,
                            target_sweep,
                            gap,
                            fixed_passages,
                            moving_passages,
                            deviation,
                            keep_outs,
                            manufacturing_constraints,
                        )
                        if candidate is not None:
                            # Keep a small deterministic population; dimensional
                            # synthesis can then rank alternatives instead of
                            # silently discarding every non-best geometry.
                            key = (
                                round(candidate.a[0], 9), round(candidate.a[1], 9),
                                round(candidate.b[0], 9), round(candidate.b[1], 9),
                                round(candidate.c[0], 9), round(candidate.c[1], 9),
                                round(candidate.d[0], 9), round(candidate.d[1], 9),
                                round(candidate.curve_deviation, 9),
                            )
                            if not any(
                                key == (
                                    round(existing.a[0], 9), round(existing.a[1], 9),
                                    round(existing.b[0], 9), round(existing.b[1], 9),
                                    round(existing.c[0], 9), round(existing.c[1], 9),
                                    round(existing.d[0], 9), round(existing.d[1], 9),
                                    round(existing.curve_deviation, 9),
                                )
                                for existing in candidate_pool
                            ):
                                candidate_pool.append(candidate)
                        else:
                            rejection_counts["SEARCHED_GEOMETRY_REJECTED"] = (
                                rejection_counts.get("SEARCHED_GEOMETRY_REJECTED", 0) + 1
                            )
    candidate_pool.sort(
        key=lambda item: (
            item.score,
            round(item.terminal_error, 9),
            round(item.a[0], 9), round(item.a[1], 9),
            round(item.b[0], 9), round(item.b[1], 9),
            round(item.c[0], 9), round(item.c[1], 9),
            round(item.d[0], 9), round(item.d[1], 9),
            round(item.curve_deviation, 9),
        )
    )
    candidate_pool = candidate_pool[:candidate_limit]
    best = candidate_pool[0] if candidate_pool else None
    terminal_tolerance = _DEFAULT_TERMINAL_TOLERANCE_DEGREES
    if isinstance(angle.get("terminal_tolerance_degrees"), (str, int, float)):
        terminal_tolerance = _number(angle["terminal_tolerance_degrees"])
    if best is None or best.terminal_error > terminal_tolerance:
        return {
            "state": "NO_CANDIDATE",
            "is_feasible": False,
            "reason": "No sampled four-bar candidate meets the wing clearance for the specified installation regions and fold angle.",
            "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
            "checks": {
                "common_edge": "PASS",
                "initial_joint_locations": "PASS",
                "wing_clearance_samples": "FAIL",
                "manufacturing_constraints": (
                    "FAIL"
                    if manufacturing_constraints
                    else "NOT_REQUESTED"
                ),
            },
            "failure_reasons": [
                "MANUFACTURING_CONSTRAINTS_REJECTED"
                if manufacturing_constraints
                else "SEARCH_BUDGET_EXHAUSTED",
                *sorted(rejection_counts),
            ],
            "failure_summary": {
                "searched_geometry_count": sum(rejection_counts.values()),
                "rejection_counts": rejection_counts,
                "evidence_scope": "FINITE_DISCRETE_SEARCH",
            },
        }

    curves = {
        "input-link": _quadratic_bezier(best.a, best.b, best.curve_deviation),
        "coupler-link": _quadratic_bezier(best.b, best.c, -best.curve_deviation),
        "output-link": _quadratic_bezier(best.d, best.c, best.curve_deviation),
    }
    lengths = {
        "input-link": _curve_length(curves["input-link"]),
        "coupler-link": _curve_length(curves["coupler-link"]),
        "output-link": _curve_length(curves["output-link"]),
        "ground-link": hypot(best.d[0] - best.a[0], best.d[1] - best.a[1]),
    }
    local_b, local_c = _to_local(best.b, pose), _to_local(best.c, pose)
    result = {
        "state": "PRELIMINARY",
        "is_feasible": False,
        "reason": "Generated a curved-link four-bar candidate with wing and link clearance at the sampled poses.",
        "scope_limit": "GENERIC_2D_4R_EXPLORATION_NOT_A_SAFETY_PROOF",
        "checks": {
            "common_edge": "PASS",
            "initial_joint_locations": "PASS",
            "installation_zone_containment": "PASS",
            "wing_clearance_samples": "PASS",
            "mechanism_to_boundary_samples": "PASS",
            "keep_out_samples": "PASS",
            "terminal_fold_angle_samples": "PASS",
            "permitted_boundary_passage": "COMMON_EDGE_ONLY",
            "manufacturing_constraints": "PASS" if manufacturing_constraints else "NOT_REQUESTED",
        },
        "mechanism_summary": {
            "type": "generic planar 4R exploratory candidate",
            "active_member": "input-link",
            "actuated_joint": "A",
            "initial_hinges": [
                {"joint_id": "A", "fixed_point": _point_text(best.a)},
                {"joint_id": "B", "initial_point": _point_text(best.b)},
                {"joint_id": "C", "initial_point": _point_text(best.c)},
                {"joint_id": "D", "fixed_point": _point_text(best.d)},
            ],
            "links": [
                {
                    "link_id": "ground-link",
                    "role": "GROUND",
                    "length": f"{lengths['ground-link']:.6g}",
                    "geometry": {
                        "type": "STRAIGHT",
                        "endpoints": [_point_text(best.a), _point_text(best.d)],
                    },
                },
                *[
                    {
                        "link_id": link_id,
                        "role": role,
                        "length": f"{lengths[link_id]:.6g}",
                        "geometry": {
                            "type": "QUADRATIC_BEZIER",
                            "centerline_initial": [
                                _point_text(point) for point in curves[link_id]
                            ],
                            "maximum_normal_deviation": f"{abs(best.curve_deviation):.6g}",
                        },
                    }
                    for link_id, role in (
                        ("input-link", "INPUT"),
                        ("coupler-link", "COUPLER"),
                        ("output-link", "OUTPUT"),
                    )
                ],
            ],
            "motion": {
                "input_sweep_degrees": target_sweep,
                "initial_joints": {
                    "A": _point_text(best.a),
                    "B": _point_text(best.b),
                    "C": _point_text(best.c),
                    "D": _point_text(best.d),
                },
                "moving_attachment_local": {
                    "B": _point_text(local_b),
                    "C": _point_text(local_c),
                },
            },
        },
        "metrics": {
            "minimum_sampled_wing_clearance": f"{best.min_clearance:.6g}",
            "minimum_sampled_curve_clearance": f"{best.min_curve_clearance:.6g}",
            "terminal_fold_angle_error_degrees": f"{best.terminal_error:.6g}",
            "terminal_fold_angle_tolerance_degrees": f"{terminal_tolerance:.6g}",
            "motion_samples": _SAMPLES,
        },
        "manufacturing_checks": _manufacturing_checks(
            [
                (lengths["input-link"], curves["input-link"]),
                (lengths["coupler-link"], curves["coupler-link"]),
                (lengths["output-link"], curves["output-link"]),
            ],
            manufacturing_constraints,
        ),
    }
    result["candidates"] = []
    for rank, alternate in enumerate(candidate_pool, start=1):
        if alternate is best:
            best_record = dict(result)
            best_record.pop("candidates", None)
            best_record["selection_rank"] = rank
            best_record["recommended"] = rank == 1
            result["candidates"].append(best_record)
            continue
        alternate_curves = {
            "input-link": _quadratic_bezier(alternate.a, alternate.b, alternate.curve_deviation),
            "coupler-link": _quadratic_bezier(alternate.b, alternate.c, -alternate.curve_deviation),
            "output-link": _quadratic_bezier(alternate.d, alternate.c, alternate.curve_deviation),
        }
        alternate_lengths = {
            "input-link": _curve_length(alternate_curves["input-link"]),
            "coupler-link": _curve_length(alternate_curves["coupler-link"]),
            "output-link": _curve_length(alternate_curves["output-link"]),
            "ground-link": hypot(alternate.d[0] - alternate.a[0], alternate.d[1] - alternate.a[1]),
        }
        alternate_result = _candidate_raw_record(
            alternate, fixed_wing, moving_local, pose, target_sweep,
            terminal_tolerance, alternate_curves, alternate_lengths,
            manufacturing_constraints,
        )
        alternate_result["selection_rank"] = rank
        alternate_result["recommended"] = rank == 1
        result["candidates"].append(alternate_result)
    return result
