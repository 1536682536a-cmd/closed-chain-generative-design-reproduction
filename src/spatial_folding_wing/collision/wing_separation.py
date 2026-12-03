"""Public semantics for the fixed-wing/moving-wing boundary contract.

This module intentionally concerns only wing regions.  It accepts no link or
joint identifiers, so mechanical-link collision exemptions cannot weaken the
wing-to-wing requirement.  A finite set of motion samples can witness an
unsafe pose, but cannot certify the open intervals between samples.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import atan2, ceil, cos, floor, hypot, isfinite, pi, sin, sqrt

Point = tuple[float, float]
Edge = tuple[Point, Point]
Polygon = tuple[Point, ...]


class WingSeparationStatus(StrEnum):
    """Verdict for a wing-separation query."""

    SAFE = "SAFE"
    UNSAFE = "UNSAFE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class WingSeparationResult:
    """Result of checking one wing pose at a known time."""

    status: WingSeparationStatus
    time: float
    minimum_clearance: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class WingMotionSample:
    """A moving-wing boundary expressed in the fixed wing's world frame."""

    time: float
    moving_boundary: Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class SampledWingSeparationResult:
    """A sampled-motion result which never upgrades sampling to a proof."""

    status: WingSeparationStatus
    checks: tuple[WingSeparationResult, ...]
    minimum_positive_clearance: float | None
    reason: str


class WingIntervalStatus(StrEnum):
    """Conservative interval outcome for a prescribed rigid-wing trace."""

    CLEAR_UNDER_RIGID_ROTATION_BOUND = "CLEAR_UNDER_RIGID_ROTATION_BOUND"
    BOUND_NOT_SEPARATED = "BOUND_NOT_SEPARATED"
    UNSAFE_SAMPLE = "UNSAFE_SAMPLE"
    UNKNOWN = "UNKNOWN"
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class WingIntervalWitness:
    """A conservative lower-bound witness for one wing-motion interval."""

    interval_index: int
    start_time: float
    end_time: float
    lower_bound_clearance: float


@dataclass(frozen=True, slots=True)
class WingIntervalResult:
    """Evidence for rigid rotation arcs between supplied wing poses.

    A clear result proves separation only for the explicitly stated
    rigid-rotation/linear-translation interpolation model.  Overlapping
    bounds are deliberately reported as non-separated rather than as a
    physical collision, because an axis-aligned bound cannot decide the
    exact polygon distance.
    """

    status: WingIntervalStatus
    required_clearance: float
    global_witness: WingIntervalWitness | None
    interval_witnesses: tuple[WingIntervalWitness, ...]
    sample_checks: tuple[WingSeparationResult, ...]
    interpolation_model: str
    reason: str
    continuous_proof: str = "NOT_PROVEN"


def check_wing_separation_at_time(
    fixed_boundary: Sequence[Sequence[float]],
    moving_boundary: Sequence[Sequence[float]],
    *,
    time: float,
    required_clearance: float,
    initial_common_edge: Sequence[Sequence[float]] | None = None,
    tolerance: float = 1e-9,
) -> WingSeparationResult:
    """Check the wing-region rule at one time.

    At exactly ``time == 0``, the regions may meet only along the declared
    full polygon edge.  At positive time, every boundary and interior contact
    is unsafe, including contact on that original edge, and the polygon
    distance must be strictly greater than ``required_clearance``.

    Invalid or unsupported geometry returns ``UNKNOWN`` rather than ``SAFE``.
    ``tolerance`` is used only when recognising declared initial geometry; it
    does not relax the positive-time clearance threshold.
    """

    if not isfinite(time) or time < 0.0:
        return _unknown(time, "TIME_MUST_BE_FINITE_AND_NONNEGATIVE")
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _unknown(time, "REQUIRED_CLEARANCE_MUST_BE_FINITE_AND_NONNEGATIVE")
    if not isfinite(tolerance) or tolerance <= 0.0:
        return _unknown(time, "TOLERANCE_MUST_BE_FINITE_AND_POSITIVE")

    fixed = _normalise_polygon(fixed_boundary)
    moving = _normalise_polygon(moving_boundary)
    if fixed is None or moving is None:
        return _unknown(time, "WING_BOUNDARY_MUST_BE_A_FINITE_SIMPLE_POLYGON")

    if time == 0.0:
        declared_edge = _normalise_edge(initial_common_edge)
        if declared_edge is None:
            return _unknown(time, "INITIAL_COMMON_EDGE_REQUIRED_AT_TIME_ZERO")
        if not _valid_initial_common_edge(fixed, moving, declared_edge, tolerance):
            return WingSeparationResult(
                WingSeparationStatus.UNSAFE,
                time,
                0.0,
                "INITIAL_COMMON_EDGE_IS_NOT_THE_SOLE_DECLARED_CONTACT",
            )
        return WingSeparationResult(
            WingSeparationStatus.SAFE,
            time,
            0.0,
            "DECLARED_INITIAL_COMMON_EDGE_ONLY",
        )

    if _regions_contact(fixed, moving, tolerance):
        return WingSeparationResult(
            WingSeparationStatus.UNSAFE,
            time,
            0.0,
            "WING_BOUNDARY_OR_INTERIOR_CONTACT_AT_POSITIVE_TIME",
        )
    clearance = _polygon_boundary_distance(fixed, moving)
    if clearance <= required_clearance:
        return WingSeparationResult(
            WingSeparationStatus.UNSAFE,
            time,
            clearance,
            "WING_CLEARANCE_NOT_STRICTLY_ABOVE_REQUIRED_MINIMUM",
        )
    return WingSeparationResult(
        WingSeparationStatus.SAFE,
        time,
        clearance,
        "WING_REGIONS_STRICTLY_SEPARATED",
    )


def check_sampled_wing_separation(
    fixed_boundary: Sequence[Sequence[float]],
    samples: Sequence[WingMotionSample],
    *,
    required_clearance: float,
    initial_common_edge: Sequence[Sequence[float]],
    tolerance: float = 1e-9,
) -> SampledWingSeparationResult:
    """Check ordered samples without claiming continuous-time safety.

    The first sample must be at ``t=0``.  A witnessed invalid or unsafe sample
    is returned as ``UNSAFE``.  When every supplied sample is individually
    safe, the result remains ``UNKNOWN`` because this function does not bound
    the unobserved time intervals.
    """

    if not samples:
        return SampledWingSeparationResult(
            WingSeparationStatus.UNKNOWN,
            (),
            None,
            "MOTION_SAMPLES_REQUIRED",
        )

    checks: list[WingSeparationResult] = []
    previous_time: float | None = None
    for index, sample in enumerate(samples):
        if not isfinite(sample.time) or sample.time < 0.0:
            return _sampled_unknown(checks, "SAMPLE_TIME_MUST_BE_FINITE_AND_NONNEGATIVE")
        if index == 0 and sample.time != 0.0:
            return _sampled_unknown(checks, "FIRST_SAMPLE_MUST_BE_TIME_ZERO")
        if previous_time is not None and sample.time <= previous_time:
            return _sampled_unknown(checks, "SAMPLE_TIMES_MUST_BE_STRICTLY_INCREASING")
        result = check_wing_separation_at_time(
            fixed_boundary,
            sample.moving_boundary,
            time=sample.time,
            required_clearance=required_clearance,
            initial_common_edge=initial_common_edge,
            tolerance=tolerance,
        )
        checks.append(result)
        if result.status is WingSeparationStatus.UNSAFE:
            return SampledWingSeparationResult(
                WingSeparationStatus.UNSAFE,
                tuple(checks),
                _minimum_positive_clearance(checks),
                "UNSAFE_SAMPLE_WITNESSED",
            )
        if result.status is WingSeparationStatus.UNKNOWN:
            return _sampled_unknown(checks, result.reason)
        previous_time = sample.time

    return SampledWingSeparationResult(
        WingSeparationStatus.UNKNOWN,
        tuple(checks),
        _minimum_positive_clearance(checks),
        "DISCRETE_SAMPLES_DO_NOT_CERTIFY_CONTINUOUS_SEPARATION",
    )


def screen_wing_motion_intervals(
    fixed_boundary: Sequence[Sequence[float]],
    samples: Sequence[WingMotionSample],
    *,
    required_clearance: float,
    initial_common_edge: Sequence[Sequence[float]],
    tolerance: float = 1e-9,
    allow_initial_contact_interval: bool = False,
) -> WingIntervalResult:
    """Screen wing intervals with a conservative rigid-motion AABB bound.

    Each adjacent pair of moving polygons must have corresponding vertices
    related by a single planar rigid transform.  Between those poses the
    transform is interpolated by rotation along the shorter endpoint arc and
    linear translation.  Every vertex is bounded over the complete arc; the
    moving polygon's swept AABB is then compared with the fixed polygon AABB.
    A separated AABB is a valid lower bound for polygon distance.  An
    overlapping AABB is *not* treated as a collision and therefore returns a
    non-authoritative ``BOUND_NOT_SEPARATED`` result.
    """

    model = "RIGID_ROTATION_ARC_LINEAR_TRANSLATION_WING_AABB_BOUND"
    if allow_initial_contact_interval:
        model += "+EXPLICIT_INITIAL_CONTACT_INTERVAL_EXEMPTION"
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _wing_interval_invalid(required_clearance, model, "REQUIRED_CLEARANCE_INVALID")
    if not isfinite(tolerance) or tolerance <= 0.0:
        return _wing_interval_invalid(required_clearance, model, "TOLERANCE_INVALID")
    if len(samples) < 2:
        return _wing_interval_invalid(
            required_clearance, model, "MOTION_SAMPLES_REQUIRE_AT_LEAST_TWO_POSES"
        )

    fixed = _normalise_polygon(fixed_boundary)
    if fixed is None:
        return _wing_interval_invalid(required_clearance, model, "FIXED_BOUNDARY_INVALID")
    checks: list[WingSeparationResult] = []
    previous_time: float | None = None
    moving_polygons: list[Polygon] = []
    for index, sample in enumerate(samples):
        if not isfinite(sample.time) or sample.time < 0.0:
            return _wing_interval_unknown(
                required_clearance,
                model,
                checks,
                "SAMPLE_TIME_MUST_BE_FINITE_AND_NONNEGATIVE",
            )
        if index == 0 and sample.time != 0.0:
            return _wing_interval_unknown(
                required_clearance, model, checks, "FIRST_SAMPLE_MUST_BE_TIME_ZERO"
            )
        if previous_time is not None and sample.time <= previous_time:
            return _wing_interval_unknown(
                required_clearance, model, checks, "SAMPLE_TIMES_MUST_BE_STRICTLY_INCREASING"
            )
        moving = _normalise_polygon(sample.moving_boundary)
        if moving is None:
            return _wing_interval_unknown(
                required_clearance, model, checks, f"SAMPLE_{index}_MOVING_BOUNDARY_INVALID"
            )
        check = check_wing_separation_at_time(
            fixed,
            moving,
            time=sample.time,
            required_clearance=required_clearance,
            initial_common_edge=initial_common_edge,
            tolerance=tolerance,
        )
        checks.append(check)
        moving_polygons.append(moving)
        if check.status is WingSeparationStatus.UNSAFE:
            return WingIntervalResult(
                WingIntervalStatus.UNSAFE_SAMPLE,
                required_clearance,
                None,
                (),
                tuple(checks),
                model,
                "UNSAFE_WING_SAMPLE_WITNESSED",
            )
        if check.status is WingSeparationStatus.UNKNOWN:
            return _wing_interval_unknown(required_clearance, model, checks, check.reason)
        previous_time = sample.time

    fixed_box = _polygon_box(fixed)
    witnesses: list[WingIntervalWitness] = []
    for index, (first, second) in enumerate(zip(moving_polygons[:-1], moving_polygons[1:], strict=True)):
        if len(first) != len(second):
            return _wing_interval_unknown(
                required_clearance,
                model,
                checks,
                f"INTERVAL_{index}_CORRESPONDING_VERTEX_COUNT_MISMATCH",
            )
        transform = _rigid_transform(first, second, tolerance)
        if transform is None:
            return _wing_interval_unknown(
                required_clearance,
                model,
                checks,
                f"INTERVAL_{index}_NOT_A_SINGLE_RIGID_TRANSFORM",
            )
        angle, translation = transform
        moving_box = _rigid_polygon_box(first, angle, translation)
        if index == 0 and allow_initial_contact_interval:
            # The declared common edge makes the t=0 endpoint intentionally
            # zero-clearance.  Callers must opt into this narrow engineering
            # transition exemption; all later intervals remain bounded.
            continue
        witnesses.append(
            WingIntervalWitness(
                index,
                float(samples[index].time),
                float(samples[index + 1].time),
                _aabb_gap(fixed_box, moving_box),
            )
        )

    if not witnesses:
        return WingIntervalResult(
            WingIntervalStatus.UNKNOWN,
            required_clearance,
            None,
            (),
            tuple(checks),
            model,
            "ALL_INTERVALS_EXEMPTED_OR_NOT_AVAILABLE",
        )
    global_witness = min(witnesses, key=lambda item: (item.lower_bound_clearance, item.interval_index))
    if global_witness.lower_bound_clearance <= required_clearance:
        return WingIntervalResult(
            WingIntervalStatus.BOUND_NOT_SEPARATED,
            required_clearance,
            global_witness,
            tuple(witnesses),
            tuple(checks),
            model,
            "RIGID_INTERVAL_AABB_BOUND_NOT_STRICTLY_ABOVE_REQUIRED_CLEARANCE",
        )
    return WingIntervalResult(
        WingIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_BOUND,
        required_clearance,
        global_witness,
        tuple(witnesses),
        tuple(checks),
        model,
        "ALL_RIGID_INTERVAL_AABB_BOUNDS_STRICTLY_ABOVE_REQUIRED_CLEARANCE",
    )


def _unknown(time: float, reason: str) -> WingSeparationResult:
    return WingSeparationResult(WingSeparationStatus.UNKNOWN, time, None, reason)


def _wing_interval_invalid(
    required_clearance: float,
    model: str,
    reason: str,
) -> WingIntervalResult:
    return WingIntervalResult(
        WingIntervalStatus.INVALID,
        required_clearance,
        None,
        (),
        (),
        model,
        reason,
    )


def _wing_interval_unknown(
    required_clearance: float,
    model: str,
    checks: Sequence[WingSeparationResult],
    reason: str,
) -> WingIntervalResult:
    return WingIntervalResult(
        WingIntervalStatus.UNKNOWN,
        required_clearance,
        None,
        (),
        tuple(checks),
        model,
        reason,
    )


def _polygon_box(polygon: Polygon) -> tuple[float, float, float, float]:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), max(xs), min(ys), max(ys)


def _rigid_polygon_box(
    polygon: Polygon, angle: float, translation: Point
) -> tuple[float, float, float, float]:
    boxes = [_rigid_point_box(point, angle, translation) for point in polygon]
    return (
        min(box[0] for box in boxes),
        max(box[1] for box in boxes),
        min(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _rigid_point_box(
    point: Point, angle: float, translation: Point
) -> tuple[float, float, float, float]:
    x_bounds = _arc_component_bounds(point, angle, translation[0], component="x")
    y_bounds = _arc_component_bounds(point, angle, translation[1], component="y")
    return x_bounds[0], x_bounds[1], y_bounds[0], y_bounds[1]


def _arc_component_bounds(
    point: Point, angle: float, translation: float, *, component: str
) -> tuple[float, float]:
    radius = hypot(point[0], point[1])
    if radius <= 1e-14:
        rotational = (0.0, 0.0)
    else:
        phase = atan2(point[1], point[0])
        offset = 0.0 if component == "x" else pi / 2.0
        low, high = sorted((0.0, angle))
        candidates = [0.0, angle]
        start = floor((low + phase - offset) / pi) - 1
        stop = ceil((high + phase - offset) / pi) + 1
        candidates.extend(-phase + offset + index * pi for index in range(start, stop + 1))
        values = [
            radius
            * (
                cos(candidate + phase)
                if component == "x"
                else sin(candidate + phase)
            )
            for candidate in candidates
            if low - 1e-12 <= candidate <= high + 1e-12
        ]
        rotational = (min(values), max(values))
    return rotational[0] + min(0.0, translation), rotational[1] + max(0.0, translation)


def _rigid_transform(
    first: Polygon, second: Polygon, tolerance: float
) -> tuple[float, Point] | None:
    if len(first) != len(second) or len(first) < 2:
        return None
    first_vector = (first[1][0] - first[0][0], first[1][1] - first[0][1])
    second_vector = (second[1][0] - second[0][0], second[1][1] - second[0][1])
    first_length = hypot(*first_vector)
    second_length = hypot(*second_vector)
    if first_length <= tolerance or abs(first_length - second_length) > tolerance * max(1.0, first_length):
        return None
    angle = atan2(second_vector[1], second_vector[0]) - atan2(first_vector[1], first_vector[0])
    cosine, sine = cos(angle), sin(angle)
    translation = (
        second[0][0] - (cosine * first[0][0] - sine * first[0][1]),
        second[0][1] - (sine * first[0][0] + cosine * first[0][1]),
    )
    scale = max(1.0, *(hypot(*point) for point in (*first, *second)))
    limit = tolerance * scale
    for source, target in zip(first, second, strict=True):
        mapped = (
            cosine * source[0] - sine * source[1] + translation[0],
            sine * source[0] + cosine * source[1] + translation[1],
        )
        if hypot(mapped[0] - target[0], mapped[1] - target[1]) > limit:
            return None
    return angle, translation


def _aabb_gap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x_gap = max(0.0, first[0] - second[1], second[0] - first[1])
    y_gap = max(0.0, first[2] - second[3], second[2] - first[3])
    return hypot(x_gap, y_gap)


def _sampled_unknown(
    checks: Sequence[WingSeparationResult], reason: str
) -> SampledWingSeparationResult:
    return SampledWingSeparationResult(
        WingSeparationStatus.UNKNOWN,
        tuple(checks),
        _minimum_positive_clearance(checks),
        reason,
    )


def _minimum_positive_clearance(checks: Sequence[WingSeparationResult]) -> float | None:
    values = [
        check.minimum_clearance
        for check in checks
        if check.time > 0.0 and check.minimum_clearance is not None
    ]
    return min(values) if values else None


def _normalise_polygon(value: Sequence[Sequence[float]]) -> Polygon | None:
    try:
        polygon = tuple(_normalise_point(point) for point in value)
    except (TypeError, ValueError):
        return None
    if len(polygon) < 3 or abs(_signed_area(polygon)) <= 1e-14:
        return None
    if any(_distance(start, end) <= 1e-14 for start, end in _edges(polygon)):
        return None
    return polygon if _is_simple_polygon(polygon) else None


def _normalise_edge(value: Sequence[Sequence[float]] | None) -> Edge | None:
    if value is None:
        return None
    try:
        points = tuple(_normalise_point(point) for point in value)
    except (TypeError, ValueError):
        return None
    if len(points) != 2 or _distance(points[0], points[1]) <= 1e-14:
        return None
    return points[0], points[1]


def _normalise_point(value: Sequence[float]) -> Point:
    if len(value) != 2:
        raise ValueError("point must be two-dimensional")
    point = float(value[0]), float(value[1])
    if not all(isfinite(coordinate) for coordinate in point):
        raise ValueError("point must be finite")
    return point


def _valid_initial_common_edge(
    fixed: Polygon, moving: Polygon, declared: Edge, tolerance: float
) -> bool:
    common_pairs = [
        (fixed_edge, moving_edge)
        for fixed_edge in _edges(fixed)
        for moving_edge in _edges(moving)
        if _same_edge(fixed_edge, moving_edge, tolerance)
    ]
    if len(common_pairs) != 1:
        return False
    if not _same_edge(common_pairs[0][0], declared, tolerance):
        return False
    if _polygon_interiors_overlap(fixed, moving, tolerance):
        return False
    return not _has_contact_outside_declared_edge(fixed, moving, declared, tolerance)


def _regions_contact(first: Polygon, second: Polygon, tolerance: float) -> bool:
    return _polygon_interiors_overlap(first, second, tolerance) or any(
        _segments_intersect(edge_a, edge_b, tolerance)
        for edge_a in _edges(first)
        for edge_b in _edges(second)
    )


def _polygon_interiors_overlap(first: Polygon, second: Polygon, tolerance: float) -> bool:
    return (
        any(
            _point_in_polygon(point, second, strict=True, tolerance=tolerance)
            for point in first
        )
        or any(
            _point_in_polygon(point, first, strict=True, tolerance=tolerance)
            for point in second
        )
        or any(
            _proper_intersection(edge_a, edge_b, tolerance)
            for edge_a in _edges(first)
            for edge_b in _edges(second)
        )
    )


def _has_contact_outside_declared_edge(
    fixed: Polygon, moving: Polygon, declared: Edge, tolerance: float
) -> bool:
    declared_endpoints = declared
    for fixed_edge in _edges(fixed):
        for moving_edge in _edges(moving):
            if _same_edge(fixed_edge, moving_edge, tolerance):
                continue
            if _proper_intersection(fixed_edge, moving_edge, tolerance):
                return True
            contact_points = _endpoint_contacts(fixed_edge, moving_edge, tolerance)
            if any(
                not any(
                    _same_point(contact, endpoint, tolerance) for endpoint in declared_endpoints
                )
                for contact in contact_points
            ):
                return True
            if _collinear_overlap_length(fixed_edge, moving_edge, tolerance) > tolerance:
                return True
    return False


def _endpoint_contacts(first: Edge, second: Edge, tolerance: float) -> tuple[Point, ...]:
    contacts: list[Point] = []
    for point in (*first, *second):
        if _on_segment(point, first, tolerance) and _on_segment(point, second, tolerance):
            if not any(_same_point(point, recorded, tolerance) for recorded in contacts):
                contacts.append(point)
    return tuple(contacts)


def _polygon_boundary_distance(first: Polygon, second: Polygon) -> float:
    return min(
        _segment_distance(edge_a, edge_b)
        for edge_a in _edges(first)
        for edge_b in _edges(second)
    )


def _is_simple_polygon(polygon: Polygon) -> bool:
    edges = _edges(polygon)
    edge_count = len(edges)
    for first_index, first in enumerate(edges):
        for second_index in range(first_index + 1, edge_count):
            if second_index in {first_index + 1, (first_index - 1) % edge_count}:
                continue
            if _segments_intersect(first, edges[second_index], 1e-14):
                return False
    return True


def _edges(polygon: Polygon) -> tuple[Edge, ...]:
    return tuple(
        (polygon[index], polygon[(index + 1) % len(polygon)]) for index in range(len(polygon))
    )


def _point_in_polygon(
    point: Point, polygon: Polygon, *, strict: bool, tolerance: float
) -> bool:
    if any(_on_segment(point, edge, tolerance) for edge in _edges(polygon)):
        return not strict
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in _edges(polygon):
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if crossing_x > x:
                inside = not inside
    return inside


def _segments_intersect(first: Edge, second: Edge, tolerance: float) -> bool:
    return _proper_intersection(first, second, tolerance) or bool(
        _endpoint_contacts(first, second, tolerance)
    )


def _proper_intersection(first: Edge, second: Edge, tolerance: float) -> bool:
    a, b = first
    c, d = second
    first_c = _cross(a, b, c)
    first_d = _cross(a, b, d)
    second_a = _cross(c, d, a)
    second_b = _cross(c, d, b)
    return (
        first_c > tolerance
        and first_d < -tolerance
        or first_c < -tolerance
        and first_d > tolerance
    ) and (
        second_a > tolerance
        and second_b < -tolerance
        or second_a < -tolerance
        and second_b > tolerance
    )


def _on_segment(point: Point, edge: Edge, tolerance: float) -> bool:
    start, end = edge
    return (
        abs(_cross(start, end, point)) <= tolerance
        and min(start[0], end[0]) - tolerance <= point[0] <= max(start[0], end[0]) + tolerance
        and min(start[1], end[1]) - tolerance <= point[1] <= max(start[1], end[1]) + tolerance
    )


def _collinear_overlap_length(first: Edge, second: Edge, tolerance: float) -> float:
    if (
        abs(_cross(first[0], first[1], second[0])) > tolerance
        or abs(_cross(first[0], first[1], second[1])) > tolerance
    ):
        return 0.0
    axis = 0 if abs(first[1][0] - first[0][0]) >= abs(first[1][1] - first[0][1]) else 1
    start = max(min(first[0][axis], first[1][axis]), min(second[0][axis], second[1][axis]))
    stop = min(max(first[0][axis], first[1][axis]), max(second[0][axis], second[1][axis]))
    return max(0.0, stop - start)


def _same_edge(first: Edge, second: Edge, tolerance: float) -> bool:
    return (
        _same_point(first[0], second[0], tolerance)
        and _same_point(first[1], second[1], tolerance)
    ) or (
        _same_point(first[0], second[1], tolerance)
        and _same_point(first[1], second[0], tolerance)
    )


def _same_point(first: Point, second: Point, tolerance: float) -> bool:
    return _distance(first, second) <= tolerance


def _segment_distance(first: Edge, second: Edge) -> float:
    return min(
        _point_segment_distance(first[0], second),
        _point_segment_distance(first[1], second),
        _point_segment_distance(second[0], first),
        _point_segment_distance(second[1], first),
    )


def _point_segment_distance(point: Point, edge: Edge) -> float:
    start, end = edge
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-28:
        return _distance(point, start)
    projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    projection = min(1.0, max(0.0, projection))
    return _distance(point, (start[0] + projection * dx, start[1] + projection * dy))


def _cross(first: Point, second: Point, third: Point) -> float:
    return (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (
        third[0] - first[0]
    )


def _distance(first: Point, second: Point) -> float:
    return sqrt((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2)


def _signed_area(polygon: Polygon) -> float:
    return sum(start[0] * end[1] - start[1] * end[0] for start, end in _edges(polygon)) / 2.0
