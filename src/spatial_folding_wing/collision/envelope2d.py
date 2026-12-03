"""Discrete 2-D solid-envelope screening for candidate geometry.

The solid represented by :class:`PolylineEnvelope` is the union of disks of
``effective_radius`` swept along its centreline.  ``PolygonObstacle`` is a
closed filled polygon, suitable for a wing outline or a keep-out zone.

This is a pose-level geometric screen.  Its ``CLEAR_AT_DISCRETE_POSE`` result
does not make any statement about unobserved times between motion samples.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite, sqrt

Point = tuple[float, float]
Segment = tuple[Point, Point]
ObjectPairKey = frozenset[str]


class DiscreteEnvelopeStatus(StrEnum):
    """A discrete-pose screening outcome, deliberately not a safety proof."""

    CLEAR_AT_DISCRETE_POSE = "CLEAR_AT_DISCRETE_POSE"
    FORBIDDEN_CONTACT_AT_DISCRETE_POSE = "FORBIDDEN_CONTACT_AT_DISCRETE_POSE"
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class PolylineEnvelope:
    """A finite 2-D centreline expanded by a non-negative solid radius."""

    object_id: str
    centerline: Sequence[Sequence[float]]
    effective_radius: float


@dataclass(frozen=True, slots=True)
class PolygonObstacle:
    """A closed filled polygon, including a keep-out obstacle."""

    object_id: str
    boundary: Sequence[Sequence[float]]


EnvelopeObject = PolylineEnvelope | PolygonObstacle


@dataclass(frozen=True, slots=True)
class ContactPermissionMatrix:
    """Explicit unordered object pairs for which contact is permitted.

    Omitted pairs are forbidden.  Permission affects the screen verdict only;
    every pair, including permitted contacts, remains present in the evidence.
    """

    permitted_pairs: frozenset[ObjectPairKey] = frozenset()

    @classmethod
    def from_pairs(cls, pairs: Sequence[Sequence[str]]) -> ContactPermissionMatrix:
        """Create a matrix from two-ID pairs, rejecting malformed entries."""

        normalised: set[ObjectPairKey] = set()
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError("each permission entry must contain exactly two object IDs")
            first, second = str(pair[0]), str(pair[1])
            if not first or not second or first == second:
                raise ValueError("a permission pair must contain two distinct non-empty IDs")
            normalised.add(frozenset((first, second)))
        return cls(frozenset(normalised))

    def permits(self, first_id: str, second_id: str) -> bool:
        return frozenset((first_id, second_id)) in self.permitted_pairs


@dataclass(frozen=True, slots=True)
class EnvelopePairClearance:
    """Closest-pair evidence for two closed solid envelopes at one pose."""

    first_object_id: str
    second_object_id: str
    first_closest_point: Point
    second_closest_point: Point
    minimum_gap: float
    contact_permitted: bool


@dataclass(frozen=True, slots=True)
class DiscreteEnvelopeResult:
    """Complete deterministic evidence for one discrete geometry configuration."""

    status: DiscreteEnvelopeStatus
    nearest_pair: EnvelopePairClearance | None
    nearest_forbidden_pair: EnvelopePairClearance | None
    pair_clearances: tuple[EnvelopePairClearance, ...]
    reason: str


def screen_discrete_envelopes(
    objects: Sequence[EnvelopeObject],
    *,
    contact_permissions: ContactPermissionMatrix | None = None,
) -> DiscreteEnvelopeResult:
    """Screen all supplied solid-object pairs at a single discrete pose.

    Pair clearances are non-negative distances between closed solids, so a
    zero gap witnesses contact or overlap.  The function has no time input and
    never promotes a clear screen to a continuous collision-free conclusion.
    """

    permission_matrix = contact_permissions or ContactPermissionMatrix()
    normalised, error = _normalise_objects(objects)
    if error is not None:
        return DiscreteEnvelopeResult(
            DiscreteEnvelopeStatus.INVALID,
            None,
            None,
            (),
            error,
        )
    assert normalised is not None
    unknown_permission_ids = {
        object_id
        for pair in permission_matrix.permitted_pairs
        for object_id in pair
        if object_id not in {object_.object_id for object_ in normalised}
    }
    if unknown_permission_ids:
        return DiscreteEnvelopeResult(
            DiscreteEnvelopeStatus.INVALID,
            None,
            None,
            (),
            "CONTACT_PERMISSION_REFERENCES_UNKNOWN_OBJECT",
        )

    pair_clearances = tuple(
        _pair_clearance(first, second, permission_matrix)
        for index, first in enumerate(normalised)
        for second in normalised[index + 1 :]
    )
    if not pair_clearances:
        return DiscreteEnvelopeResult(
            DiscreteEnvelopeStatus.CLEAR_AT_DISCRETE_POSE,
            None,
            None,
            (),
            "FEWER_THAN_TWO_OBJECTS_AT_DISCRETE_POSE",
        )
    nearest_pair = min(pair_clearances, key=_pair_sort_key)
    forbidden_pairs = tuple(pair for pair in pair_clearances if not pair.contact_permitted)
    nearest_forbidden = min(forbidden_pairs, key=_pair_sort_key) if forbidden_pairs else None
    if nearest_forbidden is not None and nearest_forbidden.minimum_gap == 0.0:
        return DiscreteEnvelopeResult(
            DiscreteEnvelopeStatus.FORBIDDEN_CONTACT_AT_DISCRETE_POSE,
            nearest_pair,
            nearest_forbidden,
            pair_clearances,
            "FORBIDDEN_CONTACT_WITNESSED_AT_DISCRETE_POSE",
        )
    return DiscreteEnvelopeResult(
        DiscreteEnvelopeStatus.CLEAR_AT_DISCRETE_POSE,
        nearest_pair,
        nearest_forbidden,
        pair_clearances,
        "NO_FORBIDDEN_CONTACT_AT_DISCRETE_POSE",
    )


@dataclass(frozen=True, slots=True)
class _PolylineSolid:
    object_id: str
    points: tuple[Point, ...]
    radius: float


@dataclass(frozen=True, slots=True)
class _PolygonSolid:
    object_id: str
    points: tuple[Point, ...]


_Solid = _PolylineSolid | _PolygonSolid


def _normalise_objects(
    objects: Sequence[EnvelopeObject],
) -> tuple[tuple[_Solid, ...] | None, str | None]:
    normalised: list[_Solid] = []
    object_ids: set[str] = set()
    for object_ in objects:
        if not isinstance(object_.object_id, str) or not object_.object_id:
            return None, "OBJECT_ID_MUST_BE_A_NONEMPTY_STRING"
        if object_.object_id in object_ids:
            return None, "OBJECT_ID_DUPLICATE"
        object_ids.add(object_.object_id)
        if isinstance(object_, PolylineEnvelope):
            points = _normalise_points(object_.centerline)
            if points is None or len(points) < 2 or not _has_nonzero_segments(points):
                return None, "POLYLINE_CENTERLINE_INVALID"
            if not isfinite(object_.effective_radius) or object_.effective_radius < 0.0:
                return None, "POLYLINE_EFFECTIVE_RADIUS_INVALID"
            normalised.append(
                _PolylineSolid(object_.object_id, points, object_.effective_radius)
            )
        elif isinstance(object_, PolygonObstacle):
            points = _normalise_points(object_.boundary)
            if points is None or not _is_simple_polygon(points):
                return None, "POLYGON_OBSTACLE_INVALID"
            normalised.append(_PolygonSolid(object_.object_id, points))
        else:
            return None, "OBJECT_TYPE_UNSUPPORTED"
    return tuple(normalised), None


def _normalise_points(value: Sequence[Sequence[float]]) -> tuple[Point, ...] | None:
    try:
        points = tuple((float(point[0]), float(point[1])) for point in value)
    except (IndexError, TypeError, ValueError):
        return None
    return (
        points
        if all(isfinite(coordinate) for point in points for coordinate in point)
        else None
    )


def _has_nonzero_segments(points: Sequence[Point]) -> bool:
    return all(_distance(start, end) > 1e-14 for start, end in _polyline_segments(points))


def _pair_clearance(
    first: _Solid, second: _Solid, permissions: ContactPermissionMatrix
) -> EnvelopePairClearance:
    if isinstance(first, _PolylineSolid) and isinstance(second, _PolylineSolid):
        first_point, second_point, centerline_distance = _polyline_polyline_witness(
            first, second
        )
        first_surface, second_surface, gap = _expand_polyline_witness(
            first_point,
            second_point,
            centerline_distance,
            first.radius,
            second.radius,
        )
    elif isinstance(first, _PolylineSolid) and isinstance(second, _PolygonSolid):
        first_point, second_point, centerline_distance = _polyline_polygon_witness(
            first, second
        )
        first_surface, second_surface, gap = _expand_polyline_witness(
            first_point, second_point, centerline_distance, first.radius, 0.0
        )
    elif isinstance(first, _PolygonSolid) and isinstance(second, _PolylineSolid):
        second_point, first_point, centerline_distance = _polyline_polygon_witness(
            second, first
        )
        second_surface, first_surface, gap = _expand_polyline_witness(
            second_point, first_point, centerline_distance, second.radius, 0.0
        )
    else:
        assert isinstance(first, _PolygonSolid) and isinstance(second, _PolygonSolid)
        first_surface, second_surface, gap = _polygon_polygon_witness(first, second)
    return EnvelopePairClearance(
        first.object_id,
        second.object_id,
        first_surface,
        second_surface,
        gap,
        permissions.permits(first.object_id, second.object_id),
    )


def _polyline_polyline_witness(
    first: _PolylineSolid, second: _PolylineSolid
) -> tuple[Point, Point, float]:
    candidates = [
        _segment_segment_witness(first_segment, second_segment)
        for first_segment in _polyline_segments(first.points)
        for second_segment in _polyline_segments(second.points)
    ]
    return min(candidates, key=lambda candidate: candidate[2])


def _polyline_polygon_witness(
    polyline: _PolylineSolid, polygon: _PolygonSolid
) -> tuple[Point, Point, float]:
    for segment in _polyline_segments(polyline.points):
        intersection = _segment_polygon_contact(segment, polygon.points)
        if intersection is not None:
            return intersection, intersection, 0.0
    for point in polyline.points:
        if _point_in_polygon(point, polygon.points):
            return point, point, 0.0
    candidates = [
        _segment_segment_witness(line_segment, polygon_segment)
        for line_segment in _polyline_segments(polyline.points)
        for polygon_segment in _polygon_segments(polygon.points)
    ]
    return min(candidates, key=lambda candidate: candidate[2])


def _polygon_polygon_witness(
    first: _PolygonSolid, second: _PolygonSolid
) -> tuple[Point, Point, float]:
    for first_segment in _polygon_segments(first.points):
        contact = _segment_polygon_contact(first_segment, second.points)
        if contact is not None:
            return contact, contact, 0.0
    if _point_in_polygon(first.points[0], second.points):
        return first.points[0], first.points[0], 0.0
    if _point_in_polygon(second.points[0], first.points):
        return second.points[0], second.points[0], 0.0
    candidates = [
        _segment_segment_witness(first_segment, second_segment)
        for first_segment in _polygon_segments(first.points)
        for second_segment in _polygon_segments(second.points)
    ]
    return min(candidates, key=lambda candidate: candidate[2])


def _expand_polyline_witness(
    first: Point,
    second: Point,
    centerline_distance: float,
    first_radius: float,
    second_radius: float,
) -> tuple[Point, Point, float]:
    total_radius = first_radius + second_radius
    if centerline_distance <= total_radius:
        if centerline_distance == 0.0:
            return first, first, 0.0
        direction = _scale(_subtract(second, first), 1.0 / centerline_distance)
        overlap_start = max(-first_radius, centerline_distance - second_radius)
        overlap_stop = min(first_radius, centerline_distance + second_radius)
        common_point = _add(first, _scale(direction, (overlap_start + overlap_stop) / 2.0))
        return common_point, common_point, 0.0
    direction = _scale(_subtract(second, first), 1.0 / centerline_distance)
    return (
        _add(first, _scale(direction, first_radius)),
        _add(second, _scale(direction, -second_radius)),
        centerline_distance - total_radius,
    )


def _pair_sort_key(pair: EnvelopePairClearance) -> tuple[float, str, str]:
    return pair.minimum_gap, pair.first_object_id, pair.second_object_id


def _polyline_segments(points: Sequence[Point]) -> tuple[Segment, ...]:
    return tuple((points[index], points[index + 1]) for index in range(len(points) - 1))


def _polygon_segments(points: Sequence[Point]) -> tuple[Segment, ...]:
    return tuple(
        (points[index], points[(index + 1) % len(points)]) for index in range(len(points))
    )


def _is_simple_polygon(points: tuple[Point, ...]) -> bool:
    if len(points) < 3 or abs(_signed_area(points)) <= 1e-14:
        return False
    edges = _polygon_segments(points)
    if any(_distance(start, end) <= 1e-14 for start, end in edges):
        return False
    for first_index, first_edge in enumerate(edges):
        for second_index in range(first_index + 1, len(edges)):
            if second_index in {first_index + 1, (first_index - 1) % len(edges)}:
                continue
            if _segments_intersect(first_edge, edges[second_index]):
                return False
    return True


def _segment_polygon_contact(segment: Segment, polygon: Sequence[Point]) -> Point | None:
    for polygon_segment in _polygon_segments(polygon):
        witness_a, witness_b, distance = _segment_segment_witness(segment, polygon_segment)
        if distance == 0.0:
            return witness_a if witness_a == witness_b else witness_a
    midpoint = _scale(_add(segment[0], segment[1]), 0.5)
    return midpoint if _point_in_polygon(midpoint, polygon) else None


def _segment_segment_witness(first: Segment, second: Segment) -> tuple[Point, Point, float]:
    intersection = _segment_intersection_point(first, second)
    if intersection is not None:
        return intersection, intersection, 0.0
    candidates = (
        (first[0], _nearest_point_on_segment(first[0], second)),
        (first[1], _nearest_point_on_segment(first[1], second)),
        (_nearest_point_on_segment(second[0], first), second[0]),
        (_nearest_point_on_segment(second[1], first), second[1]),
    )
    witness = min(candidates, key=lambda candidate: _distance(*candidate))
    return witness[0], witness[1], _distance(*witness)


def _segment_intersection_point(first: Segment, second: Segment) -> Point | None:
    first_start, first_end = first
    second_start, second_end = second
    first_direction = _subtract(first_end, first_start)
    second_direction = _subtract(second_end, second_start)
    denominator = _cross(first_direction, second_direction)
    offset = _subtract(second_start, first_start)
    if abs(denominator) <= 1e-14:
        if abs(_cross(offset, first_direction)) > 1e-14:
            return None
        for point in (*first, *second):
            if _on_segment(point, first) and _on_segment(point, second):
                return point
        return None
    first_fraction = _cross(offset, second_direction) / denominator
    second_fraction = _cross(offset, first_direction) / denominator
    if 0.0 <= first_fraction <= 1.0 and 0.0 <= second_fraction <= 1.0:
        return _add(first_start, _scale(first_direction, first_fraction))
    return None


def _point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    if any(_on_segment(point, segment) for segment in _polygon_segments(polygon)):
        return True
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in _polygon_segments(polygon):
        if (y1 > y) != (y2 > y) and x1 + (y - y1) * (x2 - x1) / (y2 - y1) > x:
            inside = not inside
    return inside


def _segments_intersect(first: Segment, second: Segment) -> bool:
    return _segment_intersection_point(first, second) is not None


def _nearest_point_on_segment(point: Point, segment: Segment) -> Point:
    start, end = segment
    direction = _subtract(end, start)
    length_squared = direction[0] ** 2 + direction[1] ** 2
    if length_squared == 0.0:
        return start
    fraction = (
        _subtract(point, start)[0] * direction[0] + _subtract(point, start)[1] * direction[1]
    ) / length_squared
    return _add(start, _scale(direction, min(1.0, max(0.0, fraction))))


def _on_segment(point: Point, segment: Segment) -> bool:
    start, end = segment
    return abs(_cross(_subtract(end, start), _subtract(point, start))) <= 1e-14 and (
        min(start[0], end[0]) - 1e-14 <= point[0] <= max(start[0], end[0]) + 1e-14
        and min(start[1], end[1]) - 1e-14 <= point[1] <= max(start[1], end[1]) + 1e-14
    )


def _signed_area(points: Sequence[Point]) -> float:
    return (
        sum(start[0] * end[1] - start[1] * end[0] for start, end in _polygon_segments(points))
        / 2.0
    )


def _subtract(first: Point, second: Point) -> Point:
    return first[0] - second[0], first[1] - second[1]


def _add(first: Point, second: Point) -> Point:
    return first[0] + second[0], first[1] + second[1]


def _scale(point: Point, factor: float) -> Point:
    return point[0] * factor, point[1] * factor


def _cross(first: Point, second: Point) -> float:
    return first[0] * second[1] - first[1] * second[0]


def _distance(first: Point, second: Point) -> float:
    return sqrt((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2)
