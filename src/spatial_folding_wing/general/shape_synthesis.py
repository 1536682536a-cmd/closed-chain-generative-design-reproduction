"""Geometry-independent link-shape families for general planar synthesis.

The module describes manufacturable shape *options* rather than selecting a
shape from a single frozen case.  Endpoints are preserved exactly; controls
are generated in each link's chord frame.  A downstream motion/clearance
screen must still select and validate one option over the full trajectory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from math import hypot
from typing import Any

from .shape_manufacturing import (
    FilletedCenterline,
    audit_polyline_manufacturing,
    build_filleted_centerline,
    measure_polyline_manufacturing,
)

Point = tuple[float, float]
_EPSILON = 1e-9


class LinkShapeKind(StrEnum):
    STRAIGHT = "STRAIGHT"
    SINGLE_BEND = "SINGLE_BEND"
    U_BEND = "U_BEND"
    ANCHOR_POLYLINE = "ANCHOR_POLYLINE"


@dataclass(frozen=True, slots=True)
class LinkShapeOption:
    """One endpoint-preserving centerline option for a link."""

    kind: LinkShapeKind
    control_points: tuple[Point, ...]
    arc_length_estimate: float
    complexity: float
    side: int
    descriptor: Mapping[str, float]
    filleted_centerline: FilletedCenterline | None = None

    @property
    def collision_points(self) -> tuple[Point, ...]:
        return (
            self.filleted_centerline.points
            if self.filleted_centerline is not None
            else self.control_points
        )

    @property
    def collision_radius_inflation(self) -> float:
        return (
            self.filleted_centerline.maximum_sagitta
            if self.filleted_centerline is not None
            else 0.0
        )

    def payload(self) -> dict[str, Any]:
        payload = {
            "kind": self.kind.value,
            "control_points": [list(point) for point in self.control_points],
            "arc_length_estimate": self.arc_length_estimate,
            "complexity": self.complexity,
            "side": self.side,
            "descriptor": dict(self.descriptor),
            "manufacturing_metrics": measure_polyline_manufacturing(
                self.control_points
            ).payload(),
            "selection_status": "UNSELECTED_EXPLORATORY_OPTION",
        }
        if self.filleted_centerline is not None:
            payload["centerline_geometry"] = self.filleted_centerline.payload()
            payload["collision_geometry"] = self.filleted_centerline.collision_payload()
        return payload


def build_link_shape_options(
    first: Point,
    last: Point,
    *,
    allow_curved: bool,
    bend_offsets: Sequence[float] = (0.0,),
    allow_u_bend: bool = True,
    required_points: Sequence[Point] = (),
    minimum_curve_radius: float | None = None,
) -> tuple[LinkShapeOption, ...]:
    """Return straight/single-bend/U options for arbitrary endpoint pairs.

    ``bend_offsets`` are signed distances in the chord-normal direction.  A
    zero offset is always represented by the straight option.  U options are
    intentionally returned as exploratory polylines: they need full swept
    collision screening before they can be selected.
    """
    chord_x = float(last[0] - first[0])
    chord_y = float(last[1] - first[1])
    chord_length = hypot(chord_x, chord_y)
    if chord_length <= _EPSILON:
        raise ValueError("link endpoints must be distinct")
    tangent = (chord_x / chord_length, chord_y / chord_length)
    normal = (-tangent[1], tangent[0])

    anchors = (
        first,
        *(tuple(float(value) for value in point) for point in required_points),
        last,
    )
    if len(anchors) > 2:
        anchor_length = sum(
            hypot(second[0] - first_[0], second[1] - first_[1])
            for first_, second in zip(anchors, anchors[1:], strict=False)
        )
        if _anchors_are_collinear(anchors):
            return (
                LinkShapeOption(
                    LinkShapeKind.STRAIGHT,
                    (first, last),
                    chord_length,
                    0.0,
                    0,
                    {"anchor_count": float(len(anchors))},
                ),
            )
        return (
            LinkShapeOption(
                LinkShapeKind.ANCHOR_POLYLINE,
                anchors,
                anchor_length,
                max(0.0, anchor_length / chord_length - 1.0),
                0,
                {"anchor_count": float(len(anchors))},
            ),
        )

    def point(progress: float, offset: float) -> Point:
        return (
            first[0] + progress * chord_x + offset * normal[0],
            first[1] + progress * chord_y + offset * normal[1],
        )

    options: list[LinkShapeOption] = [
        LinkShapeOption(
            LinkShapeKind.STRAIGHT,
            (first, last),
            chord_length,
            0.0,
            0,
            {"u1": 1.0 / 3.0, "u2": 2.0 / 3.0, "offset": 0.0},
        )
    ]
    if not allow_curved:
        return tuple(options)
    for raw_offset in bend_offsets:
        offset = float(raw_offset)
        if abs(offset) <= _EPSILON:
            continue
        side = 1 if offset > 0.0 else -1
        controls = (point(1.0 / 3.0, offset), point(2.0 / 3.0, offset))
        single_descriptor = {
            "u1": 1.0 / 3.0,
            "u2": 2.0 / 3.0,
            "offset": offset,
        }
        single_points = (first, *controls, last)
        single_radius = _select_fillet_radius(single_points, chord_length, minimum_curve_radius)
        single = None
        if (
            single_radius
            <= measure_polyline_manufacturing(single_points).maximum_supported_fillet_radius
        ):
            single_descriptor["fillet_radius"] = single_radius
            single_geometry = build_filleted_centerline(
                single_points, fillet_radius=single_radius
            )
            single = LinkShapeOption(
                LinkShapeKind.SINGLE_BEND,
                single_points,
                sum(
                    hypot(second[0] - first_[0], second[1] - first_[1])
                    for first_, second in zip(single_points, single_points[1:], strict=False)
                ),
                abs(offset) / chord_length,
                side,
                single_descriptor,
                single_geometry,
            )
        if single is not None and _curve_radius_is_supported(single, minimum_curve_radius):
            options.append(single)
        if allow_u_bend:
            # A five-point U option has two legs and a bottom.  It is kept as
            # a polyline approximation until a swept-curve validator selects it.
            u_offset = abs(offset)
            u_points = (
                first,
                point(0.25, side * u_offset),
                point(0.5, side * 1.35 * u_offset),
                point(0.75, side * u_offset),
                last,
            )
            u_length = sum(
                hypot(second[0] - first_[0], second[1] - first_[1])
                for first_, second in zip(u_points, u_points[1:], strict=False)
            )
            u_descriptor = {"u1": 0.25, "u2": 0.75, "offset": offset}
            u_radius = _select_fillet_radius(u_points, chord_length, minimum_curve_radius)
            if (
                u_radius
                <= measure_polyline_manufacturing(u_points).maximum_supported_fillet_radius
            ):
                u_descriptor["fillet_radius"] = u_radius
                u_geometry = build_filleted_centerline(u_points, fillet_radius=u_radius)
                u_option = LinkShapeOption(
                    LinkShapeKind.U_BEND,
                    u_points,
                    u_length,
                    2.0 * abs(offset) / chord_length,
                    side,
                    u_descriptor,
                    u_geometry,
                )
                if _curve_radius_is_supported(u_option, minimum_curve_radius):
                    options.append(u_option)
    return tuple(options)


def build_per_link_shape_catalog(
    links: Sequence[Mapping[str, Any]],
    *,
    allow_curved: bool,
    bend_offsets: Sequence[float] = (0.0, 0.08),
    u_bend_link_ids: Sequence[str] = (),
    minimum_curve_radius: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build independent shape options for every link in a topology draft."""
    u_ids = set(str(link_id) for link_id in u_bend_link_ids)
    catalog: dict[str, list[dict[str, Any]]] = {}
    for link in links:
        link_id = str(link["link_id"])
        first = tuple(float(value) for value in link["endpoints"][0])
        last = tuple(float(value) for value in link["endpoints"][1])
        options = build_link_shape_options(
            first,
            last,
            allow_curved=allow_curved,
            bend_offsets=bend_offsets,
            allow_u_bend=link_id in u_ids,
            required_points=tuple(
                tuple(float(value) for value in point)
                for point in link.get("anchor_points", ())
            ),
            minimum_curve_radius=minimum_curve_radius,
        )
        catalog[link_id] = [option.payload() for option in options]
    return catalog


def rank_shape_combinations(
    shape_options: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    installation_polygons: Sequence[Sequence[Point]] = (),
    maximum_combinations: int = 32,
) -> list[dict[str, Any]]:
    """Rank finite independent link-shape choices by initial layout evidence."""
    if maximum_combinations <= 0 or not shape_options:
        return []
    link_ids = tuple(sorted(shape_options))
    records: list[dict[str, Any]] = []
    for selected in product(*(tuple(shape_options[item]) for item in link_ids)):
        violations: list[dict[str, Any]] = []
        total_length = 0.0
        complexity = 0.0
        selection: dict[str, Mapping[str, Any]] = {}
        for link_id, option in zip(link_ids, selected, strict=True):
            selection[link_id] = option
            total_length += float(option.get("arc_length_estimate", 0.0))
            complexity += float(option.get("complexity", 0.0))
            for index, point in enumerate(option.get("control_points", ())):
                parsed = (float(point[0]), float(point[1]))
                if installation_polygons and not any(
                    _point_in_polygon(parsed, polygon) for polygon in installation_polygons
                ):
                    violations.append(
                        {
                            "link_id": link_id,
                            "point_index": index,
                            "point": list(parsed),
                            "reason_code": "SHAPE_POINT_OUTSIDE_INSTALLATION_UNION",
                        }
                    )
        records.append(
            {
                "selection": {key: dict(value) for key, value in selection.items()},
                "status": "INITIAL_LAYOUT_PASS" if not violations else "INITIAL_LAYOUT_FAIL",
                "violations": violations,
                "total_arc_length": total_length,
                "complexity": complexity,
                "score": complexity + total_length * 1e-6 + len(violations) * 1e6,
                "motion_screen": "NOT_RUN",
                "continuous_safety": "NOT_PROVEN",
            }
        )
    records.sort(key=lambda item: (item["status"] != "INITIAL_LAYOUT_PASS", item["score"]))
    return records[:maximum_combinations]


def materialize_shape_combination(
    links: Sequence[Mapping[str, Any]],
    combination: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Apply one independent shape choice to link centerlines.

    This only materializes geometry.  It deliberately does not imply closure,
    motion validity, collision clearance, or manufacturing approval.
    """
    selection = combination.get("selection", {})
    if not isinstance(selection, Mapping):
        return [dict(link) for link in links]
    materialized: list[dict[str, Any]] = []
    for link in links:
        record = dict(link)
        link_id = str(link.get("link_id", ""))
        option = selection.get(link_id)
        if not isinstance(option, Mapping):
            materialized.append(record)
            continue
        collision_geometry = option.get("collision_geometry", {})
        controls = (
            collision_geometry.get("control_points", ())
            if isinstance(collision_geometry, Mapping)
            else option.get("control_points", ())
        )
        if not controls:
            controls = option.get("control_points", ())
        if not isinstance(controls, Sequence) or len(controls) < 2:
            materialized.append(record)
            continue
        centerline = dict(record.get("centerline", {}))
        centerline["type"] = (
            "STRAIGHT"
            if len(controls) == 2
            else "FILLETED_POLYLINE_DISCRETIZATION"
            if isinstance(option.get("centerline_geometry"), Mapping)
            else "POLYLINE"
        )
        centerline["control_points"] = [
            [float(point[0]), float(point[1])] for point in controls
        ]
        if isinstance(collision_geometry, Mapping):
            centerline["maximum_centerline_error"] = float(
                collision_geometry.get("maximum_centerline_error", 0.0)
            )
            centerline["required_radius_inflation"] = float(
                collision_geometry.get("required_radius_inflation", 0.0)
            )
        if isinstance(option.get("centerline_geometry"), Mapping):
            centerline["manufacturing_geometry"] = dict(option["centerline_geometry"])
        record["centerline"] = centerline
        if "arc_length_estimate" in option:
            record["arc_length"] = float(option["arc_length_estimate"])
        materialized.append(record)
    return materialized


def _point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    for first, second in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        x1, y1 = first
        x2, y2 = second
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if (
            abs(cross) <= _EPSILON
            and min(x1, x2) - _EPSILON <= x <= max(x1, x2) + _EPSILON
            and min(y1, y2) - _EPSILON <= y <= max(y1, y2) + _EPSILON
        ):
            return True
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _anchors_are_collinear(anchors: Sequence[Point]) -> bool:
    first, last = anchors[0], anchors[-1]
    chord_x, chord_y = last[0] - first[0], last[1] - first[1]
    scale = max(hypot(chord_x, chord_y), 1.0)
    return all(
        abs(chord_x * (point[1] - first[1]) - chord_y * (point[0] - first[0]))
        <= _EPSILON * scale
        for point in anchors[1:-1]
    )


def _curve_radius_is_supported(
    option: LinkShapeOption, minimum_curve_radius: float | None
) -> bool:
    if minimum_curve_radius is None:
        return True
    return (
        audit_polyline_manufacturing(
            option.control_points,
            minimum_curve_radius=minimum_curve_radius,
            declared_fillet_radius=minimum_curve_radius,
            maximum_inflection_count=0,
            maximum_backtracking_ratio=0.0,
        ).status
        == "PASS"
    )


def _select_fillet_radius(
    points: tuple[Point, ...], chord_length: float, minimum_curve_radius: float | None
) -> float:
    maximum = measure_polyline_manufacturing(points).maximum_supported_fillet_radius
    if minimum_curve_radius is not None:
        return float(minimum_curve_radius)
    return min(0.02 * chord_length, 0.5 * maximum)
