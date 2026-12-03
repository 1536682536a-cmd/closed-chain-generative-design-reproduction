"""Case-independent synthesis descriptors shared by geometry and search layers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import cos, hypot, pi, sin
from typing import Any

from .entity_audit import InitialEntityAudit, audit_initial_entity_installation
from .link_topology import screen_link_count_topologies
from .shape_synthesis import (
    build_per_link_shape_catalog,
    materialize_shape_combination,
    rank_shape_combinations,
)
from .topology import (
    TopologyScreen,
    screen_planar_r_topologies,
    semantic_anchor_role_requirements,
)


def generate_topology_shape_candidates(
    task: Mapping[str, Any],
    topology_screens: Sequence[TopologyScreen] | None = None,
) -> list[dict[str, Any]]:
    """Attach independent link-shape families to every retained topology.

    This function does not claim closure or feasibility.  It is the common
    handoff between arbitrary-region task input and dimensional search.
    """
    scope = task["mechanism_scope"]
    if topology_screens is None and task.get("schema_version") == "0.2":
        counts = scope["link_count"]
        topology_screens = screen_link_count_topologies(
            minimum_links=counts["minimum"], maximum_links=counts["maximum"],
            maximum_drives=scope["maximum_drives"],
            maximum_topologies=min(100, int(task["optimization"]["maximum_candidates"])),
        )
    if topology_screens is None:
        joint_range = scope["revolute_joint_count"]
        topology_screens = screen_planar_r_topologies(
            minimum_joints=int(joint_range["minimum"]),
            maximum_joints=int(joint_range["maximum"]),
            maximum_drives=int(scope["maximum_drives"]),
            maximum_topologies=max(32, int(task["optimization"]["maximum_candidates"])),
            allow_direct_ground_moving_joint=not _requires_mechanism_generated_translation(
                task
            ),
            semantic_anchor_role_requirements=semantic_anchor_role_requirements(
                task.get("anchor_role_constraints")
            ),
        )
    allow_curved = bool(scope["allow_curved_links"])
    envelope = task.get("link_envelope", {})
    bend_scale = max(
        float(envelope.get("default_radius", 0.0)) * 4.0,
        float(task.get("minimum_safe_clearance", 0.0)) * 2.0,
        0.08,
    )
    candidates: list[dict[str, Any]] = []
    installation_polygons = _installation_polygons(task)
    wing_polygons = _wing_polygons(task)
    manufacturing = task.get("manufacturing_constraints", {})
    minimum_curve_radius = (
        float(manufacturing["minimum_curve_radius"])
        if isinstance(manufacturing, Mapping)
        and "minimum_curve_radius" in manufacturing
        else None
    )
    for screen in topology_screens:
        if screen.state != "RETAINED_FOR_DIMENSIONAL_SYNTHESIS":
            continue
        pairs = list(screen.joint_pairs)
        body_ids = {body_id for pair in pairs for body_id in pair if body_id not in {"G", "W"}}
        layout_seed = _build_layout_seed(screen, installation_polygons)
        link_stubs = _link_stubs_from_layout(screen, layout_seed)
        if not link_stubs:
            link_stubs = [
                {
                    "link_id": f"link:{body_id}",
                    "body_id": body_id,
                    "endpoints": [[0.0, 0.0], [1.0, 0.0]],
                }
                for body_id in sorted(body_ids)
            ]
        shape_catalog = build_per_link_shape_catalog(
            link_stubs,
            allow_curved=allow_curved,
            bend_offsets=(bend_scale,),
            u_bend_link_ids=tuple(stub["link_id"] for stub in link_stubs),
            minimum_curve_radius=minimum_curve_radius,
        )
        shape_combinations = rank_shape_combinations(
            shape_catalog,
            installation_polygons=wing_polygons,
            maximum_combinations=min(
                32, int(task["optimization"]["maximum_candidates"])
            ),
        )
        link_records = _link_records_from_layout(
            layout_seed,
            link_stubs,
            float(envelope.get("default_radius", 0.0)),
        )
        audit_candidate = _initial_entity_audit_candidate(
            task, screen, layout_seed, link_records
        )
        try:
            initial_audit = audit_initial_entity_installation(task, audit_candidate)
        except (KeyError, TypeError, ValueError) as error:
            initial_audit = InitialEntityAudit(
                "UNKNOWN",
                (f"ENTITY_AUDIT_INPUT_INVALID:{type(error).__name__}",),
                (),
            )
        initial_audit_payload = initial_audit.payload()
        shape_variants = [
            {
                "combination_rank": index,
                "status": combination["status"],
                "links": materialize_shape_combination(link_records, combination),
                "motion_screen": "NOT_RUN",
                "continuous_safety": "NOT_PROVEN",
            }
            for index, combination in enumerate(shape_combinations, start=1)
        ]
        candidate_state = {
            "PASS": "RETAINED_FOR_DIMENSIONAL_SYNTHESIS",
            "FAIL": "INITIAL_LAYOUT_REJECTED",
            "UNKNOWN": "INITIAL_LAYOUT_UNKNOWN",
        }[initial_audit.status]
        reason_codes = [
            "TOPOLOGY_GEOMETRY_INSTANTIATED_FROM_TASK_REGIONS",
            "INITIAL_SHAPE_LAYOUT_SCREEN_ONLY",
            "CLOSURE_NOT_SOLVED",
            "CONTINUOUS_SAFETY_NOT_PROVEN",
            f"INITIAL_ENTITY_INSTALLATION_{initial_audit.status}",
        ]
        candidates.append(
            {
                "candidate_id": f"{screen.topology_id}-SHAPE-FAMILY",
                "topology": screen.payload(),
                "layout_seed": layout_seed,
                "shape_catalog": shape_catalog,
                "shape_combinations": shape_combinations,
                "materialized_shape_variants": shape_variants,
                "shape_selection": "UNBOUND_UNTIL_MOTION_AND_CLOSURE_SCREEN",
                "state": candidate_state,
                "authority": "FINITE_INITIAL_LAYOUT_SCREEN_ONLY",
                "initial_entity_installation": initial_audit_payload,
                "initial_anchor_bindings": audit_candidate["anchor_bindings"],
                "initial_entity_admissible": initial_audit.status == "PASS",
                "reason_codes": reason_codes,
            }
        )
    return candidates


def _initial_entity_audit_candidate(
    task: Mapping[str, Any],
    screen: TopologyScreen,
    layout_seed: Mapping[str, Any],
    link_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the smallest complete entity view accepted by ``entity_audit``.

    This is intentionally a screening projection: it does not add missing
    ground/wing bodies or claim that the layout closes.  Recommended drive
    joint ids are already expressed in the topology screen's canonical J##
    namespace, so they can be carried directly into the audit payload.
    """

    drives = (
        screen.recommended_drive_joint_sets[0]
        if screen.recommended_drive_joint_sets
        else ()
    )
    joints = [
        {
            "joint_id": str(joint["joint_id"]),
            "initial_position": list(joint["initial_position"]),
            "actuated": str(joint["joint_id"]) in drives,
            "installation_kind": str(joint.get("installation_kind", "FLOATING")),
        }
        for joint in layout_seed.get("joints", ())
        if isinstance(joint, Mapping)
    ]
    # A topology J## id is not a semantic task anchor.  This owner-only seed
    # is exported as an explicitly unresolved binding proposal for the later
    # dimensional synthesis, rather than duplicating joint records and
    # treating declaration order as proof of semantic equivalence.
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for joint in joints:
        by_kind.setdefault(str(joint["installation_kind"]), []).append(joint)
    bindings: list[dict[str, str]] = []
    for rule in task.get("anchor_role_constraints", ()):
        if not isinstance(rule, Mapping):
            continue
        owner = str(rule.get("owner", ""))
        pool = by_kind.get(owner, [])
        if owner == "UNIFIED_INSTALLATION_DOMAIN":
            pool = [joint for joint in joints if joint["installation_kind"] == "FLOATING"]
        for index, label in enumerate(rule.get("joint_ids", ())):
            if index >= len(pool):
                bindings.append(
                    {
                        "semantic_joint_id": str(label),
                        "topology_joint_id": "",
                        "status": "UNRESOLVED",
                        "source": "TOPOLOGY_ROLE_CAPACITY_INSUFFICIENT",
                    }
                )
                continue
            bindings.append(
                {
                    "semantic_joint_id": str(label),
                    "topology_joint_id": str(pool[index]["joint_id"]),
                    "status": "UNRESOLVED",
                    "source": "INITIAL_LAYOUT_OWNER_ORDER_SEED_ONLY",
                }
            )
    return {
        "joints": joints,
        "links": [dict(link) for link in link_records],
        "drives": [{"joint_id": str(joint_id)} for joint_id in drives],
        "anchor_bindings": bindings,
    }


def _requires_mechanism_generated_translation(task: Mapping[str, Any]) -> bool:
    fold = task.get("fold_requirement", {})
    return bool(
        isinstance(fold, Mapping)
        and (
            fold.get("moving_wing_translation") == "MECHANISM_GENERATED"
            or fold.get("prescribed_fixed_pivot") is False
        )
    )


def _intermediate_body(pair: Sequence[str]) -> str:
    for body_id in pair:
        if body_id not in {"G", "W"}:
            return str(body_id)
    return "WING_ATTACHMENT"


def _installation_polygons(task: Mapping[str, Any]) -> dict[str, tuple[tuple[float, float], ...]]:
    """Convert both installation zones into the initial world frame."""
    moving_wing = task.get("moving_wing")
    if not isinstance(moving_wing, Mapping):
        return {}
    pose = moving_wing.get("initial_pose_in_world", {})
    if not isinstance(pose, Mapping) or "translation" not in pose:
        return {}
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose.get("rotation_deg", 0.0)) * pi / 180.0
    c, s = cos(angle), sin(angle)
    result: dict[str, tuple[tuple[float, float], ...]] = {}
    for zone in task.get("installation_zones", ()):
        geometry = zone.get("geometry", {})
        vertices = geometry.get("vertices", ())
        points: list[tuple[float, float]] = []
        for vertex in vertices:
            x, y = float(vertex[0]), float(vertex[1])
            if zone.get("owner") == "MOVING_WING":
                x, y = tx + c * x - s * y, ty + s * x + c * y
            points.append((x, y))
        if len(points) >= 3:
            result[str(zone.get("owner"))] = tuple(points)
    return result


def _wing_polygons(task: Mapping[str, Any]) -> tuple[tuple[tuple[float, float], ...], ...]:
    fixed_wing = task.get("fixed_wing")
    moving_wing = task.get("moving_wing")
    if not isinstance(fixed_wing, Mapping) or not isinstance(moving_wing, Mapping):
        return ()
    fixed_geometry = fixed_wing.get("geometry", {})
    moving_geometry = moving_wing.get("geometry", {})
    fixed = fixed_geometry.get("vertices", ())
    moving = moving_geometry.get("vertices", ())
    pose = moving_wing.get("initial_pose_in_world", {})
    if not isinstance(pose, Mapping) or "translation" not in pose:
        return ()
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose.get("rotation_deg", 0.0)) * pi / 180.0
    c, s = cos(angle), sin(angle)
    moving_world = tuple(
        (tx + c * float(point[0]) - s * float(point[1]),
         ty + s * float(point[0]) + c * float(point[1]))
        for point in moving
    )
    return (tuple((float(p[0]), float(p[1])) for p in fixed), moving_world)


def _polygon_centroid(polygon: Sequence[tuple[float, float]]) -> tuple[float, float]:
    return (
        sum(point[0] for point in polygon) / len(polygon),
        sum(point[1] for point in polygon) / len(polygon),
    )


def _sample_polygon_point(
    polygon: Sequence[tuple[float, float]], index: int, count: int
) -> tuple[float, float]:
    """Deterministically sample an interior point, including concave polygons."""
    minimum_x = min(point[0] for point in polygon)
    maximum_x = max(point[0] for point in polygon)
    minimum_y = min(point[1] for point in polygon)
    maximum_y = max(point[1] for point in polygon)
    candidates: list[tuple[float, float]] = [_polygon_centroid(polygon)]
    grid_size = 12
    for row in range(grid_size):
        for column in range(grid_size):
            candidates.append(
                (
                    minimum_x + (column + 0.5) * (maximum_x - minimum_x) / grid_size,
                    minimum_y + (row + 0.5) * (maximum_y - minimum_y) / grid_size,
                )
            )
    interior = [candidate for candidate in candidates if _point_in_polygon(candidate, polygon)]
    if not interior:
        return _polygon_centroid(polygon)
    return interior[index % len(interior)]


def _point_in_polygon(
    point: tuple[float, float], polygon: Sequence[tuple[float, float]]
) -> bool:
    x, y = point
    inside = False
    for first, second in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        x1, y1 = first
        x2, y2 = second
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
    return inside


def _build_layout_seed(
    screen: TopologyScreen,
    installation_polygons: Mapping[str, Sequence[tuple[float, float]]],
) -> dict[str, Any]:
    fixed = installation_polygons.get("FIXED_WING", ())
    moving = installation_polygons.get("MOVING_WING", ())
    if len(fixed) < 3 or len(moving) < 3:
        return {"state": "UNAVAILABLE", "reason_codes": ["INSTALLATION_ZONE_GEOMETRY_UNAVAILABLE"]}
    joints: list[dict[str, Any]] = []
    fixed_count = sum("G" in pair for pair in screen.joint_pairs)
    moving_count = sum("W" in pair for pair in screen.joint_pairs)
    fixed_index = moving_index = 0
    fixed_center = _polygon_centroid(fixed)
    moving_center = _polygon_centroid(moving)
    for index, (body_i, body_j) in enumerate(screen.joint_pairs):
        if "G" in (body_i, body_j):
            point = _sample_polygon_point(fixed, fixed_index, fixed_count)
            fixed_index += 1
            kind = "FIXED_WING"
        elif "W" in (body_i, body_j):
            point = _sample_polygon_point(moving, moving_index, moving_count)
            moving_index += 1
            kind = "MOVING_WING"
        else:
            ratio = (index + 1) / (len(screen.joint_pairs) + 1)
            point = (
                fixed_center[0] * (1.0 - ratio) + moving_center[0] * ratio,
                fixed_center[1] * (1.0 - ratio) + moving_center[1] * ratio,
            )
            kind = "FLOATING"
        joints.append(
            {
                "joint_id": f"J{index + 1:02d}",
                "body_i": body_i,
                "body_j": body_j,
                "initial_position": list(point),
                "installation_kind": kind,
            }
        )
    return {
        "state": "INITIAL_LAYOUT_SEED",
        "authority": "FINITE_REGION_DERIVED_GUESS",
        "joints": joints,
        "reason_codes": ["ANCHORS_SAMPLED_FROM_TASK_INSTALLATION_ZONES", "CLOSURE_NOT_SOLVED"],
    }


def _link_stubs_from_layout(
    screen: TopologyScreen, layout_seed: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if layout_seed.get("state") != "INITIAL_LAYOUT_SEED":
        return []
    by_body: dict[str, list[tuple[float, float]]] = {}
    for joint in layout_seed.get("joints", ()):
        point = (float(joint["initial_position"][0]), float(joint["initial_position"][1]))
        for body in (joint["body_i"], joint["body_j"]):
            if body not in {"G", "W"}:
                by_body.setdefault(str(body), []).append(point)
    stubs: list[dict[str, Any]] = []
    for body_id in sorted(by_body):
        points = by_body[body_id]
        if len(points) < 2:
            continue
        first, last = points[0], points[-1]
        stubs.append(
            {
                "link_id": f"link:{body_id}",
                "body_id": body_id,
                "endpoints": [list(first), list(last)],
                "anchor_points": [list(point) for point in points[1:-1]],
            }
        )
    return stubs


def _link_records_from_layout(
    layout_seed: Mapping[str, Any],
    stubs: Sequence[Mapping[str, Any]],
    radius: float,
) -> list[dict[str, Any]]:
    joints_by_body: dict[str, list[str]] = {}
    for joint in layout_seed.get("joints", ()):
        for body in (joint["body_i"], joint["body_j"]):
            if body not in {"G", "W"}:
                joints_by_body.setdefault(str(body), []).append(str(joint["joint_id"]))
    records: list[dict[str, Any]] = []
    for stub in stubs:
        link_id = str(stub["link_id"])
        body_id = str(stub["body_id"])
        endpoints = stub["endpoints"]
        records.append(
            {
                "link_id": link_id,
                "body_id": body_id,
                # Preserve all incident joints: the first and last entries
                # identify the centerline endpoints for the entity audit.
                "joint_ids": joints_by_body.get(body_id, []),
                "anchor_points": [
                    list(point)
                    for point in (
                        stub.get("anchor_points", ())
                    )
                ],
                "centerline": {
                    "type": "STRAIGHT",
                    "control_points": [list(endpoints[0]), list(endpoints[1])],
                },
                "arc_length": hypot(
                    float(endpoints[1][0]) - float(endpoints[0][0]),
                    float(endpoints[1][1]) - float(endpoints[0][1]),
                ),
                "effective_radius": radius,
            }
        )
    return records
