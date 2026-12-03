"""Continuous clearance bounds from certified rigid-body pose boxes.

For a rigid local entity ``S`` and a centre pose ``(x_c, y_c, theta_c)``, every
pose in an axis-aligned ``x/y/theta`` box is within the following Hausdorff
distance of the centre entity::

    hypot(dx, dy) + local_radius * dtheta

This follows from the triangle inequality and the unit-speed angular path of
each local material point.  Pairwise distance is 1-Lipschitz in each set under
Hausdorff perturbation, so the exact centre-pose gap minus both displacement
bounds is a lower bound for the whole pose box.

Shared-pin and initial common-edge contacts are deliberately *not* blanket
permissions here.  Callers may defer such pairs, which leaves them explicitly
``UNKNOWN`` while still allowing an auditable certificate for every other
declared pair.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import cos, hypot, inf, isfinite, nextafter, sin
from typing import Any

from .envelope2d import (
    DiscreteEnvelopeStatus,
    EnvelopeObject,
    PolygonObstacle,
    PolylineEnvelope,
    screen_discrete_envelopes,
)

Point = tuple[float, float]
PairKey = frozenset[str]
_MAX_CERTIFIABLE_MAGNITUDE = 1e100


@dataclass(frozen=True, slots=True)
class RigidPoseBox:
    """Closed axis-aligned enclosure of one planar rigid-body pose."""

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    angle_bounds: tuple[float, float]


@dataclass(frozen=True, slots=True)
class LocalRigidEnvelope:
    """Polyline capsule or filled polygon in one rigid body's local frame."""

    object_id: str
    geometry_type: str
    local_points: Sequence[Sequence[float]]
    effective_radius: float
    pose_box: RigidPoseBox


@dataclass(frozen=True, slots=True)
class BranchedCenterlineContract:
    """Fail-closed input contract for a rigid centreline edge tree.

    ``vertices`` and ``edges`` describe material centreline segments without
    inserting the artificial connector segments that a single polyline would
    require.  This contract is an ingestion/readiness boundary only; it is not
    itself a collision certificate.
    """

    object_id: str
    vertices: Sequence[Sequence[float]]
    edges: Sequence[Sequence[int]]
    material_radius: float
    joint_hardware_envelopes: Sequence[Mapping[str, Any]] | None


def validate_collision_entity_contract(
    contract: BranchedCenterlineContract,
) -> dict[str, Any]:
    """Audit whether a branched link is explicitly representable and ready.

    Readiness requires a connected acyclic edge set, a strictly positive
    material radius, and explicit joint-hardware envelopes.  Geometry
    representability must never be interpreted as safety or manufacturability.
    """

    reasons: list[str] = []
    vertices: tuple[Point, ...] = ()
    edges: tuple[tuple[int, int], ...] = ()
    geometry_representable = True
    try:
        vertices = tuple((float(point[0]), float(point[1])) for point in contract.vertices)
        edges = tuple((int(edge[0]), int(edge[1])) for edge in contract.edges)
    except (IndexError, TypeError, ValueError):
        geometry_representable = False
    if (
        not isinstance(contract.object_id, str)
        or not contract.object_id
        or len(vertices) < 2
        or not all(isfinite(value) for point in vertices for value in point)
        or not edges
    ):
        geometry_representable = False
    if geometry_representable:
        normalised_edges = {frozenset(edge) for edge in edges}
        if (
            len(normalised_edges) != len(edges)
            or any(
                first == second
                or first < 0
                or second < 0
                or first >= len(vertices)
                or second >= len(vertices)
                or hypot(
                    vertices[first][0] - vertices[second][0],
                    vertices[first][1] - vertices[second][1],
                )
                <= 1e-14
                for first, second in edges
            )
            or len(edges) != len(vertices) - 1
            or not _edge_graph_connected(len(vertices), edges)
        ):
            geometry_representable = False
    if not geometry_representable:
        reasons.append("BRANCHED_CENTERLINE_EDGE_TREE_INVALID")

    try:
        radius = float(contract.material_radius)
    except (TypeError, ValueError):
        radius = 0.0
    material_radius_declared = isfinite(radius) and radius > 0.0
    if not material_radius_declared:
        reasons.append("POSITIVE_MATERIAL_RADIUS_REQUIRED")

    hardware_declared = bool(contract.joint_hardware_envelopes)
    if not hardware_declared:
        reasons.append("JOINT_HARDWARE_ENVELOPES_MISSING")
    ready = geometry_representable and material_radius_declared and hardware_declared
    if ready:
        reasons.append("ENTITY_CONTRACT_READY_FOR_DOWNSTREAM_ENCODING")
    else:
        reasons.append("NOT_A_COLLISION_SAFETY_OR_MANUFACTURING_CERTIFICATE")
    return {
        "schema_version": "branched-centerline-collision-entity-contract.v1",
        "object_id": contract.object_id,
        "geometry_contract": "BRANCHED_CENTERLINE_EDGE_TREE",
        "geometry_representable": geometry_representable,
        "material_radius_declared": material_radius_declared,
        "material_radius": radius if material_radius_declared else None,
        "joint_hardware_envelopes": "DECLARED" if hardware_declared else "MISSING",
        "readiness": "READY_FOR_DOWNSTREAM_ENCODING" if ready else "NOT_READY",
        "collision_safety": "UNKNOWN",
        "manufacturability": "NOT_PROVEN",
        "reason_codes": reasons,
    }


def _edge_graph_connected(vertex_count: int, edges: Sequence[tuple[int, int]]) -> bool:
    adjacency = [set() for _ in range(vertex_count)]
    for first, second in edges:
        adjacency[first].add(second)
        adjacency[second].add(first)
    visited = {0}
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for neighbour in adjacency[current] - visited:
            visited.add(neighbour)
            frontier.append(neighbour)
    return len(visited) == vertex_count


@dataclass(frozen=True, slots=True)
class DeferredPoseBoxPair:
    """A pair requiring a separate theorem, never a contact permission."""

    first_object_id: str
    second_object_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class SharedJointLocalExclusion:
    """Local pin positions for the bounded shared-joint contact semantics."""

    first_object_id: str
    second_object_id: str
    first_local_position: Sequence[float]
    second_local_position: Sequence[float]


@dataclass(frozen=True, slots=True)
class PoseBoxDisplacementWitness:
    object_id: str
    center_pose: tuple[float, float, float]
    translation_radius: float
    local_radius: float
    angle_radius: float
    maximum_displacement: float

    def payload(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "center_pose": list(self.center_pose),
            "translation_radius": self.translation_radius,
            "local_radius": self.local_radius,
            "angle_radius": self.angle_radius,
            "maximum_displacement": self.maximum_displacement,
        }


@dataclass(frozen=True, slots=True)
class PoseBoxPairWitness:
    first_object_id: str
    second_object_id: str
    status: str
    center_gap: float
    first_displacement_bound: float
    second_displacement_bound: float
    lower_bound_gap: float | None
    reason: str
    required_clearance: float | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "first_object_id": self.first_object_id,
            "second_object_id": self.second_object_id,
            "status": self.status,
            "center_gap": self.center_gap,
            "first_displacement_bound": self.first_displacement_bound,
            "second_displacement_bound": self.second_displacement_bound,
            "lower_bound_gap": self.lower_bound_gap,
            "required_clearance": self.required_clearance,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class PoseBoxClearanceCertificate:
    status: str
    required_clearance: float
    global_witness: PoseBoxPairWitness | None
    pair_witnesses: tuple[PoseBoxPairWitness, ...]
    displacement_witnesses: tuple[PoseBoxDisplacementWitness, ...]
    deferred_pairs: tuple[tuple[str, str], ...]
    full_pair_set_collision_free: str
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "proof_status": self.status,
            "verification_authority": "RIGID_POSE_BOX_HAUSDORFF_DISPLACEMENT_BOUND",
            "required_clearance": self.required_clearance,
            "global_witness": (
                self.global_witness.payload() if self.global_witness is not None else None
            ),
            "pair_witnesses": [item.payload() for item in self.pair_witnesses],
            "displacement_witnesses": [
                item.payload() for item in self.displacement_witnesses
            ],
            "deferred_pairs": [list(pair) for pair in self.deferred_pairs],
            "full_pair_set_collision_free": self.full_pair_set_collision_free,
            "reason_codes": list(self.reason_codes),
        }


def rigid_pose_box_displacement_bound(
    envelope: LocalRigidEnvelope,
) -> PoseBoxDisplacementWitness:
    """Return an outward-rounded Hausdorff displacement bound for one object.

    Invalid envelopes raise ``ValueError`` in this low-level helper.  The
    certificate entry point catches validation errors and fails closed.
    """

    points, error = _validate_envelope(envelope)
    if error is not None:
        raise ValueError(error)
    assert points is not None
    x_center, x_radius = _center_radius(envelope.pose_box.x_bounds)
    y_center, y_radius = _center_radius(envelope.pose_box.y_bounds)
    angle_center, angle_radius = _center_radius(envelope.pose_box.angle_bounds)
    translation_radius = _up(hypot(x_radius, y_radius))
    point_radius = max(_up(hypot(x, y)) for x, y in points)
    local_radius = _up(point_radius + float(envelope.effective_radius))
    rotational_radius = _up(local_radius * angle_radius)
    maximum_displacement = _up(translation_radius + rotational_radius)
    return PoseBoxDisplacementWitness(
        envelope.object_id,
        (x_center, y_center, angle_center),
        translation_radius,
        local_radius,
        angle_radius,
        maximum_displacement,
    )


def certify_pose_box_clearance(
    objects: Sequence[LocalRigidEnvelope],
    *,
    required_clearance: float,
    constrained_pairs: Sequence[Sequence[str]] | None = None,
    deferred_pairs: Sequence[DeferredPoseBoxPair] = (),
    shared_joint_exclusions: Sequence[SharedJointLocalExclusion] = (),
    pair_required_clearances: Mapping[tuple[str, str], float] | None = None,
) -> PoseBoxClearanceCertificate:
    """Certify declared object pairs throughout simultaneous rigid pose boxes.

    A clear pair must satisfy a *strict* lower-bound inequality.  Deferred
    pairs remain visible in the evidence and force a partial result; they are
    not interpreted as permitted contact.
    """

    try:
        clearance = float(required_clearance)
    except (TypeError, ValueError):
        return _invalid(0.0, "REQUIRED_CLEARANCE_INVALID")
    if not isfinite(clearance) or clearance < 0.0:
        return _invalid(clearance, "REQUIRED_CLEARANCE_INVALID")
    if len(objects) < 2:
        return _invalid(clearance, "AT_LEAST_TWO_OBJECTS_REQUIRED")

    by_id: dict[str, LocalRigidEnvelope] = {}
    displacement_by_id: dict[str, PoseBoxDisplacementWitness] = {}
    for envelope in objects:
        if not isinstance(envelope.object_id, str) or not envelope.object_id:
            return _invalid(clearance, "OBJECT_ID_INVALID")
        if envelope.object_id in by_id:
            return _invalid(clearance, "OBJECT_ID_DUPLICATE")
        try:
            displacement = rigid_pose_box_displacement_bound(envelope)
        except (TypeError, ValueError):
            return _invalid(clearance, f"OBJECT_GEOMETRY_OR_POSE_BOX_INVALID:{envelope.object_id}")
        by_id[envelope.object_id] = envelope
        displacement_by_id[envelope.object_id] = displacement

    pairs, pair_error = _normalise_pairs(tuple(by_id), constrained_pairs)
    if pair_error is not None:
        return _invalid(clearance, pair_error)
    overrides = {}
    if pair_required_clearances is not None:
        if not isinstance(pair_required_clearances, Mapping):
            return _invalid(clearance, "PAIR_REQUIRED_CLEARANCE_INVALID")
        for pair, value in pair_required_clearances.items():
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not all(isinstance(item, str) for item in pair)
                    or frozenset(pair) not in {frozenset(p) for p in pairs}
                    or frozenset(pair) in overrides or isinstance(value, bool)
                    or not isinstance(value, (float, int)) or not isfinite(value) or value < 0.):
                return _invalid(clearance, "PAIR_REQUIRED_CLEARANCE_INVALID")
            overrides[frozenset(pair)] = float(value)
    deferred, deferred_error = _normalise_deferred_pairs(deferred_pairs, by_id, set(pairs))
    if deferred_error is not None:
        return _invalid(clearance, deferred_error)
    shared_exclusions, shared_error = _normalise_shared_joint_exclusions(
        shared_joint_exclusions, by_id, set(pairs), set(deferred)
    )
    if shared_error is not None:
        return _invalid(clearance, shared_error)

    center_objects = {
        object_id: _center_object(envelope, displacement_by_id[object_id])
        for object_id, envelope in by_id.items()
    }
    witnesses: list[PoseBoxPairWitness] = []
    for first_id, second_id in pairs:
        first_displacement = displacement_by_id[first_id].maximum_displacement
        second_displacement = displacement_by_id[second_id].maximum_displacement
        exact = screen_discrete_envelopes(
            (center_objects[first_id], center_objects[second_id])
        )
        if (
            exact.status is DiscreteEnvelopeStatus.INVALID
            or exact.nearest_forbidden_pair is None
        ):
            return _invalid(clearance, f"CENTER_PAIR_SCREEN_INVALID:{first_id}:{second_id}")
        center_gap = _down(float(exact.nearest_forbidden_pair.minimum_gap))
        key = frozenset((first_id, second_id))
        pair_clearance = overrides.get(key, clearance)
        if key in deferred:
            witnesses.append(
                PoseBoxPairWitness(
                    first_id,
                    second_id,
                    "DEFERRED_UNKNOWN",
                    center_gap,
                    first_displacement,
                    second_displacement,
                    None,
                    deferred[key],
                )
            )
            continue
        if key in shared_exclusions:
            shared_witness = _shared_joint_pair_witness(
                by_id[first_id],
                by_id[second_id],
                shared_exclusions[key],
                pair_clearance,
            )
            if shared_witness is None:
                witnesses.append(
                    PoseBoxPairWitness(
                        first_id,
                        second_id,
                        "NOT_PROVEN",
                        center_gap,
                        first_displacement,
                        second_displacement,
                        None,
                        "SHARED_JOINT_LOCAL_EXCLUSION_NOT_CERTIFIED",
                    )
                )
            else:
                witnesses.append(shared_witness)
            continue
        lower_bound = _down(center_gap - first_displacement - second_displacement)
        pair_status = "CERTIFIED" if lower_bound > pair_clearance else "NOT_PROVEN"
        witnesses.append(
            PoseBoxPairWitness(
                first_id,
                second_id,
                pair_status,
                center_gap,
                first_displacement,
                second_displacement,
                lower_bound,
                (
                    "STRICT_HAUSDORFF_PAIR_GAP_LOWER_BOUND"
                    if pair_status == "CERTIFIED"
                    else "POSE_BOX_LOWER_BOUND_NOT_STRICTLY_CLEAR"
                ),
            )
        )

    witnesses = [replace(item, required_clearance=overrides.get(
        frozenset((item.first_object_id, item.second_object_id)), clearance)) for item in witnesses]
    evaluated = [item for item in witnesses if item.status != "DEFERRED_UNKNOWN"]
    failed = [item for item in evaluated if item.status != "CERTIFIED"]
    deferred_witnesses = [item for item in witnesses if item.status == "DEFERRED_UNKNOWN"]
    comparable = [item for item in witnesses if item.lower_bound_gap is not None]
    global_witness = (
        min(comparable, key=lambda item: (float(item.lower_bound_gap), item.first_object_id, item.second_object_id))
        if comparable
        else (witnesses[0] if witnesses else None)
    )
    if failed:
        status = "UNKNOWN"
    elif deferred_witnesses:
        status = "PARTIAL_NON_DEFERRED_PAIRS_CERTIFIED"
    else:
        status = "CERTIFIED"
    reasons = [
        "POSE_BOX_CONTAINS_CONTINUOUS_RIGID_STATE",
        "TRANSLATION_RADIUS_PLUS_LOCAL_RADIUS_TIMES_ANGLE_RADIUS",
        "PAIR_DISTANCE_IS_HAUSDORFF_LIPSCHITZ",
        "CENTER_POSE_EXACT_ENTITY_GAP",
        "OUTWARD_ROUNDED_BOUND_ARITHMETIC",
    ]
    if failed:
        reasons.append("POSE_BOX_LOWER_BOUND_NOT_STRICTLY_CLEAR")
    if deferred_witnesses:
        reasons.extend(
            (
                "DEFERRED_PAIRS_REMAIN_UNKNOWN",
                "NO_BLANKET_SHARED_JOINT_OR_COMMON_EDGE_PERMISSION",
            )
        )
    return PoseBoxClearanceCertificate(
        status,
        clearance,
        global_witness,
        tuple(witnesses),
        tuple(displacement_by_id[object_id] for object_id in sorted(displacement_by_id)),
        tuple((item.first_object_id, item.second_object_id) for item in deferred_witnesses),
        (
            "PROVEN_FOR_DECLARED_CONSTRAINED_PAIRS"
            if status == "CERTIFIED"
            else "NOT_PROVEN"
        ),
        tuple(reasons),
    )


def _shared_joint_pair_witness(
    first: LocalRigidEnvelope,
    second: LocalRigidEnvelope,
    exclusion: SharedJointLocalExclusion,
    required_clearance: float,
) -> PoseBoxPairWitness | None:
    first_branches = _trimmed_local_branches(
        first,
        exclusion.first_local_position,
        first.effective_radius + second.effective_radius + required_clearance,
    )
    second_branches = _trimmed_local_branches(
        second,
        exclusion.second_local_position,
        first.effective_radius + second.effective_radius + required_clearance,
    )
    if not first_branches or not second_branches:
        return None
    candidates: list[tuple[float, float, float, float]] = []
    for first_branch in first_branches:
        first_displacement = rigid_pose_box_displacement_bound(first_branch)
        first_center = _center_object(first_branch, first_displacement)
        for second_branch in second_branches:
            second_displacement = rigid_pose_box_displacement_bound(second_branch)
            second_center = _center_object(second_branch, second_displacement)
            exact = screen_discrete_envelopes((first_center, second_center))
            if (
                exact.status is DiscreteEnvelopeStatus.INVALID
                or exact.nearest_forbidden_pair is None
            ):
                return None
            center_gap = _down(float(exact.nearest_forbidden_pair.minimum_gap))
            lower = _down(
                center_gap
                - first_displacement.maximum_displacement
                - second_displacement.maximum_displacement
            )
            candidates.append(
                (
                    lower,
                    center_gap,
                    first_displacement.maximum_displacement,
                    second_displacement.maximum_displacement,
                )
            )
    lower, center_gap, first_bound, second_bound = min(candidates, key=lambda item: item[0])
    certified = lower > required_clearance
    return PoseBoxPairWitness(
        first.object_id,
        second.object_id,
        "CERTIFIED" if certified else "NOT_PROVEN",
        center_gap,
        first_bound,
        second_bound,
        lower,
        (
            "SHARED_JOINT_LOCAL_CONTACT_EXCLUDED"
            if certified
            else "SHARED_JOINT_RESIDUAL_LOWER_BOUND_NOT_STRICTLY_CLEAR"
        ),
    )


def _trimmed_local_branches(
    envelope: LocalRigidEnvelope,
    joint_position: Sequence[float],
    exclusion_distance: float,
) -> tuple[LocalRigidEnvelope, ...]:
    if envelope.geometry_type != "POLYLINE":
        return ()
    try:
        joint = (float(joint_position[0]), float(joint_position[1]))
        points = tuple((float(point[0]), float(point[1])) for point in envelope.local_points)
    except (IndexError, TypeError, ValueError):
        return ()
    indices = [
        index
        for index, point in enumerate(points)
        if hypot(point[0] - joint[0], point[1] - joint[1]) <= 1e-9
    ]
    if len(indices) != 1:
        return ()
    index = indices[0]
    raw_branches: list[tuple[Point, ...]] = []
    if index > 0:
        raw_branches.append(tuple(reversed(points[: index + 1])))
    if index < len(points) - 1:
        raw_branches.append(points[index:])
    trimmed: list[LocalRigidEnvelope] = []
    for branch_index, branch in enumerate(raw_branches):
        residual = _trim_points_from_start(branch, exclusion_distance)
        if residual is not None:
            trimmed.append(
                LocalRigidEnvelope(
                    f"{envelope.object_id}#shared-residual-{branch_index}",
                    "POLYLINE",
                    residual,
                    envelope.effective_radius,
                    envelope.pose_box,
                )
            )
    return tuple(trimmed)


def _trim_points_from_start(
    points: Sequence[Point], distance: float
) -> tuple[Point, ...] | None:
    ordered = list(points)
    remaining = float(distance)
    while len(ordered) >= 2:
        start, end = ordered[0], ordered[1]
        length = hypot(end[0] - start[0], end[1] - start[1])
        if length <= 1e-14:
            return None
        if remaining < length:
            ratio = remaining / length
            ordered[0] = (
                start[0] + ratio * (end[0] - start[0]),
                start[1] + ratio * (end[1] - start[1]),
            )
            return tuple(ordered)
        remaining -= length
        ordered.pop(0)
    return None


def _validate_envelope(
    envelope: LocalRigidEnvelope,
) -> tuple[tuple[Point, ...] | None, str | None]:
    if envelope.geometry_type not in {"POLYLINE", "POLYGON"}:
        return None, "GEOMETRY_TYPE_UNSUPPORTED"
    try:
        points = tuple((float(point[0]), float(point[1])) for point in envelope.local_points)
        radius = float(envelope.effective_radius)
    except (IndexError, TypeError, ValueError):
        return None, "LOCAL_GEOMETRY_INVALID"
    required_count = 2 if envelope.geometry_type == "POLYLINE" else 3
    if len(points) < required_count or not all(
        isfinite(value) and abs(value) <= _MAX_CERTIFIABLE_MAGNITUDE
        for point in points
        for value in point
    ):
        return None, "LOCAL_GEOMETRY_INVALID"
    if not isfinite(radius) or radius < 0.0 or (
        envelope.geometry_type == "POLYGON" and radius != 0.0
    ):
        return None, "EFFECTIVE_RADIUS_INVALID"
    for bounds in (
        envelope.pose_box.x_bounds,
        envelope.pose_box.y_bounds,
        envelope.pose_box.angle_bounds,
    ):
        if not _valid_bounds(bounds):
            return None, "POSE_BOX_INVALID"
    return points, None


def _valid_bounds(bounds: Sequence[float]) -> bool:
    try:
        lower, upper = float(bounds[0]), float(bounds[1])
    except (IndexError, TypeError, ValueError):
        return False
    return (
        len(bounds) == 2
        and isfinite(lower)
        and isfinite(upper)
        and abs(lower) <= _MAX_CERTIFIABLE_MAGNITUDE
        and abs(upper) <= _MAX_CERTIFIABLE_MAGNITUDE
        and lower <= upper
    )


def _center_radius(bounds: Sequence[float]) -> tuple[float, float]:
    lower, upper = float(bounds[0]), float(bounds[1])
    center = lower + (upper - lower) / 2.0
    radius = _up(max(abs(lower - center), abs(upper - center)))
    return center, radius


def _center_object(
    envelope: LocalRigidEnvelope, displacement: PoseBoxDisplacementWitness
) -> EnvelopeObject:
    x, y, angle = displacement.center_pose
    cosine, sine = cos(angle), sin(angle)
    points = tuple(
        (
            x + cosine * float(point[0]) - sine * float(point[1]),
            y + sine * float(point[0]) + cosine * float(point[1]),
        )
        for point in envelope.local_points
    )
    if envelope.geometry_type == "POLYLINE":
        return PolylineEnvelope(envelope.object_id, points, float(envelope.effective_radius))
    return PolygonObstacle(envelope.object_id, points)


def _normalise_pairs(
    object_ids: tuple[str, ...], constrained_pairs: Sequence[Sequence[str]] | None
) -> tuple[tuple[tuple[str, str], ...], str | None]:
    known = set(object_ids)
    raw_pairs = (
        tuple((object_ids[index], second) for index in range(len(object_ids)) for second in object_ids[index + 1 :])
        if constrained_pairs is None
        else constrained_pairs
    )
    normalised: dict[PairKey, tuple[str, str]] = {}
    for pair in raw_pairs:
        if len(pair) != 2:
            return (), "CONSTRAINED_PAIR_INVALID"
        first, second = str(pair[0]), str(pair[1])
        key = frozenset((first, second))
        if first not in known or second not in known:
            return (), "CONSTRAINED_PAIR_REFERENCES_UNKNOWN_OBJECT"
        if first == second or len(key) != 2 or key in normalised:
            return (), "CONSTRAINED_PAIR_INVALID_OR_DUPLICATE"
        normalised[key] = (first, second)
    if not normalised:
        return (), "CONSTRAINED_PAIRS_REQUIRED"
    return tuple(normalised.values()), None


def _normalise_deferred_pairs(
    deferred_pairs: Sequence[DeferredPoseBoxPair],
    objects: Mapping[str, LocalRigidEnvelope],
    constrained: set[tuple[str, str]],
) -> tuple[dict[PairKey, str], str | None]:
    constrained_keys = {frozenset(pair) for pair in constrained}
    result: dict[PairKey, str] = {}
    for item in deferred_pairs:
        first, second, reason = (
            str(item.first_object_id),
            str(item.second_object_id),
            str(item.reason),
        )
        key = frozenset((first, second))
        if (
            first not in objects
            or second not in objects
            or first == second
            or len(key) != 2
            or key not in constrained_keys
            or key in result
            or not reason
        ):
            return {}, "DEFERRED_PAIR_INVALID_OR_DUPLICATE"
        result[key] = reason
    return result, None


def _normalise_shared_joint_exclusions(
    exclusions: Sequence[SharedJointLocalExclusion],
    objects: Mapping[str, LocalRigidEnvelope],
    constrained: set[tuple[str, str]],
    deferred: set[PairKey],
) -> tuple[dict[PairKey, SharedJointLocalExclusion], str | None]:
    constrained_keys = {frozenset(pair) for pair in constrained}
    result: dict[PairKey, SharedJointLocalExclusion] = {}
    for item in exclusions:
        first, second = str(item.first_object_id), str(item.second_object_id)
        key = frozenset((first, second))
        try:
            positions = (
                float(item.first_local_position[0]),
                float(item.first_local_position[1]),
                float(item.second_local_position[0]),
                float(item.second_local_position[1]),
            )
        except (IndexError, TypeError, ValueError):
            return {}, "SHARED_JOINT_LOCAL_EXCLUSION_INVALID"
        if (
            first not in objects
            or second not in objects
            or first == second
            or len(key) != 2
            or key not in constrained_keys
            or key in deferred
            or key in result
            or objects[first].geometry_type != "POLYLINE"
            or objects[second].geometry_type != "POLYLINE"
            or not all(isfinite(value) for value in positions)
        ):
            return {}, "SHARED_JOINT_LOCAL_EXCLUSION_INVALID"
        result[key] = item
    return result, None


def _invalid(clearance: float, reason: str) -> PoseBoxClearanceCertificate:
    return PoseBoxClearanceCertificate(
        "INVALID",
        clearance,
        None,
        (),
        (),
        (),
        "NOT_PROVEN",
        (reason,),
    )


def _down(value: float) -> float:
    return nextafter(value, -inf)


def _up(value: float) -> float:
    return nextafter(value, inf)
