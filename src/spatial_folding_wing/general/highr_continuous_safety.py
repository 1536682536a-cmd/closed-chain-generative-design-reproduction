"""Fail-closed continuous safety gate for 4R--10R motion traces.

The high-R dimensional and continuation modules deliberately produce finite
exploratory samples.  This module is the boundary between those diagnostics
and a continuous clearance claim.  A sampled closure run alone is never
enough: callers must provide an independent, declared single-branch
certificate and Hausdorff displacement-rate bounds for every supplied object.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Any

from ..collision import (
    CommonEdgeDepartureCertificate,
    CommonEdgeProofStatus,
    ContinuousKinematicCertificate,
    ContinuousMotionProofStatus,
    MotionEnvelopePose,
    PolygonObstacle,
    PolylineEnvelope,
    prove_continuous_motion_envelopes,
    screen_discrete_envelopes,
    screen_discrete_motion_envelopes,
    verify_common_edge_departure_certificate,
)
from .highr_dimensional import HighRClosureResidualRun, HighRDimensionalSeed
from .highr_interval_branch_certificate import HighRIntervalBranchCertificate
from .highr_speed_certificate import HighRObjectSpeedCertificate


@dataclass(frozen=True, slots=True)
class HighRKinematicCertificate:
    """Independent continuous-branch evidence required by the safety gate."""

    branch_continuity: str
    minimum_jacobian_singular_value: float
    maximum_closure_residual: float
    closure_residual_tolerance: float
    object_speed_bounds_certified: bool = False
    shared_joint_local_exclusion_certified: bool = False

    def valid(self) -> bool:
        return (
            self.branch_continuity == "SINGLE_BRANCH_NON_SINGULAR"
            and isfinite(self.minimum_jacobian_singular_value)
            and self.minimum_jacobian_singular_value > 0.0
            and isfinite(self.maximum_closure_residual)
            and isfinite(self.closure_residual_tolerance)
            and self.closure_residual_tolerance >= 0.0
            and self.maximum_closure_residual <= self.closure_residual_tolerance
            and self.object_speed_bounds_certified
        )


@dataclass(frozen=True, slots=True)
class HighRContinuousSafetyWitness:
    """Lipschitz lower-bound evidence for one high-R object pair."""

    interval_index: int
    start_parameter: float
    end_parameter: float
    first_object_id: str
    second_object_id: str
    endpoint_gap: float
    displacement_bound: float
    lower_bound_gap: float


@dataclass(frozen=True, slots=True)
class HighRContinuousSafetyResult:
    """Continuous safety status; ``PROVEN`` is deliberately hard to obtain."""

    status: str
    proof_status: str
    required_clearance: float
    global_lower_bound: float | None
    branch_continuity: str
    minimum_jacobian_singular_value: float | None
    object_speed_bounds: Mapping[str, float]
    interval_witnesses: tuple[HighRContinuousSafetyWitness, ...]
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "proof_status": self.proof_status,
            "verification_authority": (
                "HIGH_R_KINEMATIC_LIPSCHITZ_CERTIFICATE"
                if self.status == "PROVEN"
                else "FAIL_CLOSED_HIGH_R_SAFETY_GATE"
            ),
            "required_clearance": self.required_clearance,
            "global_lower_bound": self.global_lower_bound,
            "branch_continuity": self.branch_continuity,
            "minimum_jacobian_singular_value": self.minimum_jacobian_singular_value,
            "object_speed_bounds": dict(self.object_speed_bounds),
            "interval_witnesses": [
                {
                    "interval_index": witness.interval_index,
                    "start_parameter": witness.start_parameter,
                    "end_parameter": witness.end_parameter,
                    "first_object_id": witness.first_object_id,
                    "second_object_id": witness.second_object_id,
                    "endpoint_gap": witness.endpoint_gap,
                    "displacement_bound": witness.displacement_bound,
                    "lower_bound_gap": witness.lower_bound_gap,
                }
                for witness in self.interval_witnesses
            ],
            "reason_codes": list(self.reason_codes),
        }


def prove_high_r_continuous_safety(
    seed: HighRDimensionalSeed,
    run: HighRClosureResidualRun,
    poses: Sequence[MotionEnvelopePose],
    *,
    required_clearance: float,
    object_speed_bounds: Mapping[str, float] | None = None,
    object_body_ids: Mapping[str, str] | None = None,
    kinematic_certificate: HighRKinematicCertificate | Mapping[str, Any] | None = None,
    wing_object_ids: Sequence[str] = (),
    initial_common_edge: Sequence[Sequence[float]] | None = None,
    common_edge_departure_certificate: CommonEdgeDepartureCertificate | None = None,
    interval_branch_certificate: HighRIntervalBranchCertificate | None = None,
    object_speed_certificate: HighRObjectSpeedCertificate | None = None,
    shared_joint_local_exclusion_certified: bool = False,
) -> HighRContinuousSafetyResult:
    """Audit a 4R--10R trace under explicit continuous-motion assumptions.

    ``run`` and ``poses`` are only finite evidence.  The function returns
    ``UNKNOWN`` unless ``kinematic_certificate`` establishes one continuous,
    non-singular assembly branch and the supplied rates are certified
    Hausdorff displacement bounds.  A low conservative bound also remains
    ``UNKNOWN`` because it is not an observed collision.
    """

    invalid = _validate_request(seed, run, poses, required_clearance, wing_object_ids)
    if invalid is not None:
        return _unknown(required_clearance, invalid)
    certificate = _coerce_certificate(kinematic_certificate)
    if interval_branch_certificate is not None or object_speed_certificate is not None:
        if kinematic_certificate is not None or object_speed_bounds is not None:
            return _unknown(required_clearance, "CERTIFICATE_INPUT_PATHS_AMBIGUOUS")
        composed, composed_rates, composed_body_ids, compose_error = (
            _compose_independent_certificates(
                seed,
                run,
                poses,
                interval_branch_certificate,
                object_speed_certificate,
                shared_joint_local_exclusion_certified,
            )
        )
        if compose_error is not None:
            return _unknown(required_clearance, compose_error)
        certificate = composed
        object_speed_bounds = composed_rates
        object_body_ids = composed_body_ids
    if certificate is None or not certificate.valid():
        return _unknown(required_clearance, "HIGH_R_CONTINUOUS_CERTIFICATE_REQUIRED")
    rates, rate_error = _normalise_rates(poses, object_speed_bounds)
    if rate_error is not None:
        return _unknown(required_clearance, rate_error)
    body_ids, body_error = _normalise_body_ids(seed, poses, object_body_ids)
    if body_error is not None:
        return _unknown(required_clearance, body_error, certificate=certificate, rates=rates)

    wing_pair = frozenset(str(value) for value in wing_object_ids)
    common_edge_proven = False
    if initial_common_edge is not None:
        edge_error = _validate_initial_edge(poses[0], wing_pair, initial_common_edge)
        if edge_error is not None:
            return _unknown(required_clearance, edge_error)
        if not any(pose.motion_parameter > 0.0 for pose in poses[1:]):
            return _unknown(
                required_clearance,
                "INITIAL_COMMON_EDGE_REQUIRES_POST_INITIAL_INTERVAL",
            )
        fixed, moving = _wing_polygons(poses[0], wing_pair)
        if fixed is None or moving is None:
            return _unknown(required_clearance, "INITIAL_COMMON_EDGE_WING_POLYGONS_REQUIRED")
        departure = verify_common_edge_departure_certificate(
            fixed.boundary,
            moving.boundary,
            initial_common_edge,
            motion_parameters=tuple(pose.motion_parameter for pose in poses),
            certificate=common_edge_departure_certificate,
        )
        if departure.status is not CommonEdgeProofStatus.PROVEN:
            return _unknown(
                required_clearance,
                f"INITIAL_COMMON_EDGE_CONTINUOUS_DEPARTURE_NOT_PROVEN:{departure.reason}",
                certificate=certificate,
                rates=rates,
            )
        endpoint_error = _validate_post_initial_wing_endpoints(poses, wing_pair)
        if endpoint_error is not None:
            return _unknown(
                required_clearance, endpoint_error, certificate=certificate, rates=rates
            )
        common_edge_proven = True

    constrained_pairs = _cross_body_obstacle_pairs(
        poses[0], body_ids, wing_pair if common_edge_proven else frozenset()
    )
    constrained_pair_set = {frozenset(pair) for pair in constrained_pairs}

    generic_poses = (
        tuple(_poses_without_obstacle(poses, object_id) for object_id in sorted(wing_pair))
        if common_edge_proven
        else (tuple(poses),)
    )
    for trace in generic_poses:
        trace_object_ids = {
            item.object_id for pose in trace for item in (*pose.links, *pose.obstacles)
        }
        trace_pairs = tuple(
            pair for pair in constrained_pairs if set(pair).issubset(trace_object_ids)
        )
        generic = prove_continuous_motion_envelopes(
            trace,
            required_clearance=required_clearance,
            object_displacement_rates=rates,
            constrained_obstacle_pairs=trace_pairs,
            kinematic_certificate=ContinuousKinematicCertificate(
                branch_continuity=certificate.branch_continuity,
                object_displacement_rates_certified=certificate.object_speed_bounds_certified,
                shared_joint_local_exclusion_certified=(
                    certificate.shared_joint_local_exclusion_certified
                ),
                interpolation_model=(
                    "DECLARED_CONTINUOUS_KINEMATIC_BRANCH_WITH_HAUSDORFF_RATES"
                ),
            ),
        )
        if generic.status is not ContinuousMotionProofStatus.PROVEN_UNDER_DECLARED_MODEL:
            generic_witnesses = _highr_witnesses_from_kinematic(generic, rates)
            return _unknown(
                required_clearance,
                f"GENERIC_CONTINUOUS_ENVELOPE_GATE:{generic.reason}",
                generic_witnesses,
                certificate=certificate,
                lower_bound=(
                    min(item.lower_bound_gap for item in generic_witnesses)
                    if generic_witnesses
                    else None
                ),
                rates=rates,
            )

    witnesses: list[HighRContinuousSafetyWitness] = []
    for index, (first, second) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        interval_traces = (
            tuple(
                _poses_without_obstacle((first, second), object_id)
                for object_id in sorted(wing_pair)
            )
            if common_edge_proven
            else ((first, second),)
        )
        for interval_trace in interval_traces:
            screen = screen_discrete_motion_envelopes(
                interval_trace, required_clearance=required_clearance
            )
            if screen.status.value == "INVALID":
                return _unknown(required_clearance, f"INTERVAL_{index}_DISCRETE_SCREEN_INVALID")
            if (
                screen.global_witness is not None
                and screen.global_witness.minimum_gap < required_clearance
            ):
                return _unknown(
                    required_clearance,
                    f"INTERVAL_{index}_DISCRETE_ENTITY_CLEARANCE_BELOW_REQUIRED",
                )
        first_result = screen_discrete_envelopes((*first.links, *first.obstacles))
        second_result = screen_discrete_envelopes((*second.links, *second.obstacles))
        first_pairs = {
            frozenset((item.first_object_id, item.second_object_id)): item
            for item in first_result.pair_clearances
        }
        second_pairs = {
            frozenset((item.first_object_id, item.second_object_id)): item
            for item in second_result.pair_clearances
        }
        if set(first_pairs) != set(second_pairs):
            return _unknown(required_clearance, f"INTERVAL_{index}_OBJECT_SET_CHANGED")
        shared = _shared_pairs(first, second)
        first_link_ids = {item.object_id for item in first.links}
        delta = float(second.motion_parameter) - float(first.motion_parameter)
        for pair, first_pair in first_pairs.items():
            if pair in shared:
                continue
            if not (pair & first_link_ids or pair == wing_pair or pair in constrained_pair_set):
                continue
            if common_edge_proven and pair == wing_pair:
                continue
            second_pair = second_pairs[pair]
            endpoint_gap = min(first_pair.minimum_gap, second_pair.minimum_gap)
            displacement = (
                rates[first_pair.first_object_id] + rates[first_pair.second_object_id]
            ) * delta
            witnesses.append(
                HighRContinuousSafetyWitness(
                    index,
                    float(first.motion_parameter),
                    float(second.motion_parameter),
                    first_pair.first_object_id,
                    first_pair.second_object_id,
                    endpoint_gap,
                    displacement,
                    endpoint_gap - displacement,
                )
            )

    if not witnesses:
        return _unknown(required_clearance, "NO_CONSTRAINED_OBJECT_PAIRS")
    lower_bound = min(witness.lower_bound_gap for witness in witnesses)
    if lower_bound < required_clearance:
        return _unknown(
            required_clearance,
            "KINEMATIC_LIPSCHITZ_BOUND_BELOW_REQUIRED_CLEARANCE",
            witnesses,
            certificate,
            lower_bound,
            rates,
        )
    return HighRContinuousSafetyResult(
        "PROVEN",
        "PROVEN",
        required_clearance,
        lower_bound,
        certificate.branch_continuity,
        certificate.minimum_jacobian_singular_value,
        rates,
        tuple(witnesses),
        (
            "HIGH_R_CONTINUOUS_SAFETY_PROVEN_UNDER_DECLARED_MODEL",
            "GENERIC_CONTINUOUS_ENVELOPE_GATE_PASSED",
            "ALL_CROSS_BODY_OBJECT_PAIRS_COVERED",
            *(
                ("INITIAL_COMMON_EDGE_CONTINUOUS_DEPARTURE_PROVEN",)
                if common_edge_proven
                else ()
            ),
        ),
    )


def _validate_request(
    seed: HighRDimensionalSeed,
    run: HighRClosureResidualRun,
    poses: Sequence[MotionEnvelopePose],
    required_clearance: float,
    wing_object_ids: Sequence[str],
) -> str | None:
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return "REQUIRED_CLEARANCE_INVALID"
    if run.seed != seed:
        return "SEED_AND_CLOSURE_RUN_MISMATCH"
    if not 4 <= len(seed.joint_pairs) <= 10:
        return "HIGH_R_JOINT_COUNT_OUT_OF_RANGE"
    if len(poses) < 2:
        return "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES"
    parameters = tuple(float(pose.motion_parameter) for pose in poses)
    if any(not isfinite(value) for value in parameters) or any(
        end <= start for start, end in zip(parameters[:-1], parameters[1:], strict=True)
    ):
        return "MOTION_PARAMETERS_MUST_BE_STRICTLY_INCREASING"
    if parameters[0] < 0.0 or parameters[-1] > 1.0:
        return "MOTION_PARAMETERS_OUT_OF_RANGE"
    run_parameters = tuple(sample.motion_parameter for sample in run.samples)
    if run_parameters != parameters:
        return "POSES_DO_NOT_MATCH_CLOSURE_RUN_PARAMETERS"
    if wing_object_ids and len(set(str(value) for value in wing_object_ids)) != 2:
        return "WING_OBJECT_IDS_REQUIRE_TWO_DISTINCT_IDS"
    return None


def _coerce_certificate(
    value: HighRKinematicCertificate | Mapping[str, Any] | None,
) -> HighRKinematicCertificate | None:
    if isinstance(value, HighRKinematicCertificate):
        return value
    if not isinstance(value, Mapping):
        return None
    try:
        return HighRKinematicCertificate(
            str(value.get("branch_continuity", "")),
            float(value["minimum_jacobian_singular_value"]),
            float(value["maximum_closure_residual"]),
            float(value["closure_residual_tolerance"]),
            bool(value.get("object_speed_bounds_certified", False)),
            bool(value.get("shared_joint_local_exclusion_certified", False)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _compose_independent_certificates(
    seed: HighRDimensionalSeed,
    run: HighRClosureResidualRun,
    poses: Sequence[MotionEnvelopePose],
    branch: HighRIntervalBranchCertificate | None,
    speed: HighRObjectSpeedCertificate | None,
    shared_joint_local_exclusion_certified: bool,
) -> tuple[
    HighRKinematicCertificate | None,
    dict[str, float],
    dict[str, str],
    str | None,
]:
    if branch is None or branch.status != "CERTIFIED":
        return None, {}, {}, "CERTIFIED_INTERVAL_BRANCH_EVIDENCE_REQUIRED"
    sigma = branch.minimum_jacobian_singular_value_lower_bound
    if sigma is None or not isfinite(sigma) or sigma <= 0.0:
        return None, {}, {}, "INTERVAL_JACOBIAN_LOWER_BOUND_INVALID"
    if (
        not branch.cells
        or any(
            not cell.strict_krawczyk_inclusion
            or cell.jacobian_singular_value_lower_bound < sigma
            for cell in branch.cells
        )
        or branch.cells[0].parameter_interval[0] != branch.parameter_domain[0]
        or branch.cells[-1].parameter_interval[1] != branch.parameter_domain[1]
        or any(
            first.parameter_interval[1] != second.parameter_interval[0]
            for first, second in zip(branch.cells[:-1], branch.cells[1:], strict=True)
        )
    ):
        return None, {}, {}, "INTERVAL_BRANCH_WITNESS_CHAIN_INVALID"
    parameters = tuple(float(pose.motion_parameter) for pose in poses)
    if branch.parameter_domain != (parameters[0], parameters[-1]):
        return None, {}, {}, "INTERVAL_BRANCH_DOMAIN_MISMATCH"
    if speed is None or speed.status != "CERTIFIED":
        return None, {}, {}, "CERTIFIED_OBJECT_SPEED_EVIDENCE_REQUIRED"
    if speed.topology_id != seed.topology_id or speed.seed_id != seed.seed_id:
        return None, {}, {}, "OBJECT_SPEED_CERTIFICATE_SEED_MISMATCH"
    used_sigma = speed.jacobian_singular_value_lower_bound_used
    if (
        used_sigma is None
        or not isfinite(used_sigma)
        or used_sigma <= 0.0
        or used_sigma > sigma
    ):
        return None, {}, {}, "OBJECT_SPEED_CERTIFICATE_JACOBIAN_BOUND_UNSAFE"
    maximum_residual = max(
        (float(sample.maximum_joint_residual) for sample in run.samples),
        default=float("inf"),
    )
    return (
        HighRKinematicCertificate(
            branch.branch_continuity,
            sigma,
            maximum_residual,
            run.closure_tolerance,
            True,
            shared_joint_local_exclusion_certified,
        ),
        dict(speed.object_speed_bounds),
        dict(speed.object_body_ids),
        None,
    )


def _normalise_body_ids(
    seed: HighRDimensionalSeed,
    poses: Sequence[MotionEnvelopePose],
    body_ids: Mapping[str, str] | None,
) -> tuple[dict[str, str], str | None]:
    if body_ids is None:
        return {}, "OBJECT_BODY_ASSIGNMENTS_REQUIRED"
    try:
        normalised = {str(object_id): str(body_id) for object_id, body_id in body_ids.items()}
    except (AttributeError, TypeError, ValueError):
        return {}, "OBJECT_BODY_ASSIGNMENTS_INVALID"
    object_ids = {item.object_id for pose in poses for item in (*pose.links, *pose.obstacles)}
    missing = object_ids.difference(normalised)
    if missing:
        return {}, f"OBJECT_BODY_ASSIGNMENT_MISSING:{sorted(missing)[0]}"
    extra = set(normalised).difference(object_ids)
    if extra:
        return {}, f"OBJECT_BODY_ASSIGNMENT_UNKNOWN_OBJECT:{sorted(extra)[0]}"
    unknown_bodies = set(normalised.values()).difference(seed.body_ids)
    if unknown_bodies:
        return {}, f"OBJECT_BODY_ASSIGNMENT_UNKNOWN_BODY:{sorted(unknown_bodies)[0]}"
    return normalised, None


def _cross_body_obstacle_pairs(
    pose: MotionEnvelopePose,
    body_ids: Mapping[str, str],
    common_edge_pair: frozenset[str],
) -> tuple[tuple[str, str], ...]:
    obstacle_ids = sorted(item.object_id for item in pose.obstacles)
    return tuple(
        (first_id, second_id)
        for index, first_id in enumerate(obstacle_ids)
        for second_id in obstacle_ids[index + 1 :]
        if body_ids[first_id] != body_ids[second_id]
        and frozenset((first_id, second_id)) != common_edge_pair
    )


def _highr_witnesses_from_kinematic(
    result: object, rates: Mapping[str, float]
) -> tuple[HighRContinuousSafetyWitness, ...]:
    interval = getattr(result, "interval_result", None)
    interval_witnesses = getattr(interval, "interval_witnesses", ())
    converted: list[HighRContinuousSafetyWitness] = []
    for witness in interval_witnesses:
        delta = float(witness.end_motion_parameter) - float(witness.start_motion_parameter)
        displacement = (
            rates[witness.first_object_id] + rates[witness.second_object_id]
        ) * delta
        converted.append(
            HighRContinuousSafetyWitness(
                witness.interval_index,
                witness.start_motion_parameter,
                witness.end_motion_parameter,
                witness.first_object_id,
                witness.second_object_id,
                witness.lower_bound_gap + displacement,
                displacement,
                witness.lower_bound_gap,
            )
        )
    return tuple(converted)


def _normalise_rates(
    poses: Sequence[MotionEnvelopePose], rates: Mapping[str, float] | None
) -> tuple[dict[str, float], str | None]:
    if rates is None:
        return {}, "OBJECT_SPEED_BOUNDS_REQUIRED"
    try:
        normalised = {str(key): float(value) for key, value in rates.items()}
    except (TypeError, ValueError):
        return {}, "OBJECT_SPEED_BOUNDS_INVALID"
    if any(not isfinite(value) or value < 0.0 for value in normalised.values()):
        return {}, "OBJECT_SPEED_BOUNDS_INVALID"
    object_ids = {item.object_id for pose in poses for item in (*pose.links, *pose.obstacles)}
    missing = object_ids.difference(normalised)
    if missing:
        return {}, f"OBJECT_SPEED_BOUND_MISSING:{sorted(missing)[0]}"
    return normalised, None


def _shared_pairs(first: MotionEnvelopePose, second: MotionEnvelopePose) -> set[frozenset[str]]:
    return {
        frozenset((joint.first_link_id, joint.second_link_id))
        for joint in (*first.shared_link_joints, *second.shared_link_joints)
    }


def _validate_initial_edge(
    pose: MotionEnvelopePose,
    wing_pair: frozenset[str],
    edge: Sequence[Sequence[float]],
) -> str | None:
    if len(wing_pair) != 2 or len(edge) != 2:
        return "INITIAL_COMMON_EDGE_REQUIRES_TWO_WINGS_AND_TWO_ENDPOINTS"
    try:
        first = (float(edge[0][0]), float(edge[0][1]))
        second = (float(edge[1][0]), float(edge[1][1]))
    except (IndexError, TypeError, ValueError):
        return "INITIAL_COMMON_EDGE_INVALID"
    if (
        not all(isfinite(value) for point in (first, second) for value in point)
        or hypot(first[0] - second[0], first[1] - second[1]) <= 1e-12
    ):
        return "INITIAL_COMMON_EDGE_INVALID"
    objects = {item.object_id: item for item in (*pose.links, *pose.obstacles)}
    if any(object_id not in objects for object_id in wing_pair):
        return "INITIAL_COMMON_EDGE_WING_OBJECT_MISSING"
    if not all(
        _object_contains_segment(objects[object_id], first, second) for object_id in wing_pair
    ):
        return "INITIAL_COMMON_EDGE_NOT_PRESENT_ON_BOTH_WINGS"
    return None


def _wing_polygons(
    pose: MotionEnvelopePose, wing_pair: frozenset[str]
) -> tuple[PolygonObstacle | None, PolygonObstacle | None]:
    if len(wing_pair) != 2:
        return None, None
    objects = {
        item.object_id: item
        for item in (*pose.links, *pose.obstacles)
        if item.object_id in wing_pair
    }
    first_id, second_id = sorted(wing_pair)
    first, second = objects.get(first_id), objects.get(second_id)
    return (
        first if isinstance(first, PolygonObstacle) else None,
        second if isinstance(second, PolygonObstacle) else None,
    )


def _validate_post_initial_wing_endpoints(
    poses: Sequence[MotionEnvelopePose], wing_pair: frozenset[str]
) -> str | None:
    for index, pose in enumerate(poses[1:], start=1):
        first, second = _wing_polygons(pose, wing_pair)
        if first is None or second is None:
            return f"POST_INITIAL_WING_POLYGONS_MISSING_AT_POSE_{index}"
        screen = screen_discrete_envelopes((first, second))
        if not screen.pair_clearances:
            return f"POST_INITIAL_WING_SCREEN_INVALID_AT_POSE_{index}"
        if screen.pair_clearances[0].minimum_gap <= 0.0:
            return f"POST_INITIAL_WING_CONTACT_AT_POSE_{index}"
    return None


def _poses_without_obstacle(
    poses: Sequence[MotionEnvelopePose], object_id: str
) -> tuple[MotionEnvelopePose, ...]:
    return tuple(
        MotionEnvelopePose(
            pose.motion_parameter,
            pose.fold_angle_deg,
            pose.links,
            tuple(item for item in pose.obstacles if item.object_id != object_id),
            pose.shared_link_joints,
        )
        for pose in poses
    )


def _object_contains_segment(
    object_: object, first: tuple[float, float], second: tuple[float, float]
) -> bool:
    if isinstance(object_, PolylineEnvelope):
        points = object_.centerline
    elif isinstance(object_, PolygonObstacle):
        points = object_.boundary
    else:
        return False
    try:
        normalised = tuple((float(point[0]), float(point[1])) for point in points)
    except (IndexError, TypeError, ValueError):
        return False
    return any(
        (_close(a, first) and _close(b, second)) or (_close(a, second) and _close(b, first))
        for a, b in zip(normalised, (*normalised[1:], normalised[0]), strict=True)
    )


def _close(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) <= 1e-7


def _unknown(
    required_clearance: float,
    reason: str,
    witnesses: Sequence[HighRContinuousSafetyWitness] = (),
    certificate: HighRKinematicCertificate | None = None,
    lower_bound: float | None = None,
    rates: Mapping[str, float] | None = None,
) -> HighRContinuousSafetyResult:
    return HighRContinuousSafetyResult(
        "UNKNOWN",
        "NOT_PROVEN",
        required_clearance,
        lower_bound,
        certificate.branch_continuity if certificate else "UNKNOWN",
        certificate.minimum_jacobian_singular_value if certificate else None,
        dict(rates or {}),
        tuple(witnesses),
        (reason,),
    )
