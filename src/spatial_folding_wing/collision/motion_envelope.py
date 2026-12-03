"""Bounded multi-pose solid-envelope screening.

This module composes the single-pose primitives in :mod:`envelope2d` over a
caller-supplied motion trace.  It deliberately has no interpolation or CCD:
``CLEAR_AT_DISCRETE_POSES`` only means that every supplied pose passed the
same finite-radius geometry test.

Wing regions are not modelled as filled obstacles here.  A caller that allows
links to live inside their host wing should supply the *forbidden boundary
segments* as obstacles, omitting only the explicitly designated passage edge.
Keep-out zones remain filled obstacles.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import atan2, ceil, cos, floor, hypot, isfinite, pi, sin

from .envelope2d import (
    DiscreteEnvelopeStatus,
    EnvelopeObject,
    EnvelopePairClearance,
    PolygonObstacle,
    PolylineEnvelope,
    screen_discrete_envelopes,
)

Point = tuple[float, float]


class MotionEnvelopeStatus(StrEnum):
    """A finite-trace screen outcome, never a continuous safety statement."""

    CLEAR_AT_DISCRETE_POSES = "CLEAR_AT_DISCRETE_POSES"
    CLEARANCE_VIOLATION_AT_DISCRETE_POSE = "CLEARANCE_VIOLATION_AT_DISCRETE_POSE"
    INVALID = "INVALID"


class ConservativeIntervalStatus(StrEnum):
    """Outcome of a conservative interval bound under a stated interpolation model."""

    CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP = "CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP"
    CLEARANCE_VIOLATION_IN_INTERVAL_BOUND = "CLEARANCE_VIOLATION_IN_INTERVAL_BOUND"
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class SharedLinkJoint:
    """The sole local contact allowance between a pair of link solids.

    The point must be an endpoint of both centreline polylines at every pose.
    The implementation removes a bounded neighbourhood around that endpoint
    before testing the remaining link geometry.  It therefore never grants a
    blanket link-pair collision permission.
    """

    first_link_id: str
    second_link_id: str
    position: Sequence[float]


@dataclass(frozen=True, slots=True)
class MotionEnvelopePose:
    """One reconstructed pose of mechanism links and forbidden obstacles."""

    motion_parameter: float
    fold_angle_deg: float
    links: Sequence[PolylineEnvelope]
    obstacles: Sequence[EnvelopeObject]
    shared_link_joints: Sequence[SharedLinkJoint] = ()


@dataclass(frozen=True, slots=True)
class MotionEnvelopeWitness:
    """Closest constrained object pair at one motion pose."""

    pose_index: int
    motion_parameter: float
    fold_angle_deg: float
    first_object_id: str
    second_object_id: str
    first_closest_point: Point
    second_closest_point: Point
    minimum_gap: float
    allowance: str = "NONE"


@dataclass(frozen=True, slots=True)
class MotionEnvelopeResult:
    """Evidence produced over all supplied poses."""

    status: MotionEnvelopeStatus
    required_clearance: float
    global_witness: MotionEnvelopeWitness | None
    pose_witnesses: tuple[MotionEnvelopeWitness, ...]
    reason: str
    pair_witnesses: tuple[MotionEnvelopeWitness, ...] = ()


@dataclass(frozen=True, slots=True)
class ConservativeIntervalWitness:
    """A lower-bound witness for one interval and one constrained object pair."""

    interval_index: int
    start_motion_parameter: float
    end_motion_parameter: float
    first_object_id: str
    second_object_id: str
    lower_bound_gap: float


@dataclass(frozen=True, slots=True)
class ConservativeIntervalResult:
    """Conservative evidence over intervals between supplied poses.

    The bound assumes each centreline vertex is interpolated linearly between
    adjacent poses.  It is intentionally separate from the sampled-pose API:
    a clear result is authoritative only for this explicit interpolation model.
    """

    status: ConservativeIntervalStatus
    required_clearance: float
    global_witness: ConservativeIntervalWitness | None
    interval_witnesses: tuple[ConservativeIntervalWitness, ...]
    interpolation_model: str
    reason: str


class RigidIntervalStatus(StrEnum):
    """Bounded rigid-body interval outcome, never a continuous safety proof."""

    CLEAR_UNDER_RIGID_ROTATION_SWEEP = "CLEAR_UNDER_RIGID_ROTATION_SWEEP"
    CLEARANCE_VIOLATION_IN_RIGID_INTERVAL_BOUND = (
        "CLEARANCE_VIOLATION_IN_RIGID_INTERVAL_BOUND"
    )
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class RigidIntervalWitness:
    """Lowest AABB lower bound found for one rigid-motion interval."""

    interval_index: int
    start_motion_parameter: float
    end_motion_parameter: float
    first_object_id: str
    second_object_id: str
    lower_bound_gap: float


@dataclass(frozen=True, slots=True)
class RigidIntervalResult:
    """Conservative evidence for rigid rotation plus linear translation."""

    status: RigidIntervalStatus
    required_clearance: float
    global_witness: RigidIntervalWitness | None
    interval_witnesses: tuple[RigidIntervalWitness, ...]
    interpolation_model: str
    reason: str
    reason_codes: tuple[str, ...]


class LipschitzIntervalStatus(StrEnum):
    """Pairwise distance lower-bound outcome under rigid interpolation."""

    CLEAR_UNDER_RIGID_LIPSCHITZ_BOUND = "CLEAR_UNDER_RIGID_LIPSCHITZ_BOUND"
    BOUND_NOT_CLEAR = "BOUND_NOT_CLEAR"
    INVALID = "INVALID"


class KinematicIntervalStatus(StrEnum):
    """Continuous lower-bound outcome for a declared kinematic path."""

    CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND = "CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND"
    BOUND_NOT_CLEAR = "KINEMATIC_LIPSCHITZ_BOUND_NOT_CLEAR"
    INVALID = "INVALID"


class ContinuousMotionProofStatus(StrEnum):
    """Candidate-level proof outcome without an unqualified safety label."""

    PROVEN_UNDER_DECLARED_MODEL = "PROVEN_UNDER_DECLARED_MODEL"
    NOT_PROVEN = "NOT_PROVEN"
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class ContinuousKinematicCertificate:
    """Independent obligations required before a rate bound gains proof authority."""

    branch_continuity: str
    object_displacement_rates_certified: bool
    shared_joint_local_exclusion_certified: bool
    interpolation_model: str

    def valid(self) -> bool:
        return (
            self.branch_continuity == "SINGLE_BRANCH_NON_SINGULAR"
            and self.object_displacement_rates_certified
            and self.interpolation_model
            == "DECLARED_CONTINUOUS_KINEMATIC_BRANCH_WITH_HAUSDORFF_RATES"
        )


@dataclass(frozen=True, slots=True)
class ContinuousMotionProofResult:
    """Fail-closed candidate-level composition of discrete and interval evidence."""

    status: ContinuousMotionProofStatus
    proof_status: str
    required_clearance: float
    interval_result: KinematicIntervalResult | None
    reason: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KinematicIntervalWitness:
    """Worst conservative gap bound over one kinematic interval."""

    interval_index: int
    start_motion_parameter: float
    end_motion_parameter: float
    first_object_id: str
    second_object_id: str
    lower_bound_gap: float
    first_closest_point: Point
    second_closest_point: Point


@dataclass(frozen=True, slots=True)
class KinematicIntervalResult:
    """Proof result for a supplied object-speed bound.

    ``object_displacement_rates`` must be a valid upper bound on the Hausdorff
    displacement of each object per unit motion parameter.  Under that
    declared model, endpoint distance minus both displacement bounds is a
    conservative lower bound for every intermediate time.
    """

    status: KinematicIntervalStatus
    required_clearance: float
    global_witness: KinematicIntervalWitness | None
    interval_witnesses: tuple[KinematicIntervalWitness, ...]
    interpolation_model: str
    reason: str
    proof_status: str


def screen_kinematic_lipschitz_intervals(
    poses: Sequence[MotionEnvelopePose],
    *,
    required_clearance: float,
    object_displacement_rates: Mapping[str, float],
    constrained_obstacle_pairs: Sequence[Sequence[str]] = (),
) -> KinematicIntervalResult:
    """Prove interval clearance from declared Hausdorff displacement rates.

    For an interval ``[u0, u1]`` and object ``i`` with rate ``v_i``, every
    intermediate solid is within ``v_i * (u1-u0)`` of either endpoint under
    the declared kinematic model.  The endpoint solid distance minus the two
    displacement bounds is therefore a conservative lower bound.  The
    caller is responsible for deriving rates from a continuous mechanism
    branch; this function only evaluates the geometric implication.
    """

    model = "KINEMATIC_ENDPOINT_SOLID_DISTANCE_MINUS_HAUSDORFF_LIPSCHITZ_BOUND"
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return KinematicIntervalResult(
            KinematicIntervalStatus.INVALID,
            required_clearance,
            None,
            (),
            model,
            "REQUIRED_CLEARANCE_INVALID",
            "NOT_PROVEN",
        )
    if len(poses) < 2:
        return KinematicIntervalResult(
            KinematicIntervalStatus.INVALID,
            required_clearance,
            None,
            (),
            model,
            "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES",
            "NOT_PROVEN",
        )
    try:
        rates = {str(object_id): float(rate) for object_id, rate in object_displacement_rates.items()}
    except (TypeError, ValueError):
        rates = {}
    if any(not isfinite(rate) or rate < 0.0 for rate in rates.values()):
        return KinematicIntervalResult(
            KinematicIntervalStatus.INVALID,
            required_clearance,
            None,
            (),
            model,
            "OBJECT_DISPLACEMENT_RATE_INVALID",
            "NOT_PROVEN",
        )

    constrained_pairs, pair_error = _normalise_constrained_pairs(constrained_obstacle_pairs)
    if pair_error is not None:
        return KinematicIntervalResult(
            KinematicIntervalStatus.INVALID,
            required_clearance,
            None,
            (),
            model,
            pair_error,
            "NOT_PROVEN",
        )
    witnesses: list[KinematicIntervalWitness] = []
    for index, (first, second) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        error = _validate_pose(first) or _validate_pose(second)
        if error is not None:
            return KinematicIntervalResult(
                KinematicIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_{error}",
                "NOT_PROVEN",
            )
        first_objects = {item.object_id: item for item in (*first.links, *first.obstacles)}
        second_objects = {item.object_id: item for item in (*second.links, *second.obstacles)}
        if set(first_objects) != set(second_objects):
            return KinematicIntervalResult(
                KinematicIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_OBJECT_SET_CHANGES_BETWEEN_POSES",
                "NOT_PROVEN",
            )
        missing = set(first_objects).difference(rates)
        if missing:
            return KinematicIntervalResult(
                KinematicIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_MISSING_DISPLACEMENT_RATE:{sorted(missing)[0]}",
                "NOT_PROVEN",
            )
        first_allowances, allowance_error = _allowances_by_pair(first.shared_link_joints)
        second_allowances, second_allowance_error = _allowances_by_pair(
            second.shared_link_joints
        )
        if allowance_error is not None or second_allowance_error is not None:
            return KinematicIntervalResult(
                KinematicIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_{allowance_error or second_allowance_error}",
                "NOT_PROVEN",
            )
        assert first_allowances is not None and second_allowances is not None
        if set(first_allowances) != set(second_allowances):
            return KinematicIntervalResult(
                KinematicIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_SHARED_JOINT_SET_CHANGES_BETWEEN_POSES",
                "NOT_PROVEN",
            )
        delta = float(second.motion_parameter) - float(first.motion_parameter)
        if delta <= 0.0:
            return KinematicIntervalResult(
                KinematicIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_MOTION_PARAMETERS_NOT_STRICTLY_ORDERED",
                "NOT_PROVEN",
            )
        object_ids = tuple(first_objects)
        for first_index, first_id in enumerate(object_ids):
            for second_id in object_ids[first_index + 1 :]:
                pair = frozenset((first_id, second_id))
                if not (
                    first_id in {item.object_id for item in first.links}
                    or second_id in {item.object_id for item in first.links}
                    or pair in constrained_pairs
                ):
                    continue
                if pair in first_allowances:
                    first_a, first_b = first_objects[first_id], first_objects[second_id]
                    second_a, second_b = second_objects[first_id], second_objects[second_id]
                    if not all(
                        isinstance(item, PolylineEnvelope)
                        for item in (first_a, first_b, second_a, second_b)
                    ):
                        return KinematicIntervalResult(
                            KinematicIntervalStatus.INVALID,
                            required_clearance,
                            None,
                            (),
                            model,
                            f"INTERVAL_{index}_SHARED_JOINT_PAIR_NOT_LINKS",
                            "NOT_PROVEN",
                        )
                    start_clearance, error = _shared_joint_residual_clearance(
                        first_a,
                        first_b,
                        first_allowances[pair],
                        required_clearance,
                    )
                    end_clearance, end_error = _shared_joint_residual_clearance(
                        second_a,
                        second_b,
                        second_allowances[pair],
                        required_clearance,
                    )
                    error = error or end_error
                else:
                    start_clearance, error = _single_pair(
                        first_objects[first_id], first_objects[second_id]
                    )
                    end_clearance, end_error = _single_pair(
                        second_objects[first_id], second_objects[second_id]
                    )
                    error = error or end_error
                if error is not None or start_clearance is None:
                    return KinematicIntervalResult(
                        KinematicIntervalStatus.INVALID,
                        required_clearance,
                        None,
                        (),
                        model,
                        f"INTERVAL_{index}_{error or 'ENDPOINT_PAIR_CLEARANCE_UNAVAILABLE'}",
                        "NOT_PROVEN",
                    )
                if error is not None or end_clearance is None:
                    return KinematicIntervalResult(
                        KinematicIntervalStatus.INVALID,
                        required_clearance,
                        None,
                        (),
                        model,
                        f"INTERVAL_{index}_{error or 'ENDPOINT_PAIR_CLEARANCE_UNAVAILABLE'}",
                        "NOT_PROVEN",
                    )
                start_gap = start_clearance.minimum_gap
                end_gap = end_clearance.minimum_gap
                use_start = start_gap <= end_gap
                endpoint = start_clearance if use_start else end_clearance
                lower_bound = min(start_gap, end_gap) - (rates[first_id] + rates[second_id]) * delta
                witnesses.append(
                    KinematicIntervalWitness(
                        index,
                        float(first.motion_parameter),
                        float(second.motion_parameter),
                        first_id,
                        second_id,
                        lower_bound,
                        endpoint.first_closest_point,
                        endpoint.second_closest_point,
                    )
                )

    global_witness = min(witnesses, key=_kinematic_witness_sort_key) if witnesses else None
    if global_witness is not None and _violates_clearance(
        global_witness.lower_bound_gap, required_clearance
    ):
        return KinematicIntervalResult(
            KinematicIntervalStatus.BOUND_NOT_CLEAR,
            required_clearance,
            global_witness,
            tuple(witnesses),
            model,
            "KINEMATIC_LIPSCHITZ_LOWER_BOUND_BELOW_REQUIRED_CLEARANCE",
            "NOT_PROVEN",
        )
    return KinematicIntervalResult(
        KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND,
        required_clearance,
        global_witness,
        tuple(witnesses),
        model,
        "ALL_KINEMATIC_LIPSCHITZ_LOWER_BOUNDS_MEET_REQUIRED_CLEARANCE",
        "PROVEN",
    )


def prove_continuous_motion_envelopes(
    poses: Sequence[MotionEnvelopePose],
    *,
    required_clearance: float,
    object_displacement_rates: Mapping[str, float],
    kinematic_certificate: ContinuousKinematicCertificate | None = None,
    constrained_obstacle_pairs: Sequence[Sequence[str]] = (),
) -> ContinuousMotionProofResult:
    """Compose candidate evidence without promoting sampling to a proof.

    A proof is issued only for the certificate's declared single branch and
    certified Hausdorff displacement rates.  The result deliberately avoids
    the unqualified word ``SAFE``.
    """

    if kinematic_certificate is None or not kinematic_certificate.valid():
        return _continuous_not_proven(
            required_clearance, "INDEPENDENT_KINEMATIC_CERTIFICATE_REQUIRED"
        )
    if any(pose.shared_link_joints for pose in poses) and not (
        kinematic_certificate.shared_joint_local_exclusion_certified
    ):
        return _continuous_not_proven(
            required_clearance,
            "SHARED_JOINT_LOCAL_EXCLUSION_CERTIFICATE_REQUIRED",
        )
    pairs, pair_error = _normalise_constrained_pairs(constrained_obstacle_pairs)
    if pair_error is not None:
        return ContinuousMotionProofResult(
            ContinuousMotionProofStatus.INVALID,
            "NOT_PROVEN",
            required_clearance,
            None,
            pair_error,
            (pair_error,),
        )
    discrete = screen_discrete_motion_envelopes(
        poses, required_clearance=required_clearance
    )
    if discrete.status is MotionEnvelopeStatus.INVALID:
        return ContinuousMotionProofResult(
            ContinuousMotionProofStatus.INVALID,
            "NOT_PROVEN",
            required_clearance,
            None,
            discrete.reason,
            ("DISCRETE_ENDPOINT_SCREEN_INVALID", discrete.reason),
        )
    if discrete.status is MotionEnvelopeStatus.CLEARANCE_VIOLATION_AT_DISCRETE_POSE:
        return _continuous_not_proven(
            required_clearance, "CONSTRAINED_PAIR_CONTACT_AT_DISCRETE_POSE"
        )
    for pose in poses:
        objects = {item.object_id: item for item in (*pose.links, *pose.obstacles)}
        for pair in pairs:
            if not pair.issubset(objects):
                return ContinuousMotionProofResult(
                    ContinuousMotionProofStatus.INVALID,
                    "NOT_PROVEN",
                    required_clearance,
                    None,
                    "CONSTRAINED_PAIR_REFERENCES_UNKNOWN_OBJECT",
                    ("CONSTRAINED_PAIR_REFERENCES_UNKNOWN_OBJECT",),
                )
            first_id, second_id = sorted(pair)
            clearance, error = _single_pair(objects[first_id], objects[second_id])
            if error is not None or clearance is None:
                return ContinuousMotionProofResult(
                    ContinuousMotionProofStatus.INVALID,
                    "NOT_PROVEN",
                    required_clearance,
                    None,
                    error or "CONSTRAINED_PAIR_SCREEN_INVALID",
                    (error or "CONSTRAINED_PAIR_SCREEN_INVALID",),
                )
            if _violates_clearance(clearance.minimum_gap, required_clearance):
                return _continuous_not_proven(
                    required_clearance, "CONSTRAINED_PAIR_CONTACT_AT_DISCRETE_POSE"
                )
    interval = screen_kinematic_lipschitz_intervals(
        poses,
        required_clearance=required_clearance,
        object_displacement_rates=object_displacement_rates,
        constrained_obstacle_pairs=constrained_obstacle_pairs,
    )
    if interval.status is KinematicIntervalStatus.INVALID:
        return ContinuousMotionProofResult(
            ContinuousMotionProofStatus.INVALID,
            "NOT_PROVEN",
            required_clearance,
            interval,
            interval.reason,
            ("KINEMATIC_INTERVAL_INPUT_INVALID", interval.reason),
        )
    if interval.status is not KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND:
        return ContinuousMotionProofResult(
            ContinuousMotionProofStatus.NOT_PROVEN,
            "NOT_PROVEN",
            required_clearance,
            interval,
            interval.reason,
            ("CONTINUOUS_BOUND_DID_NOT_CLOSE", interval.reason),
        )
    return ContinuousMotionProofResult(
        ContinuousMotionProofStatus.PROVEN_UNDER_DECLARED_MODEL,
        "PROVEN_UNDER_DECLARED_MODEL",
        required_clearance,
        interval,
        "ALL_DECLARED_KINEMATIC_INTERVAL_BOUNDS_MEET_CLEARANCE",
        (
            "PROOF_LIMITED_TO_DECLARED_SINGLE_KINEMATIC_BRANCH",
            "CERTIFIED_HAUSDORFF_DISPLACEMENT_RATES_USED",
            "NO_UNQUALIFIED_CONTINUOUS_SAFE_CLAIM",
        ),
    )


@dataclass(frozen=True, slots=True)
class LipschitzIntervalWitness:
    """Smallest conservative distance lower bound in one interval."""

    interval_index: int
    start_motion_parameter: float
    end_motion_parameter: float
    first_object_id: str
    second_object_id: str
    lower_bound_gap: float


@dataclass(frozen=True, slots=True)
class LipschitzIntervalResult:
    """Continuous-time lower-bound evidence for all constrained object pairs.

    For each rigid object, the bound subtracts a Hausdorff displacement limit
    (angular arc length times the object's radius plus translation length) from
    the smaller of its endpoint pair distances.  A clear result is therefore
    a proof for the stated rigid-transform interpolation and constant/max
    envelope-radius model, not a claim about arbitrary unsampled motion.
    """

    status: LipschitzIntervalStatus
    required_clearance: float
    global_witness: LipschitzIntervalWitness | None
    interval_witnesses: tuple[LipschitzIntervalWitness, ...]
    interpolation_model: str
    reason: str
    reason_codes: tuple[str, ...]


def screen_rigid_lipschitz_intervals(
    poses: Sequence[MotionEnvelopePose], *, required_clearance: float
) -> LipschitzIntervalResult:
    """Prove interval clearance with a conservative rigid-motion Lipschitz bound.

    The method is stronger than a swept AABB screen for many separated pairs:
    it uses exact endpoint solid distances and a valid upper bound on how far
    each solid can move during the interval.  It remains fail-closed when a
    rigid transform cannot be inferred or an object set changes.
    """

    model = "RIGID_TRANSFORM_ENDPOINT_DISTANCE_MINUS_HAUSDORFF_LIPSCHITZ_BOUND"
    codes = (
        "ENDPOINT_SOLID_DISTANCE_RECOMPUTED",
        "ANGULAR_ARC_LENGTH_PLUS_TRANSLATION_DISPLACEMENT_BOUND",
        "MAX_EFFECTIVE_RADIUS_USED_FOR_VARIABLE_RADIUS_OBJECTS",
        "PROOF_ONLY_FOR_DECLARED_RIGID_INTERPOLATION_MODEL",
    )
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return LipschitzIntervalResult(
            LipschitzIntervalStatus.INVALID,
            required_clearance,
            None,
            (),
            model,
            "REQUIRED_CLEARANCE_INVALID",
            (*codes, "INVALID_INPUT"),
        )
    if len(poses) < 2:
        return LipschitzIntervalResult(
            LipschitzIntervalStatus.INVALID,
            required_clearance,
            None,
            (),
            model,
            "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES",
            (*codes, "INVALID_INPUT"),
        )
    witnesses: list[LipschitzIntervalWitness] = []
    for index, (first, second) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        error = _validate_pose(first) or _validate_pose(second)
        if error is not None:
            return LipschitzIntervalResult(
                LipschitzIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_{error}",
                (*codes, "INVALID_INTERVAL"),
            )
        bounds, error = _lipschitz_object_bounds(first, second)
        if error is not None:
            return LipschitzIntervalResult(
                LipschitzIntervalStatus.INVALID,
                required_clearance,
                None,
                (),
                model,
                f"INTERVAL_{index}_{error}",
                (*codes, "INVALID_INTERVAL"),
            )
        allowances = _interval_allowance_pairs(first, second)
        object_ids = tuple(bounds)
        first_objects = {item.object_id: item for item in (*first.links, *first.obstacles)}
        second_objects = {item.object_id: item for item in (*second.links, *second.obstacles)}
        for first_index, first_id in enumerate(object_ids):
            for second_id in object_ids[first_index + 1 :]:
                first_bound = bounds[first_id]
                second_bound = bounds[second_id]
                if not (first_bound["is_link"] or second_bound["is_link"]):
                    continue
                if frozenset((first_id, second_id)) in allowances:
                    continue
                first_radius = first_bound["radius"]
                second_radius = second_bound["radius"]
                first_endpoint = _endpoint_object(first_objects[first_id], first_radius)
                second_endpoint = _endpoint_object(second_objects[second_id], second_radius)
                first_endpoint_2 = _endpoint_object(second_objects[first_id], first_radius)
                second_endpoint_2 = _endpoint_object(second_objects[second_id], second_radius)
                gap_start, error = _pair_gap(first_endpoint, second_endpoint)
                if error is not None:
                    return LipschitzIntervalResult(
                        LipschitzIntervalStatus.INVALID,
                        required_clearance,
                        None,
                        (),
                        model,
                        f"INTERVAL_{index}_{error}",
                        (*codes, "ENDPOINT_PAIR_INVALID"),
                    )
                gap_end, error = _pair_gap(first_endpoint_2, second_endpoint_2)
                if error is not None:
                    return LipschitzIntervalResult(
                        LipschitzIntervalStatus.INVALID,
                        required_clearance,
                        None,
                        (),
                        model,
                        f"INTERVAL_{index}_{error}",
                        (*codes, "ENDPOINT_PAIR_INVALID"),
                    )
                lower_bound = min(gap_start, gap_end) - (
                    first_bound["displacement"] + second_bound["displacement"]
                )
                witnesses.append(
                    LipschitzIntervalWitness(
                        index,
                        float(first.motion_parameter),
                        float(second.motion_parameter),
                        first_id,
                        second_id,
                        lower_bound,
                    )
                )
    global_witness = min(witnesses, key=_lipschitz_witness_sort_key) if witnesses else None
    if global_witness is not None and global_witness.lower_bound_gap < required_clearance:
        return LipschitzIntervalResult(
            LipschitzIntervalStatus.BOUND_NOT_CLEAR,
            required_clearance,
            global_witness,
            tuple(witnesses),
            model,
            "RIGID_LIPSCHITZ_LOWER_BOUND_BELOW_REQUIRED_CLEARANCE",
            (*codes, "INTERVAL_BOUND_NOT_CLEAR"),
        )
    return LipschitzIntervalResult(
        LipschitzIntervalStatus.CLEAR_UNDER_RIGID_LIPSCHITZ_BOUND,
        required_clearance,
        global_witness,
        tuple(witnesses),
        model,
        "ALL_RIGID_LIPSCHITZ_LOWER_BOUNDS_MEET_REQUIRED_CLEARANCE",
        (*codes, "CONTINUOUS_INTERVAL_BOUND_CLEAR_UNDER_MODEL"),
    )


def screen_adaptive_rigid_motion_intervals(
    poses: Sequence[MotionEnvelopePose],
    *,
    required_clearance: float,
    max_depth: int = 5,
    min_interval: float = 1e-4,
) -> RigidIntervalResult:
    """Refine rigid-motion interval bounds until they separate or converge.

    The endpoint trace is treated as a sequence of rigid transforms for each
    object.  Intermediates are generated by geodesic interpolation of the
    inferred planar transform, then each child interval is screened with the
    exact same conservative rotation-arc AABB bound.  This is useful for
    reducing false ``UNKNOWN`` results from a coarse trace, but it remains a
    bounded numerical screen: unresolved leaves are explicitly retained as
    interval witnesses and are never called collision-free.
    """

    model = "ADAPTIVE_RIGID_ROTATION_ARC_AABB_WITH_GEODESIC_SUBDIVISION"
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _rigid_invalid(required_clearance, model, "REQUIRED_CLEARANCE_INVALID")
    if len(poses) < 2:
        return _rigid_invalid(required_clearance, model, "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES")
    if max_depth < 0 or not isfinite(min_interval) or min_interval <= 0.0:
        return _rigid_invalid(required_clearance, model, "ADAPTIVE_LIMITS_INVALID")
    for pose in poses:
        error = _validate_pose(pose)
        if error is not None:
            return _rigid_invalid(required_clearance, model, f"POSE_{error}")

    unresolved: list[RigidIntervalWitness] = []
    for index, (first, second) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        _refine_rigid_interval(
            first,
            second,
            index=index,
            depth=0,
            max_depth=max_depth,
            min_interval=min_interval,
            required_clearance=required_clearance,
            unresolved=unresolved,
        )
    witness = min(unresolved, key=_rigid_witness_sort_key) if unresolved else None
    base_codes = (
        "ADAPTIVE_INTERVAL_SUBDIVISION",
        "GEODESIC_PLANAR_RIGID_TRANSFORM_INTERPOLATION",
        "ROTATION_ARC_EXTREMA_INCLUDED",
        "UNRESOLVED_LEAVES_ARE_NOT_PROOF",
    )
    if witness is not None:
        return RigidIntervalResult(
            RigidIntervalStatus.CLEARANCE_VIOLATION_IN_RIGID_INTERVAL_BOUND,
            required_clearance,
            witness,
            tuple(unresolved),
            model,
            "ADAPTIVE_LEAF_INTERVAL_BOUND_BELOW_REQUIRED_CLEARANCE",
            (*base_codes, "INTERVAL_REQUIRES_EXACT_CCD_OR_MORE_REFINEMENT"),
        )
    return RigidIntervalResult(
        RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP,
        required_clearance,
        None,
        (),
        model,
        "ALL_ADAPTIVE_INTERVAL_BOUNDS_MEET_REQUIRED_CLEARANCE",
        (*base_codes, "CLEAR_ONLY_UNDER_BOUNDED_INTERPOLATION_MODEL"),
    )


def screen_discrete_motion_envelopes(
    poses: Sequence[MotionEnvelopePose], *, required_clearance: float, include_link_link: bool = True
) -> MotionEnvelopeResult:
    """Screen links against obstacles and other links across a finite trace.

    Only pairs containing at least one link are considered.  This avoids
    interpreting intentional wing-to-wing hinge contact, or obstacle pairs,
    as a mechanism collision.  Link-to-link pairs have no permitted contact
    except a validated, explicitly declared shared joint.
    """

    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _invalid(required_clearance, "REQUIRED_CLEARANCE_INVALID")
    if len(poses) < 2:
        return _invalid(required_clearance, "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES")

    pose_witnesses: list[MotionEnvelopeWitness] = []
    pair_witnesses: list[MotionEnvelopeWitness] = []
    for pose_index, pose in enumerate(poses):
        error = _validate_pose(pose)
        if error is not None:
            return _invalid(required_clearance, f"POSE_{pose_index}_{error}")
        witnesses, error = _screen_pose(pose_index, pose, required_clearance, include_link_link=include_link_link)
        if error is not None:
            return _invalid(required_clearance, f"POSE_{pose_index}_{error}")
        if witnesses:
            pair_witnesses.extend(witnesses)
            pose_witnesses.append(min(witnesses, key=_witness_sort_key))

    global_witness = min(pose_witnesses, key=_witness_sort_key) if pose_witnesses else None
    if global_witness is None:
        return MotionEnvelopeResult(
            MotionEnvelopeStatus.CLEAR_AT_DISCRETE_POSES,
            required_clearance,
            None,
            (),
            "NO_NONLOCAL_CONSTRAINED_PAIRS_IN_SUPPLIED_POSES",
            tuple(pair_witnesses),
        )
    if _violates_clearance(global_witness.minimum_gap, required_clearance):
        return MotionEnvelopeResult(
            MotionEnvelopeStatus.CLEARANCE_VIOLATION_AT_DISCRETE_POSE,
            required_clearance,
            global_witness,
            tuple(pose_witnesses),
            "REQUIRED_CLEARANCE_VIOLATED_AT_DISCRETE_POSE",
            tuple(pair_witnesses),
        )
    return MotionEnvelopeResult(
        MotionEnvelopeStatus.CLEAR_AT_DISCRETE_POSES,
        required_clearance,
        global_witness,
        tuple(pose_witnesses),
        "ALL_SUPPLIED_POSES_MEET_REQUIRED_CLEARANCE",
        tuple(pair_witnesses),
    )


def screen_conservative_motion_intervals(
    poses: Sequence[MotionEnvelopePose], *, required_clearance: float, include_link_link: bool = True
) -> ConservativeIntervalResult:
    """Screen gaps between poses with conservative swept axis-aligned bounds.

    For every interval, each object's bounds contain all endpoint vertices and
    its finite radius.  A separated pair of bounds therefore proves the pair
    stays separated for piecewise-linear vertex interpolation.  Overlapping
    bounds are reported as a violation/unknown-producing witness because the
    box bound cannot establish safety.  Curved or dynamically solved paths
    need a stronger CCD implementation and must not reuse this authority.
    """

    model = "PIECEWISE_LINEAR_CENTERLINE_ENDPOINTS_WITH_AABB_BOUND"
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _interval_invalid(required_clearance, model, "REQUIRED_CLEARANCE_INVALID")
    if len(poses) < 2:
        return _interval_invalid(
            required_clearance, model, "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES"
        )
    witnesses: list[ConservativeIntervalWitness] = []
    for index, (first_pose, second_pose) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        error = _validate_pose(first_pose) or _validate_pose(second_pose)
        if error is not None:
            return _interval_invalid(required_clearance, model, f"INTERVAL_{index}_{error}")
        boxes, error = _interval_boxes(first_pose, second_pose)
        if error is not None:
            return _interval_invalid(required_clearance, model, f"INTERVAL_{index}_{error}")
        allowances = _interval_allowance_pairs(first_pose, second_pose)
        object_ids = tuple(boxes)
        for first_index, first_id in enumerate(object_ids):
            for second_id in object_ids[first_index + 1 :]:
                first_box = boxes[first_id]
                second_box = boxes[second_id]
                # Obstacle-obstacle distance is not a mechanism collision.  A
                # pair is constrained when at least one member is a link.
                if not (first_box[4] or second_box[4]):
                    continue
                if not include_link_link and first_box[4] and second_box[4]:
                    continue
                if frozenset((first_id, second_id)) in allowances:
                    continue
                lower_bound = _aabb_gap(first_box, second_box)
                witnesses.append(
                    ConservativeIntervalWitness(
                        index,
                        float(first_pose.motion_parameter),
                        float(second_pose.motion_parameter),
                        first_id,
                        second_id,
                        lower_bound,
                    )
                )
    global_witness = min(witnesses, key=_interval_witness_sort_key) if witnesses else None
    if global_witness is not None and global_witness.lower_bound_gap < required_clearance:
        return ConservativeIntervalResult(
            ConservativeIntervalStatus.CLEARANCE_VIOLATION_IN_INTERVAL_BOUND,
            required_clearance,
            global_witness,
            tuple(witnesses),
            model,
            "AABB_INTERVAL_LOWER_BOUND_BELOW_REQUIRED_CLEARANCE",
        )
    return ConservativeIntervalResult(
        ConservativeIntervalStatus.CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP,
        required_clearance,
        global_witness,
        tuple(witnesses),
        model,
        "ALL_INTERVAL_AABB_LOWER_BOUNDS_MEET_REQUIRED_CLEARANCE",
    )


def screen_rigid_motion_intervals(
    poses: Sequence[MotionEnvelopePose], *, required_clearance: float, include_link_link: bool = True
) -> RigidIntervalResult:
    """Bound intervals by rigid rotation arcs and linear translation.

    Corresponding vertices of each object must be related by one planar rigid
    transform.  Each vertex is bounded over its full angular arc (including
    extrema between endpoints); the object's effective radius is then added to
    the box.  The resulting pairwise AABB gap is a conservative lower bound,
    so overlapping boxes are reported as an interval-bound violation/unknown,
    never as a proof of physical collision.
    """

    model = "RIGID_BODY_ROTATION_ARC_AND_LINEAR_TRANSLATION_WITH_AABB_BOUND"
    base_reasons = (
        "RIGID_TRANSFORM_INFERRED_FROM_CORRESPONDING_VERTICES",
        "VERTEX_ROTATION_ARC_EXTREMA_INCLUDED",
        "LINEAR_TRANSLATION_COMPONENT_BOUND",
        "NON_AUTHORITATIVE_INTERVAL_SCREEN",
    )
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _rigid_invalid(required_clearance, model, "REQUIRED_CLEARANCE_INVALID")
    if len(poses) < 2:
        return _rigid_invalid(
            required_clearance, model, "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES"
        )

    witnesses: list[RigidIntervalWitness] = []
    for index, (first_pose, second_pose) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        error = _validate_pose(first_pose) or _validate_pose(second_pose)
        if error is not None:
            return _rigid_invalid(required_clearance, model, f"INTERVAL_{index}_{error}")
        boxes, error = _rigid_interval_boxes(first_pose, second_pose)
        if error is not None:
            return _rigid_invalid(required_clearance, model, f"INTERVAL_{index}_{error}")
        allowances = _interval_allowance_pairs(first_pose, second_pose)
        object_ids = tuple(boxes)
        for first_index, first_id in enumerate(object_ids):
            for second_id in object_ids[first_index + 1 :]:
                first_box = boxes[first_id]
                second_box = boxes[second_id]
                if not (first_box[4] or second_box[4]):
                    continue
                if not include_link_link and first_box[4] and second_box[4]:
                    continue
                if frozenset((first_id, second_id)) in allowances:
                    continue
                witnesses.append(
                    RigidIntervalWitness(
                        index,
                        float(first_pose.motion_parameter),
                        float(second_pose.motion_parameter),
                        first_id,
                        second_id,
                        _aabb_gap(first_box, second_box),
                    )
                )

    global_witness = min(witnesses, key=_rigid_witness_sort_key) if witnesses else None
    if global_witness is not None and global_witness.lower_bound_gap < required_clearance:
        return RigidIntervalResult(
            RigidIntervalStatus.CLEARANCE_VIOLATION_IN_RIGID_INTERVAL_BOUND,
            required_clearance,
            global_witness,
            tuple(witnesses),
            model,
            "RIGID_INTERVAL_AABB_LOWER_BOUND_BELOW_REQUIRED_CLEARANCE",
            (*base_reasons, "INTERVAL_AABB_BOUND_OVERLAP_REPORTED_AS_VIOLATION_NOT_PROOF"),
        )
    return RigidIntervalResult(
        RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP,
        required_clearance,
        global_witness,
        tuple(witnesses),
        model,
        "ALL_RIGID_INTERVAL_AABB_LOWER_BOUNDS_MEET_REQUIRED_CLEARANCE",
        (*base_reasons, "CLEAR_ONLY_UNDER_STATED_RIGID_INTERPOLATION_MODEL"),
    )


def _refine_rigid_interval(
    first: MotionEnvelopePose,
    second: MotionEnvelopePose,
    *,
    index: int,
    depth: int,
    max_depth: int,
    min_interval: float,
    required_clearance: float,
    unresolved: list[RigidIntervalWitness],
) -> None:
    bound = screen_rigid_motion_intervals(
        (first, second), required_clearance=required_clearance
    )
    if bound.status is RigidIntervalStatus.INVALID:
        witness = bound.global_witness
        if witness is not None:
            unresolved.append(
                RigidIntervalWitness(
                    index,
                    witness.start_motion_parameter,
                    witness.end_motion_parameter,
                    witness.first_object_id,
                    witness.second_object_id,
                    witness.lower_bound_gap,
                )
            )
        return
    if bound.status is RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP:
        return
    span = float(second.motion_parameter) - float(first.motion_parameter)
    if depth >= max_depth or span <= min_interval:
        for witness in bound.interval_witnesses:
            unresolved.append(
                RigidIntervalWitness(
                    index,
                    witness.start_motion_parameter,
                    witness.end_motion_parameter,
                    witness.first_object_id,
                    witness.second_object_id,
                    witness.lower_bound_gap,
                )
            )
        return
    middle = _interpolate_rigid_pose(first, second)
    if middle is None:
        for witness in bound.interval_witnesses:
            unresolved.append(
                RigidIntervalWitness(
                    index,
                    witness.start_motion_parameter,
                    witness.end_motion_parameter,
                    witness.first_object_id,
                    witness.second_object_id,
                    witness.lower_bound_gap,
                )
            )
        return
    _refine_rigid_interval(
        first,
        middle,
        index=index,
        depth=depth + 1,
        max_depth=max_depth,
        min_interval=min_interval,
        required_clearance=required_clearance,
        unresolved=unresolved,
    )
    _refine_rigid_interval(
        middle,
        second,
        index=index,
        depth=depth + 1,
        max_depth=max_depth,
        min_interval=min_interval,
        required_clearance=required_clearance,
        unresolved=unresolved,
    )


def _lipschitz_object_bounds(
    first: MotionEnvelopePose, second: MotionEnvelopePose
) -> tuple[dict[str, dict[str, float | bool]], str | None]:
    first_objects = {item.object_id: item for item in (*first.links, *first.obstacles)}
    second_objects = {item.object_id: item for item in (*second.links, *second.obstacles)}
    if set(first_objects) != set(second_objects):
        return {}, "OBJECT_SET_CHANGES_BETWEEN_POSES"
    bounds: dict[str, dict[str, float | bool]] = {}
    for object_id, first_object in first_objects.items():
        second_object = second_objects[object_id]
        if type(first_object) is not type(second_object):
            return {}, f"OBJECT_TYPE_CHANGES:{object_id}"
        first_points = (
            _points(first_object.centerline)
            if isinstance(first_object, PolylineEnvelope)
            else _points(first_object.boundary)
        )
        second_points = (
            _points(second_object.centerline)
            if isinstance(second_object, PolylineEnvelope)
            else _points(second_object.boundary)
        )
        if (
            first_points is None
            or second_points is None
            or len(first_points) != len(second_points)
        ):
            return {}, f"OBJECT_VERTEX_COUNT_CHANGES:{object_id}"
        transform = _infer_rigid_transform(first_points, second_points, 0.0)
        if transform is None:
            return {}, f"RIGID_TRANSFORM_NOT_INFERABLE:{object_id}"
        angle, translation = transform
        radius = (
            max(first_object.effective_radius, second_object.effective_radius)
            if isinstance(first_object, PolylineEnvelope)
            else 0.0
        )
        max_norm = max((hypot(*point) for point in first_points), default=0.0)
        bounds[object_id] = {
            "radius": radius,
            "displacement": abs(angle) * max_norm + hypot(*translation),
            "is_link": isinstance(first_object, PolylineEnvelope),
        }
    return bounds, None


def _endpoint_object(object_: EnvelopeObject, radius: float) -> EnvelopeObject:
    if isinstance(object_, PolylineEnvelope):
        return PolylineEnvelope(object_.object_id, object_.centerline, radius)
    return object_


def _pair_gap(first: EnvelopeObject, second: EnvelopeObject) -> tuple[float | None, str | None]:
    clearance, error = _single_pair(first, second)
    if error is not None or clearance is None:
        return None, error or "ENDPOINT_PAIR_CLEARANCE_UNAVAILABLE"
    return clearance.minimum_gap, None


def _lipschitz_witness_sort_key(
    witness: LipschitzIntervalWitness,
) -> tuple[float, int, str, str]:
    return (
        witness.lower_bound_gap,
        witness.interval_index,
        witness.first_object_id,
        witness.second_object_id,
    )


def _kinematic_witness_sort_key(
    witness: KinematicIntervalWitness,
) -> tuple[float, int, str, str]:
    return (
        witness.lower_bound_gap,
        witness.interval_index,
        witness.first_object_id,
        witness.second_object_id,
    )


def _interpolate_rigid_pose(
    first: MotionEnvelopePose, second: MotionEnvelopePose
) -> MotionEnvelopePose | None:
    """Construct a midpoint pose from per-object planar rigid transforms."""

    first_objects = {item.object_id: item for item in (*first.links, *first.obstacles)}
    second_objects = {item.object_id: item for item in (*second.links, *second.obstacles)}
    if set(first_objects) != set(second_objects):
        return None
    links: list[PolylineEnvelope] = []
    obstacles: list[EnvelopeObject] = []
    for object_id, first_object in first_objects.items():
        second_object = second_objects[object_id]
        if type(first_object) is not type(second_object):
            return None
        first_points = (
            _points(first_object.centerline)
            if isinstance(first_object, PolylineEnvelope)
            else _points(first_object.boundary)
        )
        second_points = (
            _points(second_object.centerline)
            if isinstance(second_object, PolylineEnvelope)
            else _points(second_object.boundary)
        )
        if (
            first_points is None
            or second_points is None
            or len(first_points) != len(second_points)
        ):
            return None
        transform = _infer_rigid_transform(first_points, second_points, 0.0)
        if transform is None:
            return None
        angle, translation = transform
        midpoint_points = tuple(
            (
                cos(angle / 2.0) * point[0]
                - sin(angle / 2.0) * point[1]
                + translation[0] / 2.0,
                sin(angle / 2.0) * point[0]
                + cos(angle / 2.0) * point[1]
                + translation[1] / 2.0,
            )
            for point in first_points
        )
        if isinstance(first_object, PolylineEnvelope):
            links.append(
                PolylineEnvelope(
                    object_id,
                    midpoint_points,
                    max(first_object.effective_radius, second_object.effective_radius),
                )
            )
        else:
            obstacles.append(PolygonObstacle(object_id, midpoint_points))
    midpoint_parameter = (float(first.motion_parameter) + float(second.motion_parameter)) / 2.0
    midpoint_angle = (float(first.fold_angle_deg) + float(second.fold_angle_deg)) / 2.0
    allowances = tuple(
        SharedLinkJoint(
            allowance.first_link_id,
            allowance.second_link_id,
            (
                (float(allowance.position[0]) + float(allowance.position[0])) / 2.0,
                (float(allowance.position[1]) + float(allowance.position[1])) / 2.0,
            ),
        )
        for allowance in first.shared_link_joints
    )
    return MotionEnvelopePose(
        midpoint_parameter,
        midpoint_angle,
        tuple(links),
        tuple(obstacles),
        allowances,
    )


def discrete_clearance_curve(
    poses: Sequence[MotionEnvelopePose],
    result: MotionEnvelopeResult,
) -> dict[str, object]:
    """Return the sampled ``d_min(theta)`` curve from a finite envelope screen.

    The curve is an observation at supplied poses only.  It deliberately carries
    ``continuous_proof=NOT_PROVEN`` so callers cannot mistake a low sampled gap
    for a continuous collision certificate.
    """

    witnesses = {witness.pose_index: witness for witness in result.pose_witnesses}
    samples: list[dict[str, object]] = []
    for index, pose in enumerate(poses):
        witness = witnesses.get(index)
        samples.append(
            {
                "pose_index": index,
                "motion_parameter": float(pose.motion_parameter),
                "fold_angle_deg": float(pose.fold_angle_deg),
                "d_min": witness.minimum_gap if witness is not None else None,
                "object_pair": (
                    [witness.first_object_id, witness.second_object_id]
                    if witness is not None
                    else None
                ),
            }
        )
    finite = [float(sample["d_min"]) for sample in samples if sample["d_min"] is not None]
    minimum = min(finite) if finite else None
    dangerous = min(
        (sample for sample in samples if sample["d_min"] is not None),
        key=lambda sample: (float(sample["d_min"]), int(sample["pose_index"])),
        default=None,
    )
    return {
        "state": "SAMPLED_CLEARANCE_CURVE",
        "method": "DISCRETE_POSE_MINIMUM_GAP",
        "verification_authority": "FINITE_DISCRETE_ENVELOPE_SCREEN",
        "continuous_proof": "NOT_PROVEN",
        "required_clearance": float(result.required_clearance),
        "minimum_d_min": minimum,
        "dangerous_sample": dangerous,
        "samples": samples,
        "reason_codes": [
            "D_MIN_DEFINED_ONLY_AT_SUPPLIED_POSES",
            "FRAME_INTERVALS_NOT_CONTINUOUSLY_CERTIFIED",
        ],
    }


def _screen_pose(
    pose_index: int, pose: MotionEnvelopePose, required_clearance: float, *, include_link_link: bool = True
) -> tuple[list[MotionEnvelopeWitness] | None, str | None]:
    witnesses: list[MotionEnvelopeWitness] = []
    for link in pose.links:
        for obstacle in pose.obstacles:
            clearance, error = _single_pair(link, obstacle)
            if error is not None:
                return None, error
            assert clearance is not None
            witnesses.append(_witness(pose_index, pose, clearance))

    if not include_link_link:
        return witnesses, None
    allowances, error = _allowances_by_pair(pose.shared_link_joints)
    if error is not None:
        return None, error
    for first_index, first in enumerate(pose.links):
        for second in pose.links[first_index + 1 :]:
            clearance, error = _single_pair(first, second)
            if error is not None:
                return None, error
            assert clearance is not None
            allowance = allowances.get(frozenset((first.object_id, second.object_id)))
            if allowance is not None and _violates_clearance(
                clearance.minimum_gap, required_clearance
            ):
                residual, error = _shared_joint_residual_clearance(
                    first, second, allowance, required_clearance
                )
                if error is not None:
                    return None, error
                assert residual is not None
                # Exclusion removes only local contact geometry, never the
                # remaining pair from the witness ledger.  Its safe residual
                # gap is also needed by minimum-gap labels and stricter
                # downstream acquisition thresholds.
                witnesses.append(
                    _witness(
                        pose_index,
                        pose,
                        residual,
                        allowance="SHARED_JOINT_LOCAL_CONTACT_EXCLUDED",
                    )
                )
                continue
            witnesses.append(_witness(pose_index, pose, clearance))
    return witnesses, None


def _single_pair(
    first: EnvelopeObject, second: EnvelopeObject
) -> tuple[EnvelopePairClearance | None, str | None]:
    result = screen_discrete_envelopes((first, second))
    if result.status is DiscreteEnvelopeStatus.INVALID or result.nearest_forbidden_pair is None:
        return None, f"PAIR_SCREEN_INVALID:{result.reason}"
    return result.nearest_forbidden_pair, None


def _allowances_by_pair(
    allowances: Sequence[SharedLinkJoint],
) -> tuple[dict[frozenset[str], SharedLinkJoint] | None, str | None]:
    by_pair: dict[frozenset[str], SharedLinkJoint] = {}
    for allowance in allowances:
        pair = frozenset((allowance.first_link_id, allowance.second_link_id))
        if (
            not allowance.first_link_id
            or not allowance.second_link_id
            or allowance.first_link_id == allowance.second_link_id
            or len(pair) != 2
            or pair in by_pair
            or _point(allowance.position) is None
        ):
            return None, "SHARED_LINK_JOINT_INVALID_OR_DUPLICATE"
        by_pair[pair] = allowance
    return by_pair, None


def _shared_joint_residual_clearance(
    first: PolylineEnvelope,
    second: PolylineEnvelope,
    allowance: SharedLinkJoint,
    required_clearance: float,
) -> tuple[EnvelopePairClearance | None, str | None]:
    point = _point(allowance.position)
    assert point is not None
    first_points = _points(first.centerline)
    second_points = _points(second.centerline)
    if first_points is None or second_points is None:
        return None, "SHARED_LINK_JOINT_POLYLINE_INVALID"
    first_branches = _polyline_branches_from_joint(first, first_points, point)
    second_branches = _polyline_branches_from_joint(second, second_points, point)
    if first_branches is None or second_branches is None:
        return None, "SHARED_LINK_JOINT_NOT_A_COMMON_VERTEX"

    # The local disk is the only permitted material overlap at a physical pin.
    # What remains after it is removed must still meet the requested clearance.
    exclusion = first.effective_radius + second.effective_radius + required_clearance
    trimmed_first = tuple(
        trimmed
        for branch in first_branches
        if (trimmed := _trim_from_endpoint(branch, True, exclusion)) is not None
    )
    trimmed_second = tuple(
        trimmed
        for branch in second_branches
        if (trimmed := _trim_from_endpoint(branch, True, exclusion)) is not None
    )
    if not trimmed_first or not trimmed_second:
        return None, "SHARED_LINK_JOINT_LINK_TOO_SHORT_FOR_LOCAL_ALLOWANCE"
    residuals: list[EnvelopePairClearance] = []
    for first_branch in trimmed_first:
        for second_branch in trimmed_second:
            residual, error = _single_pair(first_branch, second_branch)
            if error is not None:
                return None, error
            assert residual is not None
            residuals.append(residual)
    return min(residuals, key=lambda item: item.minimum_gap), None


def _polyline_branches_from_joint(
    envelope: PolylineEnvelope,
    points: Sequence[Point],
    joint: Point,
) -> tuple[PolylineEnvelope, ...] | None:
    indices = [
        index
        for index, point in enumerate(points)
        if hypot(point[0] - joint[0], point[1] - joint[1]) <= 1e-9
    ]
    if len(indices) != 1:
        return None
    index = indices[0]
    branches: list[PolylineEnvelope] = []
    if index > 0:
        branches.append(
            PolylineEnvelope(
                envelope.object_id,
                tuple(reversed(points[: index + 1])),
                envelope.effective_radius,
            )
        )
    if index < len(points) - 1:
        branches.append(
            PolylineEnvelope(
                envelope.object_id,
                tuple(points[index:]),
                envelope.effective_radius,
            )
        )
    return tuple(branches) or None


def _trim_from_endpoint(
    envelope: PolylineEnvelope, from_start: bool, distance: float
) -> PolylineEnvelope | None:
    points = _points(envelope.centerline)
    if points is None:
        return None
    ordered = list(points if from_start else tuple(reversed(points)))
    remaining = distance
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
            trimmed = tuple(ordered if from_start else reversed(ordered))
            return PolylineEnvelope(envelope.object_id, trimmed, envelope.effective_radius)
        remaining -= length
        ordered.pop(0)
    return None


def _validate_pose(pose: MotionEnvelopePose) -> str | None:
    if not isfinite(pose.motion_parameter) or not 0.0 <= pose.motion_parameter <= 1.0:
        return "MOTION_PARAMETER_INVALID"
    if not isfinite(pose.fold_angle_deg):
        return "FOLD_ANGLE_INVALID"
    if not pose.links:
        return "LINKS_EMPTY"
    ids = [object_.object_id for object_ in (*pose.links, *pose.obstacles)]
    if len(set(ids)) != len(ids):
        return "OBJECT_ID_DUPLICATE"
    return None


def _witness(
    pose_index: int,
    pose: MotionEnvelopePose,
    clearance: EnvelopePairClearance,
    *,
    allowance: str = "NONE",
) -> MotionEnvelopeWitness:
    return MotionEnvelopeWitness(
        pose_index,
        float(pose.motion_parameter),
        float(pose.fold_angle_deg),
        clearance.first_object_id,
        clearance.second_object_id,
        clearance.first_closest_point,
        clearance.second_closest_point,
        clearance.minimum_gap,
        allowance,
    )


def _witness_sort_key(witness: MotionEnvelopeWitness) -> tuple[float, int, str, str]:
    return (
        witness.minimum_gap,
        witness.pose_index,
        witness.first_object_id,
        witness.second_object_id,
    )


def _violates_clearance(minimum_gap: float, required_clearance: float) -> bool:
    """Treat physical contact as forbidden even when no positive margin is requested."""

    return minimum_gap == 0.0 or minimum_gap < required_clearance


def _normalise_constrained_pairs(
    pairs: Sequence[Sequence[str]],
) -> tuple[frozenset[frozenset[str]], str | None]:
    normalised: set[frozenset[str]] = set()
    for pair in pairs:
        if len(pair) != 2:
            return frozenset(), "CONSTRAINED_PAIR_INVALID"
        first, second = str(pair[0]), str(pair[1])
        key = frozenset((first, second))
        if not first or not second or first == second or len(key) != 2:
            return frozenset(), "CONSTRAINED_PAIR_INVALID"
        normalised.add(key)
    return frozenset(normalised), None


def _continuous_not_proven(
    required_clearance: float, reason: str
) -> ContinuousMotionProofResult:
    return ContinuousMotionProofResult(
        ContinuousMotionProofStatus.NOT_PROVEN,
        "NOT_PROVEN",
        required_clearance,
        None,
        reason,
        (reason,),
    )


def _invalid(required_clearance: float, reason: str) -> MotionEnvelopeResult:
    return MotionEnvelopeResult(
        MotionEnvelopeStatus.INVALID,
        required_clearance,
        None,
        (),
        reason,
    )


def _interval_invalid(
    required_clearance: float, model: str, reason: str
) -> ConservativeIntervalResult:
    return ConservativeIntervalResult(
        ConservativeIntervalStatus.INVALID,
        required_clearance,
        None,
        (),
        model,
        reason,
    )


def _rigid_invalid(
    required_clearance: float, model: str, reason: str
) -> RigidIntervalResult:
    return RigidIntervalResult(
        RigidIntervalStatus.INVALID,
        required_clearance,
        None,
        (),
        model,
        reason,
        ("RIGID_INTERVAL_SCREEN_UNAVAILABLE", reason),
    )


def _interval_boxes(
    first: MotionEnvelopePose, second: MotionEnvelopePose
) -> tuple[dict[str, tuple[float, float, float, float, bool]], str | None]:
    first_objects = {item.object_id: item for item in (*first.links, *first.obstacles)}
    second_objects = {item.object_id: item for item in (*second.links, *second.obstacles)}
    if set(first_objects) != set(second_objects):
        return {}, "OBJECT_SET_CHANGES_BETWEEN_POSES"
    boxes: dict[str, tuple[float, float, float, float, bool]] = {}
    for object_id, first_object in first_objects.items():
        second_object = second_objects[object_id]
        if type(first_object) is not type(second_object):
            return {}, f"OBJECT_TYPE_CHANGES:{object_id}"
        first_points = (
            _points(first_object.centerline)
            if isinstance(first_object, PolylineEnvelope)
            else _points(first_object.boundary)
        )
        second_points = (
            _points(second_object.centerline)
            if isinstance(second_object, PolylineEnvelope)
            else _points(second_object.boundary)
        )
        if (
            first_points is None
            or second_points is None
            or len(first_points) != len(second_points)
        ):
            return {}, f"OBJECT_VERTEX_COUNT_CHANGES:{object_id}"
        radius = (
            max(first_object.effective_radius, second_object.effective_radius)
            if isinstance(first_object, PolylineEnvelope)
            else 0.0
        )
        all_points = (*first_points, *second_points)
        boxes[object_id] = (
            min(point[0] for point in all_points) - radius,
            max(point[0] for point in all_points) + radius,
            min(point[1] for point in all_points) - radius,
            max(point[1] for point in all_points) + radius,
            isinstance(first_object, PolylineEnvelope),
        )
    return boxes, None


def _rigid_interval_boxes(
    first: MotionEnvelopePose, second: MotionEnvelopePose
) -> tuple[dict[str, tuple[float, float, float, float, bool]], str | None]:
    first_objects = {item.object_id: item for item in (*first.links, *first.obstacles)}
    second_objects = {item.object_id: item for item in (*second.links, *second.obstacles)}
    if set(first_objects) != set(second_objects):
        return {}, "OBJECT_SET_CHANGES_BETWEEN_POSES"
    boxes: dict[str, tuple[float, float, float, float, bool]] = {}
    angle_hint = (float(second.fold_angle_deg) - float(first.fold_angle_deg)) * pi / 180.0
    for object_id, first_object in first_objects.items():
        second_object = second_objects[object_id]
        if type(first_object) is not type(second_object):
            return {}, f"OBJECT_TYPE_CHANGES:{object_id}"
        first_points = (
            _points(first_object.centerline)
            if isinstance(first_object, PolylineEnvelope)
            else _points(first_object.boundary)
        )
        second_points = (
            _points(second_object.centerline)
            if isinstance(second_object, PolylineEnvelope)
            else _points(second_object.boundary)
        )
        if (
            first_points is None
            or second_points is None
            or len(first_points) != len(second_points)
        ):
            return {}, f"OBJECT_VERTEX_COUNT_CHANGES:{object_id}"
        transform = _infer_rigid_transform(first_points, second_points, angle_hint)
        if transform is None:
            return {}, f"RIGID_TRANSFORM_NOT_INFERABLE:{object_id}"
        angle, translation = transform
        radius = (
            max(first_object.effective_radius, second_object.effective_radius)
            if isinstance(first_object, PolylineEnvelope)
            else 0.0
        )
        bounds = [_rigid_arc_box(point, angle, translation) for point in first_points]
        boxes[object_id] = (
            min(item[0] for item in bounds) - radius,
            max(item[1] for item in bounds) + radius,
            min(item[2] for item in bounds) - radius,
            max(item[3] for item in bounds) + radius,
            isinstance(first_object, PolylineEnvelope),
        )
    return boxes, None


def _infer_rigid_transform(
    first: Sequence[Point], second: Sequence[Point], angle_hint: float
) -> tuple[float, Point] | None:
    pair: tuple[Point, Point, Point, Point] | None = None
    for first_index, first_point in enumerate(first):
        for second_index in range(first_index + 1, len(first)):
            first_vector = (
                first[second_index][0] - first_point[0],
                first[second_index][1] - first_point[1],
            )
            if hypot(*first_vector) > 1e-12:
                pair = (first_point, first[second_index], second[first_index], second[second_index])
                break
        if pair is not None:
            break
    if pair is None:
        return None
    first_start, first_end, second_start, second_end = pair
    first_vector = (first_end[0] - first_start[0], first_end[1] - first_start[1])
    second_vector = (second_end[0] - second_start[0], second_end[1] - second_start[1])
    if abs(hypot(*first_vector) - hypot(*second_vector)) > 1e-7 * max(1.0, hypot(*first_vector)):
        return None
    base_angle = atan2(
        first_vector[0] * second_vector[1] - first_vector[1] * second_vector[0],
        first_vector[0] * second_vector[0] + first_vector[1] * second_vector[1],
    )
    angle = base_angle
    if isfinite(angle_hint) and abs(sin((angle_hint - base_angle) / 2.0)) <= 1e-7:
        angle = base_angle + 2.0 * pi * round((angle_hint - base_angle) / (2.0 * pi))
    cosine, sine = cos(angle), sin(angle)
    translation = (
        second_start[0] - (cosine * first_start[0] - sine * first_start[1]),
        second_start[1] - (sine * first_start[0] + cosine * first_start[1]),
    )
    scale = max(1.0, *(hypot(*point) for point in (*first, *second)))
    tolerance = 1e-7 * scale
    for first_point, second_point in zip(first, second, strict=True):
        mapped = (
            cosine * first_point[0] - sine * first_point[1] + translation[0],
            sine * first_point[0] + cosine * first_point[1] + translation[1],
        )
        if hypot(mapped[0] - second_point[0], mapped[1] - second_point[1]) > tolerance:
            return None
    return angle, translation


def _rigid_arc_box(point: Point, angle: float, translation: Point) -> tuple[float, float, float, float]:
    x_bounds = _arc_component_bounds(point, angle, translation[0], component="x")
    y_bounds = _arc_component_bounds(point, angle, translation[1], component="y")
    return x_bounds[0], x_bounds[1], y_bounds[0], y_bounds[1]


def _arc_component_bounds(
    point: Point, angle: float, translation: float, *, component: str
) -> tuple[float, float]:
    radius = hypot(*point)
    if radius <= 1e-14:
        rotational = (0.0, 0.0)
    else:
        phase = atan2(point[1], point[0])
        critical_offset = 0.0 if component == "x" else pi / 2.0
        low, high = sorted((0.0, angle))
        candidates = [0.0, angle]
        start = floor((low + phase - critical_offset) / pi) - 1
        stop = ceil((high + phase - critical_offset) / pi) + 1
        candidates.extend(
            -phase + critical_offset + index * pi for index in range(start, stop + 1)
        )
        values = []
        for candidate in candidates:
            if low - 1e-12 <= candidate <= high + 1e-12:
                values.append(
                    radius * (
                        cos(candidate + phase)
                        if component == "x"
                        else sin(candidate + phase)
                    )
                )
        rotational = (min(values), max(values))
    translation_bounds = (min(0.0, translation), max(0.0, translation))
    return rotational[0] + translation_bounds[0], rotational[1] + translation_bounds[1]


def _interval_allowance_pairs(
    first: MotionEnvelopePose, second: MotionEnvelopePose
) -> set[frozenset[str]]:
    return {
        frozenset((allowance.first_link_id, allowance.second_link_id))
        for allowance in (*first.shared_link_joints, *second.shared_link_joints)
    }


def _aabb_gap(
    first: tuple[float, float, float, float, bool],
    second: tuple[float, float, float, float, bool],
) -> float:
    x_gap = max(0.0, first[0] - second[1], second[0] - first[1])
    y_gap = max(0.0, first[2] - second[3], second[2] - first[3])
    return hypot(x_gap, y_gap)


def _interval_witness_sort_key(
    witness: ConservativeIntervalWitness,
) -> tuple[float, int, str, str]:
    return (
        witness.lower_bound_gap,
        witness.interval_index,
        witness.first_object_id,
        witness.second_object_id,
    )


def _rigid_witness_sort_key(
    witness: RigidIntervalWitness,
) -> tuple[float, int, str, str]:
    return (
        witness.lower_bound_gap,
        witness.interval_index,
        witness.first_object_id,
        witness.second_object_id,
    )


def _points(value: Sequence[Sequence[float]]) -> tuple[Point, ...] | None:
    try:
        points = tuple((float(point[0]), float(point[1])) for point in value)
    except (IndexError, TypeError, ValueError):
        return None
    if len(points) < 2 or not all(isfinite(value) for point in points for value in point):
        return None
    return points


def _point(value: Sequence[float]) -> Point | None:
    points = _points((value, value))
    return points[0] if points is not None else None


def _endpoint_matches(points: Sequence[Point], target: Point) -> bool | None:
    if hypot(points[0][0] - target[0], points[0][1] - target[1]) <= 1e-9:
        return True
    if hypot(points[-1][0] - target[0], points[-1][1] - target[1]) <= 1e-9:
        return False
    return None
