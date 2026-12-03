"""Fail-closed continuous safety bounds for an analytic four-bar branch.

The verifier combines the analytic circle-closure interval in
``continuous_fourbar`` with a kinematic Lipschitz bound.  For each supplied
motion interval it evaluates endpoint solid distances, then subtracts a
declared upper bound on the Hausdorff displacement of both objects.  The
result is a proof only for the reconstructed four-bar branch and the supplied
envelope model; missing or ambiguous geometry remains ``UNRESOLVED``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import hypot, isfinite

from ..collision.envelope2d import (
    EnvelopeObject,
    PolygonObstacle,
    PolylineEnvelope,
    screen_discrete_envelopes,
)
from ..collision.motion_envelope import (
    MotionEnvelopePose,
    SharedLinkJoint,
    screen_discrete_motion_envelopes,
)
from .continuous_fourbar import (
    FourBarBranchModel,
    _solve_on_selected_branch,
    prove_fourbar_closure_interval,
)


@dataclass(frozen=True, slots=True)
class ContinuousSafetyWitness:
    """Conservative lower bound for one object pair over one interval."""

    interval_index: int
    start_parameter: float
    end_parameter: float
    first_object_id: str
    second_object_id: str
    endpoint_gap: float
    displacement_bound: float
    lower_bound_gap: float


@dataclass(frozen=True, slots=True)
class ContinuousFourBarSafetyResult:
    """Proof status and evidence for a complete supplied motion trace."""

    status: str
    proof_status: str
    required_clearance: float
    global_lower_bound: float | None
    wing_separation_lower_bound: float | None
    branch_continuity: str
    minimum_branch_sine: float
    object_speed_bounds: Mapping[str, float]
    interval_witnesses: tuple[ContinuousSafetyWitness, ...]
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, object]:
        return {
            "status": self.status,
            "proof_status": self.proof_status,
            "required_clearance": self.required_clearance,
            "global_lower_bound": self.global_lower_bound,
            "wing_separation_lower_bound": self.wing_separation_lower_bound,
            "branch_continuity": self.branch_continuity,
            "minimum_branch_sine": self.minimum_branch_sine,
            "object_speed_bounds": dict(self.object_speed_bounds),
            "interval_witnesses": [
                {
                    "interval_index": item.interval_index,
                    "start_parameter": item.start_parameter,
                    "end_parameter": item.end_parameter,
                    "first_object_id": item.first_object_id,
                    "second_object_id": item.second_object_id,
                    "endpoint_gap": item.endpoint_gap,
                    "displacement_bound": item.displacement_bound,
                    "lower_bound_gap": item.lower_bound_gap,
                }
                for item in self.interval_witnesses
            ],
            "reason_codes": list(self.reason_codes),
        }


def prove_fourbar_continuous_safety(
    model: FourBarBranchModel,
    poses: Sequence[MotionEnvelopePose],
    *,
    required_clearance: float,
    minimum_branch_sine: float = 1e-5,
    wing_object_ids: Sequence[str] = (),
    object_speed_bounds: Mapping[str, float] | None = None,
    initial_common_edge: Sequence[Sequence[float]] | None = None,
    wing_object_ids_for_initial_edge: Sequence[str] = (),
) -> ContinuousFourBarSafetyResult:
    """Return a proof only when every interval has a conservative lower bound.

    ``object_speed_bounds`` may provide independently certified Hausdorff
    rates per unit normalized motion.  Missing link rates are derived from the
    four-bar derivative bound; moving polygon obstacles are rejected unless a
    rate is explicitly supplied.  ``wing_object_ids`` identifies both wing
    solids whose pair must also pass the same bound.
    """

    if not isfinite(required_clearance) or required_clearance < 0.0:
        return _invalid(required_clearance, "REQUIRED_CLEARANCE_INVALID")
    if len(poses) < 2:
        return _invalid(required_clearance, "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES")
    if not isfinite(minimum_branch_sine) or minimum_branch_sine < 0.0:
        return _invalid(required_clearance, "MINIMUM_BRANCH_SINE_INVALID")
    parameters = tuple(float(pose.motion_parameter) for pose in poses)
    if any(not isfinite(value) for value in parameters) or any(
        end <= start for start, end in zip(parameters[:-1], parameters[1:], strict=True)
    ):
        return _invalid(required_clearance, "MOTION_PARAMETERS_MUST_BE_STRICTLY_INCREASING")
    if parameters[0] < 0.0 or parameters[-1] > 1.0:
        return _invalid(required_clearance, "MOTION_PARAMETERS_OUT_OF_RANGE")

    closure = prove_fourbar_closure_interval(model, minimum_branch_sine=minimum_branch_sine)
    if closure.state != "CONTINUOUS_CLOSURE_PROVEN" or closure.minimum_branch_sine < minimum_branch_sine:
        reason = "CONTINUOUS_BRANCH_CLOSURE_UNRESOLVED"
        if closure.state == "INFEASIBLE_CONTINUOUS_CLOSURE":
            reason = "CONTINUOUS_BRANCH_CLOSURE_INFEASIBLE"
        return _result(
            "UNRESOLVED",
            required_clearance,
            None,
            None,
            "UNRESOLVED",
            closure.minimum_branch_sine,
            {},
            (),
            (reason, *closure.reason_codes),
        )
    branch_start = _solve_on_selected_branch(model, 0.0)
    branch_end = _solve_on_selected_branch(model, 1.0)
    if (
        branch_start is None
        or branch_end is None
        or branch_start.branch_sign != branch_end.branch_sign
        or max(branch_start.closure_residual, branch_end.closure_residual) > 1e-8
    ):
        return _result(
            "UNRESOLVED",
            required_clearance,
            None,
            None,
            "UNRESOLVED",
            closure.minimum_branch_sine,
            {},
            (),
            ("SELECTED_BRANCH_TRACE_INCONSISTENT",),
        )

    speeds, speed_errors = _derive_object_speed_bounds(model, poses, object_speed_bounds)
    if speed_errors:
        return _result(
            "UNRESOLVED",
            required_clearance,
            None,
            None,
            "SINGLE_BRANCH_NON_SINGULAR",
            closure.minimum_branch_sine,
            speeds,
            (),
            tuple(speed_errors),
        )

    witnesses: list[ContinuousSafetyWitness] = []
    wing_ids = frozenset(str(item) for item in wing_object_ids)
    if not wing_ids:
        object_ids = {
            object_.object_id
            for pose in poses
            for object_ in (*pose.links, *pose.obstacles)
        }
        inferred_wings = tuple(sorted(object_id for object_id in object_ids if "wing" in object_id.lower()))
        if len(inferred_wings) == 2:
            wing_ids = frozenset(inferred_wings)
    wing_bounds: list[float] = []
    for index, (first, second) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        # A pose-level entity screen is required before the Lipschitz bound is
        # considered.  Shared pin contacts are checked locally by the motion
        # envelope module; all other link/wing/keep-out/self pairs remain
        # forbidden.  This is still only a prerequisite screen, not the proof.
        entity_screen = screen_discrete_motion_envelopes(
            (first, second), required_clearance=required_clearance
        )
        if entity_screen.status.value != "CLEAR_AT_DISCRETE_POSES":
            return _result(
                "UNRESOLVED",
                required_clearance,
                None,
                None,
                "SINGLE_BRANCH_NON_SINGULAR",
                closure.minimum_branch_sine,
                speeds,
                tuple(witnesses),
                ("DISCRETE_ENTITY_COLLISION_WITNESSED", entity_screen.reason),
            )
        first_result = screen_discrete_envelopes((*first.links, *first.obstacles))
        second_result = screen_discrete_envelopes((*second.links, *second.obstacles))
        first_pairs = {frozenset((item.first_object_id, item.second_object_id)): item for item in first_result.pair_clearances}
        second_pairs = {frozenset((item.first_object_id, item.second_object_id)): item for item in second_result.pair_clearances}
        if set(first_pairs) != set(second_pairs):
            return _result(
                "UNRESOLVED",
                required_clearance,
                None,
                None,
                "SINGLE_BRANCH_NON_SINGULAR",
                closure.minimum_branch_sine,
                speeds,
                tuple(witnesses),
                ("OBJECT_SET_CHANGES_BETWEEN_POSES",),
            )
        for pair_key, first_pair in first_pairs.items():
            second_pair = second_pairs[pair_key]
            if first_pair.contact_permitted or second_pair.contact_permitted:
                continue
            first_id, second_id = first_pair.first_object_id, first_pair.second_object_id
            pair_key = frozenset((first_id, second_id))
            if pair_key in _shared_joint_pairs(first, second):
                continue
            if (
                initial_common_edge is not None
                and frozenset(wing_object_ids_for_initial_edge) == pair_key
                and first.motion_parameter == 0.0
            ):
                # The initial wing overlap is permitted only for the declared
                # complete edge and only on the first interval.  A later
                # interval must carry a positive lower bound.
                continue
            interval_length = second.motion_parameter - first.motion_parameter
            displacement = (speeds[first_id] + speeds[second_id]) * interval_length
            endpoint_gap = min(first_pair.minimum_gap, second_pair.minimum_gap)
            lower_bound = endpoint_gap - displacement
            witness = ContinuousSafetyWitness(
                index,
                first.motion_parameter,
                second.motion_parameter,
                first_id,
                second_id,
                endpoint_gap,
                displacement,
                lower_bound,
            )
            witnesses.append(witness)
            if wing_ids and wing_ids == pair_key:
                wing_bounds.append(lower_bound)

    if not witnesses:
        return _result(
            "UNRESOLVED",
            required_clearance,
            None,
            None,
            "SINGLE_BRANCH_NON_SINGULAR",
            closure.minimum_branch_sine,
            speeds,
            (),
            ("NO_FORBIDDEN_OBJECT_PAIRS",),
        )
    global_bound = min(item.lower_bound_gap for item in witnesses)
    if wing_ids and not wing_bounds:
        return _result(
            "UNRESOLVED",
            required_clearance,
            global_bound,
            None,
            "SINGLE_BRANCH_NON_SINGULAR",
            closure.minimum_branch_sine,
            speeds,
            tuple(witnesses),
            ("WING_PAIR_NOT_PRESENT_IN_MOTION_TRACE",),
        )
    wing_bound = min(wing_bounds) if wing_bounds else global_bound
    if global_bound < required_clearance or wing_bound < required_clearance:
        return _result(
            "UNRESOLVED",
            required_clearance,
            global_bound,
            wing_bound,
            "SINGLE_BRANCH_NON_SINGULAR",
            closure.minimum_branch_sine,
            speeds,
            tuple(witnesses),
            ("KINEMATIC_LIPSCHITZ_LOWER_BOUND_BELOW_REQUIRED_CLEARANCE",),
        )
    return _result(
        "PROVEN",
        required_clearance,
        global_bound,
        wing_bound,
        "SINGLE_BRANCH_NON_SINGULAR",
        closure.minimum_branch_sine,
        speeds,
        tuple(witnesses),
        (
            "ANALYTIC_4R_CLOSURE_INTERVAL_PROVEN",
            "ANALYTIC_4R_JOINT_DERIVATIVE_BOUND",
            "ENDPOINT_SOLID_DISTANCE_MINUS_KINEMATIC_LIPSCHITZ_BOUND",
            "ALL_INTERVAL_LOWER_BOUNDS_MEET_REQUIRED_CLEARANCE",
        ),
    )


def prove_fourbar_real_trace(
    model: FourBarBranchModel,
    poses: Sequence[MotionEnvelopePose],
    *,
    required_clearance: float,
    link_object_ids: Mapping[str, str] | None = None,
    fixed_wing_object_id: str = "fixed-wing",
    moving_wing_object_id: str = "moving-wing",
    initial_common_edge: Sequence[Sequence[float]] | None = None,
    joint_tolerance: float = 1e-7,
    object_speed_bounds: Mapping[str, float] | None = None,
    minimum_branch_sine: float = 1e-5,
) -> ContinuousFourBarSafetyResult:
    """Audit a complete, branch-consistent four-bar solid trace.

    This strict entry point validates all four physical link solids against the
    analytic A-B-C-D branch before invoking the continuous lower-bound proof.
    Curved centre-lines are accepted, but their Hausdorff rates must be
    explicitly supplied in ``object_speed_bounds`` because endpoint motion
    alone does not bound an independently changing curve.  The initial wing
    common edge may be exempted exactly once by supplying its two endpoints;
    it is never a full-time or whole-wing contact permission.
    """

    invalid = _validate_real_trace_request(
        poses,
        required_clearance,
        joint_tolerance,
        fixed_wing_object_id,
        moving_wing_object_id,
        initial_common_edge,
    )
    if invalid is not None:
        return _result("UNRESOLVED", required_clearance, None, None, "UNRESOLVED", 0.0, {}, (), (invalid,))
    ids = {
        "input": "input-link",
        "coupler": "coupler-link",
        "output": "output-link",
        "ground": "ground-link",
    }
    if link_object_ids is not None:
        if set(link_object_ids) != set(ids) or any(
            not isinstance(value, str) or not value for value in link_object_ids.values()
        ):
            return _result(
                "UNRESOLVED", required_clearance, None, None, "UNRESOLVED", 0.0, {}, (),
                ("COMPLETE_FOURBAR_LINK_ID_MAP_REQUIRED",),
            )
        ids = {key: str(value) for key, value in link_object_ids.items()}
    if len(set(ids.values())) != 4:
        return _result(
            "UNRESOLVED", required_clearance, None, None, "UNRESOLVED", 0.0, {}, (),
            ("FOURBAR_LINK_OBJECT_IDS_MUST_BE_UNIQUE",),
        )

    trace: list[MotionEnvelopePose] = []
    expected_roles = ("input", "coupler", "output", "ground")
    branch_sign: int | None = None
    for index, pose in enumerate(poses):
        solved = _solve_on_selected_branch(model, float(pose.motion_parameter))
        if solved is None:
            return _real_trace_failure(required_clearance, f"TRACE_{index}_CLOSURE_UNAVAILABLE")
        if branch_sign is None:
            branch_sign = solved.branch_sign
        elif solved.branch_sign != branch_sign:
            return _real_trace_failure(required_clearance, "TRACE_ASSEMBLY_BRANCH_SIGN_CHANGED")
        objects = {item.object_id: item for item in pose.links}
        if any(ids[role] not in objects for role in expected_roles):
            missing = next(role for role in expected_roles if ids[role] not in objects)
            return _real_trace_failure(required_clearance, f"TRACE_{index}_MISSING_{missing.upper()}_LINK")
        points = {
            "a": model.fixed_input_joint,
            "b": solved.input_joint,
            "c": solved.output_joint,
            "d": model.fixed_output_joint,
        }
        expected = {
            "input": (points["a"], points["b"]),
            "coupler": (points["b"], points["c"]),
            "output": (points["c"], points["d"]),
            "ground": (points["a"], points["d"]),
        }
        for role in expected_roles:
            object_ = objects[ids[role]]
            if not isinstance(object_, PolylineEnvelope):
                return _real_trace_failure(required_clearance, f"TRACE_{index}_{role.upper()}_LINK_NOT_POLYLINE")
            if not _polyline_matches_endpoints(object_.centerline, expected[role], joint_tolerance):
                return _real_trace_failure(required_clearance, f"TRACE_{index}_{role.upper()}_ENDPOINT_MISMATCH")
        # The four local permissions are exactly the physical A/B/C/D pins.
        joints = (
            SharedLinkJoint(ids["input"], ids["ground"], points["a"]),
            SharedLinkJoint(ids["input"], ids["coupler"], points["b"]),
            SharedLinkJoint(ids["coupler"], ids["output"], points["c"]),
            SharedLinkJoint(ids["output"], ids["ground"], points["d"]),
        )
        trace.append(
            MotionEnvelopePose(
                pose.motion_parameter,
                pose.fold_angle_deg,
                pose.links,
                pose.obstacles,
                joints,
            )
        )

    speed_errors = _require_real_trace_speed_bounds(trace, ids, object_speed_bounds)
    if speed_errors:
        return _real_trace_failure(required_clearance, speed_errors[0])
    edge_error = _validate_initial_common_edge(
        trace[0], fixed_wing_object_id, moving_wing_object_id, initial_common_edge, joint_tolerance
    )
    if edge_error is not None:
        return _real_trace_failure(required_clearance, edge_error)
    result = prove_fourbar_continuous_safety(
        model,
        tuple(trace),
        required_clearance=required_clearance,
        minimum_branch_sine=minimum_branch_sine,
        wing_object_ids=(fixed_wing_object_id, moving_wing_object_id),
        object_speed_bounds=object_speed_bounds,
        initial_common_edge=initial_common_edge,
        wing_object_ids_for_initial_edge=(fixed_wing_object_id, moving_wing_object_id),
    )
    if initial_common_edge is not None and result.status == "PROVEN":
        return _result(
            result.status,
            result.required_clearance,
            result.global_lower_bound,
            result.wing_separation_lower_bound,
            result.branch_continuity,
            result.minimum_branch_sine,
            result.object_speed_bounds,
            result.interval_witnesses,
            (*result.reason_codes, "INITIAL_COMMON_EDGE_EXEMPTED_ONLY_AT_PARAMETER_ZERO"),
        )
    return result


def _real_trace_failure(required_clearance: float, reason: str) -> ContinuousFourBarSafetyResult:
    return _result("UNRESOLVED", required_clearance, None, None, "UNRESOLVED", 0.0, {}, (), (reason,))


def _validate_real_trace_request(
    poses: Sequence[MotionEnvelopePose],
    required_clearance: float,
    joint_tolerance: float,
    fixed_wing_object_id: str,
    moving_wing_object_id: str,
    initial_common_edge: Sequence[Sequence[float]] | None,
) -> str | None:
    if not isfinite(required_clearance) or required_clearance < 0.0:
        return "REQUIRED_CLEARANCE_INVALID"
    if len(poses) < 2:
        return "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES"
    if not isfinite(joint_tolerance) or joint_tolerance <= 0.0:
        return "JOINT_TOLERANCE_INVALID"
    if not fixed_wing_object_id or not moving_wing_object_id or fixed_wing_object_id == moving_wing_object_id:
        return "WING_OBJECT_IDS_INVALID"
    if initial_common_edge is not None:
        edge = _normalised_edge(initial_common_edge)
        if edge is None:
            return "INITIAL_COMMON_EDGE_REQUIRES_TWO_DISTINCT_POINTS"
        if poses[0].motion_parameter != 0.0:
            return "INITIAL_COMMON_EDGE_REQUIRES_ZERO_PARAMETER_FIRST_POSE"
    return None


def _require_real_trace_speed_bounds(
    poses: Sequence[MotionEnvelopePose], ids: Mapping[str, str], declared: Mapping[str, float] | None
) -> tuple[str, ...]:
    declared = declared or {}
    required = {ids[role] for role in ("input", "coupler", "output")}
    required.update(
        object_.object_id
        for pose in poses
        for object_ in pose.obstacles
        if object_.object_id != ids["ground"]
    )
    missing = sorted(object_id for object_id in required if object_id not in declared)
    if missing:
        return (f"REAL_TRACE_OBJECT_SPEED_BOUND_MISSING:{missing[0]}",)
    for object_id in required:
        try:
            value = float(declared[object_id])
        except (TypeError, ValueError):
            return (f"REAL_TRACE_OBJECT_SPEED_BOUND_INVALID:{object_id}",)
        if not isfinite(value) or value < 0.0:
            return (f"REAL_TRACE_OBJECT_SPEED_BOUND_INVALID:{object_id}",)
    if ids["ground"] in declared and float(declared[ids["ground"]]) != 0.0:
        return ("REAL_TRACE_GROUND_SPEED_BOUND_MUST_BE_ZERO",)
    return ()


def _polyline_matches_endpoints(
    centerline: Sequence[Sequence[float]], expected: tuple[tuple[float, float], tuple[float, float]], tolerance: float
) -> bool:
    try:
        points = tuple((float(item[0]), float(item[1])) for item in centerline)
    except (IndexError, TypeError, ValueError):
        return False
    if len(points) < 2:
        return False
    return (
        _distance(points[0], expected[0]) <= tolerance and _distance(points[-1], expected[1]) <= tolerance
    ) or (
        _distance(points[0], expected[1]) <= tolerance and _distance(points[-1], expected[0]) <= tolerance
    )


def _shared_joint_pairs(first: MotionEnvelopePose, second: MotionEnvelopePose) -> set[frozenset[str]]:
    return {
        frozenset((item.first_link_id, item.second_link_id))
        for item in (*first.shared_link_joints, *second.shared_link_joints)
    }


def _normalised_edge(value: Sequence[Sequence[float]]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    try:
        points = tuple((float(item[0]), float(item[1])) for item in value)
    except (IndexError, TypeError, ValueError):
        return None
    if len(points) != 2 or any(not isfinite(item) for point in points for item in point):
        return None
    return points if _distance(points[0], points[1]) > 1e-12 else None


def _validate_initial_common_edge(
    pose: MotionEnvelopePose,
    fixed_id: str,
    moving_id: str,
    edge: Sequence[Sequence[float]] | None,
    tolerance: float,
) -> str | None:
    objects = {item.object_id: item for item in pose.obstacles}
    fixed = objects.get(fixed_id)
    moving = objects.get(moving_id)
    if not isinstance(fixed, PolygonObstacle) or not isinstance(moving, PolygonObstacle):
        return "INITIAL_COMMON_EDGE_WING_POLYGONS_REQUIRED"
    if edge is None:
        return None
    common = _normalised_edge(edge)
    if common is None or not _polygon_has_segment(fixed.boundary, common, tolerance) or not _polygon_has_segment(moving.boundary, common, tolerance):
        return "INITIAL_COMMON_EDGE_NOT_A_COMPLETE_EDGE_OF_BOTH_WINGS"
    if _polygon_interiors_overlap(fixed.boundary, moving.boundary, tolerance):
        return "INITIAL_WING_INTERIORS_OVERLAP_OUTSIDE_COMMON_EDGE"
    return None


def _polygon_has_segment(boundary: Sequence[Sequence[float]], edge: tuple[tuple[float, float], tuple[float, float]], tolerance: float) -> bool:
    try:
        points = tuple((float(item[0]), float(item[1])) for item in boundary)
    except (IndexError, TypeError, ValueError):
        return False
    return any(
        (_distance(start, edge[0]) <= tolerance and _distance(end, edge[1]) <= tolerance)
        or (_distance(start, edge[1]) <= tolerance and _distance(end, edge[0]) <= tolerance)
        for start, end in zip(points, points[1:] + points[:1], strict=True)
    )


def _polygon_interiors_overlap(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]], tolerance: float) -> bool:
    try:
        left = tuple((float(item[0]), float(item[1])) for item in first)
        right = tuple((float(item[0]), float(item[1])) for item in second)
    except (IndexError, TypeError, ValueError):
        return True
    return any(_point_inside(point, right, tolerance) for point in left) or any(
        _point_inside(point, left, tolerance) for point in right
    )


def _point_inside(point: tuple[float, float], polygon: Sequence[tuple[float, float]], tolerance: float) -> bool:
    x, y = point
    inside = False
    for start, end in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if _distance_to_segment(point, start, end) <= tolerance:
            continue
        if (start[1] > y) != (end[1] > y) and start[0] + (y - start[1]) * (end[0] - start[0]) / (end[1] - start[1]) > x:
            inside = not inside
    return inside


def _distance_to_segment(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    denominator = dx * dx + dy * dy
    if denominator <= 1e-24:
        return _distance(point, start)
    fraction = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denominator))
    return hypot(point[0] - start[0] - fraction * dx, point[1] - start[1] - fraction * dy)


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


def _derive_object_speed_bounds(
    model: FourBarBranchModel,
    poses: Sequence[MotionEnvelopePose],
    declared: Mapping[str, float] | None,
) -> tuple[dict[str, float], list[str]]:
    closure = prove_fourbar_closure_interval(model)
    sine = max(closure.minimum_branch_sine, 1e-12)
    input_speed = abs(model.input_length * model.input_sweep_rad)
    output_speed = input_speed / sine
    default_speed = input_speed + output_speed
    speeds: dict[str, float] = {}
    errors: list[str] = []
    declared = declared or {}
    for pose in poses:
        for object_ in (*pose.links, *pose.obstacles):
            object_id = object_.object_id
            if object_id in speeds:
                continue
            if object_id in declared:
                value = float(declared[object_id])
                if not isfinite(value) or value < 0.0:
                    errors.append(f"OBJECT_SPEED_BOUND_INVALID:{object_id}")
                else:
                    speeds[object_id] = value
            elif isinstance(object_, PolylineEnvelope):
                speeds[object_id] = default_speed
            elif isinstance(object_, PolygonObstacle):
                # Polygon motion cannot be inferred from a 4R joint model.
                if any(_polygon_changed(object_, other, object_id) for other in _matching_objects(poses, object_id)):
                    errors.append(f"MOVING_POLYGON_SPEED_BOUND_MISSING:{object_id}")
                else:
                    speeds[object_id] = 0.0
    return speeds, errors


def _matching_objects(poses: Sequence[MotionEnvelopePose], object_id: str) -> tuple[EnvelopeObject, ...]:
    return tuple(
        object_
        for pose in poses
        for object_ in (*pose.links, *pose.obstacles)
        if object_.object_id == object_id
    )


def _polygon_changed(first: PolygonObstacle, second: EnvelopeObject, object_id: str) -> bool:
    if not isinstance(second, PolygonObstacle) or second.object_id != object_id:
        return True
    return tuple(tuple(float(value) for value in point) for point in first.boundary) != tuple(
        tuple(float(value) for value in point) for point in second.boundary
    )


def _result(
    status: str,
    required_clearance: float,
    global_bound: float | None,
    wing_bound: float | None,
    branch: str,
    sine: float,
    speeds: Mapping[str, float],
    witnesses: Sequence[ContinuousSafetyWitness],
    reasons: Sequence[str],
) -> ContinuousFourBarSafetyResult:
    return ContinuousFourBarSafetyResult(
        status,
        "PROVEN" if status == "PROVEN" else "UNRESOLVED",
        required_clearance,
        global_bound,
        wing_bound,
        branch,
        sine,
        dict(speeds),
        tuple(witnesses),
        tuple(dict.fromkeys(reasons)),
    )


def _invalid(required_clearance: float, reason: str) -> ContinuousFourBarSafetyResult:
    return _result("INVALID", required_clearance, None, None, "UNRESOLVED", 0.0, {}, (), (reason,))
