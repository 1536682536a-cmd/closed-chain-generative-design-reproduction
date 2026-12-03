"""Adaptive numerical diagnostics for one assembled planar four-bar branch.

This module is deliberately *not* a continuous collision detector or a
mechanism verifier.  It inserts deterministic midpoint samples into a known
four-bar motion, which is useful for discovering a missed branch loss,
near-toggle configuration, or an excessively nonlinear interval before a
later rigorous continuation/CCD stage is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, isfinite, pi, sin

Point = tuple[float, float]
_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class FourBarBranchModel:
    """Geometry and prescribed input-angle range for an assembled 4R branch.

    ``initial_output_joint`` selects the intended circle-intersection branch
    at parameter zero.  The diagnostic then retains that signed branch rather
    than silently switching to the other assembly mode.
    """

    fixed_input_joint: Point
    fixed_output_joint: Point
    input_length: float
    coupler_length: float
    output_length: float
    input_initial_angle_rad: float
    input_sweep_rad: float
    initial_output_joint: Point


@dataclass(frozen=True, slots=True)
class FourBarBranchPose:
    """A finite numerical closure sample; it carries no safety authority."""

    parameter: float
    input_joint: Point
    output_joint: Point
    closure_residual: float
    branch_sign: int
    branch_sine: float


@dataclass(frozen=True, slots=True)
class AdaptiveIntervalDiagnostic:
    """One accepted or unresolved interval from the adaptive sample tree."""

    start_parameter: float
    end_parameter: float
    midpoint_parameter: float
    input_chord_deviation: float
    output_chord_deviation: float
    maximum_chord_deviation: float
    maximum_closure_residual: float
    minimum_branch_sine: float
    depth: int
    status: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AdaptiveFourBarDiagnostic:
    """Diagnostic evidence from finite adaptive sampling only.

    ``state`` is intentionally never ``SAFE`` or ``VERIFIED``.  A completed
    scan merely says that its finite samples were internally consistent with
    the specified tolerances.
    """

    state: str
    continuous_safety: str
    branch_continuity: str
    closure_tolerance: float
    chord_deviation_tolerance: float
    maximum_closure_residual: float
    maximum_interpolation_deviation: float
    minimum_branch_sine: float
    evaluated_sample_count: int
    refined_interval_count: int
    unresolved_interval_count: int
    intervals: tuple[AdaptiveIntervalDiagnostic, ...]
    reason_codes: tuple[str, ...]
    poses: tuple[FourBarBranchPose, ...] = ()

    def payload(self) -> dict[str, object]:
        """Return JSON-compatible evidence without suggesting a proof."""

        return {
            "state": self.state,
            "verification_authority": "ADAPTIVE_DISCRETE_NUMERICAL_DIAGNOSTIC",
            "continuous_safety": self.continuous_safety,
            "branch_continuity": self.branch_continuity,
            "closure_tolerance": self.closure_tolerance,
            "chord_deviation_tolerance": self.chord_deviation_tolerance,
            "maximum_closure_residual": self.maximum_closure_residual,
            "maximum_interpolation_deviation": self.maximum_interpolation_deviation,
            "minimum_branch_sine": self.minimum_branch_sine,
            "evaluated_sample_count": self.evaluated_sample_count,
            "refined_interval_count": self.refined_interval_count,
            "unresolved_interval_count": self.unresolved_interval_count,
            "reason_codes": list(self.reason_codes),
            "poses": [
                {
                    "parameter": pose.parameter,
                    "input_joint": list(pose.input_joint),
                    "output_joint": list(pose.output_joint),
                    "closure_residual": pose.closure_residual,
                    "branch_sign": pose.branch_sign,
                    "branch_sine": pose.branch_sine,
                }
                for pose in self.poses
            ],
            # ``pose_trace`` is a descriptive alias for UI/serialization
            # clients; both keys carry the same ordered finite evidence.
            "pose_trace": [
                {
                    "parameter": pose.parameter,
                    "input_joint": list(pose.input_joint),
                    "output_joint": list(pose.output_joint),
                    "closure_residual": pose.closure_residual,
                    "branch_sign": pose.branch_sign,
                    "branch_sine": pose.branch_sine,
                }
                for pose in self.poses
            ],
            "intervals": [
                {
                    "start_parameter": item.start_parameter,
                    "end_parameter": item.end_parameter,
                    "midpoint_parameter": item.midpoint_parameter,
                    "input_chord_deviation": item.input_chord_deviation,
                    "output_chord_deviation": item.output_chord_deviation,
                    "maximum_chord_deviation": item.maximum_chord_deviation,
                    "maximum_closure_residual": item.maximum_closure_residual,
                    "minimum_branch_sine": item.minimum_branch_sine,
                    "depth": item.depth,
                    "status": item.status,
                    "reason_codes": list(item.reason_codes),
                }
                for item in self.intervals
            ],
        }


@dataclass(frozen=True, slots=True)
class ContinuousFourBarClosureEvidence:
    """Analytic closure evidence for one prescribed 4R input interval.

    The circle-centre distance is a continuous sinusoid in the input angle.
    Its extrema therefore occur at the interval ends or at an aligned/
    anti-aligned angle.  Checking the resulting distance interval against the
    triangle inequality proves closure availability for the whole input
    interval.  The branch-sine margin is checked at the interval distance
    endpoints, where the triangle angle can approach a toggle.
    """

    state: str
    closure_continuous: str
    input_angle_start_rad: float
    input_angle_end_rad: float
    centre_distance_min: float
    centre_distance_max: float
    feasible_distance_min: float
    feasible_distance_max: float
    minimum_branch_sine: float
    margin_to_triangle_boundary: float
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, object]:
        return {
            "state": self.state,
            "verification_authority": "ANALYTIC_4R_CIRCLE_CLOSURE_INTERVAL",
            "closure_continuous": self.closure_continuous,
            "input_angle_start_rad": self.input_angle_start_rad,
            "input_angle_end_rad": self.input_angle_end_rad,
            "centre_distance_min": self.centre_distance_min,
            "centre_distance_max": self.centre_distance_max,
            "feasible_distance_min": self.feasible_distance_min,
            "feasible_distance_max": self.feasible_distance_max,
            "minimum_branch_sine": self.minimum_branch_sine,
            "margin_to_triangle_boundary": self.margin_to_triangle_boundary,
            "reason_codes": list(self.reason_codes),
        }


def prove_fourbar_closure_interval(
    model: FourBarBranchModel,
    *,
    minimum_branch_sine: float = 1e-5,
    numerical_tolerance: float = 1e-10,
) -> ContinuousFourBarClosureEvidence:
    """Prove continuous circle closure on the selected input-angle interval.

    This is intentionally limited to kinematic closure and branch-singularity
    evidence.  It says nothing about link thickness, wing boundaries, or
    keep-out zones, which require the separate envelope/CCD stages.
    """

    invalid = (
        not _model_numbers_finite(model)
        or not isfinite(minimum_branch_sine)
        or minimum_branch_sine < 0.0
        or not isfinite(numerical_tolerance)
        or numerical_tolerance < 0.0
        or min(model.input_length, model.coupler_length, model.output_length) <= _EPSILON
    )
    if invalid:
        return _closure_evidence_invalid()

    a, d = model.fixed_input_joint, model.fixed_output_joint
    ground = hypot(d[0] - a[0], d[1] - a[1])
    if ground <= _EPSILON:
        return _closure_evidence_invalid(("FIXED_PIVOTS_COINCIDENT",))
    theta0 = model.input_initial_angle_rad
    theta1 = theta0 + model.input_sweep_rad
    radius = model.input_length
    phase = atan2(d[1] - a[1], d[0] - a[0])
    critical = [theta0, theta1]
    # d(theta) extrema occur when theta-phase is 0 or pi modulo 2*pi.
    lo, hi = (theta0, theta1) if theta0 <= theta1 else (theta1, theta0)
    for offset in (0.0, pi):
        first = ceil((lo - phase - offset) / (2.0 * pi))
        last = floor((hi - phase - offset) / (2.0 * pi))
        critical.extend(
            phase + offset + 2.0 * pi * index
            for index in range(first, last + 1)
        )
    distances = tuple(
        hypot(
            ground * cos(0.0) - radius * cos(theta - phase),
            ground * sin(0.0) - radius * sin(theta - phase),
        )
        for theta in critical
    )
    distance_min, distance_max = min(distances), max(distances)
    lower = abs(model.coupler_length - model.output_length)
    upper = model.coupler_length + model.output_length
    margin = min(distance_min - lower, upper - distance_max)
    if margin < -numerical_tolerance:
        return ContinuousFourBarClosureEvidence(
            "INFEASIBLE_CONTINUOUS_CLOSURE",
            "UNAVAILABLE",
            theta0,
            theta1,
            distance_min,
            distance_max,
            lower,
            upper,
            0.0,
            margin,
            ("TRIANGLE_INEQUALITY_VIOLATED_IN_INPUT_INTERVAL",),
        )

    # The included angle at the moving output joint is a function of the
    # centre distance.  Its sine is smallest at the feasible distance bounds.
    sample_distances = (max(distance_min, lower), min(distance_max, upper))
    branch_sines = tuple(_triangle_sine(value, model.coupler_length, model.output_length)
                         for value in sample_distances)
    sine = min(branch_sines)
    reasons: list[str] = []
    state = "CONTINUOUS_CLOSURE_PROVEN"
    continuity = "SINGLE_BRANCH_NON_SINGULAR" if sine >= minimum_branch_sine else "NEAR_TOGGLE"
    if sine < minimum_branch_sine:
        state = "CONTINUOUS_CLOSURE_NEAR_TOGGLE"
        reasons.append("BRANCH_SINE_BELOW_REQUESTED_MARGIN")
    reasons.append("ANALYTIC_DISTANCE_EXTREMA_CHECKED")
    return ContinuousFourBarClosureEvidence(
        state,
        continuity,
        theta0,
        theta1,
        distance_min,
        distance_max,
        lower,
        upper,
        sine,
        margin,
        tuple(reasons),
    )


def _triangle_sine(distance: float, first_radius: float, second_radius: float) -> float:
    if distance <= _EPSILON:
        return 0.0
    cosine = (first_radius * first_radius + second_radius * second_radius - distance * distance)
    cosine /= 2.0 * first_radius * second_radius
    return (max(0.0, 1.0 - min(1.0, max(-1.0, cosine)) ** 2)) ** 0.5


def _closure_evidence_invalid(
    reasons: tuple[str, ...] = ("CLOSURE_INTERVAL_INPUT_INVALID",),
) -> ContinuousFourBarClosureEvidence:
    return ContinuousFourBarClosureEvidence(
        "INVALID_CONTINUOUS_CLOSURE_REQUEST",
        "NOT_RUN",
        0.0,
        0.0,
        float("nan"),
        float("nan"),
        0.0,
        0.0,
        0.0,
        float("nan"),
        reasons,
    )


def diagnose_adaptive_fourbar_motion(
    model: FourBarBranchModel,
    *,
    closure_tolerance: float = 1e-8,
    chord_deviation_tolerance: float = 1e-3,
    minimum_branch_sine: float = 1e-5,
    maximum_depth: int = 10,
) -> AdaptiveFourBarDiagnostic:
    """Adaptively sample a prescribed 4R input motion on one assembly branch.

    A midpoint is evaluated before an interval is accepted.  Its two moving
    joints are compared with their endpoint chords; this is a refinement
    indicator, not a bound on all intermediate positions.  A failed closure,
    a branch-sign change, or a near-toggle is always reported as unresolved.
    Reaching ``maximum_depth`` with too much chord deviation is likewise
    inconclusive, never a successful continuous-motion conclusion.
    """

    invalid = _invalid_options(
        closure_tolerance,
        chord_deviation_tolerance,
        minimum_branch_sine,
        maximum_depth,
    )
    if invalid:
        return _invalid_diagnostic(invalid, closure_tolerance, chord_deviation_tolerance)

    initial = _solve_on_selected_branch(model, 0.0)
    terminal = _solve_on_selected_branch(model, 1.0)
    if initial is None or terminal is None:
        missing = []
        if initial is None:
            missing.append("INITIAL_CLOSURE_UNAVAILABLE")
        if terminal is None:
            missing.append("TERMINAL_CLOSURE_UNAVAILABLE")
        return _failed_endpoint_diagnostic(
            tuple(missing), closure_tolerance, chord_deviation_tolerance
        )

    cache: dict[float, FourBarBranchPose | None] = {0.0: initial, 1.0: terminal}
    intervals: list[AdaptiveIntervalDiagnostic] = []
    reasons: set[str] = {"FINITE_ADAPTIVE_SAMPLES_DO_NOT_PROVE_CONTINUOUS_MOTION"}
    refined = 0
    unresolved = 0

    def pose_at(parameter: float) -> FourBarBranchPose | None:
        if parameter not in cache:
            cache[parameter] = _solve_on_selected_branch(model, parameter)
        return cache[parameter]

    def inspect(start: FourBarBranchPose, end: FourBarBranchPose, depth: int) -> None:
        nonlocal refined, unresolved
        midpoint_parameter = (start.parameter + end.parameter) / 2.0
        midpoint = pose_at(midpoint_parameter)
        if midpoint is None:
            unresolved += 1
            reasons.add("MIDPOINT_CLOSURE_UNAVAILABLE")
            intervals.append(
                _unavailable_interval(
                    start, end, midpoint_parameter, depth, "MIDPOINT_CLOSURE_UNAVAILABLE"
                )
            )
            return

        input_deviation = _point_to_segment_distance(
            midpoint.input_joint, start.input_joint, end.input_joint
        )
        output_deviation = _point_to_segment_distance(
            midpoint.output_joint, start.output_joint, end.output_joint
        )
        maximum_deviation = max(input_deviation, output_deviation)
        maximum_residual = max(
            start.closure_residual, midpoint.closure_residual, end.closure_residual
        )
        branch_sine = min(start.branch_sine, midpoint.branch_sine, end.branch_sine)
        interval_reasons = _interval_reasons(
            start,
            midpoint,
            end,
            maximum_residual,
            closure_tolerance,
            branch_sine,
            minimum_branch_sine,
        )
        requires_refinement = maximum_deviation > chord_deviation_tolerance
        if interval_reasons:
            unresolved += 1
            reasons.update(interval_reasons)
            intervals.append(
                AdaptiveIntervalDiagnostic(
                    start.parameter,
                    end.parameter,
                    midpoint_parameter,
                    input_deviation,
                    output_deviation,
                    maximum_deviation,
                    maximum_residual,
                    branch_sine,
                    depth,
                    "UNRESOLVED",
                    interval_reasons,
                )
            )
            return
        if requires_refinement and depth < maximum_depth:
            refined += 1
            inspect(start, midpoint, depth + 1)
            inspect(midpoint, end, depth + 1)
            return
        if requires_refinement:
            unresolved += 1
            reasons.add("MAXIMUM_REFINEMENT_DEPTH_REACHED")
            intervals.append(
                AdaptiveIntervalDiagnostic(
                    start.parameter,
                    end.parameter,
                    midpoint_parameter,
                    input_deviation,
                    output_deviation,
                    maximum_deviation,
                    maximum_residual,
                    branch_sine,
                    depth,
                    "UNRESOLVED",
                    ("MAXIMUM_REFINEMENT_DEPTH_REACHED",),
                )
            )
            return
        intervals.append(
            AdaptiveIntervalDiagnostic(
                start.parameter,
                end.parameter,
                midpoint_parameter,
                input_deviation,
                output_deviation,
                maximum_deviation,
                maximum_residual,
                branch_sine,
                depth,
                "SAMPLED",
                (),
            )
        )

    inspect(initial, terminal, 0)
    # Keep the evidence deterministic and usable as a motion trace.  The
    # recursive scan visits intervals depth-first, so cache insertion order is
    # not the physical parameter order required by downstream consumers.
    all_poses = tuple(
        sorted((pose for pose in cache.values() if pose is not None), key=lambda pose: pose.parameter)
    )
    max_residual = max(pose.closure_residual for pose in all_poses)
    min_sine = min(pose.branch_sine for pose in all_poses)
    max_deviation = max((item.maximum_chord_deviation for item in intervals), default=0.0)
    if unresolved:
        state = "INCONCLUSIVE_ADAPTIVE_DIAGNOSTIC"
        continuity = "UNRESOLVED"
    else:
        state = "EXPLORATORY_ADAPTIVE_DISCRETE_SCREEN"
        continuity = "SAMPLED_SINGLE_BRANCH"
        reasons.add("SAMPLED_SINGLE_BRANCH_ONLY")
    return AdaptiveFourBarDiagnostic(
        state,
        "NOT_PROVEN",
        continuity,
        closure_tolerance,
        chord_deviation_tolerance,
        max_residual,
        max_deviation,
        min_sine,
        len(all_poses),
        refined,
        unresolved,
        tuple(intervals),
        tuple(sorted(reasons)),
        all_poses,
    )


def continue_fourbar_branch(
    model: FourBarBranchModel,
    *,
    closure_tolerance: float = 1e-8,
    chord_deviation_tolerance: float = 1e-3,
    minimum_branch_sine: float = 1e-5,
    maximum_depth: int = 10,
) -> AdaptiveFourBarDiagnostic:
    """Continue one assembled 4R branch over the requested input sweep.

    The returned ``poses`` are the complete finite adaptive sample trace in
    increasing parameter order.  Closure failure, assembly-sign changes,
    near-toggle configurations and refinement exhaustion remain explicit in
    the diagnostic.  This API is numerical continuation evidence only and
    intentionally never upgrades ``continuous_safety`` or verification state.
    """

    return diagnose_adaptive_fourbar_motion(
        model,
        closure_tolerance=closure_tolerance,
        chord_deviation_tolerance=chord_deviation_tolerance,
        minimum_branch_sine=minimum_branch_sine,
        maximum_depth=maximum_depth,
    )


# Descriptive alias for callers that use "track" terminology.
track_fourbar_branch = continue_fourbar_branch


def _solve_on_selected_branch(
    model: FourBarBranchModel, parameter: float
) -> FourBarBranchPose | None:
    """Solve the branch selected by the initial C point without root hopping."""

    if not _model_numbers_finite(model) or not 0.0 <= parameter <= 1.0:
        return None
    if min(model.input_length, model.coupler_length, model.output_length) <= _EPSILON:
        return None
    angle = model.input_initial_angle_rad + model.input_sweep_rad * parameter
    a, d = model.fixed_input_joint, model.fixed_output_joint
    b = (a[0] + model.input_length * cos(angle), a[1] + model.input_length * sin(angle))
    candidates = _circle_intersections(b, model.coupler_length, d, model.output_length)
    if candidates is None:
        return None
    initial_sign = _signed_branch(
        model.fixed_output_joint,
        b if parameter == 0.0 else _initial_input(model),
        model.initial_output_joint,
    )
    # A zero initial sign cannot unambiguously name one assembly branch.
    if initial_sign == 0:
        return None
    selected = [output for output in candidates if _signed_branch(d, b, output) == initial_sign]
    if len(selected) != 1:
        return None
    c = selected[0]
    residual = max(
        abs(hypot(b[0] - c[0], b[1] - c[1]) - model.coupler_length),
        abs(hypot(d[0] - c[0], d[1] - c[1]) - model.output_length),
        abs(hypot(a[0] - b[0], a[1] - b[1]) - model.input_length),
    )
    branch_cross = _cross(b, d, c)
    branch_sine = abs(branch_cross) / (model.coupler_length * model.output_length)
    return FourBarBranchPose(parameter, b, c, residual, initial_sign, branch_sine)


def _initial_input(model: FourBarBranchModel) -> Point:
    a = model.fixed_input_joint
    return (
        a[0] + model.input_length * cos(model.input_initial_angle_rad),
        a[1] + model.input_length * sin(model.input_initial_angle_rad),
    )


def _circle_intersections(
    first: Point, first_radius: float, second: Point, second_radius: float
) -> tuple[Point, Point] | None:
    dx, dy = second[0] - first[0], second[1] - first[1]
    separation = hypot(dx, dy)
    if (
        separation <= _EPSILON
        or separation > first_radius + second_radius + _EPSILON
        or separation < abs(first_radius - second_radius) - _EPSILON
    ):
        return None
    along = (first_radius**2 - second_radius**2 + separation**2) / (2.0 * separation)
    height_squared = first_radius**2 - along**2
    if height_squared <= _EPSILON:
        return None
    height = height_squared**0.5
    midpoint = (first[0] + along * dx / separation, first[1] + along * dy / separation)
    return (
        (midpoint[0] - height * dy / separation, midpoint[1] + height * dx / separation),
        (midpoint[0] + height * dy / separation, midpoint[1] - height * dx / separation),
    )


def _interval_reasons(
    start: FourBarBranchPose,
    midpoint: FourBarBranchPose,
    end: FourBarBranchPose,
    maximum_residual: float,
    closure_tolerance: float,
    branch_sine: float,
    minimum_branch_sine: float,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if maximum_residual > closure_tolerance:
        reasons.append("CLOSURE_RESIDUAL_EXCEEDS_TOLERANCE")
    if len({start.branch_sign, midpoint.branch_sign, end.branch_sign}) != 1:
        reasons.append("ASSEMBLY_BRANCH_SIGN_CHANGE")
    if branch_sine < minimum_branch_sine:
        reasons.append("NEAR_TOGGLE_OR_BRANCH_AMBIGUITY")
    return tuple(reasons)


def _unavailable_interval(
    start: FourBarBranchPose, end: FourBarBranchPose, midpoint: float, depth: int, code: str
) -> AdaptiveIntervalDiagnostic:
    return AdaptiveIntervalDiagnostic(
        start.parameter,
        end.parameter,
        midpoint,
        float("inf"),
        float("inf"),
        float("inf"),
        max(start.closure_residual, end.closure_residual),
        min(start.branch_sine, end.branch_sine),
        depth,
        "UNRESOLVED",
        (code,),
    )


def _invalid_options(
    closure_tolerance: float,
    chord_tolerance: float,
    minimum_branch_sine: float,
    maximum_depth: int,
) -> tuple[str, ...]:
    invalid: list[str] = []
    for value, code in (
        (closure_tolerance, "CLOSURE_TOLERANCE_INVALID"),
        (chord_tolerance, "CHORD_DEVIATION_TOLERANCE_INVALID"),
        (minimum_branch_sine, "MINIMUM_BRANCH_SINE_INVALID"),
    ):
        if not isfinite(value) or value < 0.0:
            invalid.append(code)
    if not isinstance(maximum_depth, int) or maximum_depth < 0:
        invalid.append("MAXIMUM_DEPTH_INVALID")
    return tuple(invalid)


def _invalid_diagnostic(
    codes: tuple[str, ...], closure_tolerance: float, chord_tolerance: float
) -> AdaptiveFourBarDiagnostic:
    return AdaptiveFourBarDiagnostic(
        "INVALID_ADAPTIVE_DIAGNOSTIC_REQUEST",
        "NOT_RUN",
        "NOT_RUN",
        closure_tolerance,
        chord_tolerance,
        float("inf"),
        float("inf"),
        0.0,
        0,
        0,
        0,
        (),
        codes,
    )


def _failed_endpoint_diagnostic(
    codes: tuple[str, ...], closure_tolerance: float, chord_tolerance: float
) -> AdaptiveFourBarDiagnostic:
    return AdaptiveFourBarDiagnostic(
        "INCONCLUSIVE_ADAPTIVE_DIAGNOSTIC",
        "NOT_PROVEN",
        "UNRESOLVED",
        closure_tolerance,
        chord_tolerance,
        float("inf"),
        float("inf"),
        0.0,
        0,
        0,
        1,
        (),
        tuple(sorted((*codes, "FINITE_ADAPTIVE_SAMPLES_DO_NOT_PROVE_CONTINUOUS_MOTION"))),
    )


def _model_numbers_finite(model: FourBarBranchModel) -> bool:
    values = (
        *model.fixed_input_joint,
        *model.fixed_output_joint,
        model.input_length,
        model.coupler_length,
        model.output_length,
        model.input_initial_angle_rad,
        model.input_sweep_rad,
        *model.initial_output_joint,
    )
    return all(isfinite(value) for value in values)


def _signed_branch(fixed_output: Point, input_joint: Point, output_joint: Point) -> int:
    cross = _cross(input_joint, fixed_output, output_joint)
    return 1 if cross > _EPSILON else -1 if cross < -_EPSILON else 0


def _cross(origin: Point, first: Point, second: Point) -> float:
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (
        second[0] - origin[0]
    )


def _point_to_segment_distance(point: Point, start: Point, end: Point) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= _EPSILON:
        return hypot(point[0] - start[0], point[1] - start[1])
    fraction = max(
        0.0,
        min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared),
    )
    return hypot(point[0] - (start[0] + fraction * dx), point[1] - (start[1] + fraction * dy))
