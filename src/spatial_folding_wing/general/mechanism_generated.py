"""Finite closed-chain inverse synthesis with mechanism-generated translation.

Only the requested moving-wing orientation is constrained.  Its world
translation and every intermediate-body pose are unknowns in the revolute
closure equations; no pivot or translation trajectory is supplied.  The
result is deliberately exploratory because finite nonlinear solves do not
prove branch continuity, drive realizability, collision safety, or
feasibility.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import cos, isfinite, pi, sin
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .entity_audit import InitialEntityAudit, audit_initial_entity_installation
from .highr_dimensional import BodyPose, DimensionalJoint, HighRDimensionalSeed

# Search remains independently capped at a small grid; dense certificate-box
# proposal may need substantially finer traces before interval verification.
_MAXIMUM_SAMPLES = 4097


@dataclass(frozen=True, slots=True)
class MechanismGeneratedSample:
    motion_parameter: float
    moving_pose: BodyPose
    maximum_joint_residual: float
    root_mean_square_residual: float
    solver_success: bool
    function_evaluations: int
    intermediate_poses: tuple[tuple[str, BodyPose], ...]

    def payload(self) -> dict[str, Any]:
        return {
            "motion_parameter": self.motion_parameter,
            "orientation_constraint_deg": self.moving_pose.angle_rad * 180.0 / pi,
            "moving_pose": _pose_payload(self.moving_pose),
            "maximum_joint_residual": self.maximum_joint_residual,
            "root_mean_square_residual": self.root_mean_square_residual,
            "solver_success": self.solver_success,
            "function_evaluations": self.function_evaluations,
            "intermediate_poses": [
                {"body_id": body_id, **_pose_payload(pose)}
                for body_id, pose in self.intermediate_poses
            ],
        }


@dataclass(frozen=True, slots=True)
class MechanismGeneratedClosureRun:
    seed: HighRDimensionalSeed
    samples: tuple[MechanismGeneratedSample, ...]
    closure_tolerance: float
    drive_joint_ids: tuple[str, ...]
    joint_role_assignment: tuple[tuple[str, str], ...]
    initial_entity_audit: InitialEntityAudit
    numerical_continuation: Mapping[str, Any] | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "state": "EXPLORATORY_MECHANISM_GENERATED_TRANSLATION",
            "is_feasible": False,
            "verification_authority": "FINITE_NUMERICAL_CLOSURE_ONLY",
            "translation_semantics": "SOLVED_FROM_CLOSED_CHAIN_EQUATIONS",
            "orientation_semantics": "TARGET_ORIENTATION_CONSTRAINT_ONLY",
            "prescribed_fixed_pivot": False,
            "prescribed_translation": False,
            "closure_tolerance": self.closure_tolerance,
            "all_samples_numerically_closed": all(
                sample.solver_success
                and sample.maximum_joint_residual <= self.closure_tolerance
                for sample in self.samples
            ),
            "drive_joint_ids": list(self.drive_joint_ids),
            "joint_role_assignment": dict(self.joint_role_assignment),
            "samples": [sample.payload() for sample in self.samples],
            "initial_entity_installation": self.initial_entity_audit.payload(),
            "continuous_motion": "NOT_PROVEN",
            "safety": "NOT_EVALUATED",
            **({"numerical_continuation": dict(self.numerical_continuation)}
               if self.numerical_continuation is not None else {}),
            "reason_codes": [
                "FINITE_ORIENTATION_CONSTRAINED_CLOSURE_ONLY",
                "TRANSLATION_SOLVED_NOT_PRESCRIBED",
                "NO_FIXED_PIVOT_PRESCRIBED",
                "NO_ASSEMBLY_BRANCH_PROOF",
                "NO_DRIVE_REALIZABILITY_PROOF",
                "CONTINUOUS_SAFETY_NOT_VERIFIED",
            ],
        }


@dataclass(frozen=True, slots=True)
class MechanismGeneratedSampleDiagnostic:
    """Finite local conditioning evidence at one solved orientation sample."""

    sample_index: int
    motion_parameter: float
    minimum_jacobian_singular_value: float
    numerically_closed: bool


@dataclass(frozen=True, slots=True)
class MechanismGeneratedMotionDiagnostic:
    """Deterministic refinement advice, never a continuous branch or safety proof."""

    state: str
    proof_status: str
    branch_continuity: str
    sample_diagnostics: tuple[MechanismGeneratedSampleDiagnostic, ...]
    refinement_intervals: tuple[int, ...]
    recommended_motion_parameters: tuple[float, ...]
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "proof_status": self.proof_status,
            "branch_continuity": self.branch_continuity,
            "sample_diagnostics": [
                {
                    "sample_index": item.sample_index,
                    "motion_parameter": item.motion_parameter,
                    "minimum_jacobian_singular_value": (
                        item.minimum_jacobian_singular_value
                    ),
                    "numerically_closed": item.numerically_closed,
                }
                for item in self.sample_diagnostics
            ],
            "refinement_intervals": list(self.refinement_intervals),
            "recommended_motion_parameters": list(self.recommended_motion_parameters),
            "reason_codes": list(self.reason_codes),
        }


def solve_mechanism_generated_translation(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    sample_count: int = 5,
    motion_parameters: Sequence[float] | None = None,
    closure_tolerance: float = 1e-6,
    maximum_function_evaluations: int = 500,
    drive_joint_ids: Sequence[str] = (),
    task: Mapping[str, Any] | None = None,
    semantic_anchor_assignment: (
        Mapping[str, str] | Sequence[tuple[str, str]] | None
    ) = None,
    continuation: Mapping[str, Any] | None = None,
) -> MechanismGeneratedClosureRun:
    """Solve finite 4R--16R closure frames without prescribing translation.

    The moving wing's ``x`` and ``y`` coordinates remain optimization
    variables at every frame.  The target angle is an output requirement, not
    a rigid transform path or a drive command.
    """

    joint_count = len(seed.joints)
    if not 4 <= joint_count <= 16 or joint_count != len(seed.joint_pairs):
        raise ValueError("mechanism-generated closure supports consistent 4R through 16R seeds")
    if task is not None and task.get('schema_version') == '0.2':
        bounds = task['mechanism_scope']['link_count']
        count = len(seed.body_ids) - 2
        if not bounds['minimum'] <= count <= bounds['maximum']:
            raise ValueError('seed intermediate-link count is outside the requested scope')
        requested = task['fold_requirement']['target_angle_deg']
        expected = seed.initial_moving_pose.angle_rad * 180. / pi + requested
        if not isfinite(requested) or not 0 <= requested <= 180 or not isfinite(target_rotation_deg) or abs(target_rotation_deg - expected) > 1e-10:
            raise ValueError('solver target must match the requested [0,180] fold angle')
    parameters = _motion_parameter_grid(sample_count, motion_parameters)
    if (not isfinite(closure_tolerance) or closure_tolerance <= 0.0
            or type(maximum_function_evaluations) is not int or maximum_function_evaluations <= 0):
        raise ValueError("closure tolerance and maximum function evaluations must be positive")
    joint_ids = {joint.joint_id for joint in seed.joints}
    active_drives = tuple(str(value) for value in drive_joint_ids)
    if len(set(active_drives)) != len(active_drives) or any(
        joint_id not in joint_ids for joint_id in active_drives
    ):
        raise ValueError("drive_joint_ids must be unique joints in the seed")
    normalized_assignment = _normalize_semantic_anchor_assignment(
        seed,
        task,
        semantic_anchor_assignment,
    )

    intermediate = tuple(body for body in seed.body_ids if body not in {"G", "W"})
    previous = np.zeros(2 + 3 * len(intermediate), dtype=float)
    previous[:2] = (seed.initial_moving_pose.x, seed.initial_moving_pose.y)
    initial_angle = seed.initial_moving_pose.angle_rad
    target_angle = float(target_rotation_deg) * pi / 180.0
    if not isfinite(target_angle):
        raise ValueError("target rotation must be finite")
    samples: list[MechanismGeneratedSample] = []
    continuation_audit = None
    configured = continuation is not None or (task is not None and "numerical_continuation" in task)
    if configured:
        config = continuation if continuation is not None else task["numerical_continuation"]
        samples, continuation_audit = _canonical_continuation_samples(
            seed, intermediate, parameters, previous, initial_angle, target_angle,
            closure_tolerance, maximum_function_evaluations, config)
    for parameter in (() if configured else parameters):
        moving_angle = initial_angle + parameter * (target_angle - initial_angle)

        def residual(
            values: np.ndarray, constrained_angle: float = moving_angle
        ) -> np.ndarray:
            return _closure_residual_vector(
                seed.joints,
                _poses_for_values(intermediate, values, constrained_angle),
            )

        solution = least_squares(
            residual,
            previous,
            method="trf",
            max_nfev=maximum_function_evaluations,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        previous = solution.x
        values = residual(solution.x)
        pair_residuals = np.linalg.norm(values.reshape(-1, 2), axis=1)
        poses = _poses_for_values(intermediate, solution.x, moving_angle)
        samples.append(
            MechanismGeneratedSample(
                parameter,
                poses["W"],
                float(np.max(pair_residuals, initial=0.0)),
                float(np.sqrt(np.mean(values * values))) if len(values) else 0.0,
                bool(solution.success),
                int(solution.nfev),
                tuple((body_id, poses[body_id]) for body_id in intermediate),
            )
        )

    role_assignment = _joint_role_assignment(
        seed,
        task,
        semantic_anchor_assignment=normalized_assignment,
    )
    audit = (
        audit_initial_entity_installation(
            task,
            _initial_audit_candidate(
                seed,
                active_drives,
                task,
                semantic_anchor_assignment=normalized_assignment,
            ),
        )
        if task is not None
        else InitialEntityAudit("UNKNOWN", ("TASK_NOT_SUPPLIED_FOR_INITIAL_ENTITY_AUDIT",), ())
    )
    return MechanismGeneratedClosureRun(
        seed,
        tuple(samples),
        closure_tolerance,
        active_drives,
        role_assignment,
        audit,
        continuation_audit,
    )


def _canonical_continuation_samples(seed, intermediate, parameters, initial_values,
                                    initial_angle, target_angle, tolerance, max_nfev, config):
    """Output-independent anchors with bounded local correction and bisection.

    This controls a numerical path only. Small steps and small residuals do
    not prove root uniqueness or exclude a singularity between anchors.
    """
    fields = {"method", "anchor_intervals", "maximum_subdivisions", "maximum_total_solves", "maximum_scaled_step"}
    if not isinstance(config, Mapping) or set(config) != fields or config.get("method") != "CANONICAL_ANCHOR_CONTINUATION_V1":
        raise ValueError("continuation policy invalid")
    for name, low, high in (("anchor_intervals", 1, 4096), ("maximum_subdivisions", 0, 12),
                            ("maximum_total_solves", 1, 65536)):
        if type(config[name]) is not int or not low <= config[name] <= high:
            raise ValueError(f"continuation {name} invalid")
    limit = config["maximum_scaled_step"]
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not isfinite(limit) or not 0. < limit <= 1.:
        raise ValueError("continuation maximum_scaled_step invalid")
    points = np.asarray([joint.initial_position for joint in seed.joints], dtype=float)
    scale = max(float(np.max(np.ptp(points, axis=0))), 1e-12)
    if not np.all(np.isfinite(initial_values)) or not isfinite(scale):
        raise ValueError("continuation initial state invalid")
    weights = np.full(len(initial_values), scale)
    weights[4::3] = 1.  # radians for each intermediate body; translations use length scale
    initial_residual = _closure_residual_vector(seed.joints,
        _poses_for_values(intermediate, initial_values, initial_angle))
    if (not np.all(np.isfinite(initial_residual))
            or np.max(np.linalg.norm(initial_residual.reshape(-1, 2), axis=1)) > tolerance):
        raise ValueError("continuation declared initial state is not closed")
    counts = {"anchor_solve_calls": 0, "output_query_solve_calls": 0,
              "scipy_reported_nfev": 0, "residual_function_calls": 1, "rejected_attempts": 0}

    def correct(q0, values0, q1, depth, category):
        if counts["anchor_solve_calls"] + counts["output_query_solve_calls"] >= config["maximum_total_solves"]:
            raise ValueError("continuation solve budget exhausted; trace unavailable")
        angle = initial_angle + q1 * (target_angle - initial_angle)

        def residual(values):
            counts["residual_function_calls"] += 1
            return _closure_residual_vector(seed.joints, _poses_for_values(intermediate, values, angle))

        counts[category] += 1
        solution = least_squares(residual, values0.copy(), method="trf", max_nfev=max_nfev,
                                 ftol=1e-12, xtol=1e-12, gtol=1e-12)
        counts["scipy_reported_nfev"] += int(solution.nfev)
        values = residual(solution.x)
        residuals = np.linalg.norm(values.reshape(-1, 2), axis=1)
        maximum = float(np.max(residuals, initial=0.))
        step = float(np.max(np.abs((solution.x - values0) / weights)))
        accepted = bool(solution.success and np.all(np.isfinite(solution.x))
                        and isfinite(maximum) and maximum <= tolerance and step <= limit)
        if not accepted:
            counts["rejected_attempts"] += 1
            if depth >= config["maximum_subdivisions"] or q1 <= q0:
                raise ValueError("continuation correction unresolved; trace unavailable")
            middle = (q0 + q1) / 2.
            # Never use the rejected state as a continuation seed.
            mid_values, _ = correct(q0, values0, middle, depth + 1, category)
            return correct(middle, mid_values, q1, depth + 1, category)
        poses = _poses_for_values(intermediate, solution.x, angle)
        sample = MechanismGeneratedSample(q1, poses["W"], maximum,
            float(np.sqrt(np.mean(values * values))), True, int(solution.nfev),
            tuple((body_id, poses[body_id]) for body_id in intermediate))
        return solution.x.copy(), sample

    intervals = config["anchor_intervals"]
    anchor_values, anchors = {}, {}
    previous, q0 = initial_values.copy(), 0.
    for index in range(intervals + 1):
        q = index / intervals
        previous, sample = correct(q0, previous, q, 0, "anchor_solve_calls")
        anchor_values[q], anchors[q] = previous.copy(), sample
        q0 = q
    anchor_hash = sha256(json.dumps([s.payload() for s in anchors.values()],
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    samples, query_anchors = [], []
    anchor_parameters = tuple(anchors)
    for q in parameters:
        if q in anchors:
            samples.append(anchors[q])
        else:
            left = anchor_parameters[bisect_right(anchor_parameters, q) - 1]
            query_anchors.append({"parameter": q, "left_anchor": left})
            _, sample = correct(left, anchor_values[left], q, 0, "output_query_solve_calls")
            samples.append(sample)
    return samples, {"policy": dict(config), **counts, "anchor_trace_sha256": anchor_hash,
        "anchor_count": len(anchors), "collision_query_count": len(parameters),
        "translation_scale": scale, "status": "NUMERICAL_PATH_ONLY",
        "query_anchors": query_anchors,
        "output_queries_do_not_update_anchors": True,
        "continuous_branch_identity": "NOT_PROVEN", "continuous_safety": "NOT_PROVEN"}


def diagnose_mechanism_generated_motion(
    run: MechanismGeneratedClosureRun,
    *,
    jacobian_singular_value_threshold: float = 1e-6,
    collision_minimum_gaps: Sequence[float] | None = None,
    required_clearance: float = 0.0,
    collision_refinement_margin: float = 0.0,
    maximum_additional_samples: int = 8,
) -> MechanismGeneratedMotionDiagnostic:
    """Diagnose finite closure conditioning and propose a reproducible refined grid.

    The numerical Jacobian is local to each supplied frame.  Neither a large
    sampled singular value nor added midpoints proves one continuous assembly
    branch or collision freedom between frames.
    """

    if (
        not isfinite(jacobian_singular_value_threshold)
        or jacobian_singular_value_threshold <= 0.0
        or not isfinite(required_clearance)
        or required_clearance < 0.0
        or not isfinite(collision_refinement_margin)
        or collision_refinement_margin < 0.0
        or maximum_additional_samples < 0
    ):
        raise ValueError("diagnostic thresholds and sample budget must be finite and valid")
    samples = run.samples
    if len(samples) < 2:
        raise ValueError("diagnostic requires at least two finite samples")
    parameters = tuple(float(sample.motion_parameter) for sample in samples)
    if any(not isfinite(value) for value in parameters) or any(
        end <= start for start, end in zip(parameters[:-1], parameters[1:], strict=True)
    ):
        raise ValueError("sample motion parameters must be finite and strictly increasing")

    diagnostics: list[MechanismGeneratedSampleDiagnostic] = []
    refinement: set[int] = set()
    reasons: list[str] = [
        "FINITE_JACOBIAN_SAMPLES_ONLY",
        "ASSEMBLY_BRANCH_CONTINUITY_NOT_PROVEN",
        "CONTINUOUS_SAFETY_NOT_PROVEN",
    ]
    intermediate = tuple(body for body in run.seed.body_ids if body not in {"G", "W"})
    for index, sample in enumerate(samples):
        values = _values_from_sample(intermediate, sample)
        jacobian = _finite_difference_closure_jacobian(
            run.seed.joints,
            intermediate,
            values,
            sample.moving_pose.angle_rad,
        )
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        minimum = float(np.min(singular_values, initial=float("inf")))
        if not isfinite(minimum):
            minimum = 0.0
        closed = (
            sample.solver_success
            and sample.maximum_joint_residual <= run.closure_tolerance
        )
        diagnostics.append(
            MechanismGeneratedSampleDiagnostic(index, parameters[index], minimum, closed)
        )
        if not closed:
            reasons.append("FINITE_CLOSURE_SAMPLE_UNRESOLVED")
            _mark_adjacent_intervals(refinement, index, len(samples))
        if minimum <= jacobian_singular_value_threshold:
            reasons.append("JACOBIAN_NEAR_SINGULAR_AT_FINITE_SAMPLE")
            _mark_adjacent_intervals(refinement, index, len(samples))

    if collision_minimum_gaps is None:
        reasons.append("COLLISION_EVIDENCE_MISSING")
        refinement.update(range(len(samples) - 1))
    else:
        try:
            gaps = tuple(float(value) for value in collision_minimum_gaps)
        except (TypeError, ValueError):
            gaps = ()
        if len(gaps) != len(samples) or any(not isfinite(value) or value < 0.0 for value in gaps):
            reasons.append("COLLISION_EVIDENCE_INVALID")
            refinement.update(range(len(samples) - 1))
        else:
            threshold = required_clearance + collision_refinement_margin
            for index, gap in enumerate(gaps):
                if gap <= threshold:
                    reasons.append("COLLISION_MARGIN_NEAR_THRESHOLD")
                    _mark_adjacent_intervals(refinement, index, len(samples))

    available_slots = max(0, _MAXIMUM_SAMPLES - len(samples))
    selected = tuple(sorted(refinement))[
        : min(maximum_additional_samples, available_slots)
    ]
    if len(selected) < len(refinement):
        reasons.append("REFINEMENT_GRID_CAPACITY_REACHED")
    recommended = set(parameters)
    recommended.update(
        (parameters[index] + parameters[index + 1]) / 2.0 for index in selected
    )
    branch = (
        "FINITE_SAMPLES_CONDITIONED_CONTINUITY_NOT_PROVEN"
        if not refinement
        else "UNRESOLVED"
    )
    return MechanismGeneratedMotionDiagnostic(
        "FINITE_BRANCH_AND_COLLISION_REFINEMENT_DIAGNOSTIC",
        "NOT_PROVEN",
        branch,
        tuple(diagnostics),
        tuple(sorted(refinement)),
        tuple(sorted(recommended)),
        tuple(dict.fromkeys(reasons)),
    )


def _motion_parameter_grid(
    sample_count: int, supplied: Sequence[float] | None
) -> tuple[float, ...]:
    if supplied is None:
        if not 2 <= sample_count <= _MAXIMUM_SAMPLES:
            raise ValueError(f"sample_count must be between 2 and {_MAXIMUM_SAMPLES}")
        return tuple(index / (sample_count - 1) for index in range(sample_count))
    try:
        parameters = tuple(float(value) for value in supplied)
    except (TypeError, ValueError) as error:
        raise ValueError("motion_parameters must be finite values") from error
    if not 2 <= len(parameters) <= _MAXIMUM_SAMPLES:
        raise ValueError(f"motion_parameters must contain 2 through {_MAXIMUM_SAMPLES} values")
    if (
        any(not isfinite(value) for value in parameters)
        or parameters[0] != 0.0
        or parameters[-1] != 1.0
        or any(end <= start for start, end in zip(parameters[:-1], parameters[1:], strict=True))
    ):
        raise ValueError("motion_parameters must be strictly increasing from 0 to 1")
    return parameters


def _values_from_sample(
    intermediate: Sequence[str], sample: MechanismGeneratedSample
) -> np.ndarray:
    poses = dict(sample.intermediate_poses)
    values = [sample.moving_pose.x, sample.moving_pose.y]
    for body_id in intermediate:
        pose = poses[body_id]
        values.extend((pose.x, pose.y, pose.angle_rad))
    return np.asarray(values, dtype=float)


def _finite_difference_closure_jacobian(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    values: np.ndarray,
    moving_angle: float,
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for index, value in enumerate(values):
        step = 1e-7 * max(1.0, abs(float(value)))
        positive = values.copy()
        negative = values.copy()
        positive[index] += step
        negative[index] -= step
        columns.append(
            (
                _closure_residual_vector(
                    joints, _poses_for_values(intermediate, positive, moving_angle)
                )
                - _closure_residual_vector(
                    joints, _poses_for_values(intermediate, negative, moving_angle)
                )
            )
            / (2.0 * step)
        )
    return np.column_stack(columns)


def _mark_adjacent_intervals(target: set[int], sample_index: int, count: int) -> None:
    if sample_index > 0:
        target.add(sample_index - 1)
    if sample_index + 1 < count:
        target.add(sample_index)


def _poses_for_values(
    intermediate: Sequence[str], values: np.ndarray, moving_angle: float
) -> dict[str, BodyPose]:
    poses = {
        "G": BodyPose(0.0, 0.0, 0.0),
        "W": BodyPose(float(values[0]), float(values[1]), moving_angle),
    }
    for index, body_id in enumerate(intermediate):
        offset = 2 + 3 * index
        poses[body_id] = BodyPose(
            float(values[offset]), float(values[offset + 1]), float(values[offset + 2])
        )
    return poses


def _closure_residual_vector(
    joints: Sequence[DimensionalJoint], poses: Mapping[str, BodyPose]
) -> np.ndarray:
    residuals: list[float] = []
    for joint in joints:
        first = _apply_pose(poses[joint.body_i], joint.local_anchor_i)
        second = _apply_pose(poses[joint.body_j], joint.local_anchor_j)
        residuals.extend((first[0] - second[0], first[1] - second[1]))
    return np.asarray(residuals, dtype=float)


def _initial_audit_candidate(
    seed: HighRDimensionalSeed,
    drive_joint_ids: Sequence[str],
    role_assignment_or_task: Mapping[str, Any] | Sequence[tuple[str, str]],
    task: Mapping[str, Any] | None = None,
    *,
    semantic_anchor_assignment: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    # ``role_assignment`` was an earlier positional argument.  Accept it for
    # callers/tests while intentionally ignoring it: declaration order is not
    # semantic binding evidence.
    if task is None:
        if not isinstance(role_assignment_or_task, Mapping):
            raise TypeError("task is required when role assignment is supplied")
        task = role_assignment_or_task
    active = set(drive_joint_ids)
    radius = float(task.get("link_envelope", {}).get("default_radius", 0.0))
    joints = [
        {
            "joint_id": joint.joint_id,
            "initial_position": list(joint.initial_position),
            "actuated": joint.joint_id in active,
        }
        for joint in seed.joints
    ]
    links: list[dict[str, Any]] = []
    for body_id in seed.body_ids:
        if body_id in {"G", "W"}:
            continue
        attached = [joint for joint in seed.joints if body_id in (joint.body_i, joint.body_j)]
        points = [joint.initial_position for joint in attached]
        if len(points) < 2:
            continue
        centerline_points = _branched_star_points(points) if len(points) > 2 else points
        links.append(
            {
                "link_id": body_id,
                "joint_ids": [joint.joint_id for joint in attached],
                "effective_radius": radius,
                "centerline": {
                    "type": "STRAIGHT" if len(points) == 2 else "POLYLINE",
                    "control_points": [list(point) for point in centerline_points],
                },
            }
        )
    anchor_bindings = (
        _unresolved_anchor_bindings(task)
        if semantic_anchor_assignment is None
        else [
            {
                "semantic_joint_id": semantic_id,
                "topology_joint_id": joint_id,
                "status": "BOUND",
                "source": "EXPLICIT_SOLVER_SEMANTIC_ANCHOR_ASSIGNMENT",
            }
            for semantic_id, joint_id in semantic_anchor_assignment
        ]
    )
    return {
        "joints": joints,
        "links": links,
        "drives": [
            {"joint_id": joint_id} for joint_id in drive_joint_ids
        ],
        "anchor_bindings": anchor_bindings,
    }


def _branched_star_points(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    hub = (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )
    return [points[0], *(point for anchor in points[1:] for point in (hub, anchor))]


def _unresolved_anchor_bindings(task: Mapping[str, Any]) -> list[dict[str, str]]:
    """Never infer semantic names from topology or insertion order.

    A formal binding requires an explicit ``semantic_anchor_binding`` witness;
    the closure solver has only physical topology joint identifiers, so it
    exports every declared semantic anchor as unresolved.
    """

    bindings: list[dict[str, str]] = []
    for rule in task.get("anchor_role_constraints", ()):
        if not isinstance(rule, Mapping):
            continue
        for semantic_id in rule.get("joint_ids", ()):
            bindings.append(
                {
                    "semantic_joint_id": str(semantic_id),
                    "topology_joint_id": "",
                    "status": "UNRESOLVED",
                    "source": "NO_EXPLICIT_SEMANTIC_ANCHOR_BINDING",
                }
            )
    return bindings


def _joint_role_assignment(
    seed: HighRDimensionalSeed,
    task: Mapping[str, Any] | None = None,
    *,
    semantic_anchor_assignment: Sequence[tuple[str, str]] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Expose declared semantic names without inventing physical bindings."""

    if semantic_anchor_assignment is not None:
        return tuple(semantic_anchor_assignment)
    if task is None:
        return ()
    result: list[tuple[str, str]] = []
    for rule in task.get("anchor_role_constraints", ()):
        if not isinstance(rule, Mapping):
            continue
        for semantic_id in rule.get("joint_ids", ()):
            result.append((str(semantic_id), ""))
    return tuple(result)


def _normalize_semantic_anchor_assignment(
    seed: HighRDimensionalSeed,
    task: Mapping[str, Any] | None,
    assignment: Mapping[str, str] | Sequence[tuple[str, str]] | None,
) -> tuple[tuple[str, str], ...] | None:
    """Validate an explicit, total one-to-one semantic binding contract."""

    if assignment is None:
        return None
    if task is None:
        raise ValueError("task is required for an explicit semantic anchor assignment")
    if isinstance(assignment, Mapping):
        raw_items: Sequence[object] = tuple(assignment.items())
    elif isinstance(assignment, Sequence) and not isinstance(assignment, (str, bytes)):
        raw_items = tuple(assignment)
    else:
        raise ValueError("semantic_anchor_assignment must be a mapping or pair sequence")

    normalized: list[tuple[str, str]] = []
    for item in raw_items:
        if (
            not isinstance(item, Sequence)
            or isinstance(item, (str, bytes))
            or len(item) != 2
        ):
            raise ValueError("semantic anchor assignments must contain string pairs")
        semantic_id, joint_id = item
        if (
            not isinstance(semantic_id, str)
            or not semantic_id
            or not isinstance(joint_id, str)
            or not joint_id
        ):
            raise ValueError("semantic anchor assignments must contain non-empty strings")
        normalized.append((semantic_id, joint_id))

    required_semantics: list[str] = []
    for rule in task.get("anchor_role_constraints", ()):
        if not isinstance(rule, Mapping):
            raise ValueError("anchor_role_constraints must contain mappings")
        joint_ids = rule.get("joint_ids")
        if not isinstance(joint_ids, Sequence) or isinstance(joint_ids, (str, bytes)):
            raise ValueError("anchor role joint_ids must be a sequence")
        for semantic_id in joint_ids:
            if not isinstance(semantic_id, str) or not semantic_id:
                raise ValueError("semantic anchor identifiers must be non-empty strings")
            required_semantics.append(semantic_id)

    semantic_ids = tuple(semantic_id for semantic_id, _ in normalized)
    physical_ids = tuple(joint_id for _, joint_id in normalized)
    seed_joint_ids = {joint.joint_id for joint in seed.joints}
    if (
        len(set(required_semantics)) != len(required_semantics)
        or len(set(semantic_ids)) != len(semantic_ids)
        or set(semantic_ids) != set(required_semantics)
    ):
        raise ValueError("semantic anchor assignment must bind every declared anchor exactly once")
    if len(set(physical_ids)) != len(physical_ids) or any(
        joint_id not in seed_joint_ids for joint_id in physical_ids
    ):
        raise ValueError("semantic anchor assignment must reference unique seed joints")
    return tuple(sorted(normalized))


def _apply_pose(pose: BodyPose, point: tuple[float, float]) -> tuple[float, float]:
    return (
        pose.x + cos(pose.angle_rad) * point[0] - sin(pose.angle_rad) * point[1],
        pose.y + sin(pose.angle_rad) * point[0] + cos(pose.angle_rad) * point[1],
    )


def _pose_payload(pose: BodyPose) -> dict[str, Any]:
    return {
        "translation": [pose.x, pose.y],
        "rotation_deg": pose.angle_rad * 180.0 / pi,
    }
