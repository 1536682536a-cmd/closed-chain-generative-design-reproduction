"""Bounded exploratory dimensional seeds and closure residuals for 5R--10R.

This module deliberately occupies a narrow, non-authoritative stage between
the graph/Jacobian screen and later motion and safety verification.  It places
wing-attached joint seeds inside the supplied installation polygons, assigns
local anchors to every body, and solves only the point-coincidence closure
residual for a prescribed moving-wing pose sequence.  It does *not* optimise
the seed dimensions, determine actuator commands, establish a connected
assembly branch, or check any collision, clearance, manufacture, or safety
constraint.  Every output is consequently exploratory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import cos, hypot, isfinite, pi, sin
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .topology import TopologyScreen

_EPSILON = 1e-9
_MINIMUM_JOINTS = 4
_MAXIMUM_JOINTS = 16  # Ten intermediate links + G/W require up to 16 R joints.
_MAXIMUM_SAMPLES = 16
_DEFAULT_LAYOUT_TRIAL_BUDGET = 12

Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class BodyPose:
    """A planar body pose in world coordinates."""

    x: float
    y: float
    angle_rad: float


@dataclass(frozen=True, slots=True)
class DimensionalJoint:
    """A topology joint with its initial world point and per-body anchors."""

    joint_id: str
    body_i: str
    body_j: str
    initial_position: Point
    installation_kind: str
    local_anchor_i: Point
    local_anchor_j: Point


@dataclass(frozen=True, slots=True)
class HighRDimensionalSeed:
    """A deterministic initial dimensional assignment for one 5R--10R graph."""

    topology_id: str
    body_ids: tuple[str, ...]
    joint_pairs: tuple[tuple[str, str], ...]
    joints: tuple[DimensionalJoint, ...]
    initial_moving_pose: BodyPose
    state: str = "SEEDED_EXPLORATORY"
    seed_id: str = "SEED-00"

    def payload(self) -> dict[str, Any]:
        return {
            "topology_id": self.topology_id,
            "seed_id": self.seed_id,
            "dimensional_candidate_id": self.seed_id,
            "dimensional_candidate_kind": "HIGH_R_INITIAL_DIMENSIONAL_SEED",
            "candidate_authority": "EXPLORATORY_NON_AUTHORITATIVE",
            "is_feasible": False,
            "body_ids": list(self.body_ids),
            "joint_pairs": [list(pair) for pair in self.joint_pairs],
            "state": self.state,
            "joints": [
                {
                    "joint_id": joint.joint_id,
                    "body_i": joint.body_i,
                    "body_j": joint.body_j,
                    "initial_position": list(joint.initial_position),
                    "installation_kind": joint.installation_kind,
                    "local_anchor_i": list(joint.local_anchor_i),
                    "local_anchor_j": list(joint.local_anchor_j),
                }
                for joint in self.joints
            ],
            "reason_codes": [
                "INSTALLATION_ZONE_ANCHORS_SEEDED",
                "DIMENSIONS_ARE_DETERMINISTIC_INITIAL_GUESSES",
                "COLLISION_AND_CLEARANCE_NOT_EVALUATED",
                "CONTINUOUS_SAFETY_NOT_VERIFIED",
            ],
        }


@dataclass(frozen=True, slots=True)
class ClosureResidualSample:
    """Numerical closure residual at one prescribed moving-wing pose."""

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
            "drive_coordinates": {
                "motion_parameter": self.motion_parameter,
                "moving_wing_pose": {
                    "translation": [self.moving_pose.x, self.moving_pose.y],
                    "rotation_deg": self.moving_pose.angle_rad * 180.0 / pi,
                },
            },
            "moving_pose": {
                "translation": [self.moving_pose.x, self.moving_pose.y],
                "rotation_deg": self.moving_pose.angle_rad * 180.0 / pi,
            },
            "maximum_joint_residual": self.maximum_joint_residual,
            "root_mean_square_residual": self.root_mean_square_residual,
            "solver_success": self.solver_success,
            "function_evaluations": self.function_evaluations,
            "intermediate_poses": [
                {
                    "body_id": body_id,
                    "translation": [pose.x, pose.y],
                    "rotation_deg": pose.angle_rad * 180.0 / pi,
                }
                for body_id, pose in self.intermediate_poses
            ],
        }


@dataclass(frozen=True, slots=True)
class HighRClosureResidualRun:
    """Finite numeric closure tracking, explicitly short of a safety result."""

    seed: HighRDimensionalSeed
    samples: tuple[ClosureResidualSample, ...]
    closure_tolerance: float
    state: str = "EXPLORATORY_CLOSURE_RESIDUAL"
    continuation_method: str = "FINITE_PREVIOUS_POSE_LEAST_SQUARES"
    adaptive_refinement_depth: int = 0
    adaptive_refinement_count: int = 0
    adaptive_budget_reached: bool = False
    active_joint_ids: tuple[str, ...] = ()

    @property
    def all_samples_numerically_closed(self) -> bool:
        return all(
            sample.solver_success and sample.maximum_joint_residual <= self.closure_tolerance
            for sample in self.samples
        )

    def payload(self) -> dict[str, Any]:
        # Lazy import keeps the diagnostic module independent from the solver
        # dataclasses while exposing one coherent closure payload.
        from .highr_continuation import diagnose_high_r_continuation

        return {
            "state": self.state,
            "seed": self.seed.payload(),
            "closure_tolerance": self.closure_tolerance,
            "all_samples_numerically_closed": self.all_samples_numerically_closed,
            "samples": [sample.payload() for sample in self.samples],
            "continuation_method": self.continuation_method,
            "adaptive_refinement": {
                "depth": self.adaptive_refinement_depth,
                "inserted_sample_count": self.adaptive_refinement_count,
                "budget_reached": self.adaptive_budget_reached,
                "uses_previous_pose_as_initial_guess": True,
            },
            "drive_plan": _drive_plan_payload(self),
            "continuation": diagnose_high_r_continuation(self).payload(),
            "continuous_motion": "NOT_PROVEN",
            "safety": "NOT_EVALUATED",
            "reason_codes": [
                "FINITE_NUMERICAL_CLOSURE_SAMPLES_ONLY",
                "NO_ASSEMBLY_BRANCH_PROOF",
                "NO_DRIVE_COORDINATION_SYNTHESIS",
                "NO_COLLISION_OR_CLEARANCE_SCREEN",
                "CONTINUOUS_SAFETY_NOT_VERIFIED",
            ]
            + (["ADAPTIVE_PARAMETER_REFINEMENT"] if self.adaptive_refinement_count else [])
            + (["ADAPTIVE_REFINEMENT_BUDGET_REACHED"] if self.adaptive_budget_reached else []),
        }


def build_high_r_closest_exploratory_candidate(
    seed: HighRDimensionalSeed,
    run: HighRClosureResidualRun,
    topology: TopologyScreen,
    *,
    candidate_kind: str = "CLOSEST_EXPLORATORY_SEED",
) -> dict[str, Any]:
    """Describe one seed as a ranked diagnostic, never as a mechanism solution.

    A seed is already exactly closed at the initial pose by construction.  The
    ranking therefore uses only positive-motion samples.  The returned link
    sketches are connectivity aids for the workbench, not manufactured rod or
    curved-link geometry.
    """

    if seed.topology_id != topology.topology_id or run.seed != seed:
        raise ValueError("seed, closure run, and topology must describe one mechanism")

    noninitial = tuple(sample for sample in run.samples if sample.motion_parameter > 0.0)
    solver_failures = sum(not sample.solver_success for sample in noninitial)
    worst = max(noninitial, key=_closure_sample_sort_key, default=None)
    terminal = run.samples[-1] if run.samples else None
    worst_residual = worst.maximum_joint_residual if worst is not None else float("inf")
    terminal_residual = (
        terminal.maximum_joint_residual if terminal is not None else float("inf")
    )
    tolerance_excesses = sum(
        sample.maximum_joint_residual > run.closure_tolerance for sample in noninitial
    )
    failure_reason_codes = [
        "FINITE_NUMERICAL_CLOSURE_SAMPLES_ONLY",
        "NO_ASSEMBLY_BRANCH_PROOF",
        "NO_DRIVE_COORDINATION_SYNTHESIS",
        "NO_COLLISION_OR_CLEARANCE_SCREEN",
        "CONTINUOUS_SAFETY_NOT_VERIFIED",
    ]
    if not noninitial:
        failure_reason_codes.append("NONINITIAL_CLOSURE_SAMPLES_UNAVAILABLE")
    if solver_failures:
        failure_reason_codes.append("CLOSURE_SOLVER_NOT_CONVERGED")
    if tolerance_excesses:
        failure_reason_codes.append("CLOSURE_TOLERANCE_EXCEEDED")
    if noninitial and not solver_failures and not tolerance_excesses:
        failure_reason_codes.append("NUMERICALLY_CLOSED_NOT_FEASIBLE")

    score = (
        float("inf")
        if not noninitial
        else float(solver_failures * 1_000_000_000)
        + worst_residual / run.closure_tolerance
        + terminal_residual / run.closure_tolerance
    )
    return {
        "candidate_kind": candidate_kind,
        "dimensional_candidate_id": seed.seed_id,
        "dimensional_candidate_kind": "HIGH_R_DIMENSIONAL_EXPLORATORY_CANDIDATE",
        "candidate_authority": "EXPLORATORY_NON_AUTHORITATIVE",
        "state": "NOT_VERIFIED",
        "is_feasible": False,
        "ranking_basis": "FINITE_NONINITIAL_CLOSURE_RESIDUAL_ONLY",
        "initial_joints": seed.payload()["joints"],
        "initial_links": _initial_link_sketches(seed),
        "motion": {
            "sample_count": len(run.samples),
            "samples": [sample.payload() for sample in run.samples],
            "trace_type": "FINITE_POSE_CONTINUATION",
            "continuous_path_verified": False,
        },
        "actuated_joint_ids": list(
            topology.recommended_drive_joint_sets[0]
            if topology.recommended_drive_joint_sets
            else ()
        ),
        "recommended_drive_joint_sets": [
            {"joint_ids": list(joint_ids), "state": "UNBOUND_EXPLORATORY"}
            for joint_ids in topology.recommended_drive_joint_sets
        ],
        # Preserve every finite solved frame with the candidate.  The frame
        # payload contains all intermediate-body poses and remains diagnostic;
        # it is not a continuous-motion or feasibility claim.
        "motion_frames": [sample.payload() for sample in run.samples],
        "closure_summary": {
            "noninitial_sample_count": len(noninitial),
            "numerically_closed_sample_count": sum(
                sample.solver_success and sample.maximum_joint_residual <= run.closure_tolerance
                for sample in noninitial
            ),
            "solver_failure_count": solver_failures,
            "closure_tolerance": run.closure_tolerance,
            "target_pose_maximum_joint_residual": terminal_residual,
            "worst_noninitial_maximum_joint_residual": worst_residual,
            "worst_sample_motion_parameter": (
                worst.motion_parameter if worst is not None else None
            ),
            "closure_error_score": score,
        },
        "failure_reason_codes": failure_reason_codes,
    }


def instantiate_high_r_seed(
    task: Mapping[str, Any],
    topology: TopologyScreen,
    *,
    fixed_attachment_points: Sequence[Point] | None = None,
    moving_attachment_points: Sequence[Point] | None = None,
    floating_joint_points: Sequence[Point] | None = None,
    seed_id: str = "SEED-00",
) -> HighRDimensionalSeed:
    """Place 5R--10R wing anchors inside their declared installation zones.

    The placement is a deterministic *seed*, not an optimiser result.  Ground
    attachments use world-frame fixed-wing zone points; moving attachments use
    moving-local zone points transformed by the task's initial moving pose.
    Every other joint gets a reproducible free-space numerical seed whose
    legality is deliberately left for collision verification.
    """

    _validate_topology(topology)
    fixed_zone, moving_zone = _installation_zones(task)
    moving_pose = _initial_moving_pose(task)
    common_edge_pivot = _common_edge_pivot(
        _polygon(task["fixed_wing"]["geometry"]),
        [_apply_pose(moving_pose, point) for point in _polygon(task["moving_wing"]["geometry"])],
    )
    fixed_points = _validated_attachment_points(
        fixed_attachment_points,
        fixed_zone,
        _attachment_count(topology, "G"),
        "fixed",
    )
    moving_points = _validated_attachment_points(
        moving_attachment_points,
        moving_zone,
        _attachment_count(topology, "W"),
        "moving",
    )
    floating_count = sum(
        "G" not in pair and "W" not in pair for pair in topology.joint_pairs
    )
    floating_points = _validated_floating_points(
        task,
        floating_joint_points,
        floating_count,
    )
    fixed_index = 0
    moving_index = 0
    floating_index = 0
    attached_points: list[Point] = []
    initial_positions: list[tuple[str, str, str, Point]] = []
    for index, (body_i, body_j) in enumerate(topology.joint_pairs, start=1):
        if "G" in (body_i, body_j) and "W" in (body_i, body_j):
            # A direct ground-to-moving-wing joint is the public-edge hinge,
            # not an installation-zone anchor.  Use the shared-edge pivot in
            # both frames so its initial closure remains exact.
            point = common_edge_pivot
            kind = "COMMON_EDGE"
            attached_points.append(point)
        elif "G" in (body_i, body_j):
            point = fixed_points[fixed_index]
            fixed_index += 1
            kind = "FIXED_WING"
            attached_points.append(point)
        elif "W" in (body_i, body_j):
            point = _apply_pose(moving_pose, moving_points[moving_index])
            moving_index += 1
            kind = "MOVING_WING"
            attached_points.append(point)
        else:
            point = (
                floating_points[floating_index]
                if floating_points is not None
                else _floating_seed_point(attached_points, index)
            )
            floating_index += 1
            kind = "FLOATING"
        initial_positions.append((f"J{index:02d}", body_i, body_j, point))

    local_anchors: dict[tuple[str, str], Point] = {}
    joints: list[DimensionalJoint] = []
    for joint_id, body_i, body_j, point in initial_positions:
        anchor_i = _inverse_apply_pose(moving_pose, point) if body_i == "W" else point
        anchor_j = _inverse_apply_pose(moving_pose, point) if body_j == "W" else point
        local_anchors[(joint_id, body_i)] = anchor_i
        local_anchors[(joint_id, body_j)] = anchor_j
        kind = (
            "COMMON_EDGE"
            if "G" in (body_i, body_j) and "W" in (body_i, body_j)
            else "FIXED_WING"
            if "G" in (body_i, body_j)
            else "MOVING_WING"
            if "W" in (body_i, body_j)
            else "FLOATING"
        )
        joints.append(
            DimensionalJoint(
                joint_id,
                body_i,
                body_j,
                point,
                kind,
                local_anchors[(joint_id, body_i)],
                local_anchors[(joint_id, body_j)],
            )
        )
    return HighRDimensionalSeed(
        topology.topology_id,
        topology.body_ids,
        topology.joint_pairs,
        tuple(joints),
        moving_pose,
        state="SEEDED_EXPLORATORY",
        seed_id=seed_id,
    )


def instantiate_high_r_seed_layouts(
    task: Mapping[str, Any],
    topology: TopologyScreen,
    *,
    layout_budget: int = 3,
) -> tuple[HighRDimensionalSeed, ...]:
    """Generate distinct finite dimensional seeds without prescribing motion."""

    _validate_topology(topology)
    if layout_budget < 1:
        raise ValueError("layout_budget must be positive")
    fixed_zone, moving_zone = _installation_zones(task)
    fixed_count = _attachment_count(topology, "G")
    moving_count = _attachment_count(topology, "W")
    layouts = _attachment_layouts(
        _interior_point_pool(fixed_zone, max(fixed_count + 2, 6)),
        _interior_point_pool(moving_zone, max(moving_count + 2, 6)),
        fixed_count,
        moving_count,
        layout_budget,
    )
    seeds: list[HighRDimensionalSeed] = []
    for index, (fixed_points, moving_points) in enumerate(layouts, start=1):
        _validate_layout_manufacturing_constraints(task, fixed_points, moving_points)
        seeds.append(
            instantiate_high_r_seed(
                task,
                topology,
                fixed_attachment_points=fixed_points,
                moving_attachment_points=moving_points,
                seed_id=f"MECHANISM-LAYOUT-{index:02d}",
            )
        )
    return tuple(seeds)


def search_high_r_installation_layouts(
    task: Mapping[str, Any],
    topology: TopologyScreen,
    moving_pose_samples: Sequence[tuple[float, BodyPose]],
    *,
    layout_trial_budget: int = _DEFAULT_LAYOUT_TRIAL_BUDGET,
    closure_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Explore a small deterministic set of installation-anchor layouts.

    This is deliberately a finite numerical diagnostic.  It varies only the
    wing-attached anchor locations; floating-joint seeds retain their
    deterministic construction and no collision, manufacturing, actuator, or
    continuous-motion assertion is made.
    """

    _validate_topology(topology)
    if layout_trial_budget < 1:
        raise ValueError("layout_trial_budget must be positive")
    fixed_zone, moving_zone = _installation_zones(task)
    fixed_count = _attachment_count(topology, "G")
    moving_count = _attachment_count(topology, "W")
    fixed_pool = _interior_point_pool(fixed_zone, max(fixed_count + 2, 6))
    moving_pool = _interior_point_pool(moving_zone, max(moving_count + 2, 6))
    layouts = _attachment_layouts(
        fixed_pool,
        moving_pool,
        fixed_count,
        moving_count,
        layout_trial_budget,
    )
    trials: list[dict[str, Any]] = []
    evaluated: list[tuple[dict[str, Any], HighRDimensionalSeed, HighRClosureResidualRun]] = []
    for index, (fixed_points, moving_points) in enumerate(layouts, start=1):
        seed_id = f"LAYOUT-{index:02d}"
        try:
            _validate_layout_manufacturing_constraints(task, fixed_points, moving_points)
            seed = instantiate_high_r_seed(
                task,
                topology,
                fixed_attachment_points=fixed_points,
                moving_attachment_points=moving_points,
                seed_id=seed_id,
            )
            if len(moving_pose_samples) >= 2:
                run = continue_high_r_closure(
                    seed,
                    moving_pose_samples,
                    closure_tolerance=closure_tolerance,
                    maximum_refinement_depth=2,
                    drive_joint_ids=(
                        topology.recommended_drive_joint_sets[0]
                        if topology.recommended_drive_joint_sets
                        else None
                    ),
                )
            else:
                # A single-pose layout probe has no interval to continue;
                # retain the legacy exact-initial-pose diagnostic.
                run = evaluate_high_r_closure(
                    seed,
                    moving_pose_samples,
                    closure_tolerance=closure_tolerance,
                )
            draft = build_high_r_closest_exploratory_candidate(
                seed,
                run,
                topology,
                candidate_kind="INSTALLATION_CONSTRAINED_EXPLORATORY_DRAFT",
            )
            summary = draft["closure_summary"]
            trial = {
                "seed_id": seed_id,
                "initial_attachment_constraints": "PASSED_STRICT_INSTALLATION_ZONE_INTERIOR",
                "fixed_attachment_points": [list(point) for point in fixed_points],
                "moving_attachment_points_local": [list(point) for point in moving_points],
                "closure_error_score": summary["closure_error_score"],
                "solver_failure_count": summary["solver_failure_count"],
                "worst_noninitial_maximum_joint_residual": summary[
                    "worst_noninitial_maximum_joint_residual"
                ],
                "target_pose_maximum_joint_residual": summary[
                    "target_pose_maximum_joint_residual"
                ],
            }
            trials.append(trial)
            evaluated.append((trial, seed, run))
        except (TypeError, ValueError, ZeroDivisionError) as error:
            trials.append(
                {
                    "seed_id": seed_id,
                    "initial_attachment_constraints": "REJECTED",
                    "rejection_reason": str(error),
                }
            )

    best_draft: dict[str, Any] | None = None
    if evaluated:
        best_trial, best_seed, best_run = min(
            evaluated,
            key=lambda item: _layout_trial_sort_key(item[0]),
        )
        best_draft = build_high_r_closest_exploratory_candidate(
            best_seed,
            best_run,
            topology,
            candidate_kind="INSTALLATION_CONSTRAINED_EXPLORATORY_DRAFT",
        )
        best_draft["selection_scope"] = "CURRENT_TOPOLOGY_FIXED_LAYOUT_BUDGET_ONLY"
        best_draft["selected_seed_id"] = best_trial["seed_id"]
    reason_codes = [
        "FINITE_CONSTRAINED_SEED_SEARCH_EXPLORATORY",
        "INITIAL_CONSTRAINTS_ONLY",
        "FINITE_NUMERICAL_CLOSURE_SAMPLES_ONLY",
        "NO_ASSEMBLY_BRANCH_PROOF",
        "NO_DRIVE_COORDINATION_SYNTHESIS",
        "NO_COLLISION_OR_CLEARANCE_SCREEN",
        "CONTINUOUS_SAFETY_NOT_VERIFIED",
    ]
    if not layouts:
        reason_codes.append("NO_VALID_INSTALLATION_LAYOUT_IN_CURRENT_POOL")
    elif not evaluated:
        reason_codes.append("NO_LAYOUT_PASSED_INITIAL_CONSTRAINTS")
    return {
        "state": "EXPLORATORY_FINITE_LAYOUT_SEARCH",
        "is_feasible": False,
        "verification_authority": "FINITE_NUMERICAL_CLOSURE_ONLY",
        "selection_scope": "CURRENT_TOPOLOGY_FIXED_LAYOUT_BUDGET_ONLY",
        "layout_trial_budget": layout_trial_budget,
        "generated_layout_count": len(layouts),
        "evaluated_layout_count": len(evaluated),
        "rejected_layout_count": len(trials) - len(evaluated),
        "initial_constraint_scope": "STRICT_INSTALLATION_ZONE_INTERIOR_ONLY",
        "best_draft": best_draft,
        "trial_summaries": trials,
        "reason_codes": reason_codes,
    }


def evaluate_high_r_closure(
    seed: HighRDimensionalSeed,
    moving_pose_samples: Sequence[tuple[float, BodyPose]],
    *,
    closure_tolerance: float = 1e-6,
    maximum_function_evaluations: int = 300,
) -> HighRClosureResidualRun:
    """Track a finite prescribed moving-wing pose sequence using least squares.

    Each sample constrains the moving wing to the supplied pose and the ground
    to identity.  Intermediate body poses are optimized from the preceding
    sample, so the returned trace is useful diagnostic input for a future
    branch-continuation stage.  Least-squares convergence does not prove the
    physical assembly branch is continuous between samples.
    """

    if not moving_pose_samples or len(moving_pose_samples) > _MAXIMUM_SAMPLES:
        raise ValueError(
            f"moving_pose_samples must contain 1 through {_MAXIMUM_SAMPLES} entries"
        )
    if closure_tolerance <= 0 or maximum_function_evaluations <= 0:
        raise ValueError("closure tolerance and maximum function evaluations must be positive")
    parameters = [parameter for parameter, _ in moving_pose_samples]
    if any(not 0.0 <= parameter <= 1.0 for parameter in parameters) or parameters != sorted(
        parameters
    ):
        raise ValueError("motion parameters must be sorted values in [0, 1]")

    intermediate = tuple(body for body in seed.body_ids if body not in {"G", "W"})
    previous = np.zeros(3 * len(intermediate), dtype=float)
    samples: list[ClosureResidualSample] = []
    for parameter, moving_pose in moving_pose_samples:

        def residual(
            values: np.ndarray, prescribed_moving_pose: BodyPose = moving_pose
        ) -> np.ndarray:
            poses = _poses_for_values(intermediate, values, prescribed_moving_pose)
            return _closure_residual_vector(seed.joints, poses)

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
        poses = _poses_for_values(intermediate, solution.x, moving_pose)
        samples.append(
            ClosureResidualSample(
                float(parameter),
                moving_pose,
                float(np.max(pair_residuals, initial=0.0)),
                float(np.sqrt(np.mean(values * values))) if len(values) else 0.0,
                bool(solution.success),
                int(solution.nfev),
                tuple((body_id, poses[body_id]) for body_id in intermediate),
            )
        )
    return HighRClosureResidualRun(seed, tuple(samples), closure_tolerance)


def continue_high_r_closure(
    seed: HighRDimensionalSeed,
    moving_pose_samples: Sequence[tuple[float, BodyPose]],
    *,
    closure_tolerance: float = 1e-6,
    maximum_function_evaluations: int = 300,
    maximum_refinement_depth: int = 4,
    maximum_samples: int = _MAXIMUM_SAMPLES,
    branch_jump_factor: float = 4.0,
    minimum_jump_norm: float = 0.5,
    drive_joint_ids: Sequence[str] | None = None,
) -> HighRClosureResidualRun:
    """Adaptively continue a high-R closure branch from the initial pose.

    Each solve is seeded with the preceding solved intermediate-body poses.
    Intervals whose corrector jumps, closure residual, or convergence status
    indicate a possible branch/singularity problem receive a midpoint solve.
    The result is finite continuation evidence only: it does not certify a
    continuous assembly branch, collision safety, or mechanism feasibility.
    """

    if maximum_refinement_depth < 0:
        raise ValueError("maximum_refinement_depth must be non-negative")
    if not 2 <= maximum_samples <= _MAXIMUM_SAMPLES:
        raise ValueError(f"maximum_samples must be between 2 and {_MAXIMUM_SAMPLES}")
    if branch_jump_factor <= 1.0 or minimum_jump_norm <= 0.0:
        raise ValueError("continuation thresholds must be positive and jump factor > 1")
    active_joint_ids = tuple(drive_joint_ids or _default_drive_joint_ids(seed))
    if not active_joint_ids or any(joint_id not in {joint.joint_id for joint in seed.joints}
                                   for joint_id in active_joint_ids):
        raise ValueError("drive_joint_ids must identify joints in the high-R seed")
    grid = list(moving_pose_samples)
    if len(grid) < 2:
        raise ValueError("adaptive high-R continuation requires at least two poses")
    inserted = 0
    budget_reached = False
    final_run: HighRClosureResidualRun | None = None
    final_depth = 0

    for depth in range(maximum_refinement_depth + 1):
        final_depth = depth
        run = evaluate_high_r_closure(
            seed,
            tuple(grid),
            closure_tolerance=closure_tolerance,
            maximum_function_evaluations=maximum_function_evaluations,
        )
        from .highr_continuation import diagnose_high_r_continuation

        diagnostic = diagnose_high_r_continuation(
            run,
            branch_jump_factor=branch_jump_factor,
            minimum_jump_norm=minimum_jump_norm,
        )
        flagged: list[int] = []
        for index, frame in enumerate(diagnostic.frames):
            if index == 0:
                continue
            sample = run.samples[index]
            if (
                frame.branch_jump
                or not sample.solver_success
                or sample.maximum_joint_residual > closure_tolerance * 10.0
            ):
                flagged.append(index - 1)
        if not flagged:
            final_run = run
            break
        if depth >= maximum_refinement_depth:
            budget_reached = True
            final_run = run
            break
        candidates = []
        for interval_index in sorted(set(flagged)):
            start_parameter = grid[interval_index][0]
            end_parameter = grid[interval_index + 1][0]
            midpoint = (float(start_parameter) + float(end_parameter)) / 2.0
            if midpoint <= start_parameter or midpoint >= end_parameter:
                continue
            moving_start = grid[interval_index][1]
            moving_end = grid[interval_index + 1][1]
            candidates.append((midpoint, _interpolate_body_pose(moving_start, moving_end, 0.5)))
        if not candidates or len(grid) + len(candidates) > maximum_samples:
            budget_reached = True
            final_run = run
            break
        grid.extend(candidates)
        grid.sort(key=lambda item: item[0])
        inserted += len(candidates)
    if final_run is None:  # pragma: no cover - defensive loop guard
        final_run = evaluate_high_r_closure(
            seed,
            tuple(grid),
            closure_tolerance=closure_tolerance,
            maximum_function_evaluations=maximum_function_evaluations,
        )
    return replace(
        final_run,
        state="EXPLORATORY_ADAPTIVE_CONTINUATION",
        continuation_method="ADAPTIVE_PREVIOUS_POSE_BRANCH_CONTINUATION",
        adaptive_refinement_depth=final_depth,
        adaptive_refinement_count=inserted,
        adaptive_budget_reached=budget_reached,
        active_joint_ids=active_joint_ids,
    )


def _default_drive_joint_ids(seed: HighRDimensionalSeed) -> tuple[str, ...]:
    """Choose bounded coordinate IDs for an explicitly exploratory schedule."""

    preferred = [
        joint.joint_id
        for joint in seed.joints
        if joint.installation_kind in {"COMMON_EDGE", "FIXED_WING", "MOVING_WING"}
    ]
    return tuple(preferred[: min(3, len(preferred))]) or tuple(
        joint.joint_id for joint in seed.joints[:1]
    )


def _drive_plan_payload(run: HighRClosureResidualRun) -> dict[str, Any]:
    ids = run.active_joint_ids or _default_drive_joint_ids(run.seed)
    samples = run.samples
    initial = (samples[0].moving_pose.angle_rad if samples else run.seed.initial_moving_pose.angle_rad)
    terminal = (samples[-1].moving_pose.angle_rad if samples else initial)
    initial_deg, terminal_deg = initial * 180.0 / pi, terminal * 180.0 / pi
    sweep = terminal_deg - initial_deg
    direction = "ZERO" if sweep == 0.0 else ("POSITIVE" if sweep > 0.0 else "NEGATIVE")
    parameters = [sample.motion_parameter for sample in samples]
    values = [initial_deg + _smoothstep(parameter) * sweep for parameter in parameters]
    schedules = [
        {
            "joint_id": joint_id,
            "coordinate_index": index,
            "initial_angle_deg": initial_deg,
            "final_angle_deg": terminal_deg,
            "total_sweep_deg": abs(sweep),
            "direction": direction,
            "command_values_deg": values,
            "trajectory_type": "CUBIC_SMOOTHSTEP_NORMALIZED_TIME",
            "coordination_gain": 1.0,
        }
        for index, joint_id in enumerate(ids)
    ]
    return {
        "state": "UNBOUND_EXPLORATORY_COORDINATE_PLAN",
        "active_joint_ids": list(ids),
        "trajectory_parameter": "NORMALIZED_TIME",
        "trajectory_type": "CUBIC_SMOOTHSTEP_NORMALIZED_TIME",
        "initial_angle_deg": initial_deg,
        "final_angle_deg": terminal_deg,
        "total_sweep_deg": abs(sweep),
        "direction": direction,
        "coordination": {
            "relation": "theta_i(t) = theta_i(0) + gain_i * (theta_primary(t) - theta_primary(0))",
            "primary_joint_id": ids[0],
            "gains": {joint_id: 1.0 for joint_id in ids},
            "closure_coupled": False,
            "realizable_drive_solution": "NOT_PROVEN",
        },
        "drive_coordinates": schedules,
        "reason_codes": [
            "DRIVE_COORDINATES_EXPLORE_ONLY",
            "NO_ACTUATOR_SIZING_OR_TORQUE_SOLUTION",
            "NO_DRIVE_CLOSURE_COORDINATION_PROOF",
        ],
    }


def _smoothstep(parameter: float) -> float:
    return parameter * parameter * (3.0 - 2.0 * parameter)


def _interpolate_body_pose(first: BodyPose, second: BodyPose, fraction: float) -> BodyPose:
    """Linearly interpolate a prescribed moving-wing pose for an inserted frame."""

    return BodyPose(
        first.x + (second.x - first.x) * fraction,
        first.y + (second.y - first.y) * fraction,
        first.angle_rad + (second.angle_rad - first.angle_rad) * fraction,
    )


def moving_pose_samples_from_task(
    task: Mapping[str, Any], *, sample_count: int = 5
) -> tuple[tuple[float, BodyPose], ...]:
    """Generate a bounded nominal fold path about the declared common-edge end.

    This is only a prescribed target path to feed residual diagnostics.  It is
    not a derived mechanism trajectory or an assertion that the wing path is
    collision free.
    """

    fold = task["fold_requirement"]
    if (
        fold.get("moving_wing_translation") == "MECHANISM_GENERATED"
        or fold.get("prescribed_fixed_pivot") is False
    ):
        raise ValueError(
            "prescribed moving-wing pose samples are forbidden when translation "
            "must be generated by closed-chain kinematics"
        )
    if not 2 <= sample_count <= _MAXIMUM_SAMPLES:
        raise ValueError(f"sample_count must be between 2 and {_MAXIMUM_SAMPLES}")
    initial = _initial_moving_pose(task)
    fixed = _polygon(task["fixed_wing"]["geometry"])
    moving_world = [
        _apply_pose(initial, point) for point in _polygon(task["moving_wing"]["geometry"])
    ]
    pivot = _common_edge_pivot(fixed, moving_world)
    delta = (float(fold["target_angle_deg"]) - float(fold["initial_angle_deg"])) * pi / 180.0
    poses: list[tuple[float, BodyPose]] = []
    for index in range(sample_count):
        parameter = index / (sample_count - 1)
        angle = delta * parameter
        x, y = _rotate_about((initial.x, initial.y), pivot, angle)
        poses.append((parameter, BodyPose(x, y, initial.angle_rad + angle)))
    return tuple(poses)


def _validate_topology(topology: TopologyScreen) -> None:
    if topology.state != "RETAINED_FOR_DIMENSIONAL_SYNTHESIS":
        raise ValueError("topology must pass the structural dimensional-synthesis screen")
    if not _MINIMUM_JOINTS <= topology.revolute_joint_count <= _MAXIMUM_JOINTS:
        if topology.revolute_joint_count < _MINIMUM_JOINTS:
            raise ValueError(
                "requested topology is below the supported 4R through 16R range"
            )
        raise ValueError("requested topology exceeds the supported 4R through 16R range")
    if len(set(topology.body_ids)) != len(topology.body_ids) or {"G", "W"} - set(
        topology.body_ids
    ):
        raise ValueError("topology body IDs must include distinct G and W bodies")
    if len(topology.joint_pairs) != topology.revolute_joint_count:
        raise ValueError("topology joint count and joint pairs disagree")


def _installation_zones(task: Mapping[str, Any]) -> tuple[list[Point], list[Point]]:
    zones = task["installation_zones"]
    fixed = next((zone for zone in zones if zone["owner"] == "FIXED_WING"), None)
    moving = next((zone for zone in zones if zone["owner"] == "MOVING_WING"), None)
    if fixed is None or moving is None:
        raise ValueError("one fixed and one moving installation zone are required")
    return _polygon(fixed["geometry"]), _polygon(moving["geometry"])


def _initial_moving_pose(task: Mapping[str, Any]) -> BodyPose:
    pose = task["moving_wing"]["initial_pose_in_world"]
    return BodyPose(
        float(pose["translation"][0]),
        float(pose["translation"][1]),
        float(pose["rotation_deg"]) * pi / 180.0,
    )


def _attachment_count(topology: TopologyScreen, body_id: str) -> int:
    return sum(body_id in pair for pair in topology.joint_pairs)


def _validated_attachment_points(
    provided: Sequence[Point] | None,
    zone: Sequence[Point],
    count: int,
    owner: str,
) -> tuple[Point, ...]:
    if provided is None:
        return _interior_points(zone, count)
    points = tuple((float(point[0]), float(point[1])) for point in provided)
    if len(points) != count:
        raise ValueError(f"{owner} attachment point count does not match topology")
    if len(set(points)) != len(points):
        raise ValueError(f"{owner} attachment points must be distinct")
    if not all(_point_in_polygon(point, zone) for point in points):
        raise ValueError(f"{owner} attachment point is outside installation-zone interior")
    return points


def _validated_floating_points(
    task: Mapping[str, Any],
    provided: Sequence[Point] | None,
    count: int,
) -> tuple[Point, ...] | None:
    if provided is None:
        return None
    points = tuple((float(point[0]), float(point[1])) for point in provided)
    if len(points) != count:
        raise ValueError("floating joint point count does not match topology")
    if len(set(points)) != len(points) or not all(
        isfinite(value) for point in points for value in point
    ):
        raise ValueError("floating joint points must be distinct and finite")
    domain = task.get("skin_and_installation", {}).get(
        "unified_installation_domain"
    )
    if isinstance(domain, Mapping):
        polygon = _polygon(domain)
        if not all(_point_in_polygon(point, polygon) for point in points):
            raise ValueError("floating joint point is outside unified installation interior")
    return points


def _validate_layout_manufacturing_constraints(
    task: Mapping[str, Any], fixed_points: Sequence[Point], moving_points: Sequence[Point]
) -> None:
    constraints = task.get("manufacturing_constraints", {})
    minimum_spacing = float(constraints.get("minimum_hinge_spacing", 0.0))
    if minimum_spacing <= 0.0:
        return
    for owner, points in (("fixed", fixed_points), ("moving", moving_points)):
        for index, first in enumerate(points):
            for second in points[index + 1 :]:
                if (
                    hypot(first[0] - second[0], first[1] - second[1]) + _EPSILON
                    < minimum_spacing
                ):
                    raise ValueError(f"{owner} attachment spacing below minimum_hinge_spacing")


def _interior_point_pool(polygon: Sequence[Point], minimum_count: int) -> tuple[Point, ...]:
    """Generate a deterministic, boundary-exclusive point pool for layouts."""

    if minimum_count < 1:
        return ()
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    candidates: list[Point] = []
    for denominator in (4, 8, 16):
        for y_index in range(1, denominator):
            for x_index in range(1, denominator):
                point = (
                    min(xs) + (max(xs) - min(xs)) * x_index / denominator,
                    min(ys) + (max(ys) - min(ys)) * y_index / denominator,
                )
                if _point_in_polygon(point, polygon) and point not in candidates:
                    candidates.append(point)
        if len(candidates) >= minimum_count:
            break
    if not candidates:
        raise ValueError("installation zone has no deterministic interior seed point")
    return tuple(
        sorted(
            candidates,
            key=lambda point: (
                -min(_point_segment_distance(point, edge) for edge in _edges(polygon)),
                point[0],
                point[1],
            ),
        )
    )


def _attachment_layouts(
    fixed_pool: Sequence[Point],
    moving_pool: Sequence[Point],
    fixed_count: int,
    moving_count: int,
    budget: int,
) -> tuple[tuple[tuple[Point, ...], tuple[Point, ...]], ...]:
    """Pair cyclic permutations from deterministic pools without random sampling."""

    if len(fixed_pool) < fixed_count or len(moving_pool) < moving_count:
        return ()
    layouts: list[tuple[tuple[Point, ...], tuple[Point, ...]]] = []
    pool_span = max(len(fixed_pool), len(moving_pool))
    for offset in range(pool_span * 2):
        for fixed_direction, moving_direction in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            fixed = tuple(
                fixed_pool[(offset + fixed_direction * index) % len(fixed_pool)]
                for index in range(fixed_count)
            )
            moving = tuple(
                moving_pool[(2 * offset + moving_direction * index) % len(moving_pool)]
                for index in range(moving_count)
            )
            layout = (fixed, moving)
            if (
                len(set(fixed)) != len(fixed)
                or len(set(moving)) != len(moving)
                or layout in layouts
            ):
                continue
            layouts.append(layout)
            if len(layouts) == budget:
                return tuple(layouts)
    return tuple(layouts)


def _layout_trial_sort_key(trial: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Rank only this finite layout pool; initial t=0 never enters the score."""

    return (
        float(trial["solver_failure_count"]),
        float(trial["worst_noninitial_maximum_joint_residual"]),
        float(trial["target_pose_maximum_joint_residual"]),
        float(trial["closure_error_score"]),
    )


def _interior_points(polygon: Sequence[Point], count: int) -> tuple[Point, ...]:
    if count == 0:
        return ()
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    candidates: list[Point] = []
    for denominator in (2, 4, 8, 16):
        for y_index in range(1, denominator):
            for x_index in range(1, denominator):
                point = (
                    min(xs) + (max(xs) - min(xs)) * x_index / denominator,
                    min(ys) + (max(ys) - min(ys)) * y_index / denominator,
                )
                if _point_in_polygon(point, polygon) and point not in candidates:
                    candidates.append(point)
        if len(candidates) >= count:
            break
    if not candidates:
        raise ValueError("installation zone has no deterministic interior seed point")
    selected: list[Point] = []
    while len(selected) < count:
        chosen = max(
            candidates,
            key=lambda point: (
                min(_point_segment_distance(point, edge) for edge in _edges(polygon)),
                min(
                    (hypot(point[0] - other[0], point[1] - other[1]) for other in selected),
                    default=float("inf"),
                ),
                -point[0],
                -point[1],
            ),
        )
        selected.append(chosen)
        candidates.remove(chosen)
        if not candidates and len(selected) < count:
            raise ValueError("installation zone has too few distinct deterministic seed points")
    return tuple(selected)


def _floating_seed_point(attached_points: Sequence[Point], index: int) -> Point:
    if attached_points:
        center_x = sum(point[0] for point in attached_points) / len(attached_points)
        center_y = sum(point[1] for point in attached_points) / len(attached_points)
        radius = max(
            hypot(point[0] - center_x, point[1] - center_y) for point in attached_points
        )
    else:
        center_x, center_y, radius = 0.0, 0.0, 1.0
    angle = (index * 2.399963229728653) % (2.0 * pi)
    return (center_x + (radius + 1.0) * cos(angle), center_y + (radius + 1.0) * sin(angle))


def _closure_sample_sort_key(sample: ClosureResidualSample) -> tuple[float, float]:
    """Choose the most severe positive-time finite closure observation."""

    return (sample.maximum_joint_residual, sample.motion_parameter)


def _initial_link_sketches(seed: HighRDimensionalSeed) -> list[dict[str, Any]]:
    """Return deterministic connectivity sketches for non-wing rigid bodies."""

    sketches: list[dict[str, Any]] = []
    for body_id in (body for body in seed.body_ids if body not in {"G", "W"}):
        incident = sorted(
            (joint for joint in seed.joints if body_id in {joint.body_i, joint.body_j}),
            key=lambda joint: joint.joint_id,
        )
        points = [list(joint.initial_position) for joint in incident]
        if len(points) < 2:
            continue
        length = sum(
            hypot(end[0] - start[0], end[1] - start[1])
            for start, end in zip(points, points[1:], strict=False)
        )
        sketches.append(
            {
                "body_id": body_id,
                "joint_ids": [joint.joint_id for joint in incident],
                "centerline_type": "STRAIGHT" if len(points) == 2 else "POLYLINE",
                "control_points": points,
                "polyline_length": length,
                "is_manufacturing_geometry": False,
            }
        )
    return sketches


def _poses_for_values(
    intermediate: Sequence[str], values: np.ndarray, moving_pose: BodyPose
) -> dict[str, BodyPose]:
    poses = {"G": BodyPose(0.0, 0.0, 0.0), "W": moving_pose}
    for index, body_id in enumerate(intermediate):
        offset = 3 * index
        poses[body_id] = BodyPose(
            float(values[offset]), float(values[offset + 1]), float(values[offset + 2])
        )
    return poses


def _closure_residual_vector(
    joints: Sequence[DimensionalJoint], poses: Mapping[str, BodyPose]
) -> np.ndarray:
    values: list[float] = []
    for joint in joints:
        first = _apply_pose(poses[joint.body_i], joint.local_anchor_i)
        second = _apply_pose(poses[joint.body_j], joint.local_anchor_j)
        values.extend((first[0] - second[0], first[1] - second[1]))
    return np.asarray(values, dtype=float)


def _apply_pose(pose: BodyPose, point: Point) -> Point:
    return (
        pose.x + cos(pose.angle_rad) * point[0] - sin(pose.angle_rad) * point[1],
        pose.y + sin(pose.angle_rad) * point[0] + cos(pose.angle_rad) * point[1],
    )


def _inverse_apply_pose(pose: BodyPose, point: Point) -> Point:
    dx, dy = point[0] - pose.x, point[1] - pose.y
    return (
        cos(pose.angle_rad) * dx + sin(pose.angle_rad) * dy,
        -sin(pose.angle_rad) * dx + cos(pose.angle_rad) * dy,
    )


def _rotate_about(point: Point, pivot: Point, angle: float) -> Point:
    dx, dy = point[0] - pivot[0], point[1] - pivot[1]
    return (
        pivot[0] + cos(angle) * dx - sin(angle) * dy,
        pivot[1] + sin(angle) * dx + cos(angle) * dy,
    )


def _polygon(geometry: Mapping[str, Any]) -> list[Point]:
    if geometry.get("type") != "POLYGON":
        raise ValueError("high-R dimensional seed requires polygon geometry")
    return [(float(point[0]), float(point[1])) for point in geometry["vertices"]]


def _common_edge_pivot(fixed: Sequence[Point], moving: Sequence[Point]) -> Point:
    for fixed_start, fixed_end in _edges(fixed):
        for moving_start, moving_end in _edges(moving):
            if _same_edge((fixed_start, fixed_end), (moving_start, moving_end)):
                return fixed_start
    raise ValueError("initial full common edge is required for nominal fold samples")


def _edges(polygon: Sequence[Point]) -> tuple[tuple[Point, Point], ...]:
    return tuple(
        (polygon[index], polygon[(index + 1) % len(polygon)]) for index in range(len(polygon))
    )


def _same_edge(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    return (_same_point(first[0], second[0]) and _same_point(first[1], second[1])) or (
        _same_point(first[0], second[1]) and _same_point(first[1], second[0])
    )


def _same_point(first: Point, second: Point) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) <= _EPSILON


def _point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    if any(_point_segment_distance(point, edge) <= _EPSILON for edge in _edges(polygon)):
        return False
    inside = False
    for (x1, y1), (x2, y2) in _edges(polygon):
        if (y1 > point[1]) != (y2 > point[1]) and point[0] < (x2 - x1) * (point[1] - y1) / (
            y2 - y1
        ) + x1:
            inside = not inside
    return inside


def _point_segment_distance(point: Point, edge: tuple[Point, Point]) -> float:
    first, second = edge
    dx, dy = second[0] - first[0], second[1] - first[1]
    denominator = dx * dx + dy * dy
    if denominator <= _EPSILON:
        return hypot(point[0] - first[0], point[1] - first[1])
    ratio = max(
        0.0,
        min(1.0, ((point[0] - first[0]) * dx + (point[1] - first[1]) * dy) / denominator),
    )
    return hypot(point[0] - (first[0] + ratio * dx), point[1] - (first[1] + ratio * dy))
