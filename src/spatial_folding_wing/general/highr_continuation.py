"""Finite continuation diagnostics for the exploratory high-R closure trace.

The closure solver deliberately returns sampled poses only.  This module turns
that trace into an explicit diagnostic record: it compares consecutive
intermediate-body poses, reports large predictor/corrector changes and solver
failures, and keeps the evidence below the continuous-motion proof boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, cos, hypot, sin
from typing import Any

from .highr_dimensional import HighRClosureResidualRun


@dataclass(frozen=True, slots=True)
class HighRContinuationFrame:
    """One sampled continuation diagnostic frame."""

    index: int
    motion_parameter: float
    predictor_step_norm: float
    corrector_step_norm: float
    maximum_joint_residual: float
    solver_success: bool
    branch_jump: bool
    singular_risk: bool
    reason_codes: tuple[str, ...]
    jacobian_minimum_singular_value: float | None = None
    jacobian_condition_number: float | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "motion_parameter": self.motion_parameter,
            "predictor_step_norm": self.predictor_step_norm,
            "corrector_step_norm": self.corrector_step_norm,
            "maximum_joint_residual": self.maximum_joint_residual,
            "solver_success": self.solver_success,
            "branch_jump": self.branch_jump,
            "singular_risk": self.singular_risk,
            "jacobian_minimum_singular_value": self.jacobian_minimum_singular_value,
            "jacobian_condition_number": self.jacobian_condition_number,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True, slots=True)
class HighRContinuationDiagnostic:
    """Aggregate finite-sample continuation evidence."""

    frames: tuple[HighRContinuationFrame, ...]
    branch_continuity: str
    adaptive_step_suggested: bool
    continuous_motion_verified: bool = False
    state: str = "EXPLORATORY_CONTINUATION_DIAGNOSTIC"
    continuation_method: str = "FINITE_PREVIOUS_POSE_LEAST_SQUARES"
    adaptive_refinement_depth: int = 0
    adaptive_refinement_count: int = 0
    adaptive_budget_reached: bool = False

    def payload(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "continuation_method": self.continuation_method,
            "adaptive_refinement": {
                "depth": self.adaptive_refinement_depth,
                "inserted_sample_count": self.adaptive_refinement_count,
                "budget_reached": self.adaptive_budget_reached,
            },
            "branch_continuity": self.branch_continuity,
            "adaptive_step_suggested": self.adaptive_step_suggested,
            "continuous_motion_verified": self.continuous_motion_verified,
            "evaluated_sample_count": len(self.frames),
            "branch_jump_count": sum(frame.branch_jump for frame in self.frames),
            "singular_risk_count": sum(frame.singular_risk for frame in self.frames),
            "frames": [frame.payload() for frame in self.frames],
            "reason_codes": [
                "FINITE_SAMPLED_CONTINUATION_DIAGNOSTIC_ONLY",
                "FINITE_SAMPLES_DO_NOT_PROVE_CONTINUITY",
                "NO_ASSEMBLY_BRANCH_PROOF",
                "JACOBIAN_SVD_NOT_AVAILABLE_IN_FINITE_TRACE",
                "CONTINUOUS_MOTION_NOT_VERIFIED",
            ],
        }


def diagnose_high_r_continuation(
    run: HighRClosureResidualRun,
    *,
    branch_jump_factor: float = 4.0,
    minimum_jump_norm: float = 0.5,
) -> HighRContinuationDiagnostic:
    """Diagnose sampled branch behavior without upgrading verification state.

    Intermediate body poses are represented by three values per body (x, y,
    angle).  A corrector step is the distance from a constant-velocity
    predictor.  Thresholds are intentionally exposed in the output because
    they are heuristics, not a mathematical branch certificate.
    """

    if branch_jump_factor <= 1.0 or minimum_jump_norm <= 0.0:
        raise ValueError("continuation thresholds must be positive and jump factor > 1")

    vectors = [_sample_vector(sample.intermediate_poses) for sample in run.samples]
    steps = [0.0]
    for previous, current in zip(vectors, vectors[1:], strict=False):
        steps.append(_vector_distance(previous, current))
    positive_steps = [step for step in steps[1:] if step > 0.0]
    baseline = _median(positive_steps) if positive_steps else minimum_jump_norm
    jump_threshold = max(minimum_jump_norm, baseline * branch_jump_factor)

    frames: list[HighRContinuationFrame] = []
    for index, sample in enumerate(run.samples):
        if index == 0:
            predictor = corrector = 0.0
        elif index == 1:
            predictor = _vector_distance(vectors[0], vectors[1])
            corrector = predictor
        else:
            velocity = _vector_difference(vectors[index - 1], vectors[index - 2])
            predicted = _vector_add(vectors[index - 1], velocity)
            predictor = _vector_distance(vectors[index - 1], predicted)
            corrector = _vector_distance(vectors[index], predicted)

        branch_jump = bool(index > 0 and corrector > jump_threshold)
        singular_risk = bool(
            not sample.solver_success
            or sample.maximum_joint_residual > run.closure_tolerance * 10.0
            or branch_jump
        )
        reasons: list[str] = []
        if not sample.solver_success:
            reasons.append("CORRECTOR_NOT_CONVERGED")
        if sample.maximum_joint_residual > run.closure_tolerance:
            reasons.append("CLOSURE_RESIDUAL_ABOVE_TOLERANCE")
        if branch_jump:
            reasons.append("POSSIBLE_BRANCH_JUMP")
        if singular_risk:
            reasons.append("SINGULAR_OR_ILL_CONDITIONED_RISK")
        reasons.append("JACOBIAN_SVD_NOT_AVAILABLE_IN_FINITE_TRACE")
        frames.append(
            HighRContinuationFrame(
                index=index,
                motion_parameter=sample.motion_parameter,
                predictor_step_norm=predictor,
                corrector_step_norm=corrector,
                maximum_joint_residual=sample.maximum_joint_residual,
                solver_success=sample.solver_success,
                branch_jump=branch_jump,
                singular_risk=singular_risk,
                reason_codes=tuple(reasons),
            )
        )

    has_failures = any(not frame.solver_success for frame in frames)
    has_jumps = any(frame.branch_jump for frame in frames)
    if has_failures:
        continuity = "CORRECTOR_NOT_CONVERGED"
    elif has_jumps:
        continuity = "POSSIBLE_BRANCH_JUMP"
    else:
        continuity = "SAMPLED_SINGLE_BRANCH"
    return HighRContinuationDiagnostic(
        frames=tuple(frames),
        branch_continuity=continuity,
        adaptive_step_suggested=bool(has_failures or has_jumps),
        continuation_method=getattr(
            run, "continuation_method", "FINITE_PREVIOUS_POSE_LEAST_SQUARES"
        ),
        adaptive_refinement_depth=getattr(run, "adaptive_refinement_depth", 0),
        adaptive_refinement_count=getattr(run, "adaptive_refinement_count", 0),
        adaptive_budget_reached=getattr(run, "adaptive_budget_reached", False),
    )


def _sample_vector(poses: Sequence[tuple[str, Any]]) -> tuple[float, ...]:
    values: list[float] = []
    for _body_id, pose in poses:
        values.extend((float(pose.x), float(pose.y), float(pose.angle_rad)))
    return tuple(values)


def _vector_difference(first: Sequence[float], second: Sequence[float]) -> tuple[float, ...]:
    return tuple(
        _angle_delta(a, b) if index % 3 == 2 else a - b
        for index, (a, b) in enumerate(zip(first, second, strict=True))
    )


def _vector_add(first: Sequence[float], second: Sequence[float]) -> tuple[float, ...]:
    return tuple(a + b for a, b in zip(first, second, strict=True))


def _vector_distance(first: Sequence[float], second: Sequence[float]) -> float:
    return hypot(
        *(
            _angle_delta(a, b) if index % 3 == 2 else a - b
            for index, (a, b) in enumerate(zip(first, second, strict=True))
        )
    )


def _angle_delta(first: float, second: float) -> float:
    return atan2(sin(first - second), cos(first - second))


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2.0
