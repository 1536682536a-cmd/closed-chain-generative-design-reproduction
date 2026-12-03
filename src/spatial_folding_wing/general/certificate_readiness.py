"""Finite diagnostics for ranking candidates by certificate readiness.

This module does not alter the authoritative dimensional-search ordering and
does not issue an interval, branch, speed, or collision certificate.  It
computes deterministic hints from an already sampled closed-chain trace so a
caller can decide which candidates may be cheaper to send to an independent
interval prover next.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, inf, isfinite, sqrt
from typing import Any

from .mechanism_generated import (
    MechanismGeneratedClosureRun,
    MechanismGeneratedMotionDiagnostic,
)


@dataclass(frozen=True, slots=True)
class CertificateReadinessDiagnostic:
    """One candidate's finite, non-authoritative proof-readiness hints."""

    candidate_id: str
    status: str
    proof_status: str
    verification_authority: str
    hard_collision_violation_count: int
    authoritative_rank: int
    finite_sample_count: int
    all_samples_numerically_closed: bool
    maximum_sampled_state_rate: float | None
    minimum_sampled_jacobian_singular_value: float | None
    closure_parameter_derivative_bound: float | None
    sampled_implicit_solution_rate_bound: float | None
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "proof_status": self.proof_status,
            "verification_authority": self.verification_authority,
            "hard_collision_violation_count": self.hard_collision_violation_count,
            "authoritative_rank": self.authoritative_rank,
            "finite_sample_count": self.finite_sample_count,
            "all_samples_numerically_closed": self.all_samples_numerically_closed,
            "maximum_sampled_state_rate": self.maximum_sampled_state_rate,
            "minimum_sampled_jacobian_singular_value": (
                self.minimum_sampled_jacobian_singular_value
            ),
            "closure_parameter_derivative_bound": (
                self.closure_parameter_derivative_bound
            ),
            "sampled_implicit_solution_rate_bound": (
                self.sampled_implicit_solution_rate_bound
            ),
            "continuous_branch": "NOT_PROVEN",
            "continuous_collision_safety": "NOT_PROVEN",
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True, slots=True)
class CertificateReadinessRanking:
    """A separate hint ranking which never replaces the authoritative order."""

    status: str
    ranked_candidates: tuple[CertificateReadinessDiagnostic, ...]
    authoritative_ranking_replaced: bool
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verification_authority": "CERTIFICATE_READINESS_RANKING_HINT_ONLY",
            "authoritative_ranking_replaced": self.authoritative_ranking_replaced,
            "ranked_candidates": [item.payload() for item in self.ranked_candidates],
            "continuous_safety": "NOT_PROVEN",
            "reason_codes": list(self.reason_codes),
        }


def diagnose_certificate_readiness(
    candidate_id: str,
    run: MechanismGeneratedClosureRun,
    motion_diagnostic: MechanismGeneratedMotionDiagnostic,
    *,
    hard_collision_violation_count: int,
    authoritative_rank: int,
) -> CertificateReadinessDiagnostic:
    """Compute finite conditioning/rate hints for one sampled candidate.

    The implicit-function quantity uses the minimum *sampled* Jacobian value,
    not an interval lower bound.  It is consequently a prioritisation hint
    only and cannot be passed to a continuous safety gate as a certificate.
    """

    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("candidate_id must be a non-empty string")
    if (
        not isinstance(hard_collision_violation_count, int)
        or isinstance(hard_collision_violation_count, bool)
        or hard_collision_violation_count < 0
    ):
        raise ValueError("hard_collision_violation_count must be non-negative")
    if (
        not isinstance(authoritative_rank, int)
        or isinstance(authoritative_rank, bool)
        or authoritative_rank < 0
    ):
        raise ValueError("authoritative_rank must be non-negative")

    samples = tuple(run.samples)
    parameters = tuple(float(sample.motion_parameter) for sample in samples)
    if len(samples) < 2 or any(not isfinite(value) for value in parameters) or any(
        end <= start for start, end in zip(parameters[:-1], parameters[1:], strict=True)
    ):
        return _unavailable(
            candidate_id,
            hard_collision_violation_count,
            authoritative_rank,
            len(samples),
            "FINITE_TRACE_PARAMETERS_INVALID",
        )

    body_order = tuple(body_id for body_id in run.seed.body_ids if body_id not in {"G", "W"})
    states: list[tuple[float, ...]] = []
    try:
        for sample in samples:
            intermediate = dict(sample.intermediate_poses)
            if set(intermediate) != set(body_order):
                raise ValueError
            state = [
                float(sample.moving_pose.x),
                float(sample.moving_pose.y),
                float(sample.moving_pose.angle_rad),
            ]
            for body_id in body_order:
                pose = intermediate[body_id]
                state.extend((float(pose.x), float(pose.y), float(pose.angle_rad)))
            if any(not isfinite(value) for value in state):
                raise ValueError
            states.append(tuple(state))
    except (AttributeError, TypeError, ValueError):
        return _unavailable(
            candidate_id,
            hard_collision_violation_count,
            authoritative_rank,
            len(samples),
            "FINITE_TRACE_STATE_LAYOUT_INVALID",
        )

    state_rates = [
        sqrt(sum((right - left) ** 2 for left, right in zip(first, second, strict=True)))
        / (end - start)
        for first, second, start, end in zip(
            states[:-1], states[1:], parameters[:-1], parameters[1:], strict=True
        )
    ]
    angular_rates = [
        abs(second[2] - first[2]) / (end - start)
        for first, second, start, end in zip(
            states[:-1], states[1:], parameters[:-1], parameters[1:], strict=True
        )
    ]
    maximum_state_rate = max(state_rates)
    maximum_angular_rate = max(angular_rates)

    diagnostics = tuple(motion_diagnostic.sample_diagnostics)
    if len(diagnostics) != len(samples) or any(
        item.sample_index != index
        or item.motion_parameter != parameters[index]
        or not isfinite(item.minimum_jacobian_singular_value)
        or item.minimum_jacobian_singular_value < 0.0
        for index, item in enumerate(diagnostics)
    ):
        return _unavailable(
            candidate_id,
            hard_collision_violation_count,
            authoritative_rank,
            len(samples),
            "FINITE_JACOBIAN_DIAGNOSTIC_MISMATCH",
        )
    minimum_sigma = min(item.minimum_jacobian_singular_value for item in diagnostics)

    per_joint_derivatives: list[float] = []
    try:
        for joint in run.seed.joints:
            magnitude = 0.0
            if joint.body_i == "W":
                magnitude += hypot(*joint.local_anchor_i) * maximum_angular_rate
            if joint.body_j == "W":
                magnitude += hypot(*joint.local_anchor_j) * maximum_angular_rate
            if not isfinite(magnitude):
                raise ValueError
            per_joint_derivatives.append(magnitude)
    except (AttributeError, TypeError, ValueError):
        return _unavailable(
            candidate_id,
            hard_collision_violation_count,
            authoritative_rank,
            len(samples),
            "SEED_JOINT_GEOMETRY_INVALID",
        )
    parameter_derivative = sqrt(sum(value * value for value in per_joint_derivatives))
    implicit_bound = parameter_derivative / minimum_sigma if minimum_sigma > 0.0 else None
    all_closed = all(
        bool(sample.solver_success)
        and isfinite(float(sample.maximum_joint_residual))
        and float(sample.maximum_joint_residual) <= float(run.closure_tolerance)
        for sample in samples
    )
    reasons = [
        "FINITE_TRACE_CERTIFICATE_READINESS_ONLY",
        "SAMPLED_JACOBIAN_IS_NOT_AN_INTERVAL_LOWER_BOUND",
        "AUTHORITATIVE_LEXICOGRAPHIC_RANKING_UNCHANGED",
        "CONTINUOUS_BRANCH_AND_COLLISION_SAFETY_NOT_PROVEN",
    ]
    if not all_closed:
        reasons.append("FINITE_CLOSURE_SAMPLE_UNRESOLVED")
    if implicit_bound is None:
        reasons.append("SAMPLED_IMPLICIT_RATE_BOUND_UNAVAILABLE")
    return CertificateReadinessDiagnostic(
        candidate_id,
        "RANKING_HINT_ONLY",
        "NOT_PROVEN",
        "CERTIFICATE_READINESS_RANKING_HINT_ONLY",
        hard_collision_violation_count,
        authoritative_rank,
        len(samples),
        all_closed,
        maximum_state_rate,
        minimum_sigma,
        parameter_derivative,
        implicit_bound,
        tuple(reasons),
    )


def rank_certificate_readiness(
    diagnostics: Sequence[CertificateReadinessDiagnostic],
) -> CertificateReadinessRanking:
    """Rank proof-readiness hints while preserving hard-collision priority."""

    items = tuple(diagnostics)
    if len({item.candidate_id for item in items}) != len(items):
        raise ValueError("candidate identifiers must be unique")
    ranked = tuple(sorted(items, key=_readiness_key))
    return CertificateReadinessRanking(
        "RANKING_HINT_ONLY",
        ranked,
        False,
        (
            "HARD_COLLISION_VIOLATION_COUNT_PRECEDES_READINESS_HINTS",
            "READINESS_ORDER_IS_SEPARATE_FROM_AUTHORITATIVE_LEXICOGRAPHIC_ORDER",
            "FINITE_DIAGNOSTICS_REQUIRE_INDEPENDENT_INTERVAL_CERTIFICATION",
        ),
    )


def _readiness_key(item: CertificateReadinessDiagnostic) -> tuple[Any, ...]:
    return (
        item.hard_collision_violation_count,
        item.status != "RANKING_HINT_ONLY",
        not item.all_samples_numerically_closed,
        _or_inf(item.sampled_implicit_solution_rate_bound),
        _or_inf(item.maximum_sampled_state_rate),
        -(
            item.minimum_sampled_jacobian_singular_value
            if item.minimum_sampled_jacobian_singular_value is not None
            else 0.0
        ),
        item.authoritative_rank,
        item.candidate_id,
    )


def _or_inf(value: float | None) -> float:
    return value if value is not None and isfinite(value) else inf


def _unavailable(
    candidate_id: str,
    collision_count: int,
    authoritative_rank: int,
    sample_count: int,
    reason: str,
) -> CertificateReadinessDiagnostic:
    return CertificateReadinessDiagnostic(
        candidate_id,
        "UNAVAILABLE",
        "NOT_PROVEN",
        "CERTIFICATE_READINESS_RANKING_HINT_ONLY",
        collision_count,
        authoritative_rank,
        sample_count,
        False,
        None,
        None,
        None,
        None,
        (
            reason,
            "AUTHORITATIVE_LEXICOGRAPHIC_RANKING_UNCHANGED",
            "CONTINUOUS_BRANCH_AND_COLLISION_SAFETY_NOT_PROVEN",
        ),
    )
