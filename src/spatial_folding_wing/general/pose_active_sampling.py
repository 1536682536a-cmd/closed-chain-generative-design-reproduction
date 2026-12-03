"""Uncertainty-aware pose acquisition for exact finite geometry evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isfinite
from typing import Any

import numpy as np


def physics_conditioned_pose_features(
    motion_parameter: float,
    context: Sequence[float],
    *,
    harmonic_count: int = 4,
    rbf_count: int = 7,
    rbf_width: float = 0.16,
) -> np.ndarray:
    """Encode one pose with smooth motion and local-risk basis functions.

    The map is deliberately label-free: it uses only the normalized motion
    parameter and a candidate's static geometry/topology context.  Fourier
    terms represent smooth periodic/turning effects while Gaussian RBF terms
    give the learner local resolution near predeclared motion locations.  The
    first derivatives of both bases provide a cheap kinematic-rate proxy; they
    are not a substitute for an exact Jacobian or collision evaluation.
    """

    if not isfinite(float(motion_parameter)) or not 0.0 <= float(motion_parameter) <= 1.0:
        raise ValueError("motion parameter must be finite and in [0, 1]")
    if (
        isinstance(harmonic_count, bool)
        or not isinstance(harmonic_count, int)
        or harmonic_count < 1
    ):
        raise ValueError("harmonic count must be a positive integer")
    if isinstance(rbf_count, bool) or not isinstance(rbf_count, int) or rbf_count < 2:
        raise ValueError("rbf count must be an integer >= 2")
    if not isfinite(float(rbf_width)) or float(rbf_width) <= 0.0:
        raise ValueError("rbf width must be positive and finite")
    values = np.asarray(context, dtype=float)
    if values.ndim != 1 or values.size < 1 or not np.isfinite(values).all():
        raise ValueError("context must be a non-empty finite vector")

    t = float(motion_parameter)
    tau = 2.0 * np.pi * t
    harmonics = np.arange(1, harmonic_count + 1, dtype=float)
    sine = np.sin(harmonics * tau)
    cosine = np.cos(harmonics * tau)
    sine_rate = harmonics * 2.0 * np.pi * cosine
    cosine_rate = -harmonics * 2.0 * np.pi * sine

    centers = np.linspace(0.0, 1.0, rbf_count, dtype=float)
    scaled = (t - centers) / float(rbf_width)
    rbf = np.exp(-0.5 * scaled**2)
    rbf_rate = -(scaled / float(rbf_width)) * rbf

    # Boundary and turning terms are useful when the dangerous region is
    # localized near an endpoint or when the motion changes rapidly there.
    pose = np.concatenate(
        (
            np.asarray((t, t * t, t * t * t, t * (1.0 - t), 1.0), dtype=float),
            sine,
            cosine,
            rbf,
            np.abs(sine_rate),
            np.abs(cosine_rate),
            np.abs(rbf_rate),
        )
    )
    # The full candidate vector remains a linear input.  Interactions use a
    # fixed five-value summary to avoid a quadratic feature explosion when
    # dense SDF/coordinate context is present in every candidate.
    context_summary = np.asarray(
        (
            float(np.mean(values)),
            float(np.std(values, ddof=0)),
            float(np.min(values)),
            float(np.max(values)),
            float(np.linalg.norm(values) / np.sqrt(values.size)),
        ),
        dtype=float,
    )
    features = np.concatenate((pose, values, context_summary, np.outer(pose, context_summary).ravel()))
    if not np.isfinite(features).all():
        raise ValueError("physics-conditioned pose features must be finite")
    return features


@dataclass(frozen=True, slots=True)
class PoseAcquisitionCandidate:
    pose_id: str
    motion_parameter: float
    predicted_minimum_gap: float
    predictive_uncertainty: float
    predicted_gap_rate: float
    predicted_jacobian_singular_value: float


@dataclass(frozen=True, slots=True)
class PoseAcquisitionResult:
    status: str
    ranked_batch: tuple[dict[str, Any], ...]
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verification_authority": "RANKING_HINT_ONLY",
            "ranked_batch": [dict(item) for item in self.ranked_batch],
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True, slots=True)
class GroupedPoseFold:
    fit_indices: tuple[int, ...]
    calibration_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    fit_groups: tuple[str, ...]
    calibration_groups: tuple[str, ...]
    test_groups: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CalibratedPosePrediction:
    mean: tuple[float, ...]
    raw_uncertainty: tuple[float, ...]
    calibrated_radius: tuple[float, ...]


def group_isolated_pose_folds(
    provenance_groups: Sequence[str],
    *,
    seed: int = 0,
    calibration_group_count: int = 1,
) -> tuple[GroupedPoseFold, ...]:
    """Create leave-one-group-out folds with a separate calibration group.

    Every pose belonging to one candidate/search provenance group stays on one
    side of a fold.  The split is derived from group IDs only and never labels.
    """

    groups = tuple(str(value) for value in provenance_groups)
    if len(groups) < 3 or any(not value for value in groups):
        raise ValueError("at least three non-empty grouped pose rows are required")
    unique = tuple(sorted(set(groups)))
    if len(unique) < 3:
        raise ValueError("at least three independent candidate groups are required")
    if (
        isinstance(calibration_group_count, bool)
        or not isinstance(calibration_group_count, int)
        or not 1 <= calibration_group_count <= len(unique) - 2
    ):
        raise ValueError("calibration group count must leave fit and test groups")
    ordered = tuple(
        sorted(
            unique,
            key=lambda group: (sha256(f"{seed}:{group}".encode()).digest(), group),
        )
    )
    folds = []
    for test_offset, test_group in enumerate(ordered):
        calibration_groups = tuple(
            ordered[(test_offset + offset) % len(ordered)]
            for offset in range(1, calibration_group_count + 1)
        )
        fit_groups = tuple(
            group
            for group in ordered
            if group != test_group and group not in set(calibration_groups)
        )
        fit_set = set(fit_groups)
        calibration_set = set(calibration_groups)
        folds.append(
            GroupedPoseFold(
                fit_indices=tuple(
                    index for index, group in enumerate(groups) if group in fit_set
                ),
                calibration_indices=tuple(
                    index
                    for index, group in enumerate(groups)
                    if group in calibration_set
                ),
                test_indices=tuple(
                    index for index, group in enumerate(groups) if group == test_group
                ),
                fit_groups=fit_groups,
                calibration_groups=calibration_groups,
                test_groups=(test_group,),
            )
        )
    return tuple(folds)


class CalibratedPoseBootstrapEnsemble:
    """Train-only scaled ridge ensemble with group-bootstrap uncertainty.

    Calibration uses a disjoint group set and a group-level maximum normalized
    residual.  It is a finite-data ranking model, not collision-safety evidence.
    """

    def __init__(self, *, n_estimators: int = 64, alpha: float = 1e-3, seed: int = 0) -> None:
        if (
            isinstance(n_estimators, bool)
            or not isinstance(n_estimators, int)
            or n_estimators < 2
        ):
            raise ValueError("n_estimators must be an integer >= 2")
        if not isfinite(float(alpha)) or alpha < 0.0:
            raise ValueError("alpha must be finite and non-negative")
        self.n_estimators = n_estimators
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.fit_groups_: tuple[str, ...] = ()
        self.calibration_groups_: tuple[str, ...] = ()
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._coefficients: np.ndarray | None = None
        self._uncertainty_floor: float | None = None
        self._calibration_multiplier: float | None = None

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        groups: Sequence[str],
    ) -> CalibratedPoseBootstrapEnsemble:
        x, y, aligned_groups = _pose_training_arrays(features, targets, groups)
        unique_groups = tuple(sorted(set(aligned_groups)))
        self.fit_groups_ = unique_groups
        self.calibration_groups_ = ()
        self._mean = x.mean(axis=0)
        raw_scale = x.std(axis=0, ddof=0)
        self._scale = np.where(raw_scale > 1e-12, raw_scale, 1.0)
        normalized = (x - self._mean) / self._scale
        generator = np.random.default_rng(self.seed)
        penalty = np.eye(normalized.shape[1] + 1)
        penalty[0, 0] = 0.0
        coefficients = []
        group_rows = {
            group: np.flatnonzero(np.asarray(aligned_groups) == group)
            for group in unique_groups
        }
        for _ in range(self.n_estimators):
            sampled_groups = generator.choice(unique_groups, len(unique_groups), replace=True)
            sampled_rows = np.concatenate([group_rows[str(group)] for group in sampled_groups])
            design = np.column_stack((np.ones(sampled_rows.size), normalized[sampled_rows]))
            normal_matrix = design.T @ design + self.alpha * penalty
            right_hand = design.T @ y[sampled_rows]
            # The default positive ridge penalty makes the normal system
            # solvable directly and avoids a costly SVD for every bootstrap
            # member.  Preserve the zero-penalty API with a pseudoinverse.
            if self.alpha > 0.0:
                try:
                    coefficients.append(np.linalg.solve(normal_matrix, right_hand))
                except np.linalg.LinAlgError:
                    coefficients.append(np.linalg.pinv(normal_matrix) @ right_hand)
            else:
                coefficients.append(np.linalg.pinv(normal_matrix) @ right_hand)
        self._coefficients = np.vstack(coefficients)
        self._uncertainty_floor = max(float(np.std(y, ddof=0)) * 1e-3, 1e-9)
        self._calibration_multiplier = None
        return self

    def calibrate(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        groups: Sequence[str],
        coverage: float = 0.9,
    ) -> CalibratedPoseBootstrapEnsemble:
        if self._coefficients is None or self._uncertainty_floor is None:
            raise ValueError("ensemble must be fitted before calibration")
        if not isfinite(float(coverage)) or not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be strictly between zero and one")
        x, y, aligned_groups = _pose_training_arrays(features, targets, groups)
        calibration_groups = tuple(sorted(set(aligned_groups)))
        if set(calibration_groups) & set(self.fit_groups_):
            raise ValueError("fit and calibration groups must be disjoint")
        mean, spread = self._raw_predict(x)
        scale = np.maximum(spread, self._uncertainty_floor)
        scores = np.abs(y - mean) / scale
        group_scores = np.asarray(
            [
                float(np.max(scores[np.asarray(aligned_groups) == group]))
                for group in calibration_groups
            ]
        )
        conformal_rank = ceil((len(group_scores) + 1) * coverage)
        if conformal_rank > len(group_scores):
            raise ValueError(
                "insufficient independent calibration groups for nominal coverage"
            )
        order = conformal_rank - 1
        self._calibration_multiplier = float(np.sort(group_scores)[order])
        self.calibration_groups_ = calibration_groups
        return self

    def predict(self, features: Sequence[Sequence[float]]) -> CalibratedPosePrediction:
        if self._calibration_multiplier is None or self._uncertainty_floor is None:
            raise ValueError("ensemble must be calibrated before prediction")
        x = np.asarray(features, dtype=float)
        mean, spread = self._raw_predict(x)
        radius = self._calibration_multiplier * np.maximum(spread, self._uncertainty_floor)
        return CalibratedPosePrediction(
            tuple(map(float, mean)), tuple(map(float, spread)), tuple(map(float, radius))
        )

    def _raw_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._coefficients is None or self._mean is None or self._scale is None:
            raise ValueError("ensemble must be fitted before prediction")
        values = np.asarray(x, dtype=float)
        if (
            values.ndim != 2
            or values.shape[1] != self._mean.shape[0]
            or not np.isfinite(values).all()
        ):
            raise ValueError("prediction features must be an aligned finite matrix")
        design = np.column_stack(
            (np.ones(values.shape[0]), (values - self._mean) / self._scale)
        )
        members = design @ self._coefficients.T
        return members.mean(axis=1), members.std(axis=1, ddof=0)


def _pose_training_arrays(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    groups: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    aligned_groups = tuple(str(value) for value in groups)
    if (
        x.ndim != 2
        or x.shape[0] < 2
        or x.shape[1] < 1
        or y.shape != (x.shape[0],)
        or len(aligned_groups) != x.shape[0]
        or any(not value for value in aligned_groups)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("pose features, targets, and groups must be aligned and finite")
    return x, y, aligned_groups


def rank_high_value_poses(
    candidates: tuple[PoseAcquisitionCandidate, ...],
    *,
    evaluated_pose_ids: tuple[str, ...] = (),
    batch_size: int,
    uncertainty_weight: float = 1.0,
    clearance_weight: float = 1.0,
    gap_rate_weight: float = 1.0,
    singularity_weight: float = 1.0,
) -> PoseAcquisitionResult:
    """Rank poses using four cheap predictive signals, never exact labels.

    The caller must obtain predictions without evaluating the exact collision
    label at the same pose.  Returned scores only choose where to run the
    authoritative closure and geometry algorithms next.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    weights = (
        uncertainty_weight,
        clearance_weight,
        gap_rate_weight,
        singularity_weight,
    )
    if any(not isfinite(value) or value < 0.0 for value in weights) or sum(weights) <= 0.0:
        raise ValueError("acquisition weights must be finite, non-negative, and non-zero")
    evaluated = set(evaluated_pose_ids)
    if len(evaluated) != len(evaluated_pose_ids):
        raise ValueError("evaluated_pose_ids must be unique")
    remaining = [item for item in candidates if item.pose_id not in evaluated]
    if len({item.pose_id for item in candidates}) != len(candidates):
        raise ValueError("candidate pose identifiers must be unique")
    for item in candidates:
        values = (
            item.motion_parameter,
            item.predicted_minimum_gap,
            item.predictive_uncertainty,
            item.predicted_gap_rate,
            item.predicted_jacobian_singular_value,
        )
        if any(not isfinite(value) for value in values):
            raise ValueError("all pose acquisition signals must be finite")
        if item.predictive_uncertainty < 0.0 or item.predicted_jacobian_singular_value < 0.0:
            raise ValueError("uncertainty and singular values must be non-negative")
    if not remaining:
        return PoseAcquisitionResult(
            "NO_UNEVALUATED_POSES", (), ("EXACT_VALIDATION_STILL_REQUIRED",)
        )

    clearance = _normalise([item.predicted_minimum_gap for item in remaining], invert=True)
    uncertainty = _normalise([item.predictive_uncertainty for item in remaining])
    gap_rate = _normalise([abs(item.predicted_gap_rate) for item in remaining])
    singularity = _normalise(
        [item.predicted_jacobian_singular_value for item in remaining], invert=True
    )
    ranked = []
    for index, item in enumerate(remaining):
        components = {
            "clearance_risk": clearance[index],
            "uncertainty": uncertainty[index],
            "gap_rate": gap_rate[index],
            "singularity_risk": singularity[index],
        }
        score = (
            clearance_weight * components["clearance_risk"]
            + uncertainty_weight * components["uncertainty"]
            + gap_rate_weight * components["gap_rate"]
            + singularity_weight * components["singularity_risk"]
        ) / sum(weights)
        ranked.append(
            {
                "pose_id": item.pose_id,
                "motion_parameter": item.motion_parameter,
                "acquisition_score": score,
                "components": components,
                "exact_geometry_evaluated": False,
                "safety": "NOT_EVALUATED",
            }
        )
    ranked.sort(
        key=lambda item: (
            -float(item["acquisition_score"]),
            float(item["motion_parameter"]),
            str(item["pose_id"]),
        )
    )
    return PoseAcquisitionResult(
        "RANKING_HINT_ONLY",
        tuple(ranked[: min(batch_size, len(ranked))]),
        (
            "PREDICTED_CLEARANCE_UNCERTAINTY_GAP_RATE_AND_JACOBIAN_RANKING",
            "EXACT_CLOSED_CHAIN_AND_GEOMETRY_VALIDATION_REQUIRED",
        ),
    )


def evaluate_pose_selection(
    selected_pose_ids: tuple[str, ...],
    exact_minimum_gaps: dict[str, float],
    *,
    danger_threshold: float,
) -> dict[str, Any]:
    """Score a frozen selection against exact labels without changing it."""

    if not isfinite(danger_threshold) or danger_threshold < 0.0:
        raise ValueError("danger_threshold must be finite and non-negative")
    if len(set(selected_pose_ids)) != len(selected_pose_ids):
        raise ValueError("selected_pose_ids must be unique")
    if any(not isfinite(value) or value < 0.0 for value in exact_minimum_gaps.values()):
        raise ValueError("exact gaps must be finite and non-negative")
    dangerous = {key for key, value in exact_minimum_gaps.items() if value < danger_threshold}
    recovered = dangerous.intersection(selected_pose_ids)
    return {
        "status": "POST_SELECTION_EXACT_AUDIT",
        "dense_pose_count": len(exact_minimum_gaps),
        "selected_pose_count": len(selected_pose_ids),
        "exact_evaluation_reduction_fraction": (
            1.0 - len(selected_pose_ids) / len(exact_minimum_gaps)
            if exact_minimum_gaps
            else 0.0
        ),
        "dangerous_pose_count": len(dangerous),
        "dangerous_pose_recovered_count": len(recovered),
        "dangerous_pose_recall": (len(recovered) / len(dangerous) if dangerous else None),
        "claim_boundary": "FINITE_REFERENCE_GRID_ONLY_NOT_CONTINUOUS_SAFETY",
    }


def select_hybrid_learned_pose_indices(
    *,
    motion_parameters: Sequence[float],
    predicted_mean: Sequence[float],
    calibrated_radius: Sequence[float],
    budget: int,
    anchor_fraction: float = 0.5,
) -> tuple[int, ...]:
    """Blend deterministic domain coverage with learned risk ranking.

    The selector consumes predictions only.  Exact unqueried pose labels are
    deliberately absent from its interface, so they cannot affect selection.
    """

    parameters = np.asarray(motion_parameters, dtype=float)
    mean = np.asarray(predicted_mean, dtype=float)
    radius = np.asarray(calibrated_radius, dtype=float)
    if (
        parameters.ndim != 1
        or mean.shape != parameters.shape
        or radius.shape != parameters.shape
        or parameters.size < 1
        or not np.isfinite(parameters).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(radius).all()
        or np.any(radius < 0.0)
        or np.any(np.diff(parameters) <= 0.0)
    ):
        raise ValueError("hybrid pose prediction arrays must be aligned and finite")
    if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= len(mean):
        raise ValueError("budget must be within the pose count")
    if not isfinite(anchor_fraction) or not 0.0 <= anchor_fraction <= 1.0:
        raise ValueError("anchor fraction must be between zero and one")
    if budget == 1:
        return (int(np.argmin(mean - radius)),)
    anchor_count = min(budget, max(2, int(round(budget * anchor_fraction))))
    anchors = {
        index * (len(mean) - 1) // (anchor_count - 1) for index in range(anchor_count)
    }
    lower_bound = mean - radius
    rate = np.abs(np.gradient(mean, parameters))
    clearance_risk = np.asarray(_normalise(lower_bound.tolist(), invert=True))
    uncertainty_risk = np.asarray(_normalise(radius.tolist()))
    rate_risk = np.asarray(_normalise(rate.tolist()))
    score = clearance_risk + uncertainty_risk + rate_risk
    ranked = sorted(
        (index for index in range(len(mean)) if index not in anchors),
        key=lambda index: (-float(score[index]), float(parameters[index]), index),
    )
    selected = set(anchors)
    selected.update(ranked[: budget - len(selected)])
    return tuple(sorted(selected))


def _normalise(values: list[float], *, invert: bool = False) -> list[float]:
    low, high = min(values), max(values)
    if high == low:
        return [0.0 for _ in values]
    scaled = [(value - low) / (high - low) for value in values]
    return [1.0 - value for value in scaled] if invert else scaled
