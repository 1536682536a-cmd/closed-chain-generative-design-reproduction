"""Pose-conditioned conservative risk field for finite-grid acquisition.

This module deliberately exposes ranking evidence only.  Its Lipschitz envelope
is an empirical acquisition bound and is never a continuous collision
certificate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class RiskFieldPrediction:
    mean: tuple[float, ...]
    radius: tuple[float, ...]
    lower_bound: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CDPRFPrediction:
    """Distributional finite-grid prediction returned by :class:`CDPRF`.

    The quantiles and probabilities are acquisition signals only.  They do
    not certify a continuous motion interval or replace exact geometry.
    ``q05`` is conservatively widened after conformal calibration; therefore
    it is also a useful lower-risk signal for ranking candidate poses.
    """

    q05: tuple[float, ...]
    q50: tuple[float, ...]
    q95: tuple[float, ...]
    danger_probability: tuple[float, ...]
    calibrated_radius: tuple[float, ...]
    verification_authority: str = "RANKING_HINT_ONLY"

    def payload(self) -> dict[str, object]:
        """Return an auditable, JSON-friendly finite-grid prediction payload."""

        return {
            "q05": list(self.q05),
            "q50": list(self.q50),
            "q95": list(self.q95),
            "danger_probability": list(self.danger_probability),
            "calibrated_radius": list(self.calibrated_radius),
            "verification_authority": self.verification_authority,
            "claim_boundary": "FINITE_REFERENCE_GRID_ONLY_NOT_CONTINUOUS_SAFETY",
        }


class ConformalDistributionalRiskField:
    """Small, dependency-free CD-PRF prototype for finite pose grids.

    A ridge location model is combined with an empirical signed residual
    distribution.  An *independent* calibration split supplies a split-
    conformal additive radius, while its residuals provide a calibrated
    empirical probability of falling below ``danger_threshold``.  Group IDs
    are optional for backwards compatibility, but when supplied they are
    checked so fit and calibration ledgers cannot overlap.
    """

    def __init__(
        self,
        *,
        alpha: float = 1e-3,
        danger_threshold: float = 0.0,
        lipschitz: float = 1.0,
    ) -> None:
        values = (alpha, danger_threshold, lipschitz)
        if any(not isfinite(float(value)) for value in values):
            raise ValueError("CD-PRF parameters must be finite")
        if alpha < 0.0 or danger_threshold < 0.0 or lipschitz < 0.0:
            raise ValueError("alpha, danger threshold, and lipschitz must be non-negative")
        self.alpha = float(alpha)
        self.danger_threshold = float(danger_threshold)
        self.lipschitz = float(lipschitz)
        self.fit_groups_: tuple[str, ...] = ()
        self.calibration_groups_: tuple[str, ...] = ()
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._center_offset = 0.0
        self._base_q05 = 0.0
        self._base_q95 = 0.0
        self._fit_residuals = np.empty(0, dtype=float)
        self._calibration_residuals: np.ndarray | None = None
        self._conformal_radius = 0.0
        self.coverage_: float | None = None
        self.calibration_row_count_: int = 0
        self.calibration_data_hash_: str | None = None
        self._fit_data_hash: str | None = None
        self.calibration_independence_proven_: bool = False

    def fit(
        self,
        features: Sequence[Sequence[float]],
        gaps: Sequence[float],
        *,
        groups: Sequence[str] | None = None,
    ) -> ConformalDistributionalRiskField:
        x, y = _cdprf_arrays(features, gaps)
        self._fit_data_hash = _cdprf_data_hash(x, y)
        if groups is not None:
            aligned = _cdprf_groups(groups, x.shape[0])
            self.fit_groups_ = tuple(sorted(set(aligned)))
        else:
            self.fit_groups_ = ()
        self._mean = x.mean(axis=0)
        raw = x.std(axis=0, ddof=0)
        self._scale = np.where(raw > 1e-12, raw, 1.0)
        z = (x - self._mean) / self._scale
        design = np.column_stack((np.ones(len(z)), z))
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0.0
        system = design.T @ design + penalty
        try:
            self._coef = np.linalg.solve(system, design.T @ y)
        except np.linalg.LinAlgError:
            self._coef = np.linalg.pinv(system) @ design.T @ y
        raw_center = design @ self._coef
        self._center_offset = float(np.median(y - raw_center))
        residuals = y - (raw_center + self._center_offset)
        self._fit_residuals = np.asarray(residuals, dtype=float)
        self._base_q05 = float(np.quantile(residuals, 0.05, method="higher"))
        self._base_q95 = float(np.quantile(residuals, 0.95, method="higher"))
        self._calibration_residuals = None
        self.calibration_groups_ = ()
        self._conformal_radius = 0.0
        self.coverage_ = None
        self.calibration_row_count_ = 0
        self.calibration_data_hash_ = None
        self.calibration_independence_proven_ = False
        return self

    def calibrate(
        self,
        features: Sequence[Sequence[float]],
        gaps: Sequence[float],
        *,
        groups: Sequence[str] | None = None,
        coverage: float = 0.9,
    ) -> ConformalDistributionalRiskField:
        """Fit the finite-sample conformal radius on an independent split."""

        if self._coef is None:
            raise ValueError("CD-PRF must be fitted before calibration")
        if not isfinite(float(coverage)) or not 0.0 < coverage < 1.0:
            raise ValueError("coverage must lie strictly between 0 and 1")
        x, y = _cdprf_arrays(features, gaps)
        calibration_hash = _cdprf_data_hash(x, y)
        if self._fit_data_hash == calibration_hash:
            raise ValueError("fit and calibration data must be independent")
        if groups is None:
            aligned = tuple(f"calibration-{index}" for index in range(len(y)))
        else:
            aligned = _cdprf_groups(groups, len(y))
        calibration_groups = tuple(sorted(set(aligned)))
        if set(calibration_groups) & set(self.fit_groups_):
            raise ValueError("fit and calibration groups must be disjoint")
        center = self._predict_center(x)
        residuals = y - center
        # A symmetric score is valid for the empirical q05/q95 interval and
        # produces an additive conformal widening on either side.
        scores = np.maximum(self._base_q05 - residuals, residuals - self._base_q95)
        scores = np.maximum(scores, 0.0)
        rank = int(np.ceil((len(scores) + 1) * coverage))
        if rank > len(scores):
            raise ValueError("insufficient independent calibration rows for coverage")
        self._conformal_radius = float(np.sort(scores)[rank - 1])
        self._calibration_residuals = np.asarray(residuals, dtype=float)
        self.calibration_groups_ = calibration_groups
        self.coverage_ = float(coverage)
        self.calibration_row_count_ = len(y)
        self.calibration_data_hash_ = calibration_hash
        self.calibration_independence_proven_ = groups is not None
        return self

    def predict(
        self,
        features: Sequence[Sequence[float]],
        motion_parameters: Sequence[float],
        *,
        danger_threshold: float | None = None,
        queried_parameters: Sequence[float] = (),
        queried_gaps: Sequence[float] = (),
    ) -> CDPRFPrediction:
        if self._coef is None or self._mean is None or self._scale is None:
            raise ValueError("CD-PRF must be fitted before prediction")
        x = np.asarray(features, dtype=float)
        t = np.asarray(motion_parameters, dtype=float)
        if (
            x.ndim != 2
            or x.shape[0] != t.size
            or not np.isfinite(x).all()
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0.0)
        ):
            raise ValueError("features and motion parameters must be aligned and ordered")
        threshold = self.danger_threshold if danger_threshold is None else float(danger_threshold)
        if not isfinite(threshold) or threshold < 0.0:
            raise ValueError("danger threshold must be finite and non-negative")
        center = self._predict_center(x)
        radius = float(self._conformal_radius)
        q05 = center + self._base_q05 - radius
        q95 = center + self._base_q95 + radius
        residuals = self._calibration_residuals
        if residuals is None or residuals.size == 0:
            residuals = self._fit_residuals
        # Add-one smoothing prevents overconfident 0/1 probabilities on tiny
        # calibration sets while retaining monotonicity in the threshold.
        probability = (
            np.sum(residuals[:, None] < (threshold - center)[None, :], axis=0) + 0.5
        ) / (residuals.size + 1.0)
        qt = np.asarray(queried_parameters, dtype=float)
        qg = np.asarray(queried_gaps, dtype=float)
        if qt.size != qg.size or (
            qt.size and (not np.isfinite(qt).all() or not np.isfinite(qg).all())
        ):
            raise ValueError("queried parameters and gaps must be aligned finite arrays")
        if qt.size:
            envelope = np.max(qg[:, None] - self.lipschitz * np.abs(t[None, :] - qt[:, None]), axis=0)
            q05 = np.maximum(q05, envelope)
            # A queried dangerous gap is authoritative for that queried pose;
            # this still only affects finite-grid ranking and is never a proof.
            for parameter, gap in zip(qt, qg, strict=True):
                index = int(np.argmin(np.abs(t - parameter)))
                if np.isclose(t[index], parameter):
                    probability[index] = 1.0 if gap < threshold else 0.0
        q50 = center
        q05 = np.minimum(q05, q50)
        q95 = np.maximum(q95, q50)
        return CDPRFPrediction(
            tuple(map(float, q05)),
            tuple(map(float, q50)),
            tuple(map(float, q95)),
            tuple(map(float, np.clip(probability, 0.0, 1.0))),
            tuple(float(radius) for _ in center),
        )

    def acquire(
        self,
        prediction: CDPRFPrediction,
        motion_parameters: Sequence[float],
        *,
        budget: int,
        danger_threshold: float | None = None,
    ) -> tuple[int, ...]:
        t = np.asarray(motion_parameters, dtype=float)
        n = t.size
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or not 1 <= budget <= n
            or n < 1
            or np.any(np.diff(t) <= 0.0)
            or len(prediction.q05) != n
            or len(prediction.q50) != n
            or len(prediction.q95) != n
            or len(prediction.danger_probability) != n
            or len(prediction.calibrated_radius) != n
        ):
            raise ValueError("invalid CD-PRF acquisition inputs")
        threshold = self.danger_threshold if danger_threshold is None else float(danger_threshold)
        if not isfinite(threshold) or threshold < 0.0:
            raise ValueError("danger threshold must be finite and non-negative")
        q05 = np.asarray(prediction.q05, dtype=float)
        q50 = np.asarray(prediction.q50, dtype=float)
        q95 = np.asarray(prediction.q95, dtype=float)
        probability = np.asarray(prediction.danger_probability, dtype=float)
        if (
            not np.isfinite(q05).all()
            or not np.isfinite(q50).all()
            or not np.isfinite(q95).all()
            or not np.isfinite(probability).all()
            or np.any(probability < 0.0)
            or np.any(probability > 1.0)
            or np.any(q05 > q50)
            or np.any(q50 > q95)
        ):
            raise ValueError("CD-PRF prediction quantiles must be finite and ordered")
        score = probability + np.maximum(0.0, threshold - q05)
        score += np.abs(np.gradient(q50, t)) + 0.25 * np.abs(np.gradient(q95 - q05, t))
        anchors = [0] if budget == 1 else [0, n - 1]
        chosen = list(dict.fromkeys(anchors))
        ranked = sorted(
            (index for index in range(n) if index not in set(chosen)),
            key=lambda index: (-float(score[index]), float(t[index]), index),
        )
        chosen.extend(ranked[: budget - len(chosen)])
        return tuple(sorted(chosen))

    def calibration_metadata(self) -> dict[str, object]:
        """Expose split provenance without exposing or reusing dense labels."""

        return {
            "calibrated": self.coverage_ is not None,
            "coverage": self.coverage_,
            "calibration_row_count": self.calibration_row_count_,
            "fit_groups": list(self.fit_groups_),
            "calibration_groups": list(self.calibration_groups_),
            "fit_data_hash": self._fit_data_hash,
            "calibration_data_hash": self.calibration_data_hash_,
            "independence_proven_by_group_split": self.calibration_independence_proven_,
            "verification_authority": "RANKING_HINT_ONLY",
            "claim_boundary": "FINITE_REFERENCE_GRID_ONLY_NOT_CONTINUOUS_SAFETY",
        }

    def _predict_center(self, features: np.ndarray) -> np.ndarray:
        if self._coef is None or self._mean is None or self._scale is None:
            raise ValueError("CD-PRF must be fitted before prediction")
        if features.ndim != 2 or features.shape[1] != self._mean.size:
            raise ValueError("prediction features have an incompatible shape")
        z = (features - self._mean) / self._scale
        return np.column_stack((np.ones(len(z)), z)) @ self._coef + self._center_offset


# Short aliases used in experiment manifests and paper text.
CDPRF = ConformalDistributionalRiskField
ConformalDistributionalPoseRiskField = ConformalDistributionalRiskField


def _cdprf_arrays(
    features: Sequence[Sequence[float]], gaps: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=float)
    y = np.asarray(gaps, dtype=float)
    if (
        x.ndim != 2
        or x.shape[0] < 2
        or x.shape[1] < 1
        or y.shape != (x.shape[0],)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("features and gaps must be aligned finite arrays")
    return x, y


def _cdprf_data_hash(features: np.ndarray, gaps: np.ndarray) -> str:
    """Hash the exact fit/calibration arrays for an auditable split check."""

    digest = sha256()
    digest.update(np.ascontiguousarray(features, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(gaps, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _cdprf_groups(groups: Sequence[str], count: int) -> tuple[str, ...]:
    aligned = tuple(str(value) for value in groups)
    if len(aligned) != count or any(not value for value in aligned):
        raise ValueError("groups must be aligned non-empty identifiers")
    return aligned


class PoseConditionedConservativeRiskField:
    """Ridge risk field with queried-point Lipschitz envelope."""

    def __init__(self, *, alpha: float = 1e-3, lipschitz: float = 1.0) -> None:
        if not isfinite(alpha) or alpha < 0.0 or not isfinite(lipschitz) or lipschitz < 0.0:
            raise ValueError("alpha and lipschitz must be finite and non-negative")
        self.alpha = float(alpha)
        self.lipschitz = float(lipschitz)
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._residual_radius = 0.0
        self._calibrated_radius: float | None = None

    def fit(self, features: Sequence[Sequence[float]], gaps: Sequence[float]) -> PoseConditionedConservativeRiskField:
        x = np.asarray(features, dtype=float)
        y = np.asarray(gaps, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2 or y.shape != (x.shape[0],) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features and gaps must be aligned finite arrays")
        self._mean = x.mean(axis=0)
        raw = x.std(axis=0)
        self._scale = np.where(raw > 1e-12, raw, 1.0)
        z = (x - self._mean) / self._scale
        design = np.column_stack((np.ones(len(z)), z))
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0.0
        system = design.T @ design + penalty
        try:
            self._coef = np.linalg.solve(system, design.T @ y)
        except np.linalg.LinAlgError:
            self._coef = np.linalg.pinv(system) @ design.T @ y
        residuals = y - design @ self._coef
        self._residual_radius = float(np.quantile(np.abs(residuals), 0.9))
        self._calibrated_radius = None
        return self

    def calibrate(
        self,
        features: Sequence[Sequence[float]],
        gaps: Sequence[float],
        *,
        coverage: float = 0.9,
        motion_parameters: Sequence[float] | None = None,
    ) -> PoseConditionedConservativeRiskField:
        """Calibrate a finite-sample conformal radius on an independent split.

        The radius is a prediction interval for the finite pose grid only.  The
        method intentionally requires a separate calibration split so labels
        used here cannot silently influence acquisition training.
        """
        if not isfinite(coverage) or not 0.0 < coverage < 1.0:
            raise ValueError("coverage must lie strictly between 0 and 1")
        if motion_parameters is None:
            motion_parameters = np.arange(len(features), dtype=float)
        prediction = self.predict(features, motion_parameters)
        y = np.asarray(gaps, dtype=float)
        if y.shape != (len(features),) or not np.isfinite(y).all():
            raise ValueError("features and gaps must be aligned finite arrays")
        scores = np.abs(y - np.asarray(prediction.mean, dtype=float))
        # Higher quantile index is the split-conformal finite-sample correction.
        q = min(1.0, float(np.ceil((len(scores) + 1) * coverage) / len(scores)))
        self._calibrated_radius = float(np.quantile(scores, q, method="higher"))
        return self

    def predict(self, features: Sequence[Sequence[float]], motion_parameters: Sequence[float], queried_parameters: Sequence[float] = (), queried_gaps: Sequence[float] = ()) -> RiskFieldPrediction:
        if self._coef is None or self._mean is None or self._scale is None:
            raise ValueError("risk field must be fitted before prediction")
        x = np.asarray(features, dtype=float)
        t = np.asarray(motion_parameters, dtype=float)
        if x.ndim != 2 or x.shape[0] != t.size or not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0.0):
            raise ValueError("features and motion parameters must be aligned and ordered")
        z = (x - self._mean) / self._scale
        mean = np.column_stack((np.ones(len(z)), z)) @ self._coef
        radius_value = self._calibrated_radius
        if radius_value is None:
            radius_value = self._residual_radius
        radius = np.full(len(mean), radius_value, dtype=float)
        qt, qg = np.asarray(queried_parameters, dtype=float), np.asarray(queried_gaps, dtype=float)
        if qt.size != qg.size or (qt.size and (not np.isfinite(qt).all() or not np.isfinite(qg).all())):
            raise ValueError("queried parameters and gaps must be aligned finite arrays")
        lower = mean - radius
        if qt.size:
            envelope = np.max(qg[:, None] - self.lipschitz * np.abs(t[None, :] - qt[:, None]), axis=0)
            lower = np.maximum(lower, envelope)
        return RiskFieldPrediction(tuple(map(float, mean)), tuple(map(float, radius)), tuple(map(float, lower)))

    def acquire(
        self,
        prediction: RiskFieldPrediction,
        motion_parameters: Sequence[float],
        *,
        budget: int,
        danger_threshold: float,
        curvature_weight: float = 0.5,
    ) -> tuple[int, ...]:
        t = np.asarray(motion_parameters, dtype=float)
        if (
            budget < 1
            or budget > len(t)
            or len(prediction.mean) != len(t)
            or not isfinite(danger_threshold)
            or not isfinite(curvature_weight)
            or curvature_weight < 0.0
        ):
            raise ValueError("invalid acquisition inputs")
        score = np.maximum(0.0, danger_threshold - np.asarray(prediction.lower_bound)) + np.asarray(prediction.radius)
        mean = np.asarray(prediction.mean, dtype=float)
        slope = np.gradient(mean, t)
        curvature = np.gradient(slope, t) if len(t) >= 3 else np.zeros_like(mean)
        score += np.abs(slope) + curvature_weight * np.abs(curvature)
        anchors = [0] if budget == 1 else [0, len(t) - 1]
        anchors = list(dict.fromkeys(anchors))
        anchor_set = set(anchors)
        ranked = sorted((i for i in range(len(t)) if i not in anchor_set), key=lambda i: (-float(score[i]), float(t[i]), i))
        chosen = anchors[:budget]
        chosen.extend(ranked[: max(0, budget - len(chosen))])
        return tuple(sorted(chosen))
