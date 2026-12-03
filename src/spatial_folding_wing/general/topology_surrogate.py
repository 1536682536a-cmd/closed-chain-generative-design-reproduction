"""Deterministic NumPy-only surrogate features for search ordering.

The utilities in this module are intentionally non-authoritative.  They can
prioritize which topology or dimensional candidate receives an expensive
evaluation next, but they cannot establish closure, feasibility, collision
clearance, or safety.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

_ROLE_IDS = {"G": 0, "W": 1}
_EPSILON = 1e-12


def encode_region_geometry(vertices: Sequence[Sequence[float]]) -> np.ndarray:
    """Encode a polygon independently of start vertex and winding direction."""

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 3:
        raise ValueError("region vertices must be a finite N-by-2 polygon with N >= 3")
    if not np.isfinite(points).all():
        raise ValueError("region vertices must be finite")
    following = np.roll(points, -1, axis=0)
    edge_lengths = np.linalg.norm(following - points, axis=1)
    perimeter = float(edge_lengths.sum())
    cross = points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]
    area = abs(float(cross.sum())) * 0.5
    if perimeter <= _EPSILON or area <= _EPSILON:
        raise ValueError("region polygon must have positive area and perimeter")
    centroid = points.mean(axis=0)
    centered = points - centroid
    covariance = centered.T @ centered / points.shape[0]
    eigenvalues = np.linalg.eigvalsh(covariance)
    radii = np.linalg.norm(centered, axis=1)
    extent = points.max(axis=0) - points.min(axis=0)
    return np.asarray(
        [
            float(points.shape[0]),
            area,
            perimeter,
            float(centroid[0]),
            float(centroid[1]),
            float(extent[0]),
            float(extent[1]),
            float(eigenvalues[0]),
            float(eigenvalues[1]),
            float(radii.mean()),
            float(radii.std()),
            float(radii.max()),
        ],
        dtype=float,
    )


def encode_topology_message_passing(
    body_ids: Sequence[str],
    joint_pairs: Sequence[Sequence[str]],
    fixed_region_vertices: Sequence[Sequence[float]],
    moving_region_vertices: Sequence[Sequence[float]],
    *,
    rounds: int = 3,
) -> np.ndarray:
    """Return an isomorphism-insensitive graph/message-passing embedding.

    G and W remain distinguished roles.  Intermediate body labels, body input
    order, joint endpoint order, and joint enumeration order have no effect.
    Fixed analytic weights keep the encoder deterministic and dependency-free
    beyond NumPy; this is a ranking feature map, not a trained GNN claim.
    """

    bodies = tuple(str(body_id) for body_id in body_ids)
    if len(bodies) < 2 or len(set(bodies)) != len(bodies) or {"G", "W"} - set(bodies):
        raise ValueError("body_ids must contain unique G and W bodies")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= 8:
        raise ValueError("rounds must be an integer between 1 and 8")
    index = {body_id: offset for offset, body_id in enumerate(bodies)}
    adjacency = np.zeros((len(bodies), len(bodies)), dtype=float)
    seen: set[tuple[str, str]] = set()
    for pair in joint_pairs:
        if len(pair) != 2:
            raise ValueError("each joint must name two known distinct bodies")
        first, second = str(pair[0]), str(pair[1])
        if first not in index or second not in index or first == second:
            raise ValueError("each joint must name two known distinct bodies")
        edge = tuple(sorted((first, second)))
        if edge in seen:
            raise ValueError("joint pairs must be unique")
        seen.add(edge)
        adjacency[index[first], index[second]] = 1.0
        adjacency[index[second], index[first]] = 1.0
    if not seen or not _is_connected(adjacency, index["G"]):
        raise ValueError("topology graph must be connected and contain at least one joint")

    fixed = encode_region_geometry(fixed_region_vertices)
    moving = encode_region_geometry(moving_region_vertices)
    degree = adjacency.sum(axis=1)
    region_width = fixed.shape[0]
    node_features = np.zeros((len(bodies), 5 + region_width), dtype=float)
    for body_id, row in index.items():
        role = _ROLE_IDS.get(body_id, 2)
        node_features[row, role] = 1.0
        node_features[row, 3] = degree[row]
        node_features[row, 4] = degree[row] / max(1.0, float(len(bodies) - 1))
        if body_id == "G":
            node_features[row, 5:] = fixed
        elif body_id == "W":
            node_features[row, 5:] = moving

    hidden = node_features
    for round_index in range(rounds):
        neighbour_sum = adjacency @ hidden
        neighbour_mean = neighbour_sum / np.maximum(degree[:, None], 1.0)
        combined = np.concatenate((hidden, neighbour_sum, neighbour_mean), axis=1)
        weights = _analytic_weights(combined.shape[1], 16, round_index)
        hidden = np.tanh(combined @ weights)
    pooled = np.concatenate(
        (
            hidden.sum(axis=0),
            hidden.mean(axis=0),
            hidden.max(axis=0),
            np.asarray([len(bodies), len(seen)], dtype=float),
        )
    )
    if not np.isfinite(pooled).all():  # pragma: no cover - defensive numeric boundary.
        raise ValueError("topology embedding produced non-finite values")
    return pooled


def _analytic_weights(rows: int, columns: int, round_index: int) -> np.ndarray:
    row = np.arange(1, rows + 1, dtype=float)[:, None]
    column = np.arange(1, columns + 1, dtype=float)[None, :]
    scale = max(1.0, float(rows)) ** -0.5
    return scale * (
        np.sin(row * column * (0.173 + 0.019 * round_index))
        + np.cos((row + column) * (0.119 + 0.013 * round_index))
    )


def _is_connected(adjacency: np.ndarray, start: int) -> bool:
    seen = {start}
    frontier = [start]
    while frontier:
        current = frontier.pop()
        for neighbour in np.flatnonzero(adjacency[current]):
            value = int(neighbour)
            if value not in seen:
                seen.add(value)
                frontier.append(value)
    return len(seen) == adjacency.shape[0]


@dataclass(slots=True)
class BootstrapRidgeEnsemble:
    """Seeded bootstrap ridge ensemble for ranking uncertainty estimates."""

    n_estimators: int = 32
    alpha: float = 1e-3
    seed: int = 0
    _coefficients: np.ndarray | None = None
    _feature_count: int | None = None

    def fit(self, features: Sequence[Sequence[float]], targets: Sequence[float]) -> BootstrapRidgeEnsemble:
        x, y = _training_arrays(features, targets)
        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, int)
            or self.n_estimators < 2
        ):
            raise ValueError("n_estimators must be an integer >= 2")
        if not isfinite(float(self.alpha)) or self.alpha < 0.0:
            raise ValueError("alpha must be a non-negative finite number")
        generator = np.random.default_rng(self.seed)
        design = np.column_stack((np.ones(x.shape[0]), x))
        penalty = np.eye(design.shape[1], dtype=float)
        penalty[0, 0] = 0.0
        coefficients: list[np.ndarray] = []
        for _ in range(self.n_estimators):
            sample = generator.integers(0, x.shape[0], size=x.shape[0])
            bootstrap_design = design[sample]
            bootstrap_targets = y[sample]
            coefficients.append(
                np.linalg.pinv(
                    bootstrap_design.T @ bootstrap_design + float(self.alpha) * penalty
                )
                @ bootstrap_design.T
                @ bootstrap_targets
            )
        self._coefficients = np.vstack(coefficients)
        self._feature_count = x.shape[1]
        return self

    def predict(self, features: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
        if self._coefficients is None or self._feature_count is None:
            raise ValueError("ensemble must be fitted before prediction")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != self._feature_count or not np.isfinite(x).all():
            raise ValueError("prediction features must be finite with the fitted width")
        design = np.column_stack((np.ones(x.shape[0]), x))
        predictions = design @ self._coefficients.T
        return predictions.mean(axis=1), predictions.std(axis=1, ddof=0)


def _training_arrays(
    features: Sequence[Sequence[float]], targets: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("training features must contain at least two finite rows")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("targets must be a vector aligned with training rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training data must be finite")
    return x, y


def rank_active_sampling_candidates(
    candidates: Sequence[Mapping[str, Any]],
    ensemble: BootstrapRidgeEnsemble,
    *,
    exploration_weight: float = 1.0,
    diversity_weight: float = 0.0,
    stratify_by: str | None = None,
) -> list[dict[str, Any]]:
    """Rank candidates by uncertainty, optionally discouraging batch clustering.

    ``diversity_weight`` applies a deterministic greedy maximin reordering in
    standardized candidate-feature space.  It changes only search order; the
    original acquisition score remains in every record and no feasibility
    label is consulted.  When ``stratify_by`` is set, candidates are then
    interleaved round-robin by that metadata field.  This prevents a small
    batch from collapsing onto one topology/risk stratum while preserving the
    score ordering within each stratum.
    """

    if not isfinite(float(exploration_weight)) or exploration_weight < 0.0:
        raise ValueError("exploration_weight must be a non-negative finite number")
    if not isfinite(float(diversity_weight)) or diversity_weight < 0.0:
        raise ValueError("diversity_weight must be a non-negative finite number")
    if stratify_by is not None and (not isinstance(stratify_by, str) or not stratify_by):
        raise ValueError("stratify_by must be a non-empty field name or None")
    identifiers = [str(candidate.get("candidate_id", "")) for candidate in candidates]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(
        identifiers
    ):
        raise ValueError("candidate_id values must be non-empty and unique")
    feature_rows = [candidate.get("features") for candidate in candidates]
    feature_matrix = np.asarray(feature_rows, dtype=float)
    if feature_matrix.ndim != 2 or not np.isfinite(feature_matrix).all():
        raise ValueError("candidate features must be a finite matrix")
    mean, uncertainty = ensemble.predict(feature_rows)
    records = []
    for candidate, identifier, prediction, spread in zip(
        candidates,
        identifiers, mean, uncertainty, strict=True
    ):
        records.append(
            {
                "candidate_id": identifier,
                "predicted_ranking_target": float(prediction),
                "bootstrap_uncertainty": float(spread),
                "acquisition_score": float(prediction + exploration_weight * spread),
                "state": "RANKING_HINT_ONLY",
                "is_feasible": False,
                "verification_authority": "NONE",
                "stratum": (
                    str(candidate.get(stratify_by, ""))
                    if stratify_by is not None
                    else None
                ),
                "reason_codes": [
                    "SURROGATE_SEARCH_ORDER_ONLY",
                    "SURROGATE_CANNOT_DECLARE_SAFE",
                    "EXACT_CLOSURE_AND_SAFETY_EVALUATION_STILL_REQUIRED",
                ],
            }
        )
    records.sort(key=lambda item: (-item["acquisition_score"], item["candidate_id"]))
    if diversity_weight > 0.0 and len(records) > 1:
        # Scale dimensions so coordinate units cannot dominate the maximin term.
        scale = feature_matrix.std(axis=0, ddof=0)
        normalized = (feature_matrix - feature_matrix.mean(axis=0)) / np.where(
            scale > _EPSILON, scale, 1.0
        )
        id_to_index = {identifier: index for index, identifier in enumerate(identifiers)}
        remaining = list(records)
        diversified = [remaining.pop(0)]
        while remaining:
            selected = np.asarray(
                [normalized[id_to_index[item["candidate_id"]]] for item in diversified]
            )
            def diversity_key(
                item: dict[str, Any], selected_points: np.ndarray = selected
            ) -> tuple[float, float, str]:
                point = normalized[id_to_index[item["candidate_id"]]]
                min_distance = float(np.min(np.linalg.norm(selected_points - point, axis=1)))
                combined = item["acquisition_score"] + diversity_weight * min_distance
                return (-combined, -min_distance, item["candidate_id"])
            remaining.sort(key=diversity_key)
            diversified.append(remaining.pop(0))
        records = diversified
        for record in records:
            record["acquisition_rule"] = "UCB_PLUS_STANDARDIZED_FEATURE_MAXIMIN"
            record["diversity_weight"] = float(diversity_weight)
    else:
        for record in records:
            record["acquisition_rule"] = "UCB"
            record["diversity_weight"] = 0.0
    if stratify_by is not None and len(records) > 1:
        strata: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            value = record["stratum"]
            if value is None or not value:
                raise ValueError(f"candidate metadata field {stratify_by!r} must be non-empty")
            strata.setdefault(value, []).append(record)
        interleaved: list[dict[str, Any]] = []
        # Each stratum list already has deterministic score/id order.  Sorting
        # keys makes the round-robin independent of input order.
        queues = [strata[key] for key in sorted(strata)]
        while any(queues):
            for queue in queues:
                if queue:
                    interleaved.append(queue.pop(0))
        records = interleaved
        for record in records:
            record["acquisition_rule"] += "+STRATIFIED_ROUND_ROBIN"
            record["stratify_by"] = stratify_by
    for rank, record in enumerate(records, start=1):
        record["rank"] = rank
    return records
