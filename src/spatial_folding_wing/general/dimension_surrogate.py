"""Leakage-resistant surrogate evaluation for finite dimension-search ledgers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Any

import numpy as np

from .topology_surrogate import (
    BootstrapRidgeEnsemble,
    encode_topology_message_passing,
    rank_active_sampling_candidates,
)


@dataclass(frozen=True, slots=True)
class DimensionCoordinateSpec:
    """Fixed slot counts for role-preserving point-coordinate encoding."""

    fixed_slots: int = 3
    moving_slots: int = 2
    floating_slots: int = 2

    @property
    def width(self) -> int:
        return 3 * (self.fixed_slots + self.moving_slots + self.floating_slots)


@dataclass(frozen=True, slots=True)
class DimensionSurrogateDataset:
    candidate_ids: tuple[str, ...]
    topology_ids: tuple[str, ...]
    topology_vocabulary: tuple[str, ...]
    features: np.ndarray
    targets: np.ndarray
    target_metric: str
    coordinate_spec: DimensionCoordinateSpec
    feature_mode: str


@dataclass(frozen=True, slots=True)
class CandidateSplit:
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]


_DEFAULT_COORDINATE_SPEC = DimensionCoordinateSpec()


def encode_dimension_coordinates(
    candidate: Mapping[str, Any],
    spec: DimensionCoordinateSpec = _DEFAULT_COORDINATE_SPEC,
) -> np.ndarray:
    """Flatten role-specific point slots as ``x, y, present`` triples."""

    _validate_coordinate_spec(spec)
    groups = (
        ("fixed_attachment_points", spec.fixed_slots),
        ("moving_attachment_points_local", spec.moving_slots),
        ("floating_joint_points", spec.floating_slots),
    )
    encoded: list[float] = []
    for key, slot_count in groups:
        raw_points = candidate.get(key, ())
        if not isinstance(raw_points, Sequence) or isinstance(raw_points, str | bytes):
            raise ValueError(f"{key} must be a point sequence")
        if len(raw_points) > slot_count:
            raise ValueError(f"{key} exceeds the fixed coordinate slot count")
        for index in range(slot_count):
            if index >= len(raw_points):
                encoded.extend((0.0, 0.0, 0.0))
                continue
            point = raw_points[index]
            if (
                not isinstance(point, Sequence)
                or isinstance(point, str | bytes)
                or len(point) != 2
            ):
                raise ValueError(f"{key} entries must be two-dimensional points")
            x, y = float(point[0]), float(point[1])
            if not isfinite(x) or not isfinite(y):
                raise ValueError(f"{key} coordinates must be finite")
            encoded.extend((x, y, 1.0))
    return np.asarray(encoded, dtype=float)


def _validate_coordinate_spec(spec: DimensionCoordinateSpec) -> None:
    values = (spec.fixed_slots, spec.moving_slots, spec.floating_slots)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise ValueError("coordinate slot counts must be non-negative integers")
    if sum(values) < 1:
        raise ValueError("at least one coordinate slot is required")


def build_dimension_surrogate_dataset(
    ledger: Mapping[str, Any],
    *,
    target_metric: str = "entity_violation_count",
    coordinate_spec: DimensionCoordinateSpec | None = None,
    task: Mapping[str, Any] | None = None,
) -> DimensionSurrogateDataset:
    """Build a stable matrix from topology-qualified candidate identities."""

    topology_results = ledger.get("topology_results")
    if not isinstance(topology_results, Sequence) or isinstance(
        topology_results, str | bytes
    ):
        raise ValueError("ledger topology_results must be a sequence")
    resolved_spec = coordinate_spec or _infer_coordinate_spec(topology_results)
    topology_vocabulary = tuple(
        sorted(
            {
                str(record.get("topology_id", ""))
                for record in topology_results
                if isinstance(record, Mapping) and record.get("topology_id")
            }
        )
    )
    if not topology_vocabulary:
        raise ValueError("ledger has no topology IDs")
    topology_index = {topology_id: index for index, topology_id in enumerate(topology_vocabulary)}
    graph_embeddings = _topology_graph_embeddings(topology_results, task)
    rows: list[tuple[str, str, np.ndarray, float]] = []
    for topology_record in topology_results:
        if not isinstance(topology_record, Mapping):
            raise ValueError("topology result must be an object")
        topology_id = str(topology_record.get("topology_id", ""))
        candidates = topology_record.get("candidate_ledger")
        if not topology_id or not isinstance(candidates, Sequence) or isinstance(
            candidates, str | bytes
        ):
            raise ValueError("topology result needs an ID and candidate ledger")
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError("candidate ledger entry must be an object")
            seed_id = str(candidate.get("seed_id", ""))
            score = candidate.get("score")
            if not seed_id or not isinstance(score, Mapping) or target_metric not in score:
                raise ValueError("candidate needs seed_id and requested score target")
            target = float(score[target_metric])
            if not isfinite(target):
                raise ValueError("surrogate target must be finite")
            coordinates = encode_dimension_coordinates(candidate, resolved_spec)
            topology_features = np.zeros(len(topology_vocabulary), dtype=float)
            topology_features[topology_index[topology_id]] = 1.0
            graph_features = graph_embeddings.get(topology_id, np.asarray([], dtype=float))
            rows.append(
                (
                    f"{topology_id}:{seed_id}",
                    topology_id,
                    np.concatenate((coordinates, topology_features, graph_features)),
                    target,
                )
            )
    rows.sort(key=lambda row: row[0])
    candidate_ids = tuple(row[0] for row in rows)
    if not rows or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("topology-qualified candidate identities must be non-empty and unique")
    return DimensionSurrogateDataset(
        candidate_ids=candidate_ids,
        topology_ids=tuple(row[1] for row in rows),
        topology_vocabulary=topology_vocabulary,
        features=np.vstack([row[2] for row in rows]),
        targets=np.asarray([row[3] for row in rows], dtype=float),
        target_metric=target_metric,
        coordinate_spec=resolved_spec,
        feature_mode=(
            "DIMENSIONS_PLUS_FIXED_MESSAGE_PASSING_POLYGON_MOMENTS"
            if graph_embeddings
            else "DIMENSIONS_PLUS_TOPOLOGY_ONE_HOT"
        ),
    )


def _infer_coordinate_spec(topology_results: Sequence[Any]) -> DimensionCoordinateSpec:
    maxima = {
        "fixed_attachment_points": 0,
        "moving_attachment_points_local": 0,
        "floating_joint_points": 0,
    }
    for topology_record in topology_results:
        if not isinstance(topology_record, Mapping):
            raise ValueError("topology result must be an object")
        candidates = topology_record.get("candidate_ledger", ())
        if not isinstance(candidates, Sequence) or isinstance(candidates, str | bytes):
            raise ValueError("topology result needs a candidate ledger")
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError("candidate ledger entry must be an object")
            for key in maxima:
                points = candidate.get(key, ())
                if not isinstance(points, Sequence) or isinstance(points, str | bytes):
                    raise ValueError(f"{key} must be a point sequence")
                maxima[key] = max(maxima[key], len(points))
    return DimensionCoordinateSpec(
        fixed_slots=maxima["fixed_attachment_points"],
        moving_slots=maxima["moving_attachment_points_local"],
        floating_slots=maxima["floating_joint_points"],
    )


def _topology_graph_embeddings(
    topology_results: Sequence[Any], task: Mapping[str, Any] | None
) -> dict[str, np.ndarray]:
    if task is None:
        return {}
    try:
        fixed_vertices = task["fixed_wing"]["geometry"]["vertices"]
        moving_vertices = task["moving_wing"]["geometry"]["vertices"]
    except (KeyError, TypeError) as error:
        raise ValueError("task must provide fixed and moving region polygons") from error
    embeddings: dict[str, np.ndarray] = {}
    for record in topology_results:
        if not isinstance(record, Mapping):
            raise ValueError("topology result must be an object")
        topology_id = str(record.get("topology_id", ""))
        graph = record.get("topology_graph")
        if not isinstance(graph, Mapping):
            raise ValueError("topology GNN features require topology_graph records")
        embeddings[topology_id] = encode_topology_message_passing(
            graph.get("body_ids", ()),
            graph.get("joint_pairs", ()),
            fixed_vertices,
            moving_vertices,
        )
    return embeddings


def deterministic_candidate_split(
    candidate_ids: Sequence[str], *, test_fraction: float = 0.2, seed: int = 0
) -> CandidateSplit:
    """Split by stable candidate identity without consulting labels or row order."""

    identities = tuple(str(identifier) for identifier in candidate_ids)
    if len(identities) < 2 or any(not identifier for identifier in identities):
        raise ValueError("at least two non-empty candidate identities are required")
    if len(set(identities)) != len(identities):
        raise ValueError("candidate identities must be unique before splitting")
    if not isfinite(float(test_fraction)) or not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between zero and one")
    test_count = max(1, min(len(identities) - 1, int(round(len(identities) * test_fraction))))
    ordered = sorted(
        identities,
        key=lambda identifier: (
            sha256(f"{seed}:{identifier}".encode()).digest(),
            identifier,
        ),
    )
    test_ids = tuple(ordered[:test_count])
    test_set = set(test_ids)
    train_ids = tuple(identifier for identifier in ordered if identifier not in test_set)
    return CandidateSplit(train_ids=train_ids, test_ids=test_ids)


def evaluate_dimension_surrogate(
    ledger: Mapping[str, Any],
    *,
    target_metric: str = "entity_violation_count",
    coordinate_spec: DimensionCoordinateSpec | None = None,
    test_fraction: float = 0.2,
    seed: int = 20260828,
    n_estimators: int = 64,
    alpha: float = 1e-3,
    exploration_weight: float = 1.0,
    diversity_weight: float = 0.0,
    active_batch_size: int = 20,
    stratify_by_topology: bool = True,
    task: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a ranking-only ridge surrogate on an identity-isolated holdout."""

    dataset = build_dimension_surrogate_dataset(
        ledger, target_metric=target_metric, coordinate_spec=coordinate_spec, task=task
    )
    split = deterministic_candidate_split(
        dataset.candidate_ids, test_fraction=test_fraction, seed=seed
    )
    index = {candidate_id: offset for offset, candidate_id in enumerate(dataset.candidate_ids)}
    train_indices = np.asarray([index[candidate_id] for candidate_id in split.train_ids])
    test_indices = np.asarray([index[candidate_id] for candidate_id in split.test_ids])
    train_x, train_y = dataset.features[train_indices], dataset.targets[train_indices]
    test_x, test_y = dataset.features[test_indices], dataset.targets[test_indices]
    model = BootstrapRidgeEnsemble(
        n_estimators=n_estimators,
        alpha=alpha,
        seed=seed,
    ).fit(train_x, -train_y)
    predicted_negative, uncertainty = model.predict(test_x)
    predicted = -predicted_negative
    baseline_prediction = training_median_baseline(train_y, sample_count=len(test_y))
    baseline_mae = mean_absolute_error(test_y, baseline_prediction)
    surrogate_mae = mean_absolute_error(test_y, predicted)
    rank_correlation = spearman_rank_correlation(test_y, predicted)

    if isinstance(active_batch_size, bool) or not isinstance(active_batch_size, int):
        raise ValueError("active_batch_size must be an integer")
    batch_size = min(max(1, active_batch_size), len(split.test_ids))
    if not isinstance(stratify_by_topology, bool):
        raise ValueError("stratify_by_topology must be a boolean")
    ranked = rank_active_sampling_candidates(
        tuple(
            {
                "candidate_id": candidate_id,
                "features": dataset.features[index[candidate_id]],
                "topology_id": dataset.topology_ids[index[candidate_id]],
            }
            for candidate_id in split.test_ids
        ),
        model,
        exploration_weight=exploration_weight,
        diversity_weight=diversity_weight,
        stratify_by="topology_id" if stratify_by_topology else None,
    )
    ranked_batch = ranked[:batch_size]
    active_metrics = evaluate_active_sampling_ranking(
        tuple(record["candidate_id"] for record in ranked),
        {
            candidate_id: float(dataset.targets[index[candidate_id]])
            for candidate_id in split.test_ids
        },
        batch_size=batch_size,
    )
    for record in ranked_batch:
        record["predicted_target_metric"] = -record.pop("predicted_ranking_target")

    return {
        "schema_version": "dimension-surrogate-experiment.v0.1",
        "state": "RANKING_HINT_EXPERIMENT",
        "is_feasible": False,
        "verification_authority": "NONE",
        "target_metric": target_metric,
        "target_direction": "MINIMIZE",
        "dataset": {
            "candidate_count": len(dataset.candidate_ids),
            "feature_width": int(dataset.features.shape[1]),
            "feature_mode": dataset.feature_mode,
            "topology_vocabulary": list(dataset.topology_vocabulary),
            "coordinate_slots": {
                "fixed": dataset.coordinate_spec.fixed_slots,
                "moving": dataset.coordinate_spec.moving_slots,
                "floating": dataset.coordinate_spec.floating_slots,
            },
        },
        "split": {
            "algorithm": "SHstatic_prior56_SEED_AND_TOPOLOGY_QUALIFIED_CANDIDATE_ID",
            "seed": seed,
            "train_count": len(split.train_ids),
            "test_count": len(split.test_ids),
            "identity_overlap_count": len(set(split.train_ids) & set(split.test_ids)),
            "labels_used_for_split": False,
        },
        "model": {
            "type": "BOOTSTRAP_RIDGE_ENSEMBLE",
            "n_estimators": n_estimators,
            "alpha": alpha,
            "dependency": "NUMPY_ONLY",
        },
        "metrics": {
            "baseline": "TRAIN_MEDIAN",
            "baseline_mae": baseline_mae,
            "surrogate_mae": surrogate_mae,
            "spearman_rank_correlation": rank_correlation,
            "mean_bootstrap_uncertainty": float(np.mean(uncertainty)),
        },
        "active_sampling": {
            "method": "LOWER_TARGET_CONFIDENCE_BOUND_VIA_NEGATED_UCB",
            "exploration_weight": exploration_weight,
            "diversity_weight": diversity_weight,
            "stratify_by_topology": stratify_by_topology,
            "batch_size": batch_size,
            **active_metrics,
            "ranked_batch": ranked_batch,
        },
        "reason_codes": [
            "SURROGATE_SEARCH_ORDER_ONLY",
            "HOLDOUT_LABELS_USED_ONLY_FOR_RETROSPECTIVE_EVALUATION",
            "SURROGATE_CANNOT_DECLARE_SAFE",
            "EXACT_CLOSURE_AND_SAFETY_EVALUATION_STILL_REQUIRED",
        ],
    }


def training_median_baseline(
    training_targets: Sequence[float], *, sample_count: int
) -> np.ndarray:
    """Return a test-width baseline fitted only to training targets."""

    values = np.asarray(training_targets, dtype=float)
    if values.ndim != 1 or values.size < 1 or not np.isfinite(values).all():
        raise ValueError("training targets must be a non-empty finite vector")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        raise ValueError("sample_count must be a positive integer")
    return np.full(sample_count, float(np.median(values)), dtype=float)


def mean_absolute_error(observed: Sequence[float], predicted: Sequence[float]) -> float:
    """Compute finite aligned MAE without external metric dependencies."""

    first = np.asarray(observed, dtype=float)
    second = np.asarray(predicted, dtype=float)
    if (
        first.ndim != 1
        or second.shape != first.shape
        or first.size < 1
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("MAE inputs must be aligned non-empty finite vectors")
    return float(np.mean(np.abs(first - second)))


def spearman_rank_correlation(
    observed: Sequence[float], predicted: Sequence[float]
) -> float:
    """Compute tie-aware Spearman correlation using NumPy only."""

    first = np.asarray(observed, dtype=float)
    second = np.asarray(predicted, dtype=float)
    if (
        first.ndim != 1
        or second.shape != first.shape
        or first.size < 2
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("rank inputs must be aligned finite vectors with at least two rows")
    first_rank = _average_ranks(first)
    second_rank = _average_ranks(second)
    first_centered = first_rank - first_rank.mean()
    second_centered = second_rank - second_rank.mean()
    denominator = float(
        np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    )
    if denominator <= 1e-15:
        return 0.0
    return float(np.dot(first_centered, second_centered) / denominator)


def evaluate_active_sampling_ranking(
    ranked_candidate_ids: Sequence[str],
    exact_targets: Mapping[str, float],
    *,
    batch_size: int,
) -> dict[str, float | int]:
    """Retrospectively measure top-batch recovery; never upgrade candidates."""

    ranked = tuple(str(candidate_id) for candidate_id in ranked_candidate_ids)
    if len(ranked) != len(exact_targets) or set(ranked) != set(exact_targets):
        raise ValueError("ranked IDs and exact target identities must match uniquely")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked candidate IDs must be unique")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= len(ranked):
        raise ValueError("batch_size must be within the ranked candidate count")
    if any(not isfinite(float(value)) for value in exact_targets.values()):
        raise ValueError("exact retrospective targets must be finite")
    exact_best = set(
        sorted(ranked, key=lambda candidate_id: (exact_targets[candidate_id], candidate_id))[
            :batch_size
        ]
    )
    recovered = len(set(ranked[:batch_size]) & exact_best)
    return {
        "exact_top_batch_recovered": recovered,
        "exact_top_batch_recall": recovered / batch_size,
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks
