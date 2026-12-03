"""Minimal graph-message-passing plus multi-channel-SDF CNN surrogate.

This module is deliberately a small, dependency-free *random-feature* neural
baseline.  It executes genuine neighbourhood aggregation and spatial
convolutions, but freezes those seeded encoder weights and fits only a ridge
head.  It must not be described as an end-to-end trained GNN/CNN or as safety
evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True, slots=True)
class GroupIsolatedSplit:
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    train_groups: tuple[str, ...]
    test_groups: tuple[str, ...]


def group_isolated_split(
    candidate_ids: Sequence[str],
    provenance_groups: Sequence[str],
    *,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> GroupIsolatedSplit:
    """Split whole search/provenance groups without consulting target labels."""

    ids = tuple(str(value) for value in candidate_ids)
    groups = tuple(str(value) for value in provenance_groups)
    if len(ids) != len(groups) or len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("candidate IDs and groups must be aligned unique rows")
    if any(not value for value in ids + groups):
        raise ValueError("candidate IDs and provenance groups must be non-empty")
    unique_groups = tuple(sorted(set(groups)))
    if len(unique_groups) < 2:
        raise ValueError("at least two independent provenance groups are required")
    if not isfinite(float(test_fraction)) or not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between zero and one")
    test_count = max(
        1, min(len(unique_groups) - 1, int(round(test_fraction * len(unique_groups))))
    )
    ordered_groups = sorted(
        unique_groups,
        key=lambda group: (sha256(f"{seed}:{group}".encode()).digest(), group),
    )
    test_groups = tuple(ordered_groups[:test_count])
    test_set = set(test_groups)
    train_groups = tuple(group for group in ordered_groups if group not in test_set)
    train_ids = tuple(
        identifier
        for identifier, group in zip(ids, groups, strict=True)
        if group not in test_set
    )
    test_ids = tuple(
        identifier for identifier, group in zip(ids, groups, strict=True) if group in test_set
    )
    return GroupIsolatedSplit(train_ids, test_ids, train_groups, test_groups)


def polygon_sdf_channels(
    fixed_vertices: Sequence[Sequence[float]],
    moving_vertices: Sequence[Sequence[float]],
    *,
    resolution: int = 24,
) -> np.ndarray:
    """Rasterize fixed SDF, moving SDF, and their signed contrast channel."""

    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 8:
        raise ValueError("resolution must be an integer >= 8")
    fixed = _polygon(fixed_vertices)
    moving = _polygon(moving_vertices)
    combined = np.vstack((fixed, moving))
    lower = combined.min(axis=0)
    upper = combined.max(axis=0)
    span = upper - lower
    if np.any(span <= 1e-12):
        raise ValueError("combined region bounds must have positive width and height")
    padding = 0.05 * float(np.max(span))
    lower -= padding
    upper += padding
    xs = np.linspace(lower[0], upper[0], resolution)
    ys = np.linspace(lower[1], upper[1], resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    normalizer = max(float(np.linalg.norm(upper - lower)), 1e-12)
    fixed_sdf = _signed_distance(points, fixed).reshape(resolution, resolution) / normalizer
    moving_sdf = _signed_distance(points, moving).reshape(resolution, resolution) / normalizer
    channels = np.stack((fixed_sdf, moving_sdf, fixed_sdf - moving_sdf))
    if not np.isfinite(channels).all():
        raise ValueError("SDF rasterization produced non-finite values")
    return channels


def task_sdf_channels(task: Mapping[str, Any], *, resolution: int = 24) -> np.ndarray:
    """Rasterize wings, installation zones, keep-outs, and interface passage."""

    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 8:
        raise ValueError("resolution must be an integer >= 8")
    try:
        fixed = _polygon(task["fixed_wing"]["geometry"]["vertices"])
        moving = _polygon(task["moving_wing"]["geometry"]["vertices"])
        zones = {zone["owner"]: zone for zone in task["installation_zones"]}
        fixed_installation = _polygon(zones["FIXED_WING"]["geometry"]["vertices"])
        moving_installation = _polygon(zones["MOVING_WING"]["geometry"]["vertices"])
        passage = np.asarray(
            task["interface_constraint"]["open_passage_segment"], dtype=float
        )
    except (KeyError, TypeError) as error:
        raise ValueError("task lacks region encoder geometry") from error
    if passage.shape != (2, 2) or not np.isfinite(passage).all():
        raise ValueError("open passage must be a finite segment")
    combined = np.vstack((fixed, moving))
    lower, upper = combined.min(axis=0), combined.max(axis=0)
    span = upper - lower
    if np.any(span <= 1e-12):
        raise ValueError("combined region bounds must have positive width and height")
    padding = 0.05 * float(np.max(span))
    lower -= padding
    upper += padding
    xs = np.linspace(lower[0], upper[0], resolution)
    ys = np.linspace(lower[1], upper[1], resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    normalizer = max(float(np.linalg.norm(upper - lower)), 1e-12)

    keep_out_zones = task.get("keep_out_zones", ())
    if not isinstance(keep_out_zones, Sequence) or isinstance(
        keep_out_zones, str | bytes
    ):
        raise ValueError("keep_out_zones must be a sequence")
    if keep_out_zones:
        keepout_distance = np.min(
            np.vstack(
                [
                    _signed_distance(points, _polygon(zone["geometry"]["vertices"]))
                    for zone in keep_out_zones
                ]
            ),
            axis=0,
        )
    else:
        keepout_distance = np.full(len(points), normalizer)
    interface_distance = _segment_distance(points, passage[0], passage[1])
    fields = (
        _signed_distance(points, fixed),
        _signed_distance(points, moving),
        _signed_distance(points, fixed_installation),
        _signed_distance(points, moving_installation),
        keepout_distance,
        interface_distance,
    )
    channels = np.stack(
        [field.reshape(resolution, resolution) / normalizer for field in fields]
    )
    if not np.isfinite(channels).all():
        raise ValueError("task SDF rasterization produced non-finite values")
    return channels


def _polygon(vertices: Sequence[Sequence[float]]) -> np.ndarray:
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 3:
        raise ValueError("polygon must be a finite N-by-2 array with N >= 3")
    if not np.isfinite(points).all():
        raise ValueError("polygon vertices must be finite")
    following = np.roll(points, -1, axis=0)
    area2 = np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1])
    if abs(float(area2)) <= 1e-12:
        raise ValueError("polygon must have positive area")
    return points


def _signed_distance(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    following = np.roll(polygon, -1, axis=0)
    minimum = np.full(points.shape[0], np.inf)
    for start, end in zip(polygon, following, strict=True):
        edge = end - start
        scale = float(np.dot(edge, edge))
        if scale <= 1e-18:
            continue
        fraction = np.clip(((points - start) @ edge) / scale, 0.0, 1.0)
        closest = start + fraction[:, None] * edge
        minimum = np.minimum(minimum, np.linalg.norm(points - closest, axis=1))
    inside = np.zeros(points.shape[0], dtype=bool)
    x, y = points[:, 0], points[:, 1]
    for start, end in zip(polygon, following, strict=True):
        crosses = (start[1] > y) != (end[1] > y)
        crossing_x = (end[0] - start[0]) * (y - start[1]) / (
            end[1] - start[1] + 1e-300
        ) + start[0]
        inside ^= crosses & (x < crossing_x)
    minimum[inside] *= -1.0
    return minimum


def _segment_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    edge = end - start
    scale = float(np.dot(edge, edge))
    if scale <= 1e-18:
        raise ValueError("open passage segment must have positive length")
    fraction = np.clip(((points - start) @ edge) / scale, 0.0, 1.0)
    closest = start + fraction[:, None] * edge
    return np.linalg.norm(points - closest, axis=1)


class RegionGraphRandomFeatureSurrogate:
    """Seeded neural GNN/CNN random features with a train-only ridge head."""

    def __init__(
        self,
        *,
        seed: int = 0,
        hidden_width: int = 12,
        cnn_width: int = 8,
        message_rounds: int = 2,
        alpha: float = 1e-3,
    ) -> None:
        if hidden_width < 2 or cnn_width < 2 or not 1 <= message_rounds <= 4:
            raise ValueError("encoder widths must be >= 2 and message_rounds within 1..4")
        if not isfinite(float(alpha)) or alpha < 0.0:
            raise ValueError("alpha must be non-negative and finite")
        self.seed = int(seed)
        self.hidden_width = int(hidden_width)
        self.cnn_width = int(cnn_width)
        self.message_rounds = int(message_rounds)
        self.alpha = float(alpha)
        self.training_feature_mean_: np.ndarray | None = None
        self.training_feature_scale_: np.ndarray | None = None
        self.training_context_mean_: np.ndarray | None = None
        self.training_context_scale_: np.ndarray | None = None
        self._coefficient: np.ndarray | None = None
        self._resolution: int | None = None

    def encode_context(
        self,
        graph: Mapping[str, Any],
        fixed_vertices: Sequence[Sequence[float]],
        moving_vertices: Sequence[Sequence[float]],
        *,
        resolution: int = 24,
    ) -> np.ndarray:
        graph_features = self._graph_embedding(graph)
        raster = polygon_sdf_channels(fixed_vertices, moving_vertices, resolution=resolution)
        cnn_features = self._cnn_embedding(raster)
        context = np.concatenate((graph_features, cnn_features))
        if not np.isfinite(context).all():
            raise ValueError("neural context encoder produced non-finite values")
        return context

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        graph: Mapping[str, Any],
        fixed_vertices: Sequence[Sequence[float]],
        moving_vertices: Sequence[Sequence[float]],
        *,
        resolution: int = 24,
    ) -> RegionGraphRandomFeatureSurrogate:
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
            raise ValueError("training features need at least two rows and one column")
        if y.shape != (x.shape[0],) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("training rows and targets must be aligned and finite")
        self._resolution = resolution
        context = self.encode_context(
            graph, fixed_vertices, moving_vertices, resolution=resolution
        )
        contexts = np.broadcast_to(context, (x.shape[0], context.size))
        return self.fit_encoded(x, y, contexts)

    def fit_encoded(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        contexts: Sequence[Sequence[float]],
    ) -> RegionGraphRandomFeatureSurrogate:
        """Fit on one precomputed graph/SDF context embedding per training row."""

        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        encoded = np.asarray(contexts, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
            raise ValueError("training features need at least two rows and one column")
        if (
            y.shape != (x.shape[0],)
            or encoded.ndim != 2
            or encoded.shape[0] != x.shape[0]
            or encoded.shape[1] < 1
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or not np.isfinite(encoded).all()
        ):
            raise ValueError("training rows, contexts, and targets must be aligned and finite")
        self.training_feature_mean_ = x.mean(axis=0)
        feature_scale = x.std(axis=0, ddof=0)
        self.training_feature_scale_ = np.where(feature_scale > 1e-12, feature_scale, 1.0)
        self.training_context_mean_ = encoded.mean(axis=0)
        context_scale = encoded.std(axis=0, ddof=0)
        self.training_context_scale_ = np.where(context_scale > 1e-12, context_scale, 1.0)
        design = self._design(x, encoded)
        penalty = np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        self._coefficient = (
            np.linalg.pinv(design.T @ design + self.alpha * penalty) @ design.T @ y
        )
        return self

    def predict(
        self,
        features: Sequence[Sequence[float]],
        graph: Mapping[str, Any],
        fixed_vertices: Sequence[Sequence[float]],
        moving_vertices: Sequence[Sequence[float]],
    ) -> np.ndarray:
        if self._coefficient is None or self._resolution is None:
            raise ValueError("surrogate must be fitted before prediction")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("prediction features must be a finite matrix")
        context = self.encode_context(
            graph, fixed_vertices, moving_vertices, resolution=self._resolution
        )
        contexts = np.broadcast_to(context, (x.shape[0], context.size))
        return self.predict_encoded(x, contexts)

    def predict_encoded(
        self,
        features: Sequence[Sequence[float]],
        contexts: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """Predict from aligned candidate features and graph/SDF embeddings."""

        if self._coefficient is None:
            raise ValueError("surrogate must be fitted before prediction")
        x = np.asarray(features, dtype=float)
        encoded = np.asarray(contexts, dtype=float)
        if (
            x.ndim != 2
            or encoded.ndim != 2
            or encoded.shape[0] != x.shape[0]
            or not np.isfinite(x).all()
            or not np.isfinite(encoded).all()
        ):
            raise ValueError("prediction rows and contexts must be aligned finite matrices")
        predicted = self._design(x, encoded) @ self._coefficient
        if not np.isfinite(predicted).all():
            raise ValueError("prediction produced non-finite values")
        return predicted

    def _design(self, x: np.ndarray, contexts: np.ndarray) -> np.ndarray:
        if (
            self.training_feature_mean_ is None
            or self.training_feature_scale_ is None
            or self.training_context_mean_ is None
            or self.training_context_scale_ is None
        ):
            raise ValueError("training normalization is unavailable")
        if x.shape[1] != self.training_feature_mean_.shape[0]:
            raise ValueError("prediction feature width differs from training")
        if contexts.shape[1] != self.training_context_mean_.shape[0]:
            raise ValueError("prediction context width differs from training")
        normalized = (x - self.training_feature_mean_) / self.training_feature_scale_
        normalized_context = (
            contexts - self.training_context_mean_
        ) / self.training_context_scale_
        return np.column_stack((np.ones(x.shape[0]), normalized, normalized_context))

    def _graph_embedding(self, graph: Mapping[str, Any]) -> np.ndarray:
        bodies = tuple(str(value) for value in graph.get("body_ids", ()))
        pairs = tuple(
            tuple(str(value) for value in pair) for pair in graph.get("joint_pairs", ())
        )
        if len(bodies) < 2 or len(set(bodies)) != len(bodies) or {"G", "W"} - set(bodies):
            raise ValueError("graph needs unique bodies including G and W")
        index = {body: offset for offset, body in enumerate(bodies)}
        adjacency = np.zeros((len(bodies), len(bodies)))
        for pair in pairs:
            if (
                len(pair) != 2
                or pair[0] not in index
                or pair[1] not in index
                or pair[0] == pair[1]
            ):
                raise ValueError("joint pairs must connect known distinct bodies")
            adjacency[index[pair[0]], index[pair[1]]] = 1.0
            adjacency[index[pair[1]], index[pair[0]]] = 1.0
        degree = adjacency.sum(axis=1)
        if not pairs or np.any(degree == 0):
            raise ValueError("graph must be connected")
        visited = {0}
        frontier = [0]
        while frontier:
            current = frontier.pop()
            for neighbour in np.flatnonzero(adjacency[current]):
                if int(neighbour) not in visited:
                    visited.add(int(neighbour))
                    frontier.append(int(neighbour))
        if len(visited) != len(bodies):
            raise ValueError("graph must be connected")
        node = np.zeros((len(bodies), 4))
        for body, row in index.items():
            node[row, 0 if body == "G" else 1 if body == "W" else 2] = 1.0
            node[row, 3] = degree[row] / max(1, len(bodies) - 1)
        rng = np.random.default_rng(self.seed + 101)
        hidden = node
        for _ in range(self.message_rounds):
            self_weight = rng.normal(
                0.0, hidden.shape[1] ** -0.5, (hidden.shape[1], self.hidden_width)
            )
            neighbour_weight = rng.normal(
                0.0, hidden.shape[1] ** -0.5, (hidden.shape[1], self.hidden_width)
            )
            neighbour_mean = adjacency @ hidden / degree[:, None]
            hidden = np.maximum(0.0, hidden @ self_weight + neighbour_mean @ neighbour_weight)
        return np.concatenate(
            (hidden.mean(axis=0), hidden.max(axis=0), [len(bodies), len(pairs)])
        )

    def _cnn_embedding(self, raster: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 211)
        first = rng.normal(0.0, 1.0 / 3.0, (self.cnn_width, 3, 3, 3))
        hidden = np.maximum(0.0, _conv2d_same(raster, first))
        second = rng.normal(
            0.0,
            1.0 / np.sqrt(9.0 * self.cnn_width),
            (self.cnn_width, self.cnn_width, 3, 3),
        )
        hidden = np.maximum(0.0, _conv2d_same(hidden, second))
        return np.concatenate((hidden.mean(axis=(1, 2)), hidden.max(axis=(1, 2))))


def _conv2d_same(inputs: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    if inputs.ndim != 3 or kernels.ndim != 4 or kernels.shape[1] != inputs.shape[0]:
        raise ValueError("CNN tensors must be channels-first and aligned")
    padded = np.pad(inputs, ((0, 0), (1, 1), (1, 1)), mode="edge")
    windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
    return np.einsum("cxyij,ocij->oxy", windows, kernels, optimize=True)
