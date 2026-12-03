"""Exact discrete-pose distance witnesses for piecewise-linear centrelines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class PolylineClearanceWitness:
    """Closest points and owning segments for two finite 2-D polylines."""

    distance: float
    first_point: tuple[float, float]
    second_point: tuple[float, float]
    first_segment_index: int
    second_segment_index: int
    intersects: bool


@dataclass(frozen=True, slots=True)
class ConservativePolylineClearanceWitness:
    """Lower-bound distance for two Hausdorff-bounded curve discretizations."""

    discrete_polyline_distance: float
    lower_bound_distance: float
    total_deviation_allowance: float
    discrete_witness: PolylineClearanceWitness


def conservative_polyline_clearance_witness(
    first: object,
    second: object,
    *,
    first_maximum_deviation: float = 0.0,
    second_maximum_deviation: float = 0.0,
) -> ConservativePolylineClearanceWitness:
    """Subtract certified discretization errors from the polyline distance."""
    deviations = (float(first_maximum_deviation), float(second_maximum_deviation))
    if any(not np.isfinite(value) or value < 0.0 for value in deviations):
        raise ValueError("maximum deviations must be finite and non-negative")
    discrete = polyline_clearance_witness(first, second)
    allowance = sum(deviations)
    return ConservativePolylineClearanceWitness(
        discrete.distance,
        max(0.0, discrete.distance - allowance),
        allowance,
        discrete,
    )


def polyline_clearance_witness(
    first: object,
    second: object,
) -> PolylineClearanceWitness:
    """Return the exact minimum over every pair of straight polyline segments.

    "Exact" here means exact for the supplied piecewise-linear geometry in
    floating-point arithmetic.  It is a single-pose witness, not continuous
    collision detection between poses.
    """

    first_array = _normalise_polyline(first)
    second_array = _normalise_polyline(second)
    first_starts, first_ends = first_array[:-1], first_array[1:]
    second_starts, second_ends = second_array[:-1], second_array[1:]

    vertex_upper_bound = float(np.min(cKDTree(second_array).query(first_array, workers=1)[0]))
    first_minima, first_maxima = np.minimum(first_starts, first_ends), np.maximum(
        first_starts, first_ends
    )
    second_minima, second_maxima = np.minimum(second_starts, second_ends), np.maximum(
        second_starts, second_ends
    )
    x_separation = np.maximum(
        np.maximum(
            first_minima[:, None, 0] - second_maxima[None, :, 0],
            second_minima[None, :, 0] - first_maxima[:, None, 0],
        ),
        0.0,
    )
    y_separation = np.maximum(
        np.maximum(
            first_minima[:, None, 1] - second_maxima[None, :, 1],
            second_minima[None, :, 1] - first_maxima[:, None, 1],
        ),
        0.0,
    )
    tolerance = 64.0 * np.finfo(float).eps
    candidate_indices = np.argwhere(
        x_separation * x_separation + y_separation * y_separation
        <= (vertex_upper_bound + tolerance) ** 2
    )
    first_indices, second_indices = candidate_indices[:, 0], candidate_indices[:, 1]
    a0, a1 = first_starts[first_indices], first_ends[first_indices]
    b0, b1 = second_starts[second_indices], second_ends[second_indices]
    av, bv, relative = a1 - a0, b1 - b0, b0 - a0
    denominators = _cross_2d(av, bv)
    scale = np.maximum(np.linalg.norm(av, axis=1) * np.linalg.norm(bv, axis=1), 1.0)
    nonparallel = np.abs(denominators) > tolerance * scale
    first_parameters = np.divide(
        _cross_2d(relative, bv),
        denominators,
        out=np.zeros_like(denominators),
        where=nonparallel,
    )
    second_parameters = np.divide(
        _cross_2d(relative, av),
        denominators,
        out=np.zeros_like(denominators),
        where=nonparallel,
    )
    crossing = nonparallel & (
        (first_parameters >= -tolerance)
        & (first_parameters <= 1.0 + tolerance)
        & (second_parameters >= -tolerance)
        & (second_parameters <= 1.0 + tolerance)
    )
    if np.any(crossing):
        local = int(np.flatnonzero(crossing)[0])
        point = a0[local] + first_parameters[local] * av[local]
        return _witness(0.0, point, point, first_indices[local], second_indices[local], True)

    candidates: list[tuple[float, np.ndarray, np.ndarray, int, int]] = []
    for points, starts, ends, reverse in (
        (a0, b0, b1, False),
        (a1, b0, b1, False),
        (b0, a0, a1, True),
        (b1, a0, a1, True),
    ):
        distances, closest = _paired_point_segment_witnesses(points, starts, ends)
        local = int(np.argmin(distances))
        if reverse:
            first_point, second_point = closest[local], points[local]
        else:
            first_point, second_point = points[local], closest[local]
        candidates.append(
            (
                float(distances[local]),
                first_point,
                second_point,
                int(first_indices[local]),
                int(second_indices[local]),
            )
        )
    distance, first_point, second_point, first_index, second_index = min(
        candidates, key=lambda item: item[0]
    )
    contact = distance <= tolerance
    if contact:
        distance = 0.0
        common = (first_point + second_point) / 2.0
        first_point = second_point = common
    return _witness(
        distance, first_point, second_point, first_index, second_index, contact
    )


def polyline_centerline_distance(first: object, second: object) -> float:
    """Convenience projection of :func:`polyline_clearance_witness`."""

    return polyline_clearance_witness(first, second).distance


def _normalise_polyline(value: object) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if (
        array.ndim != 2
        or array.shape[1:] != (2,)
        or len(array) < 2
        or not np.all(np.isfinite(array))
        or np.any(np.linalg.norm(np.diff(array, axis=0), axis=1) <= _EPSILON**2)
    ):
        raise ValueError("polylines must contain at least two finite, distinct 2-D points")
    return array


def _paired_point_segment_witnesses(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    vectors = ends - starts
    squared_lengths = np.sum(vectors * vectors, axis=1)
    projections = np.clip(
        np.sum((points - starts) * vectors, axis=1) / squared_lengths,
        0.0,
        1.0,
    )
    closest = starts + projections[:, None] * vectors
    return np.linalg.norm(points - closest, axis=1), closest


def _cross_2d(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _witness(
    distance: float,
    first_point: np.ndarray,
    second_point: np.ndarray,
    first_index: int,
    second_index: int,
    intersects: bool,
) -> PolylineClearanceWitness:
    return PolylineClearanceWitness(
        distance=float(distance),
        first_point=(float(first_point[0]), float(first_point[1])),
        second_point=(float(second_point[0]), float(second_point[1])),
        first_segment_index=int(first_index),
        second_segment_index=int(second_index),
        intersects=bool(intersects),
    )
