"""Two-dimensional straight-link capsule primitives for S01.5 witnesses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector2 = NDArray[np.float64]


def _vector2(value: ArrayLike) -> Vector2:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (2,):
        raise ValueError("expected a two-dimensional point")
    return vector


@dataclass(frozen=True, slots=True)
class Capsule2D:
    start: Vector2
    stop: Vector2
    radius: float

    @classmethod
    def create(cls, start: ArrayLike, stop: ArrayLike, radius: float) -> Capsule2D:
        if radius < 0.0:
            raise ValueError("capsule radius must be non-negative")
        return cls(_vector2(start), _vector2(stop), float(radius))


@dataclass(frozen=True, slots=True)
class CircleZone:
    center: Vector2
    radius: float

    @classmethod
    def create(cls, center: ArrayLike, radius: float) -> CircleZone:
        if radius < 0.0:
            raise ValueError("zone radius must be non-negative")
        return cls(_vector2(center), float(radius))


def point_segment_distance(point: Vector2, start: Vector2, stop: Vector2) -> float:
    direction = stop - start
    squared_length = float(direction @ direction)
    if squared_length == 0.0:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(((point - start) @ direction) / squared_length, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * direction)))


def capsule_circle_margin(
    capsule: Capsule2D,
    zone: CircleZone,
    *,
    required_gap: float,
) -> float:
    """Signed margin relative to the required safety gap.

    Positive is separated, negative is a verified violation at this one
    configuration, and zero is the decision boundary.
    """

    if required_gap < 0.0:
        raise ValueError("required_gap must be non-negative")
    centerline_distance = point_segment_distance(zone.center, capsule.start, capsule.stop)
    return centerline_distance - capsule.radius - zone.radius - required_gap
