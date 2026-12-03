"""Minimal capsule CCD with conservative interval subdivision."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


class CollisionStatus(StrEnum):
    CLEAR = "CLEAR"
    COLLISION = "COLLISION"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class Capsule:
    a: Vector
    b: Vector
    radius: float

    @classmethod
    def create(cls, a: ArrayLike, b: ArrayLike, radius: float) -> Capsule:
        if radius < 0:
            raise ValueError("capsule radius must be non-negative")
        return cls(np.asarray(a, dtype=float), np.asarray(b, dtype=float), float(radius))

    def interpolate(self, other: Capsule, t: float) -> Capsule:
        return Capsule(
            (1.0 - t) * self.a + t * other.a,
            (1.0 - t) * self.b + t * other.b,
            (1.0 - t) * self.radius + t * other.radius,
        )


@dataclass(frozen=True, slots=True)
class ContinuousCollisionResult:
    status: CollisionStatus
    minimum_clearance: float
    witness_time: float | None
    intervals_checked: int
    reason: str


def segment_distance(p1: Vector, q1: Vector, p2: Vector, q2: Vector) -> float:
    """Shortest Euclidean distance between two finite 3-D segments."""

    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    epsilon = 1e-14
    if a <= epsilon and e <= epsilon:
        return float(np.linalg.norm(p1 - p2))
    if a <= epsilon:
        s = 0.0
        t = np.clip(f / e, 0.0, 1.0)
    else:
        c = float(d1 @ r)
        if e <= epsilon:
            t = 0.0
            s = np.clip(-c / a, 0.0, 1.0)
        else:
            b = float(d1 @ d2)
            denominator = a * e - b * b
            s = np.clip((b * f - c * e) / denominator, 0.0, 1.0) if denominator else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def capsule_clearance(first: Capsule, second: Capsule) -> float:
    return segment_distance(first.a, first.b, second.a, second.b) - first.radius - second.radius


def _motion_speed(start: Capsule, stop: Capsule) -> float:
    return max(
        float(np.linalg.norm(stop.a - start.a)),
        float(np.linalg.norm(stop.b - start.b)),
    ) + abs(stop.radius - start.radius)


def continuous_capsule_check(
    first_start: Capsule,
    first_stop: Capsule,
    second_start: Capsule,
    second_stop: Capsule,
    *,
    interval_tolerance: float = 1e-4,
    max_depth: int = 24,
) -> ContinuousCollisionResult:
    """Conservative CCD for linearly moving capsules.

    An interval is certified clear only when endpoint clearances exceed a
    Lipschitz motion bound. Unresolved narrow intervals return UNKNOWN rather
    than being counted as collision-free.
    """

    speed_bound = _motion_speed(first_start, first_stop) + _motion_speed(
        second_start, second_stop
    )
    checked = 0
    observed_minimum = float("inf")
    certified_lower_bound = float("inf")
    stack = [(0.0, 1.0, 0)]
    while stack:
        t0, t1, depth = stack.pop()
        checked += 1
        c0 = capsule_clearance(
            first_start.interpolate(first_stop, t0),
            second_start.interpolate(second_stop, t0),
        )
        c1 = capsule_clearance(
            first_start.interpolate(first_stop, t1),
            second_start.interpolate(second_stop, t1),
        )
        observed_minimum = min(observed_minimum, c0, c1)
        if c0 <= 0.0:
            return ContinuousCollisionResult(
                CollisionStatus.COLLISION,
                observed_minimum,
                t0,
                checked,
                "ENDPOINT_OR_SUBDIVISION_WITNESS",
            )
        if c1 <= 0.0:
            return ContinuousCollisionResult(
                CollisionStatus.COLLISION,
                observed_minimum,
                t1,
                checked,
                "ENDPOINT_OR_SUBDIVISION_WITNESS",
            )
        dt = t1 - t0
        interval_lower_bound = min(c0, c1) - speed_bound * dt
        if interval_lower_bound > 0.0:
            certified_lower_bound = min(certified_lower_bound, interval_lower_bound)
            continue
        middle = 0.5 * (t0 + t1)
        cm = capsule_clearance(
            first_start.interpolate(first_stop, middle),
            second_start.interpolate(second_stop, middle),
        )
        observed_minimum = min(observed_minimum, cm)
        if cm <= 0.0:
            return ContinuousCollisionResult(
                CollisionStatus.COLLISION,
                observed_minimum,
                middle,
                checked,
                "INTERIOR_WITNESS",
            )
        if dt <= interval_tolerance:
            return ContinuousCollisionResult(
                CollisionStatus.UNKNOWN,
                observed_minimum,
                middle,
                checked,
                "UNRESOLVED_NEAR_CONTACT_INTERVAL",
            )
        if depth >= max_depth:
            return ContinuousCollisionResult(
                CollisionStatus.UNKNOWN,
                observed_minimum,
                middle,
                checked,
                "MAX_SUBDIVISION_DEPTH",
            )
        stack.append((middle, t1, depth + 1))
        stack.append((t0, middle, depth + 1))
    return ContinuousCollisionResult(
        CollisionStatus.CLEAR,
        certified_lower_bound,
        None,
        checked,
        "LIPSCHITZ_INTERVALS_BOUNDED_CLEAR",
    )


def smooth_clearance(clearance: float, *, smoothing: float = 0.02) -> float:
    """Softplus distance surrogate for optimization only, never for verdicts."""

    if smoothing <= 0:
        raise ValueError("smoothing must be positive")
    return float(smoothing * np.logaddexp(0.0, clearance / smoothing))
