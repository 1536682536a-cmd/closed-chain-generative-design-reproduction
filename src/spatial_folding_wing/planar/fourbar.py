"""Analytic planar 4R closure helpers used by the frozen S01.5 benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt

import numpy as np
from numpy.typing import NDArray

Vector2 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FourBarGeometry:
    """Four-bar with ground pivots A=(0, 0), D=(ground, 0)."""

    ground: float
    input_link: float
    coupler: float
    output_link: float

    def __post_init__(self) -> None:
        if min(self.ground, self.input_link, self.coupler, self.output_link) <= 0.0:
            raise ValueError("all four-bar lengths must be positive")


@dataclass(frozen=True, slots=True)
class FourBarConfiguration:
    input_angle: float
    coupler_angle: float
    output_angle: float
    moving_pivot_b: Vector2
    moving_pivot_c: Vector2
    assembly_sign: int

    @property
    def jacobian_determinant_sign(self) -> int:
        determinant = sin(self.coupler_angle - self.output_angle)
        return 1 if determinant > 0.0 else -1 if determinant < 0.0 else 0


def closure_residual(
    geometry: FourBarGeometry,
    input_angle: float,
    coupler_angle: float,
    output_angle: float,
) -> Vector2:
    """Return Phi(theta, beta, gamma) for A-B-C-D-A."""

    return np.array(
        [
            geometry.input_link * cos(input_angle)
            + geometry.coupler * cos(coupler_angle)
            - geometry.output_link * cos(output_angle)
            - geometry.ground,
            geometry.input_link * sin(input_angle)
            + geometry.coupler * sin(coupler_angle)
            - geometry.output_link * sin(output_angle),
        ],
        dtype=float,
    )


def solve_configuration(
    geometry: FourBarGeometry,
    input_angle: float,
    *,
    assembly_sign: int,
) -> FourBarConfiguration:
    """Solve the two circle intersections and select one assembly branch.

    ``assembly_sign`` is the sign of cross(D-B, C-B). It is a branch selector,
    not a continuous-safety proof; certified continuation is specified in the
    S01.5 documents.
    """

    if assembly_sign not in {-1, 1}:
        raise ValueError("assembly_sign must be -1 or 1")
    b = np.array(
        [geometry.input_link * cos(input_angle), geometry.input_link * sin(input_angle)],
        dtype=float,
    )
    d = np.array([geometry.ground, 0.0], dtype=float)
    delta = d - b
    center_distance = hypot(float(delta[0]), float(delta[1]))
    lower = abs(geometry.coupler - geometry.output_link)
    upper = geometry.coupler + geometry.output_link
    if not lower < center_distance < upper:
        raise ValueError("input angle has no non-tangent four-bar assembly")

    along = (geometry.coupler**2 - geometry.output_link**2 + center_distance**2) / (
        2.0 * center_distance
    )
    height = sqrt(max(0.0, geometry.coupler**2 - along**2))
    unit = delta / center_distance
    perpendicular = np.array([-unit[1], unit[0]], dtype=float)
    c = b + along * unit + assembly_sign * height * perpendicular
    beta = atan2(float(c[1] - b[1]), float(c[0] - b[0]))
    gamma = atan2(float(c[1] - d[1]), float(c[0] - d[0]))
    return FourBarConfiguration(
        input_angle=float(input_angle),
        coupler_angle=beta,
        output_angle=gamma,
        moving_pivot_b=b,
        moving_pivot_c=c,
        assembly_sign=assembly_sign,
    )
