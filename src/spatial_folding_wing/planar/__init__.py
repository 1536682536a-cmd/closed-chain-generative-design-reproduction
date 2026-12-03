"""Isolated planar S01.5 geometry and four-bar helpers."""

from spatial_folding_wing.planar.fourbar import (
    FourBarConfiguration,
    FourBarGeometry,
    closure_residual,
    solve_configuration,
)
from spatial_folding_wing.planar.geometry import (
    Capsule2D,
    CircleZone,
    capsule_circle_margin,
)

__all__ = [
    "Capsule2D",
    "CircleZone",
    "FourBarConfiguration",
    "FourBarGeometry",
    "capsule_circle_margin",
    "closure_residual",
    "solve_configuration",
]
