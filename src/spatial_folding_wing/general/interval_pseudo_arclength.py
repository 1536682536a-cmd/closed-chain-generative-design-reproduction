"""Fail-closed contracts for interval pseudo-arclength box proposals.

This module deliberately stops before interval certification.  It converts a
finite state/parameter point and a normalized tangent into a conservative box
proposal for a future augmented Krawczyk kernel.  No proposal returned here
has proof authority.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, nextafter

import numpy as np


@dataclass(frozen=True, slots=True)
class PseudoArclengthBoxProposal:
    arc_interval: tuple[float, float]
    state_bounds: tuple[tuple[float, float], ...]
    parameter_bounds: tuple[float, float]
    tangent_bounds: tuple[tuple[float, float], ...]
    status: str = "PROPOSAL_ONLY_NOT_CERTIFIED"

    def payload(self) -> dict[str, object]:
        return {
            "arc_interval": list(self.arc_interval),
            "state_bounds": [list(bound) for bound in self.state_bounds],
            "parameter_bounds": list(self.parameter_bounds),
            "tangent_bounds": [list(bound) for bound in self.tangent_bounds],
            "status": self.status,
            "proof_authority": "NONE_FINITE_NUMERICAL_PROTOTYPE_ONLY",
        }


def pseudo_arclength_hyperplane_interval(
    anchor: Sequence[float],
    tangent_bounds: Sequence[Sequence[float]],
    state_bounds: Sequence[Sequence[float]],
    parameter_bounds: Sequence[float],
    arc_interval: Sequence[float],
) -> tuple[float, float]:
    """Outward-rounded interval for ``tau·(u-anchor)-s``.

    This is only the added scalar equation in a future augmented system.  It
    does not evaluate or certify the mechanism closure residuals.
    """

    center = np.asarray(tuple(anchor), dtype=float)
    state = tuple(tuple(float(value) for value in bound) for bound in state_bounds)
    tangent = tuple(tuple(float(value) for value in bound) for bound in tangent_bounds)
    parameter = tuple(float(value) for value in parameter_bounds)
    arc = tuple(float(value) for value in arc_interval)
    if center.ndim != 1 or len(state) + 1 != len(tangent) or len(center) != len(tangent):
        raise ValueError("augmented interval dimensions do not match")
    if len(parameter) != 2 or len(arc) != 2:
        raise ValueError("parameter and arc intervals must be pairs")
    if not np.all(np.isfinite(center)):
        raise ValueError("anchor must be finite")
    for bounds in (*state, *tangent, parameter, arc):
        if len(bounds) != 2 or not all(isfinite(value) for value in bounds) or bounds[0] > bounds[1]:
            raise ValueError("interval bounds must be finite and ordered")
    lower = 0.0
    upper = 0.0
    for index, bounds in enumerate((*state, parameter)):
        shifted = (bounds[0] - center[index], bounds[1] - center[index])
        products = (
            tangent[index][0] * shifted[0], tangent[index][0] * shifted[1],
            tangent[index][1] * shifted[0], tangent[index][1] * shifted[1],
        )
        lower += min(products)
        upper += max(products)
    return nextafter(lower - arc[1], -float("inf")), nextafter(upper - arc[0], float("inf"))


def augment_interval_residual(
    closure_bounds: Sequence[Sequence[float]],
    hyperplane_bound: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    """Append the pseudo-arclength scalar equation to closure intervals.

    ``closure_bounds`` must come from an outward-rounded closure evaluator.
    This function only validates and combines those intervals; it does not
    certify a root or infer that the augmented system is nonsingular.
    """

    normalized = tuple(
        (float(bound[0]), float(bound[1]))
        for bound in closure_bounds
    )
    hyperplane = tuple(float(value) for value in hyperplane_bound)
    if len(hyperplane) != 2:
        raise ValueError("hyperplane interval must be a pair")
    for lower, upper in (*normalized, hyperplane):
        if not isfinite(lower) or not isfinite(upper) or lower > upper:
            raise ValueError("residual intervals must be finite and ordered")
    return normalized + (hyperplane,)


def propose_pseudo_arclength_box(
    state: Sequence[float],
    parameter: float,
    tangent: Sequence[float],
    *,
    arc_half_width: float,
    state_padding: float,
    parameter_padding: float,
    tangent_padding: float,
) -> PseudoArclengthBoxProposal:
    """Build a bounded box around a finite pseudo-arclength predictor.

    The first ``len(state)`` tangent components apply to the state and the
    final component applies to the scalar continuation parameter.  Padding is
    added symmetrically, so omitted interval dependencies cannot be mistaken
    for a proof enclosure.
    """

    values = np.asarray(tuple(state), dtype=float)
    direction = np.asarray(tuple(tangent), dtype=float)
    if values.ndim != 1 or direction.shape != (len(values) + 1,):
        raise ValueError("tangent must contain one state component plus parameter component")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(direction)) or not isfinite(parameter):
        raise ValueError("state, parameter, and tangent must be finite")
    norm = float(np.linalg.norm(direction))
    if not isfinite(norm) or norm <= 0.0:
        raise ValueError("tangent must be finite and nonzero")
    if any(
        not isfinite(value) or value <= 0.0
        for value in (arc_half_width, state_padding, parameter_padding, tangent_padding)
    ):
        raise ValueError("all proposal widths must be finite and positive")
    unit = direction / norm
    arc = (-arc_half_width, arc_half_width)
    predicted_state = values + arc_half_width * unit[:-1]
    predicted_parameter = parameter + arc_half_width * float(unit[-1])
    state_bounds = tuple(
        (float(min(values[index], predicted_state[index])) - state_padding,
         float(max(values[index], predicted_state[index])) + state_padding)
        for index in range(len(values))
    )
    tangent_bounds = tuple(
        (float(component) - tangent_padding, float(component) + tangent_padding)
        for component in unit
    )
    return PseudoArclengthBoxProposal(
        arc,
        state_bounds,
        (predicted_parameter - parameter_padding, predicted_parameter + parameter_padding),
        tangent_bounds,
    )
