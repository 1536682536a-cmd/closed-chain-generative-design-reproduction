"""Small independent interval benchmark for an augmented closure system.

The benchmark uses the unit-circle closure equations ``x**2 + y**2 - 1`` and
``x - t``.  It checks interval containment only; it is deliberately separate
from the high-R Krawczyk certificate and carries no proof authority.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, cos, floor, isfinite, nextafter, pi, sin

import numpy as np

from .continuous_fourbar import FourBarBranchModel
from .interval_pseudo_arclength import (
    augment_interval_residual,
    pseudo_arclength_hyperplane_interval,
)


@dataclass(frozen=True, slots=True)
class FourBarAugmentedKrawczykContract:
    """Explicit variable/residual contract for a future proof adapter."""

    state_variable_names: tuple[str, ...]
    residual_names: tuple[str, ...]
    parameter_name: str
    parameter_is_internal: bool
    square_system: bool
    authority: str = "CONTRACT_ONLY_NOT_CERTIFIED"

    def payload(self) -> dict[str, object]:
        return {
            "state_variable_names": list(self.state_variable_names),
            "residual_names": list(self.residual_names),
            "parameter_name": self.parameter_name,
            "parameter_is_internal": self.parameter_is_internal,
            "square_system": self.square_system,
            "verification_authority": self.authority,
        }


def fourbar_augmented_krawczyk_contract(
    *, parameter_is_internal: bool = True,
) -> FourBarAugmentedKrawczykContract:
    """Describe mapping choices without running a proof."""

    state = ("B.x", "B.y", "C.x", "C.y", "t") if parameter_is_internal else (
        "B.x", "B.y", "C.x", "C.y"
    )
    residual = (
        "drive_x", "drive_y", "coupler_length_squared", "output_length_squared",
        "pseudo_arclength_hyperplane",
    )
    return FourBarAugmentedKrawczykContract(
        state_variable_names=state,
        residual_names=residual,
        parameter_name="t",
        parameter_is_internal=parameter_is_internal,
        square_system=len(state) == len(residual),
    )


def _validate_pair(bound: Sequence[float], name: str) -> tuple[float, float]:
    values = tuple(float(value) for value in bound)
    if len(values) != 2 or not all(isfinite(value) for value in values):
        raise ValueError(f"{name} must be a finite interval pair")
    if values[0] > values[1]:
        raise ValueError(f"{name} must be ordered")
    return values


def _square_interval(bound: tuple[float, float]) -> tuple[float, float]:
    lower, upper = bound
    if lower <= 0.0 <= upper:
        low = 0.0
    else:
        low = min(lower * lower, upper * upper)
    high = max(lower * lower, upper * upper)
    return nextafter(low, -float("inf")), nextafter(high, float("inf"))


def unit_circle_closure_interval(
    state_bounds: Sequence[Sequence[float]],
    parameter_bounds: Sequence[float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return an outward-rounded interval enclosure of the unit-circle closure."""

    if len(state_bounds) != 2:
        raise ValueError("unit-circle state must contain x and y bounds")
    x = _validate_pair(state_bounds[0], "x bounds")
    y = _validate_pair(state_bounds[1], "y bounds")
    parameter = _validate_pair(parameter_bounds, "parameter bounds")
    x_square = _square_interval(x)
    y_square = _square_interval(y)
    radius = (
        nextafter(x_square[0] + y_square[0] - 1.0, -float("inf")),
        nextafter(x_square[1] + y_square[1] - 1.0, float("inf")),
    )
    x_minus_t = (
        nextafter(x[0] - parameter[1], -float("inf")),
        nextafter(x[1] - parameter[0], float("inf")),
    )
    return radius, x_minus_t


def unit_circle_augmented_interval(
    anchor: Sequence[float],
    tangent_bounds: Sequence[Sequence[float]],
    state_bounds: Sequence[Sequence[float]],
    parameter_bounds: Sequence[float],
    arc_interval: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    """Combine unit-circle closure and pseudo-arclength residual intervals."""

    closure = unit_circle_closure_interval(state_bounds, parameter_bounds)
    hyperplane = pseudo_arclength_hyperplane_interval(
        anchor, tangent_bounds, state_bounds, parameter_bounds, arc_interval
    )
    return augment_interval_residual(closure, hyperplane)


def _trig_interval(bound: tuple[float, float], *, sine: bool) -> tuple[float, float]:
    """Conservatively enclose sine or cosine on a finite angle interval."""

    start, end = bound
    phase = -pi / 2.0 if sine else 0.0
    points = [start, end]
    first = ceil((start - phase) / pi)
    last = floor((end - phase) / pi)
    points.extend(phase + index * pi for index in range(first, last + 1))
    values = tuple((sin(point) if sine else cos(point)) for point in points)
    return nextafter(min(values), -float("inf")), nextafter(max(values), float("inf"))


def _interval_sub(
    left: tuple[float, float], right: tuple[float, float]
) -> tuple[float, float]:
    return nextafter(left[0] - right[1], -float("inf")), nextafter(
        left[1] - right[0], float("inf")
    )


def _interval_add(
    left: tuple[float, float], right: tuple[float, float]
) -> tuple[float, float]:
    return nextafter(left[0] + right[0], -float("inf")), nextafter(
        left[1] + right[1], float("inf")
    )


def _interval_mul(
    left: tuple[float, float], right: tuple[float, float]
) -> tuple[float, float]:
    products = (
        left[0] * right[0], left[0] * right[1], left[1] * right[0], left[1] * right[1]
    )
    return nextafter(min(products), -float("inf")), nextafter(max(products), float("inf"))


def fourbar_closure_interval(
    model: FourBarBranchModel,
    state_bounds: Sequence[Sequence[float]],
    parameter_bounds: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    """Enclose driven 4R closure residuals over one state/parameter box.

    State ordering is ``B.x, B.y, C.x, C.y``.  The four residuals encode the
    input drive and the two moving-link length constraints.  This is an
    independent benchmark evaluator, not a Krawczyk certificate.
    """

    if len(state_bounds) != 4:
        raise ValueError("4R state must contain B.x, B.y, C.x, and C.y bounds")
    bounds = tuple(_validate_pair(bound, "state bound") for bound in state_bounds)
    parameter = _validate_pair(parameter_bounds, "parameter bounds")
    angle = _interval_add(
        (model.input_initial_angle_rad, model.input_initial_angle_rad),
        _interval_mul(
            (model.input_sweep_rad, model.input_sweep_rad), parameter
        ),
    )
    cosine = _trig_interval(angle, sine=False)
    sine = _trig_interval(angle, sine=True)
    anchor_x = (model.fixed_input_joint[0], model.fixed_input_joint[0])
    anchor_y = (model.fixed_input_joint[1], model.fixed_input_joint[1])
    drive_x = _interval_sub(bounds[0], _interval_add(anchor_x, _interval_mul((model.input_length, model.input_length), cosine)))
    drive_y = _interval_sub(bounds[1], _interval_add(anchor_y, _interval_mul((model.input_length, model.input_length), sine)))
    dx = _interval_sub(bounds[2], bounds[0])
    dy = _interval_sub(bounds[3], bounds[1])
    coupler = _interval_sub(_interval_add(_interval_mul(dx, dx), _interval_mul(dy, dy)), (model.coupler_length**2, model.coupler_length**2))
    output_dx = _interval_sub(bounds[2], (model.fixed_output_joint[0], model.fixed_output_joint[0]))
    output_dy = _interval_sub(bounds[3], (model.fixed_output_joint[1], model.fixed_output_joint[1]))
    output = _interval_sub(_interval_add(_interval_mul(output_dx, output_dx), _interval_mul(output_dy, output_dy)), (model.output_length**2, model.output_length**2))
    return drive_x, drive_y, coupler, output


def fourbar_augmented_interval(
    model: FourBarBranchModel,
    anchor: Sequence[float],
    tangent_bounds: Sequence[Sequence[float]],
    state_bounds: Sequence[Sequence[float]],
    parameter_bounds: Sequence[float],
    arc_interval: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    """Combine driven 4R closure intervals with the pseudo-arclength scalar."""

    closure = fourbar_closure_interval(model, state_bounds, parameter_bounds)
    hyperplane = pseudo_arclength_hyperplane_interval(
        anchor, tangent_bounds, state_bounds, parameter_bounds, arc_interval
    )
    return augment_interval_residual(closure, hyperplane)


def fourbar_augmented_residual(
    model: FourBarBranchModel,
    anchor: Sequence[float],
    tangent: Sequence[float],
    state: Sequence[float],
    parameter: float,
    arc_value: float,
) -> tuple[float, ...]:
    """Evaluate the 4R closure plus pseudo-arclength residual at one point.

    The variable ordering is ``(B.x, B.y, C.x, C.y, t)``.  This is a point
    algebra benchmark only; it carries no interval or certificate authority.
    """

    if len(state) != 4:
        raise ValueError("4R state must contain four values")
    if len(anchor) != 5 or len(tangent) != 5:
        raise ValueError("anchor and tangent must contain five values")
    values = tuple(float(value) for value in (*state, parameter))
    if not all(isfinite(value) for value in (*values, *anchor, *tangent, arc_value)):
        raise ValueError("residual inputs must be finite")
    x, y, cx, cy = (float(value) for value in state)
    angle = model.input_initial_angle_rad + model.input_sweep_rad * float(parameter)
    return (
        x - model.fixed_input_joint[0] - model.input_length * cos(angle),
        y - model.fixed_input_joint[1] - model.input_length * sin(angle),
        (cx - x) ** 2 + (cy - y) ** 2 - model.coupler_length**2,
        (cx - model.fixed_output_joint[0]) ** 2
        + (cy - model.fixed_output_joint[1]) ** 2
        - model.output_length**2,
        sum(direction * (value - reference) for direction, value, reference in zip(
            tangent, values, anchor, strict=True
        ))
        - float(arc_value),
    )


def fourbar_augmented_jacobian(
    model: FourBarBranchModel,
    anchor: Sequence[float],
    tangent: Sequence[float],
    state: Sequence[float],
    parameter: float,
) -> tuple[tuple[float, ...], ...]:
    """Return the analytic point Jacobian of the augmented 4R residual.

    Columns are ``(B.x, B.y, C.x, C.y, t)`` and rows match
    :func:`fourbar_augmented_residual`.  The anchor is accepted to keep the
    contract parallel with the residual function; it does not affect the
    Jacobian.  This function is intentionally independent of the Krawczyk
    implementation and is not itself a proof.
    """

    if len(state) != 4:
        raise ValueError("4R state must contain four values")
    if len(anchor) != 5 or len(tangent) != 5:
        raise ValueError("anchor and tangent must contain five values")
    values = tuple(float(value) for value in (*state, parameter))
    if not all(isfinite(value) for value in (*values, *anchor, *tangent)):
        raise ValueError("Jacobian inputs must be finite")
    x, y, cx, cy = values[:4]
    angle = model.input_initial_angle_rad + model.input_sweep_rad * values[4]
    dx, dy = cx - x, cy - y
    out_x = cx - model.fixed_output_joint[0]
    out_y = cy - model.fixed_output_joint[1]
    return (
        (1.0, 0.0, 0.0, 0.0, model.input_length * model.input_sweep_rad * sin(angle)),
        (0.0, 1.0, 0.0, 0.0, -model.input_length * model.input_sweep_rad * cos(angle)),
        (-2.0 * dx, -2.0 * dy, 2.0 * dx, 2.0 * dy, 0.0),
        (0.0, 0.0, 2.0 * out_x, 2.0 * out_y, 0.0),
        tuple(float(value) for value in tangent),
    )


@dataclass(frozen=True, slots=True)
class FourBarAugmentedKrawczykResult:
    """Fail-closed single-box Krawczyk result for the independent 4R model."""

    status: str
    strict_inclusion: bool
    contraction_bound: float | None
    state_bounds: tuple[tuple[float, float], ...]
    parameter_bounds: tuple[float, float]
    arc_interval: tuple[float, float]
    image_bounds: tuple[tuple[float, float], ...] | None
    reason_codes: tuple[str, ...]
    verification_authority: str = "INDEPENDENT_4R_AUGMENTED_KRAWCZYK_BENCHMARK"

    def payload(self) -> dict[str, object]:
        return {
            "status": self.status,
            "strict_inclusion": self.strict_inclusion,
            "contraction_bound": self.contraction_bound,
            "state_bounds": [list(bound) for bound in self.state_bounds],
            "parameter_bounds": list(self.parameter_bounds),
            "arc_interval": list(self.arc_interval),
            "image_bounds": (
                [list(bound) for bound in self.image_bounds]
                if self.image_bounds is not None else None
            ),
            "reason_codes": list(self.reason_codes),
            "verification_authority": self.verification_authority,
        }


def certify_fourbar_augmented_box(
    model: FourBarBranchModel,
    anchor: Sequence[float],
    tangent_bounds: Sequence[Sequence[float]],
    state_bounds: Sequence[Sequence[float]],
    parameter_bounds: Sequence[float],
    arc_interval: Sequence[float],
) -> FourBarAugmentedKrawczykResult:
    """Run a strict Krawczyk inclusion on one independent 4R 5x5 box.

    The continuation parameter is internal to the augmented unknown vector;
    the fifth equation is the pseudo-arclength hyperplane.  This function is
    intentionally separate from the high-R certificate and does not establish
    a branch, linkage, or collision result.
    """

    try:
        states = tuple(_validate_pair(bound, "state bound") for bound in state_bounds)
        parameter = _validate_pair(parameter_bounds, "parameter bounds")
        arc = _validate_pair(arc_interval, "arc interval")
        tangent = tuple(_validate_pair(bound, "tangent bound") for bound in tangent_bounds)
        if len(states) != 4 or len(tangent) != 5 or len(anchor) != 5:
            raise ValueError("4R augmented box dimensions do not match")
        anchor_values = tuple(float(value) for value in anchor)
        if not all(isfinite(value) for value in anchor_values):
            raise ValueError("anchor must be finite")
        center = tuple((lower + upper) / 2.0 for lower, upper in (*states, parameter))
        center_tangent = tuple((lower + upper) / 2.0 for lower, upper in tangent)
        center_arc = (arc[0] + arc[1]) / 2.0
        point_jacobian = np.asarray(
            fourbar_augmented_jacobian(
                model, anchor_values, center_tangent, center[:4], center[4]
            ),
            dtype=float,
        )
        preconditioner = np.linalg.inv(point_jacobian)
        if not np.all(np.isfinite(preconditioner)):
            raise ValueError("point Jacobian inverse is non-finite")
        jacobian = _fourbar_augmented_jacobian_interval(
            model, tangent, states, parameter
        )
        error_matrix = _interval_identity_minus_product(preconditioner, jacobian)
        contraction = max(
            sum(max(abs(lower), abs(upper)) for lower, upper in row)
            for row in error_matrix
        )
        residual = fourbar_augmented_residual(
            model, anchor_values, center_tangent, center[:4], center[4], center_arc
        )
        correction = _point_matrix_interval_vector(preconditioner, tuple((value, value) for value in residual))
        displacement = tuple(
            (lower - value, upper - value)
            for (lower, upper), value in zip((*states, parameter), center, strict=True)
        )
        remainder = _interval_matrix_vector(error_matrix, displacement)
        image = tuple(
            _interval_add_pair(
                (value, value),
                _interval_sub_pair(_interval_negate_pair(corr), (-rem[1], -rem[0]))
            )
            for value, corr, rem in zip(center, correction, remainder, strict=True)
        )
        strict = all(
            lower > box[0] and upper < box[1]
            for (lower, upper), box in zip(image, (*states, parameter), strict=True)
        )
        if not isfinite(contraction) or contraction >= 1.0:
            return FourBarAugmentedKrawczykResult(
                "UNKNOWN", False, float(contraction), states, parameter, arc, image,
                ("KRAWCZYK_CONTRACTION_NOT_STRICT",),
            )
        if not strict:
            return FourBarAugmentedKrawczykResult(
                "UNKNOWN", False, float(contraction), states, parameter, arc, image,
                ("KRAWCZYK_INCLUSION_NOT_STRICT",),
            )
        return FourBarAugmentedKrawczykResult(
            "CERTIFIED", True, float(contraction), states, parameter, arc, image,
            ("STRICT_KRAWCZYK_INCLUSION", "NO_FINITE_SAMPLING_USED"),
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return FourBarAugmentedKrawczykResult(
            "UNKNOWN", False, None,
            tuple(tuple(float(value) for value in bound) for bound in state_bounds),
            tuple(float(value) for value in parameter_bounds),
            tuple(float(value) for value in arc_interval), None,
            (f"FAIL_CLOSED:{type(error).__name__}:{error}",),
        )


def _fourbar_augmented_jacobian_interval(
    model: FourBarBranchModel,
    tangent: Sequence[tuple[float, float]],
    states: Sequence[tuple[float, float]],
    parameter: tuple[float, float],
) -> tuple[tuple[tuple[float, float], ...], ...]:
    x, y, cx, cy = states
    angle = _interval_add_pair(
        (model.input_initial_angle_rad, model.input_initial_angle_rad),
        _interval_mul_pair((model.input_sweep_rad, model.input_sweep_rad), parameter),
    )
    sine = _trig_interval(angle, sine=True)
    cosine = _trig_interval(angle, sine=False)
    dx = _interval_sub_pair(cx, x)
    dy = _interval_sub_pair(cy, y)
    out_x = _interval_sub_pair(cx, (model.fixed_output_joint[0], model.fixed_output_joint[0]))
    out_y = _interval_sub_pair(cy, (model.fixed_output_joint[1], model.fixed_output_joint[1]))
    return (
        ((1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), _interval_scale_pair(sine, model.input_length * model.input_sweep_rad)),
        ((0.0, 0.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), _interval_scale_pair(cosine, -model.input_length * model.input_sweep_rad)),
        (_interval_scale_pair(dx, -2.0), _interval_scale_pair(dy, -2.0), _interval_scale_pair(dx, 2.0), _interval_scale_pair(dy, 2.0), (0.0, 0.0)),
        ((0.0, 0.0), (0.0, 0.0), _interval_scale_pair(out_x, 2.0), _interval_scale_pair(out_y, 2.0), (0.0, 0.0)),
        tuple(tangent),
    )


def _interval_add_pair(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    return nextafter(left[0] + right[0], -float("inf")), nextafter(left[1] + right[1], float("inf"))


def _interval_sub_pair(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    return nextafter(left[0] - right[1], -float("inf")), nextafter(left[1] - right[0], float("inf"))


def _interval_mul_pair(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    values = (left[0] * right[0], left[0] * right[1], left[1] * right[0], left[1] * right[1])
    return nextafter(min(values), -float("inf")), nextafter(max(values), float("inf"))


def _interval_scale_pair(value: tuple[float, float], scalar: float) -> tuple[float, float]:
    return _interval_mul_pair(value, (scalar, scalar))


def _interval_negate_pair(value: tuple[float, float]) -> tuple[float, float]:
    return (-value[1], -value[0])


def _interval_identity_minus_product(
    point: np.ndarray,
    interval: tuple[tuple[tuple[float, float], ...], ...],
) -> tuple[tuple[tuple[float, float], ...], ...]:
    size = len(interval)
    result = []
    for row_index in range(size):
        row = []
        for column_index in range(size):
            total = (0.0, 0.0)
            for k in range(size):
                total = _interval_add_pair(
                    total,
                    _interval_scale_pair(interval[k][column_index], float(point[row_index, k])),
                )
            row.append(_interval_sub_pair((1.0 if row_index == column_index else 0.0,) * 2, total))
        result.append(tuple(row))
    return tuple(result)


def _point_matrix_interval_vector(
    matrix: np.ndarray, vector: tuple[tuple[float, float], ...]
) -> tuple[tuple[float, float], ...]:
    result = []
    for row in matrix:
        total = (0.0, 0.0)
        for coefficient, value in zip(row, vector, strict=True):
            total = _interval_add_pair(total, _interval_scale_pair(value, float(coefficient)))
        result.append(total)
    return tuple(result)


def _interval_matrix_vector(
    matrix: tuple[tuple[tuple[float, float], ...], ...],
    vector: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    result = []
    for row in matrix:
        total = (0.0, 0.0)
        for coefficient, value in zip(row, vector, strict=True):
            total = _interval_add_pair(total, _interval_mul_pair(coefficient, value))
        result.append(total)
    return tuple(result)
