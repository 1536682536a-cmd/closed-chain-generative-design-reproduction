"""Rigorous implicit-rate bounds for a certified high-R branch cell.

The moving-wing translation and intermediate-body poses are implicit state
variables of the closure equations.  This module differentiates those exact
equations and encloses ``z'`` with interval arithmetic.  It deliberately does
not infer a rate from neighbouring solved poses or finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, inf, isfinite, nextafter, pi
from typing import Any

import numpy as np

from spatial_folding_wing.collision.common_edge_departure import (
    CommonEdgeDepartureCertificate,
    CommonEdgeIntervalBound,
)

from .highr_dimensional import HighRDimensionalSeed
from .highr_interval_branch_certificate import (
    HighRIntervalBranchCertificate,
    IntervalBranchCellWitness,
    _certify_cell_once,
    _cos_interval,
    _down,
    _identity_minus_point_interval_product,
    _Interval,
    _interval_jacobian,
    _interval_matrix_vector,
    _interval_poses,
    _point_matrix_interval_vector,
    _sin_interval,
    _strict_diagonal_similarity_infinity_bound,
    _up,
)


@dataclass(frozen=True, slots=True)
class HighRImplicitStateDerivativeCertificate:
    """Outward-rounded enclosure of every implicit state derivative."""

    status: str
    parameter_interval: tuple[float, float] | None
    state_variable_names: tuple[str, ...]
    derivative_bounds: tuple[tuple[float, float], ...]
    contraction_bound: float | None
    scaled_radius_bound: float | None
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verification_authority": (
                "INTERVAL_IMPLICIT_DERIVATIVE_FIXED_POINT"
                if self.status == "CERTIFIED"
                else "FAIL_CLOSED_IMPLICIT_DERIVATIVE_GATE"
            ),
            "parameter_interval": (
                list(self.parameter_interval)
                if self.parameter_interval is not None
                else None
            ),
            "state_variable_names": list(self.state_variable_names),
            "derivative_bounds": [list(bound) for bound in self.derivative_bounds],
            "contraction_bound": self.contraction_bound,
            "scaled_radius_bound": self.scaled_radius_bound,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True, slots=True)
class HighRCommonEdgeSupportDepartureCertificate:
    """Support-axis proof of departure from an initial common edge."""

    status: str
    outward_normal: tuple[float, float] | None
    fixed_support: float | None
    interval_bounds: tuple[CommonEdgeIntervalBound, ...]
    derivative_certified_cell_count: int
    direct_support_certified_cell_count: int
    reason_codes: tuple[str, ...]


def as_common_edge_departure_certificate(
    certificate: HighRCommonEdgeSupportDepartureCertificate,
) -> CommonEdgeDepartureCertificate:
    """Expose a successful high-R proof through the public verifier contract."""

    certified = certificate.status == "CERTIFIED"
    return CommonEdgeDepartureCertificate(
        proof_scope="CONTINUOUS_INTERVAL_BOUNDS" if certified else "UNKNOWN",
        proof_authority="INTERVAL_ARITHMETIC_SIGNED_SEPARATION_BOUND",
        continuous_bounds_certified=certified,
        interval_bounds=certificate.interval_bounds if certified else (),
    )


def certify_high_r_common_edge_support_departure(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    fixed_boundary: tuple[tuple[float, float], ...],
    moving_boundary_local: tuple[tuple[float, float], ...],
    initial_common_edge: tuple[tuple[float, float], tuple[float, float]],
    branch_certificate: HighRIntervalBranchCertificate,
    tolerance: float = 1e-9,
) -> HighRCommonEdgeSupportDepartureCertificate:
    """Prove common-edge departure using one separating support axis.

    Cells whose direct pose-box support bound is negative are recovered only
    by an analytic interval implicit-derivative bound propagated from the
    preceding endpoint.  No sampled displacement is used.
    """

    if branch_certificate.status != "CERTIFIED" or not branch_certificate.cells:
        return _departure_unknown("FULL_DOMAIN_BRANCH_CERTIFICATE_REQUIRED")
    try:
        fixed = _valid_vertices(fixed_boundary)
        moving = _valid_vertices(moving_boundary_local)
        edge_a, edge_b = initial_common_edge
        dx = float(edge_b[0]) - float(edge_a[0])
        dy = float(edge_b[1]) - float(edge_a[1])
    except (TypeError, ValueError):
        return _departure_unknown("COMMON_EDGE_GEOMETRY_INVALID")
    if not isfinite(tolerance) or tolerance <= 0.0 or hypot(dx, dy) <= 0.0:
        return _departure_unknown("COMMON_EDGE_GEOMETRY_INVALID")
    candidates = (_normalised_normal((dy, -dx)), _normalised_normal((-dy, dx)))
    pose = seed.initial_moving_pose
    initial_angle = _Interval.point(float(pose.angle_rad))
    orientation: tuple[tuple[float, float], float] | None = None
    for normal in candidates:
        support = normal[0] * float(edge_a[0]) + normal[1] * float(edge_a[1])
        fixed_max = max(normal[0] * x + normal[1] * y for x, y in fixed)
        moving_min = bound_moving_polygon_support_separation(
            outward_normal=normal,
            fixed_support=support,
            moving_boundary_local=moving,
            moving_translation_bounds=((pose.x, pose.x), (pose.y, pose.y)),
            moving_angle_interval=(initial_angle.lower, initial_angle.upper),
        )
        if fixed_max <= support + tolerance and moving_min >= -tolerance:
            orientation = normal, support
            break
    if orientation is None:
        return _departure_unknown("COMMON_EDGE_SUPPORT_ORIENTATION_NOT_PROVEN")
    normal, support = orientation

    angular_rate = (
        float(target_rotation_deg) * pi / 180.0 - float(pose.angle_rad)
    )
    previous_upper: float | None = None
    propagated_start = 0.0
    bounds: list[CommonEdgeIntervalBound] = []
    derivative_count = 0
    direct_count = 0
    for index, cell in enumerate(branch_certificate.cells):
        lower, upper = cell.parameter_interval
        if previous_upper is not None and lower != previous_upper:
            return _departure_unknown("BRANCH_CELL_COVERAGE_NOT_CONTIGUOUS")
        if index == 0 and lower != 0.0:
            return _departure_unknown("FIRST_CELL_MUST_START_AT_ZERO")
        angle_bounds = (
            pose.angle_rad + lower * angular_rate,
            pose.angle_rad + upper * angular_rate,
        )
        direct = bound_moving_polygon_support_separation(
            outward_normal=normal,
            fixed_support=support,
            moving_boundary_local=moving,
            moving_translation_bounds=tuple(cell.state_bounds[:2]),
            moving_angle_interval=angle_bounds,
        )
        departure_rate: float | None = None
        if index == 0 or direct < 0.0:
            derivative = certify_high_r_implicit_state_derivative(
                seed, target_rotation_deg=target_rotation_deg, cell=cell
            )
            if derivative.status != "CERTIFIED":
                return _departure_unknown(
                    f"IMPLICIT_DERIVATIVE_NOT_PROVEN:{index}"
                )
            rate = bound_moving_polygon_support_rate(
                outward_normal=normal,
                moving_boundary_local=moving,
                moving_angle_interval=angle_bounds,
                prescribed_angular_rate=angular_rate,
                translation_derivative_bounds=tuple(derivative.derivative_bounds[:2]),
            )
            if rate <= 0.0:
                return _departure_unknown(f"OUTWARD_RATE_NOT_POSITIVE:{index}")
            interval_lower = propagated_start
            propagated_start = _down(
                propagated_start + _down(rate * (upper - lower))
            )
            derivative_count += 1
            if index == 0:
                departure_rate = rate
        else:
            interval_lower = direct
            propagated_start = direct
            direct_count += 1
        bounds.append(
            CommonEdgeIntervalBound(
                index, lower, upper, interval_lower, departure_rate
            )
        )
        previous_upper = upper
    return HighRCommonEdgeSupportDepartureCertificate(
        "CERTIFIED",
        normal,
        support,
        tuple(bounds),
        derivative_count,
        direct_count,
        (
            "COMMON_EDGE_SUPPORT_AXIS_SEPARATION_CERTIFIED",
            "ANALYTIC_INTERVAL_IMPLICIT_DERIVATIVE_USED",
            "NO_FINITE_DIFFERENCE_USED",
        ),
    )


def bound_moving_polygon_support_separation(
    *,
    outward_normal: tuple[float, float],
    fixed_support: float,
    moving_boundary_local: tuple[tuple[float, float], ...],
    moving_translation_bounds: tuple[tuple[float, float], tuple[float, float]],
    moving_angle_interval: tuple[float, float],
) -> float:
    """Lower-bound polygon separation along one fixed support normal.

    The bound is evaluated from the complete translation/angle box and every
    polygon vertex.  A non-negative result proves that the fixed support line
    separates the two polygon interiors throughout that pose box, provided
    the fixed polygon is wholly on the opposite side of ``fixed_support``.
    """

    normal = _normalised_normal(outward_normal)
    support = float(fixed_support)
    vertices = _valid_vertices(moving_boundary_local)
    translation = tuple(
        _Interval(float(lower), float(upper))
        for lower, upper in moving_translation_bounds
    )
    angle = _Interval(*map(float, moving_angle_interval))
    if (
        not isfinite(support)
        or len(translation) != 2
        or any(
            not isfinite(bound.lower)
            or not isfinite(bound.upper)
            or bound.lower > bound.upper
            for bound in (*translation, angle)
        )
    ):
        raise ValueError("support-separation inputs must be finite interval bounds")
    sine = _sin_interval(angle)
    cosine = _cos_interval(angle)
    lowers: list[float] = []
    for x, y in vertices:
        world_x = translation[0] + cosine.scale(x) - sine.scale(y)
        world_y = translation[1] + sine.scale(x) + cosine.scale(y)
        projected = world_x.scale(normal[0]) + world_y.scale(normal[1])
        lowers.append(_down(projected.lower - support))
    return min(lowers)


def bound_moving_polygon_support_rate(
    *,
    outward_normal: tuple[float, float],
    moving_boundary_local: tuple[tuple[float, float], ...],
    moving_angle_interval: tuple[float, float],
    prescribed_angular_rate: float,
    translation_derivative_bounds: tuple[
        tuple[float, float], tuple[float, float]
    ],
) -> float:
    """Lower-bound every moving-polygon vertex's outward velocity.

    This is an analytic rigid-body derivative bound.  The translation-rate
    box should come from :func:`certify_high_r_implicit_state_derivative`;
    sampled displacement differences are not accepted by that prover.
    """

    normal = _normalised_normal(outward_normal)
    vertices = _valid_vertices(moving_boundary_local)
    rate = float(prescribed_angular_rate)
    translation_rate = tuple(
        _Interval(float(lower), float(upper))
        for lower, upper in translation_derivative_bounds
    )
    angle = _Interval(*map(float, moving_angle_interval))
    if (
        not isfinite(rate)
        or len(translation_rate) != 2
        or any(
            not isfinite(bound.lower)
            or not isfinite(bound.upper)
            or bound.lower > bound.upper
            for bound in (*translation_rate, angle)
        )
    ):
        raise ValueError("support-rate inputs must be finite interval bounds")
    sine = _sin_interval(angle)
    cosine = _cos_interval(angle)
    lowers: list[float] = []
    for x, y in vertices:
        rotational_x = sine.scale(-x) - cosine.scale(y)
        rotational_y = cosine.scale(x) - sine.scale(y)
        velocity_x = translation_rate[0] + rotational_x.scale(rate)
        velocity_y = translation_rate[1] + rotational_y.scale(rate)
        projected = velocity_x.scale(normal[0]) + velocity_y.scale(normal[1])
        lowers.append(projected.lower)
    return min(lowers)


def certify_high_r_implicit_state_derivative(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    cell: IntervalBranchCellWitness,
) -> HighRImplicitStateDerivativeCertificate:
    """Enclose ``dz/dt`` throughout one already certified branch cell.

    With ``F(z,t)=0``, differentiating gives ``J z' = -F_t``.  A floating
    solution is used only as a centre.  The returned enclosure follows from
    the outward-rounded fixed-point equation

    ``delta = -C(F_t + J v0) + (I-CJ) delta``.

    A strict diagonally scaled infinity-norm contraction proves the stated
    radius.  The branch cell itself is independently rechecked before its
    state box is used.
    """

    intermediate = tuple(body for body in seed.body_ids if body not in {"G", "W"})
    names = ("W.x", "W.y") + tuple(
        name
        for body in intermediate
        for name in (f"{body}.x", f"{body}.y", f"{body}.angle")
    )
    if not isinstance(cell, IntervalBranchCellWitness) or not (
        cell.strict_krawczyk_inclusion
        and isfinite(cell.contraction_bound)
        and cell.contraction_bound < 1.0
    ):
        return _unknown(names, "CERTIFIED_BRANCH_CELL_REQUIRED")
    try:
        target_angle = float(target_rotation_deg) * pi / 180.0
        parameter = _Interval(*map(float, cell.parameter_interval))
        state_box = tuple(_Interval(*map(float, bound)) for bound in cell.state_bounds)
    except (TypeError, ValueError):
        return _unknown(names, "BRANCH_CELL_INVALID")
    if (
        not isfinite(target_angle)
        or not parameter.lower < parameter.upper
        or len(state_box) != len(names)
        or any(
            not isfinite(bound.lower)
            or not isfinite(bound.upper)
            or bound.lower >= bound.upper
            for bound in state_box
        )
    ):
        return _unknown(names, "BRANCH_CELL_INVALID")

    initial_angle = float(seed.initial_moving_pose.angle_rad)
    reverified, _image, error = _certify_cell_once(
        seed.joints,
        intermediate,
        initial_angle,
        target_angle,
        parameter,
        state_box,
        cell.cell_index,
        0,
    )
    if error is not None or reverified is None:
        return _unknown(names, f"BRANCH_CELL_REVERIFICATION_FAILED:{error}")

    centre = tuple((bound.lower + bound.upper) / 2.0 for bound in state_box)
    parameter_centre = _Interval.point((parameter.lower + parameter.upper) / 2.0)
    point_state = tuple(_Interval.point(value) for value in centre)
    midpoint_jacobian_interval = _interval_jacobian(
        seed.joints,
        intermediate,
        point_state,
        parameter_centre,
        initial_angle,
        target_angle,
    )
    midpoint_jacobian = np.asarray(
        [
            [(entry.lower + entry.upper) / 2.0 for entry in row]
            for row in midpoint_jacobian_interval
        ],
        dtype=float,
    )
    try:
        preconditioner = np.linalg.inv(midpoint_jacobian)
    except np.linalg.LinAlgError:
        return _unknown(names, "DERIVATIVE_PRECONDITIONER_UNAVAILABLE")
    if not np.all(np.isfinite(preconditioner)):
        return _unknown(names, "DERIVATIVE_PRECONDITIONER_UNAVAILABLE")

    jacobian = _interval_jacobian(
        seed.joints,
        intermediate,
        state_box,
        parameter,
        initial_angle,
        target_angle,
    )
    parameter_derivative = _interval_parameter_derivative(
        seed,
        intermediate,
        state_box,
        parameter,
        initial_angle,
        target_angle,
    )
    midpoint_parameter_derivative = np.asarray(
        [(bound.lower + bound.upper) / 2.0 for bound in parameter_derivative],
        dtype=float,
    )
    centre_rate = -(preconditioner @ midpoint_parameter_derivative)
    if not np.all(np.isfinite(centre_rate)):
        return _unknown(names, "DERIVATIVE_CENTRE_UNAVAILABLE")

    error_matrix = _identity_minus_point_interval_product(preconditioner, jacobian)
    absolute_error = tuple(
        tuple(entry.absolute_upper() for entry in row) for row in error_matrix
    )
    contraction, scaling = _strict_diagonal_similarity_infinity_bound(absolute_error)
    if not isfinite(contraction) or contraction >= 1.0:
        return _unknown(names, "DERIVATIVE_CONTRACTION_NOT_PROVEN")

    jacobian_centre_rate = _interval_matrix_vector(
        jacobian,
        tuple(_Interval.point(float(value)) for value in centre_rate),
    )
    residual = tuple(
        explicit + implicit
        for explicit, implicit in zip(
            parameter_derivative, jacobian_centre_rate, strict=True
        )
    )
    preconditioned_residual = _point_matrix_interval_vector(preconditioner, residual)
    scaled_correction = max(
        (
            _up(bound.absolute_upper() / scale)
            for bound, scale in zip(preconditioned_residual, scaling, strict=True)
        ),
        default=0.0,
    )
    denominator = _down(1.0 - contraction)
    if denominator <= 0.0:
        return _unknown(names, "DERIVATIVE_CONTRACTION_NOT_PROVEN")
    scaled_radius = _up(scaled_correction / denominator)
    if not isfinite(scaled_radius):
        return _unknown(names, "DERIVATIVE_RADIUS_NOT_FINITE")

    bounds = tuple(
        (
            nextafter(float(value) - _up(scale * scaled_radius), -inf),
            nextafter(float(value) + _up(scale * scaled_radius), inf),
        )
        for value, scale in zip(centre_rate, scaling, strict=True)
    )
    return HighRImplicitStateDerivativeCertificate(
        "CERTIFIED",
        (parameter.lower, parameter.upper),
        names,
        bounds,
        contraction,
        scaled_radius,
        (
            "BRANCH_CELL_STRICT_KRAWCZYK_REVERIFIED",
            "ANALYTIC_CLOSURE_PARAMETER_DERIVATIVE",
            "INTERVAL_IMPLICIT_STATE_DERIVATIVE_ENCLOSED",
            "NO_FINITE_DIFFERENCE_USED",
        ),
    )


def _interval_parameter_derivative(
    seed: HighRDimensionalSeed,
    intermediate: tuple[str, ...],
    state: tuple[_Interval, ...],
    parameter: _Interval,
    initial_angle: float,
    target_angle: float,
) -> tuple[_Interval, ...]:
    """Return the exact explicit partial ``F_t`` as interval bounds."""

    poses = _interval_poses(
        intermediate, state, parameter, initial_angle, target_angle
    )
    theta_rate = target_angle - initial_angle
    result: list[_Interval] = []
    for joint in seed.joints:
        dx = _Interval.point(0.0)
        dy = _Interval.point(0.0)
        for body, anchor, sign in (
            (joint.body_i, joint.local_anchor_i, 1.0),
            (joint.body_j, joint.local_anchor_j, -1.0),
        ):
            if body != "W":
                continue
            sine = _sin_interval(poses["W"][2])
            cosine = _cos_interval(poses["W"][2])
            anchor_dx = sine.scale(-anchor[0]) - cosine.scale(anchor[1])
            anchor_dy = cosine.scale(anchor[0]) - sine.scale(anchor[1])
            dx = dx + anchor_dx.scale(sign * theta_rate)
            dy = dy + anchor_dy.scale(sign * theta_rate)
        result.extend((dx, dy))
    return tuple(result)


def _normalised_normal(value: tuple[float, float]) -> tuple[float, float]:
    try:
        x, y = map(float, value)
    except (TypeError, ValueError):
        raise ValueError("outward normal must contain two finite values") from None
    magnitude = hypot(x, y)
    if not isfinite(magnitude) or magnitude <= 0.0:
        raise ValueError("outward normal must be finite and nonzero")
    return x / magnitude, y / magnitude


def _valid_vertices(
    values: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    try:
        vertices = tuple((float(x), float(y)) for x, y in values)
    except (TypeError, ValueError):
        raise ValueError("moving boundary vertices must be finite 2D points") from None
    if len(vertices) < 3 or any(
        not isfinite(x) or not isfinite(y) for x, y in vertices
    ):
        raise ValueError("moving boundary requires at least three finite vertices")
    return vertices


def _unknown(
    names: tuple[str, ...], reason: str
) -> HighRImplicitStateDerivativeCertificate:
    return HighRImplicitStateDerivativeCertificate(
        "UNKNOWN", None, names, (), None, None, (reason,)
    )


def _departure_unknown(
    reason: str,
) -> HighRCommonEdgeSupportDepartureCertificate:
    return HighRCommonEdgeSupportDepartureCertificate(
        "UNKNOWN", None, None, (), 0, 0, (reason,)
    )
