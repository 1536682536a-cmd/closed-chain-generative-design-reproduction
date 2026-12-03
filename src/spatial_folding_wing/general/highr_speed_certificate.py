"""Conservative object-speed bounds for an implicitly solved 4R--10R branch."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, pi, sqrt
from typing import Any

from .highr_dimensional import HighRDimensionalSeed


@dataclass(frozen=True, slots=True)
class HighRObjectGeometry:
    """Rigid object attached to one mechanism body.

    ``maximum_local_radius`` bounds every solid point's distance from that
    body's local origin, including thickness and joint/drive envelopes.
    """

    object_id: str
    body_id: str
    maximum_local_radius: float


@dataclass(frozen=True, slots=True)
class HighRObjectSpeedCertificate:
    """Analytic Hausdorff-rate bounds under a certified Jacobian lower bound."""

    status: str
    topology_id: str
    seed_id: str
    jacobian_singular_value_lower_bound_used: float | None
    prescribed_angular_rate: float
    closure_parameter_derivative_bound: float
    solution_rate_bound: float
    object_speed_bounds: tuple[tuple[str, float], ...]
    object_body_ids: tuple[tuple[str, str], ...]
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "topology_id": self.topology_id,
            "seed_id": self.seed_id,
            "jacobian_singular_value_lower_bound_used": (
                self.jacobian_singular_value_lower_bound_used
            ),
            "verification_authority": (
                "IMPLICIT_FUNCTION_JACOBIAN_LOWER_BOUND"
                if self.status == "CERTIFIED"
                else "FAIL_CLOSED_SPEED_BOUND_GATE"
            ),
            "prescribed_angular_rate": self.prescribed_angular_rate,
            "closure_parameter_derivative_bound": (self.closure_parameter_derivative_bound),
            "solution_rate_bound": self.solution_rate_bound,
            "object_speed_bounds": dict(self.object_speed_bounds),
            "object_body_ids": dict(self.object_body_ids),
            "reason_codes": list(self.reason_codes),
        }


def certify_high_r_object_speed_bounds(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    minimum_jacobian_singular_value_lower_bound: float,
    objects: tuple[HighRObjectGeometry, ...],
) -> HighRObjectSpeedCertificate:
    """Bound rigid-object Hausdorff rates per unit motion parameter.

    For ``F(z,t)=0``, the certified full-column-rank bound gives
    ``||z'|| <= ||F_t|| / sigma_min(J)``.  Only the moving-wing orientation is
    prescribed; translation and all intermediate-body poses remain in ``z``.
    The result is invalid unless the supplied singular-value value is an
    independent lower bound over the complete interval.
    """

    sigma = float(minimum_jacobian_singular_value_lower_bound)
    angular_rate = abs(float(target_rotation_deg)) * pi / 180.0
    if not isfinite(sigma) or sigma <= 0.0:
        return _unknown("JACOBIAN_SINGULAR_VALUE_LOWER_BOUND_REQUIRED")
    if not isfinite(angular_rate):
        return _unknown("TARGET_ROTATION_INVALID")
    if not objects:
        return _unknown("OBJECT_GEOMETRY_REQUIRED")
    known_bodies = set(seed.body_ids)
    seen: set[str] = set()
    for item in objects:
        if not item.object_id or item.object_id in seen:
            return _unknown("OBJECT_IDS_MUST_BE_NONEMPTY_AND_UNIQUE")
        seen.add(item.object_id)
        if item.body_id not in known_bodies:
            return _unknown(f"OBJECT_BODY_UNKNOWN:{item.object_id}")
        if not isfinite(item.maximum_local_radius) or item.maximum_local_radius < 0.0:
            return _unknown(f"OBJECT_LOCAL_RADIUS_INVALID:{item.object_id}")

    # Each revolute closure contributes a two-vector.  Its explicit t
    # derivative is non-zero only at a W-side local anchor; rotation preserves
    # the anchor norm.  Squared per-joint bounds therefore combine safely in
    # the Euclidean residual norm.
    per_joint: list[float] = []
    for joint in seed.joints:
        magnitude = 0.0
        if joint.body_i == "W":
            magnitude += hypot(*joint.local_anchor_i) * angular_rate
        if joint.body_j == "W":
            magnitude += hypot(*joint.local_anchor_j) * angular_rate
        per_joint.append(magnitude)
    parameter_derivative = sqrt(sum(value * value for value in per_joint))
    solution_rate = parameter_derivative / sigma

    rates: list[tuple[str, float]] = []
    for item in objects:
        if item.body_id == "G":
            bound = 0.0
        elif item.body_id == "W":
            bound = solution_rate + item.maximum_local_radius * angular_rate
        else:
            # Point velocity is A[x',y',theta'] with ||A||_2=sqrt(1+r^2).
            bound = sqrt(1.0 + item.maximum_local_radius**2) * solution_rate
        rates.append((item.object_id, bound))
    return HighRObjectSpeedCertificate(
        "CERTIFIED",
        seed.topology_id,
        seed.seed_id,
        sigma,
        angular_rate,
        parameter_derivative,
        solution_rate,
        tuple(rates),
        tuple((item.object_id, item.body_id) for item in objects),
        (
            "IMPLICIT_FUNCTION_RATE_BOUND",
            "RIGID_OBJECT_HAUSDORFF_RATE_BOUND",
            "REQUIRES_INDEPENDENT_INTERVAL_JACOBIAN_CERTIFICATE",
        ),
    )


def _unknown(reason: str) -> HighRObjectSpeedCertificate:
    return HighRObjectSpeedCertificate(
        "UNKNOWN", "", "", None, 0.0, 0.0, 0.0, (), (), (reason,)
    )
