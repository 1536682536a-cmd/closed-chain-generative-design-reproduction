"""Fail-closed verification of a wing pair leaving an initial common edge.

The initial common edge is a zero-clearance boundary condition, not a licence
to omit the first motion interval from collision proof.  This module verifies
an independently produced *continuous-interval* certificate.  It does not
construct interval bounds from motion samples and therefore cannot promote a
clear finite trace to a continuous non-penetration claim.

For the first interval a certificate has two obligations:

* ``signed_separation_lower_bound >= 0`` over the whole closed interval; and
* ``outward_departure_rate_lower_bound > 0`` with the certified semantics
  ``separation(t) >= rate * (t - t0)`` for every ``t`` after the initial
  contact.

Every later trace interval must also have a non-negative continuous signed
separation lower bound.  Missing the first interval, or any other interval,
fails closed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .wing_separation import WingSeparationStatus, check_wing_separation_at_time


class CommonEdgeProofStatus(StrEnum):
    """Outcome of verifying a common-edge departure certificate."""

    PROVEN = "PROVEN"
    NOT_PROVEN = "NOT_PROVEN"


@dataclass(frozen=True, slots=True)
class CommonEdgeIntervalBound:
    """Certified lower bounds over one complete adjacent trace interval.

    ``signed_separation_lower_bound`` is the lower bound of a signed wing
    separation functional over the *entire* closed interval.  Non-negative
    values certify no interior penetration.  On interval zero,
    ``outward_departure_rate_lower_bound`` additionally lower-bounds the
    separation growth from the initial common-edge contact for every time in
    the interval; it is not an endpoint finite difference.
    """

    interval_index: int
    start_parameter: float
    end_parameter: float
    signed_separation_lower_bound: float
    outward_departure_rate_lower_bound: float | None = None


@dataclass(frozen=True, slots=True)
class CommonEdgeDepartureCertificate:
    """Evidence declaration produced by an independent continuous prover."""

    proof_scope: str
    proof_authority: str
    continuous_bounds_certified: bool
    interval_bounds: Sequence[CommonEdgeIntervalBound]


@dataclass(frozen=True, slots=True)
class CommonEdgeDepartureResult:
    """Auditable fail-closed verification result."""

    status: CommonEdgeProofStatus
    reason: str
    proof_authority: str
    interval_bounds: tuple[CommonEdgeIntervalBound, ...]
    global_signed_separation_lower_bound: float | None
    first_interval_departure_rate_lower_bound: float | None


_CONTINUOUS_SCOPE = "CONTINUOUS_INTERVAL_BOUNDS"
_ACCEPTED_AUTHORITIES = frozenset(
    {
        "ANALYTIC_SIGNED_SEPARATION_BOUND",
        "INTERVAL_ARITHMETIC_SIGNED_SEPARATION_BOUND",
        "FORMALLY_VERIFIED_SIGNED_SEPARATION_BOUND",
    }
)


def verify_common_edge_departure_certificate(
    fixed_boundary: Sequence[Sequence[float]],
    initial_moving_boundary: Sequence[Sequence[float]],
    initial_common_edge: Sequence[Sequence[float]],
    *,
    motion_parameters: Sequence[float],
    certificate: CommonEdgeDepartureCertificate | None,
    tolerance: float = 1e-9,
) -> CommonEdgeDepartureResult:
    """Verify complete continuous departure/non-penetration evidence.

    The supplied parameter sequence defines the exact interval partition that
    must be covered.  Sampled poses are intentionally not accepted as proof
    input.  Initial geometry is checked independently using the public wing
    contact semantics before any declared interval bound is trusted.
    """

    parameters, parameter_error = _normalise_parameters(motion_parameters)
    if parameter_error is not None:
        return _not_proven(parameter_error)
    if not isfinite(tolerance) or tolerance <= 0.0:
        return _not_proven("TOLERANCE_MUST_BE_FINITE_AND_POSITIVE")

    initial = check_wing_separation_at_time(
        fixed_boundary,
        initial_moving_boundary,
        time=0.0,
        required_clearance=0.0,
        initial_common_edge=initial_common_edge,
        tolerance=tolerance,
    )
    if initial.status is not WingSeparationStatus.SAFE:
        return _not_proven(initial.reason)

    if certificate is None:
        return _not_proven("CONTINUOUS_INTERVAL_CERTIFICATE_REQUIRED")
    authority = str(certificate.proof_authority)
    if (
        certificate.proof_scope != _CONTINUOUS_SCOPE
        or not certificate.continuous_bounds_certified
    ):
        return _not_proven("CONTINUOUS_INTERVAL_CERTIFICATE_REQUIRED", authority)
    if authority not in _ACCEPTED_AUTHORITIES:
        return _not_proven("CONTINUOUS_PROOF_AUTHORITY_UNSUPPORTED", authority)

    try:
        bounds = tuple(certificate.interval_bounds)
    except TypeError:
        return _not_proven("CONTINUOUS_INTERVAL_BOUNDS_INVALID", authority)
    if len(bounds) != len(parameters) - 1:
        return _not_proven("CONTINUOUS_INTERVAL_COVERAGE_INCOMPLETE", authority)

    for index, bound in enumerate(bounds):
        if not isinstance(bound, CommonEdgeIntervalBound):
            return _not_proven("CONTINUOUS_INTERVAL_BOUNDS_INVALID", authority)
        if (
            bound.interval_index != index
            or bound.start_parameter != parameters[index]
            or bound.end_parameter != parameters[index + 1]
        ):
            return _not_proven("CONTINUOUS_INTERVAL_COVERAGE_INCOMPLETE", authority)
        if not isfinite(bound.signed_separation_lower_bound):
            return _not_proven(
                f"INTERVAL_{index}_SIGNED_SEPARATION_BOUND_INVALID", authority
            )
        if bound.signed_separation_lower_bound < 0.0:
            return _not_proven(
                f"INTERVAL_{index}_NONPENETRATION_NOT_PROVEN", authority
            )

    first = bounds[0]
    # The actual initial separation is exactly zero.  A strictly positive
    # lower bound over the closed first interval is therefore inconsistent.
    if first.signed_separation_lower_bound > 0.0:
        return _not_proven("FIRST_INTERVAL_BOUND_INCONSISTENT_WITH_INITIAL_CONTACT", authority)
    rate = first.outward_departure_rate_lower_bound
    if rate is None or not isfinite(rate) or rate <= 0.0:
        return _not_proven(
            "FIRST_INTERVAL_STRICT_OUTWARD_DEPARTURE_NOT_PROVEN", authority
        )

    global_bound = min(bound.signed_separation_lower_bound for bound in bounds)
    return CommonEdgeDepartureResult(
        CommonEdgeProofStatus.PROVEN,
        "COMMON_EDGE_STRICT_DEPARTURE_AND_CONTINUOUS_NONPENETRATION_PROVEN",
        authority,
        bounds,
        global_bound,
        rate,
    )


def _normalise_parameters(
    values: Sequence[float],
) -> tuple[tuple[float, ...], str | None]:
    try:
        parameters = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        return (), "MOTION_PARAMETERS_INVALID"
    if len(parameters) < 2:
        return (), "MOTION_PARAMETERS_REQUIRE_AT_LEAST_TWO_VALUES"
    if parameters[0] != 0.0:
        return (), "INITIAL_COMMON_EDGE_REQUIRES_ZERO_PARAMETER"
    if any(not isfinite(value) for value in parameters) or any(
        end <= start for start, end in zip(parameters[:-1], parameters[1:], strict=True)
    ):
        return (), "MOTION_PARAMETERS_MUST_BE_FINITE_AND_STRICTLY_INCREASING"
    return parameters, None


def _not_proven(
    reason: str, proof_authority: str = "UNVERIFIED"
) -> CommonEdgeDepartureResult:
    return CommonEdgeDepartureResult(
        CommonEdgeProofStatus.NOT_PROVEN,
        reason,
        proof_authority,
        (),
        None,
        None,
    )
