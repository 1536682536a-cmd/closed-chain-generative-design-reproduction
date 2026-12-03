"""Rigorous interval certificate for a mechanism-generated high-R branch.

The certificate is based on a parameterized Krawczyk contraction, not on a
finite collection of solved poses.  For every supplied parameter/state box it
uses outward-rounded interval residuals and analytic interval Jacobians.  A
cell passes only when the Krawczyk image lies strictly inside the state box and
the interval Jacobian error is a contraction.  Adjacent cells must additionally
link the same root enclosure.  Every unsupported or numerically ambiguous case
fails closed as ``UNKNOWN``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import factorial, inf, isfinite, log2, nextafter, pi
from typing import Any, Literal

import numpy as np

from .highr_dimensional import BodyPose, DimensionalJoint, HighRDimensionalSeed
from .relative_state_coordinates import (
    RelativeStateLayout,
    build_relative_state_layout,
    relative_state_from_absolute,
)

_MAX_CERTIFIABLE_MAGNITUDE = 1e100
_PI_OVER_TWO_LOWER = Fraction(
    15707963267948966192313216916397514420985846996875529104874722961,
    10**64,
)
_PI_OVER_TWO_UPPER = _PI_OVER_TWO_LOWER + Fraction(1, 10**64)
_TRIG_TAYLOR_RADIUS = float(Fraction(4, 5))


@dataclass(frozen=True, slots=True)
class IntervalBranchCell:
    """One parameter interval and a proposed enclosure of all branch states."""

    parameter_lower: float
    parameter_upper: float
    state_bounds: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class IntervalBranchCellWitness:
    """Machine-readable evidence from one strict Krawczyk inclusion."""

    cell_index: int
    parameter_interval: tuple[float, float]
    state_bounds: tuple[tuple[float, float], ...]
    krawczyk_bounds: tuple[tuple[float, float], ...]
    strict_krawczyk_inclusion: bool
    contraction_bound: float
    unscaled_contraction_bound: float
    variable_scaling: tuple[float, ...]
    spectral_error_bound: float
    jacobian_singular_value_lower_bound: float
    corrector_steps: int = 0


@dataclass(frozen=True, slots=True)
class IntervalBranchLinkWitness:
    """Endpoint Krawczyk evidence that adjacent cells contain the same root."""

    left_cell_index: int
    right_cell_index: int
    shared_parameter: float
    source_cell_index: int
    endpoint_krawczyk_bounds: tuple[tuple[float, float], ...]
    target_state_bounds: tuple[tuple[float, float], ...]
    linkage_direction: str

    def payload(self) -> dict[str, Any]:
        return {
            "left_cell_index": self.left_cell_index,
            "right_cell_index": self.right_cell_index,
            "shared_parameter": self.shared_parameter,
            "source_cell_index": self.source_cell_index,
            "endpoint_krawczyk_bounds": [
                list(bound) for bound in self.endpoint_krawczyk_bounds
            ],
            "target_state_bounds": [list(bound) for bound in self.target_state_bounds],
            "linkage_direction": self.linkage_direction,
            "proof_rule": "ENDPOINT_KRAWCZYK_IMAGE_SUBSET_ADJACENT_STATE_BOX",
        }


@dataclass(frozen=True, slots=True)
class RefinedIntervalBranchCellCertificate:
    """Fresh subinterval reproofs anchored to one certified parent cell."""

    status: str
    parent_cell_index: int
    children: tuple[IntervalBranchCellWitness, ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HighRIntervalBranchCertificate:
    """Fail-closed result for a continuous, unique, nonsingular branch."""

    status: str
    branch_continuity: str
    parameter_domain: tuple[float, float]
    state_variable_names: tuple[str, ...]
    minimum_jacobian_singular_value_lower_bound: float | None
    cells: tuple[IntervalBranchCellWitness, ...]
    reason_codes: tuple[str, ...]
    links: tuple[IntervalBranchLinkWitness, ...] = ()
    failed_cell_index: int | None = None
    failed_parameter_interval: tuple[float, float] | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "proof_status": self.status,
            "verification_authority": (
                "PARAMETERIZED_INTERVAL_KRAWCZYK_CERTIFICATE"
                if self.status == "CERTIFIED"
                else "FAIL_CLOSED_INTERVAL_BRANCH_GATE"
            ),
            "branch_continuity": self.branch_continuity,
            "parameter_domain": list(self.parameter_domain),
            "state_variable_names": list(self.state_variable_names),
            "minimum_jacobian_singular_value_lower_bound": (
                self.minimum_jacobian_singular_value_lower_bound
            ),
            "cells": [
                {
                    "cell_index": cell.cell_index,
                    "parameter_interval": list(cell.parameter_interval),
                    "state_bounds": [list(bound) for bound in cell.state_bounds],
                    "krawczyk_bounds": [list(bound) for bound in cell.krawczyk_bounds],
                    "strict_krawczyk_inclusion": cell.strict_krawczyk_inclusion,
                    "contraction_bound": cell.contraction_bound,
                    "unscaled_contraction_bound": cell.unscaled_contraction_bound,
                    "variable_scaling": list(cell.variable_scaling),
                    "corrector_steps": cell.corrector_steps,
                    "spectral_error_bound": cell.spectral_error_bound,
                    "jacobian_singular_value_lower_bound": (
                        cell.jacobian_singular_value_lower_bound
                    ),
                }
                for cell in self.cells
            ],
            "links": [link.payload() for link in self.links],
            "reason_codes": list(self.reason_codes),
            "failed_cell_index": self.failed_cell_index,
            "failed_parameter_interval": (
                list(self.failed_parameter_interval)
                if self.failed_parameter_interval is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class TwoSidedHighRIntervalBranchCertificate:
    """Two independently ordered local arcs sharing a certified center box."""

    status: str
    negative: HighRIntervalBranchCertificate
    positive: HighRIntervalBranchCertificate
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "proof_status": self.status,
            "negative": self.negative.payload(),
            "positive": self.positive.payload(),
            "reason_codes": list(self.reason_codes),
            "proof_rule": "INDEPENDENT_ORDERED_ARCS_SHARED_CENTER_BOX",
        }


def refine_certified_interval_branch_cell(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    parent_cell: IntervalBranchCellWitness,
    subdivisions: int,
    maximum_corrector_steps: int = 2,
) -> RefinedIntervalBranchCellCertificate:
    """Reprove a certified branch cell on a finer parameter partition.

    Every child is freshly Krawczyk-certified inside the already certified
    parent state box.  Parent uniqueness therefore binds each child to the
    same continuous root; finite samples grant no proof authority.
    """

    if (
        not isinstance(parent_cell, IntervalBranchCellWitness)
        or not parent_cell.strict_krawczyk_inclusion
        or subdivisions < 2
        or maximum_corrector_steps < 0
    ):
        return RefinedIntervalBranchCellCertificate(
            "UNKNOWN",
            getattr(parent_cell, "cell_index", -1),
            (),
            ("VALID_CERTIFIED_PARENT_AND_SUBDIVISIONS_REQUIRED",),
        )
    intermediate = tuple(body for body in seed.body_ids if body not in {"G", "W"})
    initial_angle = float(seed.initial_moving_pose.angle_rad)
    target_angle = float(target_rotation_deg) * pi / 180.0
    parent_parameter = _Interval(*parent_cell.parameter_interval)
    parent_box = tuple(_Interval(*bound) for bound in parent_cell.state_bounds)
    reverified, _image, error = _certify_cell_once(
        seed.joints,
        intermediate,
        initial_angle,
        target_angle,
        parent_parameter,
        parent_box,
        parent_cell.cell_index,
        0,
    )
    if error is not None or reverified is None:
        return RefinedIntervalBranchCellCertificate(
            "UNKNOWN",
            parent_cell.cell_index,
            (),
            (f"PARENT_CELL_REVERIFICATION_FAILED:{error}",),
        )
    start, end = parent_cell.parameter_interval
    width = end - start
    children: list[IntervalBranchCellWitness] = []
    for child_index in range(subdivisions):
        lower = start + width * child_index / subdivisions
        upper = start + width * (child_index + 1) / subdivisions
        parameter = _Interval(lower, upper)
        witness, _child_image, child_error = _certify_cell(
            seed.joints,
            intermediate,
            initial_angle,
            target_angle,
            parameter,
            parent_box,
            child_index,
            maximum_corrector_steps,
        )
        if child_error is not None or witness is None:
            return RefinedIntervalBranchCellCertificate(
                "UNKNOWN",
                parent_cell.cell_index,
                tuple(children),
                (f"CHILD_CELL_REVERIFICATION_FAILED:{child_index}:{child_error}",),
            )
        children.append(witness)
    return RefinedIntervalBranchCellCertificate(
        "CERTIFIED",
        parent_cell.cell_index,
        tuple(children),
        (
            "FRESH_STRICT_KRAWCZYK_CHILD_REPROOFS",
            "CHILD_ROOT_IDENTITY_INHERITED_FROM_CERTIFIED_PARENT",
            "NO_FINITE_SAMPLING_USED",
        ),
    )


@dataclass(frozen=True, slots=True)
class HighRIntervalPrefixAudit:
    """Independent audit of the contiguous, linked prefix in a partial certificate."""

    status: str
    covered_parameter_domain: tuple[float, float] | None
    linked_cell_count: int
    minimum_jacobian_singular_value_lower_bound: float | None
    reason_codes: tuple[str, ...]
    failure_cell_index: int | None = None
    failure_parameter_interval: tuple[float, float] | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verification_authority": "INDEPENDENT_INTERVAL_PREFIX_AUDIT",
            "covered_parameter_domain": (
                list(self.covered_parameter_domain)
                if self.covered_parameter_domain is not None
                else None
            ),
            "linked_cell_count": self.linked_cell_count,
            "minimum_jacobian_singular_value_lower_bound": (
                self.minimum_jacobian_singular_value_lower_bound
            ),
            "reason_codes": list(self.reason_codes),
            "failure_cell_index": self.failure_cell_index,
            "failure_parameter_interval": (
                list(self.failure_parameter_interval)
                if self.failure_parameter_interval is not None
                else None
            ),
            "full_domain_branch_continuity": (
                "CERTIFIED" if self.status == "FULL_DOMAIN_CERTIFIED" else "NOT_PROVEN"
            ),
        }


@dataclass(frozen=True, slots=True)
class _Interval:
    lower: float
    upper: float

    @classmethod
    def point(cls, value: float) -> _Interval:
        return cls(float(value), float(value))

    def __add__(self, other: _Interval) -> _Interval:
        return _Interval(_down(self.lower + other.lower), _up(self.upper + other.upper))

    def __sub__(self, other: _Interval) -> _Interval:
        return _Interval(_down(self.lower - other.upper), _up(self.upper - other.lower))

    def __mul__(self, other: _Interval) -> _Interval:
        products = (
            self.lower * other.lower,
            self.lower * other.upper,
            self.upper * other.lower,
            self.upper * other.upper,
        )
        return _Interval(_down(min(products)), _up(max(products)))

    def scale(self, value: float) -> _Interval:
        return self * _Interval.point(value)

    def absolute_upper(self) -> float:
        return max(abs(self.lower), abs(self.upper))


def certify_high_r_interval_branch(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    cells: Sequence[IntervalBranchCell],
    parameter_domain: tuple[float, float] = (0.0, 1.0),
    maximum_subdivision_depth: int = 0,
    maximum_cell_count: int = 65536,
    maximum_corrector_steps: int = 0,
    reanchor_subdivided_state: bool = False,
    inflate_subdivided_krawczyk_image: bool = False,
    state_coordinates: Literal["ABSOLUTE", "RELATIVE_TREE"] = "ABSOLUTE",
    parameterization: Literal[
        "EXTERNAL_PARAMETER", "AUGMENTED_INTERNAL_PARAMETER"
    ] = "EXTERNAL_PARAMETER",
    augmented_anchor: Sequence[float] | None = None,
    augmented_tangent: Sequence[float] | None = None,
    augmented_cell_contracts: Sequence[
        tuple[Sequence[float], Sequence[float]]
    ] | None = None,
) -> HighRIntervalBranchCertificate:
    """Prove a unique nonsingular closure branch over ``parameter_domain``.

    State ordering is ``W.x, W.y`` followed by ``x, y, angle`` for every body
    other than ``G`` and ``W`` in ``seed.body_ids`` order.  The moving-wing
    angle is affine in the motion parameter.  The theorem applied per cell is
    the parameterized contraction/Krawczyk inclusion theorem; no pose sampling
    or finite-difference Jacobian participates in the result.
    """

    if parameterization not in {
        "EXTERNAL_PARAMETER", "AUGMENTED_INTERNAL_PARAMETER"
    }:
        return _unknown((0.0, 1.0), (), "PARAMETERIZATION_INVALID")
    augmented = parameterization == "AUGMENTED_INTERNAL_PARAMETER"
    if augmented and (augmented_anchor is None or augmented_tangent is None):
        return _unknown((0.0, 1.0), (), "AUGMENTED_ANCHOR_TANGENT_REQUIRED")
    if not augmented and (augmented_anchor is not None or augmented_tangent is not None):
        return _unknown((0.0, 1.0), (), "AUGMENTED_CONTRACT_NOT_SELECTED")
    if augmented_cell_contracts is not None and not augmented:
        return _unknown((0.0, 1.0), (), "AUGMENTED_CONTRACT_NOT_SELECTED")
    if state_coordinates == "ABSOLUTE":
        intermediate = tuple(body for body in seed.body_ids if body not in {"G", "W"})
        relative_layout = None
    elif state_coordinates == "RELATIVE_TREE":
        try:
            relative_layout = build_relative_state_layout(seed.body_ids, seed.joints)
        except ValueError:
            return _unknown((0.0, 1.0), (), "RELATIVE_LAYOUT_INVALID")
        intermediate = relative_layout.intermediate
    else:
        return _unknown((0.0, 1.0), (), "STATE_COORDINATES_INVALID")
    names = ("W.x", "W.y") + tuple(
        name
        for body in intermediate
        for name in (f"{body}.x", f"{body}.y", f"{body}.angle_rad")
    )
    if augmented:
        names = (*names, "t")
        if len(augmented_anchor) != len(names) or len(augmented_tangent) != len(names):
            return _unknown((0.0, 1.0), names, "AUGMENTED_ANCHOR_TANGENT_DIMENSION_MISMATCH")
        try:
            augmented_anchor_values = tuple(float(value) for value in augmented_anchor)
            augmented_tangent_values = tuple(float(value) for value in augmented_tangent)
        except (TypeError, ValueError):
            return _unknown((0.0, 1.0), names, "AUGMENTED_ANCHOR_TANGENT_INVALID")
        if not all(isfinite(value) for value in (*augmented_anchor_values, *augmented_tangent_values)):
            return _unknown((0.0, 1.0), names, "AUGMENTED_ANCHOR_TANGENT_INVALID")
        if augmented_cell_contracts is not None:
            if len(augmented_cell_contracts) != len(cells):
                return _unknown((0.0, 1.0), names, "AUGMENTED_CELL_CONTRACT_COUNT_MISMATCH")
            normalized_cell_contracts = []
            for contract in augmented_cell_contracts:
                try:
                    anchor, tangent = contract
                    anchor_values = tuple(float(value) for value in anchor)
                    tangent_values = tuple(float(value) for value in tangent)
                except (TypeError, ValueError):
                    return _unknown((0.0, 1.0), names, "AUGMENTED_CELL_CONTRACT_INVALID")
                if (
                    len(anchor_values) != len(names)
                    or len(tangent_values) != len(names)
                    or not all(isfinite(value) for value in (*anchor_values, *tangent_values))
                ):
                    return _unknown((0.0, 1.0), names, "AUGMENTED_CELL_CONTRACT_INVALID")
                normalized_cell_contracts.append((anchor_values, tangent_values))
            cell_contracts = tuple(normalized_cell_contracts)
        else:
            cell_contracts = tuple(
                (augmented_anchor_values, augmented_tangent_values) for _ in cells
            )
    else:
        augmented_anchor_values = None
        augmented_tangent_values = None
        cell_contracts = tuple((None, None) for _ in cells)
    domain = _finite_pair(parameter_domain)
    if maximum_subdivision_depth < 0:
        return _unknown(domain, names, "SUBDIVISION_DEPTH_INVALID")
    if maximum_corrector_steps < 0:
        return _unknown(domain, names, "CORRECTOR_STEPS_INVALID")
    if maximum_cell_count < 1 or len(cells) > maximum_cell_count:
        return _unknown(domain, names, "ADAPTIVE_CELL_BUDGET_INVALID")
    try:
        rotation_degrees = float(target_rotation_deg)
    except (TypeError, ValueError):
        return _unknown(domain, names, "TARGET_ROTATION_INVALID")
    invalid = _validate_problem(
        seed,
        rotation_degrees,
        cells,
        domain,
        len(names),
        augmented=augmented,
    )
    if invalid is not None:
        return _unknown(domain, names, invalid)

    target_angle = rotation_degrees * pi / 180.0
    if not isfinite(target_angle):
        return _unknown(domain, names, "TARGET_ROTATION_INVALID")
    witnesses: list[IntervalBranchCellWitness] = []
    interval_boxes: list[tuple[_Interval, ...]] = []
    # A cell may be adaptively subdivided into multiple successful witnesses;
    # retain the contract attached to each witness for adjacent-link checks.
    witness_contracts: list[tuple[tuple[float, ...] | None, tuple[float, ...] | None]] = []
    link_witnesses: list[IntervalBranchLinkWitness] = []
    subdivision_count = 0
    failed_cell_index: int | None = None
    failed_parameter_interval: tuple[float, float] | None = None

    def certify_cell_or_subdivide(cell: IntervalBranchCell, depth: int, contract: tuple[tuple[float, ...] | None, tuple[float, ...] | None]) -> str | None:
        nonlocal subdivision_count, failed_cell_index, failed_parameter_interval
        if len(witnesses) >= maximum_cell_count:
            failed_cell_index = len(witnesses)
            failed_parameter_interval = (
                float(cell.parameter_lower),
                float(cell.parameter_upper),
            )
            return "ADAPTIVE_CELL_BUDGET_REACHED"
        state_box = tuple(_Interval(float(a), float(b)) for a, b in cell.state_bounds)
        parameter = _Interval(float(cell.parameter_lower), float(cell.parameter_upper))
        output_index = len(witnesses)
        witness, krawczyk, error = _certify_cell(
            seed.joints,
            intermediate,
            seed.initial_moving_pose.angle_rad,
            target_angle,
            parameter,
            state_box,
            output_index,
            maximum_corrector_steps,
            relative_layout,
            augmented,
            contract[0],
            contract[1],
        )
        if error is None:
            assert witness is not None and krawczyk is not None
            witnesses.append(witness)
            interval_boxes.append(tuple(_Interval(a, b) for a, b in witness.state_bounds))
            witness_contracts.append(contract)
            return None
        refinable = error.startswith(
            ("CELL_KRAWCZYK_INCLUSION_FAILED:", "CELL_JACOBIAN_NONSINGULARITY_NOT_PROVEN:")
        )
        if not refinable or depth >= maximum_subdivision_depth:
            failed_cell_index = output_index
            failed_parameter_interval = (parameter.lower, parameter.upper)
            return error
        midpoint = (parameter.lower + parameter.upper) / 2.0
        if not parameter.lower < midpoint < parameter.upper:
            failed_cell_index = output_index
            failed_parameter_interval = (parameter.lower, parameter.upper)
            return f"PARAMETER_SUBDIVISION_EXHAUSTED:{output_index}"
        subdivision_count += 1
        left_parameter = _Interval(parameter.lower, midpoint)
        right_parameter = _Interval(midpoint, parameter.upper)
        left_state = _reanchor_subdivided_state_box(
            seed.joints, intermediate, seed.initial_moving_pose.angle_rad,
            target_angle, left_parameter, state_box,
            enabled=reanchor_subdivided_state,
            allow_bounded_image_inflation=inflate_subdivided_krawczyk_image,
            augmented=augmented,
            augmented_anchor=contract[0],
            augmented_tangent=contract[1],
        )
        right_state = _reanchor_subdivided_state_box(
            seed.joints, intermediate, seed.initial_moving_pose.angle_rad,
            target_angle, right_parameter, state_box,
            enabled=reanchor_subdivided_state,
            allow_bounded_image_inflation=inflate_subdivided_krawczyk_image,
            augmented=augmented,
            augmented_anchor=contract[0],
            augmented_tangent=contract[1],
        )
        left = IntervalBranchCell(
            parameter.lower, midpoint,
            tuple((item.lower, item.upper) for item in left_state),
        )
        right = IntervalBranchCell(
            midpoint, parameter.upper,
            tuple((item.lower, item.upper) for item in right_state),
        )
        left_error = certify_cell_or_subdivide(left, depth + 1, contract)
        if left_error is not None:
            return left_error
        return certify_cell_or_subdivide(right, depth + 1, contract)

    def certify_adjacent_links() -> str | None:
        link_witnesses.clear()
        for index in range(len(witnesses) - 1):
            link = _certify_endpoint_link(
                seed.joints,
                intermediate,
                seed.initial_moving_pose.angle_rad,
                target_angle,
                witnesses[index],
                interval_boxes[index],
                witnesses[index + 1],
                interval_boxes[index + 1],
                augmented,
                witness_contracts[index][0],
                witness_contracts[index][1],
            )
            if link is None:
                return f"CELL_LINK_NOT_PROVEN:{index}:{index + 1}"
            link_witnesses.append(link)
        return None

    for cell_index, cell in enumerate(cells):
        error = certify_cell_or_subdivide(cell, 0, cell_contracts[cell_index])
        if error is not None:
            link_error = certify_adjacent_links()
            return _unknown(
                domain,
                names,
                link_error or error,
                tuple(witnesses),
                tuple(link_witnesses),
                failed_cell_index=failed_cell_index,
                failed_parameter_interval=failed_parameter_interval,
            )

    link_error = certify_adjacent_links()
    if link_error is not None:
        return _unknown(
            domain,
            names,
            link_error,
            tuple(witnesses),
            tuple(link_witnesses),
        )

    if augmented:
        anchor_state = cell_contracts[0][0]
    elif relative_layout is None:
        anchor_state = (seed.initial_moving_pose.x, seed.initial_moving_pose.y) + tuple(
            value for _body in intermediate for value in (0.0, 0.0, 0.0)
        )
    else:
        anchor_poses = {
            "G": BodyPose(0.0, 0.0, 0.0),
            "W": seed.initial_moving_pose,
            **{body: BodyPose(0.0, 0.0, 0.0) for body in intermediate},
        }
        anchor_state = relative_state_from_absolute(relative_layout, anchor_poses)
    first_box = interval_boxes[0]
    if not all(
        bound.lower <= value <= bound.upper
        for value, bound in zip(anchor_state, first_box, strict=True)
    ):
        return _unknown(
            domain,
            names,
            "INITIAL_BRANCH_ANCHOR_NOT_CONTAINED",
            tuple(witnesses),
            tuple(link_witnesses),
        )
    anchor_residual = _interval_residual(
        seed.joints,
        intermediate,
        tuple(_Interval.point(value) for value in anchor_state),
        _Interval.point(domain[0]),
        seed.initial_moving_pose.angle_rad,
        target_angle,
        relative_layout,
        augmented,
        cell_contracts[0][0],
        cell_contracts[0][1],
    )
    if any(not (value.lower <= 0.0 <= value.upper) for value in anchor_residual):
        return _unknown(
            domain,
            names,
            "INITIAL_BRANCH_ANCHOR_RESIDUAL_NOT_ZERO",
            tuple(witnesses),
            tuple(link_witnesses),
        )

    lower_bound = min(witness.jacobian_singular_value_lower_bound for witness in witnesses)
    return HighRIntervalBranchCertificate(
        "CERTIFIED",
        "SINGLE_BRANCH_NON_SINGULAR",
        domain,
        names,
        lower_bound,
        tuple(witnesses),
        tuple(
            (["ADAPTIVE_PARAMETER_SUBDIVISION_USED"] if subdivision_count else [])
            + [
                "PARAMETERIZED_KRAWCZYK_STRICT_INCLUSION",
                *(
                    ["BOUNDED_SUBDIVIDED_KRAWCZYK_IMAGE_PROPOSAL_REPROVED"]
                    if inflate_subdivided_krawczyk_image
                    else []
                ),
                *(
                    ["STRICT_POWER_OF_TWO_VARIABLE_SCALING"]
                    if any(
                        any(value != 1.0 for value in cell.variable_scaling)
                        for cell in witnesses
                    )
                    else []
                ),
                *(
                    ["VALIDATED_STATE_BOX_CORRECTOR_USED"]
                    if any(cell.corrector_steps for cell in witnesses)
                    else []
                ),
                "INFINITY_NORM_CONTRACTION_PROVES_INTERVAL_JACOBIAN_INVERTIBLE",
                "INTERVAL_JACOBIAN_NONSINGULAR_OVER_FULL_DOMAIN",
                "ADJACENT_ROOT_ENCLOSURES_LINKED",
                "SHARED_ENDPOINT_KRAWCZYK_LINKAGE",
                "INITIAL_BRANCH_ANCHOR_STRICTLY_TRACKED",
                "NO_FINITE_SAMPLING_USED",
            ]
        ),
        tuple(link_witnesses),
    )


def _validate_problem(
    seed: HighRDimensionalSeed,
    target_rotation_deg: float,
    cells: Sequence[IntervalBranchCell],
    domain: tuple[float, float],
    state_dimension: int,
    *,
    augmented: bool = False,
) -> str | None:
    if not isfinite(target_rotation_deg):
        return "TARGET_ROTATION_INVALID"
    if not all(isfinite(value) for value in domain) or domain[0] >= domain[1]:
        return "PARAMETER_DOMAIN_INVALID"
    if not 4 <= len(seed.joints) <= 16 or len(seed.joints) != len(seed.joint_pairs):
        return "HIGH_R_JOINT_COUNT_INVALID"
    if len(set(seed.body_ids)) != len(seed.body_ids) or not {"G", "W"}.issubset(seed.body_ids):
        return "BODY_SET_INVALID"
    if any(
        joint.body_i not in seed.body_ids or joint.body_j not in seed.body_ids
        for joint in seed.joints
    ):
        return "JOINT_BODY_UNKNOWN"
    if not isfinite(seed.initial_moving_pose.angle_rad) or any(
        not all(
            isfinite(float(value)) and abs(float(value)) <= _MAX_CERTIFIABLE_MAGNITUDE
            for value in (*joint.local_anchor_i, *joint.local_anchor_j)
        )
        for joint in seed.joints
    ):
        return "KINEMATIC_GEOMETRY_INVALID"
    expected_rows = state_dimension - 1 if augmented else state_dimension
    if 2 * len(seed.joints) != expected_rows:
        return "CLOSURE_JACOBIAN_NOT_SQUARE"
    if not cells:
        return "INTERVAL_CELLS_REQUIRED"

    previous_upper: float | None = None
    for index, cell in enumerate(cells):
        try:
            lower, upper = float(cell.parameter_lower), float(cell.parameter_upper)
        except (AttributeError, TypeError, ValueError):
            return f"PARAMETER_CELL_INVALID:{index}"
        if not isfinite(lower) or not isfinite(upper) or lower >= upper:
            return f"PARAMETER_CELL_INVALID:{index}"
        if lower < domain[0] or upper > domain[1]:
            return f"PARAMETER_CELL_OUTSIDE_DOMAIN:{index}"
        if previous_upper is not None and lower > previous_upper:
            return "PARAMETER_DOMAIN_NOT_COVERED"
        if previous_upper is not None and upper <= previous_upper:
            return f"PARAMETER_CELLS_NOT_ORDERED:{index}"
        previous_upper = upper
        try:
            state_bounds = cell.state_bounds
        except AttributeError:
            return f"STATE_BOX_INVALID:{index}"
        if len(state_bounds) != state_dimension:
            return f"STATE_BOX_DIMENSION_MISMATCH:{index}"
        try:
            bounds = tuple((float(a), float(b)) for a, b in state_bounds)
        except (TypeError, ValueError):
            return f"STATE_BOX_INVALID:{index}"
        if any(
            not isfinite(a)
            or not isfinite(b)
            or abs(a) > _MAX_CERTIFIABLE_MAGNITUDE
            or abs(b) > _MAX_CERTIFIABLE_MAGNITUDE
            or a >= b
            for a, b in bounds
        ):
            return f"STATE_BOX_INVALID:{index}"
    if (
        float(cells[0].parameter_lower) != domain[0]
        or float(cells[-1].parameter_upper) != domain[1]
    ):
        return "PARAMETER_DOMAIN_NOT_COVERED"
    return None


def _certify_cell(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    initial_angle: float,
    target_angle: float,
    parameter: _Interval,
    state_box: tuple[_Interval, ...],
    index: int,
    maximum_corrector_steps: int,
    relative_layout: RelativeStateLayout | None = None,
    augmented: bool = False,
    augmented_anchor: tuple[float, ...] | None = None,
    augmented_tangent: tuple[float, ...] | None = None,
) -> tuple[
    IntervalBranchCellWitness | None,
    tuple[_Interval, ...] | None,
    str | None,
]:
    working_box = state_box
    for corrector_step in range(maximum_corrector_steps + 1):
        witness, krawczyk, error = _certify_cell_once(
            joints,
            intermediate,
            initial_angle,
            target_angle,
            parameter,
            working_box,
            index,
            corrector_step,
            relative_layout,
            augmented,
            augmented_anchor,
            augmented_tangent,
        )
        if error is None or not error.startswith("CELL_KRAWCZYK_INCLUSION_FAILED:"):
            return witness, krawczyk, error
        if corrector_step == maximum_corrector_steps or krawczyk is None:
            return None, None, error
        corrected = _state_box_proposal_from_krawczyk(working_box, krawczyk)
        if corrected is None:
            return None, None, f"CELL_KRAWCZYK_INCLUSION_FAILED:{index}"
        working_box = corrected
    return None, None, f"CELL_KRAWCZYK_INCLUSION_FAILED:{index}"


def _reanchor_subdivided_state_box(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    initial_angle: float,
    target_angle: float,
    parameter: _Interval,
    state_box: tuple[_Interval, ...],
    *,
    enabled: bool,
    allow_bounded_image_inflation: bool = False,
    augmented: bool = False,
    augmented_anchor: tuple[float, ...] | None = None,
    augmented_tangent: tuple[float, ...] | None = None,
) -> tuple[_Interval, ...]:
    """Propose a child-local state box without granting proof authority.

    The proposal is derived from the outward-rounded Krawczyk image for the
    child parameter interval.  Unsupported cases retain the parent box.  The
    caller always runs a fresh full cell certification on the returned box, so
    this optional numerical reanchoring cannot turn ambiguity into a pass.
    """

    if not enabled:
        return state_box
    _witness, krawczyk, error = _certify_cell_once(
        joints,
        intermediate,
        initial_angle,
        target_angle,
        parameter,
        state_box,
        0,
        0,
        None,
        augmented,
        augmented_anchor,
        augmented_tangent,
    )
    if error is None or krawczyk is None or not error.startswith(
        "CELL_KRAWCZYK_INCLUSION_FAILED:"
    ):
        return state_box
    proposal = (
        _bounded_state_box_proposal_enclosing_krawczyk(state_box, krawczyk)
        if allow_bounded_image_inflation
        else _state_box_proposal_from_krawczyk(state_box, krawczyk)
    )
    return state_box if proposal is None else proposal


def _bounded_state_box_proposal_enclosing_krawczyk(
    state_box: tuple[_Interval, ...],
    krawczyk: tuple[_Interval, ...],
) -> tuple[_Interval, ...] | None:
    """Enclose a finite Krawczyk image for a later fresh interval reproof.

    This grants no proof authority: the returned box may be wider than its
    input, and callers must rerun the complete strict inclusion test.
    """

    if len(state_box) != len(krawczyk) or not krawczyk:
        return None
    proposed = []
    for image in krawczyk:
        if (
            not isfinite(image.lower)
            or not isfinite(image.upper)
            or image.lower > image.upper
            or abs(image.lower) > _MAX_CERTIFIABLE_MAGNITUDE
            or abs(image.upper) > _MAX_CERTIFIABLE_MAGNITUDE
        ):
            return None
        center = (image.lower + image.upper) / 2.0
        radius = _up(
            1.25
            * max(
                center - image.lower,
                image.upper - center,
                1e-12,
            )
        )
        lower = _down(center - radius)
        upper = _up(center + radius)
        if (
            not isfinite(lower)
            or not isfinite(upper)
            or abs(lower) > _MAX_CERTIFIABLE_MAGNITUDE
            or abs(upper) > _MAX_CERTIFIABLE_MAGNITUDE
            or lower >= upper
        ):
            return None
        proposed.append(_Interval(lower, upper))
    return tuple(proposed)


def _state_box_proposal_from_krawczyk(
    state_box: tuple[_Interval, ...],
    krawczyk: tuple[_Interval, ...],
) -> tuple[_Interval, ...] | None:
    """Build a finite no-wider proposal; acceptance requires later reproof."""

    corrected: list[_Interval] = []
    for box, image in zip(state_box, krawczyk, strict=True):
        radius = _up((box.upper - box.lower) / 2.0)
        image_radius = _up((image.upper - image.lower) / 2.0)
        center = (image.lower + image.upper) / 2.0
        rounding_margin = nextafter(abs(center), inf) - abs(center)
        proposal_radius = min(
            radius,
            max(
                _up(1.5 * image_radius),
                _up(0.1 * radius),
                _up(8.0 * rounding_margin),
            ),
        )
        # This is only a proposal.  A fresh outward-rounded Krawczyk image
        # must be strictly contained before the cell can be accepted.
        lower = _down(center - proposal_radius)
        upper = _up(center + proposal_radius)
        if (
            not isfinite(lower)
            or not isfinite(upper)
            or abs(lower) > _MAX_CERTIFIABLE_MAGNITUDE
            or abs(upper) > _MAX_CERTIFIABLE_MAGNITUDE
            or lower >= upper
        ):
            return None
        if upper - lower > box.upper - box.lower:
            corrected.append(box)
        else:
            corrected.append(_Interval(lower, upper))
    return tuple(corrected)


def _certify_cell_once(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    initial_angle: float,
    target_angle: float,
    parameter: _Interval,
    state_box: tuple[_Interval, ...],
    index: int,
    corrector_steps: int,
    relative_layout: RelativeStateLayout | None = None,
    augmented: bool = False,
    augmented_anchor: tuple[float, ...] | None = None,
    augmented_tangent: tuple[float, ...] | None = None,
) -> tuple[
    IntervalBranchCellWitness | None,
    tuple[_Interval, ...] | None,
    str | None,
]:
    if augmented and (augmented_anchor is None or augmented_tangent is None or len(state_box) < 2):
        return None, None, f"AUGMENTED_CONTRACT_INVALID:{index}"
    center = np.asarray([(item.lower + item.upper) / 2.0 for item in state_box])
    parameter_center = _Interval.point((parameter.lower + parameter.upper) / 2.0)
    point_box = tuple(_Interval.point(float(value)) for value in center)
    physical_state = state_box[:-1] if augmented else state_box
    physical_parameter = state_box[-1] if augmented else parameter
    midpoint_jacobian = _interval_jacobian(
        joints,
        intermediate,
        tuple(point_box[:-1]) if augmented else point_box,
        _Interval.point(float(center[-1])) if augmented else parameter_center,
        initial_angle,
        target_angle,
        relative_layout,
        include_parameter_derivative=augmented,
    )
    if augmented:
        midpoint_jacobian = _augment_jacobian_with_hyperplane(
            midpoint_jacobian, augmented_tangent
        )
    midpoint = np.asarray(
        [[(item.lower + item.upper) / 2.0 for item in row] for row in midpoint_jacobian]
    )
    try:
        preconditioner = np.linalg.inv(midpoint)
    except np.linalg.LinAlgError:
        return None, None, f"CELL_PRECONDITIONER_UNAVAILABLE:{index}"
    if not np.all(np.isfinite(preconditioner)):
        return None, None, f"CELL_PRECONDITIONER_UNAVAILABLE:{index}"

    jacobian = _interval_jacobian(
        joints,
        intermediate,
        physical_state,
        physical_parameter,
        initial_angle,
        target_angle,
        relative_layout,
        include_parameter_derivative=augmented,
    )
    if augmented:
        jacobian = _augment_jacobian_with_hyperplane(jacobian, augmented_tangent)
    error_matrix = _identity_minus_point_interval_product(preconditioner, jacobian)
    absolute_error = tuple(tuple(item.absolute_upper() for item in row) for row in error_matrix)
    unscaled_contraction = _matrix_infinity_norm_upper(absolute_error)
    contraction, variable_scaling = _strict_diagonal_similarity_infinity_bound(absolute_error)
    spectral_error = _matrix_spectral_norm_upper(absolute_error)
    preconditioner_absolute = tuple(
        tuple(abs(float(value)) for value in row) for row in preconditioner
    )
    scaled_preconditioner_infinity_norm = _matrix_infinity_norm_upper(
        tuple(
            tuple(_up(value / scale) for value in row)
            for row, scale in zip(preconditioner_absolute, variable_scaling, strict=True)
        )
    )
    if (
        not isfinite(contraction)
        or not isfinite(spectral_error)
        or not isfinite(scaled_preconditioner_infinity_norm)
        or contraction >= 1.0
        or scaled_preconditioner_infinity_norm <= 0.0
    ):
        return None, None, f"CELL_JACOBIAN_NONSINGULARITY_NOT_PROVEN:{index}"

    residual = _interval_residual(
        joints,
        intermediate,
        point_box,
        parameter_center if augmented else parameter,
        initial_angle,
        target_angle,
        relative_layout,
        augmented,
        augmented_anchor,
        augmented_tangent,
    )
    correction = _point_matrix_interval_vector(preconditioner, residual)
    displacement = tuple(
        _Interval(_down(item.lower - value), _up(item.upper - value))
        for item, value in zip(state_box, center, strict=True)
    )
    remainder = _interval_matrix_vector(error_matrix, displacement)
    krawczyk = tuple(
        _Interval.point(float(value)) - correction_item + remainder_item
        for value, correction_item, remainder_item in zip(
            center, correction, remainder, strict=True
        )
    )
    strict = all(
        enclosure.lower > box.lower and enclosure.upper < box.upper
        for enclosure, box in zip(krawczyk, state_box, strict=True)
    )
    if not strict:
        return None, krawczyk, f"CELL_KRAWCZYK_INCLUSION_FAILED:{index}"
    # q_inf < 1 proves I - C*J is invertible in the subordinate infinity
    # norm.  Convert the resulting inverse bound to a Euclidean singular-value
    # lower bound via ||A||_2 <= sqrt(n) ||A||_inf.  The separately reported
    # coarse spectral_error bound is diagnostic only; requiring it below one
    # would discard valid infinity-norm contractions.
    numerator = _down(1.0 - contraction)
    root_dimension = _up(len(state_box) ** 0.5)
    # For S=diag(variable_scaling), B=S^-1*(I-CJ)*S and max(diag(S))=1.
    # Therefore ||J^-1||_inf <= ||S^-1 C||_inf/(1-||B||_inf).
    denominator = _up(root_dimension * scaled_preconditioner_infinity_norm)
    sigma_lower = _down(numerator / denominator)
    if not isfinite(sigma_lower) or sigma_lower <= 0.0:
        return None, None, f"CELL_JACOBIAN_NONSINGULARITY_NOT_PROVEN:{index}"
    witness = IntervalBranchCellWitness(
        cell_index=index,
        parameter_interval=(parameter.lower, parameter.upper),
        state_bounds=tuple((item.lower, item.upper) for item in state_box),
        krawczyk_bounds=tuple((item.lower, item.upper) for item in krawczyk),
        strict_krawczyk_inclusion=True,
        contraction_bound=contraction,
        spectral_error_bound=spectral_error,
        jacobian_singular_value_lower_bound=sigma_lower,
        unscaled_contraction_bound=unscaled_contraction,
        variable_scaling=variable_scaling,
        corrector_steps=corrector_steps,
    )
    return witness, krawczyk, None


def _interval_residual(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    state: tuple[_Interval, ...],
    parameter: _Interval,
    initial_angle: float,
    target_angle: float,
    relative_layout: RelativeStateLayout | None = None,
    augmented: bool = False,
    augmented_anchor: tuple[float, ...] | None = None,
    augmented_tangent: tuple[float, ...] | None = None,
) -> tuple[_Interval, ...]:
    if augmented:
        if augmented_anchor is None or augmented_tangent is None or len(state) < 1:
            raise ValueError("augmented residual contract is incomplete")
        physical_state = state[:-1]
        physical_parameter = state[-1]
    else:
        physical_state = state
        physical_parameter = parameter
    poses = _interval_poses(
        intermediate, physical_state, physical_parameter, initial_angle, target_angle,
        relative_layout,
    )
    residuals: list[_Interval] = []
    for joint in joints:
        first = _transform_point(poses[joint.body_i], joint.local_anchor_i)
        second = _transform_point(poses[joint.body_j], joint.local_anchor_j)
        residuals.extend((first[0] - second[0], first[1] - second[1]))
    if augmented:
        hyperplane = _Interval.point(0.0)
        for direction, value, reference in zip(
            augmented_tangent, state, augmented_anchor, strict=True
        ):
            hyperplane = hyperplane + (value - _Interval.point(reference)).scale(direction)
        residuals.append(hyperplane - parameter)
    return tuple(residuals)


def _interval_jacobian(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    state: tuple[_Interval, ...],
    parameter: _Interval,
    initial_angle: float,
    target_angle: float,
    relative_layout: RelativeStateLayout | None = None,
    include_parameter_derivative: bool = False,
) -> tuple[tuple[_Interval, ...], ...]:
    poses = _interval_poses(intermediate, state, parameter, initial_angle, target_angle, relative_layout)
    dimension = len(state) + (1 if include_parameter_derivative else 0)
    zero_row = [_Interval.point(0.0) for _ in range(dimension)]
    pose_jacobians: dict[str, list[list[_Interval]]] = {
        "G": [list(zero_row), list(zero_row), list(zero_row)],
        "W": [
            [
                _Interval.point(1.0 if column == 0 else 0.0)
                for column in range(dimension)
            ],
            [
                _Interval.point(1.0 if column == 1 else 0.0)
                for column in range(dimension)
            ],
            [
                _Interval.point(target_angle - initial_angle)
                if include_parameter_derivative and column == dimension - 1
                else _Interval.point(0.0)
                for column in range(dimension)
            ],
        ],
    }
    if relative_layout is None:
        for index, body in enumerate(intermediate):
            start = 2 + 3 * index
            jac = [list(zero_row), list(zero_row), list(zero_row)]
            jac[0][start] = _Interval.point(1.0)
            jac[1][start + 1] = _Interval.point(1.0)
            jac[2][start + 2] = _Interval.point(1.0)
            pose_jacobians[body] = jac
    else:
        for body in relative_layout.intermediate:
            start = 2 + 3 * relative_layout.intermediate.index(body)
            parent = relative_layout.parent[body]
            parent_pose = poses[parent]
            parent_jac = pose_jacobians[parent]
            tx, ty, _delta = state[start : start + 3]
            cosine = _cos_interval(parent_pose[2])
            sine = _sin_interval(parent_pose[2])
            dx_dtheta = _Interval.point(0.0) - sine * tx - cosine * ty
            dy_dtheta = cosine * tx - sine * ty
            jac = [list(parent_jac[0]), list(parent_jac[1]), list(parent_jac[2])]
            for column in range(dimension):
                jac[0][column] = jac[0][column] + dx_dtheta * parent_jac[2][column]
                jac[1][column] = jac[1][column] + dy_dtheta * parent_jac[2][column]
            jac[0][start] = jac[0][start] + cosine
            jac[0][start + 1] = jac[0][start + 1] - sine
            jac[1][start] = jac[1][start] + sine
            jac[1][start + 1] = jac[1][start + 1] + cosine
            jac[2][start + 2] = jac[2][start + 2] + _Interval.point(1.0)
            pose_jacobians[body] = jac

    rows = [[_Interval.point(0.0) for _ in range(dimension)] for _ in range(2 * len(joints))]
    for joint_index, joint in enumerate(joints):
        for body, anchor, sign in (
            (joint.body_i, joint.local_anchor_i, 1.0),
            (joint.body_j, joint.local_anchor_j, -1.0),
        ):
            if body == "G":
                continue
            sine = _sin_interval(poses[body][2])
            cosine = _cos_interval(poses[body][2])
            point_pose = (
                (_Interval.point(1.0), _Interval.point(0.0), sine.scale(-anchor[0]) - cosine.scale(anchor[1])),
                (_Interval.point(0.0), _Interval.point(1.0), cosine.scale(anchor[0]) - sine.scale(anchor[1])),
            )
            body_jac = pose_jacobians[body]
            for row_offset, point_derivatives in enumerate(point_pose):
                for column in range(dimension):
                    contribution = _Interval.point(0.0)
                    for pose_index in range(3):
                        contribution = contribution + point_derivatives[pose_index] * body_jac[pose_index][column]
                    rows[2 * joint_index + row_offset][column] = rows[2 * joint_index + row_offset][column] + contribution.scale(sign)
    return tuple(tuple(row) for row in rows)


def _augment_jacobian_with_hyperplane(
    closure_jacobian: tuple[tuple[_Interval, ...], ...],
    tangent: tuple[float, ...] | None,
) -> tuple[tuple[_Interval, ...], ...]:
    """Append the pseudo-arclength row to an already augmented closure Jacobian."""

    if tangent is None or len(tangent) != len(closure_jacobian[0]):
        raise ValueError("augmented tangent dimension does not match Jacobian")
    return (*closure_jacobian, tuple(_Interval.point(value) for value in tangent))


def _interval_poses(
    intermediate: Sequence[str],
    state: tuple[_Interval, ...],
    parameter: _Interval,
    initial_angle: float,
    target_angle: float,
    relative_layout: RelativeStateLayout | None = None,
) -> dict[str, tuple[_Interval, _Interval, _Interval]]:
    moving_angle = _Interval.point(initial_angle) + parameter.scale(
        target_angle - initial_angle
    )
    poses = {
        "G": (_Interval.point(0.0), _Interval.point(0.0), _Interval.point(0.0)),
        "W": (state[0], state[1], moving_angle),
    }
    if relative_layout is None:
        for index, body in enumerate(intermediate):
            offset = 2 + 3 * index
            poses[body] = (state[offset], state[offset + 1], state[offset + 2])
    else:
        for body in relative_layout.intermediate:
            offset = 2 + 3 * relative_layout.intermediate.index(body)
            parent = poses[relative_layout.parent[body]]
            tx, ty, delta = state[offset:offset + 3]
            cosine = _cos_interval(parent[2])
            sine = _sin_interval(parent[2])
            poses[body] = (
                parent[0] + cosine * tx - sine * ty,
                parent[1] + sine * tx + cosine * ty,
                parent[2] + delta,
            )
    return poses


def _transform_point(
    pose: tuple[_Interval, _Interval, _Interval], anchor: tuple[float, float]
) -> tuple[_Interval, _Interval]:
    x, y, angle = pose
    cosine = _cos_interval(angle)
    sine = _sin_interval(angle)
    return (
        x + cosine.scale(anchor[0]) - sine.scale(anchor[1]),
        y + sine.scale(anchor[0]) + cosine.scale(anchor[1]),
    )


def _identity_minus_point_interval_product(
    point: np.ndarray, interval: tuple[tuple[_Interval, ...], ...]
) -> tuple[tuple[_Interval, ...], ...]:
    size = len(interval)
    rows: list[tuple[_Interval, ...]] = []
    for i in range(size):
        row: list[_Interval] = []
        for j in range(size):
            total = _Interval.point(0.0)
            for k in range(size):
                total = total + interval[k][j].scale(float(point[i, k]))
            row.append(_Interval.point(1.0 if i == j else 0.0) - total)
        rows.append(tuple(row))
    return tuple(rows)


def _point_matrix_interval_vector(
    matrix: np.ndarray, vector: tuple[_Interval, ...]
) -> tuple[_Interval, ...]:
    result: list[_Interval] = []
    for row in matrix:
        total = _Interval.point(0.0)
        for coefficient, value in zip(row, vector, strict=True):
            total = total + value.scale(float(coefficient))
        result.append(total)
    return tuple(result)


def _interval_matrix_vector(
    matrix: tuple[tuple[_Interval, ...], ...], vector: tuple[_Interval, ...]
) -> tuple[_Interval, ...]:
    result: list[_Interval] = []
    for row in matrix:
        total = _Interval.point(0.0)
        for coefficient, value in zip(row, vector, strict=True):
            total = total + coefficient * value
        result.append(total)
    return tuple(result)


def _sin_interval(value: _Interval) -> _Interval:
    return _trig_interval(value, sine=True)


def _cos_interval(value: _Interval) -> _Interval:
    return _trig_interval(value, sine=False)


def _trig_interval(value: _Interval, *, sine: bool) -> _Interval:
    # A deliberately narrow rigorous kernel is preferable to an optimistic
    # platform-libm enclosure.  Inside [-4/5, 4/5] sin is monotone and cos is
    # monotone in |x|; exact-rational Taylor sums plus a Lagrange remainder
    # enclose each endpoint.  This overlaps the nearest-pi/2 reduction zone,
    # avoiding a conservative coverage gap around the former 3/4 boundary.
    # Outside it, the universal range fails closed.
    if value.lower < -_TRIG_TAYLOR_RADIUS or value.upper > _TRIG_TAYLOR_RADIUS:
        midpoint = (value.lower + value.upper) / 2.0
        quadrant = int(round(midpoint / (pi / 2.0)))
        lower_multiple = quadrant * _PI_OVER_TWO_LOWER
        upper_multiple = quadrant * _PI_OVER_TWO_UPPER
        if lower_multiple > upper_multiple:
            lower_multiple, upper_multiple = upper_multiple, lower_multiple
        shift = _fraction_interval(lower_multiple, upper_multiple)
        reduced = value - shift
        if (
            reduced.lower < -_TRIG_TAYLOR_RADIUS
            or reduced.upper > _TRIG_TAYLOR_RADIUS
        ):
            return _Interval(-1.0, 1.0)
        phase = quadrant % 4
        if sine:
            use_sine, negate = ((True, False), (False, False), (True, True), (False, True))[
                phase
            ]
        else:
            use_sine, negate = ((False, False), (True, True), (False, True), (True, False))[
                phase
            ]
        result = _trig_interval(reduced, sine=use_sine)
        return _Interval(-result.upper, -result.lower) if negate else result
    if sine:
        lower = _taylor_point_enclosure(value.lower, sine=True).lower
        upper = _taylor_point_enclosure(value.upper, sine=True).upper
        return _Interval(max(-1.0, lower), min(1.0, upper))
    farthest = value.lower if abs(value.lower) >= abs(value.upper) else value.upper
    nearest = (
        0.0
        if value.lower <= 0.0 <= value.upper
        else value.lower
        if abs(value.lower) <= abs(value.upper)
        else value.upper
    )
    lower = _taylor_point_enclosure(farthest, sine=False).lower
    upper = _taylor_point_enclosure(nearest, sine=False).upper
    return _Interval(max(-1.0, lower), min(1.0, upper))


def _taylor_point_enclosure(value: float, *, sine: bool) -> _Interval:
    x = Fraction.from_float(float(value))
    terms = 12
    total = Fraction(0)
    for index in range(terms + 1):
        exponent = 2 * index + (1 if sine else 0)
        total += (-1 if index % 2 else 1) * x**exponent / factorial(exponent)
    remainder_exponent = 2 * terms + (3 if sine else 2)
    remainder = abs(x) ** remainder_exponent / factorial(remainder_exponent)
    return _fraction_interval(total - remainder, total + remainder)


def _fraction_interval(lower: Fraction, upper: Fraction) -> _Interval:
    lower_float = float(lower)
    upper_float = float(upper)
    if Fraction.from_float(lower_float) > lower:
        lower_float = nextafter(lower_float, -inf)
    if Fraction.from_float(upper_float) < upper:
        upper_float = nextafter(upper_float, inf)
    return _Interval(lower_float, upper_float)


def _box_subset(first: tuple[_Interval, ...], second: tuple[_Interval, ...]) -> bool:
    return all(
        outer.lower <= inner.lower and inner.upper <= outer.upper
        for inner, outer in zip(first, second, strict=True)
    )


def _box_subset_at_endpoint(
    first: tuple[_Interval, ...], second: tuple[_Interval, ...]
) -> bool:
    """Allow at most four outward IEEE-754 ulps at a shared endpoint.

    The tolerance is measured from the actual endpoint in the direction in
    which the enclosure may have rounded.  This keeps the boundary exception
    finite and explicit, including for negative and zero endpoints.
    """
    return all(
        first_item.lower
        >= second_item.lower - 4.0 * _outward_ulp(second_item.lower, lower=True)
        and first_item.upper
        <= second_item.upper + 4.0 * _outward_ulp(second_item.upper, lower=False)
        for first_item, second_item in zip(first, second, strict=True)
    )


def _outward_ulp(value: float, *, lower: bool) -> float:
    """Return one finite ulp from ``value`` toward the permitted exterior."""

    direction = -inf if lower else inf
    # At a binary-exponent boundary the two adjacent spacings differ by 2x.
    # Use the larger adjacent spacing so "four ulps" remains stable when an
    # outward-rounded endpoint crosses that boundary.
    toward = abs(nextafter(value, direction) - value)
    opposite = abs(nextafter(value, inf if lower else -inf) - value)
    return max(toward, opposite)


def _certify_endpoint_link(
    joints: Sequence[DimensionalJoint],
    intermediate: Sequence[str],
    initial_angle: float,
    target_angle: float,
    left_witness: IntervalBranchCellWitness,
    left_box: tuple[_Interval, ...],
    right_witness: IntervalBranchCellWitness,
    right_box: tuple[_Interval, ...],
    augmented: bool = False,
    augmented_anchor: tuple[float, ...] | None = None,
    augmented_tangent: tuple[float, ...] | None = None,
) -> IntervalBranchLinkWitness | None:
    """Prove adjacent parameter cells share the unique root at their endpoint."""
    shared_parameter = left_witness.parameter_interval[1]
    if shared_parameter != right_witness.parameter_interval[0]:
        return None
    parameter = _Interval.point(shared_parameter)
    attempts = (
        (
            left_witness.cell_index,
            left_box,
            right_witness.cell_index,
            right_box,
            "LEFT_TO_RIGHT",
        ),
        (
            right_witness.cell_index,
            right_box,
            left_witness.cell_index,
            left_box,
            "RIGHT_TO_LEFT",
        ),
    )
    for source_index, source_box, _target_index, target_box, direction in attempts:
        _witness, image, error = _certify_cell_once(
            joints,
            intermediate,
            initial_angle,
            target_angle,
            parameter,
            source_box,
            source_index,
            0,
            None,
            augmented,
            augmented_anchor,
            augmented_tangent,
        )
        # At an augmented-cell boundary the internal parameter is itself on
        # the source box boundary, so strict self-inclusion is not expected.
        # The adjacent-cell theorem already proves uniqueness; endpoint
        # linkage only needs a finite Krawczyk image contained in the target
        # enclosure, with the Jacobian nonsingularity checks retained by the
        # single-cell kernel.
        if (
            image is not None
            and (error is None or error.startswith("CELL_KRAWCZYK_INCLUSION_FAILED:"))
            and _box_subset_at_endpoint(image, target_box)
        ):
            return IntervalBranchLinkWitness(
                left_witness.cell_index,
                right_witness.cell_index,
                shared_parameter,
                source_index,
                tuple((bound.lower, bound.upper) for bound in image),
                tuple((bound.lower, bound.upper) for bound in target_box),
                direction,
            )
    return None


def certify_two_sided_high_r_interval_branch(
    seed: HighRDimensionalSeed,
    *,
    target_rotation_deg: float,
    negative_cells: Sequence[IntervalBranchCell],
    positive_cells: Sequence[IntervalBranchCell],
    negative_anchor: Sequence[float],
    negative_tangent: Sequence[float],
    positive_anchor: Sequence[float],
    positive_tangent: Sequence[float],
    state_coordinates: Literal["ABSOLUTE", "RELATIVE_TREE"] = "ABSOLUTE",
) -> TwoSidedHighRIntervalBranchCertificate:
    """Certify two monotone local arcs independently and glue their center boxes."""
    def run(cells, anchor, tangent):
        upper = max((cell.parameter_upper for cell in cells), default=0.0)
        return certify_high_r_interval_branch(
            seed, target_rotation_deg=target_rotation_deg, cells=cells,
            parameter_domain=(0.0, upper),
            parameterization="AUGMENTED_INTERNAL_PARAMETER",
            augmented_anchor=anchor, augmented_tangent=tangent,
            state_coordinates=state_coordinates,
        )
    negative = run(negative_cells, negative_anchor, negative_tangent)
    positive = run(positive_cells, positive_anchor, positive_tangent)
    reasons = ["INDEPENDENT_ORDERED_ARCS"]
    if negative.status != "CERTIFIED" or positive.status != "CERTIFIED":
        return TwoSidedHighRIntervalBranchCertificate(
            "UNKNOWN", negative, positive, tuple((*reasons, "SIDE_CERTIFICATE_FAILED"))
        )
    if not negative.cells or not positive.cells:
        return TwoSidedHighRIntervalBranchCertificate(
            "UNKNOWN", negative, positive, tuple((*reasons, "SHARED_CENTER_BOX_MISSING"))
        )
    for left, right in zip(negative.cells[0].state_bounds, positive.cells[0].state_bounds, strict=True):
        if max(left[0], right[0]) > min(left[1], right[1]):
            return TwoSidedHighRIntervalBranchCertificate(
                "UNKNOWN", negative, positive, tuple((*reasons, "SHARED_CENTER_BOX_DISJOINT"))
            )
    return TwoSidedHighRIntervalBranchCertificate(
        "CERTIFIED", negative, positive,
        tuple((*reasons, "BOTH_SIDES_CERTIFIED", "SHARED_CENTER_BOX_OVERLAP", "LOCAL_ONLY_NOT_GLOBAL")),
    )


def audit_interval_branch_prefix(
    certificate: HighRIntervalBranchCertificate,
) -> HighRIntervalPrefixAudit:
    """Recheck strict cell evidence and linkage before claiming a proved prefix."""
    cells = certificate.cells
    if not cells:
        return HighRIntervalPrefixAudit("UNKNOWN", None, 0, None, ("PREFIX_CELLS_REQUIRED",))
    domain_lower, domain_upper = certificate.parameter_domain
    if cells[0].parameter_interval[0] != domain_lower:
        return HighRIntervalPrefixAudit(
            "UNKNOWN", None, 0, None, ("PREFIX_DOES_NOT_START_AT_DOMAIN_LOWER",)
        )
    previous_upper: float | None = None
    for index, cell in enumerate(cells):
        lower, upper = cell.parameter_interval
        if (
            not cell.strict_krawczyk_inclusion
            or not isfinite(cell.contraction_bound)
            or cell.contraction_bound >= 1.0
            or not isfinite(cell.jacobian_singular_value_lower_bound)
            or cell.jacobian_singular_value_lower_bound <= 0.0
        ):
            return HighRIntervalPrefixAudit(
                "UNKNOWN", None, index, None, (f"PREFIX_CELL_INVALID:{index}",),
                index, cell.parameter_interval,
            )
        if previous_upper is not None and lower > previous_upper:
            return HighRIntervalPrefixAudit(
                "UNKNOWN", None, index, None, (f"PREFIX_PARAMETER_GAP:{index}",)
                , index, cell.parameter_interval,
            )
        if previous_upper is not None and upper <= previous_upper:
            return HighRIntervalPrefixAudit(
                "UNKNOWN", None, index, None, (f"PREFIX_CELLS_NOT_ORDERED:{index}",)
                , index, cell.parameter_interval,
            )
        previous_upper = upper
    explicit_links = {
        (link.left_cell_index, link.right_cell_index): link for link in certificate.links
    }
    for index, (first, second) in enumerate(zip(cells, cells[1:], strict=False)):
        if explicit_links:
            link = explicit_links.get((first.cell_index, second.cell_index))
            linked = link is not None and link.shared_parameter == first.parameter_interval[1]
        else:
            first_image = tuple(_Interval(*bound) for bound in first.krawczyk_bounds)
            first_state = tuple(_Interval(*bound) for bound in first.state_bounds)
            second_image = tuple(_Interval(*bound) for bound in second.krawczyk_bounds)
            second_state = tuple(_Interval(*bound) for bound in second.state_bounds)
            linked = _box_subset(first_image, second_state) or _box_subset(
                second_image, first_state
            )
        if not linked:
            return HighRIntervalPrefixAudit(
                "UNKNOWN",
                None,
                index + 1,
                None,
                (f"PREFIX_CELL_LINK_NOT_PROVEN:{index}:{index + 1}",),
                index + 1,
                second.parameter_interval,
            )
    assert previous_upper is not None
    full_domain = previous_upper == domain_upper
    if full_domain and certificate.status != "CERTIFIED":
        return HighRIntervalPrefixAudit(
            "UNKNOWN",
            None,
            len(cells),
            None,
            ("FULL_DOMAIN_SOURCE_CERTIFICATE_NOT_CERTIFIED",),
        )
    return HighRIntervalPrefixAudit(
        "FULL_DOMAIN_CERTIFIED" if certificate.status == "CERTIFIED" else "PREFIX_CERTIFIED",
        (domain_lower, previous_upper),
        len(cells),
        min(cell.jacobian_singular_value_lower_bound for cell in cells),
        (
            (
                "FULL_DOMAIN_INTERVAL_BRANCH_CERTIFICATE_REAUDITED"
                if full_domain
                else "CONTIGUOUS_LINKED_PREFIX_ONLY_FULL_DOMAIN_NOT_PROVEN"
            ),
        ),
    )


def _matrix_infinity_norm_upper(matrix: Sequence[Sequence[float]]) -> float:
    return max((_sum_upper(row) for row in matrix), default=0.0)


def _strict_diagonal_similarity_infinity_bound(
    absolute_error: Sequence[Sequence[float]],
) -> tuple[float, tuple[float, ...]]:
    """Bound ``||S^-1 A S||_inf`` with an exact power-of-two diagonal ``S``.

    Floating-point balancing is used only to propose exponents.  The returned
    norm is recomputed from the non-negative matrix with outward rounding, so
    no non-rigorous eigensolver result participates in the proof.
    """

    size = len(absolute_error)
    identity_scaling = tuple(1.0 for _ in range(size))
    unscaled = _matrix_infinity_norm_upper(absolute_error)
    if size == 0 or any(len(row) != size for row in absolute_error):
        return unscaled, identity_scaling
    proposal = np.ones(size, dtype=float)
    matrix = np.asarray(absolute_error, dtype=float)
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0.0):
        return unscaled, identity_scaling
    for _ in range(16):
        image = matrix @ proposal
        if not np.all(np.isfinite(image)):
            return unscaled, identity_scaling
        proposal = np.sqrt(proposal * np.maximum(image, 2.0**-128))
        maximum = float(np.max(proposal))
        if not isfinite(maximum) or maximum <= 0.0:
            return unscaled, identity_scaling
        proposal /= maximum
    exponents = tuple(
        max(-64, min(0, int(round(log2(max(float(value), 2.0**-64)))))) for value in proposal
    )
    scaling = tuple(2.0**exponent for exponent in exponents)
    scaled_rows = tuple(
        tuple(
            _up(_up(float(value)) * (scaling[column] / scaling[row_index]))
            for column, value in enumerate(row)
        )
        for row_index, row in enumerate(absolute_error)
    )
    scaled = _matrix_infinity_norm_upper(scaled_rows)
    if not isfinite(scaled) or scaled >= unscaled:
        return unscaled, identity_scaling
    return scaled, scaling


def _matrix_one_norm_upper(matrix: Sequence[Sequence[float]]) -> float:
    if not matrix:
        return 0.0
    return max(
        (_sum_upper(row[column] for row in matrix) for column in range(len(matrix[0]))),
        default=0.0,
    )


def _matrix_spectral_norm_upper(matrix: Sequence[Sequence[float]]) -> float:
    one = _matrix_one_norm_upper(matrix)
    infinity_norm = _matrix_infinity_norm_upper(matrix)
    return _up((one * infinity_norm) ** 0.5)


def _sum_upper(values: Iterable[float]) -> float:
    total = 0.0
    for value in values:
        total = _up(total + float(value))
    return total


def _finite_pair(value: tuple[float, float]) -> tuple[float, float]:
    try:
        return float(value[0]), float(value[1])
    except (IndexError, TypeError, ValueError):
        return inf, -inf


def _unknown(
    domain: tuple[float, float],
    names: tuple[str, ...],
    reason: str,
    cells: tuple[IntervalBranchCellWitness, ...] = (),
    links: tuple[IntervalBranchLinkWitness, ...] = (),
    *,
    failed_cell_index: int | None = None,
    failed_parameter_interval: tuple[float, float] | None = None,
) -> HighRIntervalBranchCertificate:
    return HighRIntervalBranchCertificate(
        "UNKNOWN",
        "NOT_PROVEN",
        domain,
        names,
        None,
        cells,
        (reason,),
        links,
        failed_cell_index,
        failed_parameter_interval,
    )


def _down(value: float) -> float:
    return nextafter(float(value), -inf)


def _up(value: float) -> float:
    return nextafter(float(value), inf)
