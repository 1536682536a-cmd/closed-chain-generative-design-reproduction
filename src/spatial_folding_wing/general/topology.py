"""Geometry-independent first-pass screening for planar R-joint topologies.

This module deliberately stops before dimensional synthesis.  Its Jacobian is
the linearized point-coincidence constraint matrix of one deterministic,
generic assembled configuration.  It is therefore useful for rejecting a
topology that is structurally locked or needs more independent commands than
the task permits, but it is not evidence of a collision-free folding motion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from typing import Any

import numpy as np

from .planar_topology import (
    canonical_planar_topology_code,
    enumerate_planar_r_joint_topologies,
)

_RANK_TOLERANCE = 1e-9
_DRIVE_JOINT_LOCATIONS = frozenset({"FIXED_WING", "MOVING_WING", "FLOATING"})
_SEMANTIC_ANCHOR_ROLES = frozenset(
    {"FIXED_WING", "MOVING_WING", "UNIFIED_INSTALLATION_DOMAIN"}
)


@dataclass(frozen=True, slots=True)
class TopologyScreen:
    """A deterministic structural screen, independent of wing geometry."""

    topology_id: str
    canonical_hash: str
    body_ids: tuple[str, ...]
    joint_pairs: tuple[tuple[str, str], ...]
    revolute_joint_count: int
    constraint_rank: int
    mobility: int
    recommended_drive_joint_sets: tuple[tuple[str, ...], ...]
    state: str
    reason_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "topology_id": self.topology_id,
            "canonical_hash": self.canonical_hash,
            "body_ids": list(self.body_ids),
            "revolute_joint_count": self.revolute_joint_count,
            "constraint_rank": self.constraint_rank,
            "mobility": self.mobility,
            "recommended_drive_joint_sets": [
                list(item) for item in self.recommended_drive_joint_sets
            ],
            "state": self.state,
            "reason_codes": list(self.reason_codes),
        }


def screen_planar_r_topologies(
    *,
    minimum_joints: int,
    maximum_joints: int,
    maximum_drives: int,
    maximum_topologies: int,
    allowed_drive_joint_locations: tuple[str, ...] = (
        "FIXED_WING",
        "MOVING_WING",
        "FLOATING",
    ),
    allow_direct_ground_moving_joint: bool = True,
    semantic_anchor_role_requirements: Mapping[str, int] | None = None,
) -> list[TopologyScreen]:
    """Enumerate and structurally screen a bounded 4R--10R graph slice.

    The generic graph enumerator has an explicit raw-candidate budget and at
    most six bodies.  When an eight-bar (8-link, 10R)--10R count is absent from that slice, this
    function adds one deterministic cycle-plus-chord exploratory seed so the
    requested range remains visible; those seeds are explicitly marked as
    non-exhaustive.  Neither step instantiates dimensions or establishes a
    motion path, so retained records remain pre-synthesis hints.
    """

    if not allowed_drive_joint_locations or (
        set(allowed_drive_joint_locations) - _DRIVE_JOINT_LOCATIONS
    ):
        raise ValueError("allowed drive joint locations must be fixed, moving, or floating")
    role_requirements = _normalize_semantic_anchor_role_requirements(
        semantic_anchor_role_requirements
    )
    graphs = _enumerate_unactuated_planar_topologies(
        minimum_joints, maximum_joints, maximum_drives
    )
    selected_graphs = _bounded_graph_selection(graphs, maximum_topologies)
    allowed = frozenset(allowed_drive_joint_locations)
    return [
        _screen_graph(
            graph,
            maximum_drives,
            allowed,
            allow_direct_ground_moving_joint=allow_direct_ground_moving_joint,
            semantic_anchor_role_requirements=role_requirements,
        )
        for graph in selected_graphs
    ]


def _bounded_graph_selection(
    graphs: list[dict[str, Any]], maximum_topologies: int
) -> list[dict[str, Any]]:
    """Keep an ordered prefix, while reserving one result per R-count if cut.

    Graph enumeration is ordered by revolute-joint count.  A raw prefix would
    therefore let dense 7R families consume the entire payload budget and hide
    every eight-bar (8-link, 10R)--10R result.  Complete slices retain their deterministic order;
    only truncated slices first reserve one representative from each requested
    joint count and then fill the remaining budget in enumeration order.
    """

    if maximum_topologies <= 0:
        return []
    if len(graphs) <= maximum_topologies:
        return graphs

    representatives: list[dict[str, Any]] = []
    seen_counts: set[int] = set()
    for graph in graphs:
        joint_count = len(graph["joints"])
        if joint_count not in seen_counts:
            representatives.append(graph)
            seen_counts.add(joint_count)
            if len(representatives) == maximum_topologies:
                return representatives

    selected_ids = {str(graph["topology_id"]) for graph in representatives}
    selected = representatives.copy()
    for graph in graphs:
        if str(graph["topology_id"]) in selected_ids:
            continue
        selected.append(graph)
        if len(selected) == maximum_topologies:
            break
    return selected


def _screen_graph(
    graph: dict[str, Any],
    maximum_drives: int,
    allowed_locations: frozenset[str],
    *,
    allow_direct_ground_moving_joint: bool,
    semantic_anchor_role_requirements: Mapping[str, int],
) -> TopologyScreen:
    body_ids = tuple(graph["body_ids"])
    joints = tuple(graph["joints"])
    matrix = _constraint_jacobian(body_ids, joints)
    rank = int(np.linalg.matrix_rank(matrix, tol=_RANK_TOLERANCE))
    mobility = 3 * (len(body_ids) - 1) - rank
    drive_sets = _independent_drive_sets(
        body_ids, joints, matrix, mobility, maximum_drives, allowed_locations
    )
    reasons: list[str] = ["GEOMETRY_NOT_INSTANTIATED", "CONTINUOUS_SAFETY_NOT_VERIFIED"]
    if graph.get("exploratory_fallback", False):
        reasons.extend(
            (
                "EXPLORATORY_HIGH_R_TOPOLOGY_SEED",
                "HIGH_R_TOPOLOGY_ENUMERATION_NOT_EXHAUSTIVE",
            )
        )
    has_direct_ground_moving_joint = any(
        {joint["body_i"], joint["body_j"]} == {"G", "W"} for joint in joints
    )
    has_semantic_role_capacity = _has_semantic_anchor_role_capacity(
        joints, semantic_anchor_role_requirements
    )
    if not has_semantic_role_capacity:
        state = "REJECTED"
        reasons.insert(0, "TOPOLOGY_SEMANTIC_ROLE_CAPACITY_INSUFFICIENT")
    elif not allow_direct_ground_moving_joint and has_direct_ground_moving_joint:
        state = "REJECTED"
        reasons.insert(0, "DIRECT_GROUND_MOVING_JOINT_PRESCRIBES_FIXED_PIVOT")
    elif mobility <= 0:
        state = "REJECTED"
        reasons.insert(0, "NO_GENERIC_MOBILITY")
    elif mobility > maximum_drives:
        state = "REJECTED"
        reasons.insert(0, "MOBILITY_EXCEEDS_MAXIMUM_DRIVES")
    elif not drive_sets:
        state = "REJECTED"
        reasons.insert(0, "NO_INDEPENDENT_DRIVE_SET")
    else:
        state = "RETAINED_FOR_DIMENSIONAL_SYNTHESIS"
        reasons.insert(0, "GENERIC_JACOBIAN_MOBILITY_SCREEN_PASSED")
    return TopologyScreen(
        topology_id=str(graph["topology_id"]),
        canonical_hash=str(graph["canonical_hash"]),
        body_ids=body_ids,
        joint_pairs=tuple((joint["body_i"], joint["body_j"]) for joint in joints),
        revolute_joint_count=len(joints),
        constraint_rank=rank,
        mobility=mobility,
        recommended_drive_joint_sets=drive_sets,
        state=state,
        reason_codes=tuple(reasons),
    )


def semantic_anchor_role_requirements(
    anchor_role_constraints: Sequence[Mapping[str, Any]] | None,
) -> dict[str, int]:
    """Count declared semantic anchors by role for structural screening.

    A semantic anchor must eventually bind one-to-one to a physical topology
    joint.  This helper intentionally derives only the count and role, not a
    geometric placement or a binding.  It therefore lets topology screening
    reject graphs that cannot possibly host the declared roles without
    treating a finite layout seed as a feasibility proof.
    """

    requirements = {role: 0 for role in _SEMANTIC_ANCHOR_ROLES}
    if anchor_role_constraints is None:
        return requirements
    for rule in anchor_role_constraints:
        if not isinstance(rule, Mapping):
            raise ValueError("anchor role constraint must be a mapping")
        owner = str(rule.get("owner", ""))
        if owner not in _SEMANTIC_ANCHOR_ROLES:
            raise ValueError("anchor role owner must be fixed, moving, or unified")
        joint_ids = rule.get("joint_ids", ())
        if isinstance(joint_ids, (str, bytes)) or not isinstance(joint_ids, Sequence):
            raise ValueError("anchor role joint ids must be a sequence")
        requirements[owner] += len(joint_ids)
    return requirements


def _normalize_semantic_anchor_role_requirements(
    requirements: Mapping[str, int] | None,
) -> dict[str, int]:
    if requirements is None:
        return {role: 0 for role in _SEMANTIC_ANCHOR_ROLES}
    unknown_roles = set(requirements) - _SEMANTIC_ANCHOR_ROLES
    if unknown_roles:
        raise ValueError("semantic anchor role requirements contain an unknown role")
    normalized: dict[str, int] = {}
    for role in _SEMANTIC_ANCHOR_ROLES:
        value = requirements.get(role, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("semantic anchor role requirements must be non-negative integers")
        normalized[role] = value
    return normalized


def _has_semantic_anchor_role_capacity(
    joints: Sequence[Mapping[str, Any]], requirements: Mapping[str, int]
) -> bool:
    """Test whether declared roles admit a one-to-one topology-joint binding.

    ``FIXED_WING`` and ``MOVING_WING`` anchors require a joint incident to
    their respective ground/wing body.  A unified-domain anchor is geometric
    rather than body-owned, so it may consume any otherwise unused joint.
    This is only a necessary structural condition; dimensional synthesis must
    still solve and freeze the actual semantic binding.
    """

    required_roles = tuple(
        role for role in sorted(_SEMANTIC_ANCHOR_ROLES) for _ in range(requirements[role])
    )
    if len(required_roles) > len(joints):
        return False
    eligible_joint_indices = {
        role: tuple(
            index
            for index, joint in enumerate(joints)
            if _joint_can_host_semantic_role(joint, role)
        )
        for role in _SEMANTIC_ANCHOR_ROLES
    }
    # Match the most constrained roles first so this remains deterministic
    # and avoids a unified-domain request consuming a wing-specific anchor.
    ordered_roles = tuple(
        sorted(required_roles, key=lambda role: (len(eligible_joint_indices[role]), role))
    )
    matched_role_by_joint: dict[int, int] = {}

    def assign(role_position: int, seen: set[int]) -> bool:
        for joint_index in eligible_joint_indices[ordered_roles[role_position]]:
            if joint_index in seen:
                continue
            seen.add(joint_index)
            previous = matched_role_by_joint.get(joint_index)
            if previous is None or assign(previous, seen):
                matched_role_by_joint[joint_index] = role_position
                return True
        return False

    return all(assign(position, set()) for position in range(len(ordered_roles)))


def _joint_can_host_semantic_role(joint: Mapping[str, Any], role: str) -> bool:
    bodies = {str(joint["body_i"]), str(joint["body_j"])}
    if role == "FIXED_WING":
        return "G" in bodies
    if role == "MOVING_WING":
        return "W" in bodies
    return True


def _enumerate_unactuated_planar_topologies(
    minimum_joints: int, maximum_joints: int, maximum_drives: int
) -> list[dict[str, Any]]:
    """Translate canonical 4R--10R graphs for the numeric Jacobian screen."""

    graphs: list[dict[str, Any]] = []
    for topology in enumerate_planar_r_joint_topologies(
        minimum_joints=minimum_joints,
        maximum_joints=maximum_joints,
    ):
        generic_dof = 3 * (len(topology.body_ids) - 1) - 2 * topology.revolute_joint_count
        if not 1 <= generic_dof <= maximum_drives:
            continue
        graphs.append(
            {
                "topology_id": topology.topology_id,
                "body_ids": topology.body_ids,
                "joints": tuple(
                    {
                        "joint_id": f"J{index + 1:02d}",
                        "body_i": first,
                        "body_j": second,
                    }
                    for index, (first, second) in enumerate(topology.joint_pairs)
                ),
                "canonical_hash": topology.canonical_hash,
            }
        )
    present_joint_counts = {len(graph["joints"]) for graph in graphs}
    for graph in _high_r_exploratory_fallbacks(
        minimum_joints,
        maximum_joints,
        present_joint_counts,
    ):
        generic_dof = 3 * (len(graph["body_ids"]) - 1) - 2 * len(graph["joints"])
        if 1 <= generic_dof <= maximum_drives:
            graphs.append(graph)
    return graphs


def _high_r_exploratory_fallbacks(
    minimum_joints: int,
    maximum_joints: int,
    present_joint_counts: set[int],
) -> tuple[dict[str, Any], ...]:
    """Provide one bounded eight-bar (8-link, 10R)--10R structural seed when enumeration has none.

    The full generic enumerator deliberately caps itself at six bodies. That
    cap cannot contain mobile generic eight-bar (8-link, 10R)--10R mechanisms: eight-bar (8-link, 10R) requires at
    least seven bodies, while 9R and 10R require eight. These cycle-plus-chord
    graphs extend only the structural screen. They are not an exhaustive
    topology search and do not instantiate geometry, solve closure, or prove a
    continuous motion branch.
    """

    templates = {
        # Seven-body eight-bar (8-link, 10R): a 7-cycle plus one chord, generic mobility two.
        8: (7, ((0, 2),)),
        # Eight-body 9R: an 8-cycle plus one chord, generic mobility three.
        9: (8, ((0, 2),)),
        # Eight-body 10R: an 8-cycle plus two chords, generic mobility one.
        10: (8, ((0, 2), (3, 6))),
    }
    fallbacks: list[dict[str, Any]] = []
    for joint_count in range(max(8, minimum_joints), min(10, maximum_joints) + 1):
        if joint_count in present_joint_counts:
            continue
        body_count, chord_indices = templates[joint_count]
        body_ids = ("G", "W") + tuple(f"L{index}" for index in range(body_count - 2))
        intermediate = body_ids[2:]
        split = max(1, len(intermediate) // 2)
        cycle_order = (
            "G",
            *intermediate[:split],
            "W",
            *intermediate[split:],
        )
        cycle_pairs = tuple(
            (cycle_order[index], cycle_order[(index + 1) % body_count])
            for index in range(body_count)
        )
        chord_pairs = tuple(
            (cycle_order[first], cycle_order[second]) for first, second in chord_indices
        )
        joint_pairs = cycle_pairs + chord_pairs
        canonical_code = canonical_planar_topology_code(body_ids, joint_pairs)
        fallbacks.append(
            {
                "topology_id": f"PT-{joint_count}R-EXPLORATORY-SEED-001",
                "body_ids": body_ids,
                "joints": tuple(
                    {
                        "joint_id": f"J{index + 1:02d}",
                        "body_i": first,
                        "body_j": second,
                    }
                    for index, (first, second) in enumerate(joint_pairs)
                ),
                "canonical_hash": sha256(canonical_code.encode("utf-8")).hexdigest(),
                "exploratory_fallback": True,
            }
        )
    return tuple(fallbacks)


def _constraint_jacobian(
    body_ids: tuple[str, ...], joints: tuple[dict[str, Any], ...]
) -> np.ndarray:
    """Build the point-coincidence Jacobian at a generic assembled pose.

    Each non-ground planar body contributes ``(vx, vy, omega)``.  A revolute
    joint at world point ``p`` requires both bodies to have the same velocity
    at p.  Assigning deterministic distinct points defines a valid local-anchor
    realization at the all-zero pose and avoids a Gruebler-only decision.
    """

    columns = {
        body_id: 3 * index
        for index, body_id in enumerate(body for body in body_ids if body != "G")
    }
    matrix = np.zeros((2 * len(joints), 3 * (len(body_ids) - 1)), dtype=float)
    for index, joint in enumerate(joints):
        point = _generic_joint_point(index)
        for body_id, direction in ((joint["body_i"], 1.0), (joint["body_j"], -1.0)):
            offset = columns.get(body_id)
            if offset is None:
                continue
            matrix[2 * index, offset : offset + 3] += (direction, 0.0, -direction * point[1])
            matrix[2 * index + 1, offset : offset + 3] += (0.0, direction, direction * point[0])
    return matrix


def _generic_joint_point(index: int) -> tuple[float, float]:
    # Fixed irrational-looking coefficients keep the screen reproducible and
    # avoid the symmetric positions that can create an accidental rank defect.
    return (0.713 * (index + 1) + 0.119 * index * index, 0.487 * (index + 1) ** 2 + 0.173)


def _independent_drive_sets(
    body_ids: tuple[str, ...],
    joints: tuple[dict[str, Any], ...],
    constraint_jacobian: np.ndarray,
    mobility: int,
    maximum_drives: int,
    allowed_locations: frozenset[str],
) -> tuple[tuple[str, ...], ...]:
    if mobility <= 0 or mobility > maximum_drives:
        return ()
    tangent = _right_nullspace(constraint_jacobian)
    if tangent.shape[1] != mobility:
        return ()
    gradients = np.vstack([_relative_angle_gradient(body_ids, joint) for joint in joints])
    available = gradients @ tangent
    for count in range(mobility, min(maximum_drives, len(joints)) + 1):
        accepted: list[tuple[str, ...]] = []
        for indices in combinations(range(len(joints)), count):
            if any(
                not (drive_joint_location_options(joints[index]) & allowed_locations)
                for index in indices
            ):
                continue
            if (
                np.linalg.matrix_rank(available[list(indices), :], tol=_RANK_TOLERANCE)
                == mobility
            ):
                accepted.append(tuple(str(joints[index]["joint_id"]) for index in indices))
                if len(accepted) == 3:
                    return tuple(accepted)
        if accepted:
            return tuple(accepted[:3])
    return ()


def drive_joint_location_options(joint: dict[str, Any]) -> frozenset[str]:
    """Return installation roles compatible with a topology-level joint.

    This is role information only; dimensions and actuator envelopes remain
    unknown until later synthesis.  A direct G--W joint can be driven from
    either wing side, while intermediate-link joints are floating.
    """

    bodies = {str(joint["body_i"]), str(joint["body_j"])}
    if bodies == {"G", "W"}:
        return frozenset({"FIXED_WING", "MOVING_WING"})
    if "G" in bodies:
        return frozenset({"FIXED_WING"})
    if "W" in bodies:
        return frozenset({"MOVING_WING"})
    return frozenset({"FLOATING"})


def _right_nullspace(matrix: np.ndarray) -> np.ndarray:
    _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.count_nonzero(singular_values > _RANK_TOLERANCE))
    return right_vectors[rank:, :].T


def _relative_angle_gradient(body_ids: tuple[str, ...], joint: dict[str, Any]) -> np.ndarray:
    columns = {
        body_id: 3 * index
        for index, body_id in enumerate(body for body in body_ids if body != "G")
    }
    gradient = np.zeros(3 * (len(body_ids) - 1), dtype=float)
    for body_id, direction in ((joint["body_i"], 1.0), (joint["body_j"], -1.0)):
        offset = columns.get(body_id)
        if offset is not None:
            gradient[offset + 2] += direction
    return gradient
