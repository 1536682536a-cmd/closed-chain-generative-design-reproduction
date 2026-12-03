"""Bounded enumeration of generic planar R-joint mechanism topologies.

This module is intentionally combinatorial.  A returned topology is a
connected, simple, joint-complete graph with distinguished fixed (``G``) and
moving (``W``) wing bodies.  It is *not* a dimensional mechanism, and its
presence is not a claim about mobility, assembly, clearance, or safety.

The first public slice is explicitly limited to four through ten revolute
joints.  To keep that search auditable, it considers at most six bodies and
35,000 raw edge-set candidates per request.  Later synthesis stages must still
establish dimensional and continuous-motion feasibility.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, permutations
from math import comb

_MINIMUM_SUPPORTED_REVOLUTE_JOINTS = 4
_MAXIMUM_SUPPORTED_REVOLUTE_JOINTS = 10
_MAXIMUM_ENUMERATED_BODY_COUNT = 6
_MAXIMUM_ENUMERATED_EDGE_COUNT = (
    _MAXIMUM_ENUMERATED_BODY_COUNT * (_MAXIMUM_ENUMERATED_BODY_COUNT - 1) // 2
)
_MAXIMUM_RAW_GRAPH_CANDIDATES = 35_000
_FIXED_WING_BODY_ID = "G"
_MOVING_WING_BODY_ID = "W"

JointPair = tuple[str, str]


@dataclass(frozen=True, slots=True)
class PlanarRJointTopology:
    """One canonical, geometry-independent planar R-joint link graph.

    ``G`` and ``W`` are role-bearing labels and are never relabelled.  Only
    intermediate link labels can be permuted during canonicalisation.
    """

    topology_id: str
    body_ids: tuple[str, ...]
    joint_pairs: tuple[JointPair, ...]
    revolute_joint_count: int
    canonical_code: str
    canonical_hash: str


def enumerate_planar_r_joint_topologies(
    *,
    minimum_joints: int = _MINIMUM_SUPPORTED_REVOLUTE_JOINTS,
    maximum_joints: int = _MAXIMUM_SUPPORTED_REVOLUTE_JOINTS,
) -> tuple[PlanarRJointTopology, ...]:
    """Enumerate canonical generic 4R--10R graphs with fixed/moving roles.

    A graph must be simple, connected, contain both ``G`` and ``W``, and give
    every body at least two incident revolute joints.  The last condition
    excludes dangling links.  Enumeration is additionally capped at six bodies
    (15 possible edges) and 35,000 raw edge-set candidates per call so that
    7R--10R requests remain bounded.

    The result order and identifiers are deterministic.  Callers must perform
    dimensional synthesis and motion/safety verification separately.

    Raises:
        ValueError: If the requested joint interval is reversed or extends
            beyond the explicit 4R--10R implementation scope, or exceeds the
            fixed search budget.
    """

    _validate_joint_bounds(minimum_joints, maximum_joints)
    _validate_search_budget(minimum_joints, maximum_joints)
    accepted: set[str] = set()

    for joint_count in range(minimum_joints, maximum_joints + 1):
        for body_count in range(4, min(joint_count, _MAXIMUM_ENUMERATED_BODY_COUNT) + 1):
            body_ids = (_FIXED_WING_BODY_ID, _MOVING_WING_BODY_ID) + tuple(
                f"L{index}" for index in range(body_count - 2)
            )
            for joint_pairs in combinations(tuple(combinations(body_ids, 2)), joint_count):
                if not _is_connected_and_joint_complete(body_ids, joint_pairs):
                    continue
                canonical_code = canonical_planar_topology_code(body_ids, joint_pairs)
                accepted.add(canonical_code)

    ordered = sorted(
        accepted,
        key=lambda canonical_code: _canonical_code_sort_key(canonical_code),
    )
    per_joint_count: dict[int, int] = {}
    records: list[PlanarRJointTopology] = []
    for canonical_code in ordered:
        joint_count = len(json.loads(canonical_code)["joint_pairs"])
        per_joint_count[joint_count] = per_joint_count.get(joint_count, 0) + 1
        records.append(
            _topology_from_canonical_code(
                per_joint_count[joint_count], canonical_code
            )
        )
    return tuple(records)


def canonical_planar_topology_code(
    body_ids: Sequence[str], joint_pairs: Iterable[Sequence[str]]
) -> str:
    """Return an exact code under intermediate-link relabelling.

    ``G`` and ``W`` must each occur exactly once in ``body_ids``.  All remaining
    bodies are treated as unlabeled intermediate links.  This lets graph
    isomorphisms collapse only links that carry no wing role.
    """

    ordered_body_ids = tuple(body_ids)
    pairs = _normalise_pairs(ordered_body_ids, joint_pairs)
    intermediate = tuple(
        body_id
        for body_id in ordered_body_ids
        if body_id not in {_FIXED_WING_BODY_ID, _MOVING_WING_BODY_ID}
    )
    best: tuple[JointPair, ...] | None = None
    for link_order in permutations(intermediate):
        mapping = {
            _FIXED_WING_BODY_ID: _FIXED_WING_BODY_ID,
            _MOVING_WING_BODY_ID: _MOVING_WING_BODY_ID,
        }
        mapping.update({body_id: f"L{index}" for index, body_id in enumerate(link_order)})
        candidate = tuple(
            sorted(_ordered_pair(mapping[first], mapping[second]) for first, second in pairs)
        )
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return json.dumps(
        {"body_count": len(ordered_body_ids), "joint_pairs": best},
        separators=(",", ":"),
    )


def _topology_from_canonical_code(index: int, canonical_code: str) -> PlanarRJointTopology:
    payload = json.loads(canonical_code)
    body_count = int(payload["body_count"])
    body_ids = (_FIXED_WING_BODY_ID, _MOVING_WING_BODY_ID) + tuple(
        f"L{link_index}" for link_index in range(body_count - 2)
    )
    joint_pairs = tuple(tuple(pair) for pair in payload["joint_pairs"])
    joint_count = len(joint_pairs)
    return PlanarRJointTopology(
        topology_id=f"PT-{joint_count}R-{index:03d}",
        body_ids=body_ids,
        joint_pairs=joint_pairs,
        revolute_joint_count=joint_count,
        canonical_code=canonical_code,
        canonical_hash=sha256(canonical_code.encode("utf-8")).hexdigest(),
    )


def _canonical_code_sort_key(canonical_code: str) -> tuple[int, int, str]:
    payload = json.loads(canonical_code)
    return (len(payload["joint_pairs"]), int(payload["body_count"]), canonical_code)


def _validate_joint_bounds(minimum_joints: int, maximum_joints: int) -> None:
    if isinstance(minimum_joints, bool) or isinstance(maximum_joints, bool):
        raise ValueError("joint bounds must be integers, not booleans")
    if not isinstance(minimum_joints, int) or not isinstance(maximum_joints, int):
        raise ValueError("joint bounds must be integers")
    if minimum_joints > maximum_joints:
        raise ValueError("minimum_joints must not exceed maximum_joints")
    if (
        minimum_joints < _MINIMUM_SUPPORTED_REVOLUTE_JOINTS
        or maximum_joints > _MAXIMUM_SUPPORTED_REVOLUTE_JOINTS
    ):
        raise ValueError("only 4R through 10R topology enumeration is implemented")


def _validate_search_budget(minimum_joints: int, maximum_joints: int) -> None:
    candidate_count = sum(
        comb(edge_count, joint_count)
        for joint_count in range(minimum_joints, maximum_joints + 1)
        for body_count in range(4, min(joint_count, _MAXIMUM_ENUMERATED_BODY_COUNT) + 1)
        if joint_count <= (edge_count := body_count * (body_count - 1) // 2)
    )
    if candidate_count > _MAXIMUM_RAW_GRAPH_CANDIDATES:
        raise ValueError(
            "requested topology interval exceeds the fixed raw-graph search budget"
        )


def _normalise_pairs(
    body_ids: tuple[str, ...], joint_pairs: Iterable[Sequence[str]]
) -> tuple[JointPair, ...]:
    if len(set(body_ids)) != len(body_ids):
        raise ValueError("body_ids must be unique")
    if {
        _FIXED_WING_BODY_ID,
        _MOVING_WING_BODY_ID,
    } - set(body_ids):
        raise ValueError("body_ids must contain distinct G and W wing bodies")
    pairs: list[JointPair] = []
    seen: set[JointPair] = set()
    known_bodies = set(body_ids)
    for raw_pair in joint_pairs:
        if len(raw_pair) != 2:
            raise ValueError("each joint pair must name exactly two bodies")
        first, second = raw_pair
        if first not in known_bodies or second not in known_bodies or first == second:
            raise ValueError("joint pair must join two distinct known bodies")
        pair = _ordered_pair(first, second)
        if pair in seen:
            raise ValueError("joint pairs must be simple and unique")
        seen.add(pair)
        pairs.append(pair)
    if not pairs:
        raise ValueError("at least one joint pair is required")
    return tuple(pairs)


def _is_connected_and_joint_complete(
    body_ids: tuple[str, ...], joint_pairs: tuple[JointPair, ...]
) -> bool:
    adjacency = {body_id: set() for body_id in body_ids}
    for first, second in joint_pairs:
        adjacency[first].add(second)
        adjacency[second].add(first)
    seen = {_FIXED_WING_BODY_ID}
    frontier = [_FIXED_WING_BODY_ID]
    while frontier:
        body_id = frontier.pop()
        for neighbour in adjacency[body_id] - seen:
            seen.add(neighbour)
            frontier.append(neighbour)
    return len(seen) == len(body_ids) and all(
        len(neighbours) >= 2 for neighbours in adjacency.values()
    )


def _ordered_pair(first: str, second: str) -> JointPair:
    return (
        (first, second) if _body_sort_key(first) < _body_sort_key(second) else (second, first)
    )


def _body_sort_key(body_id: str) -> tuple[int, str]:
    if body_id == _FIXED_WING_BODY_ID:
        return (0, "")
    if body_id == _MOVING_WING_BODY_ID:
        return (1, "")
    return (2, body_id)
