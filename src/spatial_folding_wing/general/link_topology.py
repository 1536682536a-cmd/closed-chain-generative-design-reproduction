"""Bounded 4–10-link cycle/chord families, excluding G/W from the count.

These are structural seeds, not an exhaustive topology census or motion proof.
Canonical identities use colored partition refinement, independently versioned
from the historical factorial 4R–10R lexicographic graph identifiers.
"""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from random import Random

from .topology import _screen_graph, semantic_anchor_role_requirements
from .variable_angle import link_count


def canonical_link_graph(body_ids, joint_pairs):
    bodies = tuple(body_ids)
    link_count(bodies)
    pairs = tuple(tuple(p) for p in joint_pairs)
    edges = {frozenset(p) for p in pairs}
    if len(edges) != len(pairs) or any(
        len(p) != 2 or p[0] == p[1] or not set(p) <= set(bodies) for p in pairs
    ):
        raise ValueError("simple graph over declared bodies required")
    neighbors = {b: {c for edge in edges if b in edge for c in edge if c != b} for b in bodies}

    def refine(partition):
        while True:
            updated = []
            for cell in partition:
                groups = {}
                for b in cell:
                    signature = tuple(len(neighbors[b] & set(other)) for other in partition)
                    groups.setdefault(signature, []).append(b)
                updated.extend(tuple(sorted(group)) for _, group in sorted(groups.items()))
            updated = tuple(updated)
            if updated == partition:
                return updated
            partition = updated

    def visit(partition):
        partition = refine(partition)
        unresolved = next((i for i, c in enumerate(partition) if len(c) > 1), None)
        if unresolved is None:
            ordering = tuple(c[0] for c in partition)
            return tuple(int(frozenset((a, b)) in edges) for a, b in combinations(ordering, 2))
        cell = partition[unresolved]
        return min(
            visit(
                partition[:unresolved]
                + ((b,), tuple(c for c in cell if c != b))
                + partition[unresolved + 1 :]
            )
            for b in cell
        )

    code = visit((("G",), ("W",), tuple(sorted(set(bodies) - {"G", "W"}))))
    return json.dumps(
        {"algorithm": "GW_COLORED_IR_V1", "body_count": len(bodies), "adjacency": code},
        separators=(",", ":"),
    )


def screen_link_count_topologies(
    *, minimum_links=4, maximum_links=10, maximum_drives=3, maximum_topologies=70
):
    if (
        any(
            type(v) is not int
            for v in (minimum_links, maximum_links, maximum_drives, maximum_topologies)
        )
        or not 4 <= minimum_links <= maximum_links <= 10
        or not 1 <= maximum_drives <= 10
        or not 1 <= maximum_topologies <= 100
    ):
        raise ValueError("bounded integer link/drive/topology counts required")
    buckets = {}
    for count in range(minimum_links, maximum_links + 1):
        bodies = ("G", "W") + tuple(f"L{i}" for i in range(count))
        cycle = ("G", *bodies[2 : 2 + count // 2], "W", *bodies[2 + count // 2 :])
        base = tuple((cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle)))
        chords = tuple(
            p
            for p in combinations(bodies, 2)
            if frozenset(p) not in {frozenset(e) for e in base} and set(p) != {"G", "W"}
        )
        rng, seen, records = Random(830100 + count), set(), []
        mobilities = tuple(
            m for m in range(1, min(maximum_drives, count - 1) + 1) if (count - 1 - m) % 2 == 0
        )
        for trial in range(32):
            if not mobilities:
                break
            nominal_mobility = mobilities[trial % len(mobilities)]
            extra = (count - 1 - nominal_mobility) // 2
            pairs = base + tuple(sorted(rng.sample(chords, extra)))
            code = canonical_link_graph(bodies, pairs)
            if code in seen:
                continue
            seen.add(code)
            digest = sha256(code.encode()).hexdigest()
            graph = {
                "topology_id": f"LC-{count}L-{len(pairs)}R-{digest[:10]}",
                "body_ids": bodies,
                "joints": tuple(
                    {"joint_id": f"J{i + 1:02d}", "body_i": a, "body_j": b}
                    for i, (a, b) in enumerate(pairs)
                ),
                "canonical_hash": digest,
            }
            screen = _screen_graph(
                graph,
                maximum_drives,
                frozenset(("FIXED_WING", "MOVING_WING", "FLOATING")),
                allow_direct_ground_moving_joint=False,
                semantic_anchor_role_requirements=semantic_anchor_role_requirements(None),
            )
            records.append(
                replace(
                    screen,
                    reason_codes=screen.reason_codes
                    + (
                        "LINK_COUNT_EXCLUDES_G_AND_W",
                        "LINK_GRAPH_ENUMERATION_NOT_EXHAUSTIVE",
                        "CANONICAL_ID_GW_COLORED_IR_V1",
                    ),
                )
            )
        buckets[count] = sorted(
            records,
            key=lambda r: (
                r.state != "RETAINED_FOR_DIMENSIONAL_SYNTHESIS",
                r.mobility,
                r.canonical_hash,
            ),
        )
    # Round-robin preserves coverage across link counts within a bounded payload.
    result = []
    while any(buckets.values()) and len(result) < maximum_topologies:
        for rows in buckets.values():
            if rows and len(result) < maximum_topologies:
                result.append(rows.pop(0))
    return result
