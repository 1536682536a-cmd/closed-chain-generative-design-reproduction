"""Layer 1 exhaustive topology enumeration and graph-theoretic irreducibility screen.

Covers all simple, connected, 1-DOF planar R-joint graphs (min degree >= 2) for:
- 4R (4 bodies, 4 R-joints)
- six-bar (6-link, 7R) (6 bodies, 7 R-joints; includes all adjacent-ternary and separated-ternary six-bar (6-link, 7R) configurations)
- eight-bar (8-link, 10R) (8 bodies, 10 R-joints; exhaustive across all 5 feasible degree partitions)

Hard Layer 1 screen (D-009):
1. F = 3(n - 1) - 2j == 1, connected, min degree >= 2;
2. No direct G-W revolute joint (DIRECT_G_W_R_PAIR);
3. No rigid/overconstrained proper subgraph (PROPER_RIGID_OR_OVERCONSTRAINED_SUBGRAPH);
4. No 1-DOF proper submechanism containing both G and W (PROPER_G_W_OUTPUT_SUBMECHANISM).
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

from spatial_folding_wing.dual_route.storage import identity, read
from spatial_folding_wing.general.planar_topology import canonical_planar_topology_code

LAYER1_REJECTION_REASONS = (
    "GENERIC_COUNT_NOT_ONE",
    "DIRECT_G_W_R_PAIR",
    "PROPER_RIGID_OR_OVERCONSTRAINED_SUBGRAPH",
    "PROPER_G_W_OUTPUT_SUBMECHANISM",
)

_DEGREE_PARTITIONS: dict[tuple[int, int], tuple[tuple[int, ...], ...]] = {
    (4, 4): ((2, 2, 2, 2),),
    (6, 7): (
        (4, 2, 2, 2, 2, 2),
        (3, 3, 2, 2, 2, 2),
    ),
    (8, 10): (
        (6, 2, 2, 2, 2, 2, 2, 2),
        (5, 3, 2, 2, 2, 2, 2, 2),
        (4, 4, 2, 2, 2, 2, 2, 2),
        (4, 3, 3, 2, 2, 2, 2, 2),
        (3, 3, 3, 3, 2, 2, 2, 2),
    ),
}


def _canonical_unlabeled(n: int, edges: list[tuple[int, int]]) -> tuple[tuple[tuple[int, int], ...], int]:
    """Return canonical edge tuple and automorphism group order |Aut(G)|."""
    deg = [0] * n
    adj = [set() for _ in range(n)]
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
        adj[u].add(v)
        adj[v].add(u)
    groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for i in range(n):
        sig = (deg[i], tuple(sorted(deg[j] for j in adj[i])))
        groups.setdefault(sig, []).append(i)
    buckets = [groups[k] for k in sorted(groups, reverse=True)]
    best = None
    aut = 0
    for prod in itertools.product(*(itertools.permutations(b) for b in buckets)):
        order = [v for b in prod for v in b]
        inv = [0] * n
        for idx, v in enumerate(order):
            inv[v] = idx
        mapped = tuple(sorted((min(inv[u], inv[v]), max(inv[u], inv[v])) for u, v in edges))
        if best is None or mapped < best:
            best = mapped
            aut = 1
        elif mapped == best:
            aut += 1
    assert best is not None
    return best, aut


def _enumerate_unlabeled_by_degree_sequence(deg_seq: tuple[int, ...]) -> dict[tuple[tuple[int, int], ...], int]:
    """Exhaustively enumerate all connected simple graphs realizing ``deg_seq``."""
    n = len(deg_seq)
    results: dict[tuple[tuple[int, int], ...], int] = {}
    rem = list(deg_seq)
    adj = [set() for _ in range(n)]

    def backtrack(u: int, edges: list[tuple[int, int]]) -> None:
        if u == n:
            seen = {0}
            stack = [0]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur] - seen:
                    seen.add(nxt)
                    stack.append(nxt)
            if len(seen) == n:
                canon, aut = _canonical_unlabeled(n, edges)
                results[canon] = aut
            return
        if rem[u] == 0:
            backtrack(u + 1, edges)
            return
        cands = [v for v in range(u + 1, n) if rem[v] > 0]
        if len(cands) < rem[u]:
            return
        for comb in itertools.combinations(cands, rem[u]):
            for v in comb:
                rem[v] -= 1
                adj[u].add(v)
                adj[v].add(u)
            old_u = rem[u]
            rem[u] = 0
            backtrack(u + 1, edges + [(u, v) for v in comb])
            rem[u] = old_u
            for v in comb:
                rem[v] += 1
                adj[u].remove(v)
                adj[v].remove(u)

    backtrack(0, [])
    return results


def _has_rigid_proper_subgraph(n: int, edges: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> list[tuple[int, ...]]:
    """Return rigid/overconstrained proper vertex subsets (3 <= |S| < n, F(S) <= 0)."""
    hits: list[tuple[int, ...]] = []
    for k in range(3, n):
        for sub in itertools.combinations(range(n), k):
            s = set(sub)
            e = sum(1 for u, v in edges if u in s and v in s)
            if 3 * (k - 1) - 2 * e <= 0:
                hits.append(sub)
    return hits


def _role_body_sort_key(body: str) -> tuple[int, str]:
    if body == "G":
        return (0, "")
    if body == "W":
        return (1, "")
    return (2, body)


def _canonical_gw_code(
    n: int, edges: tuple[tuple[int, int], ...], g_idx: int, w_idx: int
) -> tuple[str, list[str], list[list[str]]]:
    """Compute exact G/W-anchored canonical_planar_topology_code without calling json repeatedly."""
    # Partition refinement seeds on G, W, and intermediate links by (deg, neighbor_G, neighbor_W, neighbor_degs)
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    others = [i for i in range(n) if i not in (g_idx, w_idx)]
    groups: dict[tuple[int, bool, bool, tuple[int, ...]], list[int]] = {}
    for i in others:
        sig = (len(adj[i]), g_idx in adj[i], w_idx in adj[i], tuple(sorted(len(adj[j]) for j in adj[i])))
        groups.setdefault(sig, []).append(i)
    buckets = [groups[k] for k in sorted(groups)]
    # Check all permutations within refinement buckets if <= 720, else full others!
    # Wait: bucket refinement preserves isomorphism ONLY when comparing canonical code across ALL permutations
    # of `others` if two distinct signatures could be swapped by L-relabelling. Since all L_i are unlabeled,
    # L0..L{n-3} are assigned in lexicographic order of edge list, so full permutations over `others` (<=720 for n=8)
    # guarantees byte-for-byte equivalence with `general.planar_topology.canonical_planar_topology_code`!
    best: tuple[tuple[str, str], ...] | None = None
    for perm in itertools.permutations(others):
        mapping = {g_idx: "G", w_idx: "W"}
        for k, node in enumerate(perm):
            mapping[node] = f"L{k}"
        mapped = tuple(
            sorted(
                (mapping[u], mapping[v])
                if _role_body_sort_key(mapping[u]) < _role_body_sort_key(mapping[v])
                else (mapping[v], mapping[u])
                for u, v in edges
            )
        )
        if best is None or mapped < best:
            best = mapped
    assert best is not None
    bodies = ["G", "W"] + [f"L{k}" for k in range(n - 2)]
    pairs = [[a, b] for a, b in best]
    canonical_code = json.dumps({"body_count": n, "joint_pairs": pairs}, separators=(",", ":"))
    return canonical_code, bodies, pairs


def layer1_screen_graph(body_ids: list[str] | tuple[str, ...], joint_pairs: list[list[str]] | list[tuple[str, str]]) -> dict[str, Any]:
    """Evaluate a role-labeled graph against all Layer 1 irreducibility rules."""
    bodies = list(body_ids)
    n = len(bodies)
    pairs = [tuple(p) for p in joint_pairs]
    idx = {b: i for i, b in enumerate(bodies)}
    adj = {b: set() for b in bodies}
    for a, b in pairs:
        if a not in idx or b not in idx or a == b:
            return {"passed": False, "reason": "GENERIC_COUNT_NOT_ONE", "witness": "INVALID_VERTEX_OR_SELF_LOOP"}
        adj[a].add(b)
        adj[b].add(a)
    if "G" not in idx or "W" not in idx or len({frozenset(p) for p in pairs}) != len(pairs):
        return {"passed": False, "reason": "GENERIC_COUNT_NOT_ONE", "witness": "DUPLICATE_EDGE_OR_MISSING_GW"}
    seen = {"G"}
    stack = ["G"]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur] - seen:
            seen.add(nxt)
            stack.append(nxt)
    if len(seen) != n or any(len(adj[b]) < 2 for b in bodies) or 3 * (n - 1) - 2 * len(pairs) != 1:
        return {"passed": False, "reason": "GENERIC_COUNT_NOT_ONE", "witness": f"F={3*(n-1)-2*len(pairs)}"}

    if any(set(p) == {"G", "W"} for p in pairs):
        return {"passed": False, "reason": "DIRECT_G_W_R_PAIR", "witness": ["G", "W"]}

    for k in range(3, n):
        for sub in itertools.combinations(bodies, k):
            s = set(sub)
            sub_edges = [list(p) for p in pairs if p[0] in s and p[1] in s]
            if 3 * (k - 1) - 2 * len(sub_edges) <= 0:
                return {
                    "passed": False,
                    "reason": "PROPER_RIGID_OR_OVERCONSTRAINED_SUBGRAPH",
                    "witness": {"bodies": list(sub), "edge_count": len(sub_edges)},
                }

    for k in range(4, n):
        for sub in itertools.combinations(bodies, k):
            s = set(sub)
            if not ({"G", "W"} <= s):
                continue
            sub_edges = [list(p) for p in pairs if p[0] in s and p[1] in s]
            if 3 * (k - 1) - 2 * len(sub_edges) == 1:
                return {
                    "passed": False,
                    "reason": "PROPER_G_W_OUTPUT_SUBMECHANISM",
                    "witness": {"bodies": list(sub), "edge_count": len(sub_edges)},
                }

    return {"passed": True, "reason": "PASSED_LAYER1_IRREDUCIBLE", "witness": None}


def _classify_6r_chain(edges: tuple[tuple[int, int], ...]) -> str:
    adj = [set() for _ in range(6)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    ternary = [i for i in range(6) if len(adj[i]) == 3]
    if len(ternary) != 2:
        return "6R_DEGENERATE"
    return "SIXBAR_7R_CONFIG_A" if ternary[1] in adj[ternary[0]] else "SIXBAR_7R_CONFIG_B"


def _find_c4_loops(bodies: list[str], pairs: list[list[str]]) -> list[list[str]]:
    """Find all simple 4-body closed loops (C4) in canonical sorted order."""
    edge_set = {frozenset(p) for p in pairs}
    loops: list[list[str]] = []
    for quad in itertools.combinations(sorted(bodies), 4):
        b0, b1, b2, b3 = quad
        # Check the 3 distinct cyclic orders of 4 vertices: (0,1,2,3), (0,1,3,2), (0,2,1,3)
        for cyc in ((b0, b1, b2, b3), (b0, b1, b3, b2), (b0, b2, b1, b3)):
            if all(frozenset((cyc[k], cyc[(k + 1) % 4])) in edge_set for k in range(4)):
                loops.append(list(cyc))
    return loops


def _decompose_assur_groups_for_driver(
    bodies: list[str], pairs: list[list[str]], driven_body: str
) -> list[dict[str, Any]]:
    """Peel minimal zero-DOF Assur groups sequentially starting from known bodies {G, driven_body}."""
    known = {"G", driven_body}
    remaining = set(bodies) - known
    groups: list[dict[str, Any]] = []
    while remaining:
        found = None
        for k in (2, 4, 6):
            if k > len(remaining):
                continue
            for sub in itertools.combinations(sorted(remaining), k):
                s = set(sub)
                # Count joints internal to s OR connecting s to known bodies
                inc = [p for p in pairs if (p[0] in s and p[1] in (s | known)) or (p[1] in s and p[0] in (s | known))]
                if 3 * k - 2 * len(inc) == 0:
                    # Verify connectivity inside s or directly anchored (valid minimal Assur group)
                    # Note: for k=4, exclude reducible union of two k=2 dyads
                    has_proper_zero = False
                    if k >= 4:
                        for sub_k in range(2, k, 2):
                            for ss in itertools.combinations(sub, sub_k):
                                ss_set = set(ss)
                                inc_ss = [p for p in inc if p[0] in ss_set or p[1] in ss_set]
                                if 3 * sub_k - 2 * len(inc_ss) == 0:
                                    has_proper_zero = True
                                    break
                            if has_proper_zero:
                                break
                    if not has_proper_zero:
                        found = (sub, inc)
                        break
            if found is not None:
                break
        if found is None:
            groups.append({"class": f"ASSUR_COUPLED_{len(remaining)}LINK", "bodies": sorted(remaining), "joints_involved": []})
            break
        sub, inc = found
        cls = "ASSUR_II_RRR_DYAD" if len(sub) == 2 else f"ASSUR_III_OR_IV_{len(sub)}LINK"
        groups.append(
            {
                "class": cls,
                "bodies": list(sub),
                "contains_W": "W" in sub,
                "internal_and_anchor_pairs": [list(p) for p in inc],
            }
        )
        known.update(sub)
        remaining -= set(sub)
    return groups


def annotate_topology_assur_and_loops(bodies: list[str], pairs: list[list[str]]) -> dict[str, Any]:
    """Annotate Assur group decomposition, C4 loops, and virtual-constraint susceptibility (D-015)."""
    c4_loops = _find_c4_loops(bodies, pairs)
    g_neighbors = sorted(next(b for b in p if b != "G") for p in pairs if "G" in p)
    assur_by_driver = {
        f"G-{drv}": _decompose_assur_groups_for_driver(bodies, pairs, drv) for drv in g_neighbors
    }

    n = len(bodies)
    deg_w = sum(1 for p in pairs if "W" in p)
    has_g_4bar = False
    has_g_6bar_output_dyad = False
    floating_4r_loops = [lp for lp in c4_loops if "G" not in lp and "W" not in lp]

    for k in (4, 6):
        if k >= n:
            continue
        for sub in itertools.combinations(bodies, k):
            s = set(sub)
            if "G" not in s or "W" in s:
                continue
            e = sum(1 for a, b in pairs if a in s and b in s)
            if 3 * (k - 1) - 2 * e == 1:
                if k == 4:
                    has_g_4bar = True
                elif deg_w == 2:
                    has_g_6bar_output_dyad = True

    embedded_4bar_to_w_dyad = bool(n == 6 and has_g_4bar and deg_w == 2)
    risk_tags: list[str] = []
    if c4_loops:
        risk_tags.append("CONTAINS_C4_LOOP")
    if embedded_4bar_to_w_dyad:
        risk_tags.append("EMBEDDED_4BAR_WITH_W_OUTPUT_DYAD")
    if has_g_4bar and n == 8:
        risk_tags.append("EMBEDDED_4BAR_IN_8BAR")
    if has_g_6bar_output_dyad:
        risk_tags.append("EMBEDDED_6BAR_WITH_W_OUTPUT_DYAD")
    if floating_4r_loops:
        risk_tags.append("FLOATING_C4_SUBCHAIN")

    return {
        "c4_quadrilateral_loops": c4_loops,
        "c4_loop_count": len(c4_loops),
        "floating_c4_count": len(floating_4r_loops),
        "has_g_4bar_subchain": has_g_4bar,
        "has_g_6bar_output_dyad": has_g_6bar_output_dyad,
        "embedded_4bar_with_w_output_dyad": embedded_4bar_to_w_dyad,
        "assur_decomposition_by_driver": assur_by_driver,
        "virtual_constraint_risk_tags": risk_tags,
    }


def _analyze_8r_substructure(bodies: list[str], pairs: list[list[str]]) -> dict[str, Any]:
    """Annotate whether an eight-bar (8-link, 10R) role embeds a 1-DOF 6-bar/4-bar submechanism containing G (without W)."""
    info = annotate_topology_assur_and_loops(bodies, pairs)
    return {
        "has_g_4bar_submechanism": info["has_g_4bar_subchain"],
        "has_g_6bar_output_dyad": info["has_g_6bar_output_dyad"],
        "coupling_mode": "OUTPUT_DYAD_OVER_6BAR" if info["has_g_6bar_output_dyad"] else "COUPLED_8BAR_STAGE",
    }


def enumerate_layer1_atlas() -> dict[str, Any]:
    """Run exhaustive 4R / six-bar (6-link, 7R) / eight-bar (8-link, 10R) enumeration and Layer 1 Occam irreducibility funnel."""
    funnel_rows: list[dict[str, Any]] = []
    accepted_roles: list[dict[str, Any]] = []
    all_role_summaries: list[dict[str, Any]] = []
    chain_catalog: dict[str, Any] = {}

    for n, m in ((4, 4), (6, 7), (8, 10)):
        unlabeled: dict[tuple[tuple[int, int], ...], int] = {}
        for ds in _DEGREE_PARTITIONS[(n, m)]:
            unlabeled.update(_enumerate_unlabeled_by_degree_sequence(ds))

        raw_combinatorial_edge_sets = math.comb(n * (n - 1) // 2, m)
        raw_connected_deg2_labeled = sum(math.factorial(n) // aut for aut in unlabeled.values())

        # Classify unlabeled chains
        sorted_chains = sorted(
            unlabeled.keys(),
            key=lambda e: (tuple(sorted([sum(1 for u, v in e if i in (u, v)) for i in range(n)], reverse=True)), e),
        )
        irreducible_chain_ids: dict[tuple[tuple[int, int], ...], str] = {}
        irred_idx = 0
        for edges in sorted_chains:
            rigid_subs = _has_rigid_proper_subgraph(n, edges)
            deg_sig = sorted([sum(1 for u, v in edges if i in (u, v)) for i in range(n)], reverse=True)
            chain_hash = sha256(json.dumps(edges).encode("utf-8")).hexdigest()[:12]
            if not rigid_subs:
                irred_idx += 1
                if n == 4:
                    cname = "FOURBAR_4R"
                elif n == 6:
                    cname = _classify_6r_chain(edges)
                else:
                    cname = f"8R_CHAIN_{irred_idx:02d}"
                irreducible_chain_ids[edges] = cname
                chain_catalog[cname] = {
                    "chain_name": cname,
                    "body_count": n,
                    "joint_count": m,
                    "degree_sequence": deg_sig,
                    "chain_hash": chain_hash,
                    "edges": [list(e) for e in edges],
                    "automorphism_order": unlabeled[edges],
                }

        seen_roles: dict[str, dict[str, Any]] = {}
        subfamily_counts: dict[str, Counter] = {}
        for edges in sorted_chains:
            is_irred_chain = edges in irreducible_chain_ids
            cname = irreducible_chain_ids.get(edges, f"{n}R_RIGID_SUBGRAPH_CHAIN")
            for g_idx in range(n):
                for w_idx in range(n):
                    if g_idx == w_idx:
                        continue
                    canonical_code, bodies, pairs = _canonical_gw_code(n, edges, g_idx, w_idx)
                    role_graph_id = identity({"canonical_code": canonical_code})
                    if role_graph_id in seen_roles:
                        continue
                    screen = layer1_screen_graph(bodies, pairs)
                    grounded_joints = [f"J{i+1}" for i, p in enumerate(pairs) if "G" in p]
                    deg_g = len(grounded_joints)
                    deg_w = sum(1 for p in pairs if "W" in p)
                    family_tag = cname if is_irred_chain else f"{n}R_CONTAINS_RIGID_SUBGRAPH"
                    subfamily_counts.setdefault(family_tag, Counter())[screen["reason"]] += 1
                    record = {
                        "role_graph_id": role_graph_id,
                        "canonical_hash": sha256(canonical_code.encode("utf-8")).hexdigest(),
                        "canonical_code": canonical_code,
                        "body_count": n,
                        "joint_count": m,
                        "chain_name": cname,
                        "family_tag": family_tag,
                        "is_irreducible_chain": is_irred_chain,
                        "deg_G": deg_g,
                        "deg_W": deg_w,
                        "grounded_joints": grounded_joints,
                        "graph": {"body_ids": bodies, "joint_pairs": pairs},
                        "layer1_screen": screen,
                    }
                    if screen["passed"]:
                        record["assur_and_loop_annotation"] = annotate_topology_assur_and_loops(bodies, pairs)
                    if screen["passed"] and n == 8:
                        record["eightbar_substructure"] = _analyze_8r_substructure(bodies, pairs)
                    seen_roles[role_graph_id] = record
                    all_role_summaries.append(
                        {
                            "role_graph_id": role_graph_id,
                            "body_count": n,
                            "joint_count": m,
                            "chain_name": cname,
                            "reason": screen["reason"],
                            "passed": screen["passed"],
                        }
                    )
                    if screen["passed"]:
                        accepted_roles.append(record)

        reason_counts = Counter(r["layer1_screen"]["reason"] for r in seen_roles.values())
        funnel_rows.append(
            {
                "tier": f"{n}B_{m}R",
                "body_count": n,
                "joint_count": m,
                "raw_combinatorial_edge_sets": raw_combinatorial_edge_sets,
                "raw_connected_min_deg2_labeled_graphs": raw_connected_deg2_labeled,
                "unlabeled_chains_total": len(unlabeled),
                "unlabeled_irreducible_chains": len(irreducible_chain_ids),
                "unique_gw_role_graphs": len(seen_roles),
                "rejected_direct_gw": reason_counts["DIRECT_G_W_R_PAIR"],
                "rejected_rigid_or_overconstrained_subgraph": reason_counts["PROPER_RIGID_OR_OVERCONSTRAINED_SUBGRAPH"],
                "rejected_proper_gw_output_submechanism": reason_counts["PROPER_G_W_OUTPUT_SUBMECHANISM"],
                "passed_layer1_irreducible": reason_counts["PASSED_LAYER1_IRREDUCIBLE"],
                "subfamily_breakdown": {k: dict(v) for k, v in sorted(subfamily_counts.items())},
            }
        )

    # Verify exact match with general.planar_topology.canonical_planar_topology_code for a sample / all 4R+six-bar (6-link, 7R)
    for rec in accepted_roles:
        if rec["body_count"] <= 6:
            ref_code = canonical_planar_topology_code(rec["graph"]["body_ids"], rec["graph"]["joint_pairs"])
            assert ref_code == rec["canonical_code"], f"Canonical mismatch for {rec['role_graph_id']}"

    return {
        "schema": "FOLDING_WING_LAYER1_TOPOLOGY_FUNNEL_KERNEL",
        "funnel": funnel_rows,
        "irreducible_chains": chain_catalog,
        "accepted_count": len(accepted_roles),
        "accepted_roles": accepted_roles,
        "all_role_count": len(all_role_summaries),
    }


def verify_layer1_against_history(root: Path) -> dict[str, Any]:
    """Cross-check Layer 1 filter against frozen v57/v59/v60/legacy historical role records (read-only)."""
    v59_path = root / "results/folding_wing_effective_roles_v59/effective_role_index_r1.json"
    v60_path = root / "results/folding_wing_functional_synthesis_v60/structural_review.json"
    v57_path = root / "results/folding_wing_ten_roles_v57/verified_role_index.json"

    report: dict[str, Any] = {}
    if v59_path.exists():
        rows = read(v59_path)
        report["v59_effective_roles"] = [
            {
                "role_graph_id": r["role_graph_id"],
                "bodies": len(r["graph"]["body_ids"]),
                "layer1": layer1_screen_graph(r["graph"]["body_ids"], r["graph"]["joint_pairs"]),
            }
            for r in rows
        ]
    if v60_path.exists():
        rows = read(v60_path)
        report["v60_structural_review"] = [
            {
                "role_graph_id": r["role_graph_id"],
                "v60_screen": r["structural_screen"],
                "layer1": layer1_screen_graph(r["graph"]["body_ids"], r["graph"]["joint_pairs"]),
            }
            for r in rows
        ]
    if v57_path.exists():
        rows = read(v57_path)
        v57_checks = []
        for r in rows:
            g = r["graph"]
            scr = layer1_screen_graph(g["body_ids"], g["joint_pairs"])
            extra = _analyze_8r_substructure(g["body_ids"], g["joint_pairs"]) if len(g["body_ids"]) == 8 and scr["passed"] else None
            v57_checks.append(
                {
                    "role_graph_id": r["role_graph_id"],
                    "bodies": len(g["body_ids"]),
                    "layer1": scr,
                    "eightbar_substructure": extra,
                }
            )
        report["v57_ten_roles"] = v57_checks
    return report
