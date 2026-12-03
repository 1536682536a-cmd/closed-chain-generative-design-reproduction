"""Geometric compactness and exact 3D minimum Z-layer assignment metrics.

Strictly read-only toward the frozen internal-protocol physics engine. Implements:
  1. compute_geometric_compactness(geom, frames):
       - link_length_ratio (R_L = L_max / L_min across movable segments)
       - min_joint_spacing_mm
       - swept_convex_area_cm2 & swept_area_ratio (normalized by cavity area)
       - max_external_x_mm (protrusion past cut line x = 0)
  2. compute_exact_3d_layer_assignment(geom, frames):
       - Link-link dynamic crossing conflict graph E_cross
       - Pin-through-link sweep conflicts
       - Exact backtracking chromatic number (N_cross) and minimum 3D layer count (N_layer)
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

from spatial_folding_wing.task_topology.shared_geometry import placed_geometry


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-18:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _segments_intersect_away_from_shared(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    shared_pts: list[np.ndarray],
    tol_mm: float = 1e-3,
) -> bool:
    """Return True if closed segments [a,b] and [c,d] intersect outside shared revolute joints."""
    # Quick AABB reject
    if max(a[0], b[0]) + tol_mm < min(c[0], d[0]) or max(c[0], d[0]) + tol_mm < min(a[0], b[0]):
        return False
    if max(a[1], b[1]) + tol_mm < min(c[1], d[1]) or max(c[1], d[1]) + tol_mm < min(a[1], b[1]):
        return False

    u = b - a
    v = d - c
    w = a - c
    denom = float(u[0] * v[1] - u[1] * v[0])
    scale = max(1.0, float(np.linalg.norm(u) * np.linalg.norm(v)))

    if abs(denom) > 1e-9 * scale:
        s = float((v[0] * w[1] - v[1] * w[0]) / denom)
        t = float((u[0] * w[1] - u[1] * w[0]) / denom)
        if -1e-6 <= s <= 1.0 + 1e-6 and -1e-6 <= t <= 1.0 + 1e-6:
            s_c = max(0.0, min(1.0, s))
            pt = a + s_c * u
            for sp in shared_pts:
                if float(np.linalg.norm(pt - sp)) <= tol_mm:
                    return False
            return True
        return False

    # Collinear / near-parallel case: project onto unit axis of u
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    if lu <= 1e-9 or lv <= 1e-9:
        return False
    e = u / lu
    # Perpendicular distance from C to line AB
    perp = abs(float(e[0] * (c[1] - a[1]) - e[1] * (c[0] - a[0])))
    if perp > tol_mm:
        return False
    p_c = float(np.dot(c - a, e))
    p_d = float(np.dot(d - a, e))
    lo = max(0.0, min(p_c, p_d))
    hi = min(lu, max(p_c, p_d))
    if hi - lo > tol_mm:
        return True
    return False


def _movable_segment_defs(geom: Any) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Collect local-frame segment definitions per movable body."""
    by_body: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for s in geom.shapes:
        if s["shape"] == "RAY":
            continue
        owner = str(s["owner"])
        if owner in ("G", "W"):
            continue
        p0, p1 = np.asarray(s["points"][0], dtype=float), np.asarray(s["points"][1], dtype=float)
        by_body.setdefault(owner, []).append((p0, p1))
    return by_body


def compute_geometric_compactness(geom: Any, frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute link-length ratio, joint spacing, swept convex-hull area, and external protrusion."""
    seg_lengths: list[float] = []
    placed0 = placed_geometry(geom, frames[0]["poses"], include_plates=False)
    for s in placed0:
        if s["shape"] == "RAY":
            continue
        if str(s["owner"]) in ("G", "W"):
            continue
        p0 = np.asarray(s["points"][0], dtype=float)
        p1 = np.asarray(s["points"][1], dtype=float)
        seg_lengths.append(float(np.linalg.norm(p1 - p0)))

    if not seg_lengths:
        raise ValueError("NO_MOVABLE_SEGMENTS_FOUND")

    l_min = float(min(seg_lengths))
    l_max = float(max(seg_lengths))
    r_l = float(l_max / max(1e-6, l_min))

    pts0 = np.asarray(list(geom.built["initial_joints"].values()), dtype=float)
    min_jdist = float("inf")
    for i in range(len(pts0)):
        for j in range(i + 1, len(pts0)):
            d = float(np.linalg.norm(pts0[i] - pts0[j]))
            if d < min_jdist:
                min_jdist = d

    mov_defs = _movable_segment_defs(geom)
    swept_pts: list[np.ndarray] = []
    for fr in frames:
        poses = fr["poses"]
        for body, segs in mov_defs.items():
            R, T = np.asarray(poses[body][0], dtype=float), np.asarray(poses[body][1], dtype=float)
            for p0, p1 in segs:
                swept_pts.append(R @ p0 + T)
                swept_pts.append(R @ p1 + T)

    arr = np.asarray(swept_pts, dtype=float)
    max_ext_x = float(arr[:, 0].max())
    try:
        hull = ConvexHull(arr)
        area_cm2 = float(hull.volume / 100.0)
    except Exception:
        # Degenerate collinear fallback
        area_cm2 = 0.0

    aircraft = geom.task["aircraft"]
    cavity_area_cm2 = float(aircraft["H"]) * float(aircraft["LG"] + aircraft["LW"]) / 100.0
    area_ratio = float(area_cm2 / max(1e-9, cavity_area_cm2))

    link_to_pin_ratio = float(l_max / max(1e-6, min_jdist))
    swept_to_pin_area_ratio = float((area_cm2 * 100.0) / max(1e-6, min_jdist * min_jdist))

    return {
        "link_length_min_mm": round(l_min, 3),
        "link_length_max_mm": round(l_max, 3),
        "link_length_ratio": round(r_l, 4),
        "min_joint_spacing_mm": round(float(min_jdist), 3),
        "link_to_pin_ratio": round(link_to_pin_ratio, 4),
        "swept_convex_area_cm2": round(area_cm2, 3),
        "swept_to_pin_area_ratio": round(swept_to_pin_area_ratio, 4),
        "cavity_area_cm2": round(cavity_area_cm2, 3),
        "swept_area_ratio": round(area_ratio, 4),
        "max_external_x_mm": round(max_ext_x, 3),
    }


def _exact_chromatic_number(nodes: list[str], conflict_edges: set[tuple[str, str]]) -> int:
    if not nodes:
        return 0
    if not conflict_edges:
        return 1
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in conflict_edges:
        adj[u].add(v)
        adj[v].add(u)
    order = sorted(nodes, key=lambda n: (-len(adj[n]), n))

    def _can_color(k: int) -> bool:
        color: dict[str, int] = {}

        def _bt(idx: int, max_used: int) -> bool:
            if idx == len(order):
                return True
            u = order[idx]
            used_nb = {color[v] for v in adj[u] if v in color}
            limit = min(k, max_used + 1)
            for c in range(1, limit + 1):
                if c not in used_nb:
                    color[u] = c
                    if _bt(idx + 1, max(max_used, c)):
                        return True
                    del color[u]
            return False

        return _bt(0, 0)

    for k in range(1, len(nodes) + 1):
        if _can_color(k):
            return k
    return len(nodes)


def compute_exact_3d_layer_assignment(geom: Any, frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact minimum 3D parallel-plane layers following Pandey, Sen & Chowdhury (MMT 2004).

    G and W sit coplanar at mounting plane z = 0; movable links take positive integer layers 1..K.
    Constraints checked over the full trajectory:
      1. Link-link crossing edges (u, v) in E_cross: z(u) != z(v)
      2. Pin-through-link sweep (c, a, b, jid): link c passes across pin jid joining (a, b),
         so z(c) cannot be z(a), z(b), or strictly between min(z(a), z(b)) and max(z(a), z(b)).
    """
    mov_bodies = [str(b) for b in geom.adapter.bodies if str(b) not in ("G", "W")]
    mov_defs = _movable_segment_defs(geom)

    # Joint map: (jid, body_a, body_b, owner_for_pose, local_xy)
    joint_defs: list[tuple[str, str, str, str, np.ndarray]] = []
    shared_joints: dict[tuple[str, str], list[tuple[str, np.ndarray]]] = {}
    init_j = geom.built["initial_joints"]
    for pair in geom.adapter.pairs:
        a, b = str(pair[0]), str(pair[1])
        jid = next(iter(set(geom.adapter.owner_joints[a]) & set(geom.adapter.owner_joints[b])))
        owner = "G" if "G" in (a, b) else ("W" if "W" in (a, b) else a)
        pt0 = np.asarray(init_j[jid], dtype=float)
        joint_defs.append((jid, a, b, owner, pt0))
        key = (min(a, b), max(a, b))
        shared_joints.setdefault(key, []).append((owner, pt0))

    crossing_edges: set[tuple[str, str]] = set()
    pin_conflicts: set[tuple[str, str, str, str]] = set()

    for fr in frames:
        poses = fr["poses"]
        world_segs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for body in mov_bodies:
            R, T = np.asarray(poses[body][0], dtype=float), np.asarray(poses[body][1], dtype=float)
            world_segs[body] = [(R @ p0 + T, R @ p1 + T) for p0, p1 in mov_defs.get(body, ())]

        # 1. Link-link crossings (excluding shared revolute joints)
        for i in range(len(mov_bodies)):
            u = mov_bodies[i]
            for j in range(i + 1, len(mov_bodies)):
                v = mov_bodies[j]
                key = (min(u, v), max(u, v))
                if key in crossing_edges:
                    continue
                sh_pts = [
                    np.asarray(poses[ow][0], dtype=float) @ pt0 + np.asarray(poses[ow][1], dtype=float)
                    for ow, pt0 in shared_joints.get(key, ())
                ]
                hit = False
                for a0, b0 in world_segs[u]:
                    for c0, d0 in world_segs[v]:
                        if _segments_intersect_away_from_shared(a0, b0, c0, d0, sh_pts):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    crossing_edges.add(key)

        # 2. Pin-through-link sweep conflicts
        for jid, a, b, owner, pt0 in joint_defs:
            R_o, T_o = np.asarray(poses[owner][0], dtype=float), np.asarray(poses[owner][1], dtype=float)
            jp = R_o @ pt0 + T_o
            for c in mov_bodies:
                if c == a or c == b:
                    continue
                rec_key = (c, a, b, jid)
                if rec_key in pin_conflicts:
                    continue
                for s0, s1 in world_segs[c]:
                    if _point_to_segment_dist(jp, s0, s1) <= 1e-3:
                        pin_conflicts.add(rec_key)
                        break

    n_cross = _exact_chromatic_number(mov_bodies, crossing_edges)

    # Exact backtracking for full N_layer with G=0, W=0 and movable bodies in 1..K
    order = sorted(
        mov_bodies,
        key=lambda b: (
            -sum(1 for u, v in crossing_edges if b in (u, v)),
            -sum(1 for c, a, b2, _ in pin_conflicts if b in (c, a, b2)),
            b,
        ),
    )

    def _valid_partial(z: dict[str, int]) -> bool:
        for u, v in crossing_edges:
            if u in z and v in z and z[u] == z[v]:
                return False
        for c, a, b, _ in pin_conflicts:
            if c not in z:
                continue
            za = 0 if a in ("G", "W") else z.get(a)
            zb = 0 if b in ("G", "W") else z.get(b)
            if za is None or zb is None:
                continue
            zc = z[c]
            lo, hi = min(za, zb), max(za, zb)
            if lo <= zc <= hi:
                return False
        return True

    best_k = len(mov_bodies)
    best_assign: dict[str, int] = {b: i + 1 for i, b in enumerate(mov_bodies)}

    for k in range(max(1, n_cross), len(mov_bodies) + 1):
        z_cur: dict[str, int] = {}

        def _bt_layer(idx: int) -> bool:
            if idx == len(order):
                return True
            body = order[idx]
            for layer in range(1, k + 1):
                z_cur[body] = layer
                if _valid_partial(z_cur) and _bt_layer(idx + 1):
                    return True
                del z_cur[body]
            return False

        if _bt_layer(0):
            best_k = k
            best_assign = {b: z_cur[b] for b in mov_bodies}
            break

    return {
        "min_link_crossing_layers": int(n_cross),
        "min_3d_layers": int(best_k),
        "layer_assignment": {"G": 0, "W": 0, **best_assign},
        "crossing_pairs": [list(e) for e in sorted(crossing_edges)],
        "pin_conflict_count": len(pin_conflicts),
        "pin_conflicts": [[c, a, b, jid] for c, a, b, jid in sorted(pin_conflicts)],
    }
