"""Extended geometric compactness and Maximum Accommodatable Lug Diameter metrics.

Strictly read-only toward the frozen internal-protocol physics engine and Stage II v2 files.
Adds `compute_geometric_compactness_extended(geom, frames)` with zero-threshold
Maximum Accommodatable Lug Diameter:
    D_lug,max = min(d_min,J, 2 * max(0, d_bnd,min))
where d_bnd,min is the exact minimum perpendicular distance from initial revolute
joints to the physical upper/lower skins, cavity side walls (-LG, LW), and
(for G/W mount joints) the cut line x + s*(y - 150) = x0.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


from .embodiment_base import (  # noqa: E402
    compute_exact_3d_layer_assignment,
    compute_geometric_compactness,
)

__all__ = [
    "compute_exact_3d_layer_assignment",
    "compute_geometric_compactness",
    "compute_geometric_compactness_extended",
]


def compute_geometric_compactness_extended(geom: Any, frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute v2 compactness metrics plus boundary clearances and D_lug,max scale-invariant ratios."""
    base = compute_geometric_compactness(geom, frames)

    aircraft = geom.task["aircraft"]
    lg = float(aircraft["LG"])
    lw = float(aircraft["LW"])
    lo, hi = map(float, geom.built["normal_levels"])
    normal = np.asarray(geom.built["normal"], dtype=float)
    mid_ref = np.array([0.0, 150.0], dtype=float)

    init_joints: dict[str, Any] = geom.built["initial_joints"]
    d_skin_min = float("inf")
    d_wall_min = float("inf")
    for pt in init_joints.values():
        p = np.asarray(pt, dtype=float)
        level = float((p - mid_ref) @ normal)
        d_skin_min = min(d_skin_min, level - lo, hi - level)
        d_wall_min = min(d_wall_min, float(p[0]) - (-lg), lw - float(p[0]))

    s = float(geom.spec["cut"]["s"])
    x0 = float(geom.spec["cut"]["x0_mm"])
    hypot_s = math.hypot(1.0, s)

    mount_jids: set[str] = set()
    for pair in geom.adapter.pairs:
        a, b = str(pair[0]), str(pair[1])
        if "G" in (a, b) or "W" in (a, b):
            jid = next(iter(set(geom.adapter.owner_joints[a]) & set(geom.adapter.owner_joints[b])))
            mount_jids.add(jid)

    d_cut_mount_min = float("inf")
    for jid in mount_jids:
        jx, jy = map(float, init_joints[jid])
        d_cut = abs(jx + s * (jy - 150.0) - x0) / hypot_s
        d_cut_mount_min = min(d_cut_mount_min, d_cut)

    d_bnd_min = min(d_skin_min, d_wall_min, d_cut_mount_min)
    min_jdist = float(base["min_joint_spacing_mm"])
    d_lug_max = min(min_jdist, 2.0 * max(0.0, d_bnd_min))
    denom = max(1e-3, d_lug_max)

    l_max = float(base["link_length_max_mm"])
    area_cm2 = float(base["swept_convex_area_cm2"])
    link_to_lug_ratio = l_max / denom
    swept_to_lug_area_ratio = (area_cm2 * 100.0) / (denom * denom)

    return {
        **base,
        "d_skin_min_mm": round(float(d_skin_min), 3),
        "d_wall_min_mm": round(float(d_wall_min), 3),
        "d_cut_mount_min_mm": round(float(d_cut_mount_min), 3),
        "d_bnd_min_mm": round(float(d_bnd_min), 3),
        "d_lug_max_mm": round(float(d_lug_max), 3),
        "link_to_lug_ratio": round(float(link_to_lug_ratio), 4),
        "swept_to_lug_area_ratio": round(float(swept_to_lug_area_ratio), 4),
    }
