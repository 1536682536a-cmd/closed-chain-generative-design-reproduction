"""internal-protocol source anti-degeneracy synthesis & paired comparison benchmark (0 CAD).

Implements and pairs:
  - Proposal 1 (User): multi-stage attribution snapshots (Stage 0 reference / POIs,
    Stage 1 two-pose geometry & crowding-site attribution, Stage 2 cut/velocity/branch)
    + same-branch local repair tracking before/after quality and interference witnesses.
  - Proposal 3 (Algorithm): inverse pivot synthesis using W/G installation domains
    and startup seam-opening velocity normals (avoiding IC_0 -> P_01 degeneracy collapse).
  - Baseline: original LP + cut-interval constructor with identical Stage 0/1/2 snapshots.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from spatial_folding_wing.dual_route.storage import identity, task_key
from spatial_folding_wing.ideal_planar_v38.model import (
    ACCEPTED,
    geometry,
    initial_geometry,
)
from .constructor import construct_layout
from .historical_constructor import (
    _min_ternary_angle_deg_pts,
    _rotation,
    _sample_mode_anchor_targets,
    _tw_noncolliding,
    construct_cold_start_candidate,
    intersect_feasible_x0_intervals,
    prepare_task_cache as prepare_historical_task_cache,
    solve_two_pose_interior,
    startup_seam_separating,
)
from .geometry_kernel import check_task_geometry_kernel, static_screen_kernel
from .mechanics_eval import solve_pose_statics
from .nondegeneracy_audit import (
    audit_mechanism_structure_and_virtual_constraints,
)
from .refiner import (
    canonicalize_spec,
    evaluate_continuous_path,
    refine_candidate,
)


def _triangle_relative_altitude(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    e01 = float(np.linalg.norm(p1 - p0))
    e12 = float(np.linalg.norm(p2 - p1))
    e20 = float(np.linalg.norm(p0 - p2))
    base = max(e01, e12, e20)
    if base <= 1e-9:
        return 0.0
    area2 = abs(float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])))
    return float(area2 / base)


def diagnose_crowding_and_quality(task: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Localize initial crowding site (G vs W vs cross vs internal) & ternary morphology."""
    c_spec = canonicalize_spec(task, spec)
    pts = np.asarray(c_spec["joint_positions_mm"], dtype=float)
    pairs = [list(p) for p in c_spec["graph"]["joint_pairs"]]
    j_names = [f"J{i + 1}" for i in range(len(pairs))]

    g_idx = [i for i, p in enumerate(pairs) if "G" in p]
    w_idx = [i for i, p in enumerate(pairs) if "W" in p]
    f_idx = [i for i, p in enumerate(pairs) if "G" not in p and "W" not in p]

    def _subset_min(indices: list[int]) -> float | None:
        if len(indices) < 2:
            return None
        return float(
            min(
                np.linalg.norm(pts[indices[a]] - pts[indices[b]])
                for a in range(len(indices))
                for b in range(a + 1, len(indices))
            )
        )

    min_jdist = float("inf")
    closest_ij = (0, 1) if len(pts) >= 2 else (0, 0)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d < min_jdist:
                min_jdist = d
                closest_ij = (i, j)
    if not math.isfinite(min_jdist):
        min_jdist = 0.0

    ci, cj = closest_ij
    pa, pb = pairs[ci], pairs[cj]
    if "G" in pa and "G" in pb:
        closest_site = "FIXED_WING_G"
    elif "W" in pa and "W" in pb:
        closest_site = "MOVING_WING_W"
    elif ("G" in pa and "W" in pb) or ("W" in pa and "G" in pb):
        closest_site = "CROSS_GW"
    else:
        closest_site = "INTERNAL_CHAIN"

    internal_min: float | None = None
    if f_idx:
        internal_dists = [
            float(np.linalg.norm(pts[i] - pts[j]))
            for i in f_idx
            for j in range(len(pts))
            if j != i
        ]
        if internal_dists:
            internal_min = float(min(internal_dists))

    # Build owner_joints directly from graph pairs so coincident joints never crash diagnostics
    owner_joints: dict[str, list[str]] = {}
    for idx_j, pair in enumerate(pairs):
        jn = f"J{idx_j + 1}"
        for b in pair:
            owner_joints.setdefault(b, []).append(jn)

    # Pure-NumPy ternary angle & relative altitude (no initial_geometry crash on coincident LP ports)
    def _tri_angles_min(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
        tri = (p0, p1, p2)
        ang_min = 180.0
        for k in range(3):
            v1 = tri[(k + 1) % 3] - tri[k]
            v2 = tri[(k + 2) % 3] - tri[k]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 <= 1e-9 or n2 <= 1e-9:
                return 0.0
            cos_v = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
            ang_min = min(ang_min, math.degrees(math.acos(cos_v)))
        return float(ang_min)

    all_t_angles: list[float] = []
    mov_t_angles: list[float] = []
    rel_alts: list[float] = []
    for body, jlist in owner_joints.items():
        if len(jlist) < 3:
            continue
        idxs = [int(jn[1:]) - 1 for jn in jlist]
        for a, b, c in itertools.combinations(idxs, 3):
            amin = _tri_angles_min(pts[a], pts[b], pts[c])
            all_t_angles.append(amin)
            if body not in ("G", "W"):
                mov_t_angles.append(amin)
            rel_alts.append(_triangle_relative_altitude(pts[a], pts[b], pts[c]))

    all_ternary_deg = float(min(all_t_angles)) if all_t_angles else None
    moving_ternary_deg = float(min(mov_t_angles)) if mov_t_angles else None
    min_rel_alt = float(min(rel_alts)) if rel_alts else None

    tol = float(task["sampling"]["tolerance_mm"])
    num_tol = max(100.0 * tol, 1e-3)
    num_noncoincident = bool(min_jdist >= num_tol)
    return {
        "min_jdist_mm": float(min_jdist),
        "closest_joint_pair": [j_names[ci], j_names[cj]],
        "closest_body_pairs": [pa, pb],
        "fixed_wing_min_jdist_mm": _subset_min(g_idx),
        "moving_wing_min_jdist_mm": _subset_min(w_idx),
        "internal_min_jdist_mm": internal_min,
        "closest_site": closest_site,
        "crowding_site": closest_site,
        "all_ternary_min_angle_deg": all_ternary_deg,
        "moving_ternary_min_angle_deg": moving_ternary_deg,
        "ternary_min_rel_altitude": min_rel_alt,
        "numerical_noncoincident": num_noncoincident,
    }


def _point_in_convex_hull(pt: np.ndarray, hull_eq: np.ndarray, tol: float = 1e-3) -> bool:
    return bool(np.max(hull_eq[:, :2] @ pt + hull_eq[:, 2]) <= -tol)


def _point_in_boxes(pt: np.ndarray, boxes: list[dict[str, float]], pad: float = 1.5) -> bool:
    return any(
        float(b["xmin"]) - pad <= float(pt[0]) <= float(b["xmax"]) + pad
        and float(b["ymin"]) - pad <= float(pt[1]) <= float(b["ymax"]) + pad
        for b in boxes
    )


def _clip_line_to_halfspaces(
    p0: np.ndarray,
    direction: np.ndarray,
    halfspaces: list[tuple[np.ndarray, float]],
    t_bound: float = 1200.0,
) -> tuple[float, float] | None:
    """Intersect parameterized line p0 + t*direction with linear constraints a.p + b <= 0."""
    t_lo, t_hi = -t_bound, t_bound
    for a, b in halfspaces:
        denom = float(np.dot(a, direction))
        num = -(float(np.dot(a, p0)) + float(b))
        if abs(denom) <= 1e-11:
            if num < 0.0:
                return None
            continue
        t_lim = num / denom
        if denom > 0.0:
            t_hi = min(t_hi, t_lim)
        else:
            t_lo = max(t_lo, t_lim)
        if t_lo >= t_hi - 1e-6:
            return None
    return float(t_lo), float(t_hi)


def _line_intersection_2d(
    p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray
) -> np.ndarray | None:
    mat = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=float)
    det = float(np.linalg.det(mat))
    scale = float(np.linalg.norm(d1) * np.linalg.norm(d2))
    if scale <= 1e-12 or abs(det) <= 1e-6 * scale:
        return None
    rhs = p2 - p1
    t = float(np.linalg.solve(mat, rhs)[0])
    return p1 + t * d1


def _ic0_opens_seam_geometrically(
    task: dict[str, Any],
    s: float,
    x0: float,
    ic0: np.ndarray,
    *,
    eps_deg: float = 0.05,
) -> bool:
    """Exact 0-CAD geometric micro-rotation check around IC_0 using legacy skin/ray segments."""
    fold_sign = 1.0 if float(task["target_fold_angle_deg"]) >= 0.0 else -1.0
    th = fold_sign * math.radians(eps_deg)
    R_eps = _rotation(th)
    T_eps = (np.eye(2) - R_eps) @ ic0
    skins, rays, _, _ = geometry(task, {"x0_mm": float(x0), "s": float(s)})
    tol = float(task["sampling"]["tolerance_mm"])
    g_segs = [np.asarray(sk["points"], dtype=float) for sk in skins if sk["owner"] == "G"]
    w_segs = [np.asarray(sk["points"], dtype=float) @ R_eps.T + T_eps for sk in skins if sk["owner"] == "W"]
    g_rays = [(np.asarray(r["origin"], dtype=float), np.asarray(r["direction"], dtype=float)) for r in rays if r["owner"] == "G"]
    w_rays = [(R_eps @ np.asarray(r["origin"], dtype=float) + T_eps, R_eps @ np.asarray(r["direction"], dtype=float)) for r in rays if r["owner"] == "W"]

    from spatial_folding_wing.ideal_planar_v38.model import ray_ray_gap, segment_gap, segment_ray_gap

    for gs in g_segs:
        for ws in w_segs:
            if segment_gap(gs, ws) <= max(1e-7, tol * 10.0):
                return False
        for wr in w_rays:
            if segment_ray_gap(gs, *wr) <= tol:
                return False
    for ws in w_segs:
        for gr in g_rays:
            if segment_ray_gap(ws, *gr) <= tol:
                return False
    for gr in g_rays:
        for wr in w_rays:
            if ray_ray_gap(*gr, *wr) <= tol:
                return False
    return True


def _sample_dispersed_wing_points(
    task: dict[str, Any],
    owner: str,
    count: int,
    x0: float,
    s: float,
    min_spacing_mm: float,
    rng: np.random.Generator,
    *,
    partitioned: bool = True,
) -> list[np.ndarray] | None:
    """Sample `count` dispersed points inside `owner` installation zone, avoiding keepout."""
    zone_pts = np.asarray(task["installation_center_zones"][owner], dtype=float)
    hull_eq = task_cache_hull = None
    from scipy.spatial import ConvexHull

    hull_eq = ConvexHull(zone_pts).equations
    boxes = task.get("internal_keepout_boxes") or []
    xmin, ymin = zone_pts.min(axis=0)
    xmax, ymax = zone_pts.max(axis=0)
    span_y = float(ymax - ymin)
    num_tol = max(float(task["sampling"]["tolerance_mm"]) * 100.0, 1e-4)

    def _valid(pt: np.ndarray) -> bool:
        if not _point_in_convex_hull(pt, hull_eq, tol=num_tol):
            return False
        side = float(pt[0] + s * (pt[1] - 150.0) - x0)
        if owner == "G" and side >= -num_tol:
            return False
        if owner == "W" and side <= num_tol:
            return False
        if boxes and _point_in_boxes(pt, boxes, pad=num_tol):
            return False
        return True

    bands: list[tuple[float, float]] = []
    use_split = partitioned and count == 2 and (rng.random() < 0.5)
    eff_spacing = max(min_spacing_mm, num_tol)
    if use_split:
        bands = [(ymin + 0.02 * span_y, ymin + 0.48 * span_y), (ymin + 0.52 * span_y, ymin + 0.98 * span_y)]
        if rng.random() < 0.5:
            bands.reverse()
    else:
        bands = [(ymin + 0.01 * span_y, ymin + 0.99 * span_y)] * count

    picked: list[np.ndarray] = []
    for k in range(count):
        ylo, yhi = bands[k]
        ok_pt = None
        for _ in range(55):
            pt = np.array([float(rng.uniform(xmin, xmax)), float(rng.uniform(ylo, yhi))], dtype=float)
            if not _valid(pt):
                continue
            if all(float(np.linalg.norm(pt - prev)) >= eff_spacing for prev in picked):
                ok_pt = pt
                break
        if ok_pt is None and use_split:
            for _ in range(45):
                pt = np.array(
                    [float(rng.uniform(xmin, xmax)), float(rng.uniform(ymin, ymax))],
                    dtype=float,
                )
                if not _valid(pt):
                    continue
                if all(float(np.linalg.norm(pt - prev)) >= eff_spacing for prev in picked):
                    ok_pt = pt
                    break
        if ok_pt is None:
            return None
        picked.append(ok_pt)
    return picked


def _build_stage_snapshot(
    method: str,
    role_record: dict[str, Any],
    stage0: dict[str, Any],
    stage1: dict[str, Any],
    stage2: dict[str, Any],
) -> dict[str, Any]:
    return {
        "method": method,
        "role_graph_id": role_record["role_graph_id"],
        "family_tag": role_record["family_tag"],
        "body_count": role_record["body_count"],
        "stage0_reference": stage0,
        "stage1_two_pose": stage1,
        "stage2_startup_and_cut": stage2,
    }


def _evaluate_candidate_from_spec(
    task: dict[str, Any],
    role_record: dict[str, Any],
    spec: dict[str, Any],
    poses_1: dict[str, tuple[np.ndarray, np.ndarray]],
    angles_rad: dict[str, float],
    *,
    mode: int,
    method_tag: str,
    min_rel_rot_deg: float = 2.0,
    max_cond: float | None = None,
    allow_tier2_wing_drive: bool = True,
    extra_diag: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Run cut intersection, two-pose check, and internal-protocol Tier 1/2 statics audit on an assembled spec."""
    bodies = role_record["graph"]["body_ids"]
    pairs = role_record["graph"]["joint_pairs"]
    pts = np.asarray(spec["joint_positions_mm"], dtype=float)
    min_jdist = float(min(np.linalg.norm(pts[i] - pts[j]) for i in range(len(pts)) for j in range(i + 1, len(pts))))
    num_tol = max(100.0 * float(task["sampling"]["tolerance_mm"]), 1e-3)
    if min_jdist < num_tol:
        return None, "NUMERICAL_COINCIDENT_JOINTS", {"min_jdist_mm": min_jdist}

    st_pre = static_screen_kernel(task, spec)
    if not st_pre["allowed"]:
        return None, str(st_pre.get("reason", "INITIAL_STATIC_SCREEN_REJECTED")), {"min_jdist_mm": min_jdist}

    intervals, cut_meta = intersect_feasible_x0_intervals(task, spec, poses_1)
    if not intervals:
        return None, "EMPTY_INTERSECTED_CUT_INTERVAL", {"min_jdist_mm": min_jdist, "cut_meta": cut_meta}

    s_val = float(spec["cut"]["s"])
    candidates_x0: list[float] = []
    for a, b in sorted(intervals, key=lambda iv: iv[1] - iv[0], reverse=True)[:2]:
        candidates_x0.extend([0.5 * (a + b), 0.25 * a + 0.75 * b, 0.75 * a + 0.25 * b])

    best_cut_choice = None
    best_margin = -float("inf")
    best_tested = None
    for x0_cand in candidates_x0:
        cand_spec = copy.deepcopy(spec)
        cand_spec["cut"] = {"x0_mm": float(x0_cand), "s": s_val}
        if not static_screen_kernel(task, cand_spec)["allowed"]:
            continue
        _, built = initial_geometry(task, cand_spec)
        built["frames"] = [
            {"angle_deg": 0.0, "poses": {b: (np.eye(2), np.zeros(2)) for b in bodies}},
            {"angle_deg": float(task["target_fold_angle_deg"]), "poses": poses_1},
        ]
        tested = check_task_geometry_kernel(task, cand_spec, built)
        if tested["status"] == ACCEPTED and tested["minimum_sampled_margin_mm"] > best_margin:
            best_margin = float(tested["minimum_sampled_margin_mm"])
            best_cut_choice = cand_spec
            best_tested = tested

    if best_cut_choice is None or best_tested is None:
        return None, "TWO_POSE_NONCONTACT_REJECTED", {"min_jdist_mm": min_jdist, "cut_meta": cut_meta}

    adapter, built = initial_geometry(task, best_cut_choice)
    min_member_len = min(
        float(np.linalg.norm(np.asarray(m["points"][1]) - np.asarray(m["points"][0])))
        for m in built["members"]
    )
    if min_member_len < num_tol:
        return None, "DEGENERATE_ZERO_LENGTH_MEMBER", {"min_jdist_mm": min_jdist}

    target_deg = float(task["target_fold_angle_deg"])
    target_rad = float(angles_rad["W"])
    poses_0 = {b: (np.eye(2), np.zeros(2)) for b in bodies}
    tier1_drives: list[dict[str, Any]] = []
    tier2_drives: list[dict[str, Any]] = []
    for j_idx, pair in enumerate(pairs):
        if "G" in pair:
            drive_pair = ["G", pair[1] if pair[0] == "G" else pair[0]]
            tier = "FIXED_WING_G"
            delta_deg = math.degrees(angles_rad[drive_pair[1]])
        elif allow_tier2_wing_drive and "W" in pair:
            drive_pair = ["W", pair[1] if pair[0] == "W" else pair[0]]
            tier = "MOVING_WING_W"
            delta_deg = math.degrees(angles_rad[drive_pair[1]] - target_rad)
        else:
            continue
        if abs(delta_deg) < min_rel_rot_deg:
            continue
        s0 = solve_pose_statics(adapter, built["initial_joints"], poses_0, drive_pair, target_deg)
        s1 = solve_pose_statics(adapter, built["initial_joints"], poses_1, drive_pair, target_deg)
        if not s0["resolved"] or not s1["resolved"]:
            continue
        if max_cond is not None and (
            s0["velocity_condition_number"] > max_cond or s1["velocity_condition_number"] > max_cond
        ):
            continue
        if s0["dtheta_dphi"] * s1["dtheta_dphi"] <= 0.0:
            continue
        entry = {
            "drive_joint": f"J{j_idx + 1}",
            "drive_pair": drive_pair,
            "tier": tier,
            "delta_deg": float(delta_deg),
            "initial_dtheta_dphi": float(s0["dtheta_dphi"]),
            "terminal_dtheta_dphi": float(s1["dtheta_dphi"]),
            "max_condition": float(max(s0["velocity_condition_number"], s1["velocity_condition_number"])),
            "max_joint_reaction_N": float(max(s0["max_joint_reaction_N"], s1["max_joint_reaction_N"])),
            "max_unit_torque_Nm": float(max(s0["input_torque_Nm"], s1["input_torque_Nm"])),
        }
        if tier == "FIXED_WING_G":
            tier1_drives.append(entry)
        else:
            tier2_drives.append(entry)

    def _score_two_pose(d: dict[str, Any]) -> float:
        return (
            math.log10(max(1.0, d["max_condition"]))
            + math.log10(max(1.0, d["max_joint_reaction_N"]))
            + 0.6 * math.log10(1.0 + max(0.0, d["max_unit_torque_Nm"]))
        )

    if tier1_drives:
        chosen_drive = min(tier1_drives, key=_score_two_pose)
    elif tier2_drives:
        chosen_drive = min(tier2_drives, key=_score_two_pose)
    else:
        return None, "NO_WELL_CONDITIONED_CONSISTENT_SIGN_DRIVE", {"min_jdist_mm": min_jdist}

    seam_sep = startup_seam_separating(task, best_cut_choice)
    quality = diagnose_crowding_and_quality(task, best_cut_choice)
    rec = {
        "id": identity(
            {
                "task": task_key(task),
                "spec": best_cut_choice,
                "drive_joint": chosen_drive["drive_joint"],
                "delta_deg": chosen_drive["delta_deg"],
            }
        ),
        "role_graph_id": role_record["role_graph_id"],
        "family_tag": role_record["family_tag"],
        "chain_name": role_record["chain_name"],
        "body_count": len(bodies),
        "joint_count": len(pairs),
        "task": copy.deepcopy(task),
        "spec": best_cut_choice,
        "drive_joint": chosen_drive["drive_joint"],
        "drive_pair": chosen_drive["drive_pair"],
        "drive_tier": chosen_drive["tier"],
        "delta_deg": chosen_drive["delta_deg"],
        "seed_delta_deg": chosen_drive["delta_deg"],
        "available_grounded_drives": tier1_drives,
        "available_tier1_drives": tier1_drives,
        "available_tier2_drives": tier2_drives,
        "cold_start_diagnostics": {
            "source_kind": method_tag,
            "guidance_mode": mode,
            "cad_starts": 0,
            "drive_tier": chosen_drive["tier"],
            "startup_seam_separating": seam_sep,
            "min_jdist_mm": quality["min_jdist_mm"],
            "min_member_length_mm": min_member_len,
            "g_joint_count": sum(1 for p in pairs if "G" in p),
            "w_joint_count": sum(1 for p in pairs if "W" in p),
            "cut_interval_meta": cut_meta,
            "endpoint_minimum_margin_mm": float(best_tested["minimum_sampled_margin_mm"]),
            "end_angles_deg": {b: math.degrees(a) for b, a in angles_rad.items()},
            "initial_dtheta_dphi": chosen_drive["initial_dtheta_dphi"],
            "terminal_dtheta_dphi": chosen_drive["terminal_dtheta_dphi"],
            "max_velocity_condition": chosen_drive["max_condition"],
            "max_joint_reaction_N": chosen_drive["max_joint_reaction_N"],
            "max_unit_torque_Nm": chosen_drive["max_unit_torque_Nm"],
            **(extra_diag or {}),
        },
    }
    return rec, "COLD_START_FEASIBLE", {"quality": quality, "cut_meta": cut_meta, "seam_sep": seam_sep}


def _historical_proposal3_candidate(
    task: dict[str, Any],
    role_record: dict[str, Any],
    *,
    rng: np.random.Generator,
    task_cache: dict[str, Any] | None = None,
    mode: int = 0,
    min_jdist_floor_mm: float | None = None,
    min_wing_spacing_mm: float = 0.0,
    min_pole_sep_mm: float = 0.0,
    min_rel_rot_deg: float = 2.0,
    max_cond: float | None = None,
    allow_tier2_wing_drive: bool = True,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Proposal 3 constructor (internal-protocol): unbiased T_W domain + startup velocity normal inverse + interior solver."""
    del min_jdist_floor_mm
    cache = task_cache if task_cache is not None else prepare_historical_task_cache(task)
    graph = role_record["graph"]
    bodies = graph["body_ids"]
    pairs = graph["joint_pairs"]
    body_count = len(bodies)
    target_rad = cache["target_rad"]
    fold_sign = cache["fold_sign"]
    R_target = _rotation(target_rad)
    boxes = task.get("internal_keepout_boxes") or []
    num_tol = max(float(task["sampling"]["tolerance_mm"]) * 100.0, 1e-3)

    tw_pool = cache["tw_uniform_cells"]
    if not tw_pool:
        snap = _build_stage_snapshot("proposal3", role_record, {"reason": "NO_VALID_TW"}, {}, {})
        return None, "NO_VALID_TERMINAL_WING_BOX", snap

    def _pick_tw() -> np.ndarray:
        cell_t = np.asarray(tw_pool[int(rng.integers(len(tw_pool)))][0], dtype=float)
        cand_t = cell_t + np.array(
            [
                float(rng.uniform(-cache["tw_cell_half_dx"], cache["tw_cell_half_dx"])),
                float(rng.uniform(-cache["tw_cell_half_dy"], cache["tw_cell_half_dy"])),
            ],
            dtype=float,
        )
        if _tw_noncolliding(
            cand_t,
            R_target,
            cache["g_segs"],
            cache["w_segs"],
            cache["g_rays"],
            cache["w_rays"],
            cache["gap_tol"],
        ):
            return cand_t
        return cell_t

    x0_lo, x0_hi = map(float, task["cut_bounds"]["x0_mm"])
    s_lo, s_hi = map(float, task["cut_bounds"]["s"])
    w_indices = [i for i, p in enumerate(pairs) if "W" in p]

    x0_nom = float(rng.uniform(x0_lo, x0_hi)) if x0_lo < x0_hi else x0_lo
    s_val = float(rng.uniform(s_lo, s_hi)) if s_lo < s_hi else s_lo
    tw_target = _pick_tw()
    p01 = np.linalg.solve(np.eye(2) - R_target, tw_target)

    w_pts = _sample_dispersed_wing_points(
        task, "W", len(w_indices), x0_nom, s_val, min_wing_spacing_mm, rng, partitioned=True
    )
    if w_pts is None:
        snap = _build_stage_snapshot(
            "proposal3",
            role_record,
            {"p01_mm": p01.tolist(), "reason": "NO_DISPERSED_W_ANCHOR"},
            {},
            {},
        )
        return None, "NO_DISPERSED_W_ANCHOR", snap

    stage0_base: dict[str, Any] = {
        "tw_target_mm": tw_target.tolist(),
        "p01_mm": p01.tolist(),
        "w_anchors_mm": [pt.tolist() for pt in w_pts],
        "x0_nominal_mm": x0_nom,
        "s": s_val,
    }

    # --- Closed-form / inverse perpendicular bisector x startup velocity normal for 4-bar ---
    if body_count == 4:
        from spatial_folding_wing.ideal_planar_v38.model import segment_gap, segment_ray_gap

        last_reject_reason = "BISECTOR_OUTSIDE_G_ZONE"
        for inner_try in range(8):
            if inner_try > 0:
                x0_nom = float(rng.uniform(x0_lo, x0_hi)) if x0_lo < x0_hi else x0_lo
                s_val = float(rng.uniform(s_lo, s_hi)) if s_lo < s_hi else s_lo
                tw_target = _pick_tw()
                p01 = np.linalg.solve(np.eye(2) - R_target, tw_target)
                w_pts_retry = _sample_dispersed_wing_points(
                    task, "W", len(w_indices), x0_nom, s_val, min_wing_spacing_mm, rng, partitioned=True
                )
                if w_pts_retry is None:
                    last_reject_reason = "NO_DISPERSED_W_ANCHOR"
                    continue
                w_pts = w_pts_retry
                stage0_base = {
                    "tw_target_mm": tw_target.tolist(),
                    "p01_mm": p01.tolist(),
                    "w_anchors_mm": [pt.tolist() for pt in w_pts],
                    "x0_nominal_mm": x0_nom,
                    "s": s_val,
                }

            w_map = {next(b for b in pairs[wi] if b != "W"): (wi, w_pts[k]) for k, wi in enumerate(w_indices)}
            halfspaces: list[tuple[np.ndarray, float]] = []
            for nx, ny, h in cache["hull"]:
                halfspaces.append((np.array([nx, ny], dtype=float), float(h)))
            for nx, ny, h in cache["zone_hulls"]["G"]:
                halfspaces.append((np.array([nx, ny], dtype=float), float(h)))
            halfspaces.append((np.array([1.0, s_val], dtype=float), -(150.0 * s_val + x0_nom - num_tol)))

            bisectors: dict[str, dict[str, Any]] = {}
            bisector_miss = False
            for link_b, (wi, b_pt) in w_map.items():
                b_prime = R_target @ b_pt + tw_target
                diff = b_prime - b_pt
                dn = float(np.linalg.norm(diff))
                if dn <= 1e-6:
                    last_reject_reason = "DEGENERATE_ZERO_DISPLACEMENT_B"
                    bisector_miss = True
                    break
                mid = 0.5 * (b_pt + b_prime)
                u_perp = np.array([-diff[1], diff[0]], dtype=float) / dn
                seg_t = _clip_line_to_halfspaces(mid, u_perp, halfspaces)
                if seg_t is None:
                    last_reject_reason = "BISECTOR_OUTSIDE_G_ZONE"
                    bisector_miss = True
                    break
                bisectors[link_b] = {"mid": mid, "dir": u_perp, "t_range": seg_t, "b_pt": b_pt, "b_prime": b_prime}
            if bisector_miss:
                continue

            skins_nom, rays_nom, _, _ = geometry(task, {"x0_mm": x0_nom, "s": s_val})
            g_segs_p1 = [np.asarray(sk["points"], dtype=float) for sk in skins_nom if sk["owner"] == "G"]
            w_segs_p1 = [np.asarray(sk["points"], dtype=float) @ R_target.T + tw_target for sk in skins_nom if sk["owner"] == "W"]
            all_segs_p1 = g_segs_p1 + w_segs_p1
            all_rays_p1 = [
                (np.asarray(r["origin"], dtype=float), np.asarray(r["direction"], dtype=float))
                for r in rays_nom
                if r["owner"] == "G"
            ] + [
                (R_target @ np.asarray(r["origin"], dtype=float) + tw_target, R_target @ np.asarray(r["direction"], dtype=float))
                for r in rays_nom
                if r["owner"] == "W"
            ]

            links_sorted = sorted(w_map.keys())
            b_meta_0 = bisectors[links_sorted[0]]
            b_meta_1 = bisectors[links_sorted[1]]
            t0_lo, t0_hi = b_meta_0["t_range"]
            t1_lo, t1_hi = b_meta_1["t_range"]
            pole_sep_eff = max(min_pole_sep_mm, num_tol)

            for sample_i in range(28):
                if sample_i % 3 == 0:
                    t0 = float(rng.uniform(t0_lo, t0_lo + 0.45 * (t0_hi - t0_lo)))
                    t1 = float(rng.uniform(t1_lo + 0.55 * (t1_hi - t1_lo), t1_hi))
                elif sample_i % 3 == 1:
                    t0 = float(rng.uniform(t0_lo + 0.55 * (t0_hi - t0_lo), t0_hi))
                    t1 = float(rng.uniform(t1_lo, t1_lo + 0.45 * (t1_hi - t1_lo)))
                else:
                    t0 = float(rng.uniform(t0_lo, t0_hi))
                    t1 = float(rng.uniform(t1_lo, t1_hi))
                a0 = b_meta_0["mid"] + t0 * b_meta_0["dir"]
                a1 = b_meta_1["mid"] + t1 * b_meta_1["dir"]
                if boxes and (_point_in_boxes(a0, boxes, pad=num_tol) or _point_in_boxes(a1, boxes, pad=num_tol)):
                    last_reject_reason = "G_ANCHOR_IN_KEEPOUT"
                    continue
                if float(np.linalg.norm(a0 - a1)) < num_tol:
                    last_reject_reason = "G_BISECTOR_COLLAPSED"
                    continue

                rod0_p1 = np.stack([a0, b_meta_0["b_prime"]], axis=0)
                rod1_p1 = np.stack([a1, b_meta_1["b_prime"]], axis=0)
                rod_clear = True
                for rod_p1 in (rod0_p1, rod1_p1):
                    if any(segment_gap(rod_p1, seg) <= num_tol for seg in all_segs_p1) or any(
                        segment_ray_gap(rod_p1, *ry) <= num_tol for ry in all_rays_p1
                    ):
                        rod_clear = False
                        break
                if not rod_clear:
                    last_reject_reason = "POSE1_CORRIDOR_ROD_SKIN_BLOCKED"
                    continue

                ic0 = _line_intersection_2d(
                    b_meta_0["b_pt"], a0 - b_meta_0["b_pt"], b_meta_1["b_pt"], a1 - b_meta_1["b_pt"]
                )
                if ic0 is not None:
                    if float(np.linalg.norm(ic0 - p01)) < pole_sep_eff:
                        last_reject_reason = "IC0_TOO_CLOSE_TO_P01"
                        continue
                    if not _ic0_opens_seam_geometrically(task, s_val, x0_nom, ic0, eps_deg=0.05):
                        last_reject_reason = "IC0_SEAM_PINCH"
                        continue
                else:
                    rock_dir = a0 - b_meta_0["b_pt"]
                    if abs(rock_dir[1]) < 1e-6:
                        continue

                pts = np.zeros((len(pairs), 2), dtype=float)
                a_by_link = {links_sorted[0]: a0, links_sorted[1]: a1}
                for idx_p, pair in enumerate(pairs):
                    other = pair[1] if pair[0] in ("G", "W") else pair[0]
                    if "G" in pair:
                        pts[idx_p] = a_by_link[other]
                    else:
                        pts[idx_p] = w_map[other][1]

                spec = {
                    "model_profile": task["model_profile"],
                    "family": "enumerated_r_linkage_v13",
                    "closure_seconds": 5,
                    "graph": copy.deepcopy(graph),
                    "joint_positions_mm": pts.tolist(),
                    "cut": {"x0_mm": x0_nom, "s": s_val},
                }

                angles_rad: dict[str, float] = {"G": 0.0, "W": target_rad}
                poses_1: dict[str, tuple[np.ndarray, np.ndarray]] = {
                    "G": (np.eye(2), np.zeros(2)),
                    "W": (R_target, tw_target),
                }
                for lb in links_sorted:
                    a_pt = a_by_link[lb]
                    b_pt = w_map[lb][1]
                    b_pr = bisectors[lb]["b_prime"]
                    v0 = b_pt - a_pt
                    v1 = b_pr - a_pt
                    th_l = math.atan2(v0[0] * v1[1] - v0[1] * v1[0], v0[0] * v1[0] + v0[1] * v1[1])
                    angles_rad[lb] = th_l
                    R_l = _rotation(th_l)
                    poses_1[lb] = (R_l, a_pt - R_l @ a_pt)

                stage0_cur = {
                    **stage0_base,
                    "ic0_mm": ic0.tolist() if ic0 is not None else None,
                    "pole_sep_mm": float(np.linalg.norm(ic0 - p01)) if ic0 is not None else float("inf"),
                    "ic0_seam_opening_0p05deg": True,
                }
                rec, reason, ev_meta = _evaluate_candidate_from_spec(
                    task,
                    role_record,
                    spec,
                    poses_1,
                    angles_rad,
                    mode=mode,
                    method_tag="Mechanics_PROPOSAL3_INVERSE_BISECTOR_VELOCITY",
                    min_rel_rot_deg=min_rel_rot_deg,
                    max_cond=max_cond,
                    allow_tier2_wing_drive=allow_tier2_wing_drive,
                    extra_diag={"ic0_mm": stage0_cur["ic0_mm"], "pole_sep_mm": stage0_cur["pole_sep_mm"]},
                )
                if rec is not None:
                    snap = _build_stage_snapshot(
                        "proposal3",
                        role_record,
                        stage0_cur,
                        ev_meta["quality"],
                        {
                            "cut_meta": ev_meta["cut_meta"],
                            "startup_seam_separating_heuristic": ev_meta["seam_sep"],
                            "status": "COLD_START_FEASIBLE",
                        },
                    )
                    return rec, "COLD_START_FEASIBLE", snap
                last_reject_reason = reason

        snap = _build_stage_snapshot(
            "proposal3", role_record, stage0_base, {"closest_site": "UNSOLVED"}, {"status": last_reject_reason}
        )
        return None, last_reject_reason, snap

    # --- Multi-bar (>=6): true connection graph + dispersed G/W anchors + direct G-L-W bisector x IC0 + interior center ---
    from scipy.spatial import ConvexHull

    g_hull = ConvexHull(np.asarray(task["installation_center_zones"]["G"], dtype=float)).equations
    pole_sep_eff = max(min_pole_sep_mm, num_tol)

    ic0_chosen = None
    w_ymin = float(np.min(np.asarray(task["installation_center_zones"]["W"])[:, 1]))
    w_ymax = float(np.max(np.asarray(task["installation_center_zones"]["W"])[:, 1]))
    H = cache["H"]
    for _ in range(36):
        cx = float(rng.uniform(-0.8 * H, 0.25 * H))
        if fold_sign > 0.0:
            cy = float(rng.uniform(w_ymin - 0.1 * H, w_ymax + 0.9 * H))
        else:
            cy = float(rng.uniform(w_ymin - 0.9 * H, w_ymax + 0.1 * H))
        cand_ic = np.array([cx, cy], dtype=float)
        if float(np.linalg.norm(cand_ic - p01)) < pole_sep_eff:
            continue
        if _ic0_opens_seam_geometrically(task, s_val, x0_nom, cand_ic, eps_deg=0.05):
            ic0_chosen = cand_ic
            break
    if ic0_chosen is None:
        snap = _build_stage_snapshot("proposal3", role_record, stage0_base, {}, {"status": "NO_OPENING_COMPATIBLE_IC0"})
        return None, "NO_OPENING_COMPATIBLE_IC0", snap

    stage0_base["ic0_mm"] = ic0_chosen.tolist()
    stage0_base["pole_sep_mm"] = float(np.linalg.norm(ic0_chosen - p01))

    g_indices = [i for i, p in enumerate(pairs) if "G" in p]
    g_pts_sample = _sample_dispersed_wing_points(
        task, "G", len(g_indices), x0_nom, s_val, min_wing_spacing_mm, rng, partitioned=True
    )
    if g_pts_sample is None:
        g_pts_sample = _sample_dispersed_wing_points(
            task, "G", len(g_indices), x0_nom, s_val, 0.0, rng, partitioned=False
        )
    if g_pts_sample is None:
        snap = _build_stage_snapshot("proposal3", role_record, stage0_base, {}, {"status": "NO_DISPERSED_G_ANCHOR"})
        return None, "NO_DISPERSED_G_ANCHOR", snap

    ref_points = _sample_mode_anchor_targets(task, pairs, mode, rng)
    for k, wi in enumerate(w_indices):
        ref_points[wi] = w_pts[k]
    for k, gi in enumerate(g_indices):
        ref_points[gi] = g_pts_sample[k]

    g_adj_map = {next(b for b in pairs[gi] if b != "G"): gi for gi in g_indices}
    w_adj_map = {next(b for b in pairs[wi] if b != "W"): wi for wi in w_indices}
    direct_links = sorted(set(g_adj_map) & set(w_adj_map))
    if direct_links:
        halfspaces = [
            (np.array([nx, ny], dtype=float), float(h)) for nx, ny, h in list(cache["hull"]) + list(g_hull)
        ] + [(np.array([1.0, s_val], dtype=float), -(150.0 * s_val + x0_nom - num_tol))]
        for lb in direct_links:
            b_pt = ref_points[w_adj_map[lb]]
            b_pr = R_target @ b_pt + tw_target
            diff = b_pr - b_pt
            dn = float(np.linalg.norm(diff))
            if dn > 1e-6:
                mid = 0.5 * (b_pt + b_pr)
                u_perp = np.array([-diff[1], diff[0]], dtype=float) / dn
                seg_t = _clip_line_to_halfspaces(mid, u_perp, halfspaces)
                if seg_t is not None:
                    a_int = _line_intersection_2d(mid, u_perp, b_pt, ic0_chosen - b_pt)
                    if a_int is not None and _point_in_convex_hull(a_int, g_hull, tol=num_tol):
                        if not (boxes and _point_in_boxes(a_int, boxes, pad=num_tol)):
                            ref_points[g_adj_map[lb]] = a_int

    for b_id in bodies:
        if b_id in ("G", "W"):
            continue
        inc = [i for i, p in enumerate(pairs) if b_id in p]
        if len(inc) >= 3:
            a, b_v, c = inc[0], inc[1], inc[2]
            edge = ref_points[c] - ref_points[a]
            en = float(np.linalg.norm(edge))
            if en > 1.0:
                perp = np.array([-edge[1], edge[0]], dtype=float) / en
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                cand_v = 0.5 * (ref_points[a] + ref_points[c]) + sgn * 0.45 * en * perp
                if not (boxes and _point_in_boxes(cand_v, boxes, pad=num_tol)):
                    ref_points[b_v] = cand_v

    angles_rad = {"G": 0.0, "W": target_rad}
    ok_angles = False
    for _ in range(36):
        trial = {"G": 0.0, "W": target_rad}
        for b in bodies:
            if b in ("G", "W"):
                continue
            trial[b] = math.radians(float(rng.uniform(-168.0, 168.0)))
        if all(abs(math.sin(0.5 * (trial[a] - trial[b]))) >= math.sin(math.radians(2.0)) for a, b in itertools.combinations(bodies, 2)):
            angles_rad = trial
            ok_angles = True
            break
    if not ok_angles:
        snap = _build_stage_snapshot("proposal3", role_record, stage0_base, {}, {"status": "NO_NONDEGENERATE_ANGLE_SAMPLE"})
        return None, "NO_NONDEGENERATE_ANGLE_SAMPLE", snap

    tw_box_half = max(30.0, cache["tw_cell_half_dx"], cache["tw_cell_half_dy"])
    sol, sol_reason = solve_two_pose_interior(
        task, cache, graph, angles_rad, s_val, tw_target, ref_points, rng, tw_box_half_mm=tw_box_half
    )
    if sol is None:
        snap = _build_stage_snapshot("proposal3", role_record, stage0_base, {"interior_reason": sol_reason}, {"status": sol_reason})
        return None, sol_reason, snap

    spec = {
        "model_profile": task["model_profile"],
        "family": "enumerated_r_linkage_v13",
        "closure_seconds": 5,
        "graph": copy.deepcopy(graph),
        "joint_positions_mm": np.asarray(sol["points"], dtype=float).tolist(),
        "cut": {"x0_mm": sol["x0_mm"], "s": s_val},
    }
    stage1_qual = diagnose_crowding_and_quality(task, spec)
    rec, reason, ev_meta = _evaluate_candidate_from_spec(
        task,
        role_record,
        spec,
        sol["poses"],
        angles_rad,
        mode=mode,
        method_tag="Mechanics_PROPOSAL3_INTERIOR_VELOCITY",
        min_rel_rot_deg=min_rel_rot_deg,
        max_cond=max_cond,
        allow_tier2_wing_drive=allow_tier2_wing_drive,
        extra_diag={"ic0_mm": stage0_base["ic0_mm"], "pole_sep_mm": stage0_base["pole_sep_mm"]},
    )
    snap = _build_stage_snapshot(
        "proposal3",
        role_record,
        stage0_base,
        ev_meta.get("quality", stage1_qual) if rec is not None else stage1_qual,
        {"status": reason, **({k: v for k, v in ev_meta.items() if k != "quality"})},
    )
    return rec, reason, snap


def construct_proposal3_candidate(
    task, role_record, *, rng, task_cache=None, mode=0, allow_tier2_wing_drive=True, **legacy_options,
):
    """Use the shared constructor for current proposals; historical trials stay explicit."""
    del legacy_options
    tiers = ("FIXED_WING_G", "MOVING_WING_W") if allow_tier2_wing_drive else ("FIXED_WING_G",)
    record, diagnostic = construct_layout(
        task, role_record, rng=rng, task_cache=task_cache, drive_constraints={"drive_tiers": tiers},
        proposal_strategy=("uniform", "rotation_conditioned", "installation_guided")[mode % 3],
    )
    reason = "COLD_START_FEASIBLE" if record else diagnostic["reason"]
    return record, reason, {
        **diagnostic,
        "stage0_reference": diagnostic["lineage"],
        "stage1_two_pose": {
            "crowding_site": None,
            "boundary": diagnostic.get("boundary"),
            "closure": diagnostic.get("closure"),
        },
        "stage2_startup_and_cut": {
            "stage": diagnostic["stage"], "reason": diagnostic["reason"],
            "first_failure_witness": diagnostic.get("first_failure_witness"),
        },
    }


def run_original_candidate_with_snapshot(
    task: dict[str, Any],
    role_record: dict[str, Any],
    *,
    rng: np.random.Generator,
    task_cache: dict[str, Any] | None = None,
    mode: int = 0,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Run original LP + cut-interval constructor with Proposal-1 Stage 0/1/2 attribution."""
    cand, reason = construct_cold_start_candidate(
        task, role_record, rng=rng, task_cache=task_cache, mode=mode
    )
    if cand is None:
        snap = _build_stage_snapshot(
            "original_lp", role_record, {}, {}, {"status": reason}
        )
        return None, reason, snap

    qual = diagnose_crowding_and_quality(task, cand["spec"])
    diag = cand.get("cold_start_diagnostics", {})
    snap = _build_stage_snapshot(
        "original_lp",
        role_record,
        {"mode": mode, "seed_drive_joint": cand.get("drive_joint")},
        qual,
        {
            "status": reason,
            "cut_meta": diag.get("cut_interval_meta"),
            "startup_seam_separating": diag.get("startup_seam_separating"),
        },
    )
    return cand, reason, snap


def _prefix_interference_witness(task: dict[str, Any], spec: dict[str, Any], *, step_deg: float = 5.0) -> dict[str, Any]:
    """Compute max checked non-interfering angle & first interference witness along the same branch."""
    from spatial_folding_wing.dual_route_v12.branches import ClosureUnknown, continue_branch
    from .geometry_kernel import pose_angles_kernel
    from .refiner import internal_task

    c_spec = canonicalize_spec(task, spec)
    adapter, built = initial_geometry(task, c_spec)
    angles = pose_angles_kernel(task, step_deg=step_deg)
    try:
        frames, _ = continue_branch(adapter, built["initial_joints"], angles, internal_task(task), seconds=1.2)
    except (ClosureUnknown, ValueError) as exc:
        return {"max_checked_noninterfering_angle_deg": 0.0, "first_interference_witness": {"reason": str(exc)}}

    # Binary search / scan prefix frames using core noncontact checker
    first_bad_idx: int | None = None
    witness_obj: dict[str, Any] | None = None
    if not static_screen_kernel(task, c_spec)["allowed"]:
        return {"max_checked_noninterfering_angle_deg": 0.0, "first_interference_witness": {"reason": "STATIC_SCREEN_FAIL"}}

    full_built = copy.deepcopy(built)
    full_built["frames"] = frames
    full_chk = check_task_geometry_kernel(task, c_spec, full_built)
    if full_chk["status"] == ACCEPTED:
        return {
            "max_checked_noninterfering_angle_deg": float(frames[-1]["angle_deg"]),
            "first_interference_witness": None,
        }

    witnesses = full_chk.get("witnesses") or []
    if witnesses:
        # Earliest bad witness in fold direction
        sgn = 1.0 if float(task["target_fold_angle_deg"]) >= 0.0 else -1.0
        sorted_w = sorted(witnesses, key=lambda w: sgn * float(w["angle_deg"]))
        witness_obj = sorted_w[0]
        hit_ang = float(witness_obj["angle_deg"])
        safe_angles = [float(f["angle_deg"]) for f in frames if sgn * float(f["angle_deg"]) < sgn * hit_ang - 1e-9]
        max_safe = safe_angles[-1] if safe_angles else 0.0
    else:
        max_safe = 0.0
        witness_obj = {"reason": full_chk.get("reason", "SEAM_OPENING_OR_NUMERICAL")}
    return {
        "max_checked_noninterfering_angle_deg": float(max_safe),
        "first_interference_witness": witness_obj,
    }


def _safe_t01_audit(task: dict[str, Any], spec: dict[str, Any], *, step_deg: float = 5.0) -> dict[str, Any]:
    from spatial_folding_wing.dual_route_v12.branches import ClosureUnknown

    try:
        return audit_mechanism_structure_and_virtual_constraints({"task": task, "spec": spec}, step_deg=step_deg)
    except (ClosureUnknown, ValueError) as exc:
        return {"t01_passed": False, "all_t01_flags": [f"AUDIT_FAIL:{exc}"]}


def apply_proposal1_local_repair(
    task: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_evals: int = 16,
    seed: int = 20261123,
) -> dict[str, Any]:
    """Apply Proposal-1 multi-stage snapshot + same-branch local repair to one candidate (0 CAD)."""
    before_spec = canonicalize_spec(task, candidate["spec"])
    before_qual = diagnose_crowding_and_quality(task, before_spec)
    before_ev = evaluate_continuous_path(task, before_spec, step_deg=5.0, seconds=1.2, recenter_cut=True)
    before_t01 = _safe_t01_audit(task, before_spec, step_deg=5.0) if before_ev["stage_passed"] else {"t01_passed": False}
    before_prefix = _prefix_interference_witness(task, before_spec, step_deg=5.0)

    cand_copy = copy.deepcopy(candidate)
    if "task" not in cand_copy:
        cand_copy["task"] = copy.deepcopy(task)
    repaired, trace = refine_candidate(cand_copy, max_evals=max_evals, seed=seed)

    after_spec = canonicalize_spec(task, repaired["spec"])
    after_qual = diagnose_crowding_and_quality(task, after_spec)
    after_ev = evaluate_continuous_path(task, after_spec, step_deg=5.0, seconds=1.2, recenter_cut=True)
    after_t01 = _safe_t01_audit(task, after_spec, step_deg=5.0) if after_ev["stage_passed"] else {"t01_passed": False}
    after_prefix = _prefix_interference_witness(task, after_spec, step_deg=5.0)

    before_func_valid = bool(before_ev["stage_passed"] and before_t01.get("d22_functionally_valid", before_t01["t01_passed"]))
    after_func_valid = bool(after_ev["stage_passed"] and after_t01.get("d22_functionally_valid", after_t01["t01_passed"]))

    return {
        "cad_starts": 0,
        "role_graph_id": candidate.get("role_graph_id"),
        "before_stage_passed": bool(before_ev["stage_passed"]),
        "after_stage_passed": bool(after_ev["stage_passed"]),
        "before_t01_passed": before_func_valid,
        "after_t01_passed": after_func_valid,
        "before_d22_valid": before_func_valid,
        "after_d22_valid": after_func_valid,
        "before_nondeg_continuous": before_func_valid,
        "after_nondeg_continuous": after_func_valid,
        "promoted_to_nondeg": bool((not before_func_valid) and after_func_valid),
        "before_quality": before_qual,
        "after_quality": after_qual,
        "max_checked_noninterfering_angle_deg_before": before_prefix["max_checked_noninterfering_angle_deg"],
        "max_checked_noninterfering_angle_deg_after": after_prefix["max_checked_noninterfering_angle_deg"],
        "first_interference_witness_before": before_prefix["first_interference_witness"],
        "first_interference_witness_after": after_prefix["first_interference_witness"],
        "before_peak_kappa": before_ev.get("path_peak_kappa"),
        "after_peak_kappa": after_ev.get("path_peak_kappa"),
        "before_peak_joint_reaction_N": before_ev.get("path_peak_joint_reaction_N"),
        "after_peak_joint_reaction_N": after_ev.get("path_peak_joint_reaction_N"),
        "before_peak_unit_torque_Nm": before_ev.get("path_peak_unit_torque_Nm"),
        "after_peak_unit_torque_Nm": after_ev.get("path_peak_unit_torque_Nm"),
        "before_drive_tier": before_ev.get("drive_tier"),
        "after_drive_tier": after_ev.get("drive_tier"),
        "refine_trace": trace,
        "repaired_candidate": repaired,
    }


def _dedupe_by_l2(candidates: list[dict[str, Any]], tol_mm: float = 5.0) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    kept_vecs: list[np.ndarray] = []
    for c in candidates:
        pts = np.asarray(c["spec"]["joint_positions_mm"], dtype=float).reshape(-1)
        if any(float(np.linalg.norm(pts - kv)) < tol_mm for kv in kept_vecs):
            continue
        kept.append(c)
        kept_vecs.append(pts)
    return kept


def _summarize_arm(
    task: dict[str, Any],
    role: dict[str, Any],
    attempts: int,
    raw_cands: list[dict[str, Any]],
    reason_counts: dict[str, int],
    crowding_counts: dict[str, int],
    elapsed_sec: float,
    repair_top_k: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all unique layouts continuously and run Proposal-1 repair on top_k."""
    unique_l2 = _dedupe_by_l2(raw_cands, tol_mm=5.0)
    noncoinc_cands = [
        c for c in unique_l2 if diagnose_crowding_and_quality(task, c["spec"])["numerical_noncoincident"]
    ]

    full_path_survivors: list[dict[str, Any]] = []
    full_t01_survivors: list[dict[str, Any]] = []
    repair_pool_scored: list[tuple[tuple[int, float], dict[str, Any]]] = []

    for c in unique_l2:
        ev = evaluate_continuous_path(task, c["spec"], step_deg=5.0, seconds=1.2, recenter_cut=True)
        if ev["stage_passed"]:
            t01 = _safe_t01_audit(task, ev.get("spec", c["spec"]), step_deg=5.0)
            c_copy = copy.deepcopy(c)
            c_copy["spec"] = copy.deepcopy(ev.get("spec", c["spec"]))
            c_copy["_continuous_eval"] = ev
            c_copy["_t01_audit"] = t01
            full_path_survivors.append(c_copy)
            func_ok = bool(t01.get("d22_functionally_valid", t01["t01_passed"]))
            if func_ok:
                full_t01_survivors.append(c_copy)
            needs_repair = 0 if not func_ok else 1
            repair_pool_scored.append(((needs_repair, -float(ev["score"])), c))
        else:
            repair_pool_scored.append(((2, -float(ev["score"])), c))

    base_summary = {
        "attempts": attempts,
        "elapsed_seconds": round(elapsed_sec, 3),
        "stage2_raw_feasible_count": len(raw_cands),
        "unique_5mm_layouts_count": len(unique_l2),
        "yield_per_100_attempts": round(100.0 * len(unique_l2) / max(1, attempts), 2),
        "numerical_noncoincident_unique_count": len(noncoinc_cands),
        "full_path_pass_count": len(full_path_survivors),
        "full_t01_nondeg_pass_count": len(full_t01_survivors),
        "crowding_site_counts": crowding_counts,
        "stage_failure_counts": reason_counts,
    }

    # Proposal 1 local repair arm on top_k unique candidates
    t_rep = time.perf_counter()
    repair_pool_scored.sort(key=lambda item: item[0])
    chosen_for_repair = [item[1] for item in repair_pool_scored[:repair_top_k]]
    repair_reports = [
        apply_proposal1_local_repair(task, c, max_evals=16, seed=seed + idx)
        for idx, c in enumerate(chosen_for_repair)
    ]
    repaired_elapsed = time.perf_counter() - t_rep

    repaired_cands = [r["repaired_candidate"] for r in repair_reports if r["after_stage_passed"]]
    repaired_nondeg_cands = [r["repaired_candidate"] for r in repair_reports if r["after_nondeg_continuous"]]
    promoted_count = sum(1 for r in repair_reports if r["promoted_to_nondeg"])

    # Combine survivors after repair with any other untouched full_t01 survivors
    repair_ids = {c["id"] for c in chosen_for_repair}
    combined_full = list(repaired_cands) + [c for c in full_path_survivors if c["id"] not in repair_ids]
    combined_t01 = list(repaired_nondeg_cands) + [c for c in full_t01_survivors if c["id"] not in repair_ids]
    combined_full_unique = _dedupe_by_l2(combined_full, tol_mm=5.0)
    combined_t01_unique = _dedupe_by_l2(combined_t01, tol_mm=5.0)

    rep_summary = {
        "repaired_candidates_run": len(repair_reports),
        "repair_elapsed_seconds": round(repaired_elapsed, 3),
        "promoted_to_nondeg_count": promoted_count,
        "after_repair_full_path_pass_in_topk": len(repaired_cands),
        "after_repair_t01_nondeg_in_topk": len(repaired_nondeg_cands),
        "combined_full_path_unique_5mm": len(combined_full_unique),
        "combined_t01_nondeg_unique_5mm": len(combined_t01_unique),
        "combined_nondeg_yield_per_100_attempts": round(
            100.0 * len(combined_t01_unique) / max(1, attempts), 2
        ),
        "mean_jdist_before_mm": (
            round(
                sum(r["before_quality"]["min_jdist_mm"] for r in repair_reports) / len(repair_reports),
                2,
            )
            if repair_reports
            else None
        ),
        "mean_jdist_after_mm": (
            round(
                sum(r["after_quality"]["min_jdist_mm"] for r in repair_reports) / len(repair_reports),
                2,
            )
            if repair_reports
            else None
        ),
    }

    return base_summary, rep_summary, full_path_survivors, combined_full_unique


def run_d21_paired_benchmark(
    *,
    root: Path | None = None,
    attempts_per_arm: int = 200,
    repair_top_k: int = 8,
    seed: int = 20261123,
) -> dict[str, Any]:
    """Run equal-budget paired internal-protocol source benchmark across 140 deg & center-keepout tasks (0 CAD)."""
    if root is None:
        root = Path(__file__).resolve().parents[3]
    res_dir = root / "results/folding_wing_topology_kernel"

    g0_data = json.loads((res_dir / "cold_start_G0_upper140_H320.json").read_text(encoding="utf-8"))
    ko_data = json.loads((res_dir / "cold_start_R05_var_keepout_center_H320.json").read_text(encoding="utf-8"))
    task_140 = g0_data["solutions"][0]["task"]
    task_ko = ko_data["solutions"][0]["task"]

    atlas = json.loads((res_dir / "layer1_atlas.json").read_text(encoding="utf-8"))["accepted_roles"]
    role_map = {r["role_graph_id"][:8]: r for r in atlas}

    targets = [
        ("upward_140_H320", "140° upward fold with open cavity (H=320 mm)", task_140),
        ("upward_140_keepout_center_H320", "140° upward fold with central cavity keep-out (H=320 mm)", task_ko),
    ]
    role_specs = [
        ("74a93ffd", "Four-bar linkage (n=4, j=4)"),
        ("92dfdae3", "Six-bar linkage, Configuration I (n=6, j=7)"),
        ("3aed67fe", "Six-bar linkage, Configuration II (n=6, j=7)"),
    ]

    cells: list[dict[str, Any]] = []
    all_survivor_records: list[dict[str, Any]] = []

    for task_tag, task_zh, task in targets:
        t_cache = prepare_historical_task_cache(task)
        for prefix, topo_zh in role_specs:
            role = role_map[prefix]

            # Arm A: original LP constructor
            rng_a = np.random.default_rng([seed, int(prefix, 16), 101])
            t0_a = time.perf_counter()
            raw_a: list[dict[str, Any]] = []
            reasons_a: dict[str, int] = {}
            crowd_a: dict[str, int] = {}
            for idx in range(attempts_per_arm):
                cand, reason, snap = run_original_candidate_with_snapshot(
                    task, role, rng=rng_a, task_cache=t_cache, mode=idx % 3
                )
                reasons_a[reason] = reasons_a.get(reason, 0) + 1
                if cand is not None:
                    raw_a.append(cand)
                    cs = snap["stage1_two_pose"].get("crowding_site", "NONE")
                    crowd_a[cs] = crowd_a.get(cs, 0) + 1
            el_a = time.perf_counter() - t0_a
            sum_a, rep_a, surv_a, comb_a = _summarize_arm(
                task, role, attempts_per_arm, raw_a, reasons_a, crowd_a, el_a, repair_top_k, seed + 1000
            )

            # Arm B: Proposal 3 (dispersed domain + startup velocity normal)
            rng_b = np.random.default_rng([seed, int(prefix, 16), 202])
            t0_b = time.perf_counter()
            raw_b: list[dict[str, Any]] = []
            reasons_b: dict[str, int] = {}
            crowd_b: dict[str, int] = {}
            for idx in range(attempts_per_arm):
                cand, reason, snap = _historical_proposal3_candidate(
                    task, role, rng=rng_b, task_cache=t_cache, mode=idx % 3
                )
                reasons_b[reason] = reasons_b.get(reason, 0) + 1
                if cand is not None:
                    raw_b.append(cand)
                    cs = snap["stage1_two_pose"].get("crowding_site", "NONE")
                    crowd_b[cs] = crowd_b.get(cs, 0) + 1
            el_b = time.perf_counter() - t0_b
            sum_b, rep_b, surv_b, comb_b = _summarize_arm(
                task, role, attempts_per_arm, raw_b, reasons_b, crowd_b, el_b, repair_top_k, seed + 2000
            )

            for c in comb_a:
                cc = copy.deepcopy(c)
                cc["_census_source"] = f"paired_armA_{task_tag}_{prefix}"
                all_survivor_records.append(cc)
            for c in comb_b:
                cc = copy.deepcopy(c)
                cc["_census_source"] = f"paired_armB_{task_tag}_{prefix}"
                all_survivor_records.append(cc)

            cells.append(
                {
                    "task_tag": task_tag,
                    "task_label_zh": task_zh,
                    "role_prefix": prefix,
                    "role_graph_id": role["role_graph_id"],
                    "topology_label_zh": topo_zh,
                    "body_count": role["body_count"],
                    "joint_count": role["joint_count"],
                    "arm_a_original_lp": sum_a,
                    "arm_a_plus_proposal1": rep_a,
                    "arm_b_proposal3": sum_b,
                    "arm_b_plus_proposal1": rep_b,
                }
            )

    return {
        "schema": "Census_PAIRED_SOURCE_BENCHMARK_V1",
        "cad_starts": 0,
        "attempts_per_arm": attempts_per_arm,
        "repair_top_k": repair_top_k,
        "seed": seed,
        "cells": cells,
        "all_survivor_records": all_survivor_records,
    }
