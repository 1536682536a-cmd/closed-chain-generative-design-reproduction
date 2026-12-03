"""Layer 2 cold-start topology-to-dimension & cut-interval constructor (internal-protocol, 0 CAD).

Integrates:
1. Unbiased task-level uniform non-colliding terminal wing translation (T_W) grid over
   the wing/cavity feasible domain (no p_seam_top pseudo-pivot anchoring);
2. Two-position closed-chain interior analytic-center solver (Phase-I L-BFGS-B feasibility
   + Phase-II damped Newton log-barrier center with gentle least-squares anchor pull;
   completely free of linprog boundary-extreme bias);
3. Exact affine cut-interval intersection across initial and terminal poses;
4. Purely numerical zero-length/coincidence guards + tiered quasi-static equilibrium &
   velocity-ratio evaluation (Tier 1 FIXED_WING_G > Tier 2 MOVING_WING_W).
"""

from __future__ import annotations

import copy
import itertools
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from spatial_folding_wing.conditioned_synthesis_v40.cuts import collision_cells, subtract
from spatial_folding_wing.dual_route.storage import identity, task_key
from spatial_folding_wing.ideal_planar_v38.model import (
    ACCEPTED,
    geometry,
    initial_geometry,
    ray_ray_gap,
    segment_gap,
    segment_ray_gap,
    validate,
)

from .historical_geometry import check_task_geometry_kernel, static_screen_kernel
from .mechanics_eval import solve_pose_statics


def _rotation(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=float)


def _skin_affine_coefficients(
    task: dict[str, Any], s: float, poses: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (skin_base, skin_slope) arrays of shape (4, 2, 2) affine in x0_mm."""
    skins_0, _, _, _ = geometry(task, {"x0_mm": 0.0, "s": s})
    skins_1, _, _, _ = geometry(task, {"x0_mm": 1.0, "s": s})
    bases, slopes = [], []
    for sk0, sk1 in zip(skins_0, skins_1):
        p0 = np.asarray(sk0["points"], dtype=float)
        p1 = np.asarray(sk1["points"], dtype=float)
        R, T = poses[sk0["owner"]]
        bases.append(p0 @ R.T + T)
        slopes.append((p1 - p0) @ R.T)
    return np.stack(bases, axis=0), np.stack(slopes, axis=0)


def intersect_feasible_x0_intervals(
    task: dict[str, Any],
    spec: dict[str, Any],
    terminal_poses: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Analytically intersect owner-side bounds and initial/terminal collision-free x0 cells."""
    adapter, built = initial_geometry(task, spec)
    p = built["initial_joints"]
    s = float(spec["cut"]["s"])
    tol = float(task["sampling"]["tolerance_mm"])
    lo, hi = map(float, task["cut_bounds"]["x0_mm"])

    g_max = max(float(p[j][0] + s * (p[j][1] - 150.0)) for j in adapter.owner_joints["G"])
    w_min = min(float(p[j][0] + s * (p[j][1] - 150.0)) for j in adapter.owner_joints["W"])
    owner_lo = max(lo, g_max + max(tol * 2.0, 1e-4))
    owner_hi = min(hi, w_min - max(tol * 2.0, 1e-4))
    if owner_lo >= owner_hi:
        return [], {"owner_interval": [], "excluded_cells": 0}

    intervals: list[tuple[float, float]] = [(owner_lo, owner_hi)]
    poses_0 = {b: (np.eye(2), np.zeros(2)) for b in adapter.bodies}
    excluded_cells = 0

    for pose_name, poses in (("initial", poses_0), ("terminal", terminal_poses)):
        skin_base, skin_slope = _skin_affine_coefficients(task, s, poses)
        rods = []
        for m in built["members"]:
            R, T = poses[m["owner"]]
            rods.append(np.asarray(m["points"], dtype=float) @ R.T + T)

        for rod_pts in rods:
            rod_affine = np.stack([rod_pts, np.zeros((2, 2))], axis=1)
            for s_idx in range(len(skin_base)):
                skin_affine = np.stack([skin_base[s_idx], skin_slope[s_idx]], axis=1)
                bad = collision_cells(rod_affine, skin_affine, owner_lo, owner_hi)
                if bad:
                    excluded_cells += len(bad)
                    intervals = subtract(intervals, bad)
                    if not intervals:
                        return [], {
                            "owner_interval": [owner_lo, owner_hi],
                            "excluded_cells": excluded_cells,
                            "exhausted_at": pose_name,
                        }

        if pose_name == "terminal":
            g_indices = [i for i, sk in enumerate(built["skins"]) if sk["owner"] == "G"]
            w_indices = [i for i, sk in enumerate(built["skins"]) if sk["owner"] == "W"]
            for gi in g_indices:
                g_aff = np.stack([skin_base[gi], skin_slope[gi]], axis=1)
                for wi in w_indices:
                    w_aff = np.stack([skin_base[wi], skin_slope[wi]], axis=1)
                    bad = collision_cells(g_aff, w_aff, owner_lo, owner_hi)
                    if bad:
                        excluded_cells += len(bad)
                        intervals = subtract(intervals, bad)
                        if not intervals:
                            return [], {
                                "owner_interval": [owner_lo, owner_hi],
                                "excluded_cells": excluded_cells,
                                "exhausted_at": "terminal_skin_skin",
                            }

    return intervals, {
        "owner_interval": [float(owner_lo), float(owner_hi)],
        "excluded_cells": excluded_cells,
        "surviving_intervals": [[float(a), float(b)] for a, b in intervals],
        "total_width_mm": float(sum(b - a for a, b in intervals)),
    }


def _tw_noncolliding(
    T: np.ndarray,
    R: np.ndarray,
    g_segs: list[np.ndarray],
    w_segs: list[np.ndarray],
    g_rays: list[tuple[np.ndarray, np.ndarray]],
    w_rays: list[tuple[np.ndarray, np.ndarray]],
    gap_tol: float,
) -> bool:
    w_s = [sk @ R.T + T for sk in w_segs]
    w_r = [(R @ o + T, R @ d) for o, d in w_rays]
    if not all(
        segment_gap(gs, ws) > gap_tol and segment_ray_gap(gs, *wr) > gap_tol
        for gs in g_segs
        for ws in w_s
        for wr in w_r
    ):
        return False
    if not all(
        segment_ray_gap(ws, *gr) > gap_tol and ray_ray_gap(*gr, *wr) > gap_tol
        for gr in g_rays
        for ws in w_s
        for wr in w_r
    ):
        return False
    return True


def prepare_task_cache(task: dict[str, Any]) -> dict[str, Any]:
    """Precompute task convex hulls and unbiased uniform collision-free T_W map (0 CAD)."""
    validate(task)
    H = float(task["aircraft"]["H"])
    tol = float(task["sampling"]["tolerance_mm"])
    gap_tol = max(tol * 100.0, 1e-4)
    s_mid = float(np.mean(task["cut_bounds"]["s"]))
    x_mid = float(np.mean(task["cut_bounds"]["x0_mm"]))
    skins, rays, _, _ = geometry(task, {"x0_mm": x_mid, "s": s_mid})
    target_deg = float(task["target_fold_angle_deg"])
    fold_sign = 1.0 if target_deg >= 0.0 else -1.0
    th = math.radians(target_deg)
    R = _rotation(th)

    # Unbiased reference: align rotated wing centroid to cavity centroid (never seam vertex)
    c_cav = np.mean(np.concatenate([np.asarray(sk["points"], dtype=float) for sk in skins]), axis=0)
    c_w = np.mean(
        np.concatenate([np.asarray(sk["points"], dtype=float) for sk in skins if sk["owner"] == "W"]),
        axis=0,
    )
    tw_ref = c_cav - R @ c_w

    g_segs = [np.asarray(sk["points"], dtype=float) for sk in skins if sk["owner"] == "G"]
    w_segs = [np.asarray(sk["points"], dtype=float) for sk in skins if sk["owner"] == "W"]
    g_rays = [(np.asarray(r["origin"], dtype=float), np.asarray(r["direction"], dtype=float)) for r in rays if r["owner"] == "G"]
    w_rays = [(np.asarray(r["origin"], dtype=float), np.asarray(r["direction"], dtype=float)) for r in rays if r["owner"] == "W"]

    ox_grid = np.linspace(-1.15 * H, 1.15 * H, 44)
    oy_grid = np.linspace(-1.15 * H, 1.45 * H, 44) if fold_sign >= 0.0 else np.linspace(-1.45 * H, 1.15 * H, 44)
    half_ox = float((ox_grid[1] - ox_grid[0]) * 0.5)
    half_oy = float((oy_grid[1] - oy_grid[0]) * 0.5)

    z_g = np.mean(np.asarray(task["installation_center_zones"]["G"], dtype=float), axis=0)
    z_w = np.mean(np.asarray(task["installation_center_zones"]["W"], dtype=float), axis=0)
    grid_n = len(ox_grid)
    valid_grid = np.zeros((grid_n, grid_n), dtype=bool)
    reach_grid = np.zeros((grid_n, grid_n), dtype=bool)
    tw_uniform_cells: list[tuple[np.ndarray, float, float]] = []
    for i_x, ox in enumerate(ox_grid):
        for j_y, oy in enumerate(oy_grid):
            T = tw_ref + np.array([float(ox), float(oy)], dtype=float)
            if _tw_noncolliding(T, R, g_segs, w_segs, g_rays, w_rays, gap_tol):
                valid_grid[i_x, j_y] = True
                tw_uniform_cells.append((T, float(ox), float(oy)))
                if float(np.linalg.norm((R @ z_w + T) - z_g)) <= 1.65 * H:
                    reach_grid[i_x, j_y] = True

    tw_boxes: list[tuple[np.ndarray, float, float, float, float]] = []
    for i_x in range(grid_n):
        for j_y in range(grid_n):
            if not (reach_grid[i_x, j_y] if np.any(reach_grid) else valid_grid[i_x, j_y]):
                continue
            i0, i1, j0, j1 = i_x, i_x, j_y, j_y
            while True:
                grew = False
                if i0 > 0 and np.all(valid_grid[i0 - 1, j0 : j1 + 1]):
                    i0 -= 1
                    grew = True
                if i1 < grid_n - 1 and np.all(valid_grid[i1 + 1, j0 : j1 + 1]):
                    i1 += 1
                    grew = True
                if j0 > 0 and np.all(valid_grid[i0 : i1 + 1, j0 - 1]):
                    j0 -= 1
                    grew = True
                if j1 < grid_n - 1 and np.all(valid_grid[i0 : i1 + 1, j1 + 1]):
                    j1 += 1
                    grew = True
                if not grew:
                    break
            x_lo = float(tw_ref[0] + ox_grid[i0])
            x_hi = float(tw_ref[0] + ox_grid[i1])
            y_lo = float(tw_ref[1] + oy_grid[j0])
            y_hi = float(tw_ref[1] + oy_grid[j1])
            if x_hi - x_lo < 1e-3:
                x_lo -= 0.4 * (2.0 * half_ox)
                x_hi += 0.4 * (2.0 * half_ox)
            if y_hi - y_lo < 1e-3:
                y_lo -= 0.4 * (2.0 * half_oy)
                y_hi += 0.4 * (2.0 * half_oy)
            t_seed = np.array([float(tw_ref[0] + ox_grid[i_x]), float(tw_ref[1] + oy_grid[j_y])], dtype=float)
            tw_boxes.append((t_seed, x_lo, x_hi, y_lo, y_hi))

    y_g_top = max(float(sk[:, 1].max()) for sk in g_segs)
    y_g_bot = min(float(sk[:, 1].min()) for sk in g_segs)

    hull = ConvexHull(np.concatenate([sk["points"] for sk in skins])).equations
    zone_hulls = {
        owner: ConvexHull(np.asarray(task["installation_center_zones"][owner], dtype=float)).equations
        for owner in ("G", "W")
    }

    # Natural partition by terminal wing centroid relative to cavity (no seam-vertex bias)
    tw_interior = [t for t, ox, oy in tw_uniform_cells if ox <= 0.1 * H and abs(oy) <= 0.65 * H]
    tw_exterior = [t for t, ox, oy in tw_uniform_cells if ox > 0.1 * H or abs(oy) > 0.65 * H]
    all_t = [t for t, _, _ in tw_uniform_cells]

    return {
        "H": H,
        "gap_tol": gap_tol,
        "fold_sign": fold_sign,
        "target_rad": th,
        "tw_ref": tw_ref,
        "y_g_top": y_g_top,
        "y_g_bot": y_g_bot,
        "tw_cell_half_dx": half_ox,
        "tw_cell_half_dy": half_oy,
        "g_segs": g_segs,
        "w_segs": w_segs,
        "g_rays": g_rays,
        "w_rays": w_rays,
        "hull": hull,
        "zone_hulls": zone_hulls,
        "tw_uniform_cells": tw_uniform_cells,
        "tw_boxes": tw_boxes,
        "valid_tw": tw_uniform_cells,
        "tw_mode0": tw_interior or all_t,
        "tw_mode1": tw_exterior or all_t,
        "tw_mode2": all_t,
    }


def _sample_mode_anchor_targets(
    task: dict[str, Any],
    pairs: list[list[str]],
    mode: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample unbiased dispersed anchor targets inside G, W, and cavity zones."""
    del mode
    g_pts = np.asarray(task["installation_center_zones"]["G"], dtype=float)
    w_pts = np.asarray(task["installation_center_zones"]["W"], dtype=float)
    x0_mid = float(np.mean(task["cut_bounds"]["x0_mm"]))
    s_mid = float(np.mean(task["cut_bounds"]["s"]))
    num_tol = max(float(task["sampling"]["tolerance_mm"]) * 100.0, 1e-4)

    boxes = task.get("internal_keepout_boxes") or []
    corridor = int(rng.integers(4)) if boxes else 0

    def pick(pts: np.ndarray, side: str | None) -> np.ndarray:
        xmin, ymin = pts.min(axis=0)
        xmax, ymax = pts.max(axis=0)
        xlo, xhi = float(xmin), float(xmax)
        ylo, yhi = float(ymin), float(ymax)
        if boxes and corridor == 1 and float(boxes[0]["ymax"]) + num_tol < yhi:
            ylo = float(boxes[0]["ymax"]) + num_tol
        elif boxes and corridor == 2 and float(boxes[0]["ymin"]) - num_tol > ylo:
            yhi = float(boxes[0]["ymin"]) - num_tol
        elif boxes and corridor == 3 and float(boxes[0]["xmax"]) + num_tol < xhi:
            xlo = float(boxes[0]["xmax"]) + num_tol
        for _ in range(48):
            x = float(rng.uniform(xlo, max(xlo + num_tol, xhi)))
            y = float(rng.uniform(ylo, max(ylo + num_tol, yhi)))
            if side == "G" and x + s_mid * (y - 150.0) - x0_mid >= -num_tol:
                continue
            if side == "W" and x + s_mid * (y - 150.0) - x0_mid <= num_tol:
                continue
            if any(
                float(b["xmin"]) - num_tol <= x <= float(b["xmax"]) + num_tol
                and float(b["ymin"]) - num_tol <= y <= float(b["ymax"]) + num_tol
                for b in boxes
            ):
                continue
            return np.array([x, y], dtype=float)
        return np.array([0.5 * (xlo + xhi), 0.5 * (ylo + yhi)], dtype=float)

    refs = []
    all_pts = np.vstack([g_pts, w_pts])
    for pair in pairs:
        if "G" in pair:
            refs.append(pick(g_pts, "G"))
        elif "W" in pair:
            refs.append(pick(w_pts, "W"))
        else:
            refs.append(pick(all_pts, None))
    return np.stack(refs, axis=0)


def solve_two_pose_interior(
    task: dict[str, Any],
    cache: dict[str, Any],
    graph: dict[str, Any],
    angles_rad: dict[str, float],
    s: float,
    tw_target: np.ndarray,
    ref_points: np.ndarray,
    rng: np.random.Generator,
    *,
    tw_box_half_mm: float = 35.0,
    tw_box: tuple[float, float, float, float] | None = None,
    corridor_mode: int = 2,
) -> tuple[dict[str, Any] | None, str]:
    """Solve two-pose closed-chain positions via Phase-I feasibility + Phase-II weighted analytic center (no linprog)."""
    bodies = graph["body_ids"]
    pairs = graph["joint_pairs"]
    moving = [b for b in bodies if b != "G"]
    n_trans = 2 * len(moving)
    sz = n_trans + 1
    w_idx = moving.index("W") * 2
    num_tol = max(float(task["sampling"]["tolerance_mm"]) * 100.0, 1e-4)
    fold_sign = float(cache["fold_sign"])
    y_g_top = float(cache.get("y_g_top", cache["H"]))
    y_g_bot = float(cache.get("y_g_bot", 0.0))

    rotations = {b: _rotation(angles_rad[b]) for b in bodies}
    maps = {b: np.zeros((2, n_trans), dtype=float) for b in bodies}
    for i, b in enumerate(moving):
        maps[b][:, 2 * i : 2 * i + 2] = np.eye(2)

    matrices: list[np.ndarray] = []
    for a, b in pairs:
        diff = rotations[a] - rotations[b]
        if abs(float(np.linalg.det(diff))) < 1e-8:
            return None, "NUMERICAL_EQUAL_END_ROTATIONS"
        matrices.append(np.linalg.solve(diff, maps[b] - maps[a]))

    A_rows: list[np.ndarray] = []
    b_vals: list[float] = []

    def add_hp(mat: np.ndarray, norm: np.ndarray, bound: float, x0_coeff: float = 0.0) -> None:
        row = np.zeros(sz, dtype=float)
        row[:n_trans] = norm @ mat
        row[n_trans] = x0_coeff
        A_rows.append(row)
        b_vals.append(float(bound))

    n_cut_w = rotations["W"] @ np.array([1.0, s], dtype=float)
    y_seam_corner = y_g_top if fold_sign >= 0.0 else y_g_bot
    keepout_boxes = task.get("internal_keepout_boxes") or []
    for idx_j, (pair, mat) in enumerate(zip(pairs, matrices)):
        for nx, ny, h in cache["hull"]:
            add_hp(mat, np.array([nx, ny]), -h)
        for owner in set(pair) & {"G", "W"}:
            for nx, ny, h in cache["zone_hulls"][owner]:
                add_hp(mat, np.array([nx, ny]), -h)
            sign = 1.0 if owner == "G" else -1.0
            add_hp(mat, sign * np.array([1.0, s]), sign * 150.0 * s - num_tol, x0_coeff=-sign)
        if keepout_boxes and idx_j < len(ref_points):
            bx = keepout_boxes[0]
            rx, ry = float(ref_points[idx_j][0]), float(ref_points[idx_j][1])
            faces = [
                (float(bx["xmin"]) - rx, np.array([1.0, 0.0]), float(bx["xmin"]) - num_tol),
                (rx - float(bx["xmax"]), np.array([-1.0, 0.0]), -(float(bx["xmax"]) + num_tol)),
                (float(bx["ymin"]) - ry, np.array([0.0, 1.0]), float(bx["ymin"]) - num_tol),
                (ry - float(bx["ymax"]), np.array([0.0, -1.0]), -(float(bx["ymax"]) + num_tol)),
            ]
            _, f_norm, f_bnd = max(faces, key=lambda item: item[0])
            add_hp(mat, f_norm, f_bnd)
        if corridor_mode in (0, 1):
            a0 = pair[0]
            mat_p1 = rotations[a0] @ mat + maps[a0]
            if "G" not in pair:
                if corridor_mode == 0:
                    if fold_sign >= 0.0:
                        add_hp(mat_p1, np.array([0.0, 1.0]), y_g_top - num_tol)
                    else:
                        add_hp(mat_p1, np.array([0.0, -1.0]), -(y_g_bot + num_tol))
                else:
                    add_hp(mat_p1, np.array([-1.0, 0.0]), (y_seam_corner - 150.0) * s - num_tol, x0_coeff=1.0)
            if "W" not in pair:
                add_hp(mat_p1 - maps["W"], n_cut_w, 150.0 * s - num_tol, x0_coeff=-1.0)

    x0_lo, x0_hi = map(float, task["cut_bounds"]["x0_mm"])
    fixed_x0 = abs(x0_hi - x0_lo) <= 1e-6
    x0_mid = 0.5 * (x0_lo + x0_hi)
    if fixed_x0:
        row_hi = np.zeros(sz, dtype=float)
        row_hi[n_trans] = 1.0
        A_rows.append(row_hi)
        b_vals.append(x0_mid + 1e-3)
        row_lo = np.zeros(sz, dtype=float)
        row_lo[n_trans] = -1.0
        A_rows.append(row_lo)
        b_vals.append(-(x0_mid - 1e-3))
    else:
        row_hi = np.zeros(sz, dtype=float)
        row_hi[n_trans] = 1.0
        A_rows.append(row_hi)
        b_vals.append(x0_hi)
        row_lo = np.zeros(sz, dtype=float)
        row_lo[n_trans] = -1.0
        A_rows.append(row_lo)
        b_vals.append(-x0_lo)

    if tw_box is not None:
        box_bounds = [(float(tw_box[0]), float(tw_box[1])), (float(tw_box[2]), float(tw_box[3]))]
    else:
        box_bounds = [
            (float(tw_target[k] - tw_box_half_mm), float(tw_target[k] + tw_box_half_mm))
            for k in range(2)
        ]
    for k, (lo_k, hi_k) in enumerate(box_bounds):
        r1 = np.zeros(sz, dtype=float)
        r1[w_idx + k] = 1.0
        A_rows.append(r1)
        b_vals.append(hi_k)
        r2 = np.zeros(sz, dtype=float)
        r2[w_idx + k] = -1.0
        A_rows.append(r2)
        b_vals.append(-lo_k)

    A = np.asarray(A_rows, dtype=float)
    b_vec = np.asarray(b_vals, dtype=float)
    norms = np.maximum(1e-9, np.linalg.norm(A, axis=1))
    An = A / norms[:, None]
    bn = b_vec / norms

    # Phase I: push strictly interior via smooth hinge-squared minimization (L-BFGS-B)
    u0 = np.zeros(sz, dtype=float)
    u0[w_idx : w_idx + 2] = tw_target
    u0[n_trans] = x0_mid

    def _phase1_obj(u: np.ndarray) -> tuple[float, np.ndarray]:
        viol = An @ u - bn + 0.5
        pos = np.maximum(0.0, viol)
        val = 0.5 * float(pos @ pos) + 1e-7 * float(u @ u)
        grad = An.T @ pos + 2e-7 * u
        return val, grad

    res = minimize(_phase1_obj, u0, jac=True, method="L-BFGS-B", options={"maxiter": 100})
    u = np.asarray(res.x, dtype=float)
    slack = bn - An @ u
    if not np.all(np.isfinite(u)) or float(np.min(slack)) <= 1e-4:
        return None, "NO_INTERIOR_CLOSURE_SOLUTION"

    # Phase II: Damped Newton weighted log-barrier analytic center + gentle interior least-squares pull
    weights = np.exp(rng.normal(0.0, 0.85, size=len(bn)))
    lam = float(10.0 ** rng.uniform(-4.5, -2.5)) if rng.random() < 0.7 else 0.0
    q_mat = np.zeros((sz, sz), dtype=float)
    q_vec = np.zeros(sz, dtype=float)
    if lam > 0.0:
        for mat, rp in zip(matrices, ref_points):
            m_full = np.zeros((2, sz), dtype=float)
            m_full[:, :n_trans] = mat
            q_mat += lam * (m_full.T @ m_full)
            q_vec += lam * (m_full.T @ rp)
    reg_eye = 1e-6 * np.eye(sz, dtype=float)

    for _ in range(16):
        sl = bn - An @ u
        inv_sl = 1.0 / sl
        grad = An.T @ (weights * inv_sl) + 1e-6 * u + (q_mat @ u - q_vec)
        hess = An.T @ ((weights * inv_sl * inv_sl)[:, None] * An) + q_mat + reg_eye
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        cur_val = float(
            -np.sum(weights * np.log(sl)) + 0.5 * 1e-6 * (u @ u) + 0.5 * (u @ (q_mat @ u)) - (q_vec @ u)
        )
        alpha = 1.0
        accepted = False
        while alpha > 1e-5:
            u_try = u + alpha * step
            sl_try = bn - An @ u_try
            if float(np.min(sl_try)) > 1e-6:
                try_val = float(
                    -np.sum(weights * np.log(sl_try))
                    + 0.5 * 1e-6 * (u_try @ u_try)
                    + 0.5 * (u_try @ (q_mat @ u_try))
                    - (q_vec @ u_try)
                )
                if try_val <= cur_val + 1e-9:
                    u = u_try
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted or float(np.linalg.norm(alpha * step)) < 1e-5:
            break

    z_trans = u[:n_trans]
    x0_val = float(x0_mid if fixed_x0 else u[n_trans])
    x0_val = float(min(max(x0_val, x0_lo), x0_hi))
    points = np.array([m @ z_trans for m in matrices], dtype=float)
    poses = {b: (rotations[b], maps[b] @ z_trans) for b in bodies}
    return {"points": points, "x0_mm": x0_val, "s": s, "poses": poses}, "INTERIOR_SOLVED"


def startup_seam_separating(task: dict[str, Any], spec: dict[str, Any]) -> bool:
    """Instantaneous 0-CAD check at theta=0+ that W separates away from G skins at the cut seam."""
    adapter, built = initial_geometry(task, spec)
    bodies = [b for b in adapter.bodies if b != "G"]
    slot = {b: 3 * i for i, b in enumerate(bodies)}
    init = built["initial_joints"]
    pts = np.asarray(list(init.values()), dtype=float)
    scale = float(np.max(np.linalg.norm(pts[:, None] - pts[None, :], axis=2)))
    if not math.isfinite(scale) or scale <= 0.0:
        return False
    centers = {b: np.mean([init[j] for j in adapter.owner_joints[b]], axis=0) for b in bodies}
    rows, rhs = [], []
    for a, b in adapter.pairs:
        j = next(iter(set(adapter.owner_joints[a]) & set(adapter.owner_joints[b])))
        blk = np.zeros((2, 3 * len(bodies)), dtype=float)
        for owner, sign in ((a, 1.0), (b, -1.0)):
            if owner == "G":
                continue
            idx = slot[owner]
            rad = (init[j] - centers[owner]) / scale
            blk[:, idx : idx + 2] += sign * np.eye(2)
            blk[:, idx + 2] += sign * np.array([-rad[1], rad[0]])
        rows.extend(blk)
        rhs.extend([0.0, 0.0])
    drv = np.zeros(3 * len(bodies), dtype=float)
    drv[slot["W"] + 2] = 1.0
    rows.append(drv)
    rhs.append(1.0)
    sol, _, rank, _ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
    if rank < len(drv):
        return False
    wi = slot["W"]
    v_cw = sol[wi : wi + 2] * scale
    p_top = np.asarray(built["skins"][1]["points"][1], dtype=float)
    p_bot = np.asarray(built["skins"][0]["points"][1], dtype=float)
    sgn = 1.0 if float(task["target_fold_angle_deg"]) >= 0.0 else -1.0
    vt = sgn * (v_cw + np.array([-(p_top[1] - centers["W"][1]), p_top[0] - centers["W"][0]]))
    vb = sgn * (v_cw + np.array([-(p_bot[1] - centers["W"][1]), p_bot[0] - centers["W"][0]]))
    if sgn > 0.0:
        return bool(vt[0] > 0.0 and vt[1] > -0.05 * vt[0] and vb[0] > 0.0)
    return bool(vb[0] > 0.0 and vb[1] < 0.05 * vb[0] and vt[0] > 0.0)


def _min_ternary_angle_deg_pts(
    bodies: list[str], pairs: list[list[str]], pts: np.ndarray
) -> float | None:
    best = float("inf")
    for b in bodies:
        inc = [i for i, p in enumerate(pairs) if b in p]
        if len(inc) < 3:
            continue
        for a, j, c in itertools.combinations(inc, 3):
            tri = (pts[a], pts[j], pts[c])
            for k in range(3):
                v1 = tri[(k + 1) % 3] - tri[k]
                v2 = tri[(k + 2) % 3] - tri[k]
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 <= 1e-9 or n2 <= 1e-9:
                    return 0.0
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))))
                if ang < best:
                    best = ang
    return None if not math.isfinite(best) else float(best)


def construct_cold_start_candidate(
    task: dict[str, Any],
    role_record: dict[str, Any],
    *,
    rng: np.random.Generator,
    task_cache: dict[str, Any] | None = None,
    mode: int = 0,
    min_jdist_floor_mm: float | None = None,
    min_rel_rot_deg: float = 2.0,
    min_ternary_angle_deg: float = 0.0,
    min_all_pair_rot_deg: float = 2.0,
    max_cond: float | None = None,
    allow_tier2_wing_drive: bool = True,
    require_startup_seam: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Synthesize one interior two-pose candidate + cut-interval intersection (internal-protocol, 0 CAD)."""
    del min_jdist_floor_mm, min_ternary_angle_deg
    cache = task_cache if task_cache is not None else prepare_task_cache(task)
    graph = role_record["graph"]
    bodies = graph["body_ids"]
    pairs = graph["joint_pairs"]
    target_rad = cache["target_rad"]
    fold_sign = cache["fold_sign"]
    tol = float(task["sampling"]["tolerance_mm"])
    num_tol = max(100.0 * tol, 1e-3)
    min_rel_rad = math.radians(min_rel_rot_deg)
    min_all_rad = math.radians(min_all_pair_rot_deg)

    tw_pool = cache["tw_uniform_cells"]
    if not tw_pool:
        return None, "NO_VALID_TERMINAL_WING_BOX"

    # Coherent hemisphere link-rotation sampling avoiding multi-link circuit scrambling
    angles_rad = {"G": 0.0, "W": target_rad}
    ok_angles = False
    for _ in range(36):
        mode_a = float(rng.random())
        trial = {"G": 0.0, "W": target_rad}
        for b in bodies:
            if b in ("G", "W"):
                continue
            if mode_a < 0.50:
                ang_deg = fold_sign * float(rng.uniform(15.0, 175.0))
            elif mode_a < 0.85:
                ang_deg = -fold_sign * float(rng.uniform(6.0, 88.0))
            else:
                ang_deg = float(rng.uniform(-168.0, 168.0))
            trial[b] = math.radians(ang_deg)
        adj_ok = all(abs(math.sin(0.5 * (trial[a] - trial[b]))) >= math.sin(0.5 * min_rel_rad) for a, b in pairs)
        all_ok = all(
            abs(math.sin(0.5 * (trial[u] - trial[v]))) >= math.sin(0.5 * min_all_rad)
            for u, v in itertools.combinations(bodies, 2)
        )
        if adj_ok and all_ok:
            angles_rad = trial
            ok_angles = True
            break
    if not ok_angles:
        return None, "NO_NONDEGENERATE_ANGLE_SAMPLE"

    s_lo, s_hi = map(float, task["cut_bounds"]["s"])
    s = s_lo if s_lo == s_hi else float(rng.uniform(s_lo, s_hi))
    tw_boxes = cache.get("tw_boxes") or []
    if tw_boxes:
        t_seed, x_lo, x_hi, y_lo, y_hi = tw_boxes[int(rng.integers(len(tw_boxes)))]
        tw_target = np.asarray(t_seed, dtype=float)
        tw_box_bounds: tuple[float, float, float, float] | None = (x_lo, x_hi, y_lo, y_hi)
    else:
        cell_t = np.asarray(tw_pool[int(rng.integers(len(tw_pool)))][0], dtype=float)
        tw_target = cell_t
        tw_box_bounds = None

    ref_points = _sample_mode_anchor_targets(task, pairs, mode, rng)
    corridor_mode = int(rng.integers(3))
    tw_box_half = max(30.0, cache["tw_cell_half_dx"], cache["tw_cell_half_dy"])
    sol, sol_reason = solve_two_pose_interior(
        task,
        cache,
        graph,
        angles_rad,
        s,
        tw_target,
        ref_points,
        rng,
        tw_box_half_mm=tw_box_half,
        tw_box=tw_box_bounds,
        corridor_mode=corridor_mode,
    )
    if sol is None:
        return None, sol_reason

    if not _tw_noncolliding(
        sol["poses"]["W"][1],
        _rotation(target_rad),
        cache["g_segs"],
        cache["w_segs"],
        cache["g_rays"],
        cache["w_rays"],
        cache["gap_tol"],
    ):
        return None, "TERMINAL_TW_SKIN_COLLISION"

    points = sol["points"]
    min_jdist = float(
        min(np.linalg.norm(points[i] - points[j]) for i in range(len(points)) for j in range(i + 1, len(points)))
    )
    if min_jdist < num_tol:
        return None, "NUMERICAL_COINCIDENT_JOINTS"

    spec = {
        "model_profile": task["model_profile"],
        "family": "enumerated_r_linkage_v13",
        "closure_seconds": 5,
        "graph": copy.deepcopy(graph),
        "joint_positions_mm": points.tolist(),
        "cut": {"x0_mm": sol["x0_mm"], "s": s},
    }

    if not static_screen_kernel(task, spec)["allowed"]:
        return None, "INITIAL_STATIC_SCREEN_REJECTED"

    intervals, cut_meta = intersect_feasible_x0_intervals(task, spec, sol["poses"])
    intervals = [(float(a), float(b)) for a, b in intervals if float(b) - float(a) > max(tol * 2.0, 1e-4)]
    if not intervals:
        return None, "EMPTY_INTERSECTED_CUT_INTERVAL"

    candidates_x0: list[float] = []
    for a, b in sorted(intervals, key=lambda iv: iv[1] - iv[0], reverse=True)[:2]:
        candidates_x0.extend([0.5 * (a + b), 0.25 * a + 0.75 * b, 0.75 * a + 0.25 * b])

    best_cut_choice = None
    best_margin = -float("inf")
    best_tested = None
    for x0_cand in candidates_x0:
        cand_spec = copy.deepcopy(spec)
        cand_spec["cut"] = {"x0_mm": float(x0_cand), "s": s}
        if not static_screen_kernel(task, cand_spec)["allowed"]:
            continue
        _, built = initial_geometry(task, cand_spec)
        built["frames"] = [
            {"angle_deg": 0.0, "poses": {b: (np.eye(2), np.zeros(2)) for b in bodies}},
            {"angle_deg": float(task["target_fold_angle_deg"]), "poses": sol["poses"]},
        ]
        tested = check_task_geometry_kernel(task, cand_spec, built)
        if tested["status"] == ACCEPTED and tested["minimum_sampled_margin_mm"] > best_margin:
            best_margin = float(tested["minimum_sampled_margin_mm"])
            best_cut_choice = cand_spec
            best_tested = tested

    if best_cut_choice is None or best_tested is None:
        return None, "TWO_POSE_NONCONTACT_REJECTED"

    adapter, built = initial_geometry(task, best_cut_choice)
    min_member_len = min(
        float(np.linalg.norm(np.asarray(m["points"][1]) - np.asarray(m["points"][0])))
        for m in built["members"]
    )
    if min_member_len < num_tol:
        return None, "DEGENERATE_ZERO_LENGTH_MEMBER"

    target_deg = float(task["target_fold_angle_deg"])
    poses_0 = {b: (np.eye(2), np.zeros(2)) for b in bodies}
    poses_1 = sol["poses"]
    tier1_drives: list[dict[str, Any]] = []
    tier2_drives: list[dict[str, Any]] = []

    for j_idx, pair in enumerate(pairs):
        if "G" in pair:
            drive_pair = ["G", pair[1] if pair[0] == "G" else pair[0]]
            tier = "FIXED_WING_G"
            rel_delta = math.degrees(angles_rad[drive_pair[1]])
        elif allow_tier2_wing_drive and "W" in pair:
            drive_pair = ["W", pair[1] if pair[0] == "W" else pair[0]]
            tier = "MOVING_WING_W"
            rel_delta = math.degrees(angles_rad[drive_pair[1]] - target_rad)
        else:
            continue

        if abs(rel_delta) < min_rel_rot_deg:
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
            "delta_deg": float(rel_delta),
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
        return None, "NO_WELL_CONDITIONED_CONSISTENT_SIGN_DRIVE"

    seam_sep = startup_seam_separating(task, best_cut_choice)
    if require_startup_seam and not seam_sep:
        return None, "STARTUP_SEAM_PINCH_FILTERED"

    record = {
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
            "source_kind": "Mechanics_INTERIOR_ANALYTIC_CENTER_COLD_START",
            "guidance_mode": mode,
            "cad_starts": 0,
            "drive_tier": chosen_drive["tier"],
            "startup_seam_separating": seam_sep,
            "min_jdist_mm": min_jdist,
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
        },
    }
    return record, "COLD_START_FEASIBLE"


def construct_cold_start_batch(
    task: dict[str, Any],
    roles: list[dict[str, Any]],
    *,
    trials_per_role: int = 36,
    trials_4r_6r: int = 90,
    max_solutions_per_role: int = 3,
    min_jdist_floor_mm: float | None = None,
    min_ternary_angle_deg: float = 0.0,
    min_all_pair_rot_deg: float = 2.0,
    allow_tier2_wing_drive: bool = True,
    seed: int = 20261117,
) -> dict[str, Any]:
    """Batch interior analytic-center cold-start synthesis across roles for one task."""
    del min_jdist_floor_mm, min_ternary_angle_deg
    task_cache = prepare_task_cache(task)
    role_summaries: list[dict[str, Any]] = []
    solutions: list[dict[str, Any]] = []
    reason_totals: dict[str, int] = {}

    for r_idx, role in enumerate(roles):
        rng = np.random.default_rng([seed, int(role["role_graph_id"][:8], 16), r_idx])
        budget = 450 if role["body_count"] == 4 else (trials_4r_6r if role["body_count"] <= 6 else trials_per_role)
        role_sols: list[dict[str, Any]] = []
        role_reasons: dict[str, int] = {}
        for t_idx in range(budget):
            cand, reason = construct_cold_start_candidate(
                task,
                role,
                rng=rng,
                task_cache=task_cache,
                mode=t_idx % 3,
                min_all_pair_rot_deg=min_all_pair_rot_deg,
                allow_tier2_wing_drive=allow_tier2_wing_drive,
            )
            role_reasons[reason] = role_reasons.get(reason, 0) + 1
            reason_totals[reason] = reason_totals.get(reason, 0) + 1
            if cand is not None:
                role_sols.append(cand)
                if len(role_sols) >= max_solutions_per_role:
                    break
        solutions.extend(role_sols)
        g_pts = [
            cand["spec"]["joint_positions_mm"][i]
            for cand in role_sols
            for i, p in enumerate(cand["spec"]["graph"]["joint_pairs"])
            if "G" in p
        ]
        role_summaries.append(
            {
                "role_graph_id": role["role_graph_id"],
                "family_tag": role["family_tag"],
                "chain_name": role["chain_name"],
                "body_count": role["body_count"],
                "deg_G": role["deg_G"],
                "deg_W": role["deg_W"],
                "trials_run": sum(role_reasons.values()),
                "feasible_count": len(role_sols),
                "survived": len(role_sols) > 0,
                "reason_counts": role_reasons,
                "drive_joints_found": sorted({s["drive_joint"] for s in role_sols}),
                "best_min_jdist_mm": max((s["cold_start_diagnostics"]["min_jdist_mm"] for s in role_sols), default=None),
                "best_max_condition": min((s["cold_start_diagnostics"]["max_velocity_condition"] for s in role_sols), default=None),
                "best_max_reaction_N": min((s["cold_start_diagnostics"]["max_joint_reaction_N"] for s in role_sols), default=None),
                "g_joint_y_range_mm": (
                    [float(min(pt[1] for pt in g_pts)), float(max(pt[1] for pt in g_pts))] if g_pts else None
                ),
            }
        )

    return {
        "task_id": task.get("task_id"),
        "task_key": task_key(task),
        "roles_tested": len(roles),
        "roles_survived": sum(1 for r in role_summaries if r["survived"]),
        "total_feasible_candidates": len(solutions),
        "reason_totals": reason_totals,
        "role_summaries": role_summaries,
        "solutions": solutions,
    }
