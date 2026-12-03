"""internal-protocol exact planar quasi-static equilibrium, joint reaction force & tiered drive selection (0 CAD).

Solves the deterministic transpose equilibrium square system J_vel^T * x = b_stat
in SI units (meters) under external resisting moment M_ext_z = -copysign(1.0, target_deg) N*m
acting on the moving wing W. Joint reaction forces F_k (N) and velocity matrix condition
number kappa diverge naturally (O(1/d)) whenever short-link crowding, collinear cut-hugging
bundles, or needle-thin plates appear, eliminating any need for arbitrary mm/deg cutoffs.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

import numpy as np

from spatial_folding_wing.unit_moment.evaluation import angle_series

TIER_ORDER = ("FIXED_WING_G", "MOVING_WING_W", "FLOATING_INTERNAL")


def classify_revolute_joint_tier(pair: list[str] | tuple[str, str]) -> str:
    """Classify a revolute joint into Tier 1 (FIXED_WING_G), Tier 2 (MOVING_WING_W), or Tier 3."""
    if "G" in pair:
        return "FIXED_WING_G"
    if "W" in pair:
        return "MOVING_WING_W"
    return "FLOATING_INTERNAL"


def _statics_load_score(drive_entry: dict[str, Any]) -> float:
    kappa = max(1.0, float(drive_entry["path_peak_kappa"]))
    f_max = max(1.0, float(drive_entry["path_peak_joint_reaction_N"]))
    t_max = max(0.0, float(drive_entry["path_peak_unit_torque_Nm"]))
    return float(math.log10(kappa) + math.log10(f_max) + 0.6 * math.log10(1.0 + t_max))


def solve_pose_statics(
    adapter: Any,
    initial_joints: dict[str, np.ndarray],
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    drive_pair: list[str] | tuple[str, str],
    target_fold_angle_deg: float,
    *,
    scale_mm: float | None = None,
) -> dict[str, Any]:
    """Solve exact 3(n-1) x (2j+1) velocity and transpose quasi-static equilibrium at one pose."""
    bodies = [b for b in adapter.bodies if b != "G"]
    slot = {b: 3 * i for i, b in enumerate(bodies)}
    if "W" not in slot:
        return {"resolved": False, "error": "MISSING_WING_BODY_W"}

    try:
        points_mm = np.asarray(list(initial_joints.values()), dtype=float)
        if scale_mm is None:
            scale_mm = float(np.max(np.linalg.norm(points_mm[:, None] - points_mm[None, :], axis=2)))
        if not math.isfinite(scale_mm) or scale_mm <= 1e-9:
            return {"resolved": False, "error": "INVALID_GEOMETRY_SCALE"}

        centers_mm = {
            b: np.mean([np.asarray(initial_joints[j], dtype=float) for j in adapter.owner_joints[b]], axis=0)
            for b in bodies
        }

        n_dof = 3 * len(bodies)
        rows_si: list[np.ndarray] = []
        rows_scaled: list[np.ndarray] = []
        joint_ids: list[str] = []

        for j_idx, (a, b) in enumerate(adapter.pairs):
            common = set(adapter.owner_joints[a]) & set(adapter.owner_joints[b])
            if len(common) != 1:
                return {"resolved": False, "error": "ONE_POINT_R_PER_BODY_PAIR_REQUIRED"}
            joint = next(iter(common))
            joint_ids.append(f"J{j_idx + 1}")
            blk_si = np.zeros((2, n_dof), dtype=float)
            blk_sc = np.zeros((2, n_dof), dtype=float)
            for owner, sign in ((a, 1.0), (b, -1.0)):
                if owner == "G":
                    continue
                i = slot[owner]
                rot = np.asarray(poses[owner][0], dtype=float)
                rad_mm = rot @ (np.asarray(initial_joints[joint], dtype=float) - centers_mm[owner])
                rad_m = rad_mm / 1000.0
                rad_sc = rad_mm / scale_mm
                blk_si[:, i : i + 2] += sign * np.eye(2)
                blk_si[:, i + 2] += sign * np.array([-rad_m[1], rad_m[0]], dtype=float)
                blk_sc[:, i : i + 2] += sign * np.eye(2)
                blk_sc[:, i + 2] += sign * np.array([-rad_sc[1], rad_sc[0]], dtype=float)
            rows_si.extend(blk_si)
            rows_scaled.extend(blk_sc)

        if frozenset(drive_pair) not in map(frozenset, adapter.pairs):
            return {"resolved": False, "error": "DRIVE_IS_NOT_A_REVOLUTE_JOINT"}
        drv = np.zeros(n_dof, dtype=float)
        for body, sign in zip(drive_pair, (-1.0, 1.0)):
            if body != "G":
                drv[slot[body] + 2] += sign
        if not np.any(drv):
            return {"resolved": False, "error": "INVALID_DRIVE_PAIR"}

        rows_si.append(drv)
        rows_scaled.append(drv)

        j_si = np.asarray(rows_si, dtype=float)
        j_sc = np.asarray(rows_scaled, dtype=float)
        if j_si.shape[0] != n_dof or j_si.shape[1] != n_dof:
            return {"resolved": False, "error": f"NON_SQUARE_SYSTEM:{j_si.shape}"}

        # Scaled velocity solution for scale-invariant condition number kappa and dtheta/dphi
        rhs_vel = np.zeros(n_dof, dtype=float)
        rhs_vel[-1] = 1.0
        sol_vel, _, rank_sc, singular_sc = np.linalg.lstsq(j_sc, rhs_vel, rcond=None)
        vel_res = float(np.max(np.abs(j_sc @ sol_vel - rhs_vel)))
        if rank_sc < n_dof or vel_res > 1e-6 or len(singular_sc) < n_dof or singular_sc[-1] <= 1e-14:
            return {"resolved": False, "error": "VELOCITY_EVALUATION_UNRESOLVED",
                    "matrix_rank": int(rank_sc), "matrix_size": n_dof,
                    "minimum_scaled_singular_value": float(singular_sc[-1]),
                    "velocity_residual": vel_res}
        kappa = float(singular_sc[0] / singular_sc[-1])
        dtheta_dphi = float(sol_vel[slot["W"] + 2])

        # Exact SI transpose equilibrium: J_vel^T * x = b_stat under external resisting moment
        ext_moment_z = -math.copysign(1.0, float(target_fold_angle_deg) if target_fold_angle_deg != 0.0 else 1.0)
        rhs_stat = np.zeros(n_dof, dtype=float)
        rhs_stat[slot["W"] + 2] = -ext_moment_z

        sol_stat = np.linalg.solve(j_si.T, rhs_stat)
        eq_res = float(np.max(np.abs(j_si.T @ sol_stat - rhs_stat)))
        if not math.isfinite(eq_res) or eq_res > 1e-6:
            return {"resolved": False, "error": "STATICS_EQUILIBRIUM_RESIDUAL_EXCEEDED"}

        tau_signed = float(sol_stat[-1])
        tau_abs = abs(tau_signed)
        vw_err = abs(tau_signed - (-ext_moment_z * dtheta_dphi))
        if vw_err > 1e-6 * max(1., tau_abs):
            return {"resolved": False, "error": "VIRTUAL_WORK_RESIDUAL_EXCEEDED",
                    "virtual_work_check_err": vw_err}
        if not math.isfinite(tau_abs) or not math.isfinite(kappa):
            return {"resolved": False, "error": "NONFINITE_MECHANICS"}

        reactions_xy = sol_stat[:-1].reshape(-1, 2)
        reaction_norms = [float(np.linalg.norm(reactions_xy[k])) for k in range(len(reactions_xy))]
        if not all(math.isfinite(fn) for fn in reaction_norms):
            return {"resolved": False, "error": "NONFINITE_JOINT_REACTION"}

        max_idx = int(np.argmax(reaction_norms))
        return {
            "resolved": True,
            "error": None,
            "dtheta_dphi": dtheta_dphi,
            "signed_input_torque_Nm": tau_signed,
            "input_torque_Nm": float(tau_abs),
            "velocity_condition_number": float(kappa),
            "equilibrium_residual": eq_res,
            "velocity_residual": vel_res,
            "matrix_rank": int(rank_sc),
            "matrix_size": n_dof,
            "minimum_scaled_singular_value": float(singular_sc[-1]),
            "joint_reaction_vectors_N": {jid: v.tolist() for jid,v in zip(joint_ids,reactions_xy)},
            "virtual_work_check_err": float(vw_err),
            "max_joint_reaction_N": float(reaction_norms[max_idx]),
            "max_reaction_joint_id": joint_ids[max_idx],
            "joint_reactions_N": {jid: float(val) for jid, val in zip(joint_ids, reaction_norms)},
        }
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"resolved": False, "error": str(exc) or type(exc).__name__}


def evaluate_path_mechanics(
    adapter: Any,
    built: dict[str, Any],
    frames: list[dict[str, Any]],
    drive_pair: list[str] | tuple[str, str],
    task: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate strict monotonicity, peak kappa, peak unit-load torque, and peak joint reaction."""
    pair = [str(drive_pair[0]), str(drive_pair[1])]
    j_idx = next(
        (i for i, p in enumerate(adapter.pairs) if tuple(p) == tuple(pair) or tuple(reversed(p)) == tuple(pair)),
        None,
    )
    joint_id = f"J{j_idx + 1}" if j_idx is not None else "J?"
    tier = classify_revolute_joint_tier(pair)
    target_deg = float(task["target_fold_angle_deg"])
    initial_joints = built["initial_joints"]

    phi = angle_series(frames, pair)
    dphi = np.diff(phi)
    delta_deg = float(math.degrees(float(phi[-1] - phi[0])))
    has_stall = bool(len(dphi) == 0 or np.any(np.abs(dphi) < 1e-12))
    strict_monotone = bool(len(dphi) > 0 and (np.all(dphi > 1e-9) or np.all(dphi < -1e-9)))
    stroke_ok = bool(1e-3 <= abs(delta_deg) < 359.0)
    monotone_pass = bool((not has_stall) and strict_monotone and stroke_ok)

    pose_kappas: list[float] = []
    pose_torques: list[float] = []
    pose_reactions: list[float] = []
    pose_worst_jids: list[str] = []
    pose_angles: list[float] = []

    all_resolved = True
    fail_reason: str | None = None
    for f in frames:
        res = solve_pose_statics(adapter, initial_joints, f["poses"], pair, target_deg)
        if not res["resolved"]:
            all_resolved = False
            fail_reason = res["error"] or "STATICS_UNRESOLVED"
            break
        pose_kappas.append(float(res["velocity_condition_number"]))
        pose_torques.append(float(res["input_torque_Nm"]))
        pose_reactions.append(float(res["max_joint_reaction_N"]))
        pose_worst_jids.append(str(res["max_reaction_joint_id"]))
        pose_angles.append(float(f["angle_deg"]))

    passable = bool(monotone_pass and all_resolved and bool(pose_kappas))
    if not passable and fail_reason is None:
        if has_stall:
            fail_reason = "UNRESOLVED_INPUT_INCREMENT"
        elif not stroke_ok:
            fail_reason = "ZERO_OR_FULL_CYCLE_STROKE"
        else:
            fail_reason = "NON_MONOTONE_INPUT"

    if all_resolved and pose_kappas:
        idx_r = int(np.argmax(pose_reactions))
        idx_k = int(np.argmax(pose_kappas))
        peak_kappa = float(pose_kappas[idx_k])
        peak_torque = float(max(pose_torques))
        peak_reaction = float(pose_reactions[idx_r])
        med_reaction = float(median(pose_reactions))
        worst_jid = pose_worst_jids[idx_r]
        worst_r_ang = pose_angles[idx_r]
        worst_k_ang = pose_angles[idx_k]
    else:
        peak_kappa = None
        peak_torque = None
        peak_reaction = None
        med_reaction = None
        worst_jid = None
        worst_r_ang = None
        worst_k_ang = None

    return {
        "joint_id": joint_id,
        "drive_joint": joint_id,
        "drive_pair": pair,
        "tier": tier,
        "monotone_pass": monotone_pass,
        "all_poses_resolved": all_resolved,
        "passable": passable,
        "delta_deg": delta_deg,
        "path_peak_kappa": peak_kappa,
        "max_condition_number": peak_kappa,
        "path_peak_unit_torque_Nm": peak_torque,
        "path_peak_joint_reaction_N": peak_reaction,
        "median_joint_reaction_N": med_reaction,
        "worst_reaction_joint_id": worst_jid,
        "worst_reaction_angle_deg": worst_r_ang,
        "worst_kappa_angle_deg": worst_k_ang,
        "failure_reason": fail_reason,
    }


def select_best_tiered_drive(
    adapter: Any,
    built: dict[str, Any],
    frames: list[dict[str, Any]],
    task: dict[str, Any],
    *,
    allow_tier2_wing_drive: bool = True,
) -> dict[str, Any]:
    """Evaluate all 4/7/10 joints and select best drive under internal-protocol priority (Tier 1 G > Tier 2 W)."""
    all_drives = [evaluate_path_mechanics(adapter, built, frames, pair, task) for pair in adapter.pairs]

    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in TIER_ORDER}
    for d in all_drives:
        if d["passable"]:
            by_tier[d["tier"]].append(d)

    for t in TIER_ORDER:
        by_tier[t].sort(key=_statics_load_score)

    best_t1 = by_tier["FIXED_WING_G"][0] if by_tier["FIXED_WING_G"] else None
    best_t2 = by_tier["MOVING_WING_W"][0] if by_tier["MOVING_WING_W"] else None
    t12_pool = by_tier["FIXED_WING_G"] + (by_tier["MOVING_WING_W"] if allow_tier2_wing_drive else [])
    best_t12 = min(t12_pool, key=_statics_load_score) if t12_pool else None

    if best_t1 is not None:
        chosen = best_t1
        rescued = False
    elif allow_tier2_wing_drive and best_t2 is not None:
        chosen = best_t2
        rescued = True
    else:
        chosen = None
        rescued = False

    def _pct_red(cand: dict[str, Any] | None, base: dict[str, Any] | None, key: str) -> float | None:
        if cand is None or base is None:
            return None
        b = float(base[key])
        if b <= 1e-12:
            return None
        return float((b - float(cand[key])) / b * 100.0)

    return {
        "chosen_drive": chosen,
        "tier2_rescued_tier1_deadpoint": rescued,
        "best_tier1_drive": best_t1,
        "best_tier2_drive": best_t2,
        "best_tier12_by_mechanics": best_t12,
        "tier1_drives": by_tier["FIXED_WING_G"],
        "tier2_drives": by_tier["MOVING_WING_W"],
        "tier3_isolated_drives": by_tier["FLOATING_INTERNAL"],
        "tier2_torque_reduction_pct": _pct_red(best_t2, best_t1, "path_peak_unit_torque_Nm"),
        "tier2_reaction_reduction_pct": _pct_red(best_t2, best_t1, "path_peak_joint_reaction_N"),
        "all_drives": all_drives,
    }
