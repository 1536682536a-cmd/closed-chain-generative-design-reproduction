"""internal-protocol all-joint (4 / 7 / 10 revolute joints) drive monotonicity & virtual-work torque census (0 CAD).

Evaluates every revolute joint in 4-bar (n=4, j=4), 6-bar (n=6, j=7), and 8-bar (n=8, j=10)
closed-chain pose sequences using the exact ``unit_moment.evaluation.velocity_ratio`` Jacobian
without modifying any frozen legacy/legacy/core/core/core code and with CAD_STARTS_ALLOWED = False.

Tiers follow internal-protocol staging:
  1. FIXED_WING_G:     grounded revolute joints connecting G and a moving link (G, L)
  2. MOVING_WING_W:    moving-wing revolute joints connecting W and another link (W, L)
  3. FLOATING_INTERNAL: intermediate floating revolute joints (L_a, L_b)
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

import numpy as np

from spatial_folding_wing.dual_route.storage import identity
from spatial_folding_wing.dual_route_v12.branches import ClosureUnknown, continue_branch
from spatial_folding_wing.ideal_planar_v38.model import initial_geometry, internal_task
from spatial_folding_wing.unit_moment.evaluation import angle_series, velocity_ratio

from .geometry_kernel import pose_angles_kernel
from .mechanics_eval import TIER_ORDER, classify_revolute_joint_tier
from .refiner import canonicalize_spec


def audit_all_joint_drives_on_frames(
    adapter: Any,
    built: dict[str, Any],
    frames: list[dict[str, Any]],
    *,
    task: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit monotonicity, velocity solvability, and virtual-work unit-load torque across all R joints."""
    del task  # reserved for callers passing task metadata
    if len(frames) < 2:
        raise ValueError("AT_LEAST_TWO_POSES_REQUIRED")

    joints_report: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {t: 0 for t in TIER_ORDER}
    tier_pass_counts: dict[str, int] = {t: 0 for t in TIER_ORDER}
    tier_torques: dict[str, list[float]] = {t: [] for t in TIER_ORDER}

    initial_joints = built["initial_joints"]
    for j_idx, raw_pair in enumerate(adapter.pairs):
        pair = [str(raw_pair[0]), str(raw_pair[1])]
        joint_id = f"J{j_idx + 1}"
        tier = classify_revolute_joint_tier(pair)
        tier_counts[tier] += 1

        phi = angle_series(frames, pair)
        dphi = np.diff(phi)
        delta_deg = float(math.degrees(float(phi[-1] - phi[0])))
        has_stall = bool(np.any(np.abs(dphi) < 1e-12))
        strict_monotone = bool(
            len(dphi) > 0 and (np.all(dphi > 1e-9) or np.all(dphi < -1e-9))
        )
        stroke_ok = bool(1e-3 <= abs(delta_deg) < 359.0)
        monotone_pass = bool((not has_stall) and strict_monotone and stroke_ok)

        rates: list[float] = []
        conds: list[float] = []
        vel_ok = True
        vel_fail_reason: str | None = None
        for f in frames:
            try:
                dtheta_dphi, res, cond = velocity_ratio(adapter, initial_joints, f["poses"], pair)
            except (ValueError, np.linalg.LinAlgError) as exc:
                vel_ok = False
                vel_fail_reason = str(exc) or type(exc).__name__
                break
            if not math.isfinite(dtheta_dphi) or not math.isfinite(cond) or res > 1e-6:
                vel_ok = False
                vel_fail_reason = "VELOCITY_NUMERICAL_INSTABILITY"
                break
            rates.append(abs(float(dtheta_dphi)))
            conds.append(float(cond))

        passable = bool(monotone_pass and vel_ok and bool(rates))
        peak_torque = float(max(rates)) if vel_ok and rates else None
        peak_kappa = float(max(conds)) if vel_ok and conds else None

        failure_reason: str | None = None
        if not passable:
            if not monotone_pass:
                if has_stall:
                    failure_reason = "UNRESOLVED_INPUT_INCREMENT"
                elif not stroke_ok:
                    failure_reason = "ZERO_OR_FULL_CYCLE_STROKE"
                else:
                    failure_reason = "NON_MONOTONE_INPUT"
            elif not vel_ok:
                failure_reason = vel_fail_reason or "VELOCITY_EVALUATION_UNRESOLVED"

        if passable and peak_torque is not None:
            tier_pass_counts[tier] += 1
            tier_torques[tier].append(peak_torque)

        joints_report.append(
            {
                "joint_id": joint_id,
                "pair": pair,
                "tier": tier,
                "monotone_pass": monotone_pass,
                "velocity_resolved": vel_ok,
                "passable": passable,
                "delta_deg": delta_deg,
                "path_peak_unit_torque_Nm": peak_torque,
                "path_peak_kappa": peak_kappa,
                "failure_reason": failure_reason,
            }
        )

    t1_best = min(tier_torques["FIXED_WING_G"]) if tier_torques["FIXED_WING_G"] else None
    t2_best = min(tier_torques["MOVING_WING_W"]) if tier_torques["MOVING_WING_W"] else None
    t3_best = min(tier_torques["FLOATING_INTERNAL"]) if tier_torques["FLOATING_INTERNAL"] else None

    t1_passable = tier_pass_counts["FIXED_WING_G"] > 0
    t2_passable = tier_pass_counts["MOVING_WING_W"] > 0
    t3_passable = tier_pass_counts["FLOATING_INTERNAL"] > 0

    def _pct_red(other: float | None, base: float | None) -> float | None:
        if other is None or base is None or base <= 1e-12:
            return None
        return float((base - other) / base * 100.0)

    return {
        "cad_starts": 0,
        "body_count": len(adapter.bodies),
        "joint_count": len(adapter.pairs),
        "pose_count": len(frames),
        "tier_counts": tier_counts,
        "tier_pass_counts": tier_pass_counts,
        "tier1_best_torque_Nm": t1_best,
        "tier2_best_torque_Nm": t2_best,
        "tier3_best_torque_Nm": t3_best,
        "deadpoint_rescued_by_tier2": bool((not t1_passable) and t2_passable),
        "deadpoint_rescued_by_tier3": bool((not t1_passable) and t3_passable),
        "tier2_torque_reduction_pct": _pct_red(t2_best, t1_best),
        "tier3_torque_reduction_pct": _pct_red(t3_best, t1_best),
        "joints": joints_report,
    }


def _record_identity_key(rec: dict[str, Any]) -> str:
    spec = canonicalize_spec(rec["task"], rec["spec"])
    return identity(
        {
            "task": {
                "target": float(rec["task"]["target_fold_angle_deg"]),
                "H": float(rec["task"]["aircraft"]["H"]),
                "boxes": rec["task"].get("internal_keepout_boxes", []),
            },
            "graph": spec["graph"]["joint_pairs"],
            "pts": [[round(float(x), 4), round(float(y), 4)] for x, y in spec["joint_positions_mm"]],
            "cut": [round(float(spec["cut"]["x0_mm"]), 4), round(float(spec["cut"]["s"]), 5)],
        }
    )


def run_all_joint_drive_census(
    records: list[dict[str, Any]],
    *,
    step_deg: float = 5.0,
    seconds: float = 1.5,
) -> dict[str, Any]:
    """Track continuous branches (0 CAD) across records and aggregate Tier 1/2/3 drive stats."""
    seen: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for rec in records:
        if "task" not in rec or "spec" not in rec:
            continue
        k = _record_identity_key(rec)
        if k in seen:
            continue
        seen.add(k)
        unique_records.append(rec)

    per_record: list[dict[str, Any]] = []
    branch_failures: list[dict[str, Any]] = []
    buckets: dict[tuple[int, str], dict[str, Any]] = {}

    for bc in (4, 6, 8):
        for tier in TIER_ORDER:
            buckets[(bc, tier)] = {
                "body_count": bc,
                "tier": tier,
                "records_seen": 0,
                "total_joints": 0,
                "passable_joints": 0,
                "monotone_failed": 0,
                "velocity_failed": 0,
                "deadpoint_rescues": 0,
                "torque_reductions_pct": [],
                "peak_torques_Nm": [],
            }

    for rec in unique_records:
        task = rec["task"]
        spec = canonicalize_spec(task, rec["spec"])
        adapter, built = initial_geometry(task, spec)
        angles = pose_angles_kernel(task, step_deg=step_deg)
        try:
            frames, _ = continue_branch(
                adapter, built["initial_joints"], angles, internal_task(task), seconds=seconds
            )
        except (ClosureUnknown, ValueError) as exc:
            branch_failures.append(
                {
                    "id": rec.get("id") or _record_identity_key(rec),
                    "body_count": len(adapter.bodies),
                    "error": str(exc),
                }
            )
            continue

        audit = audit_all_joint_drives_on_frames(adapter, built, frames, task=task)
        bc = int(audit["body_count"])
        rec_id = rec.get("id") or _record_identity_key(rec)
        per_record.append(
            {
                "id": rec_id,
                "role_graph_id": rec.get("role_graph_id"),
                "task_id": task.get("task_id"),
                "target_fold_angle_deg": float(task["target_fold_angle_deg"]),
                "source_tag": rec.get("_census_source", "unspecified"),
                **audit,
            }
        )

        if bc not in (4, 6, 8):
            continue
        for tier in TIER_ORDER:
            bkt = buckets[(bc, tier)]
            if audit["tier_counts"][tier] > 0:
                bkt["records_seen"] += 1
        for jinfo in audit["joints"]:
            bkt = buckets[(bc, jinfo["tier"])]
            bkt["total_joints"] += 1
            if jinfo["passable"]:
                bkt["passable_joints"] += 1
                if jinfo["path_peak_unit_torque_Nm"] is not None:
                    bkt["peak_torques_Nm"].append(float(jinfo["path_peak_unit_torque_Nm"]))
            else:
                if not jinfo["monotone_pass"]:
                    bkt["monotone_failed"] += 1
                elif not jinfo["velocity_resolved"]:
                    bkt["velocity_failed"] += 1

        if audit["deadpoint_rescued_by_tier2"]:
            buckets[(bc, "MOVING_WING_W")]["deadpoint_rescues"] += 1
        if audit["deadpoint_rescued_by_tier3"]:
            buckets[(bc, "FLOATING_INTERNAL")]["deadpoint_rescues"] += 1
        if audit["tier2_torque_reduction_pct"] is not None:
            buckets[(bc, "MOVING_WING_W")]["torque_reductions_pct"].append(
                float(audit["tier2_torque_reduction_pct"])
            )
        if audit["tier3_torque_reduction_pct"] is not None:
            buckets[(bc, "FLOATING_INTERNAL")]["torque_reductions_pct"].append(
                float(audit["tier3_torque_reduction_pct"])
            )

    summary_rows: list[dict[str, Any]] = []
    for (bc, tier), bkt in sorted(buckets.items()):
        tot = bkt["total_joints"]
        pas = bkt["passable_joints"]
        reds = bkt["torque_reductions_pct"]
        tqs = bkt["peak_torques_Nm"]
        summary_rows.append(
            {
                "body_count": bc,
                "tier": tier,
                "records_with_tier": bkt["records_seen"],
                "total_joints": tot,
                "passable_joints": pas,
                "passable_rate": (float(pas / tot) if tot > 0 else 0.0),
                "monotone_failed": bkt["monotone_failed"],
                "velocity_failed": bkt["velocity_failed"],
                "deadpoint_rescues": bkt["deadpoint_rescues"],
                "improved_over_best_t1_count": sum(1 for r in reds if r > 0.0),
                "median_torque_reduction_pct_vs_best_t1": (float(median(reds)) if reds else None),
                "mean_torque_reduction_pct_vs_best_t1": (float(sum(reds) / len(reds)) if reds else None),
                "max_torque_reduction_pct_vs_best_t1": (float(max(reds)) if reds else None),
                "median_peak_torque_Nm": (float(median(tqs)) if tqs else None),
            }
        )

    return {
        "schema": "Census_ALL_JOINT_DRIVE_CENSUS_V1",
        "cad_starts": 0,
        "input_records": len(records),
        "unique_records": len(unique_records),
        "tracked_records": len(per_record),
        "branch_failures": branch_failures,
        "summary_by_body_and_tier": summary_rows,
        "per_record": per_record,
    }
