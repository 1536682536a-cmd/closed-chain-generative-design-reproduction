"""Layer 3 diversity clustering and Layer 4 Occam stepwise irreplaceability gate.

Enforces D-009 with strict Stepwise Tier Comparison:
- Every higher-bar tier n (e.g. six-bar (6-link, 7R) over 4R, eight-bar (8-link, 10R) over six-bar (6-link, 7R) & 4R) MUST justify its
  added complexity against the BEST feasible candidate across ALL strictly
  lower tiers (< n) on the same task — never against a poor/crowded lower-tier
  outlier when a better lower-tier baseline exists.
- Admission requires at least one hard engineering gain:
  1. BOUNDARY_BREAKTHROUGH (all lower tiers < n have 0 feasible solutions);
  2. TRANSMISSION_GAIN_GE_20PCT (>=20% reduction in peak torque or kappa vs best < n);
  3. JOINT_SPACING_DE_CROWDING (all < n have min_jdist < 15 mm while n achieves > 20 mm,
     without >2x transmission regression);
  4. NEW_MOUNT_ZONE_UNLOCK (distinct G/W mount cluster >= 0.18 H from every < n
     feasible solution, without >2x transmission regression).
- Otherwise, geometrically valid higher-bar mechanisms are archived honestly as
  ``GEOMETRICALLY_VALID_BUT_UNNECESSARY``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

OCCAM_VERDICTS = (
    "ADMITTED_MINIMAL_BASELINE",
    "ADMITTED_BOUNDARY_BREAKTHROUGH",
    "ADMITTED_TRANSMISSION_GAIN_GE_20PCT",
    "ADMITTED_JOINT_SPACING_DE_CROWDING",
    "ADMITTED_NEW_MOUNT_ZONE_UNLOCK",
    "GEOMETRICALLY_VALID_BUT_UNNECESSARY",
    "INVALID_OR_UNRESOLVED",
)


def _metric_value(record: dict[str, Any], key: str) -> float | None:
    for container_key in (None, "refiner_metrics", "cold_start_diagnostics"):
        src = record if container_key is None else record.get(container_key, {})
        if isinstance(src, dict) and src.get(key) is not None:
            return float(src[key])
    return None


def _mount_signature(record: dict[str, Any]) -> np.ndarray:
    """Summarize G and W joint centroids (normalized by H) for mount-cluster comparison."""
    H = float(record["task"]["aircraft"]["H"])
    pts = np.asarray(record["spec"]["joint_positions_mm"], dtype=float)
    pairs = record["spec"]["graph"]["joint_pairs"]
    g_pts = np.array([pts[i] for i, p in enumerate(pairs) if "G" in p], dtype=float)
    w_pts = np.array([pts[i] for i, p in enumerate(pairs) if "W" in p], dtype=float)
    g_mean = g_pts.mean(axis=0) / H if len(g_pts) else np.zeros(2)
    w_mean = w_pts.mean(axis=0) / H if len(w_pts) else np.zeros(2)
    return np.r_[g_mean, w_mean]


def evaluate_occam_admission(
    candidate_records: list[dict[str, Any]],
    *,
    evidence_stage: str = "VERIFIED_CAD",
    torque_improvement_threshold: float = 0.20,
    crowding_floor_mm: float | None = None,
    decrowded_target_mm: float = 20.0,
    mount_shift_threshold_H: float = 0.18,
    max_regression_factor: float = 2.0,
) -> dict[str, Any]:
    """Evaluate all feasible mechanisms on one task via Stepwise Tier Comparison."""
    valid = [r for r in candidate_records if r.get("feasible", True)]
    if not valid:
        return {
            "evidence_stage": evidence_stage,
            "comparison_mode": "STEPWISE_ALL_LOWER_TIERS",
            "simplest_body_count": None,
            "baseline_count": 0,
            "tier_benchmarks": {},
            "evaluations": [],
            "admitted_roles": [],
            "unnecessary_roles": [],
        }

    tiers = sorted({int(r["body_count"]) for r in valid})
    min_bodies = tiers[0]
    tier_benchmarks: dict[int, dict[str, Any]] = {}
    evaluations: list[dict[str, Any]] = []

    for tier in tiers:
        tier_records = [r for r in valid if int(r["body_count"]) == tier]
        if tier == min_bodies:
            for rec in tier_records:
                evaluations.append(
                    {
                        "role_graph_id": rec["role_graph_id"],
                        "body_count": tier,
                        "drive_joint": rec.get("drive_joint"),
                        "verdict": "ADMITTED_MINIMAL_BASELINE",
                        "reasons": ["SIMPLEST_FEASIBLE_TIER_ON_TASK"],
                        "evidence_stage": evidence_stage,
                        "compared_against_tiers": [],
                    }
                )
            continue

        # Stepwise comparison: compare against ALL feasible candidates across ALL lower tiers (< tier)
        simpler_pool = [r for r in valid if int(r["body_count"]) < tier]
        simpler_tiers = sorted({int(r["body_count"]) for r in simpler_pool})

        simpler_torques = [
            v for r in simpler_pool if (v := _metric_value(r, "peak_input_torque_Nm")) is not None
        ]
        simpler_conds = [
            v
            for r in simpler_pool
            if (v := _metric_value(r, "path_peak_kappa") or _metric_value(r, "max_velocity_condition")) is not None
        ]
        simpler_reactions = [
            v
            for r in simpler_pool
            if (v := _metric_value(r, "path_peak_joint_reaction_N") or _metric_value(r, "max_joint_reaction_N")) is not None
        ]
        simpler_jdists = [
            v
            for r in simpler_pool
            if (v := _metric_value(r, "initial_min_jdist_mm") or _metric_value(r, "min_jdist_mm")) is not None
        ]
        simpler_mounts = [_mount_signature(r) for r in simpler_pool]

        best_simpler_torque = min(simpler_torques) if simpler_torques else None
        best_simpler_cond = min(simpler_conds) if simpler_conds else None
        best_simpler_reaction = min(simpler_reactions) if simpler_reactions else None
        best_simpler_jdist = max(simpler_jdists) if simpler_jdists else None

        tier_benchmarks[tier] = {
            "compared_against_tiers": simpler_tiers,
            "simpler_candidate_count": len(simpler_pool),
            "best_simpler_torque_Nm": best_simpler_torque,
            "best_simpler_kappa": best_simpler_cond,
            "best_simpler_reaction_N": best_simpler_reaction,
            "best_simpler_min_jdist_mm": best_simpler_jdist,
        }

        for rec in tier_records:
            role_id = rec["role_graph_id"]
            reasons: list[str] = []
            torque = _metric_value(rec, "peak_input_torque_Nm") or _metric_value(rec, "path_peak_unit_torque_Nm")
            cond = _metric_value(rec, "path_peak_kappa") or _metric_value(rec, "max_velocity_condition")
            reaction = _metric_value(rec, "path_peak_joint_reaction_N") or _metric_value(rec, "max_joint_reaction_N")
            jdist = _metric_value(rec, "initial_min_jdist_mm") or _metric_value(rec, "min_jdist_mm")
            mount_vec = _mount_signature(rec)

            transmission_ok = True
            if torque is not None and best_simpler_torque is not None and best_simpler_torque > 0:
                if torque > max_regression_factor * best_simpler_torque:
                    transmission_ok = False
                gain = (best_simpler_torque - torque) / best_simpler_torque
                if gain >= torque_improvement_threshold:
                    reasons.append(f"TORQUE_REDUCED_{gain*100:.1f}PCT_VS_BEST_LT_{tier}B")
            elif cond is not None and best_simpler_cond is not None and best_simpler_cond > 0:
                if cond > max_regression_factor * best_simpler_cond:
                    transmission_ok = False
                gain = (best_simpler_cond - cond) / best_simpler_cond
                if gain >= torque_improvement_threshold:
                    reasons.append(f"KAPPA_REDUCED_{gain*100:.1f}PCT_VS_BEST_LT_{tier}B")

            if reaction is not None and best_simpler_reaction is not None and best_simpler_reaction > 0:
                if reaction > max_regression_factor * best_simpler_reaction:
                    transmission_ok = False
                r_gain = (best_simpler_reaction - reaction) / best_simpler_reaction
                if r_gain >= torque_improvement_threshold:
                    reasons.append(f"REACTION_REDUCED_{r_gain*100:.1f}PCT_VS_BEST_LT_{tier}B")

            if crowding_floor_mm is not None and jdist is not None and best_simpler_jdist is not None:
                if best_simpler_jdist < crowding_floor_mm and jdist > decrowded_target_mm and transmission_ok:
                    reasons.append(f"DECROWDED_JDIST_{best_simpler_jdist:.2f}_TO_{jdist:.2f}_MM")

            if simpler_mounts and transmission_ok:
                min_mount_dist = float(min(np.linalg.norm(mount_vec - bm) for bm in simpler_mounts))
                if min_mount_dist >= mount_shift_threshold_H:
                    reasons.append(f"NEW_MOUNT_CLUSTER_SHIFT_{min_mount_dist:.3f}_H")

            if any(r.startswith(("TORQUE_REDUCED_", "KAPPA_REDUCED_", "REACTION_REDUCED_")) for r in reasons):
                verdict = "ADMITTED_TRANSMISSION_GAIN_GE_20PCT"
            elif any(r.startswith("DECROWDED_JDIST_") for r in reasons):
                verdict = "ADMITTED_JOINT_SPACING_DE_CROWDING"
            elif any(r.startswith("NEW_MOUNT_CLUSTER_SHIFT_") for r in reasons):
                verdict = "ADMITTED_NEW_MOUNT_ZONE_UNLOCK"
            else:
                verdict = "GEOMETRICALLY_VALID_BUT_UNNECESSARY"
                reasons.append(f"FAILED_TO_BEAT_BEST_SIMPLER_TIERS_{simpler_tiers}")

            evaluations.append(
                {
                    "role_graph_id": role_id,
                    "body_count": tier,
                    "drive_joint": rec.get("drive_joint"),
                    "verdict": verdict,
                    "reasons": reasons,
                    "evidence_stage": evidence_stage,
                    "compared_against_tiers": simpler_tiers,
                    "best_simpler_kappa": best_simpler_cond,
                    "best_simpler_min_jdist_mm": best_simpler_jdist,
                }
            )

    return {
        "evidence_stage": evidence_stage,
        "comparison_mode": "STEPWISE_ALL_LOWER_TIERS",
        "simplest_body_count": min_bodies,
        "baseline_count": sum(1 for r in valid if int(r["body_count"]) == min_bodies),
        "tier_benchmarks": tier_benchmarks,
        "evaluations": evaluations,
        "admitted_roles": sorted(
            {e["role_graph_id"] for e in evaluations if e["verdict"] != "GEOMETRICALLY_VALID_BUT_UNNECESSARY"}
        ),
        "unnecessary_roles": sorted(
            {e["role_graph_id"] for e in evaluations if e["verdict"] == "GEOMETRICALLY_VALID_BUT_UNNECESSARY"}
        ),
    }


def cluster_diverse_solutions(
    records: list[dict[str, Any]],
    *,
    normalized_coord_radius: float = 0.12,
) -> dict[str, Any]:
    """Deduplicate feasible solutions into distinct (role_graph_id, drive_joint, size_cluster) buckets."""
    clusters: list[dict[str, Any]] = []
    for rec in records:
        H = float(rec["task"]["aircraft"]["H"])
        pts = np.asarray(rec["spec"]["joint_positions_mm"], dtype=float) / H
        vec = np.r_[pts.ravel(), float(rec["spec"]["cut"]["x0_mm"]) / H, float(rec["delta_deg"]) / 180.0]
        key_prefix = (rec["role_graph_id"], rec["drive_joint"])

        matched = None
        for cl in clusters:
            if (cl["role_graph_id"], cl["drive_joint"]) != key_prefix:
                continue
            if cl["vector"].shape == vec.shape and float(np.linalg.norm(cl["vector"] - vec)) <= normalized_coord_radius:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "cluster_id": len(clusters),
                    "role_graph_id": rec["role_graph_id"],
                    "family_tag": rec.get("family_tag", ""),
                    "body_count": int(rec["body_count"]),
                    "drive_joint": rec["drive_joint"],
                    "vector": vec,
                    "member_ids": [rec["id"]],
                    "representative_id": rec["id"],
                }
            )
        else:
            matched["member_ids"].append(rec["id"])

    return {
        "raw_solution_count": len(records),
        "distinct_cluster_count": len(clusters),
        "distinct_roles": len({c["role_graph_id"] for c in clusters}),
        "distinct_role_drive_pairs": len({(c["role_graph_id"], c["drive_joint"]) for c in clusters}),
        "clusters": [{k: v for k, v in cl.items() if k != "vector"} for cl in clusters],
    }
