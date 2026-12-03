"""Same-branch contact repair and unit-load dimensional refinement."""

from __future__ import annotations

import copy
import itertools
import math
import time
from typing import Any

import numpy as np

from .shared_geometry import (
    affected_plate_owners, build_geometry, declare_port_paths, prepared_geometry as initial_geometry,
    resolve_member_geometry, review_trajectory, screen_deployment, placed_geometry,
)

from spatial_folding_wing.dual_route.storage import identity, task_key
from .drive_evidence import forward_audit
from .branch_evidence import ClosureUnknown, continue_branch
from spatial_folding_wing.ideal_planar_v38.model import internal_task
from spatial_folding_wing.unit_moment.evaluation import velocity_ratio
from .geometry_kernel import pose_angles_kernel
from .mechanics_eval import angle_series, classify_revolute_joint_tier, evaluate_path_mechanics
from .layout_domain import boundary_margins


def canonicalize_spec(task: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy four-bar / six-bar specs (e.g. coupler_fourbar_output_v7) to enumerated_r_linkage_v13."""
    if "graph" in spec and "joint_positions_mm" in spec:
        return spec
    adapter, built = initial_geometry(task, spec)
    pts: list[list[float]] = []
    for a, b in adapter.pairs:
        shared = sorted(set(adapter.owner_joints[a]) & set(adapter.owner_joints[b]))
        pts.append([float(v) for v in built["initial_joints"][shared[0]]])
    out = copy.deepcopy(spec)
    out["family"] = "enumerated_r_linkage_v13"
    out.setdefault("closure_seconds", 5)
    out["graph"] = {"body_ids": list(adapter.bodies), "joint_pairs": [list(p) for p in adapter.pairs]}
    out["joint_positions_mm"] = pts
    for legacy_key in ("joints", "members", "mounts", "initial_joints"):
        out.pop(legacy_key, None)
    return out


def full_path_cut_intersection(
    task: dict[str, Any],
    spec: dict[str, Any],
    frames: list[dict[str, Any]],
) -> tuple[list[tuple[float, float]], float, float | None]:
    """Produce cut candidates from affine finite-segment exclusions on tracked frames."""
    adapter, built = initial_geometry(task, spec)
    p = built["initial_joints"]
    s = float(spec["cut"]["s"])
    tol = float(task["sampling"]["tolerance_mm"])
    lo, hi = map(float, task["cut_bounds"]["x0_mm"])

    g_max = max(float(p[j][0] + s * (p[j][1] - 150.0)) for j in adapter.owner_joints["G"])
    w_min = min(float(p[j][0] + s * (p[j][1] - 150.0)) for j in adapter.owner_joints["W"])
    owner_lo = max(lo, g_max + tol)
    owner_hi = min(hi, w_min - tol)
    if owner_lo >= owner_hi:
        return [], 0.0, None

    from .shared_geometry import build_geometry, cut_candidates_by_poses

    geom = build_geometry(task,spec,historical=True)
    intervals = cut_candidates_by_poses(geom,frames,owner_lo,owner_hi)
    if not intervals:
        return [],0.,None

    total_width = float(sum(b - a for a, b in intervals))
    widest = max(intervals, key=lambda iv: iv[1] - iv[0])
    return intervals, total_width, float(0.5 * (widest[0] + widest[1]))


def _min_jdist_from_pts(pts: np.ndarray) -> tuple[float, tuple[int, int]]:
    best_d = float("inf")
    best_pair = (0, 1)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d < best_d:
                best_d = d
                best_pair = (i, j)
    return best_d, best_pair


def _all_ternary_angle_info(
    adapter: Any, pts: np.ndarray
) -> tuple[float | None, tuple[int, int, int] | None]:
    """Return (min interior angle deg across all >=3-port bodies incl G/W, (a, b_apex, c) indices)."""
    best_min = float("inf")
    worst_tri: tuple[int, int, int] | None = None
    j_index = {f"J{i + 1}": i for i in range(len(pts))}
    for body in adapter.bodies:
        ports = sorted(adapter.owner_joints[body])
        if len(ports) < 3:
            continue
        idxs = [j_index[p] for p in ports if p in j_index]
        for a, b, c in itertools.combinations(idxs, 3):
            tri = (a, b, c)
            angs = []
            heights = []
            for k in range(3):
                p0, p1, p2 = pts[tri[k]], pts[tri[(k + 1) % 3]], pts[tri[(k + 2) % 3]]
                v1, v2 = p1 - p0, p2 - p0
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 <= 1e-12 or n2 <= 1e-12:
                    angs.append(0.0)
                else:
                    angs.append(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2)))))))
                edge = p2 - p1
                en = float(np.linalg.norm(edge))
                heights.append(abs(float(edge[0] * (p0[1] - p1[1]) - edge[1] * (p0[0] - p1[0]))) / max(1e-6, en))
            m_ang = float(min(angs))
            if m_ang < best_min:
                best_min = m_ang
                k_apex = int(np.argmin(heights))
                worst_tri = (tri[(k_apex + 1) % 3], tri[k_apex], tri[(k_apex + 2) % 3])
    if not math.isfinite(best_min):
        return None, None
    return float(best_min), worst_tri


def _soft_vc_metrics(adapter: Any, frames: list[dict[str, Any]]) -> tuple[float, float]:
    """Return (min_all_pair_rel_rot_span_deg, wing_virtual_pivot_residual_mm) for soft guidance."""
    body_angles = {
        b: np.degrees(np.unwrap([math.atan2(float(f["poses"][b][0][1, 0]), float(f["poses"][b][0][0, 0])) for f in frames]))
        for b in adapter.bodies
    }
    min_all_pair = float(min(float(np.ptp(body_angles[u] - body_angles[v])) for u, v in itertools.combinations(adapter.bodies, 2)))
    if len(adapter.bodies) < 6 or len(frames) < 2:
        return min_all_pair, 99.0
    eye2 = np.eye(2, dtype=float)
    mats = [np.asarray(f["poses"]["W"][0], dtype=float) for f in frames]
    vecs = [np.asarray(f["poses"]["W"][1], dtype=float) for f in frames]
    A = np.vstack([eye2 - R for R in mats])
    b = np.concatenate(vecs)
    if float(np.linalg.norm(A)) <= 1e-9:
        return min_all_pair, 0.0
    c_star, *_ = np.linalg.lstsq(A, b, rcond=None)
    max_res = float(max(np.linalg.norm((eye2 - R) @ c_star - T) for R, T in zip(mats, vecs)))
    return min_all_pair, max_res


def _path_drive_metrics(
    adapter: Any,
    built: dict[str, Any],
    frames: list[dict[str, Any]],
    task: dict[str, Any],
    *,
    allow_tier2_wing_drive: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate R joints across tracked frames via mechanics_eval (grounded-only unless allow_tier2)."""
    res = select_best_tiered_drive(adapter, built, frames, task, allow_tier2_wing_drive=allow_tier2_wing_drive)
    pool = res["tier1_drives"] + (res["tier2_drives"] if allow_tier2_wing_drive else [])
    return [{**d, "monotone_input": True} for d in pool]


def _qualified_review(review):
    from . import physical_review

    predicate = getattr(physical_review, "is_qualified_review", None)
    return predicate(review) if predicate is not None else review.get("displayStatus") == "TWO_D_QUALIFIED"


def _wing_scale(task):
    dimensions = task["aircraft"]
    return float(max(dimensions["H"], dimensions["LG"] + dimensions["LW"]))


def _trace(task, spec, step, seconds):
    geom = build_geometry(task, spec, historical=True)
    try:
        frames, branch = continue_branch(geom.adapter, geom.built["initial_joints"],
                                         pose_angles_kernel(task, step_deg=step), internal_task(task), seconds=seconds)
        return frames, branch, None
    except ClosureUnknown as exc:
        return exc.frames, {}, str(exc)


def _contact_depth(geom, frames, contact):
    """Smaller transverse penetration helps choose a move at a tied contact angle."""
    if not contact or not contact["contacts"]:
        return 0.
    frame = frames[contact["pose_index"]]
    shapes = {s["id"]: s for s in placed_geometry(geom, frame["poses"], include_plates=False)}
    depths = []
    for witness in contact["contacts"]:
        pair = [shapes.get(item) for item in witness.get("pair", ())]
        if len(pair) != 2 or None in pair:
            continue
        for a, b in (pair, pair[::-1]):
            if "points" not in a:
                continue
            points = np.asarray(a["points"])
            if "points" in b:
                origin, end = np.asarray(b["points"])
                vector = end - origin
            else:
                origin, vector = np.asarray(b["origin"]), np.asarray(b["direction"])
            length = np.linalg.norm(vector)
            if length == 0.:
                continue
            signed = (points - origin) @ (vector[::-1] * [-1, 1]) / length
            depths.append(max(0., min(float(np.max(signed)), -float(np.min(signed)))))
    return sum(depths)


def _geometry_evidence(task, spec, frames, *, infer_shapes=False):
    work = declare_port_paths(task, spec) if infer_shapes else spec
    geom = build_geometry(task, work, historical=not ("physical_members" in work or "member_segments" in work))
    deployment = screen_deployment(geom)
    review = review_trajectory(geom, frames)
    change = None
    hit = review.get("first_contact")
    if infer_shapes and hit and affected_plate_owners(geom, hit["contacts"]):
        chosen, change = resolve_member_geometry(task, work, frames)
        if change["status"] == "SAMPLED_CLEAR" and chosen != work:
            work = chosen
            geom = build_geometry(task, work)
            deployment = screen_deployment(geom)
            review = review_trajectory(geom, frames)
            hit = review.get("first_contact")
    witnesses = [] if hit is None else hit["contacts"]
    if not witnesses and not deployment["allowed"]:
        witnesses = deployment.get("pose", {}).get("contacts", []) or [deployment]
    first = witnesses[0] if witnesses else None
    unresolved = review.get("first_numerical_uncertainty")
    first = first or (unresolved["witnesses"][0] if unresolved else None)
    clear = (deployment["allowed"] and review["target_sampled"] and hit is None
             and not unresolved and not review.get("departure_violation"))
    evidence = {
        "geometry_passed": bool(clear), "last_clear_angle_deg": review["last_sampled_clear_angle_deg"],
        "first_failure_witness": first, "contact_count": len(witnesses),
        "contact_depth_mm": _contact_depth(geom, frames, hit),
        "minimum_sampled_margin_mm": (review.get("sampled_minimum") or {}).get("gap_mm"),
        "shape_resolution": change, "deployment": deployment, "pose_count": len(frames),
    }
    return work, geom, evidence


def _trial_drives(geom, frames, allow_tier2):
    from .constructor import pareto_drives

    results = []
    for raw in geom.adapter.pairs:
        tier = classify_revolute_joint_tier(raw)
        if tier != "FIXED_WING_G" and not (allow_tier2 and tier == "MOVING_WING_W"):
            continue
        anchor = "G" if "G" in raw else "W"
        pair = [anchor, next(b for b in raw if b != anchor)]
        # Reject a reversed or stalled input before any unit-load solve.
        phases = angle_series(frames, pair)
        increments = np.diff(phases)
        if not (np.all(increments > 0.) or np.all(increments < 0.)):
            continue
        result = evaluate_path_mechanics(geom.adapter, geom.built, frames, pair, geom.task)
        if result["passable"]:
            result["input_total_travel_deg"] = float(np.degrees(np.abs(increments).sum()))
            results.append(result)
    front = pareto_drives(results)
    return front, results


def _load_vector(drive):
    return np.array([drive[k] for k in ("path_peak_joint_reaction_N", "path_peak_kappa",
                                       "path_peak_unit_torque_Nm", "input_total_travel_deg")], dtype=float)


def _deployment_matrix(spec, scale):
    graph = spec["graph"]
    translations = {b: 2*i for i, b in enumerate(b for b in graph["body_ids"] if b != "G")}
    rotation_offset = 2 * len(translations)
    turns = {b: rotation_offset+i for i, b in enumerate(b for b in translations if b != "W")}
    matrix = np.zeros((2*len(graph["joint_pairs"]), rotation_offset + len(turns)))
    for i, (pair, point) in enumerate(zip(graph["joint_pairs"], spec["joint_positions_mm"])):
        rows = slice(2*i, 2*i+2)
        tangent = np.asarray([-point[1], point[0]]) / scale
        for body, sign in zip(pair, (1., -1.)):
            if body != "G":
                slot = translations[body]
                matrix[rows, slot:slot+2] = sign*np.eye(2)
            if body in turns:
                matrix[rows, turns[body]] = sign*tangent
    return matrix


def _same_deployed_branch(left, right):
    """Prove an affine change of deployed closure Jacobian stays nonsingular."""
    if np.linalg.slogdet(left)[0] != np.linalg.slogdet(right)[0]:
        return False

    def regular(a, b, account):
        mid = (a+b)/2
        least = np.linalg.svd(mid, compute_uv=False)[-1]
        radius = np.linalg.norm(b-a, ord=2)/2
        rounding = np.finfo(float).eps * max(mid.shape) * np.linalg.norm(mid, ord=2)
        if least > radius + rounding:
            return True
        return account > 0 and regular(a, mid, account-1) and regular(mid, b, account-1)

    return regular(left, right, 8)


def _survey(task, spec, *, step, seconds, infer_shapes, allow_tier2):
    frames, branch, failure = _trace(task, spec, step, seconds)
    work, geom, info = _geometry_evidence(task, spec, frames, infer_shapes=infer_shapes)
    if failure or not info["geometry_passed"]:
        stage = "geometry" if info["first_failure_witness"] else "branch"
        result = {"stage": stage, "reason": failure or "PATH_NONCONTACT_UNRESOLVED"}
        return {"spec": work, "geometry": geom, "frames": frames, "drives": [], "drive": None,
                "branch": branch, "evidence": {**info, **result}}
    front, drives = _trial_drives(geom, frames, allow_tier2)
    if not front:
        return {"spec": work, "geometry": geom, "frames": frames, "drives": [], "drive": None, "branch": branch,
                "evidence": {**info, "stage": "drive", "reason": "NO_MONOTONE_WING_SIDE_DRIVE"}}
    preferred = min(front, key=lambda item: tuple(_load_vector(item)))
    return {"spec": work, "geometry": geom, "frames": frames, "drives": drives, "drive": preferred,
            "front": front, "branch": branch, "evidence": {**info, "stage": "passed", "reason": "SAMPLED_CLOSED_DRIVE"}}


def _review_trial(trial, *, actual_drive, seconds=5.):
    from . import physical_review

    geom, output_frames = trial["geometry"], trial["frames"]
    task, spec = geom.task, trial["spec"]
    last = None
    front = trial.get("front", [])
    eligible = sorted(trial["drives"], key=lambda item: (item not in front, tuple(_load_vector(item))))
    for drive in eligible:
        summary = forward_audit(geom.adapter, {**geom.built, "frames": output_frames}, internal_task(task),
                                seconds=seconds, drive_pair=drive["drive_pair"])
        if summary.get("status") != "PASSED_INDEPENDENT_R_JOINT_DRIVE":
            continue
        if actual_drive:
            from .driven_review import trace_driven

            step = min(.25, task["sampling"]["step_deg"])
            frames, certificate, trace_failure = trace_driven(
                geom, drive["drive_pair"], drive["delta_deg"], step_deg=step, fold_step_deg=step,
            )
            review = physical_review.review_frames(
                {"task": task, "spec": spec, **drive}, frames,
                historical="physical_members" not in spec, certificate=certificate, trace_failure=trace_failure,
            )
        else:
            frames, certificate = physical_review.bind_saved_branch(geom, output_frames, drive["drive_pair"])
            review = physical_review.review_frames({"task": task, "spec": spec, **drive}, frames,
                                                   historical="physical_members" not in spec, certificate=certificate)
        last = review
        if _qualified_review(review):
            return drive, review, summary
    return None, last, None


def evaluate_continuous_path(
    task: dict[str, Any], spec: dict[str, Any], *, step_deg: float = 10.0, seconds: float = 1.2,
    recenter_cut: bool = True, run_drive_audit: bool = False, allow_tier2_wing_drive: bool = True,
) -> dict[str, Any]:
    """Replay of legacy layouts and verification of explicitly declared assemblies."""
    spec = canonicalize_spec(task, spec)
    dense_step = min(step_deg, task["sampling"]["step_deg"], .25) if run_drive_audit else step_deg
    base = _survey(task, spec, step=dense_step, seconds=max(3., seconds) if run_drive_audit else seconds,
                   infer_shapes=False, allow_tier2=allow_tier2_wing_drive)
    width = 0.
    target = float(task["target_fold_angle_deg"])
    reached = bool(base["frames"] and base["frames"][-1]["angle_deg"] == target)
    if recenter_cut and not base["evidence"]["geometry_passed"] and reached:
        intervals, width, mid = full_path_cut_intersection(task, base["spec"], base["frames"])
        if intervals and mid != spec["cut"]["x0_mm"]:
            altered = {**spec, "cut": {**spec["cut"], "x0_mm": mid}}
            candidate = _survey(task, altered, step=dense_step, seconds=seconds, infer_shapes=False, allow_tier2=allow_tier2_wing_drive)
            if candidate["evidence"]["geometry_passed"]:
                base = candidate
    drive, review, forward = base["drive"], None, None
    if run_drive_audit and drive:
        drive, review, forward = _review_trial(base, actual_drive=False)
    measured = np.asarray(base["spec"]["joint_positions_mm"])
    spacing, pair = _min_jdist_from_pts(measured)
    reserve = boundary_margins(task, base["spec"])
    evidence = base["evidence"]
    ret = {
        "stage_passed": drive is not None, "reason": evidence["reason"] if not base["drive"] else
            "PHYSICAL_PATH_AND_DRIVE_PASSED" if drive and run_drive_audit else
            "SAMPLED_CUT_CANDIDATE" if drive else (review or {}).get("reason", "FULL_PATH_REVIEW_PENDING"),
        "spec": base["spec"], "boundary": reserve, "initial_min_jdist_mm": spacing, "path_min_jdist_mm": spacing,
        "closest_pair": pair, "cut_interval_width_mm": width, "pose_count": evidence["pose_count"],
        "first_failure_witness": evidence["first_failure_witness"], "last_clear_angle_deg": evidence["last_clear_angle_deg"],
        "path_min_margin_mm": evidence["minimum_sampled_margin_mm"],
        "branch_inserted_poses": base["branch"].get("inserted_pose_count", 0), "engineering_review": review,
        "forward_drive_audit": forward["status"] if forward else None, "member_shape_evidence": evidence["shape_resolution"],
    }
    if drive is None:
        return {**ret, "score": -1000. + abs(evidence.get("last_clear_angle_deg") or 0.)}
    votes = [{**d, "monotone_input": True} for d in base["drives"]]
    all_ternary_min_deg, weakest = _all_ternary_angle_info(base["geometry"].adapter, measured)
    rel, fit = _soft_vc_metrics(base["geometry"].adapter, base["frames"])
    # Compatibility scalar for existing historical callers. Active Stage B
    # compares separate objectives with its own nondominance check.
    strain = np.log1p(_load_vector(drive)[:3]).sum()
    margin = max(0., evidence["minimum_sampled_margin_mm"] or 0.) / _wing_scale(task)
    return {
        **ret, "score": float(220. + 25. * (reserve["weakest_boundary_normalized"] + margin - strain)),
        "best_drive": {**drive, "monotone_input": True}, "drive_tier": drive["tier"],
        "best_tier1_drive": next((d for d in votes if d["tier"] == "FIXED_WING_G"), None),
        "best_tier2_drive": next((d for d in votes if d["tier"] == "MOVING_WING_W"), None),
        "tier3_isolated_drives": [], "all_monotone_drives": votes,
        "all_ternary_min_angle_deg": all_ternary_min_deg, "weakest_ternary_triple": weakest,
        "min_all_pair_rel_rot_span_deg": rel, "wing_virtual_pivot_residual_mm": fit,
        "path_peak_kappa": drive["path_peak_kappa"], "path_peak_unit_torque_Nm": drive["path_peak_unit_torque_Nm"],
        "path_peak_joint_reaction_N": drive["path_peak_joint_reaction_N"],
        "worst_reaction_joint_id": drive["worst_reaction_joint_id"],
        "terminal_translation_mm": base["frames"][-1]["poses"]["W"][1].tolist(),
    }


def refine_historical_candidate(
    record: dict[str, Any],
    *,
    max_evals: int = 75,
    seed: int = 20261117,
    allow_tier2_wing_drive: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 0-CAD two-phase mechanics-driven local refinement on a cold-start candidate."""
    t0 = time.perf_counter()
    task = record["task"]
    base_spec = canonicalize_spec(task, record["spec"])
    H = float(task["aircraft"]["H"])
    scale_unit = H / 320.0
    rng = np.random.default_rng([seed, int(record["role_graph_id"][:8], 16), int(record.get("body_count", 6))])

    before_eval = evaluate_continuous_path(
        task, base_spec, step_deg=10.0, seconds=1.0, recenter_cut=False, allow_tier2_wing_drive=allow_tier2_wing_drive
    )
    best_eval = evaluate_continuous_path(
        task, base_spec, step_deg=10.0, seconds=1.0, recenter_cut=True, allow_tier2_wing_drive=allow_tier2_wing_drive
    )
    best_pts = np.asarray(best_eval.get("spec", base_spec)["joint_positions_mm"], dtype=float)
    best_spec = copy.deepcopy(best_eval.get("spec", base_spec))

    verified_dense_eval: dict[str, Any] | None = None
    if best_eval["stage_passed"]:
        init_dense = evaluate_continuous_path(
            task,
            best_spec,
            step_deg=2.5,
            seconds=2.5,
            recenter_cut=True,
            run_drive_audit=True,
            allow_tier2_wing_drive=allow_tier2_wing_drive,
        )
        if init_dense["stage_passed"]:
            verified_dense_eval = init_dense

    def _mechanics_loss(ev_obj: dict[str, Any]) -> float:
        kappa = max(1.0, float(ev_obj.get("path_peak_kappa") or 1e6))
        fmax = max(1.0, float(ev_obj.get("path_peak_joint_reaction_N") or 1e6))
        tmax = max(0.0, float(ev_obj.get("path_peak_unit_torque_Nm") or 1e4))
        return (
            math.log10(kappa)
            + math.log10(fmax)
            + 0.6 * math.log10(1.0 + tmax)
        )

    def _incident_joint_indices(spec_obj: dict[str, Any], joint_id: str | None) -> list[int]:
        pairs_loc = spec_obj["graph"]["joint_pairs"]
        if not joint_id or not joint_id.startswith("J"):
            return list(range(len(pairs_loc)))
        try:
            idx0 = int(joint_id[1:]) - 1
        except ValueError:
            return list(range(len(pairs_loc)))
        if idx0 < 0 or idx0 >= len(pairs_loc):
            return list(range(len(pairs_loc)))
        bodies_hit = set(pairs_loc[idx0])
        hits = [idx0] + [i for i, p in enumerate(pairs_loc) if i != idx0 and (p[0] in bodies_hit or p[1] in bodies_hit)]
        return hits

    evals = 0
    if best_eval["stage_passed"]:
        ev_p = evaluate_continuous_path(
            task, best_spec, step_deg=15.0, seconds=0.8, recenter_cut=True, allow_tier2_wing_drive=allow_tier2_wing_drive
        )
        if ev_p["stage_passed"]:
            best_p_ev = ev_p
            best_p_loss = _mechanics_loss(ev_p)
            best_p_pts = np.asarray(ev_p["spec"]["joint_positions_mm"], dtype=float)
            best_p_spec = copy.deepcopy(ev_p["spec"])
            p_budget = max(120, max_evals * 2)
            p_evals = 0
            for warm_step in (12.0 * scale_unit, 6.0 * scale_unit, 2.5 * scale_unit, 1.0 * scale_unit):
                if p_evals >= p_budget:
                    break
                improved = True
                while improved and p_evals < p_budget:
                    improved = False
                    worst_jid = best_p_ev.get("worst_reaction_joint_id")
                    hot_indices = _incident_joint_indices(best_p_spec, worst_jid)
                    ordered_indices = hot_indices + [i for i in range(len(best_p_pts)) if i not in hot_indices]
                    dirs: list[tuple[int, np.ndarray]] = []
                    for j_i in ordered_indices:
                        for dx, dy in ((warm_step, 0.0), (-warm_step, 0.0), (0.0, warm_step), (0.0, -warm_step)):
                            dirs.append((j_i, np.array([dx, dy], dtype=float)))
                    for j_i, delta in dirs:
                        if p_evals >= p_budget:
                            break
                        p_evals += 1
                        cp = best_p_pts.copy()
                        cp[j_i] += delta
                        cs = copy.deepcopy(best_p_spec)
                        cs["joint_positions_mm"] = cp.tolist()
                        e2 = evaluate_continuous_path(
                            task, cs, step_deg=15.0, seconds=0.8, recenter_cut=True, allow_tier2_wing_drive=allow_tier2_wing_drive
                        )
                        if e2["stage_passed"]:
                            l2 = _mechanics_loss(e2)
                            if l2 < best_p_loss - 1e-4:
                                best_p_ev, best_p_loss = e2, l2
                                best_p_pts = np.asarray(e2["spec"]["joint_positions_mm"], dtype=float)
                                best_p_spec = copy.deepcopy(e2["spec"])
                                improved = True
                                break
            warm_dense = evaluate_continuous_path(
                task,
                best_p_spec,
                step_deg=2.5,
                seconds=2.5,
                recenter_cut=True,
                run_drive_audit=True,
                allow_tier2_wing_drive=allow_tier2_wing_drive,
            )
            if warm_dense["stage_passed"]:
                verified_dense_eval = warm_dense
                best_eval = evaluate_continuous_path(
                    task, warm_dense["spec"], step_deg=10.0, seconds=1.0, recenter_cut=True, allow_tier2_wing_drive=allow_tier2_wing_drive
                )
                best_spec = copy.deepcopy(warm_dense["spec"])
                best_pts = np.asarray(best_spec["joint_positions_mm"], dtype=float)
            elif verified_dense_eval is not None:
                best_spec = copy.deepcopy(verified_dense_eval["spec"])
                best_pts = np.asarray(best_spec["joint_positions_mm"], dtype=float)
                best_eval = verified_dense_eval

    for step_mm in (6.0 * scale_unit, 3.0 * scale_unit, 1.2 * scale_unit, 0.45 * scale_unit):
        if evals >= max_evals:
            break
        local_budget = max(10, max_evals // 4)
        for attempt in range(local_budget):
            if evals >= max_evals:
                break
            evals += 1
            cand_pts = best_pts.copy()
            hot = _incident_joint_indices(best_spec, best_eval.get("worst_reaction_joint_id"))
            if best_eval["stage_passed"] and attempt % 3 == 0 and hot:
                j_pick = int(hot[int(rng.integers(len(hot)))])
                cand_pts[j_pick] += rng.normal(0.0, step_mm, 2)
                cand_pts += rng.normal(0.0, 0.25 * step_mm, cand_pts.shape)
            elif attempt % 2 == 0:
                j_idx = int(rng.integers(len(cand_pts)))
                cand_pts[j_idx] += rng.normal(0.0, step_mm, 2)
            else:
                cand_pts += rng.normal(0.0, 0.65 * step_mm, cand_pts.shape)

            cand_spec = copy.deepcopy(best_spec)
            cand_spec["joint_positions_mm"] = cand_pts.tolist()
            ev = evaluate_continuous_path(
                task, cand_spec, step_deg=10.0, seconds=1.0, recenter_cut=True, allow_tier2_wing_drive=allow_tier2_wing_drive
            )
            if ev["score"] > best_eval["score"] + 1e-6:
                if ev["stage_passed"]:
                    dense_chk = evaluate_continuous_path(
                        task,
                        ev["spec"],
                        step_deg=2.5,
                        seconds=2.5,
                        recenter_cut=True,
                        run_drive_audit=True,
                        allow_tier2_wing_drive=allow_tier2_wing_drive,
                    )
                    if dense_chk["stage_passed"]:
                        verified_dense_eval = dense_chk
                        best_eval = ev
                        best_pts = np.asarray(dense_chk["spec"]["joint_positions_mm"], dtype=float)
                        best_spec = copy.deepcopy(dense_chk["spec"])
                elif verified_dense_eval is None:
                    best_eval = ev
                    best_pts = cand_pts
                    best_spec = copy.deepcopy(ev.get("spec", cand_spec))

    final_eval = evaluate_continuous_path(
        task,
        best_spec,
        step_deg=2.5,
        seconds=2.5,
        recenter_cut=True,
        run_drive_audit=True,
        allow_tier2_wing_drive=allow_tier2_wing_drive,
    )
    if not final_eval["stage_passed"] and verified_dense_eval is not None:
        final_eval = verified_dense_eval
        best_spec = copy.deepcopy(verified_dense_eval["spec"])
    passed_dense = bool(final_eval["stage_passed"])

    chosen_drive = final_eval.get("best_drive") or best_eval.get("best_drive")
    refined = copy.deepcopy(record)
    refined["spec"] = copy.deepcopy(final_eval.get("spec", best_spec))
    if chosen_drive is not None:
        refined["drive_joint"] = chosen_drive["drive_joint"]
        refined["drive_pair"] = chosen_drive["drive_pair"]
        refined["drive_tier"] = chosen_drive.get("tier", "FIXED_WING_G")
        refined["delta_deg"] = chosen_drive["delta_deg"]
        refined["seed_delta_deg"] = chosen_drive["delta_deg"]
        refined["available_grounded_drives"] = [
            d for d in final_eval.get("all_monotone_drives", [chosen_drive]) if d.get("tier", "FIXED_WING_G") == "FIXED_WING_G"
        ]
        refined["available_tier1_drives"] = [
            d for d in final_eval.get("all_monotone_drives", [chosen_drive]) if d.get("tier") == "FIXED_WING_G"
        ]
        refined["available_tier2_drives"] = [
            d for d in final_eval.get("all_monotone_drives", []) if d.get("tier") == "MOVING_WING_W"
        ]

    refined["id"] = identity(
        {
            "task": task_key(task),
            "spec": refined["spec"],
            "drive_joint": refined["drive_joint"],
            "delta_deg": refined["delta_deg"],
        }
    )
    refined["feasible"] = passed_dense
    refined["refiner_metrics"] = {
        "cad_starts": 0,
        "continuous_verified": passed_dense,
        "forward_drive_verified": final_eval.get("forward_drive_audit")
        in ("PASSED_INDEPENDENT_R_JOINT_DRIVE", "VERIFIED_TIER2_WING_DRIVE"),
        "forward_drive_audit": final_eval.get("forward_drive_audit"),
        "drive_tier": final_eval.get("drive_tier"),
        "status_reason": final_eval["reason"],
        "pose_count_dense": final_eval.get("pose_count", 0),
        "initial_min_jdist_mm": final_eval.get("initial_min_jdist_mm"),
        "path_min_jdist_mm": final_eval.get("path_min_jdist_mm"),
        "all_ternary_min_angle_deg": final_eval.get("all_ternary_min_angle_deg"),
        "min_all_pair_rel_rot_span_deg": final_eval.get("min_all_pair_rel_rot_span_deg"),
        "wing_virtual_pivot_residual_mm": final_eval.get("wing_virtual_pivot_residual_mm"),
        "path_peak_kappa": final_eval.get("path_peak_kappa"),
        "path_peak_unit_torque_Nm": final_eval.get("path_peak_unit_torque_Nm"),
        "path_peak_joint_reaction_N": final_eval.get("path_peak_joint_reaction_N"),
        "worst_reaction_joint_id": final_eval.get("worst_reaction_joint_id"),
        "cut_interval_width_mm": final_eval.get("cut_interval_width_mm"),
        "path_min_margin_mm": final_eval.get("path_min_margin_mm"),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "evaluations_run": evals,
    }

    trace = {
        "role_graph_id": record["role_graph_id"],
        "family_tag": record.get("family_tag"),
        "body_count": record["body_count"],
        "before_passed_10deg": bool(before_eval["stage_passed"]),
        "before_reason": before_eval["reason"],
        "before_min_jdist_mm": before_eval.get("initial_min_jdist_mm"),
        "before_peak_kappa": before_eval.get("path_peak_kappa") or record.get("cold_start_diagnostics", {}).get("max_velocity_condition"),
        "before_peak_reaction_N": before_eval.get("path_peak_joint_reaction_N") or record.get("cold_start_diagnostics", {}).get("max_joint_reaction_N"),
        "after_passed_dense": passed_dense,
        "after_reason": final_eval["reason"],
        "after_drive_tier": final_eval.get("drive_tier"),
        "after_min_jdist_mm": final_eval.get("initial_min_jdist_mm"),
        "after_path_min_jdist_mm": final_eval.get("path_min_jdist_mm"),
        "after_peak_kappa": final_eval.get("path_peak_kappa"),
        "after_peak_unit_torque_Nm": final_eval.get("path_peak_unit_torque_Nm"),
        "after_peak_reaction_N": final_eval.get("path_peak_joint_reaction_N"),
        "after_worst_reaction_joint_id": final_eval.get("worst_reaction_joint_id"),
        "after_cut_width_mm": final_eval.get("cut_interval_width_mm"),
        "elapsed_seconds": refined["refiner_metrics"]["elapsed_seconds"],
    }
    return refined, trace


def _repair_rank(trial, target, scale):
    evidence = trial["evidence"]
    reached = abs(float(trial["frames"][-1]["angle_deg"])) if trial["frames"] else 0.
    clear = abs(evidence["last_clear_angle_deg"] or 0.)
    witness = evidence["first_failure_witness"]
    contact = abs(float(witness.get("angle_deg", clear))) if witness else reached
    return (bool(trial["drive"]), evidence["geometry_passed"], clear/target, contact/target,
            -evidence["contact_count"], -evidence["contact_depth_mm"]/scale, reached/target)


def _proposal(base, task, rng, index, radius):
    spec = copy.deepcopy(base["spec"])
    spec.pop("physical_members", None)
    spec.pop("member_segments", None)
    points = np.asarray(spec["joint_positions_mm"])
    scale = _wing_scale(task)
    witness = base["evidence"]["first_failure_witness"] or {}
    geometry = base["geometry"]
    observed = {shape["id"]:shape["owner"] for shape in geometry.shapes}
    owners = {observed[item] for item in witness.get("pair", ()) if item in observed and not item.startswith("keepout:")}
    indices = [i for i, pair in enumerate(spec["graph"]["joint_pairs"]) if owners.intersection(pair)]
    if not indices:
        indices = list(range(len(points)))
    if index % 5 != 0:
        if index % 5 == 1:
            selected = [int(rng.choice(indices))]
        elif index % 5 == 2:
            selected = indices
        else:
            selected = list(range(len(points)))
        points[selected] += rng.normal(0., radius, (len(selected), 2))
        spec["joint_positions_mm"] = points.tolist()
    lo, hi = task["cut_bounds"]["s"]
    slope = float(np.clip(spec["cut"]["s"] + rng.normal(0., radius/scale), lo, hi))
    lo, hi = map(float, task["cut_bounds"]["x0_mm"])
    signed = points[:,0] + slope*(points[:,1]-150.)
    pairs = spec["graph"]["joint_pairs"]
    tol = task["sampling"]["tolerance_mm"] * math.hypot(1., slope)
    lo = max(lo, max(signed[i]+tol for i,p in enumerate(pairs) if "G" in p))
    hi = min(hi, min(signed[i]-tol for i,p in enumerate(pairs) if "W" in p))
    if lo > hi:
        return None
    x0 = float(np.clip(spec["cut"]["x0_mm"] + rng.normal(0., radius), lo, hi))
    if x0 == lo or x0 == hi:
        x0 = float((lo + hi)/2)
    spec["cut"] = {"s": slope, "x0_mm": x0}
    return spec


def _evidence_summary(trial):
    return {"spec": trial["spec"], "drive": trial["drive"], "evidence": trial["evidence"],
            "boundary": boundary_margins(trial["geometry"].task, trial["spec"])}


def refine_candidate(record, *, max_evals=75, seed=20261117, allow_tier2_wing_drive=True,
                     qualify=True):
    """Repair traced contact before improving loads on the same assembly branch."""
    from .constructor import INDEPENDENT

    if max_evals < 0:
        raise ValueError("INVALID_REFINEMENT_BUDGET")
    task = record["task"]
    original = canonicalize_spec(task, record["spec"])
    parent = record.get("lineage") or {}
    fresh = (parent.get("origin") == INDEPENDENT and not parent.get("numeric_parents") or
             parent.get("origin") == "SAME_BRANCH_REFINEMENT" and parent.get("independent_root_id"))
    dense_step = min(.25, task["sampling"]["step_deg"])
    target = abs(task["target_fold_angle_deg"])
    scale = _wing_scale(task)

    def survey(spec, step, shape_choice):
        return _survey(task, spec, step=step, seconds=5., infer_shapes=shape_choice,
                       allow_tier2=allow_tier2_wing_drive)

    before = survey(declare_port_paths(task, original) if fresh else original, dense_step, False)
    before_summary = _evidence_summary(before)
    if not fresh:
        return {**record, "feasible": bool(before["drive"])}, {
            "status": "HISTORICAL_REFERENCE_RECHECK_ONLY", "before": before_summary, "after": before_summary,
            "after_passed_dense": bool(before["drive"]), "evaluations_run": 0, "cad_starts": 0,
        }

    fast_step = max(dense_step, target/25.)
    base = survey(original, fast_step, True)
    phase_a = before
    dense = survey(original, dense_step, True) if base["drive"] else before
    if dense["drive"] and not before["drive"]:
        phase_a = dense
    if before["drive"] and not base["drive"]:
        base = before
    rng = np.random.default_rng([seed, int(record["id"][:8], 16)])
    evaluations = []
    matrix = _deployment_matrix((dense if dense["drive"] else base)["spec"], scale)
    stage_b_anchor = _load_vector(dense["drive"]) if dense["drive"] else None
    quality_floor = np.finfo(float).eps
    for i in range(max_evals):
        phase = "B" if dense["drive"] else "A"
        # Dimensions only control proposal radius. All eligibility comes from
        # the physical constraints and the actual path checks.
        span = task["aircraft"]["LG"] + task["aircraft"]["LW"]
        radius = span * (.22 if phase == "A" else .07) * np.exp(-2*i/max(1, max_evals))
        start = dense if phase == "B" else base
        proposal = _proposal(start, task, rng, i, radius)
        if proposal is None:
            evaluations.append({"phase": phase, "result": "EMPTY_INSTALLATION_CUT_INTERVAL"})
            continue
        changed = _deployment_matrix(proposal, scale)
        if not _same_deployed_branch(matrix, changed):
            evaluations.append({"phase": phase, "result": "DEPLOYED_BRANCH_NOT_PRESERVED"})
            continue
        try:
            quick = survey(proposal, fast_step, True)
        except ValueError as exc:
            evaluations.append({"phase": phase, "result": str(exc)})
            continue
        row = {"phase": phase, "result": quick["evidence"]["reason"],
               "first_failure_witness": quick["evidence"]["first_failure_witness"]}
        evaluations.append(row)
        if phase == "A":
            if _repair_rank(quick, target, scale) > _repair_rank(base, target, scale):
                base, matrix = quick, changed
                row["advanced"] = True
            if quick["drive"]:
                checked = survey(proposal, dense_step, True)
                if checked["drive"]:
                    dense = phase_a = checked
                    matrix = changed
                    stage_b_anchor = _load_vector(checked["drive"])
                    row["dense_pass"] = True
            continue
        if not quick["drive"]:
            continue
        incumbent = _load_vector(dense["drive"])
        proposed = _load_vector(quick["drive"])
        if np.all(proposed >= incumbent):
            continue
        normalization = np.maximum(stage_b_anchor, quality_floor)
        old_load = np.log1p(incumbent/normalization).sum()
        checked = survey(proposal, dense_step, True)
        if checked["drive"]:
            actual = _load_vector(checked["drive"])
            if not np.all(actual >= incumbent) and np.log1p(actual/normalization).sum() < old_load:
                dense, matrix = checked, changed
                row["advanced"] = True

    best = dense if dense["drive"] else base
    drive, review, audit = (None, None, None)
    if dense["drive"]:
        drive, review, audit = _review_trial(dense, actual_drive=True) if qualify else (dense["drive"], None, None)
        if qualify and drive is None and phase_a["drive"] and phase_a["spec"] != dense["spec"]:
            recovered, evidence, earlier = _review_trial(phase_a, actual_drive=True)
            if recovered:
                best, drive, review, audit = phase_a, recovered, evidence, earlier
    result = {**record, "spec": best["spec"], "feasible": drive is not None}
    if drive:
        result.update(drive_joint=drive["drive_joint"], drive_pair=drive["drive_pair"],
                      drive_tier=drive["tier"], delta_deg=drive["delta_deg"], seed_delta_deg=drive["delta_deg"])
        result["id"] = identity({"task": task_key(task), "spec": result["spec"], "drive": drive["drive_pair"],
                                 "delta": drive["delta_deg"]})
        result["lineage"] = {"origin": "SAME_BRANCH_REFINEMENT", "numeric_parents": [record["id"]],
                             "independent_root_id": parent.get("independent_root_id", record["id"])}
    outcome = _evidence_summary(best)
    result["refiner_metrics"] = {
        "sampled_path_verified": bool(dense["drive"]), "forward_drive_verified": bool(audit),
        "status_reason": (review or {}).get("reason", best["evidence"]["reason"]),
        "path_peak_kappa": drive["path_peak_kappa"] if drive else None,
        "path_peak_joint_reaction_N": drive["path_peak_joint_reaction_N"] if drive else None,
        "path_peak_unit_torque_Nm": drive["path_peak_unit_torque_Nm"] if drive else None,
        "evaluations_run": len(evaluations), "cad_starts": 0,
    }
    if review:
        result["engineering_review"] = review
    return result, {
        "status": "SAME_BRANCH_REFINEMENT", "before": before_summary, "after": outcome,
        "geometry_before_dense": before["evidence"]["geometry_passed"],
        "geometry_after_dense": dense["evidence"]["geometry_passed"],
        "after_passed_dense": bool(dense["drive"]), "qualified": drive is not None and _qualified_review(review or {}),
        "evaluations_run": len(evaluations), "proposals": evaluations, "cad_starts": 0,
    }

def review_pipeline_candidate(record):
    """Confirm the selected physical shape under the separately driven dense path."""
    task = record["task"]
    dense = _survey(task, record["spec"], step=min(.25, task["sampling"]["step_deg"]), seconds=10.,
                    infer_shapes=False, allow_tier2=True)
    if not dense["drive"]:
        return None, {"reason":dense["evidence"]["reason"], "refinement_geometry":dense["evidence"]}
    drive, review, checked = _review_trial(dense, actual_drive=True, seconds=10.)
    if not drive:
        return None, review or {"reason":"INDEPENDENT_DRIVE_UNRESOLVED"}
    qualified = {**record, "drive_joint":drive["drive_joint"],"drive_pair":drive["drive_pair"],
                 "delta_deg":drive["delta_deg"],"seed_delta_deg":drive["delta_deg"],"drive_tier":drive["tier"]}
    qualified["id"] = identity({"task":task_key(task),"spec":qualified["spec"],"drive":drive["drive_pair"],"delta":drive["delta_deg"]})
    qualified["engineering_review"] = review
    qualified["refiner_metrics"] = {
        **record["refiner_metrics"], "forward_drive_verified":bool(checked),
        **{metric:drive[metric] for metric in (
            "path_peak_kappa","path_peak_joint_reaction_N","path_peak_unit_torque_Nm",
        )},
    }
    return qualified, review
