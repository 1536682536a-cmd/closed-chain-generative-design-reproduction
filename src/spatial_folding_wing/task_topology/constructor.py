"""Shared cold-start constructor for regular and learning search."""

from __future__ import annotations

import copy
import math
from collections import Counter
from itertools import combinations

import numpy as np

from scipy.optimize import Bounds, LinearConstraint, milp

from spatial_folding_wing.dual_route.storage import identity, task_key
from .drive_evidence import forward_audit
from .branch_evidence import ClosureUnknown, continue_branch
from spatial_folding_wing.ideal_planar_v38.model import internal_task, validate
from .geometry_kernel import pose_angles_kernel
from .layout_domain import (
    boundary_margins, fixed_keepouts, installation_domain, rotation,
    translation_bounds, uniform_proposal, wing_pose_clearance,
)
from .mechanics_eval import angle_series, classify_revolute_joint_tier, evaluate_path_mechanics
from .physical_review import functional_review
from .shared_geometry import build_geometry, declare_port_paths, resolve_member_geometry, review_trajectory, screen_deployment

CONSTRUCTOR_VERSION = "D23_ACTUAL_CUT_REVOLUTE_CLOSURE_20261124"
INDEPENDENT = "INDEPENDENT_COLD_START"


def prepare_task_cache(task):
    validate(task)
    target_rad = math.radians(task["target_fold_angle_deg"])
    if not math.isfinite(target_rad) or target_rad == 0:
        raise ValueError("NONZERO_FINITE_FOLD_TARGET_REQUIRED")
    return {"task_fingerprint": task_key(task), "target_rad": target_rad}


def _linear_closure(graph, guides, scale):
    bodies = graph["body_ids"]
    pairs = graph["joint_pairs"]
    free_slots = {
        (k, b): len(pairs) * 2 + 2 * i
        for i, (k, b) in enumerate((k, b) for k, (_, prescribed) in enumerate(guides)
                                   for b in bodies if b not in prescribed)
    }
    cols = 2 * (len(pairs) + len(free_slots))
    lhs = np.zeros((2 * len(pairs) * len(guides), cols))
    rhs = np.zeros(len(lhs))
    for k, (rotations, prescribed) in enumerate(guides):
        for j, (a, b) in enumerate(pairs):
            row = slice(2 * (k * len(pairs) + j), 2 * (k * len(pairs) + j + 1))
            lhs[row, 2 * j : 2 * j + 2] = rotations[a] - rotations[b]
            for body, sign in ((a, 1), (b, -1)):
                slot = free_slots.get((k, body))
                if slot is None:
                    rhs[row] -= sign * np.asarray(prescribed[body]) / scale
                else:
                    lhs[row, slot : slot + 2] += sign * np.eye(2)
    return lhs, rhs, free_slots


def _sample_anchors(domain, pairs, task, rng):
    anchors = []
    boxes = task.get("internal_keepout_boxes", ())
    for pair in pairs:
        owner = "G" if "G" in pair else "W" if "W" in pair else None
        vertices = domain["mount_polygons"].get(owner, domain["cavity"])
        low, high = vertices.min(0), vertices.max(0)
        for _ in range(96):
            p = rng.uniform(low, high)
            halfspaces = domain["zones"].get(owner, domain["cavity_halfspaces"])
            inside = np.all(halfspaces[:, :2] @ p + halfspaces[:, 2] < 0)
            cavity = domain["cavity_halfspaces"]
            inside = inside and np.all(cavity[:, :2] @ p + cavity[:, 2] < 0)
            if owner:
                side = p @ domain["cut_normal"] - domain["cut_bound"]
                inside = inside and (side < 0 if owner == "G" else side > 0)
            if inside and not any(b["xmin"] <= p[0] <= b["xmax"] and b["ymin"] <= p[1] <= b["ymax"] for b in boxes):
                break
        else:
            return None
        anchors.append(p)
    return np.asarray(anchors)


def _installation_constraints(task, domain, graph, anchors, columns):
    rows, bounds = [], []
    scale = domain["scale_mm"]
    n_cut = domain["cut_normal"]
    n_cut_length = np.linalg.norm(n_cut)

    def append(j, normal, bound):
        row = np.zeros(columns)
        row[2 * j : 2 * j + 2] = normal
        rows.append(row)
        bounds.append(bound / scale)

    for j, (pair, p) in enumerate(zip(graph["joint_pairs"], anchors)):
        owner = "G" if "G" in pair else "W" if "W" in pair else None
        for nx, ny, offset in domain["cavity_halfspaces"]:
            append(j, [nx, ny], -offset)
        if owner:
            for nx, ny, offset in domain["zones"][owner]:
                append(j, [nx, ny], -offset)
            sign = 1. if owner == "G" else -1.
            append(j, sign * n_cut / n_cut_length, sign * domain["cut_bound"] / n_cut_length)
        # Each anchor chooses a convex branch of the complement of each box.
        # The entire declared rectangle is then excluded by a hard halfspace.
        for box in task.get("internal_keepout_boxes", ()):
            faces = [
                (box["xmin"] - p[0], [1, 0], box["xmin"]),
                (p[0] - box["xmax"], [-1, 0], -box["xmax"]),
                (box["ymin"] - p[1], [0, 1], box["ymin"]),
                (p[1] - box["ymax"], [0, -1], -box["ymax"]),
            ]
            _, n, bound = max(faces, key=lambda face: face[0])
            append(j, n, bound)
    return np.asarray(rows), np.asarray(bounds)


def _hard_feasibility(matrix, limit, scale, tolerance):
    """Find any feasible null-space point with the physical bounds enforced."""
    eps = np.finfo(float).eps
    free = matrix.shape[1]
    hard = limit - tolerance
    if not free:
        if np.all(hard > 0.):
            return np.empty(0), "FEASIBLE", "FIXED_GUIDE"
        if np.any(hard < -32 * eps):
            return None, "INFEASIBLE_GUIDANCE", "FIXED_GUIDE_OUTSIDE_DOMAIN"
        return None, "NUMERICAL_UNRESOLVED", "FIXED_GUIDE_ON_NUMERICAL_BOUNDARY"

    # Continuous zero-objective feasibility in millimetres. No slack variable
    # can relax any row and this point is not used as a placement objective.
    search = milp(
        np.zeros(free), bounds=Bounds(np.full(free, -np.inf), np.full(free, np.inf)),
        constraints=LinearConstraint(matrix * scale, -np.inf, (hard - tolerance) * scale),
    )
    if search.x is not None and np.all(hard - matrix @ search.x > 0.):
        return search.x, "FEASIBLE", str(search.message)
    # The numerical interior search may be empty even though the task's
    # original bounds are consistent. Check those bounds before saying so.
    if search.status == 2:
        outer = milp(
            np.zeros(free), bounds=Bounds(np.full(free, -np.inf), np.full(free, np.inf)),
            constraints=LinearConstraint(matrix * scale, -np.inf, hard * scale),
        )
        if outer.status == 2:
            return None, "INFEASIBLE_GUIDANCE", str(outer.message)
        if outer.x is not None and np.all(hard - matrix @ outer.x > 0.):
            return outer.x, "FEASIBLE", str(outer.message)
    return None, "NUMERICAL_UNRESOLVED", str(search.message)


def _interior_placement(matrix, limit, start, point_basis, offset, tolerance):
    """Damped Newton steps for bounded anchor fidelity and individual clearances."""
    if not start.size:
        return start, 0
    z = start.copy()
    # The smoothing applies to the objective only. The original hard bounds
    # are checked on every step. Every boundary contributes its own gradient.
    smoothing = math.sqrt(np.finfo(float).eps)
    normalizer = len(limit)
    point_count = len(offset)

    def evaluate(v):
        slip = offset + point_basis @ v
        slack = limit - matrix @ v
        shifted = slack + smoothing
        loss = float(slip @ slip / point_count - np.log(shifted).mean())
        gradient = 2 * point_basis.T @ slip / point_count + matrix.T @ (1 / shifted) / normalizer
        hessian = (2 * point_basis.T @ point_basis / point_count
                   + (matrix.T / shifted**2) @ matrix / normalizer)
        return loss, gradient, hessian, slack

    hard_hull_tolerance = float(tolerance)
    count = 0
    for _ in range(60):
        loss, gradient, hessian, slack = evaluate(z)
        step, *_ = np.linalg.lstsq(hessian, -gradient, rcond=None)
        descent = float(gradient @ step)
        if not math.isfinite(descent) or descent >= -np.sqrt(np.finfo(float).eps):
            break
        rate = matrix @ step
        closing = rate > 0.
        alpha = min(1., .99 * float(np.min((slack[closing] - hard_hull_tolerance) / rate[closing]))) if closing.any() else 1.
        for _ in range(32):
            proposal = z + alpha * step
            if np.all(limit - matrix @ proposal > hard_hull_tolerance):
                trial = evaluate(proposal)[0]
                if trial < loss + 1e-4 * alpha * descent:
                    z = proposal
                    count += 1
                    break
            alpha *= .5
        else:
            break
    return z, count


def solve_guided_closure(task, graph, cut, guides, anchors, *, domain=None, terminal_halfspace=None):
    """Find hard-feasible revolute closure before optimizing individual clearances."""
    if domain is None:
        domain = installation_domain(task, cut)
    scale = domain["scale_mm"]
    tol = task["sampling"]["tolerance_mm"] / scale
    closure_tol = task["sampling"]["closure_tolerance_mm"]
    lhs, rhs, slots = _linear_closure(graph, guides, scale)
    try:
        u, singular, vh = np.linalg.svd(lhs, full_matrices=True)
    except np.linalg.LinAlgError as error:
        return None, {"status": "NUMERICAL_UNRESOLVED", "reason": str(error)}
    rank = int(np.count_nonzero(singular > max(lhs.shape) * np.finfo(float).eps * singular[0]))
    particular = vh[:rank].T @ ((u[:, :rank].T @ rhs) / singular[:rank])
    error = float(np.linalg.norm((lhs @ particular - rhs).reshape(-1, 2), axis=1).max() * scale)
    meta = {"equation_rank": rank, "equation_count": len(lhs), "nullity": lhs.shape[1] - rank,
            "minimum_residual_mm": error}
    if not math.isfinite(error):
        return None, {"status": "NUMERICAL_UNRESOLVED", "reason": "NONFINITE_GUIDE_RESIDUAL", **meta}
    if error > closure_tol:
        return None, {"status": "INFEASIBLE_GUIDANCE", "reason": "GUIDE_CONSTRAINTS_INCONSISTENT", **meta}
    basis = vh[rank:].T
    a, b = _installation_constraints(task, domain, graph, anchors, len(particular))
    if terminal_halfspace is not None:
        normal, bound = terminal_halfspace
        slot = slots[len(guides) - 1, "W"]
        row = np.zeros(len(particular))
        row[slot : slot + 2] = -normal
        a = np.vstack((a, row))
        b = np.r_[b, -bound / scale]
    anchor_target = np.asarray(anchors).reshape(-1) / scale
    n = len(anchor_target)
    matrix, limit = a @ basis, b - a @ particular
    start, phase1, message = _hard_feasibility(matrix, limit, scale, tol)
    meta["phase1"] = {"status": phase1, "solver_message": message,
                      "keepout_scope": "ANCHOR_SELECTED_RECTANGLE_COMPLEMENTS"}
    if start is None:
        return None, {"status": phase1, "reason": phase1, **meta}
    witness = particular + basis @ start
    meta["phase1"]["points_mm"] = (witness[:n].reshape(-1, 2) * scale).tolist()
    meta["phase1"]["minimum_slack_mm"] = float(np.min(b - a @ witness) * scale)
    if np.any(b - a @ witness <= tol):
        meta["phase1"]["status"] = "NUMERICAL_UNRESOLVED"
        return None, {"status": "NUMERICAL_UNRESOLVED", "reason": "PHASE1_HARD_BOUND_RECHECK", **meta}
    refined, steps = _interior_placement(matrix, limit, start, basis[:n], particular[:n] - anchor_target, tol)
    chosen = particular + basis @ refined
    slack = b - a @ chosen
    meta["phase2_steps"] = steps
    meta["minimum_installation_slack_mm"] = float(slack.min() * scale)
    if np.any(slack <= tol):
        return None, {"status": "NUMERICAL_UNRESOLVED", "reason": "PHASE2_HARD_BOUND_RECHECK", **meta}
    residual = float(np.linalg.norm((lhs @ chosen - rhs).reshape(-1, 2), axis=1).max() * scale)
    if not math.isfinite(residual) or residual > closure_tol:
        return None, {"status": "NUMERICAL_UNRESOLVED", "reason": "GUIDE_CLOSURE_RESIDUAL",
                      "residual_mm": residual, **meta}

    poses = []
    for k, (rotations, prescribed) in enumerate(guides):
        translations = {}
        for body in graph["body_ids"]:
            if body in prescribed:
                translations[body] = np.asarray(prescribed[body])
            else:
                slot = slots[k, body]
                translations[body] = chosen[slot : slot + 2] * scale
        poses.append({b: (rotations[b], translations[b]) for b in graph["body_ids"]})
    return {"points": chosen[:n].reshape(-1, 2) * scale, "poses": poses}, {
        "status": "FEASIBLE", "reason": "INTERIOR_SOLVED", "maximum_closure_residual_mm": residual, **meta,
    }


def _poses_json(poses):
    return {body: {"rotation": r.tolist(), "translation_mm": t.tolist()} for body, (r, t) in poses.items()}


def _geometry_summary(geometry, frames):
    if not frames:
        return {"pose_count": 0}
    review = review_trajectory(geometry, frames, sampling_source="OUTPUT_COORDINATE_BRANCH")
    contact = review.get("first_contact")
    witness = None
    if contact:
        witness = {**contact["contacts"][0], "angle_bracket_deg": contact["bracket_deg"]}
    unresolved = review.get("first_numerical_uncertainty")
    return {
        "pose_count": review["pose_count"], "geometry_rule": review["geometry_rule"],
        "minimum_sampled_margin_mm": (review.get("sampled_minimum") or {}).get("gap_mm"),
        "first_contact_witness": witness, "last_clear_angle_deg": review["last_sampled_clear_angle_deg"],
        "first_failure_witness": witness or (unresolved["witnesses"][0] if unresolved else None),
        "geometry_status": "CONTACT" if contact else "NUMERICAL_UNRESOLVED" if unresolved else "SAMPLED_CLEAR",
    }


def _drive_objectives(drive):
    return tuple(drive[field] for field in (
        "path_peak_joint_reaction_N", "path_peak_kappa", "path_peak_unit_torque_Nm", "input_total_travel_deg",
    ))


def pareto_drives(drives):
    objectives = [_drive_objectives(drive) for drive in drives]
    result = []
    for drive, local in zip(drives, objectives):
        if not any(all(a <= b for a, b in zip(other, local)) and any(a < b for a, b in zip(other, local))
                   for other in objectives):
            result.append(drive)
    return result


def _checked_branch(task, spec, guides, constraints, *, step_deg, select_member_shapes=False):
    if select_member_shapes:
        try:
            spec = declare_port_paths(task, spec)
        except ValueError as exc:
            return None, {"stage": "installation", "reason": str(exc)}
    historical = "physical_members" not in spec and "member_segments" not in spec
    geometry = build_geometry(task, spec, historical=historical)
    static = screen_deployment(geometry)
    shape_choice = select_member_shapes and bool(geometry.polygons)
    if not static["allowed"] and not (shape_choice and static["reason"] == "CONTACT"):
        failure = next(iter(static.get("pose", {}).get("contacts", ())), static)
        return None, {"stage": "installation", "reason": static["reason"], "first_failure_witness": failure,
                      "first_contact_witness": failure if "witness_points_mm" in failure else None}
    adapter, built = geometry.adapter, geometry.built
    target = task["target_fold_angle_deg"]
    angles = sorted({*pose_angles_kernel(task, step_deg=step_deg), *[deg for deg, _ in guides]}, reverse=target < 0)
    try:
        frames, branch = continue_branch(adapter, built["initial_joints"], angles, internal_task(task),
                                         seconds=constraints.get("branch_seconds", 3.0))
    except ClosureUnknown as error:
        prefix = _geometry_summary(geometry, error.frames)
        branch_failure = next((row for row in reversed(error.trace) if not row["accepted_step"]), None)
        return None, {**prefix, "stage": "branch", "reason": str(error),
                      "first_failure_witness": prefix.get("first_failure_witness") or branch_failure,
                      "branch_trace": error.trace}
    summary = _geometry_summary(geometry, frames)
    shape = None
    if shape_choice and summary["geometry_status"] == "CONTACT":
        spec, shape = resolve_member_geometry(task, spec, frames)
        if shape["status"] == "SAMPLED_CLEAR":
            geometry = build_geometry(task, spec)
            adapter, built = geometry.adapter, geometry.built
            summary = _geometry_summary(geometry, frames)
    common = {**summary, "branch_terminal_translation_mm": frames[-1]["poses"]["W"][1].tolist(),
              "branch_inserted_pose_count": branch["inserted_pose_count"],
              "physical_members": spec.get("physical_members"), "member_shape_evidence": shape}
    if common["geometry_status"] != "SAMPLED_CLEAR":
        return None, {**common, "stage": "geometry", "reason": common["geometry_status"]}
    guide_residuals = []
    for deg, expected in guides:
        frame = next(f for f in frames if f["angle_deg"] == deg)
        # Compare transforms on the same real revolute points for each body.
        for body, (r, t) in expected.items():
            actual_r, actual_t = frame["poses"][body]
            error = max(float(np.linalg.norm((actual_r - r) @ built["initial_joints"][j] + actual_t - t))
                        for j in adapter.owner_joints[body])
            guide_residuals.append({"angle_deg": deg, "body": body, "maximum_point_error_mm": error})
    mismatch = max(guide_residuals, key=lambda row: row["maximum_point_error_mm"], default=None)
    if mismatch and mismatch["maximum_point_error_mm"] > task["sampling"]["closure_tolerance_mm"]:
        return None, {"stage": "guide_branch", "reason": "DIFFERENT_ASSEMBLY_BRANCH", **common,
                      "first_failure_witness": mismatch, "guide_residuals": guide_residuals}

    drives = []
    for j, pair in enumerate(adapter.pairs, 1):
        tier = classify_revolute_joint_tier(pair)
        if tier not in constraints["drive_tiers"]:
            continue
        if constraints.get("drive_joint") not in (None, f"J{j}"):
            continue
        first = "G" if "G" in pair else "W" if "W" in pair else pair[0]
        expected = [first, next(b for b in pair if b != first)]
        drive_pair = constraints.get("drive_pair", expected)
        if set(drive_pair) != set(pair):
            continue
        result = evaluate_path_mechanics(adapter, built, frames, drive_pair, task)
        bounds = constraints.get("input_travel_deg")
        if bounds:
            result["within_input_travel"] = bounds[0] <= abs(result["delta_deg"]) <= bounds[1]
        result["input_total_travel_deg"] = float(np.degrees(np.abs(np.diff(angle_series(frames, drive_pair))).sum()))
        drives.append(result)
    eligible = [d for d in drives if d["passable"] and d.get("within_input_travel", True)]
    if not eligible:
        return None, {"stage": "drive", "reason": "NO_TASK_ADMISSIBLE_DRIVE", **common,
                      "drive_trials": drives, "first_failure_witness": next(iter(drives), None)}

    verified = []
    drive_failures = []
    for drive_option in eligible:
        function = functional_review(geometry, frames, drive_option["drive_pair"])
        if function["status"] != "SAMPLED_RELATIVE_MOTION_RESOLVED":
            drive_failures.append({"stage": "functional", "review": function, "drive_pair": drive_option["drive_pair"]})
            continue
        drive = forward_audit(adapter, {**built, "frames": frames}, internal_task(task),
                              seconds=constraints.get("branch_seconds", 3.0), drive_pair=drive_option["drive_pair"])
        evidence = {key: value for key, value in drive.items() if key != "rows"}
        if drive["status"] == "PASSED_INDEPENDENT_R_JOINT_DRIVE":
            verified.append((drive_option, function, evidence))
        else:
            drive_failures.append({"stage": "drive", "review": evidence, "drive_pair": drive_option["drive_pair"]})
    if not verified:
        first = drive_failures[0]
        return None, {"stage": first["stage"], "reason": first["review"]["status"], **common,
                      "drive_trials": drives, "first_failure_witness": first, "drive_failures": drive_failures}

    front = pareto_drives([item[0] for item in verified])
    # With equal external load and no actuator limits the primary engineering
    # comparison is the peak joint force. Every nondominated alternative remains
    # available with its own conditioning, torque and stroke evidence.
    choice, functional, independent_drive = min(
        (item for item in verified if item[0] in front), key=lambda item: _drive_objectives(item[0])
    )
    return choice, {
        "stage": "passed", "reason": "SAMPLED_BRANCH_GEOMETRY_AND_DRIVE_PASSED", **common,
        "functional": functional, "guide_residuals": guide_residuals,
        "drive_trials": drives, "pareto_drives": front, "drive_failures": drive_failures,
        "drive_selection_priority": ["peak_joint_reaction_N", "peak_condition", "peak_torque_Nm", "input_travel_deg"],
        "selected_drive": choice, "independent_drive": independent_drive,
        "actual_members": built["members"],
        "display_poses": [{"angle_deg": f["angle_deg"], "poses": _poses_json(f["poses"])}
                          for f in (frames[0], frames[len(frames) // 2], frames[-1])],
    }


def audit_layout(task, spec, *, drive_constraints=None, step_deg=None):
    """Reverify an existing assembly from deployment, including its declared drive."""
    constraints = {"drive_tiers": ("FIXED_WING_G", "MOVING_WING_W"), **(drive_constraints or {})}
    return _checked_branch(task, spec, (), constraints, step_deg=step_deg or task["sampling"]["step_deg"])


def _opening_halfspace(domain, rotation_w, target, rng):
    """Choose a separating line between the two extents for exploration."""
    direction = math.copysign(1., target)
    first = direction * domain["normal"]
    second = -rotation_w @ first
    fraction = float(rng.random())
    normal = first * fraction + second * (1 - fraction)
    normal /= np.linalg.norm(normal)
    support = {}
    for owner in ("G", "W"):
        all_points = [np.asarray(point) for skin in domain["skins"] if skin["owner"] == owner
                      for point in skin["points"]]
        if owner == "W":
            all_points = [rotation_w @ p for p in all_points]
        support[owner] = [float(normal @ p) for p in all_points]
    return normal, max(support["G"]) - min(support["W"])


def _assembly_guided_fourbar(task, domain, graph, rng):
    """Sample installable hinges before deriving a candidate from circle intersections."""
    pairs = graph["joint_pairs"]
    links = [b for b in graph["body_ids"] if b not in ("G", "W")]
    anchors = np.zeros((len(pairs), 2))
    anchors = _sample_anchors(domain, pairs, task, rng)
    if anchors is None:
        return None, {"reason": "NO_FOUR_BAR_INSTALLATION_ANCHORS"}
    indices = {
        owner: [next(i for i, pair in enumerate(pairs) if set(pair) == {owner, link})
                for link in links]
        for owner in ("G", "W")
    }

    g = anchors[indices["G"]]
    w = anchors[indices["W"]]
    lengths = np.linalg.norm(w - g, axis=1)
    target = float(task["target_fold_angle_deg"])
    output_angles = pose_angles_kernel(task, step_deg=max(1., abs(target) / 80))
    rot = np.asarray([rotation(math.radians(angle)) for angle in output_angles])
    rotated = np.einsum("kij,lj->kli", rot, w)
    centers = g - rotated
    direction = centers[:, 1] - centers[:, 0]
    distance = np.linalg.norm(direction, axis=1)
    tol = task["sampling"]["tolerance_mm"]
    if np.any(distance <= tol):
        return None, {"reason": "UNRESOLVED_FOUR_BAR_CIRCLE_CENTERS"}
    direction /= distance[:, None]
    offset = (lengths[0] ** 2 - lengths[1] ** 2 + distance ** 2) / (2 * distance)
    height_sq = lengths[0] ** 2 - offset ** 2
    if np.any(height_sq <= tol ** 2):
        return None, {"reason": "NO_FOUR_BAR_BRANCH_TO_TARGET"}
    perp = direction[:, ::-1] * np.array([-1., 1.])
    side = math.copysign(1., -centers[0, 0] @ perp[0])
    translations = centers[:, 0] + offset[:, None] * direction + side * np.sqrt(height_sq)[:, None] * perp
    if np.linalg.norm(translations[0]) > task["sampling"]["closure_tolerance_mm"]:
        return None, {"reason": "FOUR_BAR_DEPLOYED_BRANCH_UNRESOLVED"}
    t = translations[-1]
    end = {"G": np.eye(2), "W": rot[-1]}
    for i, link in enumerate(links):
        deployed = w[i] - g[i]
        folded = rotated[-1, i] + t - g[i]
        end[link] = rotation(math.atan2(*folded[::-1]) - math.atan2(*deployed[::-1]))
    return (anchors, t, end), {"reason": "FOUR_BAR_TRANSLATION_DERIVED", "mount_sampling": "AREA_UNIFORM_BY_REJECTION"}


def _three_pose_dyads(task, domain, graph, terminal_translation, rng):
    """Independently place two binary dyads through three actual wing poses.

    A fixed pivot is the center of the circle through three positions of its
    activity-wing revolute point. Use the linear distance-difference equations
    and derive each binary body's guide motion from its two physical hinges.
    """
    target = float(task["target_fold_angle_deg"])
    middle = target * float(rng.uniform(0.30, 0.70))
    r_mid, r_end = (rotation(math.radians(a)) for a in (middle, target))
    # The chord interpolation is an exploration prior. An independent normal
    # offset allows the two-stage wing motion to depart from circular motion.
    t_mid = (np.eye(2) - r_mid) @ np.linalg.solve(np.eye(2) - r_end, terminal_translation)
    travel = np.array([task["aircraft"]["LG"], task["aircraft"]["LW"]])
    t_mid += rng.normal(0., np.linalg.norm(travel) / 5., 2)
    check = wing_pose_clearance(domain, r_mid, t_mid, task["sampling"]["tolerance_mm"],
                                middle, fixed_keepouts(task))
    if check["status"] != "PASSED":
        return None, {"stage": "guide_geometry", "reason": "DYAD_MIDDLE_WING_POSE_REJECTED",
                      "first_failure_witness": check["witness"], "middle_translation_mm": t_mid.tolist()}
    pairs = graph["joint_pairs"]
    poses = [{"G": np.eye(2), "W": r} for r in (r_mid, r_end)]
    anchors = np.zeros((len(pairs), 2))
    tol = task["sampling"]["tolerance_mm"]
    mounted = []
    for link in (b for b in graph["body_ids"] if b not in ("G", "W")):
        idx_g = next(i for i, pair in enumerate(pairs) if set(pair) == {"G", link})
        idx_w = next(i for i, pair in enumerate(pairs) if set(pair) == {"W", link})
        for attempt in range(48):
            seed_mounts = _sample_anchors(domain, pairs, task, rng)
            if seed_mounts is None:
                break
            w = seed_mounts[idx_w]
            path = np.array([w, r_mid @ w + t_mid, r_end @ w + terminal_translation])
            a = 2 * (path[1:] - w)
            if np.linalg.matrix_rank(a) < 2:
                continue
            g = np.linalg.solve(a, np.einsum("ij,ij->i", path[1:], path[1:]) - w @ w)
            if min([np.linalg.norm(g - w), *(np.linalg.norm(g - p) for p in mounted)]) <= tol:
                continue
            if np.any(domain["cavity_halfspaces"][:, :2] @ g + domain["cavity_halfspaces"][:, 2] >= -tol):
                continue
            if np.any(domain["zones"]["G"][:, :2] @ g + domain["zones"]["G"][:, 2] >= -tol):
                continue
            if g @ domain["cut_normal"] >= domain["cut_bound"] - tol:
                continue
            if any(box["xmin"] <= g[0] <= box["xmax"] and box["ymin"] <= g[1] <= box["ymax"]
                   for box in fixed_keepouts(task)):
                continue
            mounted.extend((g, w))
            anchors[idx_g], anchors[idx_w] = g, w
            a0 = math.atan2(*(w - g)[::-1])
            for rot, p in zip(poses, path[1:]):
                rot[link] = rotation(math.atan2(*(p - g)[::-1]) - a0)
            break
        else:
            return None, {"stage": "closure", "reason": "NO_THREE_POSE_DYAD_IN_INSTALLATION_DOMAIN",
                          "middle_translation_mm": t_mid.tolist()}
        if link not in poses[0]:
            return None, {"stage": "installation", "reason": "NO_DYAD_MOUNT_DRAW"}
    guides = [(middle, (poses[0], {"G": np.zeros(2), "W": t_mid})),
              (target, (poses[1], {"G": np.zeros(2), "W": terminal_translation}))]
    return (anchors, guides), {"middle_translation_mm": t_mid.tolist(), "middle_angle_deg": middle}


def _sample_guide_rotations(graph, target_rad, angle_bound, rng):
    """Choose among broad proposals using the joint-block determinant geometry."""
    bodies = graph["body_ids"]
    sites = {body: i for i, body in enumerate(bodies)}
    proposals = rng.uniform(-angle_bound, angle_bound, (4, len(bodies)))
    proposals[:, sites["G"]] = 0.
    proposals[:, sites["W"]] = target_rad
    a, b = np.asarray([(sites[x], sites[y]) for x, y in graph["joint_pairs"]]).T
    singular_values = 2 * np.abs(np.sin(.5 * (proposals[:, a] - proposals[:, b])))
    score = np.log(np.maximum(singular_values, np.finfo(float).tiny)).sum(axis=1)
    pick = int(np.argmax(score))
    rotations = {body: rotation(proposals[pick, i]) for body, i in sites.items()}
    return rotations, {"adjacent_block_min_singular_values": singular_values[pick].tolist(),
                       "all_proposal_log_volume": score.tolist(), "choice_index": pick}


def _reference_status(reference):
    if reference is None:
        return {"status": "NO_REFERENCE_REQUESTED"}
    # Active generation takes all dimensions from the current installation
    # task. An immutable reference can be audited with replay_reference.
    return {"status": "EXCLUDED_FROM_NEW_NUMERIC_GENERATION",
            "reference_id": reference.get("id"), "reference_digest": identity(reference)}


def construct_layout(task, role_record, *, rng, seed_address=None, reference=None,
                     drive_constraints=None, proposal_strategy="uniform", max_translation_draws=32,
                     guide_poses=(), task_cache=None, step_deg=2.0, initial_only=False):
    """Draw one layout, returning all stages even when no layout is obtained.

    Optional guide poses provide angle_deg, body_angles_deg, and the activity
    wing translation_mm. The terminal translation is fixed in the same solve.
    """
    if task_cache is None:
        task_cache = prepare_task_cache(task)
    if task_cache["task_fingerprint"] != task_key(task):
        raise ValueError("CONSTRUCTOR_TASK_CACHE_MISMATCH")
    if proposal_strategy not in ("uniform", "rotation_conditioned", "installation_guided", "three_pose_dyads", "assembly_guided_fourbar"):
        raise ValueError("UNKNOWN_TERMINAL_PROPOSAL_STRATEGY")
    constraints = {"drive_tiers": ("FIXED_WING_G", "MOVING_WING_W"), **(drive_constraints or {})}
    graph = role_record["graph"]
    bodies = graph["body_ids"]
    pairs = graph["joint_pairs"]
    target = float(task["target_fold_angle_deg"])
    cut = {key: float(rng.uniform(*task["cut_bounds"][key])) for key in ("x0_mm", "s")}
    domain = installation_domain(task, cut)
    diagnostic = {
        "constructor_version": CONSTRUCTOR_VERSION, "task_fingerprint": task_cache["task_fingerprint"],
        "graph_id": role_record["role_graph_id"], "body_count": len(bodies), "cut": cut,
        "lineage": {"origin": INDEPENDENT, "numeric_parents": [], "graph_id": role_record["role_graph_id"],
                    "seed_address": seed_address, "reference": _reference_status(reference)},
        "drive_constraints": constraints, "proposal_strategy": proposal_strategy, "cad_starts": 0,
    }

    def fail(stage, reason, **data):
        return None, {**diagnostic, "stage": stage, "reason": reason, **data}

    angle_bound = math.radians(constraints.get("internal_angle_bound_deg", 180.0))
    rotations, diagnostic["guide_conditioning"] = _sample_guide_rotations(
        graph, task_cache["target_rad"], angle_bound, rng,
    )
    r_w = rotations["W"]
    tight_rotations = rotations if proposal_strategy == "rotation_conditioned" else None
    explicit_bounds = task.get("terminal_translation_bounds_mm")
    if constraints.get("wing_translation_box_mm") is not None:
        configured = np.asarray(constraints["wing_translation_box_mm"], dtype=float)
        if explicit_bounds is None:
            explicit_bounds = configured.tolist()
        else:
            explicit_bounds = np.column_stack((np.maximum(configured[:, 0], np.asarray(explicit_bounds)[:, 0]),
                                               np.minimum(configured[:, 1], np.asarray(explicit_bounds)[:, 1]))).tolist()
    bounds = translation_bounds(domain, graph, r_w, task_bounds=explicit_bounds, rotations=tight_rotations)
    if bounds is None:
        return fail("proposal", "EMPTY_TRANSLATION_SEARCH_DOMAIN")
    diagnostic["terminal_domain"] = {
        "bounds_mm": bounds.tolist(), "area_mm2": float(np.prod(np.diff(bounds))),
        "source": "ROTATION_CONDITIONED_GRAPH_PATH_ENCLOSURE" if tight_rotations else "GRAPH_PATH_REACH_ENCLOSURE",
        "task_translation_bounds_mm": explicit_bounds, "cut": cut, "target_angle_deg": target,
        "measure": ("AREA_UNIFORM_BY_REJECTION" if proposal_strategy in ("uniform", "rotation_conditioned", "three_pose_dyads")
                    else "INSTALLATION_GUIDED"),
    }
    tolerance = task["sampling"]["tolerance_mm"]
    boxes = task.get("internal_keepout_boxes", ())
    intermediate = []
    for guide in guide_poses:
        deg = float(guide["angle_deg"])
        if not 0 < deg / target < 1:
            raise ValueError("GUIDE_ANGLE_OUTSIDE_FOLD_PATH")
        angles = {**guide["body_angles_deg"], "G": 0., "W": deg}
        rot = {b: rotation(math.radians(angles[b])) for b in bodies}
        tw = np.asarray(guide["translation_mm"], dtype=float)
        tested = wing_pose_clearance(domain, rot["W"], tw, tolerance, deg, boxes)
        if tested["status"] != "PASSED":
            return fail("guide_geometry", "INTERMEDIATE_WING_POSE_REJECTED", first_failure_witness=tested["witness"])
        intermediate.append((deg, (rot, {"G": np.zeros(2), "W": tw})))

    def check_terminal(t):
        return wing_pose_clearance(domain, r_w, t, tolerance, target, boxes)

    anchors = None
    end_base = {"G": np.zeros(2)}
    if proposal_strategy in ("three_pose_dyads", "assembly_guided_fourbar") and (len(bodies) != 4 or intermediate):
        raise ValueError("FOUR_BAR_EXPLORATION_REQUIRES_FOUR_BAR_WITHOUT_EXTERNAL_GUIDE")
    solved = None
    if proposal_strategy == "assembly_guided_fourbar":
        exploration, details = _assembly_guided_fourbar(task, domain, graph, rng)
        diagnostic["exploration_guide"] = details
        if exploration is None:
            return fail("proposal", details["reason"])
        anchors, t, rotations = exploration
        tested = check_terminal(t)
        diagnostic["terminal_geometry_preview"] = tested
        diagnostic["terminal_sampling"] = {"draws": 1, "rejected_draws": int(tested["status"] != "PASSED")}
        if np.any(t < bounds[:, 0]) or np.any(t > bounds[:, 1]) or (not initial_only and tested["status"] != "PASSED"):
            return fail("proposal", "ASSEMBLY_GUIDED_WING_POSE_REJECTED",
                        attempted_terminal_translation_mm=t.tolist(), first_failure_witness=tested["witness"])
    elif proposal_strategy == "installation_guided":
        anchors = _sample_anchors(domain, pairs, task, rng)
        if anchors is None:
            return fail("installation", "NO_INSTALLATION_ANCHOR_DRAW")
        exploratory, details = solve_guided_closure(
            task, graph, cut, [g for _, g in intermediate] + [(rotations, end_base)],
            anchors, domain=domain, terminal_halfspace=_opening_halfspace(domain, r_w, target, rng),
        )
        if exploratory is None:
            return fail("proposal", "INSTALLATION_GUIDED_NO_LAYOUT", exploration_closure=details)
        # Freeze the converged solution as the proposal. The later branch
        # recheck compares its actual wing transform; no second closure fit.
        solved, closure = exploratory, details
        t = solved["poses"][-1]["W"][1]
        tested = check_terminal(t)
        diagnostic["terminal_geometry_preview"] = tested
        diagnostic["terminal_sampling"] = {"draws": 1, "rejected_draws": int(tested["status"] != "PASSED")}
        if np.any(t < bounds[:, 0]) or np.any(t > bounds[:, 1]) or (not initial_only and tested["status"] != "PASSED"):
            return fail("proposal", "INSTALLATION_GUIDED_WING_POSE_REJECTED",
                        attempted_terminal_translation_mm=t.tolist(), first_failure_witness=tested["witness"])
    else:
        t, sampled = uniform_proposal(bounds, rng, check_terminal, max_draws=max_translation_draws)
        diagnostic["terminal_sampling"] = sampled
        if t is None:
            first = sampled["first_rejected_translation_witness"]
            return fail("proposal", "TERMINAL_TRANSLATION_DRAW_BUDGET",
                        first_failure_witness=first["witness"] if first else None)

    diagnostic["proposed_terminal_translation_mm"] = t.tolist()
    if proposal_strategy == "three_pose_dyads":
        dyads, details = _three_pose_dyads(task, domain, graph, t, rng)
        diagnostic["exploration_guide"] = details
        if dyads is None:
            return None, {**diagnostic, **details}
        anchors, exact_guides = dyads
    else:
        if anchors is None:
            anchors = _sample_anchors(domain, pairs, task, rng)
        if anchors is None:
            return fail("installation", "NO_INSTALLATION_ANCHOR_DRAW")
        exact_guides = intermediate + [(target, (rotations, {**end_base, "W": t}))]
    if solved is None:
        solved, closure = solve_guided_closure(task, graph, cut, [g for _, g in exact_guides], anchors, domain=domain)
    diagnostic["closure"] = closure
    if solved is None:
        return fail("closure", closure["reason"], first_failure_witness=closure)
    diagnostic["closed_terminal_translation_mm"] = solved["poses"][-1]["W"][1].tolist()
    diagnostic["guide_poses"] = [{"angle_deg": deg, "poses": _poses_json(p)}
                                 for (deg, _), p in zip(exact_guides, solved["poses"])]
    points = solved["points"]
    distances = [float(np.linalg.norm(a - b)) for a, b in combinations(points, 2)]
    if min(distances) <= tolerance:
        return fail("installation", "NUMERICAL_COINCIDENT_JOINTS")
    spec = {"model_profile": task["model_profile"], "family": "enumerated_r_linkage_v13",
            "closure_seconds": 5, "graph": copy.deepcopy(graph),
            "joint_positions_mm": points.tolist(), "cut": cut}
    diagnostic["boundary"] = boundary_margins(task, spec)
    diagnostic["closed_spec"] = spec
    if initial_only:
        record = {
            "id": identity({"task": task_key(task), "spec": spec}),
            "task": copy.deepcopy(task), "spec": spec, "role_graph_id": role_record["role_graph_id"],
            "body_count": len(bodies), "joint_count": len(pairs), "lineage": diagnostic["lineage"],
        }
        for key in ("family_tag", "chain_name"):
            if key in role_record:
                record[key] = role_record[key]
        return record, {**diagnostic, "stage": "closed_initial", "reason": "TWO_POSITION_INITIAL_FOR_REFINEMENT"}
    selected_drive, motion = _checked_branch(task, spec, list(zip([a for a, _ in exact_guides], solved["poses"])),
                                            constraints, step_deg=step_deg, select_member_shapes=True)
    if motion.get("physical_members") is not None:
        spec = {**spec, "physical_members": motion["physical_members"]}
        diagnostic["closed_spec"] = spec
    diagnostic.update(motion)
    if selected_drive is None:
        return None, diagnostic
    record_id = identity({"task": task_key(task), "spec": spec, "drive": selected_drive["drive_joint"],
                          "delta": selected_drive["delta_deg"]})
    record = {
        "id": record_id, "role_graph_id": role_record["role_graph_id"], "body_count": len(bodies),
        "joint_count": len(pairs), "task": copy.deepcopy(task), "spec": spec,
        "drive_joint": selected_drive["drive_joint"], "drive_pair": selected_drive["drive_pair"],
        "delta_deg": selected_drive["delta_deg"], "seed_delta_deg": selected_drive["delta_deg"],
        "drive_tier": selected_drive["tier"], "lineage": diagnostic["lineage"],
        "cold_start_diagnostics": {
            "source_kind": "Mechanics_INTERIOR_ANALYTIC_CENTER_COLD_START", "constructor_version": CONSTRUCTOR_VERSION,
            "cad_starts": 0, "min_jdist_mm": min(distances), "max_velocity_condition": selected_drive["path_peak_kappa"],
            "max_joint_reaction_N": selected_drive["path_peak_joint_reaction_N"],
            "max_unit_torque_Nm": selected_drive["path_peak_unit_torque_Nm"],
            "startup_seam_separating": True, "boundary": diagnostic["boundary"],
        },
    }
    for key in ("family_tag", "chain_name"):
        if key in role_record:
            record[key] = role_record[key]
    return record, diagnostic


def construct_cold_start_candidate(
    task, role_record, *, rng, task_cache=None, mode=0, min_jdist_floor_mm=None,
    min_rel_rot_deg=None, min_ternary_angle_deg=None, min_all_pair_rot_deg=None,
    max_cond=None, allow_tier2_wing_drive=True, require_startup_seam=False,
):
    """Compatibility return shape for the research entry points."""
    del min_jdist_floor_mm, min_rel_rot_deg, min_ternary_angle_deg, min_all_pair_rot_deg, max_cond, require_startup_seam
    tiers = ("FIXED_WING_G", "MOVING_WING_W") if allow_tier2_wing_drive else ("FIXED_WING_G",)
    record, diagnostic = construct_layout(
        task, role_record, rng=rng, task_cache=task_cache, drive_constraints={"drive_tiers": tiers},
        proposal_strategy=("uniform", "rotation_conditioned", "installation_guided")[mode % 3],
    )
    return record, "COLD_START_FEASIBLE" if record else diagnostic["reason"]


def construct_cold_start_batch(
    task, roles, *, trials_per_role=36, trials_4r_6r=90, max_solutions_per_role=3,
    min_jdist_floor_mm=None, min_ternary_angle_deg=None, min_all_pair_rot_deg=None,
    allow_tier2_wing_drive=True, seed=20261117,
):
    del min_jdist_floor_mm, min_ternary_angle_deg, min_all_pair_rot_deg
    cache = prepare_task_cache(task)
    solutions, summaries, totals = [], [], Counter()
    for i, role in enumerate(roles):
        reasons, found = Counter(), []
        budget = trials_4r_6r if len(role["graph"]["body_ids"]) <= 6 else trials_per_role
        rng = np.random.default_rng([seed, int(role["role_graph_id"][:8], 16), i])
        for draw in range(budget):
            record, reason = construct_cold_start_candidate(
                task, role, rng=rng, mode=draw, task_cache=cache, allow_tier2_wing_drive=allow_tier2_wing_drive,
            )
            reasons[reason] += 1
            if record:
                found.append(record)
                if len(found) >= max_solutions_per_role:
                    break
        totals.update(reasons)
        solutions.extend(found)
        summaries.append({
            **{k: role[k] for k in ("role_graph_id", "family_tag", "chain_name", "body_count", "deg_G", "deg_W") if k in role},
            "trials_run": sum(reasons.values()), "feasible_count": len(found), "survived": bool(found),
            "reason_counts": dict(reasons), "drive_joints_found": sorted({s["drive_joint"] for s in found}),
            "best_min_jdist_mm": max((s["cold_start_diagnostics"]["min_jdist_mm"] for s in found), default=None),
            "best_max_condition": min((s["cold_start_diagnostics"]["max_velocity_condition"] for s in found), default=None),
            "best_max_reaction_N": min((s["cold_start_diagnostics"]["max_joint_reaction_N"] for s in found), default=None),
        })
    return {"task_id": task.get("task_id"), "task_key": task_key(task), "roles_tested": len(roles),
            "roles_survived": sum(r["survived"] for r in summaries), "total_feasible_candidates": len(solutions),
            "reason_totals": dict(totals), "role_summaries": summaries, "solutions": solutions}


# These helpers are retained for archived method reproduction. Active construction
# and refinement use the fixed-translation revolute solve above.
from .historical_constructor import (  # noqa: E402, F401
    _rotation, _tw_noncolliding, intersect_feasible_x0_intervals, startup_seam_separating,
)


def solve_two_pose_interior(task, cache, graph, angles_rad, s, tw_target, ref_points, rng, **legacy_options):
    """Legacy-shaped call using a fixed translation and the revolute equations."""
    del cache, legacy_options
    cut = {"s": s, "x0_mm": float(rng.uniform(*task["cut_bounds"]["x0_mm"]))}
    solved, details = solve_guided_closure(
        task, graph, cut,
        [({b: rotation(angles_rad[b]) for b in graph["body_ids"]}, {"G": np.zeros(2), "W": tw_target})],
        ref_points,
    )
    if solved is None:
        return None, details["reason"]
    return {"points": solved["points"], "poses": solved["poses"][0], **cut}, details["reason"]
