"""Encode rigid-body guidance and admit only exact, interior closed layouts."""

import math
from pathlib import Path
import sys

import numpy as np



from folding_mechanism.physics import corpus as physics
from .graph_records import MAX_JOINTS, ORIGIN, encode_condition, neutral_cut

MAX_LINK_ANGLES = 6
CUT = slice(2 + MAX_LINK_ANGLES, 4 + MAX_LINK_ANGLES)
ANCHORS = CUT.stop
GUIDE_SIZE = ANCHORS + 2 * MAX_JOINTS
CLOSURE_TOLERANCE_MM = 1.e-12


def moving_links(bodies):
    return [body for body in bodies if body not in ("G", "W")]


def deployed_drive(pairs):
    return next(list(pair) for pair in pairs if "G" in pair)


def guidance_base(row, direct):
    height = row["H"]
    result = np.zeros(GUIDE_SIZE, dtype=np.float64)
    count = row["joint_count"]
    if direct:
        cut = neutral_cut(row["target_fold_angle_deg"], height)
    else:
        cut = row["cut"]["x0_mm"], row["cut"]["s"]
        result[ANCHORS:ANCHORS + 2 * count] = ((np.asarray(row["initial_joints"]) - ORIGIN) / height).ravel()
    result[CUT] = cut[0] / height, cut[1]
    return result


def encode_guide(row, terminal, poses):
    height = row["H"]
    links = moving_links(row["bodies"])
    guide = guidance_base({**row, **terminal}, False)
    guide[:2] = np.asarray(poses["W"][1]) / height
    guide[2:2 + len(links)] = [math.atan2(poses[b][0][1][0], poses[b][0][0][0]) / math.pi for b in links]
    return guide


def guide_condition(row, direct):
    if direct:
        row = {**row, "drive_pair": deployed_drive(row["pairs"])}
    result = encode_condition(row, direct=direct)
    active = np.ones(GUIDE_SIZE, dtype=np.bool_)
    active[2 + len(moving_links(row["bodies"])):CUT.start] = False
    active[ANCHORS + 2 * row["joint_count"]:] = False
    return {**result, "guide_valid": active}


def cold_condition(task, role):
    graph = role["graph"]
    return {**{key: task["aircraft"][key] for key in ("H", "LG", "LW", "r")},
            "target_fold_angle_deg": task["target_fold_angle_deg"],
            "role_graph_id": role["role_graph_id"], "body_count": role["body_count"],
            "joint_count": role["joint_count"], "bodies": graph["body_ids"], "pairs": graph["joint_pairs"],
            "drive_pair": deployed_drive(graph["joint_pairs"])}


def pose_residual_mm(graph, points, poses):
    return max(float(np.linalg.norm((poses[a][0] - poses[b][0]) @ site + poses[a][1] - poses[b][1]))
               for site, (a, b) in zip(points, graph["joint_pairs"]))


def solve_guide(task, row, guide, *, direct):
    if not np.isfinite(guide).all():
        return None
    constructor = physics.constructor
    graph = {"body_ids": row["bodies"], "joint_pairs": row["pairs"]}
    height = row["H"]
    angle = task["target_fold_angle_deg"]
    cut = {"x0_mm": float(np.clip(guide[CUT.start] * height, *task["cut_bounds"]["x0_mm"])),
           "s": float(np.clip(guide[CUT.start + 1], *task["cut_bounds"]["s"]))}
    rotations = {"G": np.eye(2), "W": constructor.rotation(math.radians(angle))}
    rotations.update((b, constructor.rotation(math.pi * value))
                     for b, value in zip(moving_links(row["bodies"]), guide[2:CUT.start]))
    terminal = height * np.asarray(guide[:2], dtype=np.float64)
    anchors = height * guide[ANCHORS:ANCHORS + 2 * row["joint_count"]].reshape(-1, 2) + ORIGIN
    domain = constructor.installation_domain(task, cut)
    tol = task["sampling"]["tolerance_mm"]
    clearance = constructor.wing_pose_clearance(domain, rotations["W"], terminal, tol, angle,
                                                task.get("internal_keepout_boxes", ()))
    if clearance["status"] != "PASSED":
        return None
    solved, closure = constructor.solve_guided_closure(
        task, graph, cut, [(rotations, {"G": np.zeros(2), "W": terminal})], anchors, domain=domain)
    if solved is None:
        return None
    points, poses = solved["points"], solved["poses"][-1]
    residual = max(closure["maximum_closure_residual_mm"], pose_residual_mm(graph, points, poses))
    if not math.isfinite(residual) or residual > CLOSURE_TOLERANCE_MM:
        return None
    if closure["minimum_installation_slack_mm"] <= tol:
        return None
    spacing = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    if np.any(spacing[np.triu_indices(len(points), k=1)] <= tol):
        return None
    choices = []
    for pair in graph["joint_pairs"]:
        if "G" in pair and (direct or set(row["drive_pair"]) == set(pair)):
            body = next(b for b in pair if b != "G")
            rotation = rotations[body]
            value = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
            if not direct:
                value += 360. * round((row["delta_deg"] - value) / 360.)
            choices.append((abs(value), body, value))
    if not choices:
        return None
    _, body, delta = max(choices)
    if delta == 0.:
        return None
    pair = ["G", body]
    spec = {"model_profile": task["model_profile"], "family": "enumerated_r_linkage_v13",
            "closure_seconds": 5, "graph": graph, "joint_positions_mm": points.tolist(), "cut": cut}
    return {"id": physics.identity([physics.task_key(task), spec, pair, delta]), "spec": spec, "task": task,
            "role_graph_id": row["role_graph_id"], "body_count": row["body_count"],
            "joint_count": row["joint_count"], "drive_pair": pair, "delta_deg": delta,
            "candidate_source": "guided_initial" if direct else "guided_flow_repair",
            "closure_residual_mm": residual, "installation_slack_mm": closure["minimum_installation_slack_mm"]}
