"""Cross-topology variable-length graph alignment for motion_repair_v66 / task_motion_v83.

Eliminates legacy's hardcoded 6-body (14-node), 7x2=14 joint, and J1/J2-only drive
assumptions so 4R (4B/4R), six-bar (6-link, 7R) (6B/7R), and eight-bar (8-link, 10R) (8B/10R) mechanisms all encode
into a unified variable-length graph representation compatible with ``legacy``:
- Body + Contour node slots: up to 8 bodies + 8 contours = 16 == legacy MAX_NODES;
- Dynamic relation tensor (16x16) built directly from adapter.pairs & contours;
- Variable-length joint action buffer padded to MAX_JOINTS = 10 with joint_mask
  and per-joint grounded-drive logits (supporting deg(G) in {2, 3, 4}, any J_k).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from spatial_folding_wing.ideal_planar_v38.model import initial_geometry
from spatial_folding_wing.motion_repair_v66.representation import MAX_NODES, NODE_FEATURES
from spatial_folding_wing.unit_moment.evaluation import velocity_ratio

MAX_BODIES = 8
MAX_JOINTS = 10
MAX_INSTALL_VERTICES = 8


def build_dynamic_relation_tensor(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build exact legacy-compatible (16, 16) relation matrix and (16,) node_mask for any four-bar / six-bar (6-link, 7R) / eight-bar (8-link, 10R) topology.

    Relation codes match ``motion_repair_v66/representation.py``:
      0: padding / masked
      1: body-body kinematic R-joint edge (adapter.pairs)
      2: contour-owner body edge
      3: contour-intermediate link (non-G, non-W) edge
      4: contour-other-wing contour edge
      5: node self-loop
    """
    adapter, built = initial_geometry(record["task"], record["spec"])
    bodies = list(adapter.bodies)
    contours = built["skins"] + built["rays"]
    n_nodes = len(bodies) + len(contours)
    if len(bodies) > MAX_BODIES or n_nodes > MAX_NODES:
        raise ValueError(f"TOPOLOGY_EXCEEDS_V66_SCOPE: bodies={len(bodies)}, nodes={n_nodes}")

    relation = np.zeros((MAX_NODES, MAX_NODES), dtype=np.int64)
    node_mask = np.arange(MAX_NODES) < n_nodes
    slot = {b: i for i, b in enumerate(bodies)}

    for i in range(n_nodes):
        relation[i, i] = 5
    for a, b in adapter.pairs:
        relation[slot[a], slot[b]] = relation[slot[b], slot[a]] = 1
    for k, contour in enumerate(contours):
        n_idx = len(bodies) + k
        owner = contour["owner"]
        relation[slot[owner], n_idx] = relation[n_idx, slot[owner]] = 2
        for body in bodies:
            if body not in ("G", "W"):
                relation[slot[body], n_idx] = relation[n_idx, slot[body]] = 3
        for h, other in enumerate(contours):
            if owner != other["owner"]:
                relation[n_idx, len(bodies) + h] = 4
    return relation, node_mask


def encode_variable_candidate_graph(record: dict[str, Any]) -> dict[str, np.ndarray]:
    """Encode any four-bar / six-bar (6-link, 7R) / eight-bar (8-link, 10R) initial geometry into legacy-aligned initial node features + dynamic joint metadata.

    Fixes legacy/core limitations:
    - No fixed ``node_mask[:14]`` or 2-row ``relation_tables()`` lookup;
    - No hardcoded 7x2=14 joint flattening or J1/J2 binary flags;
    - Exposes ``joint_features`` (MAX_JOINTS=10, 6) + ``joint_mask`` (10,) + ``grounded_drive_mask`` (10,)
      so downstream core critics/generators can score and edit any four-bar / six-bar (6-link, 7R) / eight-bar (8-link, 10R) topology uniformly.
    """
    task, spec = record["task"], record["spec"]
    adapter, built = initial_geometry(task, spec)
    bodies = list(adapter.bodies)
    contours = built["skins"] + built["rays"]
    pairs = list(adapter.pairs)
    if len(pairs) > MAX_JOINTS:
        raise ValueError(f"JOINT_COUNT_EXCEEDS_MAX_10: {len(pairs)}")

    H = float(task["aircraft"]["H"])
    target = float(task["target_fold_angle_deg"])
    delta_deg = float(record.get("delta_deg", record.get("seed_delta_deg", 0.0)))
    driven = next(b for b in record["drive_pair"] if b != "G")

    relation, node_mask = build_dynamic_relation_tensor(record)
    nodes = np.zeros((MAX_NODES, NODE_FEATURES), dtype=np.float32)

    # Compute initial contour gaps just like legacy at t=0
    from spatial_folding_wing.ideal_planar_v38.model import segment_gap, segment_ray_gap

    boundary = []
    for sk in built["skins"]:
        boundary.append(("segment", np.asarray(sk["points"], dtype=float)))
    for ry in built["rays"]:
        boundary.append(("ray", (np.asarray(ry["origin"], dtype=float), np.asarray(ry["direction"], dtype=float))))

    n_nodes = len(bodies) + len(contours)
    gaps = np.full(n_nodes, H, dtype=float)
    slot = {b: i for i, b in enumerate(bodies)}
    for m in built["members"]:
        line = np.asarray(m["points"], dtype=float)
        for k, (kind, geom) in enumerate(boundary):
            gap = segment_gap(line, geom) if kind == "segment" else segment_ray_gap(line, *geom)
            gaps[slot[m["owner"]]] = min(gaps[slot[m["owner"]]], gap)
            gaps[len(bodies) + k] = min(gaps[len(bodies) + k], gap)

    sign_delta = float(np.sign(delta_deg))
    for i, b in enumerate(bodies):
        pts = np.array([built["initial_joints"][j] for j in adapter.owner_joints[b]], dtype=float)
        first, last = pts[0], pts[-1]
        center = pts.mean(axis=0)
        nodes[i] = np.r_[
            1.0, 0.0, 0.0,
            float(b == "G"), float(b == "W"), float(b == driven),
            center / H, 1.0, 0.0, first / H, last / H,
            0.0, 0.0, gaps[i] / H, 0.0, sign_delta,
        ]

    for k, c in enumerate(contours):
        idx = len(bodies) + k
        is_skin = float(k < len(built["skins"]))
        if is_skin:
            pts = boundary[k][1]
            first, last = pts[0], pts[1]
            center = pts.mean(axis=0)
        else:
            origin, direction = boundary[k][1]
            first = origin
            last = origin + H * direction
            center = origin
        nodes[idx] = np.r_[
            0.0, is_skin, 1.0 - is_skin,
            float(c["owner"] == "G"), float(c["owner"] == "W"), 0.0,
            center / H, 1.0, 0.0, first / H, last / H,
            0.0, 0.0, gaps[idx] / H, 0.0, sign_delta,
        ]

    # Variable-length joint table (padded to MAX_JOINTS=10)
    joint_features = np.zeros((MAX_JOINTS, 8), dtype=np.float32)
    joint_mask = np.zeros(MAX_JOINTS, dtype=bool)
    grounded_drive_mask = np.zeros(MAX_JOINTS, dtype=bool)
    joint_body_indices = np.full((MAX_JOINTS, 2), -1, dtype=np.int64)
    drive_index = int(record["drive_joint"][1:]) - 1
    poses_0 = {b: (np.eye(2), np.zeros(2)) for b in bodies}

    for j_idx, pair in enumerate(pairs):
        j_name = f"J{j_idx + 1}"
        pt = np.asarray(built["initial_joints"][j_name], dtype=float)
        is_g = "G" in pair
        is_w = "W" in pair
        rate = 0.0
        if is_g:
            dp = ["G", pair[1] if pair[0] == "G" else pair[0]]
            try:
                r_val, _, _ = velocity_ratio(adapter, built["initial_joints"], poses_0, dp)
                rate = float(r_val) if math.isfinite(r_val) else 0.0
            except (ValueError, np.linalg.LinAlgError):
                rate = 0.0
        joint_features[j_idx] = np.array(
            [
                pt[0] / H,
                (pt[1] - 150.0) / H,
                float(is_g),
                float(is_w),
                float(j_idx == drive_index),
                math.copysign(math.log1p(abs(rate)), rate) / 5.0 if rate != 0.0 else 0.0,
                float(len(bodies)) / MAX_BODIES,
                float(len(pairs)) / MAX_JOINTS,
            ],
            dtype=np.float32,
        )
        joint_mask[j_idx] = True
        grounded_drive_mask[j_idx] = is_g
        joint_body_indices[j_idx] = [slot[pair[0]], slot[pair[1]]]

    # Topology-agnostic task context (no hardcoded 2-role one-hot or J1/J2 one-hot!)
    a = task["aircraft"]
    zones = []
    for owner in ("G", "W"):
        z = np.asarray(task["installation_center_zones"][owner], dtype=float).copy()
        if len(z) > MAX_INSTALL_VERTICES:
            raise ValueError("EXCEEDS_MAX_8_INSTALLATION_VERTICES")
        z[:, 1] -= 150.0
        pad = np.zeros((MAX_INSTALL_VERTICES, 2), dtype=float)
        pad[: len(z)] = z / H
        zones.extend(pad.ravel())

    task_context = np.r_[
        spec["cut"]["x0_mm"] / H,
        spec["cut"]["s"],
        delta_deg / 360.0,
        len(bodies) / MAX_BODIES,
        len(pairs) / MAX_JOINTS,
        sum(1 for p in pairs if "G" in p) / 4.0,
        sum(1 for p in pairs if "W" in p) / 4.0,
        H / 350.0,
        a["LG"] / H,
        a["LW"] / H,
        a["lower_normal_level"] / H,
        a["r"],
        150.0 / H,
        target / 180.0,
        np.asarray(task["cut_bounds"]["x0_mm"], dtype=float) / H,
        np.asarray(task["cut_bounds"]["s"], dtype=float),
        zones,
        [len(task["installation_center_zones"][o]) / MAX_INSTALL_VERTICES for o in ("G", "W")],
    ].astype(np.float32)

    return {
        "initial_nodes": nodes,
        "node_mask": node_mask,
        "relations": relation,
        "joint_features": joint_features,
        "joint_mask": joint_mask,
        "grounded_drive_mask": grounded_drive_mask,
        "joint_body_indices": joint_body_indices,
        "task_context": task_context,
    }


def cross_topology_action_spec() -> dict[str, Any]:
    """Return formal legacy/core cross-topology padded action & drive-selection contract."""
    return {
        "schema": "FOLDING_WING_CROSS_TOPOLOGY_V66_ADAPTER_KERNEL",
        "max_bodies": MAX_BODIES,
        "max_joints": MAX_JOINTS,
        "max_nodes": MAX_NODES,
        "node_features": NODE_FEATURES,
        "action_layout": {
            "joint_deltas_normalized": {"shape": [MAX_JOINTS, 2], "scale": "0.25 * H", "masked_by": "joint_mask"},
            "cut_x0_normalized": {"index": 20, "range": "[-1, 1] over cut_bounds.x0_mm"},
            "cut_s_normalized": {"index": 21, "range": "[-1, 1] over cut_bounds.s"},
            "delta_deg_normalized": {"index": 22, "scale": "delta_deg / 359.0"},
            "grounded_drive_logits": {
                "shape": [MAX_JOINTS],
                "indices": [23, 32],
                "selection": "argmax over masked grounded joints (grounded_drive_mask == True)",
            },
            "total_padded_action_dim": 33,
        },
        "v74_incompatibilities_resolved": [
            "Replaced fixed node_mask[:14] with dynamic node_mask[:len(bodies)+len(contours)] (12 for 4R, 14 for six-bar (6-link, 7R), 16 for eight-bar (8-link, 10R)).",
            "Replaced 2-row hardcoded relation_tables() with dynamic build_dynamic_relation_tensor(record) from adapter.pairs.",
            "Replaced 7x2=14 joint flattening with masked MAX_JOINTS=10 joint_features and joint_deltas_normalized.",
            "Replaced binary [J1, J2] drive encoding with grounded_drive_mask over up to 10 joints (supporting deg(G)=2, 3, 4).",
            "Replaced 2-role ALLOWED_ROLES one-hot with topology-agnostic graph attention pooling over arbitrary role_graph_id.",
        ],
    }


def decode_padded_action(parent: dict[str, Any], padded_action: np.ndarray) -> dict[str, Any]:
    """Decode a 33-D cross-topology padded action back into an exact legacy child record."""
    vec = np.asarray(padded_action, dtype=float)
    if vec.shape != (33,):
        raise ValueError(f"EXPECTEPRIOR_STAGED_PADDED_ACTION, got {vec.shape}")
    child = copy.deepcopy(parent)
    H = float(parent["task"]["aircraft"]["H"])
    pairs = parent["spec"]["graph"]["joint_pairs"]
    m_joints = len(pairs)

    old_pts = np.asarray(parent["spec"]["joint_positions_mm"], dtype=float)
    delta_pts = np.clip(vec[: 2 * MAX_JOINTS].reshape(MAX_JOINTS, 2)[:m_joints], -1.0, 1.0)
    child["spec"]["joint_positions_mm"] = (old_pts + 0.25 * H * delta_pts).tolist()

    for offset, name in ((20, "x0_mm"), (21, "s")):
        lo, hi = map(float, parent["task"]["cut_bounds"][name])
        u = float(np.clip(vec[offset], -1.0, 1.0))
        child["spec"]["cut"][name] = lo if hi == lo else float(lo + (hi - lo) * 0.5 * (u + 1.0))

    child["delta_deg"] = float(359.0 * np.clip(vec[22], -1.0, 1.0))
    if abs(child["delta_deg"]) <= 1e-6:
        raise ValueError("GENERATED_ZERO_INPUT")
    child["seed_delta_deg"] = child["delta_deg"]

    grounded_indices = [i for i, p in enumerate(pairs) if "G" in p]
    drive_logits = vec[23:33]
    chosen_idx = max(grounded_indices, key=lambda idx: float(drive_logits[idx]))
    child["drive_joint"] = f"J{chosen_idx + 1}"
    pair = list(pairs[chosen_idx])
    child["drive_pair"] = pair if pair[0] == "G" else [pair[1], pair[0]]
    return child
