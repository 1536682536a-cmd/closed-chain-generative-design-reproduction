"""Convert measured records to fixed action slots and variable-size graphs."""

from dataclasses import dataclass
from functools import cache
import math

import numpy as np

from folding_mechanism.physics.corpus import MAX_FRAMES, task_at
from spatial_folding_wing.ideal_planar_v38.model import geometry

MAX_NODES = 16
MAX_JOINTS = 10
ACTION_SIZE = 2 * MAX_JOINTS + 3
NODE_FEATURES = 19
WITNESS_FEATURES = 14
CONTEXT_FEATURES = 4
FRAME_FEATURES = 6
ORIGIN = np.array([0., 150.])
CONTACT_KINDS = (
    "LINE_CONTOUR", "LINE_INFINITE_CONTOUR", "CONTOUR_CONTOUR",
    "CONTOUR_INFINITE_CONTOUR", "INFINITE_CONTOUR_INFINITE_CONTOUR", "KEEPOUT",
)


@cache
def neutral_cut(angle, height):
    task = task_at(angle, height)
    return np.asarray([sum(task["cut_bounds"][key]) / 2 for key in ("x0_mm", "s")])


@dataclass(frozen=True)
class ActionCoordinates:
    joints: np.ndarray
    cut: np.ndarray
    travel: float
    height: float

    def encode(self, candidate):
        coords = np.zeros(ACTION_SIZE, dtype=np.float32)
        joints = np.asarray(candidate["initial_joints"], dtype=float)
        if joints.shape != self.joints.shape:
            raise ValueError("candidate joint slots differ from the source graph")
        coords[:2 * len(joints)] = (joints - self.joints).ravel() / self.height
        cut = candidate["cut"]
        coords[-3:] = [(cut["x0_mm"] - self.cut[0]) / self.height,
                       cut["s"] - self.cut[1], (candidate["delta_deg"] - self.travel) / 180.]
        return coords

    def decode(self, action):
        sites = self.joints + self.height * np.asarray(action[:2 * len(self.joints)]).reshape(-1, 2)
        return {"initial_joints": sites.tolist(), "cut": {"x0_mm": self.cut[0] + self.height * float(action[-3]),
                                                           "s": self.cut[1] + float(action[-2])},
                "delta_deg": self.travel + 180. * float(action[-1])}


def action_coordinates(row, direct=False):
    if direct:
        cut = neutral_cut(row["target_fold_angle_deg"], row["H"])
        return ActionCoordinates(np.tile(ORIGIN, (row["joint_count"], 1)), cut, 0., row["H"])
    return ActionCoordinates(np.asarray(row["initial_joints"], dtype=float),
                             np.asarray([row["cut"]["x0_mm"], row["cut"]["s"]], dtype=float),
                             row["delta_deg"], row["H"])


def encode_condition(row, *, direct=False):
    bodies = row["bodies"]
    pairs = row["pairs"]
    height = float(row["H"])
    task = {"aircraft": {"H": height, "LG": row["LG"], "LW": row["LW"], "r": row["r"],
                         "lower_normal_level": -155. + (320. - height) / 2.}}
    base = action_coordinates(row, direct)
    skins, rays, _, _ = geometry(task, dict(zip(("x0_mm", "s"), base.cut)))
    contours = skins + rays
    node_count = len(bodies) + len(contours)
    if node_count > MAX_NODES or len(pairs) > MAX_JOINTS or len(pairs) != row["joint_count"]:
        raise ValueError("graph exceeds the supported number of bodies or joints")
    indices = {body: i for i, body in enumerate(bodies)}
    jnodes = np.zeros((MAX_JOINTS, 2), dtype=np.int64)
    relations = np.zeros((MAX_NODES, MAX_NODES), dtype=np.int64)
    relations[np.arange(node_count), np.arange(node_count)] = 5
    ports = {body: [] for body in bodies}
    for slot, (a, b) in enumerate(pairs):
        jnodes[slot] = [indices[a], indices[b]]
        relations[indices[a], indices[b]] = relations[indices[b], indices[a]] = 1
        for body in (a, b):
            ports[body].append(slot)
    for i, contour in enumerate(contours, len(bodies)):
        owner = contour["owner"]
        for body, j in indices.items():
            if body == owner or body not in ("G", "W"):
                relations[i, j] = relations[j, i] = 2 if body == owner else 3
        for j, other in enumerate(contours, len(bodies)):
            if owner != other["owner"]:
                relations[i, j] = 4

    identity = [np.eye(2), np.zeros(2)]
    seen = [] if direct else row["keyframes"]
    if len(seen) > MAX_FRAMES:
        raise ValueError("too many measured keyframes")
    deployed = {"angle_deg": 0., "input_angle_deg": 0.,
                "poses": {b: identity for b in bodies}, "gaps_mm": {}}
    frames = seen or [deployed]
    nodes = np.zeros((MAX_FRAMES, MAX_NODES, NODE_FEATURES), dtype=np.float32)
    frames_input = np.zeros((MAX_FRAMES, FRAME_FEATURES), dtype=np.float32)
    driven = next(b for b in row["drive_pair"] if b != "G")

    def features(tag, owner, R, points, gap, end, count, known):
        center = (np.mean(points, axis=0) - ORIGIN) / height
        coords = ((np.asarray([points[0], end]) - ORIGIN) / height).ravel()
        spread = np.linalg.norm(np.ptp(points, axis=0)) / height
        return [tag == 0, tag == 1, tag == 2, owner == "G", owner == "W", owner == driven,
                count / 4., *center, R[0, 0], R[1, 0], *coords, spread,
                (gap / height if gap is not None else 0.), gap is not None, known]

    for t, frame in enumerate(frames):
        poses = frame["poses"]
        gaps = frame.get("gaps_mm", {})
        gaps_all = frame.get("minimum_boundary_gap_mm")
        gaps_rod = frame.get("minimum_rod_boundary_gap_mm")
        if gaps_all is None and gaps:
            gaps_all = min(gaps.values())
        if gaps_rod is None:
            member_gaps = [gaps[body] for body in bodies if body in gaps]
            gaps_rod = min(member_gaps) if member_gaps else None
        frames_input[t] = [frame["angle_deg"] / 180., frame["input_angle_deg"] / 180.,
                           (gaps_all or 0.) / height, (gaps_rod or 0.) / height,
                           gaps_all is not None, gaps_rod is not None]
        for body, slot in indices.items():
            R, T = map(np.asarray, poses[body])
            points = base.joints[ports[body]] @ R.T + T
            nodes[t, slot] = features(0, body, R, points, gaps.get(body),
                                      points[-1], len(ports[body]), not direct)
        for i, contour in enumerate(contours, len(bodies)):
            owner = contour["owner"]
            R, T = map(np.asarray, poses[owner])
            is_ray = "origin" in contour
            if is_ray:
                start = np.asarray(contour["origin"])
                points = np.array([start, start + height * np.asarray(contour["direction"])])
            else:
                points = np.asarray(contour["points"])
            points = points @ R.T + T
            nodes[t, i] = features(2 if is_ray else 1, owner, R, points, gaps.get(contour["id"]),
                                   points[-1], 0, True)

    # The first frame used by the static branch excludes all measured gaps.
    static_nodes = nodes[0].copy()
    static_nodes[:, 16:18] = 0.
    witness_data = None if direct else row.get("first_contact_witness")
    witness = np.zeros(WITNESS_FEATURES, dtype=np.float32)
    if witness_data:
        kind = witness_data.get("kind")
        if kind in CONTACT_KINDS:
            witness[CONTACT_KINDS.index(kind)] = 1.
        owners = witness_data.get("owners", [])
        witness[6:10] = [witness_data.get("angle_deg", 0.) / 180.,
                         witness_data.get("gap_mm", 0.) / height,
                         "G" in owners, "W" in owners]
        if "witness_points_mm" in witness_data:
            witness[10:14] = ((np.asarray(witness_data["witness_points_mm"]) - ORIGIN) / height).ravel()

    valid_joint = np.arange(MAX_JOINTS) < len(pairs)
    return {
        "static_nodes": static_nodes, "nodes": nodes, "node_valid": np.arange(MAX_NODES) < node_count,
        "has_layout": np.bool_(not direct),
        "relations": relations, "time_valid": np.arange(MAX_FRAMES) < len(frames),
        "frame_input": frames_input, "witness": witness, "witness_valid": np.bool_(bool(witness_data)),
        "motion_valid": np.bool_(bool(seen)), "joint_nodes": jnodes, "joint_valid": valid_joint,
        "action_valid": np.r_[valid_joint.repeat(2), [True] * 3],
        "context": np.asarray([row["target_fold_angle_deg"] / 180., height / 320.,
                              row["LG"] / height, row["LW"] / height], dtype=np.float32),
    }


def outcome_targets(row):
    outcome = row["outcome"]
    angle = float(outcome["last_clear_angle_deg"]) / 180.
    limit = (outcome.get("first_contact_witness") or {}).get("angle_deg", row["target_fold_angle_deg"])
    angle_upper = angle if outcome["safe_angle_exact"] else max(angle, min(limit, row["target_fold_angle_deg"]) / 180.)
    values, available = [], []
    for key in ("F_max_N", "kappa_max", "D_lug_max_mm"):
        value = outcome.get(key)
        known = value is not None and math.isfinite(value)
        if known:
            value = math.log(max(value, np.finfo(float).tiny)) if key != "D_lug_max_mm" else value / row["H"]
        values.append(value if known else 0.)
        available.append(known)
    label = outcome["qualified"]
    return (np.float32(label is True), np.bool_(label is not None),
            np.asarray([angle, *values], dtype=np.float32),
            np.asarray([angle_upper, *values], dtype=np.float32),
            np.asarray([True, *available], dtype=np.bool_))
