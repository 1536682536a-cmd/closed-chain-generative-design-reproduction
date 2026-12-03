"""Convert model actions to physical records used by validation and comparisons."""

import math

import numpy as np

from folding_mechanism.physics.corpus import (
    NUMERIC_GEOMETRY_REJECTIONS, identity, observe, task_at, task_key,
)
from .graph_records import action_coordinates
from spatial_folding_wing.task_topology.shared_geometry import declare_port_paths


def record_for(row, layout, *, task=None):
    task = task or task_at(row["target_fold_angle_deg"], row["H"])
    cut = {key: float(np.clip(layout["cut"][key], *task["cut_bounds"][key])) for key in ("x0_mm", "s")}
    spec = {"model_profile": task["model_profile"],
            "family": "enumerated_r_linkage_v13", "closure_seconds": 5,
            "graph": {"body_ids": row["bodies"], "joint_pairs": row["pairs"]},
            "joint_positions_mm": layout["initial_joints"], "cut": cut}
    travel = float(layout["delta_deg"])
    if not math.isfinite(travel) or not np.isfinite(spec["joint_positions_mm"]).all():
        raise ValueError("NONFINITE_CANDIDATE")
    pair = row["drive_pair"]
    return {"id": identity([task_key(task), spec, pair, travel]), "spec": spec, "task": task,
            "drive_pair": pair, "delta_deg": travel, "role_graph_id": row["role_graph_id"],
            "body_count": row["body_count"], "joint_count": row["joint_count"]}


def from_action(row, action, direct, *, task=None):
    coordinates = action_coordinates(row, direct=direct)
    return record_for(row, coordinates.decode(action), task=task)


def check_generated(record, *, compactness=True):
    try:
        geometry = declare_port_paths(record["task"], record["spec"])
        return observe({**record, "spec": geometry}, compactness=compactness)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, np.linalg.LinAlgError) or str(exc) in NUMERIC_GEOMETRY_REJECTIONS:
            return None
        raise


def validation_probe(payload):
    row, action, direct = payload
    reviewed = check_generated(from_action(row, action, direct), compactness=False)
    if reviewed is None:
        return False, 0.
    result = reviewed["label"]
    return result["qualified"] is True, result["last_clear_angle_deg"]
