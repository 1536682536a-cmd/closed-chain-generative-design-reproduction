"""Installation geometry and area-uniform terminal translation proposals."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.spatial import ConvexHull

from spatial_folding_wing.ideal_planar_v38.model import geometry, noncontact_status
from .geometry_kernel import geometric_gap_checks


def rotation(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]])


def polygon_halfspaces(vertices):
    return ConvexHull(vertices).equations


def clip_polygon(vertices, normal, bound):
    clipped = []
    for p, q in zip(vertices, np.roll(vertices, -1, axis=0)):
        dp, dq = p @ normal - bound, q @ normal - bound
        if dp <= 0:
            clipped.append(p)
        if (dp <= 0) != (dq <= 0):
            clipped.append(p + (q - p) * (dp / (dp - dq)))
    return np.asarray(clipped).reshape(-1, 2)


def installation_domain(task, cut):
    aircraft = task["aircraft"]
    skins, rays, normal, levels = geometry(task, cut)
    lo, hi = levels
    xs = (-aircraft["LG"], aircraft["LW"])
    cavity = np.array([
        [x, 150 + (h - normal[0] * x) / normal[1]]
        for x, h in ((xs[0], lo), (xs[1], lo), (xs[1], hi), (xs[0], hi))
    ])
    zones = {
        owner: polygon_halfspaces(task["installation_center_zones"][owner])
        for owner in ("G", "W")
    }
    cut_normal = np.array([1., cut["s"]])
    cut_bound = cut["x0_mm"] + 150 * cut["s"]
    polygons = {}
    for owner, sign in (("G", 1), ("W", -1)):
        vertices = clip_polygon(cavity, sign * cut_normal, sign * cut_bound)
        for nx, ny, offset in zones[owner]:
            vertices = clip_polygon(vertices, np.array([nx, ny]), -offset)
        polygons[owner] = vertices

    return {
        "cavity": cavity, "cavity_halfspaces": polygon_halfspaces(cavity),
        "zones": zones, "mount_polygons": polygons, "skins": skins, "rays": rays,
        "cut_normal": cut_normal, "cut_bound": cut_bound, "normal": normal,
        "normal_levels": levels, "scale_mm": float(max(aircraft["H"], sum(map(abs, xs)))),
    }


def _path(graph, omitted=None):
    queue = deque([("G", [])])
    seen = {"G"}
    while queue:
        body, path = queue.popleft()
        if body == "W":
            return path
        for j, pair in enumerate(graph["joint_pairs"]):
            if j == omitted or body not in pair:
                continue
            other = pair[1] if body == pair[0] else pair[0]
            if other not in seen:
                seen.add(other)
                queue.append((other, [*path, (j, body, other)]))
    return None


def translation_bounds(domain, graph, wing_rotation, *, task_bounds=None, rotations=None):
    """Enclose the workspace using the sums of displacements along G-to-W paths."""
    mounts = domain["mount_polygons"]
    if any(len(vertices) == 0 for vertices in mounts.values()):
        return None
    path = _path(graph)
    if path is None:
        return None
    cavity = domain["cavity"]
    box = None
    if rotations is None:
        # From a fixed mount to a moving mount by traversing internal bodies.
        # Each internal body can span at most the deployed cavity diameter.
        diameter = max(np.linalg.norm(p - q) for p in cavity for q in cavity)
        first = mounts["G"]
        last = mounts["W"] @ wing_rotation.T
        travel = (len(path) - 1) * diameter
        box = np.column_stack((first.min(0) - last.max(0) - travel,
                               first.max(0) - last.min(0) + travel))
    else:
        # Rotations fix the displacement of the same deployed revolute points.
        # Additional paths give independent necessary bounds.
        paths = [path]
        for j, _, _ in path:
            alternate = _path(graph, omitted=j)
            if alternate and alternate not in paths:
                paths.append(alternate)
        for path in paths:
            low, high = np.zeros(2), np.zeros(2)
            for _, a, b in path:
                region = mounts["G"] if "G" in (a, b) else mounts["W"] if "W" in (a, b) else cavity
                displacement = region @ (rotations[a] - rotations[b]).T
                low += displacement.min(0)
                high += displacement.max(0)
            if box is None:
                box = np.column_stack((low, high))
            else:
                box[:, 0] = np.maximum(box[:, 0], low)
                box[:, 1] = np.minimum(box[:, 1], high)
    if task_bounds is not None:
        task_box = np.asarray(task_bounds, dtype=float)
        if task_box.shape != (2, 2) or not np.isfinite(task_box).all() or np.any(task_box[:, 0] >= task_box[:, 1]):
            raise ValueError("INVALID_TERMINAL_TRANSLATION_BOUNDS")
        box[:, 0] = np.maximum(box[:, 0], task_box[:, 0])
        box[:, 1] = np.minimum(box[:, 1], task_box[:, 1])
    return box if np.all(box[:, 1] > box[:, 0]) else None


def fixed_keepouts(task):
    return [b for b in task.get("internal_keepout_boxes", ()) if b.get("owner", "G") == "G"]


def wing_pose_clearance(domain, rotation_w, translation, tolerance, angle_deg, boxes=()):
    """The same segment/ray distances used by the trajectory checker."""
    poses = {"G": (np.eye(2), np.zeros(2)), "W": (rotation_w, translation)}
    a, b, kind, distance = min(
        geometric_gap_checks(domain, poses, boxes),
        key=lambda gap: gap[3],
    )
    status = noncontact_status(distance, tolerance)
    return {
        "status": status, "minimum_gap_mm": distance,
        "witness": {"angle_deg": float(angle_deg), "pair": [a, b],
                    "gap_mm": distance, "kind": kind} if status != "PASSED" else None,
    }


def uniform_proposal(bounds, rng, check, *, max_draws):
    """Accept uniform points by a predicate. Every draw counts against the budget."""
    low, high = bounds.T
    first_failure = None
    for i in range(max_draws):
        sample = rng.uniform(low, high)
        result = check(sample)
        if result["status"] == "PASSED":
            return sample, {
                "draws": i + 1, "rejected_draws": i,
                "first_rejected_translation_witness": first_failure,
            }
        if first_failure is None:
            first_failure = {"translation_mm": sample.tolist(), **result}
    return None, {"draws": max_draws, "rejected_draws": max_draws,
                  "first_rejected_translation_witness": first_failure}


def boundary_margins(task, spec):
    """Signed distances of each installed revolute point in the deployed geometry."""
    domain = installation_domain(task, spec["cut"])
    normal = domain["normal"]
    lo, hi = domain["normal_levels"]
    n_cut = domain["cut_normal"]
    b_cut = domain["cut_bound"]
    aircraft = task["aircraft"]
    mounts = []
    for i, (pair, p) in enumerate(zip(spec["graph"]["joint_pairs"], spec["joint_positions_mm"]), 1):
        p = np.asarray(p)
        level = float((p - [0., 150.]) @ normal)
        for owner in ("G", "W"):
            if owner not in pair:
                continue
            zone = domain["zones"][owner]
            cut = float((p @ n_cut - b_cut) / np.linalg.norm(n_cut))
            row = {
                "joint": f"J{i}", "owner": owner, "point_mm": p.tolist(),
                "cut_mm": -cut if owner == "G" else cut,
                "upper_skin_mm": float(hi - level), "lower_skin_mm": float(level - lo),
                "installation_domain_mm": float(-np.max(zone[:, :2] @ p + zone[:, 2])),
                "cavity_end_mm": float(min(p[0] + aircraft["LG"], aircraft["LW"] - p[0])),
                "keepouts_mm": {},
            }
            for j, box in enumerate(task.get("internal_keepout_boxes", ())):
                if box.get("owner", owner) != owner:
                    continue
                outside = np.maximum(
                    [box["xmin"] - p[0], box["ymin"] - p[1]],
                    [p[0] - box["xmax"], p[1] - box["ymax"]],
                )
                gap = np.linalg.norm(np.maximum(outside, 0)) if np.any(outside > 0) else np.max(outside)
                row["keepouts_mm"][str(box.get("id", j))] = float(gap)
            row["weakest_boundary_mm"] = min(
                row["cut_mm"], row["upper_skin_mm"], row["lower_skin_mm"],
                row["installation_domain_mm"], row["cavity_end_mm"], *row["keepouts_mm"].values(),
            )
            mounts.append(row)
    weakest = min(row["weakest_boundary_mm"] for row in mounts)
    return {"mounts": mounts, "scale_mm": domain["scale_mm"], "weakest_boundary_mm": weakest,
            "weakest_boundary_normalized": weakest / domain["scale_mm"]}
