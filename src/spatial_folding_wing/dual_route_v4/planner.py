"""Sampled obstacle pullback and finite-grid rigid centerline proposals.

Grid routes only propose geometry. Failure is UNKNOWN and every proposed
segment still enters the unchanged exact-at-pose capsule checker.
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np
from scipy.spatial import ConvexHull

from spatial_folding_wing.dual_route_v3.model import number, transform


def segment_distance(points, first, second):
    delta = second - first
    length2 = float(delta @ delta)
    if length2 <= 1e-24:
        return np.linalg.norm(points - first, axis=1)
    parameter = np.clip((points - first) @ delta / length2, 0., 1.)
    return np.linalg.norm(points - first - parameter[:, None] * delta, axis=1)


def polygon_distance(points, polygon):
    inside = np.zeros(len(points), dtype=bool)
    distance = np.full(len(points), np.inf)
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        distance = np.minimum(distance, segment_distance(points, first, second))
        if abs(second[1] - first[1]) > 1e-15:
            cross = ((first[1] > points[:, 1]) != (second[1] > points[:, 1])) & (
                points[:, 0] < (second[0] - first[0]) * (points[:, 1] - first[1]) / (second[1] - first[1]) + first[0])
            inside ^= cross
    distance[inside] = 0.
    return distance


def planning_frames(frames, step_deg, extra_angles=()):
    target = frames[-1]["angle_deg"]
    desired = [0., target, *extra_angles, *np.arange(step_deg, target, step_deg)]
    indices = sorted({min(range(len(frames)), key=lambda i: abs(frames[i]["angle_deg"] - angle))
                      for angle in desired})
    return [frames[i] for i in indices]


def astar(mask, first, last):
    rows, cols = mask.shape
    distances = {first: 0.}
    previous, queue = {}, [(math.dist(first, last), 0., first)]
    visited = set()
    while queue:
        _, cost, current = heapq.heappop(queue)
        if current in visited:
            continue
        visited.add(current)
        if current == last:
            path = [last]
            while path[-1] != first:
                path.append(previous[path[-1]])
            return path[::-1], len(visited)
        y, x = current
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < rows and 0 <= nx < cols) or not mask[ny, nx]:
                continue
            if dx and dy and not (mask[y, nx] and mask[ny, x]):
                continue
            next_cost = cost + math.hypot(dx, dy)
            neighbor = (ny, nx)
            if next_cost < distances.get(neighbor, math.inf):
                distances[neighbor], previous[neighbor] = next_cost, current
                heapq.heappush(queue, (next_cost + math.dist(neighbor, last), next_cost, neighbor))
    return None, len(visited)


def simplify(points, mask, x0, y0, spacing):
    def visible(first, second):
        n = max(2, math.ceil(float(np.linalg.norm(second - first)) / spacing * 3))
        samples = np.linspace(first, second, n)
        x = np.rint((samples[:, 0] - x0) / spacing).astype(int)
        y = np.rint((samples[:, 1] - y0) / spacing).astype(int)
        return bool(np.all((x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0]))
                    and np.all(mask[y, x]))
    result, index = [points[0]], 0
    while index < len(points) - 1:
        next_index = len(points) - 1
        while next_index > index + 1 and not visible(points[index], points[next_index]):
            next_index -= 1
        result.append(points[next_index])
        index = next_index
    return result


def plan(task, built, owner_joints, owner, settings, extra_angles=()):
    started = time.perf_counter()
    body = [m for m in built["members"] if m["owner"] == owner and m["id"].startswith("body:")]
    if len(body) != 1:
        return {"status": "UNKNOWN", "reason": "PLAN_REQUIRES_ONE_BASE_CHORD"}
    body = body[0]
    radius = number(body["radius"])
    start, end = np.array([[number(v) for v in p] for p in body["points"]])
    skins = built["skins"]
    hull_points = np.array([[number(v) for v in point] for skin in skins for point in skin["points"]])
    hull = ConvexHull(hull_points)
    spacing = settings["grid_mm"]
    xs = np.arange(math.ceil(hull_points[:, 0].min() / spacing) * spacing,
                   math.floor(hull_points[:, 0].max() / spacing) * spacing + spacing / 2, spacing)
    ys = np.arange(math.ceil(hull_points[:, 1].min() / spacing) * spacing,
                   math.floor(hull_points[:, 1].max() / spacing) * spacing + spacing / 2, spacing)
    grid = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
    if len(grid) > settings["max_grid_points"]:
        return {"status": "UNKNOWN", "reason": "GRID_BUDGET", "grid_points": len(grid)}
    padding = spacing * settings["grid_padding_factor"]
    needed = radius + task["ordinary_clearance_mm"] + padding
    valid = np.all(grid @ hull.equations[:, :2].T + hull.equations[:, 2] + needed <= 0, axis=1)
    frames = planning_frames(built["frames"], settings["pose_step_deg"], extra_angles)
    obstacles = list(skins)
    if task["collision_policy"]["rod_rod"] == "NONINCIDENT_ONLY":
        obstacles += [m for m in built["members"] if m["owner"] != owner and
                      not set(owner_joints[owner]) & set(owner_joints[m["owner"]])]
    for frame in frames:
        if time.perf_counter() - started >= settings["max_seconds"]:
            return {"status": "UNKNOWN", "reason": "PLANNING_TIME_BUDGET", "grid_points": len(grid)}
        R, T = frame["poses"][owner]
        for obstacle in obstacles:
            indices = np.flatnonzero(valid)
            if not len(indices):
                break
            world = transform([[number(v) for v in p] for p in obstacle["points"]], frame["poses"][obstacle["owner"]])
            local = (world - T) @ R
            if obstacle["shape"] == "POLYGON":
                distance = polygon_distance(grid[indices], local)
                extra = 0.
            else:
                distance = segment_distance(grid[indices], *local)
                extra = number(obstacle["radius"])
            valid[indices] = distance >= needed + extra
    safe_indices = np.flatnonzero(valid)
    if not len(safe_indices):
        return {"status": "UNKNOWN", "reason": "NO_FREE_GRID_POINT", "grid_points": len(grid)}
    nearest = [int(safe_indices[np.argmin(np.linalg.norm(grid[safe_indices] - point, axis=1))]) for point in (start, end)]
    if any(np.linalg.norm(grid[index] - point) > 3 * spacing for index, point in zip(nearest, (start, end))):
        return {"status": "UNKNOWN", "reason": "NO_FREE_ENDPOINT_NODE", "grid_points": len(grid), "free_points": int(valid.sum())}
    mask = valid.reshape(len(ys), len(xs))
    first, last = [divmod(index, len(xs)) for index in nearest]
    route, explored = astar(mask, first, last)
    info = {"grid_points": len(grid), "free_points": int(valid.sum()), "expanded_nodes": explored,
            "planning_angles_deg": [f["angle_deg"] for f in frames], "grid_mm": spacing,
            "elapsed_seconds": time.perf_counter() - started}
    if route is None:
        return {"status": "UNKNOWN", "reason": "NO_PATH_IN_CURRENT_GRID", **info}
    points = [grid[y * len(xs) + x] for y, x in route]
    points = simplify(points, mask, xs[0], ys[0], spacing)
    points = [start, *points, end]
    unique = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - unique[-1]) > 1e-9:
            unique.append(point)
    if len(unique) > 64:
        return {"status": "UNKNOWN", "reason": "PATH_COMPLEXITY_BUDGET", **info}
    return {"status": "PROPOSED_RIGID_PATH", "points": np.array(unique).tolist(),
            "arc_length_mm": sum(float(np.linalg.norm(b - a)) for a, b in zip(unique[:-1], unique[1:])), **info}
