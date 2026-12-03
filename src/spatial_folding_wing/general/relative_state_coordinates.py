"""Auditable relative-pose coordinates for planar closed-chain states.

The coordinate map is a bijection for a fixed spanning tree.  ``G`` is the
root, the moving wing keeps its explicit ``x/y`` translation, and every
intermediate body stores a translation and angle relative to its tree parent.
This module is deliberately independent of interval arithmetic: callers must
wrap the formulas with an outward-rounded interval implementation before
using the coordinates as proof input.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import cos, sin

import numpy as np

from .highr_dimensional import BodyPose, DimensionalJoint


@dataclass(frozen=True, slots=True)
class RelativeStateLayout:
    """Deterministic tree and state ordering for one dimensional seed."""

    body_order: tuple[str, ...]
    traversal_order: tuple[str, ...]
    parent: Mapping[str, str]

    @property
    def intermediate(self) -> tuple[str, ...]:
        return tuple(body for body in self.traversal_order if body not in {"G", "W"})

    @property
    def state_dimension(self) -> int:
        return 2 + 3 * len(self.intermediate)

    def state_names(self) -> tuple[str, ...]:
        return ("W.x", "W.y") + tuple(
            name
            for body in self.intermediate
            for name in (f"{body}.relative_x", f"{body}.relative_y", f"{body}.relative_angle_rad")
        )


def build_relative_state_layout(
    body_ids: Sequence[str], joints: Sequence[DimensionalJoint]
) -> RelativeStateLayout:
    """Build a deterministic spanning tree rooted at fixed body ``G``.

    Every non-root body must be reachable through the physical joint graph.
    The moving wing is included in the tree but its orientation remains the
    externally supplied motion parameter, exactly as in the absolute kernel.
    """

    order = tuple(str(body) for body in body_ids)
    if len(set(order)) != len(order) or "G" not in order or "W" not in order:
        raise ValueError("body_ids must contain unique G and W bodies")
    adjacency = {body: set() for body in order}
    for joint in joints:
        if joint.body_i not in adjacency or joint.body_j not in adjacency:
            raise ValueError("joint references unknown body")
        adjacency[joint.body_i].add(joint.body_j)
        adjacency[joint.body_j].add(joint.body_i)
    parent: dict[str, str] = {}
    queue: deque[str] = deque(["G"])
    visited = {"G"}
    traversal = ["G"]
    while queue:
        current = queue.popleft()
        for neighbour in sorted(adjacency[current], key=order.index):
            if neighbour in visited:
                continue
            visited.add(neighbour)
            parent[neighbour] = current
            queue.append(neighbour)
            traversal.append(neighbour)
    if visited != set(order):
        missing = ",".join(body for body in order if body not in visited)
        raise ValueError(f"joint graph is disconnected: {missing}")
    return RelativeStateLayout(order, tuple(traversal), parent)


def relative_state_from_absolute(
    layout: RelativeStateLayout,
    poses: Mapping[str, BodyPose],
) -> tuple[float, ...]:
    """Convert absolute poses to the layout's relative state coordinates."""

    if "W" not in poses or any(body not in poses for body in layout.intermediate):
        raise ValueError("poses missing W or an intermediate body")
    moving = poses["W"]
    values = [float(moving.x), float(moving.y)]
    for body in layout.intermediate:
        pose = poses[body]
        parent_pose = _root_pose() if layout.parent[body] == "G" else poses[layout.parent[body]]
        dx = pose.x - parent_pose.x
        dy = pose.y - parent_pose.y
        c = cos(parent_pose.angle_rad)
        s = sin(parent_pose.angle_rad)
        values.extend((c * dx + s * dy, -s * dx + c * dy, pose.angle_rad - parent_pose.angle_rad))
    return tuple(values)


def absolute_poses_from_relative(
    layout: RelativeStateLayout,
    state: Sequence[float],
    moving_angle_rad: float,
) -> dict[str, BodyPose]:
    """Convert relative coordinates to absolute body poses."""

    if len(state) != layout.state_dimension:
        raise ValueError("relative state dimension mismatch")
    poses: dict[str, BodyPose] = {"G": _root_pose(), "W": BodyPose(float(state[0]), float(state[1]), float(moving_angle_rad))}
    offset = 2
    for body in layout.intermediate:
        parent_pose = poses[layout.parent[body]]
        tx, ty, delta = (float(value) for value in state[offset : offset + 3])
        c = cos(parent_pose.angle_rad)
        s = sin(parent_pose.angle_rad)
        poses[body] = BodyPose(
            parent_pose.x + c * tx - s * ty,
            parent_pose.y + s * tx + c * ty,
            parent_pose.angle_rad + delta,
        )
        offset += 3
    return poses


def relative_to_absolute_jacobian(
    layout: RelativeStateLayout,
    state: Sequence[float],
    moving_angle_rad: float,
) -> tuple[tuple[float, ...], ...]:
    """Return the exact point Jacobian of absolute pose coordinates.

    Rows are ``x,y,angle`` for W followed by each intermediate in layout
    order; columns are the relative state coordinates.  The map is triangular
    by construction, so singularity can only arise from an invalid layout,
    not from a trigonometric inverse.
    """

    dimension = layout.state_dimension
    rows = np.zeros((2 + 3 * len(layout.intermediate), dimension), dtype=float)
    rows[0, 0] = 1.0
    rows[1, 1] = 1.0
    pose_jacobians: dict[str, np.ndarray] = {
        "G": np.zeros((3, dimension), dtype=float),
        "W": np.pad(np.eye(2, dimension), ((0, 1), (0, 0))),
    }
    poses = absolute_poses_from_relative(layout, state, moving_angle_rad)
    row = 2
    for body in layout.intermediate:
        parent = layout.parent[body]
        parent_pose = poses[parent]
        body_columns = _pose_columns(layout, body)
        offset = body_columns[0]
        c = cos(parent_pose.angle_rad)
        s = sin(parent_pose.angle_rad)
        parent_jacobian = pose_jacobians[parent]
        body_jacobian = np.zeros((3, dimension), dtype=float)
        body_jacobian[0] = parent_jacobian[0]
        body_jacobian[1] = parent_jacobian[1]
        body_jacobian[2] = parent_jacobian[2]
        tx, ty = state[offset], state[offset + 1]
        body_jacobian[0] += (-s * tx - c * ty) * parent_jacobian[2]
        body_jacobian[1] += (c * tx - s * ty) * parent_jacobian[2]
        body_jacobian[0, offset] += c
        body_jacobian[0, offset + 1] -= s
        body_jacobian[1, offset] += s
        body_jacobian[1, offset + 1] += c
        body_jacobian[2, offset + 2] += 1.0
        pose_jacobians[body] = body_jacobian
        rows[row : row + 3] = body_jacobian
        row += 3
    return tuple(tuple(float(value) for value in line) for line in rows)


def _pose_columns(layout: RelativeStateLayout, body: str) -> tuple[int | None, int | None, int | None]:
    if body == "G":
        return (None, None, None)
    if body == "W":
        return (0, 1, None)
    offset = 2 + 3 * layout.intermediate.index(body)
    return (offset, offset + 1, offset + 2)


def _root_pose() -> BodyPose:
    return BodyPose(0.0, 0.0, 0.0)
