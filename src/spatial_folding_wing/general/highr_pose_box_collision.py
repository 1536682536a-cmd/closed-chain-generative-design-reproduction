"""Bridge a high-R interval branch cell to rigid-body pose boxes."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

from ..collision.pose_box import RigidPoseBox


def high_r_pose_boxes_from_interval_cell(
    *,
    state_variable_names: Sequence[str],
    state_bounds: Sequence[Sequence[float]],
    parameter_interval: Sequence[float],
    intermediate_body_ids: Sequence[str],
    initial_moving_angle: float,
    target_moving_angle: float,
) -> dict[str, RigidPoseBox]:
    """Map the certified state ordering and affine W angle to body pose boxes."""

    expected = ("W.x", "W.y") + tuple(
        name
        for body_id in intermediate_body_ids
        for name in (
            f"{body_id}.x",
            f"{body_id}.y",
            f"{body_id}.angle_rad",
        )
    )
    if tuple(state_variable_names) != expected:
        raise ValueError("state variable names do not match high-R interval ordering")
    if len(state_bounds) != len(expected):
        raise ValueError("state bounds do not match high-R interval ordering")
    bounds = tuple(_finite_bounds(item, "state bounds") for item in state_bounds)
    parameter = _finite_bounds(parameter_interval, "parameter interval")
    initial = float(initial_moving_angle)
    target = float(target_moving_angle)
    if not isfinite(initial) or not isfinite(target):
        raise ValueError("moving-wing angles must be finite")
    first_angle = initial + parameter[0] * (target - initial)
    second_angle = initial + parameter[1] * (target - initial)
    boxes = {
        "G": RigidPoseBox((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        "W": RigidPoseBox(
            bounds[0], bounds[1], (min(first_angle, second_angle), max(first_angle, second_angle))
        ),
    }
    offset = 2
    for body_id in intermediate_body_ids:
        if body_id in boxes or not body_id:
            raise ValueError("intermediate body IDs must be unique and exclude G/W")
        boxes[str(body_id)] = RigidPoseBox(
            bounds[offset], bounds[offset + 1], bounds[offset + 2]
        )
        offset += 3
    return boxes


def _finite_bounds(value: Sequence[float], label: str) -> tuple[float, float]:
    try:
        lower, upper = float(value[0]), float(value[1])
    except (IndexError, TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain finite ordered pairs") from error
    if len(value) != 2 or not isfinite(lower) or not isfinite(upper) or lower > upper:
        raise ValueError(f"{label} must contain finite ordered pairs")
    return lower, upper
