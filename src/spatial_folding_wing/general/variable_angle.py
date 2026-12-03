"""User-authorized v0.2 input semantics: link count excludes both wing bodies."""

from __future__ import annotations

from copy import deepcopy
from math import cos, isfinite, radians, sin

DRIVE_PRIORITY = (
    "SINGLE_DRIVE_ONE_DOF",
    "SINGLE_MOTOR_MECHANICAL_SYNCHRONIZATION",
    "DUAL_DRIVE",
    "MORE_DRIVES_ONLY_IF_NECESSARY",
)


def link_count(body_ids):
    ids = tuple(body_ids)
    if len(ids) != len(set(ids)) or not {"G", "W"} <= set(ids):
        raise ValueError("unique bodies including G and W required")
    return len(ids) - 2


def configure_variable_angle_task(
    base, *, target_fold_angle_deg, minimum_links=4, maximum_links=10
):
    """Copy a geometry task, retaining physical material and installation rules.

    Zero denotes initial-assembly validation, not a positive-time motion that
    keeps mating skins touching. A supported input angle is not a promise of
    feasible geometry at that angle.
    """
    if (
        isinstance(target_fold_angle_deg, bool)
        or not isinstance(target_fold_angle_deg, (int, float))
        or not isfinite(target_fold_angle_deg)
        or not 0 <= target_fold_angle_deg <= 180
    ):
        raise ValueError("target fold angle must be a finite number in [0, 180]")
    if (
        type(minimum_links) is not int
        or type(maximum_links) is not int
        or not 4 <= minimum_links <= maximum_links <= 10
    ):
        raise ValueError("4–10 intermediate links required, excluding G and W")
    task = deepcopy(base)
    task["schema_version"] = "0.2"
    task["anchor_placement_policy"] = "UNRESTRICTED_WITHIN_INITIAL_ENTITY_DOMAIN"
    task["anchor_role_constraints"] = []
    task["manufacturing_constraints"].pop("minimum_hinge_spacing", None)
    task["fold_requirement"].update(
        initial_angle_deg=0.0,
        target_angle_deg=float(target_fold_angle_deg),
        search_direction="SIGNED",
        moving_wing_translation="MECHANISM_GENERATED",
        prescribed_fixed_pivot=False,
    )
    task["mechanism_scope"].pop("revolute_joint_count", None)
    task["mechanism_scope"]["link_count"] = {
        "minimum": minimum_links,
        "maximum": maximum_links,
        "counting": "EXCLUDES_G_AND_W",
    }
    task["drive_strategy"] = {
        "allowed_joint_locations": ["FIXED_WING", "MOVING_WING", "FLOATING"],
        "priority": list(DRIVE_PRIORITY),
    }
    domain = task["skin_and_installation"]["unified_installation_domain"]
    pose = task["moving_wing"]["initial_pose_in_world"]
    tx, ty = pose["translation"]
    c, s = cos(radians(pose["rotation_deg"])), sin(radians(pose["rotation_deg"]))
    local_domain = deepcopy(domain)
    local_domain["vertices"] = [
        [c * (x - tx) + s * (y - ty), -s * (x - tx) + c * (y - ty)]
        for x, y in domain["vertices"]
    ]
    task["installation_zones"] = [
        {
            "zone_id": "unrestricted-ground-anchors",
            "owner": "FIXED_WING",
            "coordinate_frame_id": "world",
            "geometry": deepcopy(domain),
            "boundary_mode": "OPEN",
            "minimum_edge_margin": 0.0,
        },
        {
            "zone_id": "unrestricted-wing-anchors",
            "owner": "MOVING_WING",
            "coordinate_frame_id": "moving-wing-local",
            "geometry": local_domain,
            "boundary_mode": "OPEN",
            "minimum_edge_margin": 0.0,
        },
    ]
    return task
