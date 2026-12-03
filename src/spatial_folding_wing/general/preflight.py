"""Fail-closed entry point for the general 2D synthesis task contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .dimensional import _highr_dimensional_exploration
from .framework import generate_topology_shape_candidates
from .link_topology import screen_link_count_topologies
from .model import attach_feasibility_audit, validate_general_result, validate_general_task
from .multidrive import build_multidrive_exploration_plans
from .topology import screen_planar_r_topologies, semantic_anchor_role_requirements
from .variable_angle import DRIVE_PRIORITY, link_count


def preflight_general_synthesis_task(task: object) -> dict[str, Any]:
    """Validate a task and run a bounded non-geometric 4R--10R topology screen.

    Dimensional synthesis and continuous verification are intentionally not
    implemented.  Returning a schema-valid ``UNKNOWN`` result keeps the
    entry point useful while preserving the no-false-safe rule.
    """

    task_id = _task_id(task)
    errors = validate_general_task(task)
    if errors:
        result: dict[str, Any] = {
            "schema_version": "0.1",
            "task_id": task_id,
            "state": "INVALID",
            "is_feasible": False,
            "verification_authority": "NONE",
            "unknown_semantics": "UNKNOWN_IS_NOT_FEASIBLE",
            "reason": "General 2D task failed validation.",
            "candidates": [],
            "diagnostics": [
                {"code": error, "message": error, "severity": "ERROR"} for error in errors
            ],
        }
    elif task.get("schema_version") == "0.2":
        result = _link_count_preflight(task)
    else:
        scope = task["mechanism_scope"]
        joint_range = scope["revolute_joint_count"]
        drive_strategy = task.get("drive_strategy", {})
        allowed_drive_joint_locations = tuple(
            drive_strategy.get(
                "allowed_joint_locations",
                ("FIXED_WING", "MOVING_WING", "FLOATING"),
            )
        )
        screens = screen_planar_r_topologies(
            minimum_joints=int(joint_range["minimum"]),
            maximum_joints=int(joint_range["maximum"]),
            maximum_drives=int(scope["maximum_drives"]),
            maximum_topologies=min(int(task["optimization"]["maximum_candidates"]), 100),
            allowed_drive_joint_locations=allowed_drive_joint_locations,
            allow_direct_ground_moving_joint=not _requires_mechanism_generated_translation(
                task
            ),
            semantic_anchor_role_requirements=semantic_anchor_role_requirements(
                task.get("anchor_role_constraints")
            ),
        )
        topology_shape_candidates = generate_topology_shape_candidates(task, screens)
        retained = sum(
            screen.state == "RETAINED_FOR_DIMENSIONAL_SYNTHESIS" for screen in screens
        )
        multidrive_exploration = _multidrive_exploration(task)
        mechanism_generated_translation = (
            task["fold_requirement"].get("moving_wing_translation")
            == "MECHANISM_GENERATED"
        )
        highr_dimensional_exploration = _highr_dimensional_exploration(task, screens)
        result = {
            "schema_version": "0.1",
            "task_id": task_id,
            "state": "UNKNOWN",
            "is_feasible": False,
            "verification_authority": "NONE",
            "unknown_semantics": "UNKNOWN_IS_NOT_FEASIBLE",
            "reason": (
                "Task geometry and constraints are valid. A bounded generic 4R--10R structural "
                "screen completed, but dimensional synthesis, motion planning, and "
                "continuous safety verification are not implemented yet."
            ),
            "candidates": [],
            "topology_shape_candidates": topology_shape_candidates,
            "topology_screening": [screen.payload() for screen in screens],
            "multidrive_exploration": multidrive_exploration,
            "highr_dimensional_exploration": highr_dimensional_exploration,
            "diagnostics": [
                {
                    "code": "TOPOLOGY_SCREEN_EXPLORATORY",
                    "message": (
                        f"Screened {len(screens)} bounded generic 4R--10R topologies; {retained} "
                        "remain for dimensional synthesis. This is not a feasibility decision."
                    ),
                    "severity": "WARNING",
                }
            ]
            + (
                [
                    {
                        "code": "MULTIDRIVE_FINITE_TRAJECTORY_EXPLORATION",
                        "message": (
                            "5R--10R plans expose bounded synchronized drive-coordinate "
                            "schedules; dimensions, closure, assembly branch, collision, "
                            "and continuous safety are not solved."
                        ),
                        "severity": "WARNING",
                    }
                ]
                if multidrive_exploration
                else []
            )
            + (
                [
                    {
                        "code": "MECHANISM_GENERATED_TRANSLATION_FINITE_CLOSED_CHAIN_EXPLORATION",
                        "message": (
                            "A separate finite closed-chain path constrains only the requested "
                            "wing orientation and solves translation with the intermediate-body "
                            "poses. It remains exploratory and is not a feasibility result."
                        ),
                        "severity": "WARNING",
                    }
                ]
                if mechanism_generated_translation
                else []
            ),
        }
    result = attach_feasibility_audit(result)
    result_errors = validate_general_result(result)
    if result_errors:  # pragma: no cover - protects the stable external contract.
        raise RuntimeError(f"invalid general preflight result: {result_errors}")
    return result


def _link_count_preflight(task: Mapping[str, Any]) -> dict[str, Any]:
    scope = task["mechanism_scope"]
    counts = scope["link_count"]
    screens = screen_link_count_topologies(
        minimum_links=counts["minimum"], maximum_links=counts["maximum"],
        maximum_drives=scope["maximum_drives"],
        maximum_topologies=min(100, int(task["optimization"]["maximum_candidates"])),
    )
    retained = [s for s in screens if s.state == "RETAINED_FOR_DIMENSIONAL_SYNTHESIS"]
    tiers = []
    for priority, strategy in enumerate(DRIVE_PRIORITY, 1):
        eligible = [s for s in retained if (
            s.mobility == 1 if priority == 1 else
            s.mobility > 1 if priority == 2 else
            s.mobility == 2 if priority == 3 else s.mobility > 2
        )]
        tiers.append({
            "priority": priority, "strategy": strategy,
            "topology_ids": [s.topology_id for s in eligible],
            "status": "STRUCTURAL_HINT_ONLY",
            "requires_verified_mechanical_synchronization": priority == 2,
            "escalation_authorized_by_this_screen": False,
        })
    return {
        "schema_version": "0.2", "task_id": task["task_id"],
        "state": "UNKNOWN", "is_feasible": False,
        "verification_authority": "NONE", "unknown_semantics": "UNKNOWN_IS_NOT_FEASIBLE",
        "reason": "Variable-angle input validated; bounded link-count structural screening is not motion synthesis or a feasibility proof.",
        "scope_limit": "NON_EXHAUSTIVE_CYCLE_CHORD_FAMILIES; NO_GEOMETRY_OR_DRIVE_CERTIFICATE",
        "candidates": [], "topology_screening": [s.payload() for s in screens],
        "mechanism_summary": {
            "target_fold_angle_deg": task["fold_requirement"]["target_angle_deg"],
            "evaluation_mode": "INITIAL_ASSEMBLY_ONLY" if task["fold_requirement"]["target_angle_deg"] == 0 else "FOLD_MOTION",
            "link_count": dict(counts), "anchor_role_constraints": [],
            "retained_link_counts": sorted({link_count(s.body_ids) for s in retained}),
            "drive_priority_plan": tiers,
        },
        "diagnostics": [{"code": "LINK_COUNT_SCREEN_EXPLORATORY", "severity": "WARNING",
            "message": "Structural mobility does not establish realizable drive synchronization, closure, or continuous clearance."}],
    }


def _task_id(task: object) -> str:
    if isinstance(task, Mapping):
        value = task.get("task_id")
        if isinstance(value, str) and value:
            return value
    return "GENERAL-2D-INVALID"


def _requires_mechanism_generated_translation(task: Mapping[str, Any]) -> bool:
    fold = task.get("fold_requirement", {})
    return bool(
        isinstance(fold, Mapping)
        and (
            fold.get("moving_wing_translation") == "MECHANISM_GENERATED"
            or fold.get("prescribed_fixed_pivot") is False
        )
    )


def _multidrive_exploration(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    scope = task["mechanism_scope"]
    requested = scope["revolute_joint_count"]
    minimum = max(5, int(requested["minimum"]))
    maximum = min(10, int(requested["maximum"]))
    if minimum > maximum:
        return []
    strategy = task.get("drive_strategy", {})
    allowed_locations = tuple(
        strategy.get(
            "allowed_joint_locations",
            ("FIXED_WING", "MOVING_WING", "FLOATING"),
        )
    )
    plans = build_multidrive_exploration_plans(
        minimum_joints=minimum,
        maximum_joints=min(10, int(requested["maximum"])),
        maximum_drives=int(scope["maximum_drives"]),
        maximum_topologies=min(32, int(task["optimization"]["maximum_candidates"])),
        sample_count=5,
        fold_initial_angle_deg=float(task["fold_requirement"]["initial_angle_deg"]),
        fold_target_angle_deg=float(task["fold_requirement"]["target_angle_deg"]),
        allowed_joint_locations=allowed_locations,
        allow_direct_ground_moving_joint=not _requires_mechanism_generated_translation(
            task
        ),
    )
    return [plan.payload() for plan in plans]
