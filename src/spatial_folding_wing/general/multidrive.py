"""Bounded multi-drive coordination plans for 5R--10R exploration.

The structural screen does not provide link dimensions or a closure solution,
so a trajectory generated here is only a *coordinate schedule*.  It is useful
for exercising the later solver and for visualisation, but it must never be
presented as a realizable mechanism or a safety certificate.  The optional
fold-angle arguments bind a deterministic, synchronised finite schedule; when
they are omitted the legacy unbound template is retained for callers that only
want topology variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from .topology import drive_joint_location_options, screen_planar_r_topologies

_MINIMUM_SUPPORTED_REVOLUTE_JOINTS = 5
_MAXIMUM_SUPPORTED_REVOLUTE_JOINTS = 10
# The task contract permits one independent coordinate per revolute joint.
# Keep the planner bounded by the global 10R scope rather than silently
# narrowing multi-drive requests to three actuators.
_MAXIMUM_DRIVE_COORDINATES = 10
_MAXIMUM_TOPOLOGIES = 32
_MINIMUM_SAMPLE_COUNT = 2
_MAXIMUM_SAMPLE_COUNT = 32
_MAXIMUM_ABSOLUTE_COMMAND_ANGLE_DEG = 720.0
_DRIVE_PRIORITY = (
    "SINGLE_DRIVE_ONE_DOF",
    "SINGLE_MOTOR_MECHANICAL_SYNCHRONIZATION",
    "DUAL_DRIVE",
    "MORE_DRIVES_ONLY_IF_NECESSARY",
)
_DRIVE_LOCATIONS = ("FIXED_WING", "MOVING_WING", "FLOATING")


@dataclass(frozen=True, slots=True)
class DriveCoordinateSchedule:
    """One unbound actuated-coordinate schedule on a normalized time grid."""

    joint_id: str
    coordinate_index: int
    command_values_deg: tuple[float | None, ...]
    initial_angle_deg: float | None = None
    final_angle_deg: float | None = None
    total_sweep_deg: float | None = None
    direction: str | None = None
    coordination_gain: float | None = None
    trajectory_type: str | None = None
    installation_location: str | None = None


@dataclass(frozen=True, slots=True)
class MultiDriveExplorationPlan:
    """A topology and command-variable layout for a future dimensional solver."""

    topology_id: str
    canonical_hash: str
    body_ids: tuple[str, ...]
    joint_pairs: tuple[tuple[str, str], ...]
    revolute_joint_count: int
    mobility: int
    drive_coordinates: tuple[DriveCoordinateSchedule, ...]
    sample_parameters: tuple[float, ...]
    drive_strategy: dict[str, Any]
    coordination: dict[str, Any] | None = None
    exploration_reasons: tuple[str, ...] = ()
    infeasibility_reasons: tuple[str, ...] = ()
    state: str = "UNSIZED_EXPLORATORY"

    def payload(self) -> dict[str, Any]:
        """Return a JSON-ready contract that preserves all unknowns explicitly."""

        payload = {
            "topology_id": self.topology_id,
            "canonical_hash": self.canonical_hash,
            "body_ids": list(self.body_ids),
            "revolute_joint_count": self.revolute_joint_count,
            "joint_pairs": [list(pair) for pair in self.joint_pairs],
            "mobility": self.mobility,
            "state": self.state,
            "trajectory_parameter": "NORMALIZED_TIME",
            "sample_parameters": list(self.sample_parameters),
            "drive_coordinates": [
                {
                    "joint_id": coordinate.joint_id,
                    "coordinate_index": coordinate.coordinate_index,
                    "command_values_deg": list(coordinate.command_values_deg),
                    "initial_angle_deg": coordinate.initial_angle_deg,
                    "final_angle_deg": coordinate.final_angle_deg,
                    "total_sweep_deg": coordinate.total_sweep_deg,
                    "direction": coordinate.direction,
                    "coordination_gain": coordinate.coordination_gain,
                    "trajectory_type": coordinate.trajectory_type,
                    "installation_location": coordinate.installation_location,
                }
                for coordinate in self.drive_coordinates
            ],
            "drive_strategy": self.drive_strategy,
            "coordination": self.coordination,
            "exploration_reasons": list(self.exploration_reasons),
            "infeasibility_reasons": list(self.infeasibility_reasons),
            "closure_evaluation": "NOT_RUN",
            # A coordinate schedule is not dimensional synthesis: no link
            # dimensions or closure equations have been solved yet.
            "dimensional_synthesis": "NOT_RUN",
            "continuous_safety": "NOT_RUN",
            "reason_codes": list(
                dict.fromkeys(
                    [
                        "TOPOLOGY_SCREEN_ONLY",
                        "DIMENSIONS_NOT_INSTANTIATED",
                        "CLOSURE_NOT_SOLVED",
                        "CONTINUOUS_SAFETY_NOT_VERIFIED",
                    ]
                    + (["DRIVE_COMMAND_VALUES_UNBOUND"] if self.coordination is None else [])
                    + list(self.exploration_reasons)
                    + list(self.infeasibility_reasons)
                )
            ),
        }
        return payload


def build_multidrive_exploration_plans(
    *,
    minimum_joints: int = _MINIMUM_SUPPORTED_REVOLUTE_JOINTS,
    maximum_joints: int = _MAXIMUM_SUPPORTED_REVOLUTE_JOINTS,
    maximum_drives: int = _MAXIMUM_DRIVE_COORDINATES,
    maximum_topologies: int = _MAXIMUM_TOPOLOGIES,
    sample_count: int = 5,
    fold_initial_angle_deg: float | None = None,
    fold_target_angle_deg: float | None = None,
    motion_duration_s: float | None = None,
    maximum_angular_velocity_deg_s: float | None = None,
    maximum_angular_acceleration_deg_s2: float | None = None,
    drive_direction: str = "BOTH",
    synchronization_tolerance_deg: float | None = None,
    allowed_joint_locations: tuple[str, ...] = _DRIVE_LOCATIONS,
    allow_direct_ground_moving_joint: bool = True,
) -> tuple[MultiDriveExplorationPlan, ...]:
    """Build bounded 5R--10R coordination plans.

    The existing structural screen supplies generic mobility and independent
    joint-coordinate sets.  Supplying fold angles binds a synchronized cubic
    smooth-step schedule to every selected coordinate.  This is deliberately
    conservative in its claims: no dimensions, closure, assembly branch,
    collision, or safety result is inferred from the schedule.
    """

    _validate_request(
        minimum_joints,
        maximum_joints,
        maximum_drives,
        maximum_topologies,
        sample_count,
        fold_initial_angle_deg,
        fold_target_angle_deg,
        motion_duration_s,
        maximum_angular_velocity_deg_s,
        maximum_angular_acceleration_deg_s2,
        drive_direction,
        synchronization_tolerance_deg,
        allowed_joint_locations,
    )
    sample_parameters = tuple(index / (sample_count - 1) for index in range(sample_count))
    screens = screen_planar_r_topologies(
        minimum_joints=minimum_joints,
        maximum_joints=maximum_joints,
        maximum_drives=maximum_drives,
        maximum_topologies=maximum_topologies,
        allowed_drive_joint_locations=allowed_joint_locations,
        allow_direct_ground_moving_joint=allow_direct_ground_moving_joint,
    )
    plans: list[MultiDriveExplorationPlan] = []
    for screen in screens:
        if (
            screen.state != "RETAINED_FOR_DIMENSIONAL_SYNTHESIS"
            or not screen.recommended_drive_joint_sets
        ):
            continue
        drive_joint_ids = screen.recommended_drive_joint_sets[0]
        if len(drive_joint_ids) != screen.mobility:
            continue
        joint_records = tuple(
            {"joint_id": f"J{index + 1:02d}", "body_i": pair[0], "body_j": pair[1]}
            for index, pair in enumerate(screen.joint_pairs)
        )
        drive_strategy = _build_drive_strategy(
            screen.mobility,
            screen.recommended_drive_joint_sets,
            joint_records,
            allowed_joint_locations,
        )
        selected_locations = tuple(drive_strategy["selected_joint_locations"])
        schedules, coordination, exploration_reasons, infeasibility_reasons = (
            _build_drive_schedules(
                drive_joint_ids,
                sample_parameters,
                fold_initial_angle_deg,
                fold_target_angle_deg,
                motion_duration_s=motion_duration_s,
                maximum_angular_velocity_deg_s=maximum_angular_velocity_deg_s,
                maximum_angular_acceleration_deg_s2=maximum_angular_acceleration_deg_s2,
                drive_direction=drive_direction,
                synchronization_tolerance_deg=synchronization_tolerance_deg,
                installation_locations=selected_locations,
            )
        )
        if coordination is not None:
            coordination["drive_strategy"] = drive_strategy
        plans.append(
            MultiDriveExplorationPlan(
                topology_id=screen.topology_id,
                canonical_hash=screen.canonical_hash,
                body_ids=screen.body_ids,
                joint_pairs=screen.joint_pairs,
                revolute_joint_count=screen.revolute_joint_count,
                mobility=screen.mobility,
                drive_coordinates=schedules,
                sample_parameters=sample_parameters,
                drive_strategy=drive_strategy,
                coordination=coordination,
                exploration_reasons=exploration_reasons,
                infeasibility_reasons=infeasibility_reasons,
            )
        )
    plans.sort(
        key=lambda plan: (
            int(plan.drive_strategy["priority_rank"]),
            plan.revolute_joint_count,
            plan.topology_id,
        )
    )
    return tuple(plans)


def _validate_request(
    minimum_joints: int,
    maximum_joints: int,
    maximum_drives: int,
    maximum_topologies: int,
    sample_count: int,
    fold_initial_angle_deg: float | None,
    fold_target_angle_deg: float | None,
    motion_duration_s: float | None,
    maximum_angular_velocity_deg_s: float | None,
    maximum_angular_acceleration_deg_s2: float | None,
    drive_direction: str,
    synchronization_tolerance_deg: float | None,
    allowed_joint_locations: tuple[str, ...],
) -> None:
    values = {
        "minimum_joints": minimum_joints,
        "maximum_joints": maximum_joints,
        "maximum_drives": maximum_drives,
        "maximum_topologies": maximum_topologies,
        "sample_count": sample_count,
    }
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values.values()):
        raise ValueError("multi-drive exploration bounds must be integers, not booleans")
    if minimum_joints > maximum_joints:
        raise ValueError("minimum_joints must not exceed maximum_joints")
    if (
        minimum_joints < _MINIMUM_SUPPORTED_REVOLUTE_JOINTS
        or maximum_joints > _MAXIMUM_SUPPORTED_REVOLUTE_JOINTS
    ):
        raise ValueError("only 5R through 10R multi-drive exploration is implemented")
    if not 1 <= maximum_drives <= _MAXIMUM_DRIVE_COORDINATES:
        raise ValueError("maximum_drives must be between 1 and 10")
    if not 1 <= maximum_topologies <= _MAXIMUM_TOPOLOGIES:
        raise ValueError("maximum_topologies must be between 1 and 32")
    if not _MINIMUM_SAMPLE_COUNT <= sample_count <= _MAXIMUM_SAMPLE_COUNT:
        raise ValueError("sample_count must be between 2 and 32")
    if (fold_initial_angle_deg is None) != (fold_target_angle_deg is None):
        raise ValueError("fold initial and target angles must be provided together")
    if fold_initial_angle_deg is not None and (
        not isfinite(float(fold_initial_angle_deg))
        or not isfinite(float(fold_target_angle_deg))
    ):
        raise ValueError("fold angles must be finite numbers")
    if motion_duration_s is not None and (
        not isfinite(float(motion_duration_s)) or float(motion_duration_s) <= 0.0
    ):
        raise ValueError("motion_duration_s must be a positive finite number when supplied")
    bounded = {
        "maximum_angular_velocity_deg_s": maximum_angular_velocity_deg_s,
        "maximum_angular_acceleration_deg_s2": maximum_angular_acceleration_deg_s2,
        "synchronization_tolerance_deg": synchronization_tolerance_deg,
    }
    for name, value in bounded.items():
        if value is not None and (not isfinite(float(value)) or float(value) < 0.0):
            raise ValueError(f"{name} must be a non-negative finite number when supplied")
    if drive_direction not in {"BOTH", "POSITIVE", "NEGATIVE"}:
        raise ValueError("drive_direction must be BOTH, POSITIVE, or NEGATIVE")
    if (
        not allowed_joint_locations
        or len(set(allowed_joint_locations)) != len(allowed_joint_locations)
        or set(allowed_joint_locations) - set(_DRIVE_LOCATIONS)
    ):
        raise ValueError("allowed_joint_locations must be unique fixed, moving, or floating roles")
    if (
        (maximum_angular_velocity_deg_s is not None
         or maximum_angular_acceleration_deg_s2 is not None)
        and motion_duration_s is None
    ):
        raise ValueError("motion_duration_s is required for velocity or acceleration limits")


def _build_drive_schedules(
    drive_joint_ids: tuple[str, ...],
    sample_parameters: tuple[float, ...],
    fold_initial_angle_deg: float | None,
    fold_target_angle_deg: float | None,
    *,
    motion_duration_s: float | None,
    maximum_angular_velocity_deg_s: float | None,
    maximum_angular_acceleration_deg_s2: float | None,
    drive_direction: str,
    synchronization_tolerance_deg: float | None,
    installation_locations: tuple[str, ...],
) -> tuple[
    tuple[DriveCoordinateSchedule, ...],
    dict[str, Any] | None,
    tuple[str, ...],
    tuple[str, ...],
]:
    """Create deterministic coordinate schedules without claiming closure.

    A topology screen has no physical joint zeroes.  We therefore express the
    requested wing rotation as an equal relative sweep from a zeroed generic
    coordinate frame.  The explicit relation and reason codes make this
    assumption visible to consumers and prevent accidental safety claims.
    """

    if fold_initial_angle_deg is None or fold_target_angle_deg is None:
        schedules = tuple(
            DriveCoordinateSchedule(
                joint_id=joint_id,
                coordinate_index=index,
                command_values_deg=(None,) * len(sample_parameters),
                installation_location=installation_locations[index],
            )
            for index, joint_id in enumerate(drive_joint_ids)
        )
        return (
            schedules,
            None,
            ("DRIVE_COMMAND_VALUES_UNBOUND", "TARGET_FOLD_ANGLE_NOT_BOUND"),
            (
                "DIMENSIONS_NOT_INSTANTIATED",
                "CLOSURE_NOT_SOLVED",
                "CONTINUOUS_SAFETY_NOT_VERIFIED",
            ),
        )

    requested_sweep = float(fold_target_angle_deg) - float(fold_initial_angle_deg)
    bounded_sweep = max(
        -_MAXIMUM_ABSOLUTE_COMMAND_ANGLE_DEG,
        min(_MAXIMUM_ABSOLUTE_COMMAND_ANGLE_DEG, requested_sweep),
    )
    clamped = bounded_sweep != requested_sweep
    direction = (
        "ZERO" if bounded_sweep == 0.0 else ("POSITIVE" if bounded_sweep > 0 else "NEGATIVE")
    )
    values = tuple(_smoothstep(parameter) * bounded_sweep for parameter in sample_parameters)
    schedules = tuple(
        DriveCoordinateSchedule(
            joint_id=joint_id,
            coordinate_index=index,
            command_values_deg=values,
            initial_angle_deg=0.0,
            final_angle_deg=bounded_sweep,
            total_sweep_deg=abs(bounded_sweep),
            direction=direction,
            coordination_gain=1.0,
            trajectory_type="CUBIC_SMOOTHSTEP",
            installation_location=installation_locations[index],
        )
        for index, joint_id in enumerate(drive_joint_ids)
    )
    primary = drive_joint_ids[0]
    exploration_reasons = (
        "GENERIC_ZEROED_JOINT_COORDINATES",
        "FINITE_COORDINATE_SCHEDULE_ONLY",
        "MULTIDRIVE_EQUAL_RELATIVE_SWEEP",
    )
    infeasibility_reasons = (
        "DIMENSIONS_NOT_INSTANTIATED",
        "CLOSURE_NOT_SOLVED",
        "ASSEMBLY_BRANCH_NOT_TRACKED",
        "CONTINUOUS_SAFETY_NOT_VERIFIED",
    )
    if clamped:
        infeasibility_reasons += (
            "TARGET_FOLD_DELTA_EXCEEDS_720_DEG_COMMAND_BOUND",
            "TARGET_FOLD_NOT_REALIZED_BY_CLAMPED_SCHEDULE",
        )
    coordination = {
        "type": "SYNCHRONIZED_RELATIVE_SWEEP",
        "primary_joint_id": primary,
        "relation": "theta_i(t) = theta_i(0) + 1.0 * (theta_primary(t) - theta_primary(0))",
        "gains": {joint_id: 1.0 for joint_id in drive_joint_ids},
        "target_fold_initial_angle_deg": float(fold_initial_angle_deg),
        "target_fold_angle_deg": float(fold_target_angle_deg),
        "requested_sweep_deg": requested_sweep,
        "realized_schedule_sweep_deg": bounded_sweep,
        "trajectory_type": "CUBIC_SMOOTHSTEP",
        "continuous_solution": "NOT_PROVEN",
    }
    coordination["constraint_audit"] = _audit_coordinate_schedule(
        schedules,
        sample_parameters,
        motion_duration_s=motion_duration_s,
        maximum_angular_velocity_deg_s=maximum_angular_velocity_deg_s,
        maximum_angular_acceleration_deg_s2=maximum_angular_acceleration_deg_s2,
        drive_direction=drive_direction,
        synchronization_tolerance_deg=synchronization_tolerance_deg,
    )
    audit = coordination["constraint_audit"]
    if audit["state"] == "FAIL":
        infeasibility_reasons += ("DRIVE_CONSTRAINT_AUDIT_FAILED",)
    elif audit["state"] == "UNKNOWN":
        exploration_reasons += ("DRIVE_CONSTRAINT_AUDIT_INCOMPLETE",)
    return schedules, coordination, exploration_reasons, infeasibility_reasons


def _build_drive_strategy(
    mobility: int,
    drive_sets: tuple[tuple[str, ...], ...],
    joints: tuple[dict[str, Any], ...],
    allowed_joint_locations: tuple[str, ...],
) -> dict[str, Any]:
    joint_by_id = {str(joint["joint_id"]): joint for joint in joints}
    options: list[dict[str, Any]] = []
    for drive_set in drive_sets:
        eligible = [
            [
                location
                for location in allowed_joint_locations
                if location in drive_joint_location_options(joint_by_id[joint_id])
            ]
            for joint_id in drive_set
        ]
        options.append(
            {
                "joint_ids": list(drive_set),
                "eligible_joint_locations": eligible,
            }
        )
    selected_locations = [locations[0] for locations in options[0]["eligible_joint_locations"]]
    if mobility == 1:
        selected_tier = _DRIVE_PRIORITY[0]
        fallback_tiers: list[str] = []
        mechanical_sync = "NOT_REQUIRED"
    else:
        selected_tier = _DRIVE_PRIORITY[1]
        fallback_tiers = [
            _DRIVE_PRIORITY[2] if mobility == 2 else _DRIVE_PRIORITY[3]
        ]
        mechanical_sync = "REQUIRED_NOT_PROVEN"
    return {
        "priority_order": list(_DRIVE_PRIORITY),
        "selected_tier": selected_tier,
        "priority_rank": _DRIVE_PRIORITY.index(selected_tier) + 1,
        "independent_coordinate_count": mobility,
        "motor_count": 1,
        "mechanical_sync_constraint": mechanical_sync,
        "allowed_joint_locations": list(allowed_joint_locations),
        "selected_joint_locations": selected_locations,
        "candidate_joint_sets": options,
        "fallback_tiers": fallback_tiers,
        "selection_authority": "TOPOLOGY_JACOBIAN_ONLY",
    }


def _audit_coordinate_schedule(
    schedules: tuple[DriveCoordinateSchedule, ...],
    sample_parameters: tuple[float, ...],
    *,
    motion_duration_s: float | None,
    maximum_angular_velocity_deg_s: float | None,
    maximum_angular_acceleration_deg_s2: float | None,
    drive_direction: str,
    synchronization_tolerance_deg: float | None,
) -> dict[str, Any]:
    """Audit only the declared finite command schedule.

    This is deliberately a command-level check.  It does not infer the
    resulting link motion, actuator torque, closure, or collision clearance.
    """
    if motion_duration_s is None:
        return {
            "state": "UNKNOWN",
            "authority": "FINITE_COMMAND_SCHEDULE_ONLY",
            "reason_codes": ["MOTION_DURATION_NOT_DECLARED"],
        }
    duration = float(motion_duration_s)
    dt = duration / max(1, len(sample_parameters) - 1)
    checks: list[dict[str, Any]] = []
    failed = False
    unknown = False
    reference = schedules[0].command_values_deg if schedules else ()
    for schedule in schedules:
        values = tuple(value for value in schedule.command_values_deg if value is not None)
        if len(values) != len(sample_parameters):
            unknown = True
            checks.append({"joint_id": schedule.joint_id, "state": "UNKNOWN", "reason": "UNBOUND_COMMAND_VALUES"})
            continue
        velocity = max(
            (abs(b - a) / dt for a, b in zip(values, values[1:], strict=False)),
            default=0.0,
        )
        acceleration = max(
            (
                abs(values[index + 1] - 2 * values[index] + values[index - 1]) / (dt * dt)
                for index in range(1, len(values) - 1)
            ),
            default=0.0,
        )
        direction_ok = all(
            (b - a >= -1e-9 if drive_direction == "POSITIVE" else
             b - a <= 1e-9 if drive_direction == "NEGATIVE" else True)
            for a, b in zip(values, values[1:], strict=False)
        )
        sync_error = max(
            (abs((value - values[0]) - (ref - reference[0]))
             for value, ref in zip(values, reference, strict=False)),
            default=0.0,
        )
        limits_ok = (
            (maximum_angular_velocity_deg_s is None or velocity <= maximum_angular_velocity_deg_s + 1e-9)
            and (maximum_angular_acceleration_deg_s2 is None or acceleration <= maximum_angular_acceleration_deg_s2 + 1e-9)
            and direction_ok
            and (synchronization_tolerance_deg is None or sync_error <= synchronization_tolerance_deg + 1e-9)
        )
        failed |= not limits_ok
        checks.append({
            "joint_id": schedule.joint_id,
            "state": "PASS" if limits_ok else "FAIL",
            "maximum_velocity_deg_s": velocity,
            "maximum_acceleration_deg_s2": acceleration,
            "direction_ok": direction_ok,
            "maximum_sync_error_deg": sync_error,
        })
    return {
        "state": "FAIL" if failed else "UNKNOWN" if unknown else "PASS",
        "authority": "FINITE_COMMAND_SCHEDULE_ONLY",
        "duration_s": duration,
        "limits": {
            "maximum_angular_velocity_deg_s": maximum_angular_velocity_deg_s,
            "maximum_angular_acceleration_deg_s2": maximum_angular_acceleration_deg_s2,
            "drive_direction": drive_direction,
            "synchronization_tolerance_deg": synchronization_tolerance_deg,
        },
        "checks": checks,
        "reason_codes": [
            "COMMAND_SPEED_ACCELERATION_DIRECTION_AUDITED",
            "MECHANISM_CLOSURE_NOT_EVALUATED",
            "ACTUATOR_TORQUE_NOT_EVALUATED",
        ],
    }


def _smoothstep(parameter: float) -> float:
    """Cubic ease-in/ease-out profile with exact endpoint values."""

    return parameter * parameter * (3.0 - 2.0 * parameter)
