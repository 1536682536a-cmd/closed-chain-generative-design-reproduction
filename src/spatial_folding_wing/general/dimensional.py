"""Bounded 4R--10R dimensional synthesis for the general 2D task contract.

The module deliberately exposes only an exploratory, sampled result.  It is
the bridge between the geometry-first contract and the existing deterministic
four-bar closure scan; a future continuation/CCD stage is the only place that
may upgrade a candidate to ``VERIFIED``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import atan2, cos, hypot, pi, sin, tan
from typing import Any

from ..collision import (
    ConservativeIntervalStatus,
    KinematicIntervalResult,
    KinematicIntervalStatus,
    LipschitzIntervalStatus,
    MotionEnvelopePose,
    MotionEnvelopeStatus,
    PolygonObstacle,
    PolylineEnvelope,
    RigidIntervalStatus,
    SharedLinkJoint,
    WingIntervalStatus,
    WingMotionSample,
    WingSeparationStatus,
    check_sampled_wing_separation,
    discrete_clearance_curve,
    screen_adaptive_rigid_motion_intervals,
    screen_conservative_motion_intervals,
    screen_discrete_motion_envelopes,
    screen_kinematic_lipschitz_intervals,
    screen_rigid_lipschitz_intervals,
    screen_rigid_motion_intervals,
    screen_wing_motion_intervals,
)
from ..synthesis.generic_fourbar import synthesize_generic_fourbar_task
from .continuous_fourbar import (
    FourBarBranchModel,
    continue_fourbar_branch,
    prove_fourbar_closure_interval,
)
from .entity_audit import InitialEntityAudit, audit_initial_entity_installation
from .framework import generate_topology_shape_candidates
from .highr_dimensional import (
    build_high_r_closest_exploratory_candidate,
    continue_high_r_closure,
    instantiate_high_r_seed,
    instantiate_high_r_seed_layouts,
    moving_pose_samples_from_task,
    search_high_r_installation_layouts,
)
from .highr_motion_screening import screen_high_r_closure_motion
from .mechanism_generated import solve_mechanism_generated_translation
from .model import attach_feasibility_audit, validate_general_result, validate_general_task
from .multidrive import build_multidrive_exploration_plans
from .pareto import metrics_for_candidate, summarize_exploratory_pareto
from .shape_synthesis import build_link_shape_options, rank_shape_combinations
from .topology import screen_planar_r_topologies, semantic_anchor_role_requirements

Point = tuple[float, float]


def synthesize_general_2d_task(task: object) -> dict[str, Any]:
    """Run bounded 4R--10R sizing after the general geometry contract is valid."""

    task_id = _task_id(task)
    errors = validate_general_task(task)
    if errors:
        return _result(
            task_id,
            "INVALID",
            "NONE",
            "General 2D task failed validation.",
            diagnostics=[_diagnostic(error, "ERROR") for error in errors],
        )
    assert isinstance(task, Mapping)
    scope = task["mechanism_scope"]
    joint_range = scope["revolute_joint_count"]
    screens = screen_planar_r_topologies(
        minimum_joints=int(joint_range["minimum"]),
        maximum_joints=int(joint_range["maximum"]),
        maximum_drives=int(scope["maximum_drives"]),
        # Keep topology coverage independent from the dimensional candidate
        # budget so every requested R-count (including the eight-bar (8-link, 10R)--10R fallback
        # seeds) reaches the finite sizing stage.
        maximum_topologies=max(32, min(int(task["optimization"]["maximum_candidates"]), 100)),
        allow_direct_ground_moving_joint=not _requires_mechanism_generated_translation(
            task
        ),
        semantic_anchor_role_requirements=semantic_anchor_role_requirements(
            task.get("anchor_role_constraints")
        ),
    )
    topology_shape_candidates = generate_topology_shape_candidates(task, screens)
    highr_exploration = _highr_dimensional_exploration(task, screens)
    highr_candidates = _highr_diagnostic_candidates(
        task,
        highr_exploration,
        maximum_candidates=max(0, int(task["optimization"]["maximum_candidates"]) - 1),
    )
    pareto_summary = _build_pareto_summary(None, highr_exploration)
    multidrive_plans = _multidrive_exploration(task)
    multidrive_diagnostics = (
        [
            _diagnostic(
                "MULTIDRIVE_FINITE_TRAJECTORY_EXPLORATION",
                "WARNING",
                "5R--10R retained topologies include bounded synchronized coordinate "
                "schedules. Joint locations, closure, assembly branch, collision, and "
                "continuous safety are still not solved.",
            )
        ]
        if multidrive_plans
        else []
    )
    fourbar = _opposite_ground_wing_fourbar(screens)
    if fourbar is None:
        _annotate_candidate_pool(
            highr_candidates,
            allow_curved=bool(scope["allow_curved_links"]),
            task=task,
        )
        return _result(
            task_id,
            "UNKNOWN",
            "NONE",
            "No supported opposite-ground/wing 4R topology is available in the requested scope.",
            candidates=highr_candidates,
            topology_shape_candidates=topology_shape_candidates,
            topology_screening=[screen.payload() for screen in screens],
            highr_dimensional_exploration=highr_exploration,
            multidrive_exploration=multidrive_plans,
            pareto_exploration=pareto_summary,
            diagnostics=[
                _diagnostic("DIMENSIONAL_4R_OUTSIDE_REQUESTED_SCOPE", "WARNING"),
                _diagnostic(
                    "HIGHER_R_DIMENSIONAL_SEARCH_FINITE_ONLY",
                    "WARNING",
                    "5R--10R dimensional records are finite seeded closure searches; they are not continuous safety certificates.",
                ),
            ]
            + multidrive_diagnostics,
        )

    raw = synthesize_generic_fourbar_task(_legacy_fourbar_task(task))
    diagnostics = [
        _diagnostic("DIMENSIONAL_4R_DISCRETE_SCREEN", "WARNING"),
        _diagnostic("CONTINUOUS_SAFETY_NOT_VERIFIED", "WARNING"),
    ] + multidrive_diagnostics
    if raw.get("state") != "PRELIMINARY":
        diagnostics.append(_diagnostic("NO_4R_CANDIDATE_IN_SEARCH_BUDGET", "WARNING"))
        fallback = _fallback_layout_candidate(task, fourbar.topology_id)
        candidate_budget = max(1, int(task["optimization"]["maximum_candidates"]))
        combined_candidates = [fallback, *highr_candidates][:candidate_budget]
        _annotate_candidate_pool(
            combined_candidates,
            allow_curved=bool(scope["allow_curved_links"]),
            task=task,
        )
        diagnostics.extend(
            [
                _diagnostic(
                    "FALLBACK_LAYOUT_DRAFT_ONLY",
                    "WARNING",
                    "The finite 4R closure search did not close. A geometry-derived layout draft is returned for editing; it is not a kinematic or safety result.",
                ),
                _diagnostic(
                    "FALLBACK_LAYOUT_REQUIRES_CLOSURE_AND_CCD",
                    "WARNING",
                    "The draft reports installation-zone points and link geometry, but closure, continuous motion, collision, drive sizing, and manufacturing constraints remain unresolved.",
                ),
            ]
        )
        return _result(
            task_id,
            "UNKNOWN",
            "NONE",
            (
                "The 4R dimensional scan returned no closed candidate. "
                "A geometry-derived installation layout draft is provided for interactive refinement."
            ),
            # Keep the editable fallback as the primary candidate when the
            # supported 4R scan cannot close; high-R records remain available
            # in ``highr_dimensional_exploration`` for diagnostic browsing.
            candidates=combined_candidates,
            topology_shape_candidates=topology_shape_candidates,
            topology_screening=[screen.payload() for screen in screens],
            highr_dimensional_exploration=highr_exploration,
            multidrive_exploration=multidrive_plans,
            pareto_exploration=pareto_summary,
            diagnostics=diagnostics
            + _search_diagnostics(raw)
            + [
                _diagnostic(
                    "HIGH_R_CANDIDATES_RETAINED_FOR_COMPARISON",
                    "INFO",
                    f"Retained {max(0, len(combined_candidates) - 1)} sampled candidates with five to ten revolute joints for comparison.",
                )
            ],
        )

    candidate = _candidate_from_legacy(task, raw, fourbar.topology_id)
    _attach_initial_entity_audit(task, candidate)
    candidate["selection_rank"] = 1
    candidate["recommended"] = True
    drive_screen = _screen_drive_engineering(task, candidate)
    candidate["drive_checks"] = drive_screen["checks"]
    candidate["verification"]["drive_engineering"] = drive_screen
    if drive_screen["status"] == "FAIL":
        candidate["candidate_state"] = "REJECTED"
        candidate["failure_reasons"] = list(drive_screen["reason_codes"])
        diagnostics.append(
            _diagnostic(
                "DRIVE_ENGINEERING_CONSTRAINTS_REJECTED",
                "WARNING",
                f"Candidate {candidate['candidate_id']} violates one or more declared drive limits.",
            )
        )
    elif drive_screen["status"] == "UNKNOWN":
        diagnostics.append(
            _diagnostic(
                "DRIVE_ENGINEERING_CONSTRAINTS_NOT_PROVEN",
                "WARNING",
                f"A declared drive limit could not be evaluated for {candidate['candidate_id']}; it remains UNKNOWN.",
            )
        )
    alternate_candidates: list[dict[str, Any]] = []
    raw_alternates = raw.get("candidates", ())
    if isinstance(raw_alternates, Sequence) and not isinstance(raw_alternates, str | bytes):
        for index, alternate_raw in enumerate(raw_alternates[1:], start=2):
            if not isinstance(alternate_raw, Mapping):
                continue
            try:
                alternate = _candidate_from_legacy(
                    task, alternate_raw, f"{fourbar.topology_id}-ALT{index:02d}"
                )
            except (KeyError, TypeError, ValueError):
                continue
            alternate["selection_rank"] = index
            alternate["recommended"] = False
            alternate["candidate_state"] = "EXPLORATORY"
            _attach_initial_entity_audit(task, alternate)
            alternate_drive_screen = _screen_drive_engineering(task, alternate)
            alternate["drive_checks"] = alternate_drive_screen["checks"]
            alternate["verification"]["drive_engineering"] = alternate_drive_screen
            if alternate_drive_screen["status"] == "FAIL":
                alternate["candidate_state"] = "REJECTED"
                alternate["failure_reasons"] = list(alternate_drive_screen["reason_codes"])
            alternate_candidates.append(alternate)
    candidate_pool = [candidate, *alternate_candidates]
    candidate_limit = max(1, min(100, int(task["optimization"]["maximum_candidates"])))
    branch_diagnostic = _diagnose_fourbar_branch(raw)
    candidate["verification"]["branch_tracking"] = branch_diagnostic["payload"]
    diagnostics.append(branch_diagnostic["diagnostic"])
    envelope_diagnostic = _screen_candidate_motion_envelope(task, raw, candidate)
    # Preserve the d_min(theta) evidence even when the sampled screen rejects
    # the candidate, so the caller receives an actionable infeasibility cause.
    candidate["verification"]["clearance_curve"] = envelope_diagnostic["clearance_curve"]
    candidate["verification"]["interval_sweep_screen"] = envelope_diagnostic.get(
        "interval_sweep_screen",
        {
            "status": "UNAVAILABLE",
            "authority": "CONSERVATIVE_PIECEWISE_LINEAR_AABB_BOUND",
            "is_clear_under_model": False,
            "reason": "INTERVAL_SWEEP_SCREEN_NOT_AVAILABLE",
        },
    )
    diagnostics.extend(envelope_diagnostic["diagnostics"])
    if not envelope_diagnostic["acceptable"]:
        rejected_candidates = [*candidate_pool, *highr_candidates][:candidate_limit]
        _annotate_candidate_pool(
            rejected_candidates,
            allow_curved=bool(scope["allow_curved_links"]),
            task=task,
        )
        pareto_summary = _build_pareto_summary(candidate, highr_exploration)
        return _result(
            task_id,
            "UNKNOWN",
            "NONE",
            (
                "A reconstructed sampled 4R motion trace was rejected because the wing "
                "separation or thick-link envelope check witnessed insufficient clearance "
                "from a wing boundary, keep-out zone, or another link."
            ),
            candidates=rejected_candidates,
            topology_shape_candidates=topology_shape_candidates,
            topology_screening=[screen.payload() for screen in screens],
            highr_dimensional_exploration=highr_exploration,
            multidrive_exploration=multidrive_plans,
            pareto_exploration=pareto_summary,
            diagnostics=diagnostics,
        )
    candidate["clearance"] = envelope_diagnostic["clearance"]
    candidate["motion"]["fold_angle_samples_deg"] = envelope_diagnostic["fold_angles"]
    candidate["motion"]["sample_count"] = len(envelope_diagnostic["samples"])
    candidate["motion"]["samples"] = envelope_diagnostic["samples"]
    candidate["verification"]["wing_separation"] = envelope_diagnostic["wing_separation"]
    candidate["verification"]["kinematic_lipschitz_screen"] = envelope_diagnostic.get(
        "kinematic_lipschitz_screen", {}
    )
    kinematic_proven = (
        candidate["verification"]["kinematic_lipschitz_screen"].get("proof_status") == "PROVEN"
    )
    # The wing interval screen certifies only its declared rigid
    # rotation/translation interpolation model.  It is not a proof of the
    # actual linkage trace, so it must not satisfy the global VERIFIED gate.
    wing_proven = (
        candidate["verification"]["wing_separation"].get("continuous_proof") == "PROVEN"
    )
    if kinematic_proven and wing_proven:
        candidate["verification"].update(
            {
                "initial_assembly": "PROVEN",
                "fixed_installation_points": "PROVEN",
                "moving_installation_points": "PROVEN",
                "intermediate_space": "PROVEN",
                "drive_realizability": "PROVEN",
                "manufacturing_constraints": (
                    "PROVEN"
                    if candidate["verification"].get("manufacturing", {}).get("status")
                    in {"PASS", "NOT_REQUESTED"}
                    else "NOT_PROVEN"
                ),
            }
        )
        candidate["motion"]["continuous_proof"] = "PROVEN"
        candidate["motion"]["target_reached"] = True
    candidate["objectives"]["pareto_metrics"] = metrics_for_candidate(candidate)
    pareto_summary = _build_pareto_summary(candidate, highr_exploration)
    verified = (
        kinematic_proven
        and wing_proven
        and candidate["verification"]["initial_entity_installation"]["status"] == "PASS"
        and candidate["verification"].get("manufacturing_constraints") == "PROVEN"
        and drive_screen["status"] in {"PASS", "NOT_REQUESTED"}
    )
    if verified:
        diagnostics.append(
            _diagnostic(
                "CONTINUOUS_CCD_PROVEN_BY_KINEMATIC_LIPSCHITZ_BOUND",
                "INFO",
                "The analytic 4R branch rate bound and conservative wing interval bound cover the declared motion path.",
            )
        )
    else:
        diagnostics.append(_diagnostic("CONTINUOUS_CCD_NOT_PROVEN", "WARNING"))
    combined_candidates = [*candidate_pool, *highr_candidates][:candidate_limit]
    _annotate_candidate_pool(
        combined_candidates,
        allow_curved=bool(scope["allow_curved_links"]),
        task=task,
    )
    result = _result(
        task_id,
        "VERIFIED" if verified else "EXPLORATORY",
        "CONSERVATIVE_CCD" if verified else "DISCRETE_NUMERICAL_SCREEN",
        (
            "A 4R candidate reaches the requested fold angle and passes the declared "
            "conservative continuous safety bounds."
            if verified
            else "A 4R candidate reaches the requested fold angle within the sampled "
            "tolerance. It has not passed continuous collision detection."
        ),
        candidates=combined_candidates,
        topology_shape_candidates=topology_shape_candidates,
        topology_screening=[screen.payload() for screen in screens],
        highr_dimensional_exploration=highr_exploration,
        multidrive_exploration=multidrive_plans,
        pareto_exploration=pareto_summary,
        diagnostics=diagnostics,
        feasible=verified,
    )
    result_errors = validate_general_result(result)
    if result_errors:  # pragma: no cover - keeps the public contract fail closed.
        raise RuntimeError(f"invalid bounded 4R result: {result_errors}")
    return result


def _legacy_fourbar_task(task: Mapping[str, Any]) -> dict[str, Any]:
    fold = task["fold_requirement"]
    initial_angle = float(fold["initial_angle_deg"])
    target_angle = float(fold["target_angle_deg"])
    moving = task["moving_wing"]
    pose = moving["initial_pose_in_world"]
    return {
        "workbench_mode": "GENERIC_4R_EXPLORATION",
        "boundary_contact_policy": "ALLOW_DESIGNATED_COMMON_EDGE_PASSAGE",
        "minimum_gap": task["minimum_safe_clearance"],
        "angle_requirement": {
            "initial_rotation_q": tan(initial_angle * 3.141592653589793 / 360.0),
            "terminal_rotation_q": tan(target_angle * 3.141592653589793 / 360.0),
            "terminal_tolerance_degrees": fold["tolerance_deg"],
        },
        "fixed_wing": task["fixed_wing"],
        "moving_wing": {
            "coordinate_frame_id": "moving-wing-local",
            "geometry": moving["geometry"],
            "initial_pose_in_world": {
                "translation": pose["translation"],
                "rotation_q": tan(float(pose["rotation_deg"]) * 3.141592653589793 / 360.0),
            },
        },
        "installation_zones": [
            {
                "owner": zone["owner"],
                "coordinate_frame_id": zone["coordinate_frame_id"],
                "geometry": zone["geometry"],
            }
            for zone in task["installation_zones"]
        ],
        "keep_out_zones": task["keep_out_zones"],
        "manufacturing_constraints": task.get("manufacturing_constraints", {}),
        "maximum_candidates": int(task["optimization"]["maximum_candidates"]),
        "design_bounds": {"maximum_curve_deviation": 0.0},
    }


def _search_diagnostics(raw: Mapping[str, Any]) -> list[dict[str, str]]:
    """Translate bounded-search outcomes without treating them as impossibility proofs."""

    state = str(raw.get("state", "UNKNOWN"))
    if state == "INVALID":
        return [_diagnostic("LEGACY_4R_ADAPTER_INPUT_ERROR", "ERROR")]
    if state == "NO_CANDIDATE":
        diagnostics = [_diagnostic("4R_SEARCH_BUDGET_EXHAUSTED", "WARNING")]
        checks = raw.get("checks")
        if isinstance(checks, Mapping):
            for _check_name, value in checks.items():
                if str(value) == "TOPOLOGICALLY_INCOMPATIBLE":
                    diagnostics.append(
                        _diagnostic(
                            "TOPOLOGICALLY_INCOMPATIBLE",
                            "ERROR",
                            "The declared boundary-contact policy is incompatible with strict interior installation points.",
                        )
                    )
        reasons = raw.get("failure_reasons", [])
        if isinstance(reasons, Sequence):
            for reason in reasons:
                reason_code = str(reason)
                if reason_code.startswith("MANUFACTURING_"):
                    diagnostics.append(
                        _diagnostic(
                            reason_code,
                            "WARNING",
                            "Every finite 4R candidate was rejected by the requested manufacturing constraint.",
                        )
                    )
                elif reason_code not in {
                    "SEARCH_BUDGET_EXHAUSTED",
                    "MANUFACTURING_CONSTRAINTS_REJECTED",
                }:
                    diagnostics.append(
                        _diagnostic(
                            reason_code,
                            "WARNING",
                            "The bounded 4R search recorded this rejection category; it is not a global infeasibility proof.",
                        )
                    )
        return diagnostics
    return [_diagnostic("4R_SEARCH_RETURNED_UNEXPECTED_STATE", "WARNING")]


def _opposite_ground_wing_fourbar(screens: list[Any]) -> Any | None:
    for screen in screens:
        if (
            screen.state == "RETAINED_FOR_DIMENSIONAL_SYNTHESIS"
            and screen.revolute_joint_count == 4
            and not any({"G", "W"} == set(pair) for pair in screen.joint_pairs)
        ):
            return screen
    return None


def _manufacturing_screen_result(
    constraints: Mapping[str, Any] | None, checks: object
) -> dict[str, Any]:
    """Normalize bounded manufacturing evidence without granting proof."""

    if not constraints:
        return {
            "status": "NOT_REQUESTED",
            "checks": [],
            "evidence_scope": "NOT_REQUESTED",
            "witness": None,
        }
    if not isinstance(checks, Sequence) or isinstance(checks, str | bytes):
        return {
            "status": "UNKNOWN",
            "checks": [],
            "evidence_scope": "DISCRETE_INITIAL_AND_SAMPLED_POSES",
            "witness": None,
            "reason_codes": ["MANUFACTURING_EVIDENCE_MISSING"],
        }
    records = [dict(item) for item in checks if isinstance(item, Mapping)]
    failed = next((item for item in records if item.get("status") == "FAIL"), None)
    if failed is not None:
        return {
            "status": "FAIL",
            "checks": records,
            "evidence_scope": "DISCRETE_INITIAL_AND_SAMPLED_POSES",
            "witness": failed,
            "reason_codes": [
                str(failed.get("reason_code") or "MANUFACTURING_CONSTRAINT_VIOLATION")
            ],
        }
    if records and all(item.get("status") == "PASS" for item in records):
        return {
            "status": "PASS",
            "checks": records,
            "evidence_scope": "DISCRETE_INITIAL_AND_SAMPLED_POSES",
            "witness": None,
            "reason_codes": [],
        }
    return {
        "status": "UNKNOWN",
        "checks": records,
        "evidence_scope": "DISCRETE_INITIAL_AND_SAMPLED_POSES",
        "witness": None,
        "reason_codes": ["MANUFACTURING_EVIDENCE_INCOMPLETE"],
    }


def _screen_drive_engineering(
    task: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    """Screen optional drive limits against the returned actuator schedule.

    The current 4R schedule is a normalized cubic smooth-step.  Its peak
    derivative is 1.5 and the conservative peak second derivative is 6.0;
    dividing by the declared duration converts those bounds to physical units.
    Other schedules are retained as UNKNOWN, never treated as passing.
    """

    constraints = task.get("drive_constraints")
    if not constraints:
        return {
            "status": "NOT_REQUESTED",
            "checks": [],
            "reason_codes": [],
            "synchronization": {"status": "NOT_REQUESTED"},
        }
    if not isinstance(constraints, Mapping):
        return {
            "status": "UNKNOWN",
            "checks": [],
            "reason_codes": ["DRIVE_CONSTRAINTS_NOT_OBJECT"],
            "synchronization": {"status": "UNKNOWN"},
        }

    duration_value = constraints.get("motion_duration_s")
    duration = float(duration_value) if duration_value is not None else None
    checks: list[dict[str, Any]] = []
    reason_codes: list[str] = []
    drives = candidate.get("drives", ())
    if not isinstance(drives, Sequence) or isinstance(drives, str | bytes):
        drives = ()
    unknown = False

    def record(
        name: str, required: object, measured: object, status: str, reason: str | None = None
    ) -> None:
        margin = None
        if isinstance(required, int | float) and isinstance(measured, int | float):
            margin = float(required) - float(measured)
        row = {
            "constraint": name,
            "status": status,
            "required": required,
            "measured": measured,
            "margin": margin,
            "evidence_scope": "BOUNDED_4R_DRIVE_SCHEDULE",
            "reason_code": reason,
        }
        checks.append(row)
        if reason and reason not in reason_codes:
            reason_codes.append(reason)

    for drive in drives:
        if not isinstance(drive, Mapping):
            unknown = True
            record("drive_schedule", None, None, "UNKNOWN", "DRIVE_SCHEDULE_INVALID")
            continue
        joint_id = str(drive.get("joint_id", "UNKNOWN"))
        initial = float(drive.get("initial_angle_deg", 0.0))
        final = float(drive.get("final_angle_deg", 0.0))
        sweep = final - initial
        label = f"{joint_id}:"
        if "maximum_angle_deg" in constraints:
            measured = max(abs(initial), abs(final))
            limit = float(constraints["maximum_angle_deg"])
            record(
                label + "maximum_angle_deg",
                limit,
                measured,
                "PASS" if measured <= limit + 1e-9 else "FAIL",
                None if measured <= limit + 1e-9 else "DRIVE_MAXIMUM_ANGLE_EXCEEDED",
            )
        if "maximum_stroke_deg" in constraints:
            measured = abs(sweep)
            limit = float(constraints["maximum_stroke_deg"])
            record(
                label + "maximum_stroke_deg",
                limit,
                measured,
                "PASS" if measured <= limit + 1e-9 else "FAIL",
                None if measured <= limit + 1e-9 else "DRIVE_MAXIMUM_STROKE_EXCEEDED",
            )
        direction = constraints.get("direction")
        if direction in {"POSITIVE", "NEGATIVE"}:
            passed = (
                direction == "POSITIVE"
                and sweep >= -1e-9
                or direction == "NEGATIVE"
                and sweep <= 1e-9
            )
            record(
                label + "direction",
                direction,
                "POSITIVE" if sweep >= 0 else "NEGATIVE",
                "PASS" if passed else "FAIL",
                None if passed else "DRIVE_DIRECTION_VIOLATION",
            )
        schedule = drive.get("schedule")
        schedule_type = schedule.get("type") if isinstance(schedule, Mapping) else None
        if (
            "maximum_angular_velocity_deg_s" in constraints
            or "maximum_angular_acceleration_deg_s2" in constraints
        ):
            if duration is None or schedule_type != "NORMALIZED_TIME_POLYNOMIAL":
                unknown = True
                record(
                    label + "rate_limits",
                    "EVALUABLE",
                    None,
                    "UNKNOWN",
                    "DRIVE_RATE_NOT_EVALUATED",
                )
            else:
                peak_velocity = 1.5 * abs(sweep) / duration
                peak_acceleration = 6.0 * abs(sweep) / (duration * duration)
                if "maximum_angular_velocity_deg_s" in constraints:
                    limit = float(constraints["maximum_angular_velocity_deg_s"])
                    record(
                        label + "maximum_angular_velocity_deg_s",
                        limit,
                        peak_velocity,
                        "PASS" if peak_velocity <= limit + 1e-9 else "FAIL",
                        None
                        if peak_velocity <= limit + 1e-9
                        else "DRIVE_MAXIMUM_VELOCITY_EXCEEDED",
                    )
                if "maximum_angular_acceleration_deg_s2" in constraints:
                    limit = float(constraints["maximum_angular_acceleration_deg_s2"])
                    record(
                        label + "maximum_angular_acceleration_deg_s2",
                        limit,
                        peak_acceleration,
                        "PASS" if peak_acceleration <= limit + 1e-9 else "FAIL",
                        None
                        if peak_acceleration <= limit + 1e-9
                        else "DRIVE_MAXIMUM_ACCELERATION_EXCEEDED",
                    )

    synchronization: dict[str, Any]
    tolerance = constraints.get("synchronization_tolerance_deg")
    if tolerance is None:
        synchronization = {"status": "NOT_REQUESTED", "measured_error_deg": None}
    elif len(drives) <= 1:
        synchronization = {
            "status": "PASS",
            "required_tolerance_deg": float(tolerance),
            "measured_error_deg": 0.0,
            "evidence_scope": "SINGLE_DRIVE_TRIVIAL_SYNCHRONIZATION",
        }
    else:
        unknown = True
        synchronization = {
            "status": "UNKNOWN",
            "required_tolerance_deg": float(tolerance),
            "measured_error_deg": None,
            "evidence_scope": "MULTI_DRIVE_TRACE_NOT_AVAILABLE",
            "reason_code": "DRIVE_SYNCHRONIZATION_NOT_EVALUATED",
        }
        reason_codes.append("DRIVE_SYNCHRONIZATION_NOT_EVALUATED")

    status = (
        "FAIL"
        if any(row["status"] == "FAIL" for row in checks) or synchronization["status"] == "FAIL"
        else "UNKNOWN"
        if unknown
        or any(row["status"] == "UNKNOWN" for row in checks)
        or synchronization["status"] == "UNKNOWN"
        else "PASS"
    )
    return {
        "status": status,
        "checks": checks,
        "synchronization": synchronization,
        "motion_duration_s": duration,
        "reason_codes": reason_codes,
        "evidence_scope": "BOUNDED_4R_DRIVE_SCHEDULE",
    }


def _candidate_from_legacy(
    task: Mapping[str, Any], raw: Mapping[str, Any], topology_id: str
) -> dict[str, Any]:
    summary = raw["mechanism_summary"]
    initial = summary["motion"]["initial_joints"]
    moving_local = summary["motion"]["moving_attachment_local"]
    links = {link["link_id"]: link for link in summary["links"]}
    target = float(task["fold_requirement"]["target_angle_deg"])
    initial_angle = float(task["fold_requirement"]["initial_angle_deg"])
    input_sweep = float(summary["motion"]["input_sweep_degrees"])
    radius = float(task["link_envelope"]["default_radius"])
    manufacturing_checks = raw.get("manufacturing_checks", [])
    manufacturing = _manufacturing_screen_result(
        task.get("manufacturing_constraints"), manufacturing_checks
    )
    return {
        "candidate_id": f"{topology_id}-D4R-001",
        "candidate_state": "EXPLORATORY",
        "topology": {
            "body_ids": ["G", "W", "L0", "L1"],
            "revolute_joint_count": 4,
            "revolute_joint_pairs": [["G", "L0"], ["L0", "W"], ["W", "L1"], ["L1", "G"]],
            "fixed_wing_body_id": "G",
            "moving_wing_body_id": "W",
        },
        "joints": [
            _joint("A", "G", "L0", initial["A"], "FIXED_WING", True),
            _joint("B", "L0", "W", initial["B"], "MOVING_WING", False),
            _joint("C", "W", "L1", initial["C"], "MOVING_WING", False),
            _joint("D", "L1", "G", initial["D"], "FIXED_WING", False),
        ],
        "links": [
            _link("input-link", "L0", ["A", "B"], links["input-link"], radius),
            _link("coupler-link", "W", ["B", "C"], links["coupler-link"], radius),
            _link("output-link", "L1", ["C", "D"], links["output-link"], radius),
        ],
        "drives": [
            {
                "joint_id": "A",
                "initial_angle_deg": 0.0,
                "final_angle_deg": input_sweep,
                "schedule": {"type": "NORMALIZED_TIME_POLYNOMIAL", "parameters": {"order": 3}},
            }
        ],
        "motion": {
            "fold_angle_samples_deg": [initial_angle, target],
            # A legacy discrete trace can retain a branch numerically, but it
            # cannot establish continuity over every intervening configuration.
            "assembly_branch_continuous": False,
            "moving_attachment_local": moving_local,
            "sample_count": raw["metrics"]["motion_samples"],
        },
        "clearance": {
            "global_minimum": min(
                float(raw["metrics"]["minimum_sampled_wing_clearance"]),
                float(raw["metrics"]["minimum_sampled_curve_clearance"]),
            ),
            "motion_parameter": 0.0,
            "fold_angle_deg": initial_angle,
            "object_pair": ["mechanism-centerline", "wing-boundary"],
            "closest_points": [_numeric_point(initial["A"]), _numeric_point(initial["B"])],
            "method": "DISCRETE_SAMPLING",
        },
        "objectives": {
            "total_intermediate_link_length": float(links["input-link"]["length"])
            + float(links["output-link"]["length"]),
            "terminal_fold_error_deg": float(
                raw["metrics"]["terminal_fold_angle_error_degrees"]
            ),
        },
        "verification": {
            "state": "EXPLORATORY",
            "authority": "DISCRETE_NUMERICAL_SCREEN",
            "continuous_collision_detection": "NOT_RUN",
            "manufacturing_checks": manufacturing_checks,
            "manufacturing": manufacturing,
            "manufacturing_constraints": (
                "PASS"
                if manufacturing["status"] == "PASS"
                else "NOT_REQUESTED"
                if manufacturing["status"] == "NOT_REQUESTED"
                else "NOT_PROVEN"
            ),
        },
        "manufacturing_checks": manufacturing_checks,
    }


def _fallback_layout_candidate(task: Mapping[str, Any], topology_id: str) -> dict[str, Any]:
    """Build an installation-zone layout when finite closure search misses.

    This is deliberately a *draft*: the points are useful for the workbench,
    but no loop closure or motion is inferred from them.  Returning this typed
    object keeps arbitrary adjacent wing inputs actionable without weakening
    the fail-closed feasibility semantics.
    """

    fixed_zone = next(
        zone for zone in task["installation_zones"] if zone["owner"] == "FIXED_WING"
    )
    moving_zone = next(
        zone for zone in task["installation_zones"] if zone["owner"] == "MOVING_WING"
    )
    fixed_points = [
        (float(point[0]), float(point[1])) for point in fixed_zone["geometry"]["vertices"]
    ]
    moving_local = [
        (float(point[0]), float(point[1])) for point in moving_zone["geometry"]["vertices"]
    ]
    pose = task["moving_wing"]["initial_pose_in_world"]
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose["rotation_deg"]) * pi / 180.0
    moving_points = [
        (tx + cos(angle) * x - sin(angle) * y, ty + sin(angle) * x + cos(angle) * y)
        for x, y in moving_local
    ]
    fixed_pair = _farthest_pair(fixed_points)
    moving_pair = _farthest_pair(moving_points)
    A, D = fixed_pair
    B, C = moving_pair
    midpoint = ((B[0] + C[0]) / 2.0, (B[1] + C[1]) / 2.0)
    radius = float(task["link_envelope"]["default_radius"])
    links = (
        _draft_link("input-link", "L0", "A", "B", A, B, radius),
        _draft_link("coupler-link", "W", "B", "C", B, C, radius),
        _draft_link("output-link", "L1", "C", "D", C, D, radius),
    )
    layout_audit = _audit_layout_draft(task, links)
    layout_state = (
        "LAYOUT_DRAFT_OUTSIDE_ALLOWED_REGION"
        if layout_audit["status"] == "FAIL"
        else "LAYOUT_DRAFT"
    )
    initial_angle = float(task["fold_requirement"]["initial_angle_deg"])
    target_angle = float(task["fold_requirement"]["target_angle_deg"])
    return {
        "candidate_id": f"{topology_id}-LAYOUT-DRAFT-001",
        "candidate_state": layout_state,
        "topology": {
            "body_ids": ["G", "W", "L0", "L1"],
            "revolute_joint_count": 4,
            "revolute_joint_pairs": [["G", "L0"], ["L0", "W"], ["W", "L1"], ["L1", "G"]],
            "fixed_wing_body_id": "G",
            "moving_wing_body_id": "W",
        },
        "joints": [
            _joint("A", "G", "L0", list(A), "FIXED_WING", True),
            _joint("B", "L0", "W", list(B), "MOVING_WING", False),
            _joint("C", "W", "L1", list(C), "MOVING_WING", False),
            _joint("D", "L1", "G", list(D), "FIXED_WING", False),
        ],
        "links": list(links),
        "drives": [
            {
                "joint_id": "A",
                "initial_angle_deg": initial_angle,
                "final_angle_deg": target_angle,
                "schedule": {
                    "type": "NORMALIZED_TIME_POLYNOMIAL",
                    "parameters": {"order": 3, "status": "UNBOUND_DRAFT"},
                },
            }
        ],
        "motion": {
            "fold_angle_samples_deg": [initial_angle, target_angle],
            "assembly_branch_continuous": False,
            "moving_attachment_local": {},
        },
        "clearance": {
            "global_minimum": 0.0,
            "motion_parameter": 0.0,
            "fold_angle_deg": initial_angle,
            "object_pair": ["UNVERIFIED", "UNVERIFIED"],
            "closest_points": [list(A), list(B)],
            "method": "ADAPTIVE_SAMPLING",
        },
        "objectives": {
            "layout_only": True,
            "layout_constraint_audit": layout_audit,
            "installation_zone_midpoint": list(midpoint),
            "total_link_length": sum(float(link["arc_length"]) for link in links),
        },
        "verification": {
            "state": layout_state,
            "authority": "NONE",
            "closure": "NOT_PROVEN",
            "continuous_motion": "NOT_PROVEN",
            "continuous_collision_detection": "NOT_RUN",
            "drive_sizing": "NOT_RUN",
            "manufacturing_constraints": "NOT_RUN",
            "layout_constraint_audit": layout_audit,
        },
        "failure_reasons": list(layout_audit["reason_codes"]),
    }


def _audit_layout_draft(
    task: Mapping[str, Any], links: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Screen a fallback sketch against wing solids and keep-out solids.

    The fallback is intentionally finite evidence: it samples each editable
    centreline and never upgrades a draft to a kinematic or safety result.
    A link may pass through the initial common edge's open passage.  A wing
    body may also occupy its own host wing solid (``G`` in the fixed wing and
    ``W`` in the moving wing); that is the rigid-body installation semantics,
    not a self-collision.  Floating links still fail when a sample enters
    either wing solid or a keep-out polygon.
    """

    fixed = [
        (float(point[0]), float(point[1]))
        for point in task["fixed_wing"]["geometry"]["vertices"]
    ]
    moving_local = [
        (float(point[0]), float(point[1]))
        for point in task["moving_wing"]["geometry"]["vertices"]
    ]
    moving = _transform_points(moving_local, task["moving_wing"]["initial_pose_in_world"])
    obstacles = [
        (
            str(zone["zone_id"]),
            [(float(point[0]), float(point[1])) for point in zone["geometry"]["vertices"]],
        )
        for zone in task.get("keep_out_zones", [])
    ]
    violations: list[dict[str, Any]] = []
    for link in links:
        body_id = str(link.get("body_id", ""))
        host_wing = {"G": "FIXED_WING", "W": "MOVING_WING"}.get(body_id)
        control_points = link["centerline"]["control_points"]
        for sample_index in range(1, 32):
            parameter = sample_index / 32.0
            point = _quadratic_bezier_point(control_points, parameter)
            object_id = (
                "FIXED_WING"
                if _point_in_polygon_strict(point, fixed) and host_wing != "FIXED_WING"
                else "MOVING_WING"
                if _point_in_polygon_strict(point, moving) and host_wing != "MOVING_WING"
                else next(
                    (
                        zone_id
                        for zone_id, polygon in obstacles
                        if _point_in_polygon_strict(point, polygon)
                    ),
                    None,
                )
            )
            if object_id is not None:
                violations.append(
                    {
                        "link_id": str(link["link_id"]),
                        "object_id": object_id,
                        "reason_code": (
                            "LINK_PENETRATES_WING_SOLID"
                            if object_id in {"FIXED_WING", "MOVING_WING"}
                            else "LINK_ENTERS_KEEP_OUT_ZONE"
                        ),
                        "parameter": parameter,
                        "point": [point[0], point[1]],
                    }
                )
                break
    reason_codes = sorted(
        {
            "LINK_PENETRATES_WING_SOLID"
            if item["object_id"] in {"FIXED_WING", "MOVING_WING"}
            else "LAYOUT_LINK_ENTERS_KEEP_OUT_ZONE"
            for item in violations
        }
    )
    # Preserve the original draft diagnostic as a compatibility alias while
    # exposing the more precise collision classification to new clients.
    if "LINK_PENETRATES_WING_SOLID" in reason_codes:
        reason_codes.append("LAYOUT_LINK_PASSES_THROUGH_WING_ENTITY")
    return {
        "status": "FAIL" if violations else "PASS",
        "authority": "FINITE_CENTERLINE_SAMPLE",
        "continuous_proof": "NOT_PROVEN",
        "reason_codes": reason_codes or ["NO_FINITE_LAYOUT_VIOLATION_WITNESSED"],
        "violations": violations,
        "sample_count_per_link": 31,
        "note": (
            "This is a finite initial-layout screen. It is not a continuous collision proof."
        ),
    }


def _transform_points(points: Sequence[Point], pose: Mapping[str, Any]) -> list[Point]:
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose["rotation_deg"]) * pi / 180.0
    return [
        (tx + cos(angle) * x - sin(angle) * y, ty + sin(angle) * x + cos(angle) * y)
        for x, y in points
    ]


def _quadratic_bezier_point(
    control_points: Sequence[Sequence[float]], parameter: float
) -> Point:
    first, control, last = ((float(point[0]), float(point[1])) for point in control_points[:3])
    complement = 1.0 - parameter
    return (
        complement * complement * first[0]
        + 2.0 * complement * parameter * control[0]
        + parameter * parameter * last[0],
        complement * complement * first[1]
        + 2.0 * complement * parameter * control[1]
        + parameter * parameter * last[1],
    )


def _point_in_polygon_strict(point: Point, polygon: Sequence[Point]) -> bool:
    inside = False
    x, y = point
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _draft_link(
    link_id: str,
    body_id: str,
    first_id: str,
    second_id: str,
    first: Point,
    second: Point,
    radius: float,
) -> dict[str, Any]:
    dx, dy = second[0] - first[0], second[1] - first[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    # A shallow quadratic curve is an editable centerline, not a claim that
    # the curve has already passed the swept-envelope collision check.
    control = (
        (first[0] + second[0]) / 2.0 - dy * 0.08,
        (first[1] + second[1]) / 2.0 + dx * 0.08,
    )
    return {
        "link_id": link_id,
        "body_id": body_id,
        "joint_ids": [first_id, second_id],
        "centerline": {
            "type": "QUADRATIC_BEZIER",
            "control_points": [list(first), list(control), list(second)],
        },
        "arc_length": length,
        "effective_radius": radius,
    }


def _farthest_pair(points: Sequence[Point]) -> tuple[Point, Point]:
    if len(points) < 2:
        raise ValueError("installation zone needs at least two vertices")
    pairs = (
        (first, second) for index, first in enumerate(points) for second in points[index + 1 :]
    )
    return max(pairs, key=lambda pair: _distance(pair[0], pair[1]))


def _diagnose_fourbar_branch(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Expose fail-closed adaptive single-branch evidence for a legacy 4R.

    This diagnostic is deliberately separate from the envelope trace.  It
    guards against treating a nearest-circle reconstruction as an implicit
    proof that it stayed on one physical assembly branch between frames.
    """

    try:
        motion = raw["mechanism_summary"]["motion"]
        initial = {
            name: tuple(_numeric_point(point))
            for name, point in motion["initial_joints"].items()
        }
        a, b, c, d = (initial[name] for name in ("A", "B", "C", "D"))
        model = FourBarBranchModel(
            fixed_input_joint=a,
            fixed_output_joint=d,
            input_length=_distance(a, b),
            coupler_length=_distance(b, c),
            output_length=_distance(c, d),
            input_initial_angle_rad=atan2(b[1] - a[1], b[0] - a[0]),
            input_sweep_rad=float(motion["input_sweep_degrees"]) * pi / 180.0,
            initial_output_joint=c,
        )
        diagnostic = continue_fourbar_branch(
            model,
            chord_deviation_tolerance=1e-3,
            maximum_depth=12,
        )
        closure_evidence = prove_fourbar_closure_interval(model)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        payload = {
            "state": "INCONCLUSIVE_ADAPTIVE_DIAGNOSTIC",
            "verification_authority": "ADAPTIVE_DISCRETE_NUMERICAL_DIAGNOSTIC",
            "continuous_safety": "NOT_PROVEN",
            "branch_continuity": "UNRESOLVED",
            "reason_codes": ["ADAPTIVE_BRANCH_DIAGNOSTIC_UNAVAILABLE"],
        }
        return {
            "payload": payload,
            "diagnostic": _diagnostic(
                "ADAPTIVE_BRANCH_DIAGNOSTIC_UNAVAILABLE",
                "WARNING",
                "The 4R branch-tracking diagnostic could not reconstruct the legacy geometry.",
            ),
        }

    payload = diagnostic.payload()
    payload["continuous_closure"] = closure_evidence.payload()
    code = (
        "SINGLE_ASSEMBLY_BRANCH_CONTINUOUS_CLOSURE_EVIDENCE"
        if closure_evidence.state == "CONTINUOUS_CLOSURE_PROVEN"
        else "SINGLE_ASSEMBLY_BRANCH_ADAPTIVE_SAMPLES"
        if diagnostic.branch_continuity == "SAMPLED_SINGLE_BRANCH"
        else "SINGLE_ASSEMBLY_BRANCH_UNRESOLVED"
    )
    message = (
        "Analytic circle-closure bounds cover the full 4R input interval; collision and clearance safety remain separate checks."
        if closure_evidence.state == "CONTINUOUS_CLOSURE_PROVEN"
        else "Adaptive samples stayed on one 4R assembly branch; this remains a finite numerical diagnostic, not a continuous-motion proof."
        if diagnostic.branch_continuity == "SAMPLED_SINGLE_BRANCH"
        else "The adaptive 4R branch diagnostic found an unresolved closure, toggle, or refinement interval; continuous motion is not established."
    )
    return {"payload": payload, "diagnostic": _diagnostic(code, "WARNING", message)}


def _screen_candidate_motion_envelope(
    task: Mapping[str, Any], raw: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    """Rebuild the legacy 4R closure branch and screen every exported sample.

    The old generator exposes its initial joints, input sweep, curve points,
    and sample count, so these poses can be reconstructed deterministically.
    No interpolation is assumed between them.  Links may reside in their host
    wing regions; only wing *boundaries* are obstacles, except the one named
    full common edge that is the explicitly designated passage.
    """

    try:
        poses = _reconstruct_fourbar_motion_poses(task, raw, candidate)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return {
            "clearance": candidate["clearance"],
            "diagnostics": [
                _diagnostic("FULL_MOTION_ENVELOPE_RECONSTRUCTION_UNAVAILABLE", "WARNING")
            ],
            "acceptable": False,
            "fold_angles": [],
            "samples": [],
            "wing_separation": _wing_separation_unavailable(),
            "clearance_curve": {
                "state": "UNAVAILABLE",
                "continuous_proof": "NOT_PROVEN",
                "samples": [],
                "reason_codes": ["MOTION_ENVELOPE_RECONSTRUCTION_UNAVAILABLE"],
            },
        }
    result = screen_discrete_motion_envelopes(
        poses, required_clearance=float(task["minimum_safe_clearance"])
    )
    interval_result = screen_conservative_motion_intervals(
        poses, required_clearance=float(task["minimum_safe_clearance"])
    )
    interval_payload = _conservative_interval_payload(interval_result)
    rigid_interval_result = screen_rigid_motion_intervals(
        poses, required_clearance=float(task["minimum_safe_clearance"])
    )
    rigid_interval_payload = _rigid_interval_payload(rigid_interval_result)
    adaptive_rigid_result = screen_adaptive_rigid_motion_intervals(
        poses,
        required_clearance=float(task["minimum_safe_clearance"]),
        max_depth=5,
    )
    adaptive_rigid_payload = _rigid_interval_payload(adaptive_rigid_result)
    adaptive_rigid_payload["authority"] = "ADAPTIVE_RIGID_ROTATION_ARC_AABB_BOUND"
    lipschitz_result = screen_rigid_lipschitz_intervals(
        poses, required_clearance=float(task["minimum_safe_clearance"])
    )
    lipschitz_payload = _lipschitz_interval_payload(lipschitz_result)
    kinematic_result, kinematic_payload = _screen_fourbar_kinematic_intervals(
        task, raw, candidate, poses
    )
    if result.status is MotionEnvelopeStatus.INVALID or result.global_witness is None:
        return {
            "clearance": candidate["clearance"],
            "diagnostics": [_diagnostic("FULL_MOTION_ENVELOPE_SCREEN_UNAVAILABLE", "WARNING")],
            "acceptable": False,
            "fold_angles": [],
            "samples": [],
            "wing_separation": _wing_separation_unavailable(),
            "clearance_curve": {
                "state": "UNAVAILABLE",
                "continuous_proof": "NOT_PROVEN",
                "samples": [],
                "reason_codes": ["MOTION_ENVELOPE_SCREEN_UNAVAILABLE"],
            },
            "interval_sweep_screen": interval_payload,
            "rigid_interval_sweep_screen": rigid_interval_payload,
            "adaptive_rigid_interval_sweep_screen": adaptive_rigid_payload,
            "lipschitz_interval_sweep_screen": lipschitz_payload,
            "kinematic_lipschitz_screen": kinematic_payload,
        }
    wing_screen = _screen_sampled_wing_separation(task, raw, poses)
    if wing_screen["status"] == "UNSAFE":
        return {
            "clearance": candidate["clearance"],
            "diagnostics": [
                _diagnostic("FULL_MOTION_LINK_ENVELOPE_CLEARANCE_WITNESSED", "WARNING"),
                wing_screen["diagnostic"],
            ],
            "acceptable": False,
            "fold_angles": [],
            "samples": [],
            "wing_separation": wing_screen["payload"],
            "clearance_curve": discrete_clearance_curve(poses, result),
            "interval_sweep_screen": interval_payload,
            "rigid_interval_sweep_screen": rigid_interval_payload,
            "adaptive_rigid_interval_sweep_screen": adaptive_rigid_payload,
            "lipschitz_interval_sweep_screen": lipschitz_payload,
            "kinematic_lipschitz_screen": kinematic_payload,
        }
    if wing_screen["status"] != "SAMPLED_CLEAR":
        return {
            "clearance": candidate["clearance"],
            "diagnostics": [
                _diagnostic("FULL_MOTION_LINK_ENVELOPE_CLEARANCE_WITNESSED", "WARNING"),
                wing_screen["diagnostic"],
            ],
            "acceptable": False,
            "fold_angles": [],
            "samples": [],
            "wing_separation": wing_screen["payload"],
            "clearance_curve": discrete_clearance_curve(poses, result),
            "interval_sweep_screen": interval_payload,
            "rigid_interval_sweep_screen": rigid_interval_payload,
            "adaptive_rigid_interval_sweep_screen": adaptive_rigid_payload,
            "lipschitz_interval_sweep_screen": lipschitz_payload,
        }
    witness = result.global_witness
    kinematic_witness = kinematic_result.global_witness
    clearance = {
        "global_minimum": (
            kinematic_witness.lower_bound_gap
            if kinematic_witness is not None
            and kinematic_result.status
            is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
            else witness.minimum_gap
        ),
        "motion_parameter": (
            kinematic_witness.start_motion_parameter
            if kinematic_witness is not None
            and kinematic_result.status
            is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
            else witness.motion_parameter
        ),
        "fold_angle_deg": witness.fold_angle_deg,
        "object_pair": [
            kinematic_witness.first_object_id,
            kinematic_witness.second_object_id,
        ]
        if kinematic_witness is not None
        and kinematic_result.status
        is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
        else [witness.first_object_id, witness.second_object_id],
        "closest_points": [
            list(kinematic_witness.first_closest_point),
            list(kinematic_witness.second_closest_point),
        ]
        if kinematic_witness is not None
        and kinematic_result.status
        is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
        else [list(witness.first_closest_point), list(witness.second_closest_point)],
        "method": (
            "CONSERVATIVE_CCD"
            if kinematic_result.status
            is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
            else "DISCRETE_SAMPLING"
        ),
    }
    adequate = (
        result.status is MotionEnvelopeStatus.CLEAR_AT_DISCRETE_POSES
        and interval_result.status
        is ConservativeIntervalStatus.CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP
        and kinematic_result.status
        is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
    )
    code = (
        "FULL_MOTION_LINK_ENVELOPE_CLEARANCE_WITNESSED"
        if adequate
        else "FULL_MOTION_LINK_ENVELOPE_CLEARANCE_VIOLATION"
    )
    interval_code = (
        "CONSERVATIVE_INTERVAL_BOUND_CLEAR_UNDER_MODEL"
        if interval_result.status
        is ConservativeIntervalStatus.CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP
        else "CONSERVATIVE_INTERVAL_BOUND_NOT_CLEAR"
    )
    rigid_interval_code = (
        "RIGID_ROTATION_INTERVAL_BOUND_CLEAR_UNDER_MODEL"
        if rigid_interval_result.status is RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP
        else "RIGID_ROTATION_INTERVAL_BOUND_NOT_CLEAR"
    )
    adaptive_rigid_code = (
        "ADAPTIVE_RIGID_INTERVAL_BOUND_CLEAR_UNDER_MODEL"
        if adaptive_rigid_result.status is RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP
        else "ADAPTIVE_RIGID_INTERVAL_BOUND_NOT_CLEAR"
    )
    lipschitz_code = (
        "RIGID_LIPSCHITZ_INTERVAL_BOUND_CLEAR_UNDER_MODEL"
        if lipschitz_result.status is LipschitzIntervalStatus.CLEAR_UNDER_RIGID_LIPSCHITZ_BOUND
        else "RIGID_LIPSCHITZ_INTERVAL_BOUND_NOT_CLEAR"
    )
    return {
        "clearance": {
            **clearance,
            # This is an observed d_min(theta) curve at the supplied poses.
            # It is intentionally kept under the same non-authoritative
            # discrete method label as the global witness.
            "curve": discrete_clearance_curve(poses, result),
        },
        "diagnostics": [
            _diagnostic(code, "WARNING"),
            _diagnostic(interval_code, "WARNING"),
            _diagnostic(rigid_interval_code, "WARNING"),
            _diagnostic(adaptive_rigid_code, "WARNING"),
            _diagnostic(lipschitz_code, "WARNING"),
            _diagnostic(
                "KINEMATIC_LIPSCHITZ_BOUND_CLEAR_UNDER_MODEL"
                if kinematic_result.status
                is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND
                else "KINEMATIC_LIPSCHITZ_BOUND_NOT_CLEAR",
                "WARNING",
                kinematic_payload.get("reason", "Kinematic interval screen unavailable."),
            ),
            wing_screen["diagnostic"],
        ],
        "acceptable": adequate,
        "fold_angles": [pose.fold_angle_deg for pose in poses],
        "samples": _motion_samples(poses, result),
        "wing_separation": wing_screen["payload"],
        "clearance_curve": discrete_clearance_curve(poses, result),
        "interval_sweep_screen": interval_payload,
        "rigid_interval_sweep_screen": rigid_interval_payload,
        "adaptive_rigid_interval_sweep_screen": adaptive_rigid_payload,
        "lipschitz_interval_sweep_screen": lipschitz_payload,
        "kinematic_lipschitz_screen": kinematic_payload,
    }


def _conservative_interval_payload(result: Any) -> dict[str, Any]:
    witness = result.global_witness
    return {
        "status": result.status.value,
        "authority": "CONSERVATIVE_PIECEWISE_LINEAR_AABB_BOUND",
        "interpolation_model": result.interpolation_model,
        "reason": result.reason,
        "minimum_lower_bound_gap": witness.lower_bound_gap if witness else None,
        "dangerous_interval": (
            {
                "interval_index": witness.interval_index,
                "start_motion_parameter": witness.start_motion_parameter,
                "end_motion_parameter": witness.end_motion_parameter,
                "object_pair": [witness.first_object_id, witness.second_object_id],
            }
            if witness
            else None
        ),
        "is_clear_under_model": result.status
        is ConservativeIntervalStatus.CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP,
    }


def _rigid_interval_payload(result: Any) -> dict[str, Any]:
    witness = result.global_witness
    return {
        "status": result.status.value,
        "authority": "CONSERVATIVE_RIGID_ROTATION_ARC_AABB_BOUND",
        "interpolation_model": result.interpolation_model,
        "reason": result.reason,
        "reason_codes": list(result.reason_codes),
        "minimum_lower_bound_gap": witness.lower_bound_gap if witness else None,
        "dangerous_interval": (
            {
                "interval_index": witness.interval_index,
                "start_motion_parameter": witness.start_motion_parameter,
                "end_motion_parameter": witness.end_motion_parameter,
                "object_pair": [witness.first_object_id, witness.second_object_id],
            }
            if witness
            else None
        ),
        "is_clear_under_model": result.status
        is RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP,
        "continuous_proof": "NOT_PROVEN",
    }


def _lipschitz_interval_payload(result: Any) -> dict[str, Any]:
    witness = result.global_witness
    return {
        "status": result.status.value,
        "authority": "RIGID_TRANSFORM_HAUSDORFF_LIPSCHITZ_BOUND",
        "interpolation_model": result.interpolation_model,
        "reason": result.reason,
        "reason_codes": list(result.reason_codes),
        "minimum_lower_bound_gap": witness.lower_bound_gap if witness else None,
        "dangerous_interval": (
            {
                "interval_index": witness.interval_index,
                "start_motion_parameter": witness.start_motion_parameter,
                "end_motion_parameter": witness.end_motion_parameter,
                "object_pair": [witness.first_object_id, witness.second_object_id],
            }
            if witness
            else None
        ),
        "is_clear_under_model": result.status
        is LipschitzIntervalStatus.CLEAR_UNDER_RIGID_LIPSCHITZ_BOUND,
        "continuous_proof": (
            "PROVED_UNDER_DECLARED_RIGID_INTERPOLATION_MODEL"
            if result.status is LipschitzIntervalStatus.CLEAR_UNDER_RIGID_LIPSCHITZ_BOUND
            else "NOT_PROVEN"
        ),
    }


def _screen_fourbar_kinematic_intervals(
    task: Mapping[str, Any],
    raw: Mapping[str, Any],
    candidate: Mapping[str, Any],
    poses: Sequence[MotionEnvelopePose],
) -> tuple[Any, dict[str, Any]]:
    """Run the conservative screen using analytic 4R branch speed bounds."""

    model_name = "FOURBAR_ANALYTIC_BRANCH_HAUSDORFF_RATE_BOUND"
    try:
        motion = raw["mechanism_summary"]["motion"]
        initial = {
            name: tuple(_numeric_point(point))
            for name, point in motion["initial_joints"].items()
        }
        a, b, c, d = (initial[name] for name in ("A", "B", "C", "D"))
        branch_model = FourBarBranchModel(
            fixed_input_joint=a,
            fixed_output_joint=d,
            input_length=_distance(a, b),
            coupler_length=_distance(b, c),
            output_length=_distance(c, d),
            input_initial_angle_rad=atan2(b[1] - a[1], b[0] - a[0]),
            input_sweep_rad=float(motion["input_sweep_degrees"]) * pi / 180.0,
            initial_output_joint=c,
        )
        closure = prove_fourbar_closure_interval(branch_model)
        if closure.state != "CONTINUOUS_CLOSURE_PROVEN" or closure.minimum_branch_sine <= 1e-5:
            result = _kinematic_invalid_result(
                float(task["minimum_safe_clearance"]),
                model_name,
                "FOURBAR_CONTINUOUS_CLOSURE_OR_BRANCH_MARGIN_NOT_PROVEN",
            )
            payload = _kinematic_interval_payload(result)
            payload["closure_evidence"] = closure.payload()
            return result, payload
        rates = _fourbar_object_displacement_rates(
            raw, candidate, task, closure.minimum_branch_sine
        )
        result = screen_kinematic_lipschitz_intervals(
            poses,
            required_clearance=float(task["minimum_safe_clearance"]),
            object_displacement_rates=rates,
        )
        payload = _kinematic_interval_payload(result)
        payload["closure_evidence"] = closure.payload()
        payload["object_displacement_rates"] = rates
        return result, payload
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        result = _kinematic_invalid_result(
            float(task.get("minimum_safe_clearance", 0.0)),
            model_name,
            "FOURBAR_KINEMATIC_RATE_BOUND_UNAVAILABLE",
        )
        return result, _kinematic_interval_payload(result)


def _kinematic_invalid_result(
    clearance: float, model: str, reason: str
) -> KinematicIntervalResult:
    return KinematicIntervalResult(
        KinematicIntervalStatus.INVALID,
        clearance,
        None,
        (),
        model,
        reason,
        "NOT_PROVEN",
    )


def _kinematic_interval_payload(result: Any) -> dict[str, Any]:
    witness = result.global_witness
    return {
        "status": result.status.value,
        "authority": "CONSERVATIVE_CCD_KINEMATIC_LIPSCHITZ_BOUND",
        "interpolation_model": result.interpolation_model,
        "reason": result.reason,
        "proof_status": result.proof_status,
        "minimum_lower_bound_gap": witness.lower_bound_gap if witness else None,
        "dangerous_interval": (
            {
                "interval_index": witness.interval_index,
                "start_motion_parameter": witness.start_motion_parameter,
                "end_motion_parameter": witness.end_motion_parameter,
                "object_pair": [witness.first_object_id, witness.second_object_id],
                "closest_points": [
                    list(witness.first_closest_point),
                    list(witness.second_closest_point),
                ],
            }
            if witness
            else None
        ),
        "is_clear_under_model": result.status
        is KinematicIntervalStatus.CLEAR_UNDER_KINEMATIC_LIPSCHITZ_BOUND,
        "continuous_proof": result.proof_status,
    }


def _fourbar_object_displacement_rates(
    raw: Mapping[str, Any],
    candidate: Mapping[str, Any],
    task: Mapping[str, Any],
    minimum_branch_sine: float,
) -> dict[str, float]:
    """Conservative per-parameter Hausdorff rates for the exported 4R solids."""

    motion = raw["mechanism_summary"]["motion"]
    joints = {
        name: tuple(_numeric_point(point)) for name, point in motion["initial_joints"].items()
    }
    a, b, c, d = (joints[name] for name in ("A", "B", "C", "D"))
    input_length = _distance(a, b)
    coupler_length = _distance(b, c)
    output_length = _distance(c, d)
    sweep_rate = abs(float(motion["input_sweep_degrees"]) * pi / 180.0)
    b_rate = input_length * sweep_rate
    c_rate = input_length * sweep_rate / max(minimum_branch_sine, 1e-12)
    output_angle_rate = c_rate / max(output_length, 1e-12)
    coupler_angle_rate = (b_rate + c_rate) / max(coupler_length, 1e-12)

    records = {str(link["link_id"]): link for link in candidate["links"]}
    input_curve = records["input-link"]["centerline"]["control_points"]
    coupler_curve = records["coupler-link"]["centerline"]["control_points"]
    output_curve = records["output-link"]["centerline"]["control_points"]
    input_radius = max(
        (_distance(a, tuple(_numeric_point(point))) for point in input_curve),
        default=input_length,
    )
    coupler_radius = max(
        (_distance(b, tuple(_numeric_point(point))) for point in coupler_curve),
        default=coupler_length,
    )
    output_radius = max(
        (_distance(d, tuple(_numeric_point(point))) for point in output_curve),
        default=output_length,
    )
    rates = {
        "input-link": input_radius * sweep_rate,
        "coupler-link": b_rate + coupler_radius * coupler_angle_rate,
        "output-link": output_radius * output_angle_rate,
    }
    moving_local = task["moving_wing"]["geometry"]["vertices"]
    local_b, _ = (
        tuple(_numeric_point(motion["moving_attachment_local"][name])) for name in ("B", "C")
    )
    moving_radius = max(
        (_distance(local_b, tuple(_numeric_point(point))) for point in moving_local),
        default=0.0,
    )
    for index in range(len(moving_local)):
        rates[f"moving-boundary:{index}"] = b_rate + moving_radius * coupler_angle_rate
    for index in range(len(task["fixed_wing"]["geometry"]["vertices"])):
        rates[f"fixed-boundary:{index}"] = 0.0
    for zone in task.get("keep_out_zones", ()):
        rates[f"keep-out:{zone['zone_id']}"] = 0.0
    return rates


def _screen_sampled_wing_separation(
    task: Mapping[str, Any], raw: Mapping[str, Any], poses: tuple[MotionEnvelopePose, ...]
) -> dict[str, Any]:
    """Reject a finite pose that violates the wing-to-wing separation contract.

    This is intentionally separate from link collision screening: permission for
    a curved link to pass the declared initial common edge never permits the two
    wing regions to meet after the initial pose.
    """

    try:
        fixed = [tuple(point) for point in task["fixed_wing"]["geometry"]["vertices"]]
        moving_local = [tuple(point) for point in task["moving_wing"]["geometry"]["vertices"]]
        moving_initial = [tuple(point) for point in _moving_world_vertices(task)]
        fixed_edge_index, _ = _one_full_common_edge(fixed, moving_initial)
        initial_common_edge = _polygon_edges(fixed)[fixed_edge_index]
        motion = raw["mechanism_summary"]["motion"]
        local_b, local_c = (
            tuple(_numeric_point(motion["moving_attachment_local"][name]))
            for name in ("B", "C")
        )
        samples = tuple(
            WingMotionSample(
                pose.motion_parameter,
                _world_wing_from_attachments(
                    moving_local,
                    local_b,
                    local_c,
                    tuple(pose.links[0].centerline[-1]),
                    tuple(pose.links[1].centerline[-1]),
                ),
            )
            for pose in poses
        )
        result = check_sampled_wing_separation(
            fixed,
            samples,
            required_clearance=float(task["minimum_safe_clearance"]),
            initial_common_edge=initial_common_edge,
        )
        interval_result = screen_wing_motion_intervals(
            fixed,
            samples,
            required_clearance=float(task["minimum_safe_clearance"]),
            initial_common_edge=initial_common_edge,
            allow_initial_contact_interval=True,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return {
            "status": "UNAVAILABLE",
            "payload": _wing_separation_unavailable(),
            "diagnostic": _diagnostic("WING_SEPARATION_SCREEN_UNAVAILABLE", "WARNING"),
        }

    payload = {
        "sampling_status": result.status.value,
        "sample_count": len(samples),
        "minimum_positive_clearance": result.minimum_positive_clearance,
        "reason": result.reason,
        "continuous_proof": "NOT_RUN",
        "interval_screen": {
            "status": interval_result.status.value,
            "interpolation_model": interval_result.interpolation_model,
            "reason": interval_result.reason,
            "continuous_proof": interval_result.continuous_proof,
            "minimum_lower_bound_clearance": (
                interval_result.global_witness.lower_bound_clearance
                if interval_result.global_witness is not None
                else None
            ),
            "dangerous_interval": (
                {
                    "interval_index": interval_result.global_witness.interval_index,
                    "start_time": interval_result.global_witness.start_time,
                    "end_time": interval_result.global_witness.end_time,
                }
                if interval_result.global_witness is not None
                else None
            ),
        },
    }
    if result.status is WingSeparationStatus.UNSAFE:
        failed = next(
            (check for check in result.checks if check.status is WingSeparationStatus.UNSAFE),
            None,
        )
        angle = _fold_angle_at_motion_parameter(task, failed.time) if failed else None
        clearance = failed.minimum_clearance if failed else None
        message = "A sampled wing pose violates the required positive-time separation"
        if angle is not None:
            message += f" at fold angle {angle:.6g} deg"
        if clearance is not None:
            message += f" (clearance {clearance:.6g})"
        if failed is not None:
            message += f": {failed.reason}."
        return {
            "status": "UNSAFE",
            "payload": payload,
            "diagnostic": _diagnostic("WING_SEPARATION_SAMPLE_VIOLATION", "WARNING", message),
        }
    if result.status is WingSeparationStatus.UNKNOWN and (
        result.reason != "DISCRETE_SAMPLES_DO_NOT_CERTIFY_CONTINUOUS_SEPARATION"
    ):
        return {
            "status": "UNAVAILABLE",
            "payload": payload,
            "diagnostic": _diagnostic(
                "WING_SEPARATION_SCREEN_UNAVAILABLE", "WARNING", result.reason
            ),
        }
    if interval_result.status in {
        WingIntervalStatus.BOUND_NOT_SEPARATED,
        WingIntervalStatus.UNSAFE_SAMPLE,
    }:
        return {
            "status": "INTERVAL_BOUND_NOT_CLEAR",
            "payload": payload,
            "diagnostic": _diagnostic(
                "WING_SEPARATION_INTERVAL_BOUND_NOT_CLEAR",
                "WARNING",
                interval_result.reason,
            ),
        }
    return {
        "status": "SAMPLED_CLEAR",
        "payload": {
            **payload,
            "continuous_proof": (
                "PROVEN_UNDER_DECLARED_RIGID_INTERPOLATION_MODEL"
                if interval_result.status is WingIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_BOUND
                else "NOT_RUN"
            ),
        },
        "diagnostic": _diagnostic(
            "WING_SEPARATION_DISCRETE_SAMPLES_CLEAR",
            "WARNING",
            "All supplied wing poses satisfy the separation rule; interval bounds are advisory and do not prove exact polygon separation.",
        ),
    }


def _wing_separation_unavailable() -> dict[str, Any]:
    return {
        "sampling_status": "UNKNOWN",
        "sample_count": 0,
        "minimum_positive_clearance": None,
        "reason": "SCREEN_UNAVAILABLE",
        "continuous_proof": "NOT_RUN",
    }


def _fold_angle_at_motion_parameter(task: Mapping[str, Any], parameter: float) -> float:
    fold = task["fold_requirement"]
    initial = float(fold["initial_angle_deg"])
    return initial + (float(fold["target_angle_deg"]) - initial) * parameter


def _motion_samples(poses: tuple[MotionEnvelopePose, ...], result: Any) -> list[dict[str, Any]]:
    """Expose supplied poses only; no between-frame interpolation is implied."""

    by_pose = {witness.pose_index: witness for witness in result.pose_witnesses}
    samples: list[dict[str, Any]] = []
    for pose_index, pose in enumerate(poses):
        joints = {
            "A": list(pose.links[0].centerline[0]),
            "B": list(pose.links[0].centerline[-1]),
            "C": list(pose.links[2].centerline[-1]),
            "D": list(pose.links[2].centerline[0]),
        }
        witness = by_pose.get(pose_index)
        samples.append(
            {
                "motion_parameter": pose.motion_parameter,
                "fold_angle_deg": pose.fold_angle_deg,
                "joints": joints,
                "minimum_gap": (
                    witness.minimum_gap
                    if witness is not None
                    else float(result.required_clearance)
                ),
                **(
                    {
                        "closest_object_pair": [
                            witness.first_object_id,
                            witness.second_object_id,
                        ]
                    }
                    if witness is not None
                    else {}
                ),
            }
        )
    return samples


def _reconstruct_fourbar_motion_poses(
    task: Mapping[str, Any], raw: Mapping[str, Any], candidate: Mapping[str, Any]
) -> tuple[MotionEnvelopePose, ...]:
    """Return the finite legacy closure samples as independently checkable solids."""

    summary = raw["mechanism_summary"]
    motion = summary["motion"]
    initial = {name: _numeric_point(point) for name, point in motion["initial_joints"].items()}
    a, b, c, d = (initial[name] for name in ("A", "B", "C", "D"))
    input_length = _distance(a, b)
    coupler_length = _distance(b, c)
    output_length = _distance(c, d)
    if min(input_length, coupler_length, output_length) <= 1e-12:
        raise ValueError("degenerate legacy fourbar")
    input_heading = atan2(b[1] - a[1], b[0] - a[0])
    sweep = float(motion["input_sweep_degrees"])
    sample_count = int(raw["metrics"]["motion_samples"])
    if sample_count < 1:
        raise ValueError("legacy motion sample count invalid")
    link_records = {str(link["link_id"]): link for link in candidate["links"]}
    input_curve = link_records["input-link"]["centerline"]["control_points"]
    coupler_curve = link_records["coupler-link"]["centerline"]["control_points"]
    output_curve = link_records["output-link"]["centerline"]["control_points"]
    fixed_initial = [tuple(point) for point in task["fixed_wing"]["geometry"]["vertices"]]
    moving_local = [tuple(point) for point in task["moving_wing"]["geometry"]["vertices"]]
    moving_initial = [tuple(point) for point in _moving_world_vertices(task)]
    fixed_passage, moving_passage = _one_full_common_edge(fixed_initial, moving_initial)
    fixed_obstacles = _wing_boundary_obstacles("fixed-boundary", fixed_initial, fixed_passage)
    keep_outs = tuple(
        PolygonObstacle(f"keep-out:{zone['zone_id']}", zone["geometry"]["vertices"])
        for zone in task["keep_out_zones"]
        if zone["geometry"]["type"] == "POLYGON"
    )
    local_b, local_c = (
        tuple(_numeric_point(motion["moving_attachment_local"][name])) for name in ("B", "C")
    )
    initial_fold = float(task["fold_requirement"]["initial_angle_deg"])
    target_fold = float(task["fold_requirement"]["target_angle_deg"])
    previous_c = c
    poses: list[MotionEnvelopePose] = []
    for sample in range(sample_count + 1):
        parameter = sample / sample_count
        angle = input_heading + sweep * parameter * pi / 180.0
        current_b = (a[0] + input_length * cos(angle), a[1] + input_length * sin(angle))
        current_c = _circle_intersection_near(
            current_b, coupler_length, d, output_length, previous_c
        )
        if current_c is None:
            raise ValueError("legacy closure branch unavailable")
        previous_c = current_c
        moving_world = _world_wing_from_attachments(
            moving_local, local_b, local_c, current_b, current_c
        )
        moving_obstacles = _wing_boundary_obstacles(
            "moving-boundary", moving_world, moving_passage
        )
        links = (
            PolylineEnvelope(
                "input-link",
                _rigidly_map_curve(input_curve, a, b, a, current_b),
                float(link_records["input-link"]["effective_radius"]),
            ),
            PolylineEnvelope(
                "coupler-link",
                _rigidly_map_curve(coupler_curve, b, c, current_b, current_c),
                float(link_records["coupler-link"]["effective_radius"]),
            ),
            PolylineEnvelope(
                "output-link",
                _rigidly_map_curve(output_curve, d, c, d, current_c),
                float(link_records["output-link"]["effective_radius"]),
            ),
        )
        poses.append(
            MotionEnvelopePose(
                parameter,
                initial_fold + (target_fold - initial_fold) * parameter,
                links,
                (*fixed_obstacles, *moving_obstacles, *keep_outs),
                (
                    SharedLinkJoint("input-link", "coupler-link", current_b),
                    SharedLinkJoint("coupler-link", "output-link", current_c),
                ),
            )
        )
    return tuple(poses)


def _moving_world_vertices(task: Mapping[str, Any]) -> list[list[float]]:
    """Apply the general task's initial rigid transform to moving vertices."""

    from math import cos, pi, sin

    pose = task["moving_wing"]["initial_pose_in_world"]
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose["rotation_deg"]) * pi / 180.0
    return [
        [
            tx + cos(angle) * float(x) - sin(angle) * float(y),
            ty + sin(angle) * float(x) + cos(angle) * float(y),
        ]
        for x, y in task["moving_wing"]["geometry"]["vertices"]
    ]


def _one_full_common_edge(
    first: list[tuple[float, float]], second: list[tuple[float, float]]
) -> tuple[int, int]:
    matches = [
        (first_index, second_index)
        for first_index, first_edge in enumerate(_polygon_edges(first))
        for second_index, second_edge in enumerate(_polygon_edges(second))
        if _same_edge(first_edge, second_edge)
    ]
    if len(matches) != 1:
        raise ValueError("initial common edge unavailable")
    return matches[0]


def _wing_boundary_obstacles(
    identifier_prefix: str, vertices: list[tuple[float, float]], passage_index: int
) -> tuple[PolylineEnvelope, ...]:
    """Make every wing boundary except the exact named common-edge passage solid."""

    return tuple(
        PolylineEnvelope(f"{identifier_prefix}:{index}", (start, end), 0.0)
        for index, (start, end) in enumerate(_polygon_edges(vertices))
        if index != passage_index
    )


def _polygon_edges(
    vertices: list[tuple[float, float]],
) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    return tuple(
        (vertices[index], vertices[(index + 1) % len(vertices)])
        for index in range(len(vertices))
    )


def _same_edge(
    first: tuple[tuple[float, float], tuple[float, float]],
    second: tuple[tuple[float, float], tuple[float, float]],
) -> bool:
    return (_same_point(first[0], second[0]) and _same_point(first[1], second[1])) or (
        _same_point(first[0], second[1]) and _same_point(first[1], second[0])
    )


def _same_point(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return _distance(first, second) <= 1e-9


def _circle_intersection_near(
    first: tuple[float, float],
    first_radius: float,
    second: tuple[float, float],
    second_radius: float,
    previous: tuple[float, float],
) -> tuple[float, float] | None:
    dx, dy = second[0] - first[0], second[1] - first[1]
    separation = hypot(dx, dy)
    if (
        separation <= 1e-12
        or separation > first_radius + second_radius
        or separation < abs(first_radius - second_radius)
    ):
        return None
    along = (first_radius**2 - second_radius**2 + separation**2) / (2.0 * separation)
    height_squared = first_radius**2 - along**2
    if height_squared < -1e-12:
        return None
    height = max(0.0, height_squared) ** 0.5
    midpoint = (first[0] + along * dx / separation, first[1] + along * dy / separation)
    choices = (
        (midpoint[0] - height * dy / separation, midpoint[1] + height * dx / separation),
        (midpoint[0] + height * dy / separation, midpoint[1] - height * dx / separation),
    )
    return min(choices, key=lambda point: _distance(point, previous))


def _world_wing_from_attachments(
    local_vertices: list[tuple[float, float]],
    local_b: tuple[float, float],
    local_c: tuple[float, float],
    current_b: tuple[float, float],
    current_c: tuple[float, float],
) -> list[tuple[float, float]]:
    local_heading = atan2(local_c[1] - local_b[1], local_c[0] - local_b[0])
    current_heading = atan2(current_c[1] - current_b[1], current_c[0] - current_b[0])
    rotation = current_heading - local_heading
    return [
        (
            current_b[0]
            + cos(rotation) * (point[0] - local_b[0])
            - sin(rotation) * (point[1] - local_b[1]),
            current_b[1]
            + sin(rotation) * (point[0] - local_b[0])
            + cos(rotation) * (point[1] - local_b[1]),
        )
        for point in local_vertices
    ]


def _rigidly_map_curve(
    curve: list[list[float]],
    source_start: tuple[float, float],
    source_end: tuple[float, float],
    target_start: tuple[float, float],
    target_end: tuple[float, float],
) -> list[list[float]]:
    """Map an exported curve rigidly using its corresponding endpoint chord."""

    source_heading = atan2(source_end[1] - source_start[1], source_end[0] - source_start[0])
    target_heading = atan2(target_end[1] - target_start[1], target_end[0] - target_start[0])
    rotation = target_heading - source_heading
    return [
        [
            target_start[0]
            + cos(rotation) * (float(point[0]) - source_start[0])
            - sin(rotation) * (float(point[1]) - source_start[1]),
            target_start[1]
            + sin(rotation) * (float(point[0]) - source_start[0])
            + cos(rotation) * (float(point[1]) - source_start[1]),
        ]
        for point in curve
    ]


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


def _joint(
    joint_id: str,
    body_i: str,
    body_j: str,
    point: list[str],
    kind: str,
    actuated: bool,
) -> dict[str, Any]:
    return {
        "joint_id": joint_id,
        "body_i": body_i,
        "body_j": body_j,
        "initial_position": _numeric_point(point),
        "installation_kind": kind,
        "actuated": actuated,
    }


def _link(
    link_id: str, body_id: str, joint_ids: list[str], source: Mapping[str, Any], radius: float
) -> dict[str, Any]:
    curve = source["geometry"]["centerline_initial"]
    return {
        "link_id": link_id,
        "body_id": body_id,
        "joint_ids": joint_ids,
        "centerline": {
            "type": source["geometry"]["type"],
            "control_points": [[float(point[0]), float(point[1])] for point in curve],
        },
        "arc_length": float(source["length"]),
        "effective_radius": radius,
    }


def _numeric_point(point: list[str]) -> list[float]:
    return [float(point[0]), float(point[1])]


def _highr_diagnostic_candidates(
    task: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    maximum_candidates: int,
) -> list[dict[str, Any]]:
    """Expose high-R diagnostic drafts through the common candidate contract.

    These records are intentionally *not* synthesis certificates.  The adapter
    gives the workbench enough structure to compare and animate finite 5R--10R
    seeds while keeping every proof field unresolved and feasibility false.
    """

    if maximum_candidates <= 0:
        return []
    candidates: list[dict[str, Any]] = []
    for record in records:
        if record.get("state") != "EXPLORATORY_CLOSURE_RESIDUAL":
            continue
        closure = record.get("closure")
        if not isinstance(closure, Mapping):
            continue
        topology_seed = closure.get("seed")
        if not isinstance(topology_seed, Mapping):
            topology_seed = record.get("seed")
        if not isinstance(topology_seed, Mapping):
            continue
        draft = closure.get("installation_constrained_search")
        draft = draft.get("best_draft") if isinstance(draft, Mapping) else None
        if not isinstance(draft, Mapping):
            draft = closure.get("closest_exploratory_candidate")
        if not isinstance(draft, Mapping) and (
            closure.get("translation_semantics")
            == "SOLVED_FROM_CLOSED_CHAIN_EQUATIONS"
        ):
            draft = _mechanism_generated_diagnostic_draft(closure, topology_seed)
        if not isinstance(draft, Mapping):
            continue
        seed = draft.get("initial_joints")
        if not isinstance(seed, Sequence) or isinstance(seed, str | bytes):
            continue
        body_ids = [str(value) for value in topology_seed.get("body_ids", ())]
        pairs = topology_seed.get("joint_pairs", ())
        if not body_ids or not isinstance(pairs, Sequence):
            continue
        joint_records = [joint for joint in seed if isinstance(joint, Mapping)]
        if len(joint_records) != len(pairs):
            continue
        drive_plan = draft.get("drive_plan")
        active_ids: list[str] = []
        if isinstance(drive_plan, Mapping):
            active_ids = [str(value) for value in drive_plan.get("active_joint_ids", ())]
        if not active_ids:
            active_ids = [str(value) for value in draft.get("actuated_joint_ids", ())]
        active_set = set(active_ids)
        role_assignment = closure.get("joint_role_assignment", {})
        joint_alias = (
            {str(joint_id): str(role) for role, joint_id in role_assignment.items()}
            if isinstance(role_assignment, Mapping)
            else {}
        )
        joints: list[dict[str, Any]] = []
        for joint in joint_records:
            kind = str(joint.get("installation_kind", "FLOATING"))
            # COMMON_EDGE is a geometric designation, while the public schema
            # only permits installation ownership categories.
            if kind == "COMMON_EDGE":
                kind = "FLOATING"
            if kind not in {"FIXED_WING", "MOVING_WING", "FLOATING"}:
                kind = "FLOATING"
            joints.append(
                {
                    "joint_id": joint_alias.get(
                        str(joint["joint_id"]), str(joint["joint_id"])
                    ),
                    "body_i": str(joint["body_i"]),
                    "body_j": str(joint["body_j"]),
                    "initial_position": [
                        float(joint["initial_position"][0]),
                        float(joint["initial_position"][1]),
                    ],
                    "installation_kind": kind,
                    "actuated": str(joint["joint_id"]) in active_set,
                }
            )
        link_records = draft.get("initial_links", ())
        links: list[dict[str, Any]] = []
        radius = float(task["link_envelope"]["default_radius"])
        for index, link in enumerate(
            link_records if isinstance(link_records, Sequence) else ()
        ):
            if not isinstance(link, Mapping):
                continue
            points = link.get("control_points", ())
            if not isinstance(points, Sequence) or len(points) < 2:
                continue
            control_points = [[float(point[0]), float(point[1])] for point in points]
            length = float(link.get("polyline_length", 0.0))
            if length <= 0.0:
                length = sum(
                    _distance(tuple(first), tuple(second))
                    for first, second in zip(control_points, control_points[1:], strict=False)
                )
            if length <= 0.0:
                continue
            centerline_type = str(link.get("centerline_type", "POLYLINE"))
            if centerline_type not in {
                "STRAIGHT",
                "POLYLINE",
                "ARC",
                "QUADRATIC_BEZIER",
                "CUBIC_BEZIER",
                "B_SPLINE",
            }:
                centerline_type = "POLYLINE"
            links.append(
                {
                    "link_id": f"{link.get('body_id', 'link')}-{index + 1}",
                    "body_id": str(link["body_id"]),
                    "joint_ids": [
                        joint_alias.get(str(value), str(value))
                        for value in link.get("joint_ids", ())
                    ],
                    "centerline": {"type": centerline_type, "control_points": control_points},
                    "arc_length": length,
                    "effective_radius": radius,
                }
            )
        samples = (
            draft.get("motion", {}).get("samples", ())
            if isinstance(draft.get("motion"), Mapping)
            else ()
        )
        motion_samples: list[dict[str, Any]] = []
        initial_by_id = {joint["joint_id"]: joint["initial_position"] for joint in joints}
        fold = task["fold_requirement"]
        initial_angle = float(fold["initial_angle_deg"])
        target_angle = float(fold["target_angle_deg"])
        for sample in samples if isinstance(samples, Sequence) else ():
            if not isinstance(sample, Mapping):
                continue
            parameter = float(sample.get("motion_parameter", 0.0))
            sample_joints = (
                _mechanism_generated_joint_positions(
                    sample,
                    topology_seed,
                    joint_alias,
                )
                if closure.get("translation_semantics")
                == "SOLVED_FROM_CLOSED_CHAIN_EQUATIONS"
                else {key: list(value) for key, value in initial_by_id.items()}
            )
            motion_samples.append(
                {
                    "motion_parameter": max(0.0, min(1.0, parameter)),
                    "fold_angle_deg": initial_angle
                    + (target_angle - initial_angle) * parameter,
                    "joints": sample_joints,
                    "minimum_gap": 0.0,
                }
            )
        if len(motion_samples) < 2:
            motion_samples = [
                {
                    "motion_parameter": 0.0,
                    "fold_angle_deg": initial_angle,
                    "joints": {key: list(value) for key, value in initial_by_id.items()},
                    "minimum_gap": 0.0,
                },
                {
                    "motion_parameter": 1.0,
                    "fold_angle_deg": target_angle,
                    "joints": {key: list(value) for key, value in initial_by_id.items()},
                    "minimum_gap": 0.0,
                },
            ]
        schedules = (
            drive_plan.get("drive_coordinates", ()) if isinstance(drive_plan, Mapping) else ()
        )
        drives = []
        for schedule in schedules if isinstance(schedules, Sequence) else ():
            if not isinstance(schedule, Mapping) or not schedule.get("joint_id"):
                continue
            drives.append(
                {
                    "joint_id": joint_alias.get(
                        str(schedule["joint_id"]), str(schedule["joint_id"])
                    ),
                    "initial_angle_deg": float(
                        schedule.get("initial_angle_deg", initial_angle)
                    ),
                    "final_angle_deg": float(schedule.get("final_angle_deg", target_angle)),
                    "schedule": {
                        "type": "SAMPLED",
                        "parameters": {
                            "state": "UNBOUND_EXPLORATORY",
                            "command_values_deg": list(schedule.get("command_values_deg", ())),
                        },
                    },
                }
            )
        if not drives and joints:
            first_id = joints[0]["joint_id"]
            drives = [
                {
                    "joint_id": first_id,
                    "initial_angle_deg": initial_angle,
                    "final_angle_deg": target_angle,
                    "schedule": {
                        "type": "SAMPLED",
                        "parameters": {"state": "UNBOUND_EXPLORATORY"},
                    },
                }
            ]
            for joint in joints:
                joint["actuated"] = joint["joint_id"] == first_id
        entity_screen = closure.get("entity_screen")
        sampled_gap = 0.0
        if isinstance(entity_screen, Mapping) and isinstance(
            entity_screen.get("minimum_sampled_link_gap"), int | float
        ):
            sampled_gap = float(entity_screen["minimum_sampled_link_gap"])
        topology_id = str(record.get("topology_id", "HIGH-R"))
        seed_id = str(topology_seed.get("seed_id", "SEED"))
        candidates.append(
            {
                "candidate_id": f"{topology_id}-{seed_id}-EXPLORATORY-DRAFT",
                "topology": {
                    "body_ids": body_ids,
                    "revolute_joint_count": int(record["revolute_joint_count"]),
                    "revolute_joint_pairs": [[str(pair[0]), str(pair[1])] for pair in pairs],
                    "fixed_wing_body_id": "G",
                    "moving_wing_body_id": "W",
                },
                "joints": joints,
                "links": links,
                "drives": drives,
                "motion": {
                    "fold_angle_samples_deg": [
                        sample["fold_angle_deg"] for sample in motion_samples
                    ],
                    "assembly_branch_continuous": False,
                    "sample_count": len(motion_samples),
                    "samples": motion_samples,
                    "continuous_proof": "NOT_PROVEN",
                    "target_reached": False,
                },
                "clearance": {
                    "global_minimum": sampled_gap,
                    "motion_parameter": 0.0,
                    "fold_angle_deg": initial_angle,
                    "object_pair": ["UNVERIFIED", "UNVERIFIED"],
                    "closest_points": [
                        list(joints[0]["initial_position"]),
                        list(joints[-1]["initial_position"]),
                    ],
                    "method": "ADAPTIVE_SAMPLING",
                },
                "objectives": {
                    "exploratory": True,
                    "closure_error": float(
                        draft.get("closure_summary", {}).get("closure_error_score", 0.0)
                    ),
                    "total_link_length": sum(float(link["arc_length"]) for link in links),
                },
                "verification": {
                    "state": "EXPLORATORY",
                    "authority": "NONE",
                    "closure": "NOT_PROVEN",
                    "continuous_motion": "NOT_PROVEN",
                    "continuous_collision_detection": "NOT_RUN",
                    "drive_realizability": "NOT_PROVEN",
                    "manufacturing_constraints": "NOT_RUN",
                    "reason_codes": list(record.get("reason_codes", ()))
                    + ["HIGH_R_DIAGNOSTIC_CANDIDATE_ONLY"],
                },
            }
        )
    for candidate in candidates:
        shape_options = _candidate_shape_options(
            candidate, bool(task["mechanism_scope"]["allow_curved_links"])
        )
        candidate["shape_options"] = shape_options
        candidate["shape_combinations"] = rank_shape_combinations(
            shape_options,
            installation_polygons=_mechanism_region_polygons(task),
            maximum_combinations=min(
                32, int(task["optimization"]["maximum_candidates"])
            ),
        )
    candidates.sort(key=_highr_candidate_rank_key)
    return candidates[:maximum_candidates]


def _mechanism_generated_diagnostic_draft(
    closure: Mapping[str, Any],
    topology_seed: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Adapt an emergent-translation closure run without inventing a pose path."""

    joints = topology_seed.get("joints")
    body_ids = topology_seed.get("body_ids")
    if (
        not isinstance(joints, Sequence)
        or isinstance(joints, str | bytes)
        or not isinstance(body_ids, Sequence)
        or isinstance(body_ids, str | bytes)
    ):
        return None
    joint_records = [joint for joint in joints if isinstance(joint, Mapping)]
    links: list[dict[str, Any]] = []
    for body_id in body_ids:
        body = str(body_id)
        if body in {"G", "W"}:
            continue
        attached = [
            joint
            for joint in joint_records
            if body in {str(joint.get("body_i")), str(joint.get("body_j"))}
        ]
        if len(attached) < 2:
            continue
        points = [
            [float(joint["initial_position"][0]), float(joint["initial_position"][1])]
            for joint in attached
        ]
        length = sum(
            _distance(tuple(first), tuple(second))
            for first, second in zip(points, points[1:], strict=False)
        )
        links.append(
            {
                "body_id": body,
                "joint_ids": [str(joint["joint_id"]) for joint in attached],
                "control_points": points,
                "centerline_type": "STRAIGHT" if len(points) == 2 else "POLYLINE",
                "polyline_length": length,
            }
        )
    samples = closure.get("samples", ())
    residuals = [
        float(sample.get("maximum_joint_residual", float("inf")))
        for sample in samples
        if isinstance(sample, Mapping)
    ]
    return {
        "initial_joints": joint_records,
        "initial_links": links,
        "motion": {"samples": samples if isinstance(samples, Sequence) else ()},
        "actuated_joint_ids": list(closure.get("drive_joint_ids", ())),
        "closure_summary": {
            "closure_error_score": max(residuals, default=float("inf"))
        },
    }


def _mechanism_generated_joint_positions(
    sample: Mapping[str, Any],
    topology_seed: Mapping[str, Any],
    joint_alias: Mapping[str, str],
) -> dict[str, list[float]]:
    poses: dict[str, Mapping[str, Any]] = {
        "G": {"translation": [0.0, 0.0], "rotation_deg": 0.0}
    }
    moving = sample.get("moving_pose")
    if isinstance(moving, Mapping):
        poses["W"] = moving
    intermediates = sample.get("intermediate_poses", ())
    for pose in intermediates if isinstance(intermediates, Sequence) else ():
        if isinstance(pose, Mapping) and pose.get("body_id"):
            poses[str(pose["body_id"])] = pose
    positions: dict[str, list[float]] = {}
    joints = topology_seed.get("joints", ())
    for joint in joints if isinstance(joints, Sequence) else ():
        if not isinstance(joint, Mapping):
            continue
        body_id = str(joint.get("body_i"))
        pose = poses.get(body_id)
        anchor = joint.get("local_anchor_i")
        if not isinstance(pose, Mapping) or not isinstance(anchor, Sequence):
            continue
        point = _apply_payload_pose(pose, anchor)
        joint_id = str(joint["joint_id"])
        positions[joint_alias.get(joint_id, joint_id)] = [point[0], point[1]]
    return positions


def _apply_payload_pose(
    pose: Mapping[str, Any], anchor: Sequence[Any]
) -> tuple[float, float]:
    translation = pose["translation"]
    angle = float(pose["rotation_deg"]) * pi / 180.0
    cosine, sine = cos(angle), sin(angle)
    x, y = float(anchor[0]), float(anchor[1])
    return (
        float(translation[0]) + cosine * x - sine * y,
        float(translation[1]) + sine * x + cosine * y,
    )


def _highr_candidate_rank_key(
    candidate: Mapping[str, Any],
) -> tuple[bool, float, int, float, str]:
    """Rank finite high-R drafts by evidence, never by enumeration order."""
    objectives = candidate.get("objectives", {})
    topology = candidate.get("topology", {})
    closure_error = float(
        objectives.get("closure_error", float("inf"))
        if isinstance(objectives, Mapping)
        else float("inf")
    )
    joint_count = int(
        topology.get("revolute_joint_count", 10)
        if isinstance(topology, Mapping)
        else 10
    )
    total_length = float(
        objectives.get("total_link_length", float("inf"))
        if isinstance(objectives, Mapping)
        else float("inf")
    )
    combinations = candidate.get("shape_combinations", ())
    initial_layout_pass = bool(
        isinstance(combinations, Sequence)
        and combinations
        and isinstance(combinations[0], Mapping)
        and combinations[0].get("status") == "INITIAL_LAYOUT_PASS"
    )
    return (
        not initial_layout_pass,
        closure_error,
        joint_count,
        total_length,
        str(candidate.get("candidate_id", "")),
    )


def _result(
    task_id: str,
    state: str,
    authority: str,
    reason: str,
    *,
    candidates: list[dict[str, Any]] | None = None,
    topology_shape_candidates: list[dict[str, Any]] | None = None,
    topology_screening: list[dict[str, Any]] | None = None,
    multidrive_exploration: list[dict[str, Any]] | None = None,
    highr_dimensional_exploration: list[dict[str, Any]] | None = None,
    pareto_exploration: dict[str, Any] | None = None,
    diagnostics: list[dict[str, str]] | None = None,
    feasible: bool = False,
) -> dict[str, Any]:
    return attach_feasibility_audit(
        {
            "schema_version": "0.1",
            "task_id": task_id,
            "state": state,
            "is_feasible": feasible,
            "verification_authority": authority,
            "unknown_semantics": "UNKNOWN_IS_NOT_FEASIBLE",
            "reason": reason,
            "candidates": candidates or [],
            "topology_shape_candidates": topology_shape_candidates or [],
            "topology_screening": topology_screening or [],
            "multidrive_exploration": multidrive_exploration or [],
            "highr_dimensional_exploration": highr_dimensional_exploration or [],
            "pareto_exploration": pareto_exploration or _empty_pareto_summary(),
            "diagnostics": diagnostics or [],
        }
    )


def _annotate_candidate_pool(
    candidates: list[dict[str, Any]],
    *,
    allow_curved: bool,
    task: Mapping[str, Any],
) -> None:
    """Attach display metadata and endpoint-preserving shape alternatives."""
    for rank, candidate in enumerate(candidates, start=1):
        candidate.setdefault("selection_rank", rank)
        candidate.setdefault("recommended", rank == 1)
        candidate.setdefault(
            "candidate_state",
            "LAYOUT_DRAFT"
            if candidate.get("objectives", {}).get("layout_only")
            else "EXPLORATORY",
        )
        _attach_initial_entity_audit(task, candidate)
        shape_options = candidate.setdefault(
            "shape_options", _candidate_shape_options(candidate, allow_curved)
        )
        candidate.setdefault(
            "shape_combinations",
            rank_shape_combinations(
                shape_options,
                installation_polygons=_mechanism_region_polygons(task),
                maximum_combinations=min(
                    32, int(task["optimization"]["maximum_candidates"])
                ),
            ),
        )


def _attach_initial_entity_audit(
    task: Mapping[str, Any], candidate: dict[str, Any]
) -> None:
    """Attach exact initial-envelope evidence and reject witnessed violations."""

    try:
        audit = audit_initial_entity_installation(task, candidate)
    except (KeyError, TypeError, ValueError) as error:
        audit = InitialEntityAudit(
            "UNKNOWN",
            (f"ENTITY_AUDIT_INPUT_INVALID:{type(error).__name__}",),
            (),
        )
    verification = candidate.get("verification")
    if not isinstance(verification, dict):
        verification = {}
        candidate["verification"] = verification
    verification["initial_entity_installation"] = audit.payload()
    if audit.status != "FAIL":
        return
    candidate["candidate_state"] = "REJECTED"
    failure_reasons = candidate.setdefault("failure_reasons", [])
    for violation in audit.violations:
        if violation not in failure_reasons:
            failure_reasons.append(violation)


def _installation_polygons(task: Mapping[str, Any]) -> tuple[tuple[Point, ...], ...]:
    """Return all installation zones in the initial world coordinate frame."""
    moving_pose = task["moving_wing"]["initial_pose_in_world"]
    translation = moving_pose["translation"]
    angle = float(moving_pose.get("rotation_deg", 0.0)) * pi / 180.0
    cosine, sine = cos(angle), sin(angle)

    polygons: list[tuple[Point, ...]] = []
    for zone in task.get("installation_zones", ()):
        if not isinstance(zone, Mapping):
            continue
        geometry = zone.get("geometry")
        if not isinstance(geometry, Mapping):
            continue
        vertices = geometry.get("vertices")
        if not isinstance(vertices, Sequence) or len(vertices) < 3:
            continue
        owner = str(zone.get("owner", ""))
        converted: list[Point] = []
        for vertex in vertices:
            if not isinstance(vertex, Sequence) or len(vertex) < 2:
                converted = []
                break
            x, y = float(vertex[0]), float(vertex[1])
            if owner == "MOVING_WING":
                x, y = (
                    float(translation[0]) + cosine * x - sine * y,
                    float(translation[1]) + sine * x + cosine * y,
                )
            converted.append((x, y))
        if converted:
            polygons.append(tuple(converted))
    return tuple(polygons)


def _mechanism_region_polygons(task: Mapping[str, Any]) -> tuple[tuple[Point, ...], ...]:
    """Return fixed and initial moving wing interiors for link-shape screening.

    Installation zones constrain hinge locations; a link centerline may occupy
    the remainder of either wing and may cross the common-edge interface.
    """
    fixed_geometry = task["fixed_wing"]["geometry"]
    moving_geometry = task["moving_wing"]["geometry"]
    fixed = tuple((float(point[0]), float(point[1])) for point in fixed_geometry["vertices"])
    pose = task["moving_wing"]["initial_pose_in_world"]
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose.get("rotation_deg", 0.0)) * pi / 180.0
    cosine, sine = cos(angle), sin(angle)
    moving = tuple(
        (
            tx + cosine * float(point[0]) - sine * float(point[1]),
            ty + sine * float(point[0]) + cosine * float(point[1]),
        )
        for point in moving_geometry["vertices"]
    )
    return (fixed, moving)


def _candidate_shape_options(
    candidate: Mapping[str, Any], allow_curved: bool
) -> dict[str, list[dict[str, Any]]]:
    joints = {
        str(joint.get("joint_id")): tuple(float(value) for value in joint["initial_position"])
        for joint in candidate.get("joints", ())
        if isinstance(joint, Mapping) and "joint_id" in joint and "initial_position" in joint
    }
    options: dict[str, list[dict[str, Any]]] = {}
    for link in candidate.get("links", ()):
        if not isinstance(link, Mapping):
            continue
        link_id = str(link.get("link_id", ""))
        joint_ids = link.get("joint_ids", ())
        if not link_id or not isinstance(joint_ids, Sequence) or len(joint_ids) < 2:
            continue
        first = joints.get(str(joint_ids[0]))
        last = joints.get(str(joint_ids[-1]))
        if first is None or last is None or first == last:
            control_points = link.get("centerline", {}).get("control_points", ())
            if not isinstance(control_points, Sequence) or len(control_points) < 2:
                continue
            first = tuple(float(value) for value in control_points[0])
            last = tuple(float(value) for value in control_points[-1])
        radius = float(link.get("effective_radius", 0.0))
        offset = max(4.0 * radius, 0.0)
        options[link_id] = [
            option.payload()
            for option in build_link_shape_options(
                first,
                last,
                allow_curved=allow_curved,
                bend_offsets=(offset,) if offset > 0.0 else (0.0,),
                allow_u_bend=allow_curved,
            )
        ]
    return options


def _empty_pareto_summary() -> dict[str, Any]:
    return summarize_exploratory_pareto([], scope="NO_VALIDATED_SEARCH_RECORDS")


def _build_pareto_summary(
    candidate: Mapping[str, Any] | None,
    highr_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    if candidate is not None:
        records.append(
            {
                "scheme_id": str(candidate["candidate_id"]),
                "source": "4R_DISCRETE_CANDIDATE",
                "metrics": metrics_for_candidate(candidate),
            }
        )
    for record in highr_records:
        closure = record.get("closure")
        if not isinstance(closure, Mapping):
            continue
        drafts: list[tuple[str, Mapping[str, Any]]] = []
        closest = closure.get("closest_exploratory_candidate")
        if isinstance(closest, Mapping):
            drafts.append(("SEED", closest))
        layout = closure.get("installation_constrained_search")
        if isinstance(layout, Mapping) and isinstance(layout.get("best_draft"), Mapping):
            drafts.append(("LAYOUT", layout["best_draft"]))
        for variant, draft in drafts:
            summary = draft.get("closure_summary")
            if not isinstance(summary, Mapping):
                continue
            links = draft.get("initial_links", [])
            entity_screen = closure.get("entity_screen")
            minimum_clearance = 0.0
            if isinstance(entity_screen, Mapping):
                sampled_gap = entity_screen.get("minimum_sampled_link_gap")
                if isinstance(sampled_gap, int | float):
                    minimum_clearance = float(sampled_gap)
            records.append(
                {
                    "scheme_id": f"{record.get('topology_id', 'HIGH-R')}-{variant}-DRAFT",
                    "source": "5R_7R_FINITE_CLOSURE_DRAFT",
                    "metrics": {
                        "joint_count": float(record.get("revolute_joint_count", 0)),
                        "active_drive_count": 0.0,
                        "closure_error": float(
                            summary.get("closure_error_score", float("inf"))
                        ),
                        "minimum_clearance": minimum_clearance,
                        "total_link_length": float(
                            sum(
                                float(link.get("polyline_length", 0.0))
                                for link in links
                                if isinstance(link, Mapping)
                            )
                        ),
                    },
                }
            )
    return summarize_exploratory_pareto(records, scope="CURRENT_BOUNDED_SEARCH_POPULATION")


def _multidrive_exploration(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expose bounded high-R plan variables without mistaking them for candidates."""

    scope = task["mechanism_scope"]
    requested = scope["revolute_joint_count"]
    minimum = max(5, int(requested["minimum"]))
    maximum = min(10, int(requested["maximum"]))
    if minimum > maximum:
        return []
    plans = build_multidrive_exploration_plans(
        minimum_joints=minimum,
        maximum_joints=maximum,
        maximum_drives=int(scope["maximum_drives"]),
        # Keep one bounded drive-plan slice for every requested R-count. The
        # optimization candidate budget applies to dimensional/Pareto records,
        # not to this structural coverage summary.
        maximum_topologies=32,
        sample_count=5,
        fold_initial_angle_deg=float(task["fold_requirement"]["initial_angle_deg"]),
        fold_target_angle_deg=float(task["fold_requirement"]["target_angle_deg"]),
        motion_duration_s=_optional_drive_constraint(task, "motion_duration_s"),
        maximum_angular_velocity_deg_s=_optional_drive_constraint(
            task, "maximum_angular_velocity_deg_s"
        ),
        maximum_angular_acceleration_deg_s2=_optional_drive_constraint(
            task, "maximum_angular_acceleration_deg_s2"
        ),
        drive_direction=str(task.get("drive_constraints", {}).get("direction", "BOTH")),
        synchronization_tolerance_deg=_optional_drive_constraint(
            task, "synchronization_tolerance_deg"
        ),
        allow_direct_ground_moving_joint=not _requires_mechanism_generated_translation(
            task
        ),
    )
    return [plan.payload() for plan in plans]


def _optional_drive_constraint(task: Mapping[str, Any], name: str) -> float | None:
    value = task.get("drive_constraints", {}).get(name)
    return None if value is None else float(value)


def _requires_mechanism_generated_translation(task: Mapping[str, Any]) -> bool:
    fold = task.get("fold_requirement", {})
    return bool(
        isinstance(fold, Mapping)
        and (
            fold.get("moving_wing_translation") == "MECHANISM_GENERATED"
            or fold.get("prescribed_fixed_pivot") is False
        )
    )


def _highr_dimensional_exploration(
    task: Mapping[str, Any], screens: list[Any]
) -> list[dict[str, Any]]:
    """Run bounded 5R--10R seed/closure diagnostics without making candidates."""

    fold = task["fold_requirement"]
    if (
        fold.get("moving_wing_translation") == "MECHANISM_GENERATED"
        or fold.get("prescribed_fixed_pivot") is False
    ):
        return _mechanism_generated_dimensional_exploration(task, screens)
    records: list[dict[str, Any]] = []
    try:
        samples = moving_pose_samples_from_task(task, sample_count=5)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        return [
            {
                "topology_id": "HIGH-R-GEOMETRY",
                "revolute_joint_count": 5,
                "state": "SKIPPED",
                "seed": None,
                "closure": None,
                "continuous_motion": "NOT_RUN",
                "safety": "NOT_RUN",
                "reason_codes": ["HIGH_R_MOTION_SAMPLE_GENERATION_FAILED", str(error)],
            }
        ]
    for screen in screens:
        if not (5 <= screen.revolute_joint_count <= 10):
            continue
        if screen.state != "RETAINED_FOR_DIMENSIONAL_SYNTHESIS":
            continue
        try:
            seed = instantiate_high_r_seed(task, screen)
            # Adaptive continuation improves branch diagnostics while the
            # result remains exploratory until continuous safety is proved.
            closure = continue_high_r_closure(
                seed,
                samples,
                maximum_refinement_depth=4,
                maximum_samples=16,
                drive_joint_ids=(
                    screen.recommended_drive_joint_sets[0]
                    if screen.recommended_drive_joint_sets
                    else None
                ),
            )
            closure_payload = closure.payload()
            closure_payload["continuation_state"] = closure.state
            closure_payload["closest_exploratory_candidate"] = (
                build_high_r_closest_exploratory_candidate(seed, closure, screen)
            )
            closure_payload["installation_constrained_search"] = (
                search_high_r_installation_layouts(
                    task,
                    screen,
                    samples,
                    layout_trial_budget=6,
                )
            )
            closure_payload["entity_screen"] = screen_high_r_closure_motion(task, seed, closure)
            records.append(
                {
                    "topology_id": screen.topology_id,
                    "revolute_joint_count": screen.revolute_joint_count,
                    # Keep the established high-R record state for schema and
                    # consumer compatibility; the richer adaptive state is
                    # carried inside ``closure.continuation_state``.
                    "state": "EXPLORATORY_CLOSURE_RESIDUAL",
                    "seed": seed.payload(),
                    "closure": closure_payload,
                    "continuous_motion": "NOT_PROVEN",
                    "safety": "DISCRETE_ENTITY_SCREEN_ONLY",
                    "reason_codes": [
                        "ADAPTIVE_FINITE_NUMERICAL_CLOSURE_SAMPLES_ONLY",
                        "HIGHER_R_FINITE_DIMENSIONAL_SIZING",
                        "FINITE_ENTITY_ENVELOPE_SCREEN_ONLY",
                        "CONTINUOUS_SAFETY_NOT_VERIFIED",
                    ],
                }
            )
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            records.append(
                {
                    "topology_id": screen.topology_id,
                    "revolute_joint_count": screen.revolute_joint_count,
                    "state": "SKIPPED",
                    "seed": None,
                    "closure": None,
                    "continuous_motion": "NOT_RUN",
                    "safety": "NOT_RUN",
                    "reason_codes": ["HIGH_R_SEED_OR_CLOSURE_FAILED", str(error)],
                }
            )
    evaluated = [
        record
        for record in records
        if record["state"] == "EXPLORATORY_CLOSURE_RESIDUAL"
        and isinstance(record["closure"], dict)
        and isinstance(record["closure"].get("closest_exploratory_candidate"), dict)
    ]
    evaluated.sort(
        key=lambda record: float(
            record["closure"]["closest_exploratory_candidate"]["closure_summary"][
                "closure_error_score"
            ]
        )
    )
    for rank, record in enumerate(evaluated, start=1):
        record["closure"]["closest_exploratory_candidate"][
            "ranking_within_evaluated_highr_records"
        ] = {
            "rank": rank,
            "population": len(evaluated),
            "scope": "CURRENT_FINITE_SEEDS_ONLY",
        }
    return records[:32]


def _mechanism_generated_dimensional_exploration(
    task: Mapping[str, Any], screens: Sequence[Any]
) -> list[dict[str, Any]]:
    """Run the independent orientation-constrained closed-chain solve path.

    Unlike ``moving_pose_samples_from_task``, this path never supplies a wing
    translation or pivot.  It solves both moving-wing translation coordinates
    together with all intermediate-body poses at each requested orientation.
    """

    records: list[dict[str, Any]] = []
    for screen in screens:
        if not 5 <= int(screen.revolute_joint_count) <= 10:
            continue
        if screen.state != "RETAINED_FOR_DIMENSIONAL_SYNTHESIS":
            continue
        try:
            seeds = instantiate_high_r_seed_layouts(task, screen, layout_budget=2)
            for seed in seeds:
                records.append(_mechanism_generated_record(task, screen, seed))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            records.append(
                {
                    "topology_id": screen.topology_id,
                    "revolute_joint_count": screen.revolute_joint_count,
                    "state": "SKIPPED",
                    "seed": None,
                    "closure": None,
                    "continuous_motion": "NOT_RUN",
                    "safety": "NOT_RUN",
                    "reason_codes": [
                        "MECHANISM_GENERATED_CLOSED_CHAIN_SOLVE_FAILED",
                        str(error),
                    ],
                }
            )
    if records:
        return records[:32]
    return [
        {
            "topology_id": "HIGH-R-MECHANISM-GENERATED-TRANSLATION",
            "revolute_joint_count": 5,
            "state": "SKIPPED",
            "seed": None,
            "closure": None,
            "continuous_motion": "NOT_RUN",
            "safety": "NOT_RUN",
            "reason_codes": [
                "PRESCRIBED_MOVING_WING_POSE_PATH_FORBIDDEN",
                "NO_RETAINED_5R_TO_10R_TOPOLOGY_FOR_CLOSED_CHAIN_SOLVE",
                "COMMON_EDGE_FIXED_PIVOT_NOT_USED",
            ],
        }
    ]


def _mechanism_generated_record(
    task: Mapping[str, Any], screen: Any, seed: Any
) -> dict[str, Any]:
    active_drives = (
        screen.recommended_drive_joint_sets[0]
        if screen.recommended_drive_joint_sets
        else ()
    )
    closure = solve_mechanism_generated_translation(
        seed,
        target_rotation_deg=(
            seed.initial_moving_pose.angle_rad * 180.0 / pi
            + float(task["fold_requirement"]["target_angle_deg"])
            - float(task["fold_requirement"]["initial_angle_deg"])
        ),
        sample_count=5,
        drive_joint_ids=active_drives,
        task=task,
    )
    closure_payload = closure.payload()
    closure_payload["entity_screen"] = screen_high_r_closure_motion(
        task,
        seed,
        closure,  # type: ignore[arg-type]
    )
    return {
        "topology_id": screen.topology_id,
        "revolute_joint_count": screen.revolute_joint_count,
        "state": "EXPLORATORY_CLOSURE_RESIDUAL",
        "seed": seed.payload(),
        "closure": closure_payload,
        "continuous_motion": "NOT_PROVEN",
        "safety": "DISCRETE_ENTITY_SCREEN_ONLY",
        "reason_codes": [
            "MECHANISM_GENERATED_TRANSLATION_FINITE_CLOSED_CHAIN_SOLVE",
            "FINITE_DISTINCT_ATTACHMENT_LAYOUT_SEARCH",
            "PRESCRIBED_MOVING_WING_POSE_PATH_FORBIDDEN",
            "TRANSLATION_SOLVED_NOT_PRESCRIBED",
            "INITIAL_ENTITY_AUDIT_ATTACHED",
            "DISCRETE_ENTITY_SCREEN_ATTACHED",
            "CONTINUOUS_SAFETY_NOT_VERIFIED",
        ],
    }


def _diagnostic(code: str, severity: str, message: str | None = None) -> dict[str, str]:
    return {"code": code, "message": message or code, "severity": severity}


def _task_id(task: object) -> str:
    if isinstance(task, Mapping) and isinstance(task.get("task_id"), str):
        return str(task["task_id"])
    return "GENERAL-2D-INVALID"
