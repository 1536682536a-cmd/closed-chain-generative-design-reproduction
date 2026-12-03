"""Finite entity-envelope screening for the exploratory 5R--7R trace.

The dimensional solver supplies body poses and closure residuals, but it does
not supply manufactured link geometry.  This module therefore reconstructs a
conservative centreline polyline for every intermediate body from its local
joint anchors and screens those polylines at the supplied poses.  The result
is evidence for the sampled poses only; it never upgrades a high-R record to a
candidate, a continuous-motion proof, or an engineering safety conclusion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import cos, hypot, isfinite, pi, sin
from typing import Any

from ..collision import (
    ConservativeIntervalStatus,
    MotionEnvelopePose,
    MotionEnvelopeResult,
    MotionEnvelopeStatus,
    PolygonObstacle,
    PolylineEnvelope,
    RigidIntervalStatus,
    SharedLinkJoint,
    WingMotionSample,
    WingSeparationStatus,
    check_sampled_wing_separation,
    check_wing_separation_at_time,
    screen_conservative_motion_intervals,
    screen_discrete_envelopes,
    screen_discrete_motion_envelopes,
    screen_rigid_motion_intervals,
)
from ..collision.open_skin_material import convex_open_skin_strips
from .contact_policy import contact_policy, screen_link_link, skin_required_clearance
from .folding_utility import audit_folding_utility
from .highr_dimensional import BodyPose, HighRClosureResidualRun, HighRDimensionalSeed

Point = tuple[float, float]
_EPSILON = 1e-9


def screen_high_r_closure_motion(
    task: Mapping[str, Any],
    seed: HighRDimensionalSeed,
    run: HighRClosureResidualRun,
    *,
    required_clearance: float | None = None,
    body_centerlines_local: Mapping[str, Sequence[Point]] | None = None,
    body_centerline_deviation_bounds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Screen reconstructed high-R link envelopes over a finite closure trace."""

    if run.seed != seed:
        raise ValueError("seed and closure run do not match")
    clearance = (
        float(task.get("minimum_safe_clearance", 0.0))
        if required_clearance is None
        else float(required_clearance)
    )
    if not isfinite(clearance) or clearance < 0.0:
        raise ValueError("required clearance must be finite and non-negative")
    if len(run.samples) < 2:
        return _unavailable(seed, run, "MOTION_TRACE_REQUIRES_AT_LEAST_TWO_POSES")

    try:
        poses, wing_samples, links_per_frame = _reconstruct_trace(
            task,
            seed,
            run,
            body_centerlines_local=body_centerlines_local,
            body_centerline_deviation_bounds=body_centerline_deviation_bounds,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        return _unavailable(seed, run, f"HIGH_R_ENTITY_RECONSTRUCTION_FAILED:{error}")

    include_link_link = screen_link_link(task)
    envelope = screen_discrete_motion_envelopes(poses, required_clearance=clearance,
                                               include_link_link=include_link_link)
    interval_screen = screen_conservative_motion_intervals(
        poses, required_clearance=clearance, include_link_link=include_link_link
    )
    rigid_interval_screen = screen_rigid_motion_intervals(
        poses, required_clearance=clearance, include_link_link=include_link_link
    )
    wing = _screen_wings(task, wing_samples, clearance)
    witness_chain = _discrete_entity_witness_chain(
        seed,
        poses,
        envelope_result=envelope,
        fixed=_polygon(task["fixed_wing"]["geometry"]),
        wing_samples=wing_samples,
        required_clearance=clearance,
        wing_checks=wing["checks"],
        include_link_link=include_link_link,
    )
    frame_witnesses = {witness.pose_index: witness for witness in envelope.pose_witnesses}
    frames = [
        {
            "motion_parameter": sample.motion_parameter,
            "fold_angle_deg": sample.fold_angle_deg,
            "minimum_gap": (
                frame_witnesses[index].minimum_gap if index in frame_witnesses else None
            ),
            "dangerous_pair": (
                [
                    frame_witnesses[index].first_object_id,
                    frame_witnesses[index].second_object_id,
                ]
                if index in frame_witnesses
                else None
            ),
        }
        for index, sample in enumerate(poses)
    ]
    reasons = [
        "HIGH_R_ENTITY_GEOMETRY_RECONSTRUCTED",
        "POLYLINE_BODY_CENTERLINES_APPROXIMATION",
        "FINITE_POSE_SCREEN_ONLY",
        "CONTINUOUS_CCD_NOT_IMPLEMENTED",
        "CONTINUOUS_SAFETY_NOT_VERIFIED",
    ]
    if envelope.status is MotionEnvelopeStatus.INVALID:
        state = "UNAVAILABLE"
        reasons.append(f"ENTITY_SCREEN_UNAVAILABLE:{envelope.reason}")
    elif envelope.status is MotionEnvelopeStatus.CLEARANCE_VIOLATION_AT_DISCRETE_POSE:
        state = "DISCRETE_CLEARANCE_VIOLATION"
        reasons.append("LINK_OR_KEEP_OUT_CLEARANCE_VIOLATION_AT_DISCRETE_POSE")
    elif wing["status"] == "UNSAFE":
        state = "DISCRETE_WING_SEPARATION_VIOLATION"
        reasons.append("WING_SEPARATION_VIOLATION_AT_DISCRETE_POSE")
    elif wing["status"] != "SAMPLED_CLEAR":
        state = "UNAVAILABLE"
        reasons.append("WING_SEPARATION_SCREEN_UNAVAILABLE")
    else:
        state = "CLEAR_AT_DISCRETE_POSES"
        reasons.append("ALL_RECONSTRUCTED_POSES_MEET_REQUIRED_CLEARANCE")

    witness = envelope.global_witness
    minimum_link_gap = witness.minimum_gap if witness is not None else None
    return {
        "state": "EXPLORATORY_ENTITY_SCREEN",
        "folding_utility": audit_folding_utility(
            task, seed, run, body_centerlines_local=body_centerlines_local,
            body_centerline_deviation_bounds=body_centerline_deviation_bounds,
        ) if task.get("schema_version") == "0.2" else {"status": "NOT_APPLICABLE_LEGACY_CONTRACT"},
        "contact_policy": contact_policy(task),
        "excluded_interaction_classes": [] if include_link_link else ["ADJACENT_LINK_NONLOCAL", "NON_ADJACENT_LINK_LINK"],
        "skin_geometry_model": wing.get("geometry_model", "LEGACY_ZERO_WIDTH_BOUNDARY_AND_FILLED_WING"),
        "skin_material_model_applied": "skin_and_installation" in task,
        "actual_skin_material_verified": False,
        "screen_status": state,
        "is_feasible": False,
        "verification_authority": "FINITE_ENTITY_DISCRETE_SCREEN",
        "continuous_safety": "NOT_VERIFIED",
        "continuous_collision_detection": "NOT_RUN",
        "interval_sweep_screen": {
            "status": interval_screen.status.value,
            "authority": "CONSERVATIVE_PIECEWISE_LINEAR_AABB_BOUND",
            "interpolation_model": interval_screen.interpolation_model,
            "reason": interval_screen.reason,
            "minimum_lower_bound_gap": (
                interval_screen.global_witness.lower_bound_gap
                if interval_screen.global_witness is not None
                else None
            ),
            "dangerous_interval": (
                {
                    "interval_index": interval_screen.global_witness.interval_index,
                    "start_motion_parameter": interval_screen.global_witness.start_motion_parameter,
                    "end_motion_parameter": interval_screen.global_witness.end_motion_parameter,
                    "object_pair": [
                        interval_screen.global_witness.first_object_id,
                        interval_screen.global_witness.second_object_id,
                    ],
                }
                if interval_screen.global_witness is not None
                else None
            ),
            "is_clear_under_model": interval_screen.status
            is ConservativeIntervalStatus.CLEAR_UNDER_PIECEWISE_LINEAR_SWEEP,
        },
        "rigid_interval_sweep_screen": {
            "status": rigid_interval_screen.status.value,
            "authority": "CONSERVATIVE_RIGID_ROTATION_ARC_AABB_BOUND",
            "interpolation_model": rigid_interval_screen.interpolation_model,
            "reason": rigid_interval_screen.reason,
            "reason_codes": list(rigid_interval_screen.reason_codes),
            "minimum_lower_bound_gap": (
                rigid_interval_screen.global_witness.lower_bound_gap
                if rigid_interval_screen.global_witness is not None
                else None
            ),
            "dangerous_interval": (
                {
                    "interval_index": rigid_interval_screen.global_witness.interval_index,
                    "start_motion_parameter": rigid_interval_screen.global_witness.start_motion_parameter,
                    "end_motion_parameter": rigid_interval_screen.global_witness.end_motion_parameter,
                    "object_pair": [
                        rigid_interval_screen.global_witness.first_object_id,
                        rigid_interval_screen.global_witness.second_object_id,
                    ],
                }
                if rigid_interval_screen.global_witness is not None
                else None
            ),
            "is_clear_under_model": rigid_interval_screen.status
            is RigidIntervalStatus.CLEAR_UNDER_RIGID_ROTATION_SWEEP,
            "continuous_proof": "NOT_PROVEN",
        },
        "sample_count": len(poses),
        "required_clearance": clearance,
        "minimum_sampled_link_gap": minimum_link_gap,
        "minimum_sampled_wing_gap": wing["minimum_clearance"],
        "dangerous_pair": (
            [witness.first_object_id, witness.second_object_id] if witness else None
        ),
        "dangerous_motion_parameter": witness.motion_parameter if witness else None,
        "dangerous_fold_angle_deg": witness.fold_angle_deg if witness else None,
        "closest_points": (
            [list(witness.first_closest_point), list(witness.second_closest_point)]
            if witness
            else None
        ),
        "frames": frames,
        "links_per_frame": links_per_frame,
        "wing_separation": wing,
        "discrete_entity_witness_chain": witness_chain,
        "reason_codes": reasons,
    }


def _reconstruct_trace(
    task: Mapping[str, Any],
    seed: HighRDimensionalSeed,
    run: HighRClosureResidualRun,
    *,
    body_centerlines_local: Mapping[str, Sequence[Point]] | None = None,
    body_centerline_deviation_bounds: Mapping[str, float] | None = None,
) -> tuple[
    tuple[MotionEnvelopePose, ...], tuple[WingMotionSample, ...], list[list[dict[str, Any]]]
]:
    fixed = _polygon(task["fixed_wing"]["geometry"])
    moving_local = _polygon(task["moving_wing"]["geometry"])
    moving_initial = _apply_pose(seed.initial_moving_pose, moving_local)
    fixed_edge_index, moving_edge_index = _common_edge_indices(fixed, moving_initial)
    keep_outs = tuple(
        PolygonObstacle(f"keep-out:{zone['zone_id']}", _polygon(zone["geometry"]))
        for zone in task.get("keep_out_zones", ())
        if zone.get("geometry", {}).get("type") == "POLYGON"
    )
    radius = _link_radius(task)
    thickness = _skin_thickness(task)
    poses: list[MotionEnvelopePose] = []
    wing_samples: list[WingMotionSample] = []
    links_per_frame: list[list[dict[str, Any]]] = []
    for sample in run.samples:
        body_poses = {"G": BodyPose(0.0, 0.0, 0.0), "W": sample.moving_pose}
        body_poses.update(dict(sample.intermediate_poses))
        links, link_records = _body_links(
            seed,
            body_poses,
            radius,
            body_centerlines_local=body_centerlines_local,
            body_centerline_deviation_bounds=body_centerline_deviation_bounds,
        )
        moving_world = _apply_pose(sample.moving_pose, moving_local)
        fixed_obstacles = _boundary_obstacles("fixed-boundary", fixed, fixed_edge_index, thickness)
        moving_obstacles = _boundary_obstacles(
            "moving-boundary", moving_world, moving_edge_index, thickness
        )
        shared = _shared_link_joints(seed, body_poses, link_records)
        poses.append(
            MotionEnvelopePose(
                sample.motion_parameter,
                _fold_angle_deg(task, sample.motion_parameter),
                links,
                (*fixed_obstacles, *moving_obstacles, *keep_outs),
                shared,
            )
        )
        wing_samples.append(WingMotionSample(sample.motion_parameter, moving_world))
        links_per_frame.append(link_records)
    return tuple(poses), tuple(wing_samples), links_per_frame


def _body_links(
    seed: HighRDimensionalSeed,
    body_poses: Mapping[str, BodyPose],
    radius: float,
    *,
    body_centerlines_local: Mapping[str, Sequence[Point]] | None = None,
    body_centerline_deviation_bounds: Mapping[str, float] | None = None,
) -> tuple[tuple[PolylineEnvelope, ...], list[dict[str, Any]]]:
    links: list[PolylineEnvelope] = []
    records: list[dict[str, Any]] = []
    for body_id in seed.body_ids:
        if body_id in {"G", "W"}:
            continue
        anchors = [
            _joint_anchor(joint, body_id)
            for joint in seed.joints
            if body_id in (joint.body_i, joint.body_j)
        ]
        if len(anchors) < 2:
            continue
        local_points = _branched_star_centerline(anchors) if len(anchors) > 2 else anchors
        geometry_type = (
            "BRANCHED_STAR_POLYLINE_APPROXIMATION"
            if len(anchors) > 2
            else "POLYLINE_APPROXIMATION"
        )
        if body_centerlines_local is not None and body_id in body_centerlines_local:
            declared = tuple(
                (float(point[0]), float(point[1]))
                for point in body_centerlines_local[body_id]
            )
            if len(declared) < 2:
                raise ValueError(f"declared centerline for {body_id} needs at least two points")
            if (
                hypot(declared[0][0] - anchors[0][0], declared[0][1] - anchors[0][1])
                > _EPSILON
                or hypot(
                    declared[-1][0] - anchors[-1][0],
                    declared[-1][1] - anchors[-1][1],
                )
                > _EPSILON
            ):
                raise ValueError(
                    f"declared centerline for {body_id} must preserve endpoint anchors"
                )
            if any(
                not any(
                    hypot(point[0] - anchor[0], point[1] - anchor[1]) <= _EPSILON
                    for point in declared
                )
                for anchor in anchors
            ):
                raise ValueError(
                    f"declared centerline for {body_id} must contain every joint anchor"
                )
            local_points = list(declared)
            geometry_type = "DECLARED_RIGID_POLYLINE"
        deviation_bound = (
            float(body_centerline_deviation_bounds.get(body_id, 0.0))
            if body_centerline_deviation_bounds is not None
            else 0.0
        )
        if deviation_bound < 0.0:
            raise ValueError("centerline deviation bounds must be non-negative")
        points = [_apply_point_pose(body_poses[body_id], point) for point in local_points]
        object_id = f"link:{body_id}"
        links.append(PolylineEnvelope(object_id, tuple(points), radius + deviation_bound))
        records.append(
            {
                "link_id": object_id,
                "body_id": body_id,
                "centerline": [list(point) for point in points],
                "effective_radius": radius + deviation_bound,
                "nominal_effective_radius": radius,
                "centerline_deviation_bound": deviation_bound,
                "collision_geometry_conservative": deviation_bound > 0.0,
                "geometry_type": geometry_type,
                "is_manufacturing_geometry": False,
            }
        )
    if not links:
        raise ValueError("no intermediate body has two joint anchors")
    return tuple(links), records


def _branched_star_centerline(anchors: Sequence[Point]) -> list[Point]:
    hub = (
        sum(point[0] for point in anchors) / len(anchors),
        sum(point[1] for point in anchors) / len(anchors),
    )
    points: list[Point] = [anchors[0]]
    for anchor in anchors[1:]:
        points.append(hub)
        points.append(anchor)
    return points


def _shared_link_joints(
    seed: HighRDimensionalSeed,
    body_poses: Mapping[str, BodyPose],
    link_records: Sequence[Mapping[str, Any]],
) -> tuple[SharedLinkJoint, ...]:
    link_ids = {str(record["body_id"]): str(record["link_id"]) for record in link_records}
    allowances: list[SharedLinkJoint] = []
    for joint in seed.joints:
        first, second = joint.body_i, joint.body_j
        if first not in link_ids or second not in link_ids:
            continue
        first_point = _apply_point_pose(body_poses[first], _joint_anchor(joint, first))
        second_point = _apply_point_pose(body_poses[second], _joint_anchor(joint, second))
        # A non-zero closure residual means the two reconstructed endpoints do
        # not coincide exactly.  Do not grant a shared-pin allowance in that
        # frame; the ordinary link-pair screen must expose the residual.
        if hypot(first_point[0] - second_point[0], first_point[1] - second_point[1]) <= 1e-7:
            allowances.append(SharedLinkJoint(link_ids[first], link_ids[second], first_point))
    return tuple(allowances)


def _screen_wings(
    task: Mapping[str, Any], samples: Sequence[WingMotionSample], clearance: float
) -> dict[str, Any]:
    thickness = _skin_thickness(task)
    if thickness is not None:
        return _screen_material_wings(task, samples, clearance, thickness)
    fixed = _polygon(task["fixed_wing"]["geometry"])
    moving_initial = _apply_pose(_initial_pose(task), _polygon(task["moving_wing"]["geometry"]))
    fixed_edge, _ = _common_edge_indices(fixed, moving_initial)
    result = check_sampled_wing_separation(
        fixed,
        samples,
        required_clearance=clearance,
        initial_common_edge=_edges(fixed)[fixed_edge],
    )
    # The public aggregate checker intentionally stops at its first unsafe
    # sample.  Motion scoring and witness records require every supplied pose.
    checks = tuple(result.checks) + tuple(
        check_wing_separation_at_time(
            fixed,
            sample.moving_boundary,
            time=sample.time,
            required_clearance=clearance,
            initial_common_edge=_edges(fixed)[fixed_edge],
        )
        for sample in samples[len(result.checks) :]
    )
    status = (
        "UNSAFE"
        if result.status is WingSeparationStatus.UNSAFE
        else "SAMPLED_CLEAR"
        if result.status is WingSeparationStatus.UNKNOWN
        and result.checks
        and all(check.status is WingSeparationStatus.SAFE for check in result.checks)
        else "UNAVAILABLE"
    )
    return {
        "geometry_model": "LEGACY_ZERO_WIDTH_BOUNDARY_AND_FILLED_WING",
        "status": status,
        "minimum_clearance": min(
            (
                check.minimum_clearance
                for check in checks
                if check.time > 0.0 and check.minimum_clearance is not None
            ),
            default=None,
        ),
        "reason": result.reason,
        "checks": [
            {
                "time": check.time,
                "status": check.status.value,
                "minimum_clearance": check.minimum_clearance,
                "reason": check.reason,
            }
            for check in checks
        ],
        "continuous_separation_verified": False,
    }


def _skin_thickness(task: Mapping[str, Any]) -> float | None:
    # Missing contract is retained solely for explicitly labelled legacy tasks.
    # An explicit but malformed contract must never fall back to zero-width skin.
    contact_policy(task)
    if "skin_and_installation" not in task:
        return None
    contract = task["skin_and_installation"]
    if not isinstance(contract, Mapping):
        raise ValueError("skin material contract must be a mapping")
    thickness = contract.get("skin_thickness")
    if (contract.get("offset_direction") != "INWARD" or isinstance(thickness, bool)
            or not isinstance(thickness, (int, float)) or not isfinite(thickness)
            or thickness <= 0):
        raise ValueError("skin material requires explicit positive inward thickness")
    return float(thickness)


def _screen_material_wings(task, samples, clearance, thickness):
    clearance = skin_required_clearance(task, clearance)
    fixed = _polygon(task["fixed_wing"]["geometry"])
    moving_initial = _apply_pose(_initial_pose(task), _polygon(task["moving_wing"]["geometry"]))
    fixed_edge, moving_edge = _common_edge_indices(fixed, moving_initial)
    fixed_skin = _boundary_obstacles("fixed-boundary", fixed, fixed_edge, thickness)
    checks = []
    previous_time = -1.
    for index, sample in enumerate(samples):
        if (not isfinite(sample.time) or sample.time <= previous_time
                or (index == 0 and sample.time != 0)):
            raise ValueError("material wing samples require increasing finite times starting at zero")
        previous_time = sample.time
        moving_skin = _boundary_obstacles("moving-boundary", sample.moving_boundary, moving_edge, thickness)
        # The outline is used ONLY to validate the initial cut topology. It is
        # not a collision object. This confines the zero-time cut-face exclusion
        # to the sole matching cut; it cannot exempt penetration or later contact.
        initial_cut = sample.time == 0 and check_wing_separation_at_time(
            fixed, sample.moving_boundary, time=0., required_clearance=0.,
            initial_common_edge=_edges(fixed)[fixed_edge],
        ).status is WingSeparationStatus.SAFE
        pairs = []
        for first in fixed_skin:
            for second in moving_skin:
                pair = screen_discrete_envelopes((first, second)).nearest_forbidden_pair
                if pair is None:
                    raise ValueError("material pair distance unavailable")
                cut_face = initial_cut and pair.minimum_gap == 0.
                pairs.append({
                    "object_pair": [pair.first_object_id, pair.second_object_id],
                    "minimum_gap": pair.minimum_gap,
                    "required_clearance": clearance,
                    "closest_points": [list(pair.first_closest_point), list(pair.second_closest_point)],
                    "violates_clearance": not cut_face and pair.minimum_gap <= clearance,
                    "initial_cut_face_excluded": cut_face,
                })
        nearest = min(pairs, key=lambda p: (p["minimum_gap"], p["object_pair"]))
        unsafe = any(p["violates_clearance"] for p in pairs) or (sample.time == 0 and not initial_cut)
        checks.append({"time": sample.time, "status": "UNSAFE" if unsafe else "SAFE",
            "required_clearance": clearance,
            "minimum_clearance": nearest["minimum_gap"],
            "reason": ("INITIAL_CUT_TOPOLOGY_INVALID" if sample.time == 0 and not initial_cut else
                       "SKIN_MATERIAL_CONTACT_AT_POSITIVE_TIME" if unsafe and nearest["minimum_gap"] == 0. else
                       "SKIN_MATERIAL_CLEARANCE_NOT_STRICTLY_ABOVE_REQUIRED_MINIMUM" if unsafe else
                       "EMPTY_INITIAL_CUT_NO_MATERIAL_CONSTRAINT" if sample.time == 0 else
                       "SKIN_MATERIAL_STRICTLY_SEPARATED"),
            "closest_points": nearest["closest_points"],
            "nearest_material_pair": nearest["object_pair"],
            "material_pair_checks": pairs})
    return {"geometry_model": "INWARD_OPEN_SKIN_MATERIAL_V1",
        "required_clearance": clearance, "contact_policy": contact_policy(task),
        "status": "UNSAFE" if any(c["status"] == "UNSAFE" for c in checks) else "SAMPLED_CLEAR" if checks else "UNAVAILABLE",
        "minimum_clearance": min((c["minimum_clearance"] for c in checks if c["time"] > 0), default=None),
        "reason": "FINITE_MATERIAL_PAIR_SCREEN_ONLY", "checks": checks,
        "continuous_separation_verified": False}


def _discrete_entity_witness_chain(
    seed: HighRDimensionalSeed,
    poses: Sequence[MotionEnvelopePose],
    *,
    envelope_result: MotionEnvelopeResult,
    fixed: Sequence[Point],
    wing_samples: Sequence[WingMotionSample],
    required_clearance: float,
    wing_checks: Sequence[Mapping[str, Any]],
    include_link_link: bool = True,
) -> dict[str, Any]:
    """Retain typed closest-point evidence for every sampled interaction class."""

    if len(wing_checks) != len(wing_samples) or any(
        check.get("time") != sample.time
        or check.get("status") not in {status.value for status in WingSeparationStatus}
        for check, sample in zip(wing_checks, wing_samples, strict=True)
    ):
        raise ValueError("complete time-aligned wing checks are required for witnesses")

    link_adjacencies = {
        frozenset((f"link:{joint.body_i}", f"link:{joint.body_j}"))
        for joint in seed.joints
        if joint.body_i not in {"G", "W"} and joint.body_j not in {"G", "W"}
    }
    by_pose: dict[int, list[dict[str, Any]]] = {index: [] for index in range(len(poses))}
    for witness in envelope_result.pair_witnesses:
        pair = frozenset((witness.first_object_id, witness.second_object_id))
        if witness.first_object_id.startswith("link:") and witness.second_object_id.startswith(
            "link:"
        ):
            interaction = (
                "ADJACENT_LINK_NONLOCAL"
                if pair in link_adjacencies
                else "NON_ADJACENT_LINK_LINK"
            )
        elif "boundary:" in witness.first_object_id or "boundary:" in witness.second_object_id:
            interaction = "SKIN_LINK"
        else:
            interaction = "LINK_KEEP_OUT"
        by_pose[witness.pose_index].append(
            _witness_payload(
                interaction,
                witness.first_object_id,
                witness.second_object_id,
                witness.first_closest_point,
                witness.second_closest_point,
                witness.minimum_gap,
                witness.minimum_gap == 0.0 or witness.minimum_gap < required_clearance,
                witness.allowance,
            )
        )

    for index, sample in enumerate(wing_samples):
        check = wing_checks[index]
        if "material_pair_checks" in check:
            payload = _witness_payload(
                "SKIN_SKIN", "skin:fixed", "skin:moving",
                check["closest_points"][0], check["closest_points"][1],
                check["minimum_clearance"], check["status"] == "UNSAFE",
                "INITIAL_COMMON_EDGE_ONLY" if sample.time == 0. and check["status"] == "SAFE" else "NONE",
            )
            payload["geometry_model"] = "INWARD_OPEN_SKIN_MATERIAL_V1"
            payload["required_clearance"] = check["required_clearance"]
            payload["material_pair_checks"] = check["material_pair_checks"]
            payload["nearest_material_pair"] = check["nearest_material_pair"]
            by_pose[index].append(payload)
            continue
        result = screen_discrete_envelopes(
            (
                PolygonObstacle("skin:fixed", fixed),
                PolygonObstacle("skin:moving", sample.moving_boundary),
            )
        )
        clearance = result.nearest_forbidden_pair
        if clearance is None:
            continue
        check = wing_checks[index]
        by_pose[index].append(
            _witness_payload(
                "SKIN_SKIN",
                clearance.first_object_id,
                clearance.second_object_id,
                clearance.first_closest_point,
                clearance.second_closest_point,
                clearance.minimum_gap,
                check.get("status") == WingSeparationStatus.UNSAFE.value,
                "INITIAL_COMMON_EDGE_ONLY" if sample.time == 0.0 else "NONE",
            )
        )

    for witnesses in by_pose.values():
        for witness in witnesses:
            witness.setdefault("required_clearance", required_clearance)
    return {
        "authority": "FINITE_DISCRETE_POSE_EVIDENCE_ONLY",
        "continuous_collision_free": "NOT_PROVEN",
        "continuous_collision_detection": "NOT_RUN",
        "required_interaction_classes": [
            "SKIN_LINK",
            "SKIN_SKIN",
            *(["NON_ADJACENT_LINK_LINK"] if include_link_link else []),
        ],
        "frames": [
            {
                "pose_index": index,
                "motion_parameter": float(pose.motion_parameter),
                "fold_angle_deg": float(pose.fold_angle_deg),
                "witnesses": sorted(
                    by_pose[index],
                    key=lambda item: (
                        str(item["interaction_class"]),
                        float(item["minimum_gap"]),
                        tuple(item["object_pair"]),
                    ),
                ),
            }
            for index, pose in enumerate(poses)
        ],
        "reason_codes": [
            "ALL_CONSTRAINED_PAIR_WITNESSES_RETAINED_PER_SUPPLIED_POSE",
            "SKIN_SKIN_WITNESS_MATCHES_DECLARED_GEOMETRY_MODEL",
            "SAMPLED_EVIDENCE_DOES_NOT_CERTIFY_BETWEEN_POSE_INTERVALS",
        ],
    }


def _witness_payload(
    interaction_class: str,
    first_id: str,
    second_id: str,
    first_point: Point,
    second_point: Point,
    minimum_gap: float,
    violates_clearance: bool,
    allowance: str,
) -> dict[str, Any]:
    return {
        "interaction_class": interaction_class,
        "object_pair": [first_id, second_id],
        "closest_points": [list(first_point), list(second_point)],
        "minimum_gap": minimum_gap,
        "violates_clearance": violates_clearance,
        "allowance": allowance,
    }


def _unavailable(
    seed: HighRDimensionalSeed, run: HighRClosureResidualRun, reason: str
) -> dict[str, Any]:
    return {
        "state": "EXPLORATORY_ENTITY_SCREEN",
        "screen_status": "UNAVAILABLE",
        "is_feasible": False,
        "verification_authority": "NONE",
        "continuous_safety": "NOT_VERIFIED",
        "continuous_collision_detection": "NOT_RUN",
        "sample_count": len(run.samples),
        "required_clearance": None,
        "minimum_sampled_link_gap": None,
        "minimum_sampled_wing_gap": None,
        "dangerous_pair": None,
        "dangerous_motion_parameter": None,
        "dangerous_fold_angle_deg": None,
        "closest_points": None,
        "frames": [],
        "links_per_frame": [],
        "wing_separation": {"status": "UNAVAILABLE", "reason": reason},
        "reason_codes": [
            "HIGH_R_ENTITY_SCREEN_UNAVAILABLE",
            "FINITE_POSE_SCREEN_ONLY",
            reason,
        ],
    }


def _joint_anchor(joint: Any, body_id: str) -> Point:
    if body_id == joint.body_i:
        return tuple(float(value) for value in joint.local_anchor_i)
    return tuple(float(value) for value in joint.local_anchor_j)


def _link_radius(task: Mapping[str, Any]) -> float:
    envelope = task.get("link_envelope", {})
    return max(
        float(envelope.get("default_radius", 0.0)),
        float(envelope.get("joint_envelope_radius", 0.0)),
        float(envelope.get("actuator_envelope_radius", 0.0)),
    )


def _fold_angle_deg(task: Mapping[str, Any], parameter: float) -> float:
    fold = task["fold_requirement"]
    return float(fold["initial_angle_deg"]) + parameter * (
        float(fold["target_angle_deg"]) - float(fold["initial_angle_deg"])
    )


def _polygon(geometry: Mapping[str, Any]) -> list[Point]:
    if geometry.get("type") != "POLYGON":
        raise ValueError("entity screening requires polygon geometry")
    points = [(float(point[0]), float(point[1])) for point in geometry["vertices"]]
    if len(points) < 3:
        raise ValueError("polygon requires at least three vertices")
    return points


def _initial_pose(task: Mapping[str, Any]) -> BodyPose:
    pose = task["moving_wing"]["initial_pose_in_world"]
    return BodyPose(
        float(pose["translation"][0]),
        float(pose["translation"][1]),
        float(pose["rotation_deg"]) * pi / 180.0,
    )


def _apply_pose(pose: BodyPose, points: Sequence[Point]) -> list[Point]:
    return [_apply_point_pose(pose, point) for point in points]


def _apply_point_pose(pose: BodyPose, point: Point) -> Point:
    return (
        pose.x + cos(pose.angle_rad) * point[0] - sin(pose.angle_rad) * point[1],
        pose.y + sin(pose.angle_rad) * point[0] + cos(pose.angle_rad) * point[1],
    )


def _edges(polygon: Sequence[Point]) -> tuple[tuple[Point, Point], ...]:
    return tuple(
        (polygon[index], polygon[(index + 1) % len(polygon)]) for index in range(len(polygon))
    )


def _common_edge_indices(first: Sequence[Point], second: Sequence[Point]) -> tuple[int, int]:
    for first_index, first_edge in enumerate(_edges(first)):
        for second_index, second_edge in enumerate(_edges(second)):
            if _same_edge(first_edge, second_edge):
                return first_index, second_index
    raise ValueError("initial full common edge unavailable")


def _same_edge(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    return (_same_point(first[0], second[0]) and _same_point(first[1], second[1])) or (
        _same_point(first[0], second[1]) and _same_point(first[1], second[0])
    )


def _same_point(first: Point, second: Point) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) <= _EPSILON


def _boundary_obstacles(
    prefix: str, polygon: Sequence[Point], passage_index: int, thickness: float | None = None
) -> tuple[PolylineEnvelope | PolygonObstacle, ...]:
    if thickness is not None:
        return convex_open_skin_strips(polygon, passage_index=passage_index,
                                      thickness=thickness, prefix=prefix)
    return tuple(
        PolylineEnvelope(f"{prefix}:{index}", edge, 0.0)
        for index, edge in enumerate(_edges(polygon))
        if index != passage_index
    )
