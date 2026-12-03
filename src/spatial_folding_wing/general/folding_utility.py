"""Finite folding utility: projection width and effective (not nominal) links.

This is a necessary design screen, never a continuous-motion certificate.
Stationarity and rigid grouping are observations on the supplied closed trace.
Historical collision labels retain their original meaning/version.
"""
from __future__ import annotations

from math import atan2, cos, degrees, hypot, isfinite, sin

from .highr_dimensional import BodyPose

CONTRACT = "folding-utility.v1"


def _point(pose, point):
    x, y = point
    return (pose.x + cos(pose.angle_rad) * x - sin(pose.angle_rad) * y,
            pose.y + sin(pose.angle_rad) * x + cos(pose.angle_rad) * y)


def _angle(value):
    return atan2(sin(value), cos(value))


def _relative(first, second):
    x, y = second.x - first.x, second.y - first.y
    c, s = cos(first.angle_rad), sin(first.angle_rad)
    return (c*x + s*y, -s*x + c*y, _angle(second.angle_rad-first.angle_rad))


def _span(points):
    # Each point has a nonnegative capsule/disc radius in declared model units.
    lower = min(x-r for x, r in points)
    upper = max(x+r for x, r in points)
    if not isfinite(lower) or not isfinite(upper) or upper <= lower:
        raise ValueError("finite positive x width required")
    return {"x_min": lower, "x_max": upper, "width": upper-lower}


def _ratio(frames, key):
    initial, final = frames[0][key]["width"], frames[-1][key]["width"]
    ratio = final/initial
    if not isfinite(ratio):
        raise ValueError("finite width ratio required")
    return {"initial_width": initial, "final_width": final, "ratio": ratio,
            "saved_fraction": 1.-ratio, "status": "PASS" if ratio < 1. else "FAIL",
            "strict_upper_bound": 1., "objective": "MINIMIZE",
            "sampled_peak_width": max(frame[key]["width"] for frame in frames)}


def audit_folding_utility(task, seed, run, *, body_centerlines_local=None,
                          body_centerline_deviation_bounds=None,
                          position_tolerance=1e-6, angle_tolerance=1e-7):
    """Compare initial/final complete x extents; report finite rigid groups.

    Actual supplied polylines use nominal rod radius plus deviation bound.
    Hinge discs and drive discs are included separately at BOTH numerical joint
    anchors. Keep-outs are not manufactured parts and are not counted. Missing
    explicit shape data cannot silently fall back to a different rod shape.
    The default geometry is the same declared anchor-polyline model as search,
    explicitly marked provisional (not manufactured geometry).
    """
    base = {"schema_version": CONTRACT, "status": "UNKNOWN",
            "authority": "FINITE_TRACE_DESIGN_SCREEN_ONLY",
            "continuous_safety": "NOT_EVALUATED", "is_feasible": False,
            "width_definition": "X_MAX_MINUS_X_MIN_TRANSLATION_INVARIANT",
            "scope": "FIXED_AND_MOVING_WINGS_PLUS_RODS_HINGES_DRIVES",
            "geometry_model": "EXPLICIT_POLYLINES_AND_DISC_ENVELOPES" if body_centerlines_local is not None
                              else "DEFAULT_ANCHOR_POLYLINES_PROVISIONAL",
            "reason_codes": []}
    try:
        if run.seed != seed or len(run.samples) < 2:
            raise ValueError("matching seed and complete trace required")
        if not all(isfinite(v) and v > 0 for v in (position_tolerance, angle_tolerance, run.closure_tolerance)):
            raise ValueError("finite positive audit tolerances required")
        parameters = [s.motion_parameter for s in run.samples]
        if (parameters[0] != 0. or parameters[-1] != 1. or
                not all(isfinite(q) for q in parameters) or
                any(b <= a for a, b in zip(parameters, parameters[1:], strict=False))):
            raise ValueError("ordered complete [0,1] trace required")
        if any(not s.solver_success or not isfinite(s.maximum_joint_residual) or
               s.maximum_joint_residual > run.closure_tolerance for s in run.samples):
            raise ValueError("numerically closed trace required")
        target = task["fold_requirement"]["target_angle_deg"]
        achieved = degrees(run.samples[-1].moving_pose.angle_rad-run.samples[0].moving_pose.angle_rad)
        if type(target) not in (int, float) or not isfinite(target) or not 0 <= target <= 180 or not isfinite(achieved) or abs(achieved-target) > degrees(angle_tolerance):
            raise ValueError("complete trace at requested [0,180] angle required")
        intermediate = set(seed.body_ids)-{"G", "W"}
        if len(set(seed.body_ids)) != len(seed.body_ids) or not {"G", "W"} <= set(seed.body_ids):
            raise ValueError("unique body IDs including G/W required")
        nominal = float(task["link_envelope"]["default_radius"])
        hinge = float(task["link_envelope"]["joint_envelope_radius"])
        motor = float(task["link_envelope"]["actuator_envelope_radius"])
        if not all(isfinite(r) and r > 0 for r in (nominal, hinge, motor)):
            raise ValueError("positive rod/hinge/actuator radii required")
        if body_centerlines_local is None:
            from .highr_motion_screening import _body_links
            _, records = _body_links(seed, {b: BodyPose(0, 0, 0) for b in seed.body_ids}, nominal)
            shapes = {r["body_id"]: r["centerline"] for r in records}
        else:
            shapes = dict(body_centerlines_local)
        bounds = {} if body_centerline_deviation_bounds is None else dict(body_centerline_deviation_bounds)
        if set(shapes) != intermediate or set(bounds)-intermediate:
            raise ValueError("complete explicit intermediate shapes required")
        for body, points in shapes.items():
            if len(points) < 2 or any(len(p) != 2 or not all(map(isfinite, p)) for p in points):
                raise ValueError("finite polyline points required")
            if not isfinite(bounds.get(body, 0)) or bounds.get(body, 0) < 0:
                raise ValueError("nonnegative finite deviation bound required")
        polygons = []
        for key in ("fixed_wing", "moving_wing"):
            geometry = task[key]["geometry"]
            points = geometry["vertices"]
            if geometry["type"] != "POLYGON" or len(points) < 3 or any(len(p) != 2 or not all(map(isfinite, p)) for p in points):
                raise ValueError("finite wing polygons required")
            polygons.append(points)
        drives = set(getattr(run, "drive_joint_ids", getattr(run, "active_joint_ids", ())))
        if not drives or not drives <= {j.joint_id for j in seed.joints}:
            raise ValueError("explicit drive joint IDs required")
        frames, trace = [], []
        for sample in run.samples:
            poses = {"G": BodyPose(0, 0, 0), "W": sample.moving_pose, **dict(sample.intermediate_poses)}
            if set(dict(sample.intermediate_poses)) != intermediate or any(
                not all(map(isfinite, (p.x, p.y, p.angle_rad))) for p in poses.values()
            ):
                raise ValueError("complete finite body poses required")
            trace.append(poses)
            wing_points = [(p[0], 0.) for p in polygons[0]] + [(_point(poses["W"], p)[0], 0.) for p in polygons[1]]
            all_points = list(wing_points)
            for body, points in shapes.items():
                radius = nominal + bounds.get(body, 0.)
                all_points.extend((_point(poses[body], p)[0], radius) for p in points)
            for joint in seed.joints:
                radius = max(hinge, motor if joint.joint_id in drives else 0.)
                for body, anchor in ((joint.body_i, joint.local_anchor_i), (joint.body_j, joint.local_anchor_j)):
                    if len(anchor) != 2 or not all(map(isfinite, anchor)):
                        raise ValueError("finite hardware anchors required")
                    all_points.append((_point(poses[body], anchor)[0], radius))
            frames.append({"motion_parameter": sample.motion_parameter,
                           "wing": _span(wing_points), "assembly": _span(all_points)})

        def locked(a, b):
            x0, y0, theta0 = _relative(trace[0][a], trace[0][b])
            return all(hypot(x-x0, y-y0) <= position_tolerance and abs(_angle(theta-theta0)) <= angle_tolerance
                       for x, y, theta in (_relative(p[a], p[b]) for p in trace))

        stationary = sorted(b for b in intermediate if locked("G", b))
        carried = sorted(b for b in intermediate if locked("W", b))
        # Merge only connected, observed rigid pairs, plus ground/wing-carried
        # members. This is not a generic rigidity proof of the topology.
        parent = {b: b for b in seed.body_ids}
        def find(b):
            while parent[b] != b:
                b = parent[b]
            return b
        for a, b in ([("G", b) for b in stationary] + [("W", b) for b in carried] +
                     [(j.body_i, j.body_j) for j in seed.joints if locked(j.body_i, j.body_j)]):
            parent[find(b)] = find(a)
        groups = {}
        for body in seed.body_ids:
            groups.setdefault(find(body), []).append(body)
        effective = [sorted(g) for g in groups.values() if not {"G", "W"}.intersection(g)]
        active_joints = []
        for j in seed.joints:
            relative_angles = [p[j.body_j].angle_rad-p[j.body_i].angle_rad for p in trace]
            if any(abs(_angle(a-relative_angles[0])) > angle_tolerance for a in relative_angles):
                active_joints.append(j.joint_id)
        scope = task["mechanism_scope"]["link_count"]
        minimum, maximum = scope["minimum"], scope["maximum"]
        if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
            raise ValueError("valid effective link-count bounds required")
        activity = {"nominal_intermediate_count": len(intermediate),
                    "moving_body_ids_observed": sorted(intermediate-set(stationary)),
                    "stationary_body_ids": stationary, "wing_carried_body_ids": carried,
                    "rigid_groups_observed": sorted(sorted(g) for g in groups.values()),
                    "effective_intermediate_groups_observed": sorted(effective),
                    "effective_intermediate_count_observed": len(effective),
                    "active_joint_ids": active_joints, "active_joint_count": len(active_joints),
                    "position_tolerance": position_tolerance, "angle_tolerance_rad": angle_tolerance,
                    "continuous_rigidity_proof": "NOT_PROVEN",
                    "status": "PASS" if minimum <= len(effective) <= maximum else "FAIL"}
        span, wings = _ratio(frames, "assembly"), _ratio(frames, "wing")
        initial_only = task["fold_requirement"]["target_angle_deg"] == 0
        reasons = []
        if not initial_only:
            if span["status"] != "PASS":
                reasons.append("FOLDED_X_SPAN_RATIO_NOT_STRICTLY_LESS_THAN_ONE")
            if activity["status"] != "PASS":
                reasons.append("EFFECTIVE_INTERMEDIATE_LINK_COUNT_OUT_OF_SCOPE")
        return {**base, "status": "NOT_APPLICABLE_INITIAL_ONLY" if initial_only else "FAIL" if reasons else "PASS",
                "x_span": span, "wing_x_span": wings, "activity": activity,
                "frames": frames, "reason_codes": reasons}
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        return {**base, "reason_codes": ["UTILITY_INPUT_INVALID:" + str(error)]}
