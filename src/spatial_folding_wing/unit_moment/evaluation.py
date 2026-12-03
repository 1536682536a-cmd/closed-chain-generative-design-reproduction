"""Ideal quasi-static unit-couple evaluation on already verified CAD poses.

The load has a fixed sign opposite the prescribed fold, including during any
local output reversal. Point-R velocity equations evaluate a pose, never solve
or certify a motion path. Geometry and performance evidence remain separate.
"""
from __future__ import annotations

import math
import numpy as np

from spatial_folding_wing.dual_route.storage import identity, task_key
from spatial_folding_wing.ideal_planar_v38.model import initial_geometry


def load_contract(task):
    target = float(task['target_fold_angle_deg'])
    if not np.isfinite(target) or target == 0:
        raise ValueError('NONZERO_PRESCRIBED_FOLD_REQUIRED')
    return {
        'schema': 'folding-wing-unit-output-couple/legacy',
        'output_body': 'W', 'reference_body': 'G',
        'magnitude_Nm': 1.0,
        'prescribed_fold_sign': 1 if target > 0 else -1,
        'external_moment_z_Nm': -math.copysign(1.0, target),
        'direction_policy': 'FIXED_OPPOSITE_PRESCRIBED_FOLD_NOT_INSTANTANEOUS_VELOCITY',
        'assumptions': ['IDEAL_QUASISTATIC', 'NO_GRAVITY', 'NO_INERTIA', 'NO_FRICTION'],
        'input_angle': 'UNWRAPPED_ROTATION_SECOND_BODY_MINUS_FIRST_BODY_RAD',
        'evaluation_interval': 'DEPLOYED_TO_FIRST_TARGET_HIT_WITH_DECLARED_ENDPOINT_TOLERANCE',
        'reported_metrics': ['PEAK_ABSOLUTE_INPUT_TORQUE_Nm', 'CUMULATIVE_INPUT_ANGLE_RAD'],
    }


def velocity_ratio(adapter, initial, poses, drive_pair):
    """Return dtheta/dphi from instantaneous point-R constraints.

    Unknowns are centroid translations / length scale and body angular rates
    per unit relative input angle. Scaling keeps numerical checks independent
    of the choice mm/m; it adds no physical constraint to the mechanism.
    """
    bodies = [b for b in adapter.bodies if b != 'G']
    slot = {b: 3*i for i, b in enumerate(bodies)}
    points = np.asarray(list(initial.values()), float)
    scale = float(np.max(np.linalg.norm(points[:, None]-points[None, :], axis=2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('INVALID_GEOMETRY_SCALE')
    centers = {b: np.mean([initial[j] for j in adapter.owner_joints[b]], axis=0) for b in bodies}
    rows = []; rhs = []
    for a, b in adapter.pairs:
        common = set(adapter.owner_joints[a]) & set(adapter.owner_joints[b])
        if len(common) != 1:
            raise ValueError('ONE_POINT_R_PER_BODY_PAIR_REQUIRED')
        joint = next(iter(common)); block = np.zeros((2, 3*len(bodies)))
        for owner, sign in ((a, 1.), (b, -1.)):
            if owner == 'G': continue
            i = slot[owner]
            radius = np.asarray(poses[owner][0]) @ (np.asarray(initial[joint])-centers[owner]) / scale
            block[:, i:i+2] += sign*np.eye(2)
            block[:, i+2] += sign*np.array([-radius[1], radius[0]])
        rows.extend(block); rhs.extend([0., 0.])
    drive = np.zeros(3*len(bodies))
    for body, sign in zip(drive_pair, (-1., 1.)):
        if body != 'G': drive[slot[body]+2] += sign
    if not np.any(drive): raise ValueError('INVALID_DRIVE_PAIR')
    rows.append(drive); rhs.append(1.)
    matrix = np.asarray(rows); rhs = np.asarray(rhs)
    solution, _, rank, singular = np.linalg.lstsq(matrix, rhs, rcond=None)
    residual = float(np.max(np.abs(matrix@solution-rhs)))
    if rank < matrix.shape[1] or residual > 1e-8:
        raise ValueError('VELOCITY_EVALUATION_UNRESOLVED')
    return float(solution[slot['W']+2]), residual, float(singular[0]/singular[-1])


def angle_series(frames, pair):
    def angle(body):
        return np.unwrap([math.atan2(f['poses'][body][0][1][0], f['poses'][body][0][0][0]) for f in frames])
    result = angle(pair[1])-angle(pair[0])
    return result-result[0]


def first_target_prefix(theta, target, endpoint_tolerance_rad):
    sign = math.copysign(1., target)
    reached = np.flatnonzero(sign*(theta-target) >= 0)
    if len(reached):
        stop = int(reached[0])
        # Interior overshoot requires an actual endpoint check, not an invented
        # interpolated CAD geometry. Existing accepted records end at target.
        if abs(theta[stop]-target) > endpoint_tolerance_rad:
            raise ValueError('FIRST_TARGET_ENDPOINT_REQUIRES_CAD_RECHECK')
        return stop+1
    if abs(theta[-1]-target) <= endpoint_tolerance_rad:
        return len(theta)
    raise ValueError('TARGET_NOT_REACHED_WITHIN_ENDPOINT_TOLERANCE')


def evaluate(task, spec, frames, drive_pair, endpoint_tolerance_deg=1e-5):
    if len(frames) < 3: raise ValueError('THREE_CAD_POSES_REQUIRED')
    contract = load_contract(task)
    adapter, built = initial_geometry(task, spec)
    if tuple(drive_pair) not in map(tuple, adapter.pairs) and tuple(reversed(drive_pair)) not in map(tuple, adapter.pairs):
        raise ValueError('DRIVE_MUST_BE_ACTUAL_R_JOINT')
    theta = angle_series(frames, ['G', 'W']); phi = angle_series(frames, drive_pair)
    stop = first_target_prefix(theta, math.radians(task['target_fold_angle_deg']), math.radians(endpoint_tolerance_deg))
    theta = theta[:stop]; phi = phi[:stop]; frames = frames[:stop]
    delta = np.diff(phi)
    if np.any(np.abs(delta) < 1e-12): raise ValueError('UNRESOLVED_INPUT_INCREMENT')
    # Current CAD interface is a single, uniform, one-way prescribed R scan.
    # Reject repeated/reversing input as needing separate piecewise evaluation.
    if np.any(delta*delta[0] <= 0): raise ValueError('PIECEWISE_INPUT_EVALUATION_REQUIRED')
    rates = [velocity_ratio(adapter, built['initial_joints'], f['poses'], drive_pair) for f in frames]
    ratio = np.asarray([r[0] for r in rates]); fd = np.gradient(theta, phi, edge_order=2)
    external = contract['external_moment_z_Nm']; signed = -external*ratio
    torque = np.abs(signed); peak = int(np.argmax(torque)); travel = float(np.sum(np.abs(delta)))
    work = float(np.sum(.5*(signed[1:]+signed[:-1])*delta))
    expected = float(-external*(theta[-1]-theta[0]))
    rows = [{'pose_index':i, 'input_deg':math.degrees(float(phi[i])), 'fold_deg':math.degrees(float(theta[i])),
             'dtheta_dphi':float(ratio[i]), 'finite_difference_ratio':float(fd[i]),
             'signed_input_torque_Nm':float(signed[i]), 'input_torque_magnitude_Nm':float(torque[i]),
             'input_work_sign':int(np.sign(signed[i]*delta[min(i, len(delta)-1)]))} for i in range(len(frames))]
    interface = 'GROUNDED_R' if 'G' in drive_pair else 'FLOATING_R_LOCAL_ONLY'
    key = identity({'geometry_task_key':task_key(task), 'load':contract, 'interface':interface})
    return {'schema':'folding-wing-unit-moment-evaluation/legacy', 'geometry_task_key':task_key(task),
            'performance_task_key':key, 'load_contract':contract, 'drive_pair':list(drive_pair), 'drive_interface':interface,
            'pose_count':len(frames), 'fold_endpoint_deg':math.degrees(float(theta[-1])),
            'peak_input_torque_Nm':float(torque[peak]), 'peak_pose_index':peak,
            'peak_input_deg':math.degrees(float(phi[peak])), 'peak_fold_deg':math.degrees(float(theta[peak])),
            'cumulative_input_travel_rad':travel, 'cumulative_input_travel_deg':math.degrees(travel),
            'output_reverse_increment_count':int(np.sum(np.diff(theta)*contract['prescribed_fold_sign'] < -1e-10)),
            'signed_input_work_J':work, 'load_potential_increase_J':expected,
            'work_balance_relative_error':abs(work-expected)/max(abs(expected), 1e-12),
            'max_velocity_equation_residual':max(r[1] for r in rates),
            'max_scaled_velocity_matrix_condition':max(r[2] for r in rates),
            'finite_difference_max_abs_error':float(np.max(np.abs(fd-ratio))),
            'finite_difference_rms_error':float(np.sqrt(np.mean((fd-ratio)**2))),
            'scope':'Ideal unit-couple sampled kinematic transmission; peak remains grid-dependent until refinement. Geometry acceptance inherited separately.'}, rows


def pareto_flags(records):
    """Point estimates only; group by exact physical task, load and interface."""
    flags = {}
    for a in records:
        compatible = [b for b in records if b['performance_task_key']==a['performance_task_key']]
        x = (a['peak_input_torque_Nm'], a['cumulative_input_travel_rad'])
        dominates = lambda y: all(u <= v for u,v in zip(y,x)) and any(u < v for u,v in zip(y,x))
        flags[a['case_id']] = not any(dominates((b['peak_input_torque_Nm'],b['cumulative_input_travel_rad'])) for b in compatible)
    return flags
