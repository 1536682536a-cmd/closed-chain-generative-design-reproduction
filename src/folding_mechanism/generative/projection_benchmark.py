"""Compare placement precisions on the identical proposed terminal guide."""
from contextlib import ExitStack
import math
import time
from unittest.mock import patch

import numpy as np

from folding_mechanism.physics import corpus as physics
from .candidate_runtime import record_for
from . import guided_closure
from .guided_closure import ANCHORS, CUT, moving_links, solve_guide

METHODS = ("raw", "fp32_svd", "no_barrier_ls", "fp64_barrier")
_ORIG_SVD = np.linalg.svd
_ORIG_SOLVE_GUIDED_CLOSURE = physics.constructor.solve_guided_closure
_BYPASS_CLOSURE_TOL_MM = 1.e6


def _svd_fp32(a, full_matrices=True, compute_uv=True, hermitian=False):
    result = _ORIG_SVD(np.asarray(a, dtype=np.float32), full_matrices=full_matrices,
                       compute_uv=compute_uv, hermitian=hermitian)
    if not compute_uv:
        return result.astype(np.float64)
    u, s, vh = result
    threshold = max(a.shape) * np.finfo(np.float32).eps * s[0]
    return u.astype(np.float64), np.where(s > threshold, s.astype(np.float64), 0.0), vh.astype(np.float64)


def _solve_guided_closure_relaxed(task, *args, **kwargs):
    relaxed = {**task, "sampling": {**task["sampling"], "closure_tolerance_mm": _BYPASS_CLOSURE_TOL_MM}}
    return _ORIG_SOLVE_GUIDED_CLOSURE(relaxed, *args, **kwargs)


def geometry(task, row, vector):
    constructor=physics.constructor
    height=row["H"]
    angle=task["target_fold_angle_deg"]
    cut={"x0_mm":float(np.clip(height*vector[CUT.start],*task["cut_bounds"]["x0_mm"])),
         "s":float(np.clip(vector[CUT.start+1],*task["cut_bounds"]["s"]))}
    graph={"body_ids":row["bodies"],"joint_pairs":row["pairs"]}
    rotation=constructor.rotation
    poses={"G":np.eye(2),"W":rotation(math.radians(angle))}
    poses.update((b,rotation(math.pi*q)) for b,q in zip(moving_links(row["bodies"]),vector[2:CUT.start]))
    terminal=height*np.asarray(vector[:2])
    anchors=height*vector[ANCHORS:ANCHORS+2*row["joint_count"]].reshape(-1,2)
    from .graph_records import ORIGIN
    anchors=anchors+ORIGIN
    domain=constructor.installation_domain(task,cut)
    scale=domain["scale_mm"]
    lhs,rhs,_=constructor._linear_closure(graph,[(poses,{"G":np.zeros(2),"W":terminal})],scale)
    return graph,cut,anchors,domain,poses,terminal,scale,lhs,rhs


def residual(lhs, rhs, x, scale):
    return float(np.linalg.norm((lhs@x-rhs).reshape(-1,2),axis=1).max()*scale)


def raw_anchor_record(task,row,cut,anchors,domain,poses,lhs,rhs,scale):
    aircraft=task["aircraft"]
    ratio=aircraft["r"]
    cosine=(1-ratio**2)/(1+ratio**2)
    sine=2*ratio/(1+ratio**2)
    y0=150.
    x=np.clip(anchors[:,0],-aircraft["LG"],aircraft["LW"])
    normal=(anchors[:,1]-y0)*cosine-x*sine
    low=aircraft["lower_normal_level"]
    y=y0+(np.clip(normal,low,low+aircraft["H"])+x*sine)/cosine
    points=np.column_stack((x,y))
    point=points.ravel()/scale
    free,*_=np.linalg.lstsq(lhs[:,len(point):],rhs-lhs[:,:len(point)]@point,rcond=None)
    return np.r_[point,free]


def direction_record(task,row,poses,cut,points):
    body=next(b for b in row["drive_pair"] if b!="G")
    r=poses[body]
    principal=math.degrees(math.atan2(r[1,0],r[0,0]))
    delta=principal+360.*round((row["delta_deg"]-principal)/360.)
    return record_for(row,{"cut":cut,"initial_joints":points.tolist(),"delta_deg":delta},task=task) if delta else None


def attempt(task,row,vector,method):
    start=time.perf_counter()
    graph,cut,anchors,domain,poses,terminal,scale,lhs,rhs=geometry(task,row,vector)
    raw=raw_anchor_record(task,row,cut,anchors,domain,poses,lhs,rhs,scale)
    before=residual(lhs,rhs,raw,scale)
    n=anchors.size
    value=after=shift=None
    if method in ("fp64_barrier", "fp32_svd"):
        with ExitStack() as stack:
            if method == "fp32_svd":
                stack.enter_context(patch.object(np.linalg, "svd", _svd_fp32))
                stack.enter_context(patch.object(physics.constructor, "solve_guided_closure", _solve_guided_closure_relaxed))
                stack.enter_context(patch.object(guided_closure, "CLOSURE_TOLERANCE_MM", _BYPASS_CLOSURE_TOL_MM))
            value = solve_guide(task, row, vector, direct=False)
        if value is not None:
            after = value["closure_residual_mm"]
            shift = float(np.linalg.norm(np.asarray(value["spec"]["joint_positions_mm"]) - anchors, axis=1).mean())
    else:
        selected = None
        if method == "raw":
            selected = raw
        elif method == "no_barrier_ls":
            regularizer = np.eye(len(raw))[:n]
            selected, *_ = np.linalg.lstsq(
                np.vstack((lhs, 1.e-3 * regularizer)),
                np.r_[rhs, 1.e-3 * anchors.ravel() / scale],
                rcond=None,
            )
        else:
            raise ValueError(method)
        if selected is not None:
            after = residual(lhs, rhs, selected, scale)
            points = scale * selected[:n].reshape(-1, 2)
            shift = float(np.linalg.norm(points - anchors, axis=1).mean())
            value = direction_record(task, row, poses, cut, points)
    closed=bool(value is not None and after is not None and after<=1.e-12)
    return value,{"pre_residual_mm":before,"post_residual_mm":after,"shift_mm":shift,
                  "strict_closure":closed,"placement_s":time.perf_counter()-start,
                  "output":value is not None}
