"""Adaptive sampled continuation from either end, using the existing exact Jacobian."""
import math
import time
import numpy as np
from scipy.optimize import least_squares
from spatial_folding_wing.general.highr_dimensional import DimensionalJoint
from spatial_folding_wing.general.mechanism_generated import _poses_for_values,_closure_residual_vector
from spatial_folding_wing.general.analytic_closure import closure_jacobian
from spatial_folding_wing.dual_route_v3.model import rotation,transform
from spatial_folding_wing.dual_route_v12.geometry import rigid_fit

class ClosureUnknown(ValueError):
    def __init__(self,reason,trace,frames=()):
        super().__init__(reason)
        self.trace=trace
        self.frames=list(frames)

def continue_branch(adapter,p,angles,task,initial_poses=None,seconds=15):
    middle=tuple(o for o in adapter.bodies if o not in ('G','W'));ports=[]
    for a,b in adapter.pairs:
        j=next(iter(set(adapter.owner_joints[a])&set(adapter.owner_joints[b])));anchor=tuple(p[j])
        ports.append(DimensionalJoint(j,a,b,anchor,'V12_CONTINUATION',anchor,anchor))
    ports=tuple(ports);length=max(task['aircraft']['H'],task['aircraft']['LG']+task['aircraft']['LW'])
    scale=np.full(2+3*len(middle),float(length));scale[4::3]=1.
    previous=np.zeros(len(scale));current=float(angles[0]);frames=[];trace=[];started=time.perf_counter();prior_sign=None
    if initial_poses is not None:
        previous[:2]=initial_poses['W'][1]
        for i,o in enumerate(middle):
            R,T=initial_poses[o];previous[2+3*i:5+3*i]=[*T,math.atan2(R[1,0],R[0,0])]
    def solve(angle,x):
        fun=lambda v:_closure_residual_vector(ports,_poses_for_values(middle,v,math.radians(angle)))
        jac=lambda v:closure_jacobian(ports,middle,v)
        answer=least_squares(fun,x,jac=jac,method='lm',max_nfev=160,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        residual=float(np.max(np.linalg.norm(fun(answer.x).reshape(-1,2),axis=1)))
        J=jac(answer.x)*scale[None,:]/length;minimum=float(np.linalg.svd(J,compute_uv=False).min());sign=int(np.linalg.slogdet(J)[0])
        step=float(np.max(np.abs((answer.x-x)[4::3]))) if len(x)>2 else 0.
        ok=answer.success and residual<=task['sampling']['closure_tolerance_mm'] and minimum>=task['sampling']['singularity_floor'] and step<=.5
        trace.append({'angle_deg':float(angle),'residual_mm':residual,'minimum_scaled_singular_value':minimum,'determinant_sign':sign,'accepted_step':bool(ok),'solver_nfev':answer.nfev})
        return ok,answer.x,residual,minimum,sign
    def advance(target,depth=0):
        nonlocal previous,current,prior_sign
        if time.perf_counter()-started>seconds:raise ClosureUnknown('UNKNOWN_ADAPTIVE_CLOSURE_TIME_BUDGET',trace,frames)
        ok,x,residual,minimum,sign=solve(target,previous)
        if prior_sign is not None and sign!=prior_sign:ok=False
        if not ok:
            if abs(target-current)<=.0625 or depth>=12:raise ClosureUnknown(f'UNKNOWN_ADAPTIVE_BRANCH_AT_{target:g}_DEG',trace,frames)
            advance((current+target)/2,depth+1);advance(target,depth+1);return
        raw=_poses_for_values(middle,x,math.radians(target));poses={o:(rotation(math.degrees(v.angle_rad)),np.array([v.x,v.y])) for o,v in raw.items()}
        joints={}
        for joint in ports:joints[joint.joint_id]=(transform([joint.local_anchor_i],poses[joint.body_i])[0]+transform([joint.local_anchor_j],poses[joint.body_j])[0])/2
        frames.append({'angle_deg':float(target),'poses':poses,'joints':joints,'closure_residual_mm':residual,'singularity_measure':minimum})
        previous,current,prior_sign=x,float(target),sign
    for angle in angles:advance(float(angle))
    return frames,{'status':'PASSED_ADAPTIVE_SAMPLED_BRANCH','attempts':trace,'inserted_pose_count':len(frames)-len(angles),
        'scope':'Sampled connected output-coordinate continuation; no continuous certificate.'}

def reverse_diagnostic(adapter,p,terminal,task):
    poses={}
    for o,js in adapter.owner_joints.items():poses[o]=rigid_fit([p[j] for j in js],[terminal[j] for j in js])[:2]
    target=task['target_fold_angle_deg'];angles=np.linspace(target,0,int(math.ceil(target/5))+1)
    try:
        frames,audit=continue_branch(adapter,p,angles,task,poses,seconds=10)
        error=max(float(np.linalg.norm(frames[-1]['joints'][j]-p[j])) for j in p)
        return {'status':'RETURNED_TO_DECLARED_INITIAL' if error<1e-5 else 'RETURNED_TO_DIFFERENT_INITIAL_ASSEMBLY',
            'maximum_initial_joint_error_mm':error,'audit':audit,
            'interpretation':'Internal endpoint diagnostic only; a different forward terminal is evaluated against the external angle task.'}
    except ClosureUnknown as error:return {'status':'UNKNOWN_REVERSE_BRANCH','reason':str(error),'trace':error.trace}
