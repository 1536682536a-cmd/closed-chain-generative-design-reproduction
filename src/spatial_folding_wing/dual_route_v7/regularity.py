"""Independent closure-coordinate diagnostics, including bracketed singularities."""
import math
import numpy as np
from spatial_folding_wing.general.highr_dimensional import DimensionalJoint
from spatial_folding_wing.general.analytic_closure import closure_jacobian
from spatial_folding_wing.general.mechanism_generated import _closure_residual_vector,_poses_for_values
from .proposal import ProposalScore
from .kinematics import SeparatedSixbar,cross


def closure_audit(adapter,built,task):
    initial=built['frames'][0]['joints']
    ports=[]
    for a,b in adapter.pairs:
        common=set(adapter.owner_joints[a]) & set(adapter.owner_joints[b])
        if len(common)!=1:raise ValueError('Independent audit requires one declared R joint per body pair')
        ja=next(iter(common));anchor=tuple(initial[ja])
        ports.append(DimensionalJoint(ja,a,b,anchor,'INDEPENDENT_FRAME_AUDIT',anchor,anchor))
    ports=tuple(ports)
    intermediate=tuple(o for o in adapter.bodies if o not in ('G','W'))
    length=max(task['aircraft']['LG']+task['aircraft']['LW'],task['aircraft']['H'])
    scales=np.full(2+3*len(intermediate),length);scales[4::3]=1
    rows=[];maximum=0.
    for f in built['frames']:
        W=np.asarray(f['poses']['W'][1]);values=list(W)
        for owner in intermediate:
            R,T=f['poses'][owner];values.extend([*T,math.atan2(R[1][0],R[0][0])])
        x=np.asarray(values);J=closure_jacobian(ports,intermediate,x)*scales[None,:]/length
        residual=np.max(np.abs(_closure_residual_vector(ports,_poses_for_values(intermediate,x,math.radians(f['angle_deg'])))))
        maximum=max(maximum,float(residual))
        sign,logdet=np.linalg.slogdet(J)
        rows.append({'angle_deg':f['angle_deg'],'minimum_singular_value':float(np.linalg.svd(J,compute_uv=False).min()),
                     'determinant_sign':int(sign),'log_absolute_determinant':float(logdet) if np.isfinite(logdet) else None})
    brackets=[[a['angle_deg'],b['angle_deg']] for a,b in zip(rows,rows[1:]) if a['determinant_sign']!=b['determinant_sign']]
    minimum=min(r['minimum_singular_value'] for r in rows)
    status='PASSED_SAMPLED_AND_NO_DETECTED_SIGN_CHANGE'
    if brackets:status='UNKNOWN_SINGULAR_CROSSING_BRACKET'
    if minimum<task['sampling']['singularity_floor']:status='UNKNOWN_SAMPLED_OUTPUT_COORDINATE_SINGULARITY'
    if maximum>task['sampling']['closure_tolerance_mm']:status='UNKNOWN_INDEPENDENT_CLOSURE_RESIDUAL'
    return {'status':status,'max_independent_residual_mm':maximum,'minimum_scaled_singular_value':minimum,
            'singular_sign_change_brackets_deg':brackets,'rows':rows,
            'scope':'Exact derivatives at saved samples and determinant sign-change diagnosis; not a continuous-motion certificate'}


class RegularProposalScore(ProposalScore):
    def __call__(self,x):
        value,reason=super().__call__(x)
        if isinstance(self.adapter,SeparatedSixbar) and reason=='SPARSE_SAT_PROPOSAL_ONLY':
            joints,_,_,_=self.adapter.motion(self.spec(x),self.angles)
            g=joints['J2']-joints['J1'];u=joints['J3']-joints['J1']
            signed=cross(g,u)/(np.linalg.norm(g,axis=1)*np.linalg.norm(u,axis=1))
            reserve=float(np.min(signed*(1 if signed[0]>0 else -1)))
            # This only prioritizes branches without a detected first-loop toggle.
            value=min(value,100*reserve-1e-4)
        return value,reason
