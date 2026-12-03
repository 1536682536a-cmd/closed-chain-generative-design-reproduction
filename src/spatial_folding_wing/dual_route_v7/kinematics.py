"""Closed-form output-coordinate proposals; no root stitching or new R joints."""
import math
import numpy as np

from spatial_folding_wing.dual_route_v3.adapters import Fourbar
from spatial_folding_wing.dual_route_v3.model import pose_angles, rotation
from spatial_folding_wing.dual_route_v6.adapters import material, mounts, registry as old_registry
from spatial_folding_wing.dual_route_v6_ports.support import audit


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def rotations(angles):
    r=np.deg2rad(angles); c,s=np.cos(r),np.sin(r)
    return np.stack((c,-s,s,c),axis=-1).reshape(-1,2,2)


def circle_track(first, second, r0, r1, sign):
    """Same non-tangent circle root for the entire requested angle sequence."""
    first,second=np.asarray(first),np.asarray(second)
    delta=second-first; d=np.linalg.norm(delta,axis=-1)
    reserve=np.minimum(d-abs(r0-r1),r0+r1-d)
    if np.min(reserve)<=1e-8 or sign not in (-1,1):
        raise ValueError("UNKNOWN_OUTPUT_COORDINATE_CIRCLE_DOMAIN")
    unit=delta/d[...,None]
    along=(r0*r0-r1*r1+d*d)/(2*d)
    height=np.sqrt(np.maximum(0,r0*r0-along*along))
    point=first+along[...,None]*unit+sign*height[...,None]*np.stack((-unit[...,1],unit[...,0]),axis=-1)
    sine=height*d/(r0*r1)
    return point,sine


def fourbar_arrays(points, angles):
    A,B,C,D=np.asarray(points,dtype=float)
    R=rotations(angles); d=C-B
    center=D-np.einsum('nij,j->ni',R,d)
    determinant=cross(center[0]-A,B-A)
    if abs(determinant)<1e-8:
        raise ValueError("UNKNOWN_INITIAL_OUTPUT_COORDINATE_SINGULARITY")
    sign=1 if determinant>0 else -1
    b,sine=circle_track(A,center,np.linalg.norm(B-A),np.linalg.norm(C-D),sign)
    c=b+np.einsum('nij,j->ni',R,d)
    if np.linalg.norm(b[0]-B)>1e-6:
        raise ValueError("UNKNOWN_INITIAL_ASSEMBLY_MISMATCH")
    initial=np.arctan2((B-A)[1],(B-A)[0])
    input_angles=np.rad2deg(np.unwrap(np.arctan2((b-A)[:,1],(b-A)[:,0]))-initial)
    output_angles=np.rad2deg(np.unwrap(np.arctan2((c-D)[:,1],(c-D)[:,0]))-math.atan2((C-D)[1],(C-D)[0]))
    return {'A':np.broadcast_to(A,b.shape),'B':b,'C':c,'D':np.broadcast_to(D,b.shape)},R,b-np.einsum('nij,j->ni',R,B),sine,input_angles,output_angles,sign


def mirror_assembly(points):
    """Other initial closure with the same four lengths and coupler direction."""
    A,B,C,D=np.asarray(points,dtype=float); d=C-B
    center=D-d
    sign=1 if cross(center-A,B-A)>0 else -1
    other,_=circle_track(A,np.asarray([center]),np.linalg.norm(B-A),np.linalg.norm(C-D),-sign)
    return np.array([A,other[0],other[0]+d,D])


class OutputFourbar(Fourbar):
    family='coupler_fourbar_output_v7'

    def motion(self,spec,angles):
        p=np.array([spec['joints'][j] for j in ('A','B','C','D')])
        q,R,T,sine,inputs,outputs,sign=fourbar_arrays(p,angles)
        A,B,C,D=p
        poses={'G':(np.broadcast_to(np.eye(2),R.shape),np.zeros_like(T)),
               'W':(R,T)}
        for owner,rot,pivot in [('L0',inputs,A),('L1',outputs,D)]:
            matrices=rotations(rot)
            poses[owner]=(matrices,pivot-np.einsum('nij,j->ni',matrices,pivot))
        return q,poses,sine,{'assembly_sign':sign,'input_angles_deg':inputs.tolist(),
            'input_direction_changes':int(np.count_nonzero(np.diff(np.sign(np.diff(inputs)))!=0)),
            'drive_scope':'Output angle is a computational coordinate; no monotone physical input requirement was supplied.'}

    def build(self,environment,spec):
        return build(self,environment,spec)


class SeparatedSixbar:
    """Constructive parallelogram subfamily of the separated-ternary graph.

    The W-L3 dyad closes against parallel rotating L0/L1. Its relative angles
    are solved analytically for each prescribed W angle, on one initial root.
    """
    family='sixbar_separated_constructive_v7'

    def __init__(self):
        old=old_registry()['sixbar_separated_ternaries']
        self.bodies,self.pairs,self.owner_joints=old.bodies,old.pairs,old.owner_joints

    def motion(self,spec,angles):
        A,D,U,E,H,F=np.array(spec['construction_points_mm'],dtype=float)
        u=U-A; v=E-A; w=F-D; h=w-v; d=H-E; g=D-A
        R=rotations(angles); q=g-np.einsum('nij,j->ni',R,d)
        l=np.linalg.norm(F-H); nh=np.linalg.norm(h); nq=np.linalg.norm(q,axis=1)
        if min(l,nh,np.min(nq))<=1e-8:
            raise ValueError('UNKNOWN_DEGENERATE_SIXBAR_CONSTRUCTION')
        k=(l*l-nq*nq-nh*nh)/(2*nq*nh)
        if np.max(np.abs(k))>=1-1e-12:
            raise ValueError('UNKNOWN_SIXBAR_DYAD_DOMAIN')
        phase=np.unwrap(np.arctan2(q[:,1],q[:,0]))-math.atan2(h[1],h[0])
        roots=[phase+np.arccos(k),phase-np.arccos(k)]
        idx=min(range(2),key=lambda i:abs(math.atan2(math.sin(roots[i][0]),math.cos(roots[i][0]))))
        theta=roots[idx]-round(roots[idx][0]/(2*math.pi))*2*math.pi
        if abs(theta[0])>1e-7:
            raise ValueError('UNKNOWN_INITIAL_SIXBAR_ASSEMBLY')
        S=rotations(np.rad2deg(theta)); mat=lambda x:np.einsum('nij,j->ni',S,x)
        e=A+mat(v); f=D+mat(w); joint_h=e+np.einsum('nij,j->ni',R,d)
        gamma=np.unwrap(np.arctan2((f-joint_h)[:,1],(f-joint_h)[:,0]))-math.atan2((F-H)[1],(F-H)[0])
        Q=rotations(np.rad2deg(gamma)); z=np.zeros_like(e)
        poses={'G':(np.broadcast_to(np.eye(2),R.shape),z),'W':(R,e-np.einsum('nij,j->ni',R,E)),
               'L0':(S,A-np.einsum('nij,j->ni',S,A)),
               'L1':(S,D-np.einsum('nij,j->ni',S,D)),
               'L2':(np.broadcast_to(np.eye(2),R.shape),mat(u)-u),
               'L3':(Q,joint_h-np.einsum('nij,j->ni',Q,H))}
        joints={'J1':np.broadcast_to(A,e.shape),'J2':np.broadcast_to(D,e.shape),
                'J3':A+mat(u),'J4':D+mat(u),'J5':e,'J6':joint_h,'J7':f}
        # Both four-bar loops must remain transverse in this coordinate.
        s0=np.abs(cross(np.broadcast_to(g,e.shape),mat(u)))/(np.linalg.norm(g)*np.linalg.norm(u))
        s1=np.sqrt(1-k*k)*nq/l
        return joints,poses,np.minimum(s0,s1),{'assembly_root':idx,'construction':'PARALLEL_ARMS_AND_OUTPUT_DYAD','input_angles_deg':np.rad2deg(theta).tolist()}

    def build(self,environment,spec):
        return build(self,environment,spec)


def build(adapter,environment,spec):
    angles=pose_angles(environment.task)
    joints,poses,sine,metadata=adapter.motion(spec,angles)
    if np.min(sine)<environment.task['sampling']['singularity_floor']:
        raise ValueError('UNKNOWN_OUTPUT_COORDINATE_SINGULARITY')
    initial={j:v[0] for j,v in joints.items()}
    frames=[]
    for i,angle in enumerate(angles):
        frame_poses={o:(R[i],T[i]) for o,(R,T) in poses.items()}
        residual=max(np.linalg.norm(frame_poses[o][0]@initial[j]+frame_poses[o][1]-joints[j][i])
                     for o,ports in adapter.owner_joints.items() for j in ports)
        frames.append({'angle_deg':angle,'poses':frame_poses,'joints':{j:v[i] for j,v in joints.items()},
                       'closure_residual_mm':float(residual),'singularity_measure':float(sine[i])})
    members=material(adapter,initial,environment.task['fourbar_section'])
    geometry,_=environment.geometry(spec['cut'])
    built={'members':members,'frames':frames,'skins':[s for s in geometry['objects'] if s['id'].startswith('skin:')],
           'mounts':mounts(adapter,initial),'intrinsic':{'initial_joints':{j:p.tolist() for j,p in initial.items()},
               'members':members,'port_material_contract':environment.task['port_material']},'branch_metadata':metadata}
    material_result=audit(built,adapter.owner_joints,environment.task['port_material'])
    if material_result['status']!='PASSED':
        raise ValueError('INVALID_PORT_MATERIAL:'+material_result['reason'])
    built['port_material_audit']=material_result
    return built


def registry():
    values=[OutputFourbar(),SeparatedSixbar()]
    return {v.family:v for v in values}
