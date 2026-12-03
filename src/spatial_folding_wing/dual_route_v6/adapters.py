"""Finite material adapters using existing analytic and generic closure kernels."""
import math
import time
import numpy as np
from scipy.optimize import least_squares

from spatial_folding_wing.dual_route_v3 import adapters as inherited
from spatial_folding_wing.dual_route_v3.model import number,pose_angles,rotation,transform
from spatial_folding_wing.general.highr_dimensional import DimensionalJoint
from spatial_folding_wing.general.mechanism_generated import _poses_for_values,_closure_residual_vector
from spatial_folding_wing.general.analytic_closure import closure_jacobian

I=np.eye(2)
ZERO=np.zeros(2)


def material(adapter,joints,section):
    members=[]
    for owner,ports in adapter.owner_joints.items():
        # A minimum spanning tree is one rigid material body, not extra joints.
        groups={j:{j} for j in ports}
        edges=sorted((float(np.linalg.norm(joints[a]-joints[b])),a,b)
                     for i,a in enumerate(ports) for b in ports[i+1:])
        index=0
        for _,a,b in edges:
            if groups[a] is groups[b]:
                continue
            merged=groups[a]|groups[b]
            for j in merged:
                groups[j]=merged
            members.append(inherited.capsule(f"body:{owner}:{index}",owner,joints[a],joints[b],section["rod_radius_mm"]))
            index+=1
        for j in ports:
            members.append(inherited.capsule(f"endeye:{owner}:{j}",owner,joints[j],joints[j],section["eye_radius_mm"]))
    return members


def mounts(adapter,joints):
    return [{"owner":owner,"joint":j,"point":joints[j].tolist()}
            for owner in ("G","W") for j in adapter.owner_joints[owner]]


class SingleHinge:
    family="single_hinge"
    bodies=("G","W")
    pairs=(("G","W"),)
    owner_joints={"G":["J1"],"W":["J1"]}

    def build(self,environment,spec):
        point=np.asarray(spec["hinge_mm"],dtype=float)
        joints={"J1":point}
        frames=[]
        for angle in pose_angles(environment.task):
            R=rotation(angle)
            frames.append({"angle_deg":angle,"poses":{"G":(I,ZERO),"W":(R,point-R@point)},
                "joints":joints,"closure_residual_mm":0.,"singularity_measure":1.})
        members=material(self,joints,environment.task["fourbar_section"])
        geometry,_=environment.geometry(spec["cut"])
        return {"members":members,"intrinsic":{"hinge_mm":point.tolist(),"members":members},
            "frames":frames,"skins":[o for o in geometry["objects"] if o["id"].startswith("skin:")],
            "mounts":mounts(self,joints)}


class GenericLinkage:
    def __init__(self,family,bodies,pairs):
        self.family,self.bodies,self.pairs=family,tuple(bodies),tuple(pairs)
        self.owner_joints={o:[] for o in bodies}
        for i,(a,b) in enumerate(pairs,1):
            for o in (a,b):
                self.owner_joints[o].append(f"J{i}")

    def build(self,environment,spec):
        positions={f"J{i}":np.asarray(p,dtype=float) for i,p in enumerate(spec["joint_positions_mm"],1)}
        if len(positions)!=len(self.pairs) or any(p.shape!=(2,) or not np.isfinite(p).all() for p in positions.values()):
            raise ValueError("Finite initial joint positions required")
        joints=tuple(DimensionalJoint(f"J{i}",a,b,tuple(positions[f"J{i}"]),"DECLARED_PORT",
                                     tuple(positions[f"J{i}"]),tuple(positions[f"J{i}"]))
                     for i,(a,b) in enumerate(self.pairs,1))
        intermediate=tuple(o for o in self.bodies if o not in {"G","W"})
        previous=np.zeros(2+3*len(intermediate))
        if 2*len(joints)!=len(previous):
            raise ValueError("Current generic adapter requires one generic DOF")
        frames=[]
        started=time.perf_counter()
        task=environment.task
        length=max(task["aircraft"]["LG"]+task["aircraft"]["LW"],task["aircraft"]["H"])
        for angle in pose_angles(task):
            if time.perf_counter()-started>spec.get("closure_seconds",20):
                raise ValueError("UNKNOWN_CLOSURE_TIME_BUDGET")
            radians=math.radians(angle)
            residual=lambda x:_closure_residual_vector(joints,_poses_for_values(intermediate,x,radians))
            jac=lambda x:closure_jacobian(joints,intermediate,x)
            solution=least_squares(residual,previous,jac=jac,method="lm",max_nfev=spec.get("maximum_nfev",120),
                                   ftol=1e-11,xtol=1e-11,gtol=1e-11)
            maximum=float(np.linalg.norm(residual(solution.x).reshape(-1,2),axis=1).max())
            if not solution.success or maximum>task["sampling"]["closure_tolerance_mm"]:
                raise ValueError(f"UNKNOWN_FINITE_CLOSURE_AT_{angle:g}_DEG")
            scales=np.ones(len(previous))*length
            scales[4::3]=1.
            scaled=jac(solution.x)*scales[None,:]/length
            minimum=float(np.linalg.svd(scaled,compute_uv=False).min())
            if minimum<task["sampling"]["singularity_floor"]:
                raise ValueError(f"UNKNOWN_SINGULAR_CLOSURE_AT_{angle:g}_DEG")
            if frames and (np.max(np.abs((solution.x-previous)[4::3]))>.5 or
                           np.max(np.abs(solution.x-previous))>length*.5):
                raise ValueError("UNKNOWN_NUMERICAL_BRANCH_STEP")
            poses_raw=_poses_for_values(intermediate,solution.x,radians)
            poses={o:(rotation(math.degrees(p.angle_rad)),np.array([p.x,p.y])) for o,p in poses_raw.items()}
            current={}
            for joint in joints:
                current[joint.joint_id]=(transform([joint.local_anchor_i],poses[joint.body_i])[0]
                    +transform([joint.local_anchor_j],poses[joint.body_j])[0])/2
            frames.append({"angle_deg":angle,"poses":poses,"joints":current,
                "closure_residual_mm":maximum,"singularity_measure":minimum,"solver_nfev":solution.nfev})
            previous=solution.x
        members=material(self,positions,task["fourbar_section"])
        geometry,_=environment.geometry(spec["cut"])
        return {"members":members,"intrinsic":{"initial_joints":{j:p.tolist() for j,p in positions.items()},"members":members},
            "frames":frames,"skins":[o for o in geometry["objects"] if o["id"].startswith("skin:")],
            "mounts":mounts(self,positions)}


def registry():
    six=("G","W","L0","L1","L2","L3")
    types=[SingleHinge(),inherited.Fourbar(),inherited.DoubleParallelogram(),
        GenericLinkage("ground_wing_fourbar",("G","W","L0","L1"),
            (("G","W"),("G","L0"),("L0","L1"),("L1","W"))),
        GenericLinkage("sixbar_separated_ternaries",six,
            (("G","L0"),("G","L1"),("L0","L2"),("L2","L1"),("L0","W"),("W","L3"),("L3","L1"))),
        GenericLinkage("sixbar_ground_ternary",six,
            (("G","L0"),("G","L1"),("G","L2"),("L0","L3"),("L0","W"),("L1","L3"),("L2","W")))]
    return {a.family:a for a in types}
