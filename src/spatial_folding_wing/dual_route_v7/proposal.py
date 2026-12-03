"""Cheap conservative-direction scores only; final acceptance uses the old checker.

SAT separations are lower bounds on Euclidean separation. Interpolated skins
and sparse poses guide proposals and never establish task infeasibility.
"""
import numpy as np
from scipy.spatial import ConvexHull
from spatial_folding_wing.dual_route_v3.model import number
from spatial_folding_wing.dual_route_v6.adapters import material
from .kinematics import OutputFourbar,SeparatedSixbar,rotations


def axes(poly):
    e=np.roll(poly,-1,axis=-2)-poly
    n=np.stack((-e[...,1],e[...,0]),axis=-1)
    return n/np.maximum(1e-20,np.linalg.norm(n,axis=-1))[...,None]


def separation(a,b,normal):
    # pose, vertex, xy; each shape uses the supplied unit axes.
    x=np.einsum('pvi,pai->pva',a,normal)
    y=np.einsum('pvi,pai->pva',b,normal)
    return np.max(np.maximum(np.min(x,axis=1)-np.max(y,axis=1),
                             np.min(y,axis=1)-np.max(x,axis=1)),axis=1)


class ProposalScore:
    def __init__(self,environment,adapter,step=10):
        self.env,self.adapter=environment,adapter
        target=environment.task['target_angle_deg']
        self.angles=sorted({0.,.01,.1,.5,float(target),*map(float,np.arange(step,target,step))})
        self.I=np.broadcast_to(np.eye(2),(len(self.angles),2,2))
        self.z=np.zeros((len(self.angles),2))
        self.ends=[]
        for x in (-12.,0.):
            g,_=environment.geometry({'x0_mm':x,'s':.075})
            self.ends.append([s for s in g['objects'] if s['id'].startswith('skin:')])
        self.polys=[]
        for lo,hi in zip(*self.ends):
            a=np.array([[number(v) for v in p] for p in lo['points']])
            b=np.array([[number(v) for v in p] for p in hi['points']])
            self.polys.append((lo['id'],lo['owner'],a,b))
        pts=np.concatenate([p[2] for p in self.polys]); hull=ConvexHull(pts)
        self.hull=hull.equations

    def spec(self,x):
        if isinstance(self.adapter,OutputFourbar):
            return {'family':self.adapter.family,'joints':{j:p.tolist() for j,p in zip(('A','B','C','D'),np.asarray(x[:-1]).reshape(4,2))},
                    'cut':{'x0_mm':float(x[-1]),'s':.075}}
        return {'family':self.adapter.family,'construction_points_mm':np.asarray(x[:-1]).reshape(6,2).tolist(),
                'cut':{'x0_mm':float(x[-1]),'s':.075}}

    def domain_penalty(self,x):
        p=np.asarray(x[:-1]).reshape(-1,2); R=rotations(self.angles)
        if isinstance(self.adapter,OutputFourbar):
            A,B,C,D=p; q=D-np.einsum('nij,j->ni',R,C-B)-A
            d=np.linalg.norm(q,axis=1); r0=np.linalg.norm(B-A); r1=np.linalg.norm(C-D)
            return float(min(np.min(d-abs(r0-r1)),np.min(r0+r1-d)))
        A,D,U,E,H,F=p; q=D-A-np.einsum('nij,j->ni',R,H-E)
        d=np.linalg.norm(q,axis=1); r0=np.linalg.norm((F-D)-(E-A)); r1=np.linalg.norm(F-H)
        return float(min(np.min(d-abs(r0-r1)),np.min(r0+r1-d)))

    def __call__(self,x):
        domain=self.domain_penalty(x)
        if domain<=1e-7:
            return -100.-max(0.,-domain),'OUTPUT_COORDINATE_DOMAIN'
        spec=self.spec(x)
        try:
            joints,poses,sine,_=self.adapter.motion(spec,self.angles)
        except ValueError as error:
            return -100.,str(error)
        scores=[float(np.min(sine))*100-1e-4]
        initial={j:p[0] for j,p in joints.items()}
        members=material(self.adapter,initial,self.env.task['fourbar_section'])
        for owner,ports in self.adapter.owner_joints.items():
            for i,a in enumerate(ports):
                for b in ports[i+1:]:
                    scores.append(float(np.linalg.norm(initial[a]-initial[b])-6.2))
        solids=[]
        for m in members:
            pts=np.asarray(m['points']); R,T=poses[m['owner']]
            world=np.einsum('pij,vj->pvi',R,pts)+T[:,None,:]
            scores.append(float(-np.max(pts@self.hull[:,:2].T+self.hull[:,2]+m['radius'])))
            solids.append((world,m['radius']))
        skins=[]; alpha=(spec['cut']['x0_mm']+12)/12
        for name,owner,lo,hi in self.polys:
            pts=lo*(1-alpha)+hi*alpha
            R,T=poses[owner]
            world=np.einsum('pij,vj->pvi',R,pts)+T[:,None,:]
            skins.append((name,owner,world,axes(world)))
        clearance=self.env.task['ordinary_clearance_mm']
        for _,_,poly,normals in skins:
            for line,radius in solids:
                scores.append(float(np.min(separation(line,poly,normals)-radius-clearance)))
        for an,ao,a,na in skins:
            if ao!='G':continue
            for bn,bo,b,nb in skins:
                if bo!='W':continue
                d=np.maximum(separation(a,b,na),separation(a,b,nb))
                mating=(an[-1]==bn[-1] and an[-1] in '02')
                if mating:
                    # Initial closure is supplied by the same original skin builder.
                    # Startup separation is scaled for numerical search sensitivity.
                    positive=np.array(self.angles)>0
                    required=np.where(np.array(self.angles)>=10,self.env.task['seam_opening_mm'],0)
                    scores.append(float(np.min((d-required)[positive]*np.where(np.array(self.angles)[positive]<1,100,1))))
                else:
                    scores.append(float(np.min(d)))
        value=min(scores)
        return value,'SPARSE_SAT_PROPOSAL_ONLY'
