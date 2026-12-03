"""Witness-guided cheap extension constraints before full unbounded validation."""
import numpy as np
from spatial_folding_wing.dual_route_v8.proposal import AttachedProposalScore
from spatial_folding_wing.dual_route_v6.adapters import material
from .model import extensions


class ExtendedProposalScore(AttachedProposalScore):
    def __init__(self,environment,adapter,step=10):
        super().__init__(environment,adapter,step)
        self.ext=extensions(environment.external_task,self.ends[0])

    def signed_distances(self,points,h):
        result=h.point_distances(points);inside=result<=1e-12
        result[inside]=np.max(points[inside]@h.A.T-h.b,axis=1)
        return result

    def __call__(self,x):
        value,reason=super().__call__(x)
        if reason!='SPARSE_SAT_PROPOSAL_ONLY':return value,reason
        spec=self.spec(x);joints,poses,_,_=self.adapter.motion(spec,self.angles)
        initial={j:p[0] for j,p in joints.items()};members=material(self.adapter,initial,self.env.task['fourbar_section'])
        # Point tests are necessary samples of each finite capsule, not final
        # segment/wing acceptance. Exact infinite distances remain in model.check.
        chunks=[];radii=[]
        for m in members:
            p=np.array(m['points']);samples=np.linspace(p[0],p[1],5)
            R,T=poses[m['owner']];world=np.einsum('pij,vj->pvi',R,samples)+T[:,None,:]
            chunks.append(world);radii.extend([m['radius']]*len(samples))
        allpoints=np.concatenate(chunks,axis=1);radii=np.asarray(radii)
        alpha=(x[-1]+12)/12
        for owner,h in self.ext.items():
            R,T=poses[owner]
            local=np.einsum('pvi,pij->pvj',allpoints-T[:,None,:],R)
            distances=self.signed_distances(local.reshape(-1,2),h).reshape(local.shape[:2])
            value=min(value,float(np.min(distances-radii[None,:]-self.env.task['ordinary_clearance_mm'])))
            opposite='W' if owner=='G' else 'G'
            for _,o,lo,hi in self.polys:
                if o!=opposite:continue
                p=lo*(1-alpha)+hi*alpha;Q,U=poses[o]
                world=np.einsum('pij,vj->pvi',Q,p)+U[:,None,:]
                local=np.einsum('pvi,pij->pvj',world-T[:,None,:],R)
                values=self.signed_distances(local.reshape(-1,2),h)
                value=min(value,float(np.min(values))-self.env.external_task['wing_extension']['wing_wing_clearance_mm'])
        return value,reason


def guided_seeds(family):
    if 'fourbar' in family:
        # The old first witness is W skin entering the infinitely long G wing.
        # Raise ground mounts, lower moving ports for longer lifting links, and
        # co-vary cut position so links can exit through the opening near the cut.
        for A,D in [((-80,250),(-30,255)),((-85,240),(-30,255)),((-75,250),(-25,260)),
                    ((-80,230),(-35,260)),((-65,240),(-25,270)),((-60,280),(-35,285))]:
            for y0,y1 in ((20,100),(40,140),(60,150),(80,180)):
                yield np.r_[np.array([A,(10,y0),(15,y1),D]).ravel(),-11.8]
    else:
        for A,D in [((-75,245),(-30,260)),((-70,230),(-35,250)),((-80,250),(-25,265))]:
            for E,H,F in [((10,100),(15,180),(-20,120)),((10,80),(15,180),(-25,100)),((10,210),(15,130),(-15,105))]:
                yield np.r_[np.array([A,D,np.array(A)+[30,-160],E,H,F]).ravel(),-11.8]
