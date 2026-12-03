"""Owner-aware proposal scores. Only the full v8 checker can accept layouts."""
import numpy as np
from scipy.spatial import ConvexHull
from spatial_folding_wing.dual_route_v7.regularity import RegularProposalScore
from spatial_folding_wing.dual_route_v7.kinematics import OutputFourbar
from spatial_folding_wing.dual_route_v6.adapters import material


class AttachedProposalScore(RegularProposalScore):
    def owner_reserve(self,x):
        spec=self.spec(x);p=np.asarray(x[:-1]).reshape(-1,2)
        if isinstance(self.adapter,OutputFourbar):initial=dict(zip(('A','B','C','D'),p))
        else:
            A,D,U,E,H,F=p
            initial=dict(zip((f'J{i}' for i in range(1,8)),(A,D,U,D+U-A,E,H,F)))
        members=material(self.adapter,initial,self.env.task['fourbar_section']);alpha=(x[-1]+12)/12
        reserve=np.inf
        for owner in ('G','W'):
            pts=np.concatenate([lo*(1-alpha)+hi*alpha for _,o,lo,hi in self.polys if o==owner])
            hull=ConvexHull(pts).equations
            for m in (m for m in members if m['owner']==owner):
                reserve=min(reserve,-float(np.max(np.array(m['points'])@hull[:,:2].T+hull[:,2]+m['radius'])))
        return reserve

    def __call__(self,x):
        score,reason=super().__call__(x)
        return min(score,self.owner_reserve(x)),reason
