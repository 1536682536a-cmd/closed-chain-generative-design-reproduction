"""Clip equal-length loci into installation domains, then certify end geometry."""
import copy
import math
import numpy as np
from scipy.spatial import ConvexHull
from spatial_folding_wing.dual_route_v3.model import rotation,number
from spatial_folding_wing.dual_route_v6.adapters import material
from spatial_folding_wing.dual_route_v8.attachment import owner_regions
from spatial_folding_wing.dual_route_v10.model import extension_check


def clip_polygon(A,b):
    poly=[np.array(p,dtype=float) for p in [(-90,20),(24,20),(24,286),(-90,286)]]
    for a,limit in zip(A,b):
        result=[]
        if not poly:break
        for p,q in zip(poly,poly[1:]+poly[:1]):
            u,v=float(a@p-limit),float(a@q-limit)
            if u<=1e-10:result.append(p)
            if (u<=0)!=(v<=0):result.append(p+(q-p)*u/(u-v))
        poly=result
    if len(poly)<3:return None
    return np.array(poly)


def uniform_polygon(poly,rng):
    triangles=[(poly[0],poly[i],poly[i+1]) for i in range(1,len(poly)-1)]
    area=np.array([abs(np.linalg.det(np.array([b-a,c-a])))/2 for a,b,c in triangles])
    if area.sum()<1e-12:raise ValueError('Degenerate installation polygon')
    a,b,c=triangles[int(rng.choice(len(triangles),p=area/area.sum()))]
    u,v=rng.random(2)
    if u+v>1:u,v=1-u,1-v
    return a+u*(b-a)+v*(c-a)


def bisector_interval(first,last,A,b):
    first,last=np.asarray(first),np.asarray(last);d=last-first
    if np.linalg.norm(d)<1e-9:return None,'DEGENERATE_STATIONARY_ENDPOINT'
    middle=(first+last)/2;v=np.array([-d[1],d[0]])/np.linalg.norm(d);lo,hi=-np.inf,np.inf
    for a,limit in zip(A,b):
        q=float(a@v);r=float(limit-a@middle)
        if abs(q)<1e-12:
            if r<-1e-9:return None,'BISECTOR_MISSES_INSTALLATION'
        elif q>0:hi=min(hi,r/q)
        else:lo=max(lo,r/q)
        if lo>hi+1e-10:return None,'BISECTOR_MISSES_INSTALLATION'
    if not np.isfinite([lo,hi]).all():return None,'UNBOUNDED_INSTALLATION_LOCUS_UNSUPPORTED'
    return (middle+lo*v,middle+hi*v),'CLIPPED_EQUAL_LENGTH_LOCUS'


def circle_intersections(a,b,r0,r1):
    d=b-a;length=np.linalg.norm(d)
    if not abs(r0-r1)+1e-8<length<r0+r1-1e-8:return None
    u=d/length;x=(r0*r0-r1*r1+length*length)/(2*length);y=np.sqrt(max(0,r0*r0-x*x));n=np.array([-u[1],u[0]])
    return (a+x*u+y*n,a+x*u-y*n)


def endpoint_certificate(adapter,initial,terminal):
    maximum=0.
    for ports in adapter.owner_joints.values():
        for i,a in enumerate(ports):
            for b in ports[i+1:]:maximum=max(maximum,abs(np.linalg.norm(initial[a]-initial[b])-np.linalg.norm(terminal[a]-terminal[b])))
    return {'status':'ENDPOINT_RIGID_LENGTHS_COMPATIBLE' if maximum<1e-6 else 'ENDPOINT_CONSTRUCTION_ERROR',
            'maximum_pairwise_rigid_length_error_mm':float(maximum)}


class Context:
    def __init__(self,environment,policy):
        self.env=environment;self.task=environment.external_task;self.policy=policy;self.cache={}
        self.R=rotation(self.task['target_fold_angle_deg'])

    def geometry(self,cutx):
        if cutx in self.cache:return self.cache[cutx]
        cut={'x0_mm':float(cutx),'s':.075};g,_=self.env.geometry(cut)
        skins=[s for s in g['objects'] if s['id'].startswith('skin:')];regions=owner_regions(skins);out={}
        boxA=np.array([[-1,0],[1,0],[0,-1],[0,1]],dtype=float);boxb=np.array([90,24,-20,286.])
        for owner in ('G','W'):
            H=np.array(regions[owner]['halfplanes']);zone=ConvexHull(np.array(self.task['installation_center_zones'][owner])).equations
            A=np.vstack([H[:,:2],zone[:,:2],boxA]);b=np.r_[-H[:,2]-self.task['fourbar_section']['eye_radius_mm'],-zone[:,2]-1e-8,boxb]
            out[owner]=(A,b,clip_polygon(A,b))
        pts=np.array([[number(v) for v in p] for s in skins for p in s['points']]);hull=ConvexHull(pts).equations
        A=np.vstack([hull[:,:2],boxA]);b=np.r_[-hull[:,2]-self.task['fourbar_section']['eye_radius_mm'],boxb]
        out['F']=(A,b,clip_polygon(A,b));out['skins']=skins;out['cut']=cut
        self.cache[cutx]=out;return out

    def terminal_wing_clear(self,g,T):
        frame={'angle_deg':self.task['target_fold_angle_deg'],'poses':{'G':(np.eye(2),np.zeros(2)),'W':(self.R,T)}}
        return extension_check(self.task,{'skins':g['skins'],'members':[],'frames':[frame]},keep_rows=False)['status']=='ACCEPTED_SAMPLED_TASK'

    def point(self,g,owner,rng):return uniform_polygon(g[owner][2],rng)

    def ground_for(self,p0,p1,g,rng,owner='G'):
        segment,reason=bisector_interval(p0,p1,*g[owner][:2])
        return (None,reason) if segment is None else (segment[0]+rng.random()*(segment[1]-segment[0]),reason)

    def proposed_translation(self,rng):
        lo=np.array(self.policy['terminal_translation_box_mm'])[:,0];hi=np.array(self.policy['terminal_translation_box_mm'])[:,1]
        return rng.uniform(lo,hi)

    def valid_ports(self,adapter,joints):
        return all(np.linalg.norm(joints[a]-joints[b])>=6.2 for ports in adapter.owner_joints.values() for i,a in enumerate(ports) for b in ports[i+1:])

    def initial_margin(self,adapter,g,joints):
        # Same cheap initial-material ranking for direct and endpoint arms.
        from spatial_folding_wing.dual_route_v7.proposal import axes,separation
        members=material(adapter,joints,self.task['fourbar_section']);lines=np.array([m['points'] for m in members]);radii=np.array([m['radius'] for m in members])
        minimum=float('inf')
        for skin in g['skins']:
            p=np.array([[number(v) for v in q] for q in skin['points']]);polys=np.broadcast_to(p,(len(lines),*p.shape));norm=axes(polys)
            minimum=min(minimum,float(np.min(separation(lines,polys,norm)-radii-self.task['ordinary_clearance_mm'])))
        return minimum

    def make(self,family,rng,method,adapter,warm_ports=None):
        cutx=float(rng.choice(self.policy['cut_grid_mm']));g=self.geometry(cutx)
        if any(g[o][2] is None for o in ('G','W','F')):return None,{'stage':'INSTALLATION_DOMAIN_EMPTY'}
        E,H=self.point(g,'W',rng),self.point(g,'W',rng);warm_used=False
        if warm_ports and rng.random()<.5:
            trial=warm_ports[int(rng.integers(len(warm_ports)))];u,v=np.array(trial[0]),np.array(trial[1]);A,b,_=g['W']
            if np.all(A@u<=b+1e-9) and np.all(A@v<=b+1e-9):E,H=u,v;warm_used=True
        terminal=None;meta={'method':method,'cut':g['cut'],'shared_prior_ports_used':warm_used}
        if method=='endpoint':
            T=self.proposed_translation(rng)
            if not self.terminal_wing_clear(g,T):return None,{'stage':'TERMINAL_INFINITE_WINGS_INCOMPATIBLE'}
            E1,H1=self.R@E+T,self.R@H+T
            A,reason=self.ground_for(E,E1,g,rng)
            if A is None:return None,{'stage':reason,'port':'W:first'}
            if family=='coupler_fourbar_output_v7':
                D,reason=self.ground_for(H,H1,g,rng)
                if D is None:return None,{'stage':reason,'port':'W:second'}
                joints={'A':A,'B':E,'C':H,'D':D};terminal={'A':A,'B':E1,'C':H1,'D':D}
                spec={'family':family,'joints':{j:p.tolist() for j,p in joints.items()},'cut':g['cut']}
            else:
                D,F,J3=self.point(g,'G',rng),self.point(g,'F',rng),self.point(g,'F',rng)
                roots=circle_intersections(D,H1,np.linalg.norm(F-D),np.linalg.norm(F-H))
                if roots is None:return None,{'stage':'TERMINAL_DYAD_CIRCLES_DISJOINT'}
                sign=int(rng.integers(2));F1=roots[sign]
                theta0=math.atan2((E1-A)[1],(E1-A)[0])-math.atan2((E-A)[1],(E-A)[0]);S=rotation(math.degrees(theta0))
                theta1=math.atan2((F1-D)[1],(F1-D)[0])-math.atan2((F-D)[1],(F-D)[0]);Q=rotation(math.degrees(theta1))
                J31=A+S@(J3-A)
                equivalent=Q.T@(J31-(np.eye(2)-Q)@D)
                J4,reason=self.ground_for(J3,equivalent,g,rng,owner='F')
                if J4 is None:return None,{'stage':reason,'port':'L2'}
                J41=D+Q@(J4-D)
                joints=dict(zip((f'J{i}' for i in range(1,8)),(A,D,J3,J4,E,H,F)))
                terminal=dict(zip((f'J{i}' for i in range(1,8)),(A,D,J31,J41,E1,H1,F1)))
                spec={'family':family,'joint_positions_mm':[joints[f'J{i}'].tolist() for i in range(1,8)],'cut':g['cut'],'maximum_nfev':120,'closure_seconds':20}
                meta['terminal_dyad_root']=sign
            meta['proposed_terminal_translation_mm']=T.tolist();meta['endpoint_certificate']=endpoint_certificate(adapter,joints,terminal)
            if meta['endpoint_certificate']['status']!='ENDPOINT_RIGID_LENGTHS_COMPATIBLE':raise ValueError('Endpoint construction certificate failed')
            meta['terminal_joints_mm']={j:p.tolist() for j,p in terminal.items()}
        else:
            A,D=self.point(g,'G',rng),self.point(g,'G',rng)
            if family=='coupler_fourbar_output_v7':
                joints={'A':A,'B':E,'C':H,'D':D};spec={'family':family,'joints':{j:p.tolist() for j,p in joints.items()},'cut':g['cut']}
            else:
                joints=dict(zip((f'J{i}' for i in range(1,8)),(A,D,self.point(g,'F',rng),self.point(g,'F',rng),E,H,self.point(g,'F',rng))))
                spec={'family':family,'joint_positions_mm':[joints[f'J{i}'].tolist() for i in range(1,8)],'cut':g['cut'],'maximum_nfev':120,'closure_seconds':20}
        if not self.valid_ports(adapter,joints):return None,{'stage':'INTERBORE_NECESSARY_CONDITION'}
        if family!='coupler_fourbar_output_v7':
            u=joints['J3']-joints['J1'];v=joints['J4']-joints['J2']
            meta['initial_arm_parallel_sine']=float(abs(np.linalg.det(np.array([u,v])))/(np.linalg.norm(u)*np.linalg.norm(v)))
        meta['stage']='DIMENSIONAL_PROPOSAL_AVAILABLE';meta['initial_material_proposal_margin_mm']=self.initial_margin(adapter,g,joints)
        return spec,meta
