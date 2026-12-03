"""Actual CAD node sequences and typed relations;no motion solver or interpolation."""
import math
import numpy as np
from spatial_folding_wing.ideal_planar_v38.model import initial_geometry,segment_gap,segment_ray_gap
from .actions import delta

MAX_NODES=16
MAX_FRAMES=24
NODE_FEATURES=19
ACTION_FEATURES=13


def encode(record,frames,quality):
    adapter,built=initial_geometry(record['task'],record['spec']);bodies=list(adapter.bodies)
    contours=built['skins']+built['rays'];N=len(bodies)+len(contours)
    if N>MAX_NODES:raise ValueError('Declared4/6/8body scope exceeded')
    if not frames:raise ValueError('No valid actual CAD observation')
    indices=np.unique(np.linspace(0,len(frames)-1,min(MAX_FRAMES,len(frames))).astype(int))
    x=np.zeros((MAX_FRAMES,MAX_NODES,NODE_FEATURES),np.float32)
    node_mask=np.arange(MAX_NODES)<N;time_mask=np.arange(MAX_FRAMES)<len(indices)
    relation=np.zeros((MAX_NODES,MAX_NODES),np.int64);slot={b:i for i,b in enumerate(bodies)}
    for i in range(N):relation[i,i]=5
    for a,b in adapter.pairs:relation[slot[a],slot[b]]=relation[slot[b],slot[a]]=1
    for k,c in enumerate(contours):
        n=len(bodies)+k;owner=c['owner'];relation[slot[owner],n]=relation[n,slot[owner]]=2
        for body in bodies:
            if body not in ('G','W'):relation[slot[body],n]=relation[n,slot[body]]=3
        for h,d in enumerate(contours):
            if owner!=d['owner']:relation[n,len(bodies)+h]=4
    H=record['task']['aircraft']['H'];target=record['task']['target_fold_angle_deg']
    driven=next(b for b in record['drive_pair'] if b!='G')
    angles={b:np.unwrap([math.atan2(f['poses'][b][0][1,0],f['poses'][b][0][0,0]) for f in frames]) for b in bodies}
    for t,index in enumerate(indices):
        f=frames[index];P=f['poses'];phi=math.degrees(angles[driven][index]-angles[driven][0]);wing=math.degrees(angles['W'][index]-angles['W'][0])
        lines=[(m,(np.asarray(m['points'])@P[m['owner']][0].T+P[m['owner']][1])) for m in built['members']]
        boundary=[]
        for c in built['skins']:
            R,T=P[c['owner']];boundary.append(('segment',np.asarray(c['points'])@R.T+T))
        for c in built['rays']:
            R,T=P[c['owner']];boundary.append(('ray',(R@c['origin']+T,R@c['direction'])))
        gaps=np.ones(N)*H
        for m,line in lines:
            for k,(kind,points) in enumerate(boundary):
                gap=segment_gap(line,points) if kind=='segment' else segment_ray_gap(line,*points)
                gaps[slot[m['owner']]]=min(gaps[slot[m['owner']]],gap)
                gaps[len(bodies)+k]=min(gaps[len(bodies)+k],gap)
        for i,b in enumerate(bodies):
            local=np.array([built['initial_joints'][j] for j in adapter.owner_joints[b]])
            R,T=P[b];points=local@R.T+T;first,last=points[0],points[-1];center=points.mean(0)
            x[t,i]=np.r_[1,0,0,b=='G',b=='W',b==driven,center/H,R[0,0],R[1,0],first/H,last/H,
                phi/180.,wing/180.,gaps[i]/H,angles[b][index]/math.pi,np.sign(delta(record))]
        for k,c in enumerate(contours):
            n=len(bodies)+k;R,T=P[c['owner']]
            if k<len(built['skins']):points=boundary[k][1];first,last=points;center=points.mean(0)
            else:
                origin,direction=boundary[k][1];first=origin;last=origin+H*direction;center=origin
            x[t,n]=np.r_[0,k<len(built['skins']),k>=len(built['skins']),c['owner']=='G',c['owner']=='W',0,
                center/H,R[0,0],R[1,0],first/H,last/H,phi/180.,wing/180.,gaps[n]/H,angles[c['owner']][index]/math.pi,np.sign(delta(record))]
    a=record['task']['aircraft']
    context=np.array([target/180.,a['H']/340.,a['LG']/H,a['LW']/H,record['spec']['cut']['x0_mm']/H,
        record['spec']['cut']['s'],delta(record)/180.,len(frames)/1121.,
        quality.get('solver_termination',quality.get('termination'))=='Successful',quality.get('truncated_for_pose_quality',False)],np.float32)
    return {'nodes':x,'node_mask':node_mask,'time_mask':time_mask,'relations':relation,'context':context}
