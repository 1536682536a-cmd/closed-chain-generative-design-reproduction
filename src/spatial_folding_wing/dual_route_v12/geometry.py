"""Necessary static checks only. No endpoint result is a task acceptance."""
import numpy as np
from scipy.spatial import ConvexHull
from spatial_folding_wing.dual_route_v3.model import number,solid,gap,rotation,transform
from spatial_folding_wing.dual_route_v6.adapters import material,mounts
from spatial_folding_wing.dual_route_v6_ports.support import audit as port_audit
from spatial_folding_wing.dual_route_v8.attachment import audit as owner_audit
from spatial_folding_wing.dual_route_v10.model import extension_check,extensions
from spatial_folding_wing.dual_route_v7.proposal import axes,separation

I=np.eye(2);Z=np.zeros(2)

def initial_joints(spec):
    return {j:np.asarray(p,float) for j,p in spec['joints'].items()} if 'joints' in spec else {f'J{i+1}':np.asarray(p,float) for i,p in enumerate(spec['joint_positions_mm'])}

def rigid_fit(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float);a,b=p.mean(0),q.mean(0);U,_,V=np.linalg.svd((p-a).T@(q-b))
    R=V.T@np.diag([1.,np.linalg.det(V.T@U.T)])@U.T;T=b-R@a
    return R,T,float(np.max(np.linalg.norm(p@R.T+T-q,axis=1)))

def endpoint_built(env,adapter,spec,terminal=None):
    p=initial_joints(spec);target=env.external_task['target_fold_angle_deg']
    if terminal is None:
        joints,poses,_,_=adapter.base.motion(spec,[0.,float(target)]) if hasattr(adapter,'base') else adapter.motion(spec,[0.,float(target)])
        q={j:v[-1] for j,v in joints.items()};last={o:(v[0][-1],v[1][-1]) for o,v in poses.items()};error=0.
    else:
        q={j:np.asarray(v,float) for j,v in terminal.items()};last={};error=0.
        for owner,ports in adapter.owner_joints.items():
            R,T,e=rigid_fit([p[j] for j in ports],[q[j] for j in ports]);last[owner]=(R,T);error=max(error,e)
        if error>1e-6:raise ValueError('ENDPOINT_RIGID_CHIRALITY_OR_LENGTH_MISMATCH')
        if np.max(np.abs(last['G'][0]-I))>1e-7 or np.linalg.norm(last['G'][1])>1e-6:raise ValueError('GROUND_NOT_FIXED')
        if np.max(np.abs(last['W'][0]-rotation(target)))>1e-7:raise ValueError('WRONG_ORIGINAL_FOLD_ROTATION')
    geometry,_=env.geometry(spec['cut']);skins=[s for s in geometry['objects'] if s['id'].startswith('skin:')]
    return {'members':material(adapter,p,env.external_task['fourbar_section']),'skins':skins,'mounts':mounts(adapter,p),
        'frames':[{'angle_deg':0.,'poses':{o:(I,Z) for o in adapter.bodies},'joints':p},
                  {'angle_deg':target,'poses':last,'joints':q}],
        'static_rigid_fit_error_mm':error,'scope':'Two static assemblies; not a motion solution.'}

def screen(task,built,owner_joints):
    built={**built,'frames':[{**f,'poses':{o:(np.asarray(R,float),np.asarray(T,float)) for o,(R,T) in f['poses'].items()}} for f in built['frames']]}
    tol=task['sampling']['tolerance_mm'];rows=[];minimum=float('inf')
    def rejected(reason,**extra):return {'status':'ENDPOINT_GEOMETRY_REJECTED','reason':reason,'scope':'Declared end assemblies only; not global instance or topology infeasibility.',**extra}
    own=owner_audit(built,owner_joints,tol)
    if own['status']!='PASSED_DIRECT_OWNER_ATTACHMENT':return rejected('OWNER_WING_ATTACHMENT_INVALID',attachment_audit=own)
    port=port_audit(built,owner_joints,task['port_material'])
    if port['status']!='PASSED':return rejected(port['reason'])
    for mount in built['mounts']:
        H=ConvexHull(np.asarray(task['installation_center_zones'][mount['owner']])).equations
        if np.max(H[:,:2]@mount['point']+H[:,2])>=-tol:return rejected('MOUNT_CENTER_OUTSIDE_ZONE')
    H=ConvexHull(np.asarray([[number(x) for x in p] for s in built['skins'] for p in s['points']])).equations
    for m in built['members']:
        if np.max(np.asarray([[number(v) for v in q] for q in m['points']])@H[:,:2].T+H[:,2]+number(m['radius']))>tol:return rejected('INITIAL_FINITE_ENVELOPE_OUTSIDE_CAVITY',object=m['id'])
    mating={frozenset(('skin:G:0','skin:W:0')),frozenset(('skin:G:2','skin:W:2'))}
    for f in built['frames']:
        solids={o['id']:solid(o,f['poses'][o['owner']]) for o in built['members']+built['skins']}
        pairs=[(m['id'],s['id'],task['ordinary_clearance_mm'],'ROD_SKIN') for m in built['members'] for s in built['skins']]
        pairs += [(a['id'],b['id'],0.,'MATING' if frozenset((a['id'],b['id'])) in mating else 'SKIN_SKIN') for a in built['skins'] if a['owner']=='G' for b in built['skins'] if b['owner']=='W']
        for a,b,required,kind in pairs:
            value=gap(solids[a],solids[b]);row={'angle_deg':f['angle_deg'],'pair':[a,b],'kind':kind,'gap_mm':value,'required_mm':required}
            rows.append(row)
            if kind=='MATING' and f['angle_deg']==0:
                if value>tol:return rejected('INITIAL_SEAM_NOT_CLOSED',witness=row)
                continue
            minimum=min(minimum,value-required)
            if kind=='ROD_SKIN':
                if value<required-tol:return rejected('FINITE_ENVELOPE_CLEARANCE',witness=row)
                if abs(value-required)<=tol:return {'status':'UNKNOWN_ENDPOINT_CLEARANCE','witness':row}
            elif value<=tol:return rejected('UNPERMITTED_SKIN_CONTACT_OR_SEAM_NOT_OPEN',witness=row)
            if kind=='MATING' and f['angle_deg']>0 and value<task['seam_opening_mm']-tol:return rejected('TERMINAL_OPENING_INSUFFICIENT',witness=row)
    exterior=extension_check(task,built,keep_rows=False)
    if exterior['status']!='ACCEPTED_SAMPLED_TASK':return rejected(exterior['reason'],witness=exterior.get('witness'),extension_status=exterior['status'])
    return {'status':'ENDPOINT_GEOMETRY_PASSED_ONLY','minimum_endpoint_ordinary_margin_mm':minimum,
        'minimum_endpoint_extension_margin_mm':exterior['minimum_sampled_extension_margin_mm'],
        'scope':'Only initial and declared terminal geometry passed; assembly reachability, startup and interior motion remain unchecked.'}

def signed_score(task,built,owner_joints):
    """Signed SAT/point proxy for directing repairs; never an exclusion proof."""
    values=[];p=built['frames'][0]['joints'];skinpts=np.asarray([[number(v) for v in q] for s in built['skins'] for q in s['points']]);H=ConvexHull(skinpts).equations
    for m in built['members']:
        values.append(float(-np.max(np.asarray(m['points'])@H[:,:2].T+H[:,2]+m['radius'])))
    for owner,ports in owner_joints.items():
        for i,a in enumerate(ports):
            for b in ports[i+1:]:values.append(float(np.linalg.norm(p[a]-p[b])-6.2))
    for owner in ('G','W'):
        H=ConvexHull(np.asarray([[number(v) for v in q] for s in built['skins'] if s['owner']==owner for q in s['points']])).equations
        for m in built['members']:
            if m['owner']==owner:values.append(float(-np.max(np.asarray(m['points'])@H[:,:2].T+H[:,2]+m['radius'])))
    ext=extensions(task,built['skins'])
    for frame in built['frames']:
        lines=np.array([transform(m['points'],frame['poses'][m['owner']]) for m in built['members']]);radii=np.array([m['radius'] for m in built['members']])
        polys={s['id']:transform([[number(v) for v in q] for q in s['points']],frame['poses'][s['owner']]) for s in built['skins']}
        for poly in polys.values():
            P=np.broadcast_to(poly,(len(lines),*poly.shape));values.append(float(np.min(separation(lines,P,axes(P))-radii-task['ordinary_clearance_mm'])))
        if frame['angle_deg']>0:
            for a in built['skins']:
                if a['owner']!='G':continue
                for b in built['skins']:
                    if b['owner']!='W':continue
                    P,Q=polys[a['id']][None],polys[b['id']][None]
                    margin=max(separation(P,Q,axes(P))[0],separation(P,Q,axes(Q))[0])
                    req=task['seam_opening_mm'] if a['id'][-1]==b['id'][-1] and a['id'][-1] in '02' else 0.
                    values.append(float(margin-req))
        for h in ext.values():
            posed=h.moved(*frame['poses'][h.owner]);points=np.concatenate([np.linspace(*line,5) for line in lines]);dist=posed.point_distances(points)
            inside=dist<=1e-12;dist[inside]=np.max(points[inside]@posed.A.T-posed.b,axis=1)
            values.append(float(np.min(dist-np.repeat(radii,5)-task['ordinary_clearance_mm'])))
    return min(values)
