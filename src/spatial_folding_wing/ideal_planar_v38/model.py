"""Strict noncontact with geometric opening; no prescribed gap or opening amount."""
import copy,time
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull
from spatial_folding_wing.collision.envelope2d import _segment_segment_witness,_nearest_point_on_segment
from spatial_folding_wing.dual_route_v3.model import pose_angles,transform
from spatial_folding_wing.dual_route_v13.adapters import adapter_for
from spatial_folding_wing.dual_route_v12.geometry import initial_joints
from spatial_folding_wing.dual_route_v12.branches import continue_branch
from spatial_folding_wing.dual_route_v7.regularity import closure_audit
from spatial_folding_wing.dual_route_v8.drive import forward_audit

PROFILE='POINT_LINE_ZERO_CONTOUR_GEOMETRIC_OPENING_V38'
ACCEPTED='ACCEPTED_GEOMETRIC_OPENING_SAMPLED_TASK'
REJECTED='REJECTED_GEOMETRIC_OPENING_SAMPLED_TASK'
ROD_ROD_POLICY='PROJECTION_INTERSECTION_CONTACT_OVERLAP_ALLOWED'
CONTACT_POLICY='STRICT_NONCONTACT_NO_PRESCRIBED_MARGIN'
FORBIDDEN={'fourbar_section','port_material','material_bindings','material_profile','rigid_paths','rod_radius_mm','eye_radius_mm','skin_thickness_mm','wing_extension','seam_opening_mm'}

def ideal_task(source,task_id=None):
    names=('aircraft','target_fold_angle_deg','angle_convention','ordinary_clearance_mm','sampling','cut_bounds','installation_center_zones')
    task={k:copy.deepcopy(source[k]) for k in names};task.update(schema='folding-wing-geometric-opening-task/v38',model_profile=PROFILE,
        task_id=task_id or 'geometric_v38_'+source['task_id'],rod_rod_policy=ROD_ROD_POLICY,
        ordinary_clearance_mm=0.0,rod_contour_policy=CONTACT_POLICY,
        seam_policy='GEOMETRIC_SEPARATION_AFTER_DEPLOYED_NO_AMOUNT',
        contour_extension={'type':'ZERO_THICKNESS_BOUNDARY_RAYS','G_outward_x_sign':-1,'W_outward_local_x_sign':1},
        contour_reference='NOMINAL_CAVITY_BOUNDARY_FROM_AIRCRAFT_NORMAL_LEVELS',rod_shape='STRAIGHT_JOINT_SEGMENTS',joint_model='POINT')
    validate(task);return task

def ideal_spec(source):
    result={k:copy.deepcopy(v) for k,v in source.items() if k in ('family','joints','joint_positions_mm','graph','cut','closure_seconds')}
    result['model_profile']=PROFILE;return result

def validate(task,spec=None,built=None):
    for obj in (task,spec,built):
        if obj is None:continue
        if obj.get('model_profile')!=PROFILE:raise ValueError('INCOMPATIBLE_MODEL_PROFILE')
        if FORBIDDEN.intersection(obj):raise ValueError('FINITE_MATERIAL_OR_SHAPED_ROD_FIELD_IN_IDEAL_MODEL')
    if task['schema']!='folding-wing-geometric-opening-task/v38':raise ValueError('NONCONTACT_TASK_SCHEMA_REQUIRED')
    if task['contour_extension']['type']!='ZERO_THICKNESS_BOUNDARY_RAYS':raise ValueError('ZERO_THICKNESS_EXTENSION_REQUIRED')
    if task['rod_rod_policy']!=ROD_ROD_POLICY:raise ValueError('ROD_OVERLAP_POLICY_REQUIRED')
    if task.get('rod_contour_policy')!=CONTACT_POLICY or task['ordinary_clearance_mm']!=0:
        raise ValueError('NO_PRESCRIBED_ROD_CLEARANCE_REQUIRED')
    if task.get('seam_policy')!='GEOMETRIC_SEPARATION_AFTER_DEPLOYED_NO_AMOUNT':
        raise ValueError('GEOMETRIC_SEAM_POLICY_REQUIRED')
    if not np.isfinite(task['sampling']['tolerance_mm']) or task['sampling']['tolerance_mm']<=0:
        raise ValueError('POSITIVE_NUMERICAL_TOLERANCE_REQUIRED')

def noncontact_status(distance,tolerance):
    """Zero/contact rejects; unresolved small positive gaps never count as passes."""
    if not np.isfinite(distance):raise ValueError('NONFINITE_GEOMETRY_DISTANCE')
    if distance<=0:return 'REJECTED'
    if distance<=tolerance:return 'UNKNOWN'
    return 'PASSED'

def internal_task(task):
    """Only coordinates, sampling and dimensions reach the kinematic kernels."""
    return {'aircraft':task['aircraft'],'sampling':task['sampling'],'target_angle_deg':task['target_fold_angle_deg']}

def segment_gap(a,b):return float(_segment_segment_witness(tuple(map(tuple,a)),tuple(map(tuple,b)))[2])

def point_ray_gap(p,o,d):
    d=d/np.linalg.norm(d);return float(np.linalg.norm(p-o-max(0.,float((p-o)@d))*d))

def cross(a,b):return a[0]*b[1]-a[1]*b[0]

def segment_ray_gap(seg,origin,direction):
    p,q=np.asarray(seg);o=np.asarray(origin);d=np.asarray(direction);d=d/np.linalg.norm(d);v=q-p;det=cross(v,d)
    if abs(det)>1e-12:
        t=cross(o-p,d)/det;u=cross(o-p,v)/det
        if -1e-12<=t<=1+1e-12 and u>=-1e-12:return 0.
    near=np.asarray(_nearest_point_on_segment(tuple(o),tuple(map(tuple,seg))))
    return min(point_ray_gap(p,o,d),point_ray_gap(q,o,d),float(np.linalg.norm(o-near)))

def ray_ray_gap(o,d,p,e):
    o,d,p,e=map(np.asarray,(o,d,p,e));det=cross(d,e)
    if abs(det)>1e-12:
        t=cross(p-o,e)/det;u=cross(p-o,d)/det
        if t>=-1e-12 and u>=-1e-12:return 0.
    return min(point_ray_gap(o,p,e),point_ray_gap(p,o,d))

def geometry(task,cut):
    """Four nominal skin segments plus four genuine unbounded contour rays.

    The common cut partitions top/bottom skins, with no fictitious wall
    across the cavity. Installation x limits are not physical end caps.
    """
    a=task['aircraft'];r=a['r'];co,si=(1-r*r)/(1+r*r),2*r/(1+r*r)
    def at(x,n):return np.array([x,150+(n+si*x)/co])
    def seam(n):
        x=(co*cut['x0_mm']-cut['s']*n)/(co+cut['s']*si);return at(x,n)
    skins=[];rays=[];normal=np.array([-si,co]);levels=(a['lower_normal_level'],a['lower_normal_level']+a['H'])
    for owner,limit,sign in (('G',-a['LG'],-1),('W',a['LW'],1)):
        for level,n in enumerate(levels):
            end=at(limit,n);join=seam(n);pts=[end,join] if owner=='G' else [join,end]
            skins.append({'id':f'contour:{owner}:{level}','owner':owner,'shape':'LINE_SEGMENT','points':np.asarray(pts).tolist()})
            rays.append({'id':f'contour_ray:{owner}:{level}','owner':owner,'shape':'RAY','origin':end.tolist(),'direction':(sign*np.array([1.,si/co])).tolist()})
    return skins,rays,normal,levels

def line_rods(adapter,p):
    """MST edges describe each rigid body's port connections, without eyes."""
    members=[]
    for owner,ports in adapter.owner_joints.items():
        groups={j:{j} for j in ports};index=0
        for _,a,b in sorted((float(np.linalg.norm(p[a]-p[b])),a,b) for i,a in enumerate(ports) for b in ports[i+1:]):
            if groups[a] is groups[b]:continue
            if np.linalg.norm(p[a]-p[b])<1e-8:raise ValueError('UNKNOWN_COINCIDENT_DISTINCT_PORTS')
            merged=groups[a]|groups[b]
            for j in merged:groups[j]=merged
            members.append({'id':f'line:{owner}:{index}','owner':owner,'shape':'LINE_SEGMENT','ports':[a,b],'points':[p[a].tolist(),p[b].tolist()]});index+=1
    return members

def initial_geometry(task,spec):
    validate(task,spec);a=adapter_for(spec);p=initial_joints(spec);skins,rays,normal,levels=geometry(task,spec['cut'])
    return a,{'model_profile':PROFILE,'members':line_rods(a,p),'skins':skins,'rays':rays,
        'mounts':[{'owner':o,'joint':j,'point':p[j].tolist()} for o in ('G','W') for j in a.owner_joints[o]],
        'initial_joints':p,'normal':normal,'normal_levels':levels}

def static_screen(task,spec):
    a,b=initial_geometry(task,spec);tol=task['sampling']['tolerance_mm'];p=b['initial_joints'];A=task['aircraft'];n=b['normal'];lo,hi=b['normal_levels']
    for key in ('x0_mm','s'):
        if not task['cut_bounds'][key][0]<=spec['cut'][key]<=task['cut_bounds'][key][1]:return {'allowed':False,'reason':'CUT_OUTSIDE_EXTERNAL_DOMAIN'}
    for j,v in p.items():
        h=float((v-np.array([0,150]))@n)
        if v[0]<-A['LG']-tol or v[0]>A['LW']+tol or h<lo-tol or h>hi+tol:return {'allowed':False,'reason':'INITIAL_LINE_JOINT_OUTSIDE_CAVITY','joint':j}
    for m in b['mounts']:
        v=np.asarray(m['point']);H=ConvexHull(task['installation_center_zones'][m['owner']]).equations
        if np.max(H[:,:2]@v+H[:,2])>=-tol:return {'allowed':False,'reason':'POINT_MOUNT_OUTSIDE_EXTERNAL_ZONE','mount':m}
        side=v[0]+spec['cut']['s']*(v[1]-150)-spec['cut']['x0_mm']
        if (m['owner']=='G' and side>=-tol) or (m['owner']=='W' and side<=tol):return {'allowed':False,'reason':'POINT_MOUNT_OUTSIDE_OWNER_WING','mount':m}
    for m,s in product(b['members'],b['skins']):
        d=segment_gap(m['points'],s['points'])
        if noncontact_status(d,tol)=='REJECTED':return {'allowed':False,'reason':'INITIAL_LINE_CONTOUR_CONTACT','pair':[m['id'],s['id']],'gap_mm':d}
    return {'allowed':True,'reason':'NECESSARY_NONCONTACT_INITIAL_CONDITIONS_ONLY'}

def build(task,spec):
    a,b=initial_geometry(task,spec);angles=pose_angles(internal_task(task));p=b['initial_joints'];base=getattr(a,'base',a)
    if hasattr(base,'motion'):
        joints,poses,sine,meta=base.motion(spec,angles);frames=[]
        for i,angle in enumerate(angles):
            P={o:(R[i],T[i]) for o,(R,T) in poses.items()}
            residual=max(np.linalg.norm(P[o][0]@p[j]+P[o][1]-joints[j][i]) for o,ports in a.owner_joints.items() for j in ports)
            frames.append({'angle_deg':angle,'poses':P,'joints':{j:v[i] for j,v in joints.items()},'closure_residual_mm':float(residual),'singularity_measure':float(sine[i])})
        b['branch_metadata']=meta
    else:frames,b['continuation_audit']=continue_branch(a,p,angles,internal_task(task),seconds=spec.get('closure_seconds',20))
    b['frames']=frames;b['independent_coordinate_audit']=closure_audit(a,b,internal_task(task))
    if b['independent_coordinate_audit']['status']!='PASSED_SAMPLED_AND_NO_DETECTED_SIGN_CHANGE':raise ValueError(b['independent_coordinate_audit']['status'])
    return a,b

def check(task,spec,built):
    validate(task,spec,built);static=static_screen(task,spec)
    if not static['allowed']:return {'status':REJECTED,'model_profile':PROFILE,**{k:v for k,v in static.items() if k!='allowed'}}
    tol=task['sampling']['tolerance_mm'];req=task['ordinary_clearance_mm'];bad=[];count=0;near=False;minimum=float('inf');opening={0:[],1:[]};counts={}
    def record(f,pair,value,required,kind,strict=False):
        nonlocal count,minimum,near
        minimum=min(minimum,value-required)
        decision=noncontact_status(value,tol) if strict else None
        violates=decision=='REJECTED' if strict else value<required-tol
        if strict and decision=='UNKNOWN':near=True
        if violates:
            count+=1;counts[kind]=counts.get(kind,0)+1
            if len(bad)<100:bad.append({'angle_deg':f['angle_deg'],'pair':pair,'gap_mm':float(value),'required_mm':required,'kind':kind})
        elif not strict and abs(value-required)<=tol:near=True
    for f in built['frames']:
        P=f['poses'];lines={m['id']:transform(m['points'],P[m['owner']]) for m in built['members']+built['skins']}
        rays={r['id']:(P[r['owner']][0]@r['origin']+P[r['owner']][1],P[r['owner']][0]@r['direction']) for r in built['rays']}
        for m,s in product(built['members'],built['skins']):record(f,[m['id'],s['id']],segment_gap(lines[m['id']],lines[s['id']]),0.,'LINE_CONTOUR',True)
        for m,r in product(built['members'],built['rays']):record(f,[m['id'],r['id']],segment_ray_gap(lines[m['id']],*rays[r['id']]),0.,'LINE_INFINITE_CONTOUR',True)
        for g,w in product([s for s in built['skins'] if s['owner']=='G'],[s for s in built['skins'] if s['owner']=='W']):
            d=segment_gap(lines[g['id']],lines[w['id']]);level=int(g['id'][-1]);matching=g['id'][-1]==w['id'][-1]
            if matching:opening[level].append((f['angle_deg'],d))
            if matching and f['angle_deg']==0:
                if d>tol:record(f,[g['id'],w['id']],-d,0.,'INITIAL_SEAM_NOT_CLOSED',True)
            else:record(f,[g['id'],w['id']],d,0.,'CONTOUR_CONTOUR',True)
        for s,r in product(built['skins'],built['rays']):
            if s['owner']!=r['owner']:record(f,[s['id'],r['id']],segment_ray_gap(lines[s['id']],*rays[r['id']]),0.,'CONTOUR_INFINITE_CONTOUR',True)
        for g,w in product([r for r in built['rays'] if r['owner']=='G'],[r for r in built['rays'] if r['owner']=='W']):record(f,[g['id'],w['id']],ray_ray_gap(*rays[g['id']],*rays[w['id']]),0.,'INFINITE_CONTOUR_INFINITE_CONTOUR',True)
    opening_audits={level:geometric_opening_status(values,tol) for level,values in opening.items()}
    for audit in opening_audits.values():
        if audit['status']=='REJECTED':
            count+=1;counts['GEOMETRIC_SEAM_OPENING']=counts.get('GEOMETRIC_SEAM_OPENING',0)+1
        elif audit['status']=='UNKNOWN':near=True
    status=REJECTED if count else ('UNKNOWN' if near else ACCEPTED)
    return {'status':status,'reason':'NONCONTACT_GEOMETRY_VIOLATIONS' if count else ('NUMERICAL_NONCONTACT_UNRESOLVED' if near else None),
        'model_profile':PROFILE,'pose_count':len(built['frames']),'violation_count':count,'violations_by_kind':counts,
        'witnesses':bad,'minimum_sampled_margin_mm':float(minimum),'opening_history':opening,'geometric_opening_audits':opening_audits,
        'scope':'Strict noncontact and geometric opening without prescribed amounts; rod/rod overlap allowed; sampled kinematics.'}

def evaluate(task,spec):
    validate(task,spec);started=time.perf_counter();built=None;drive=None
    try:
        a,built=build(task,spec);result=check(task,spec,built)
        if result['status']==ACCEPTED:
            drive=forward_audit(a,built,internal_task(task),seconds=30)
            if drive['status']!='PASSED_INDEPENDENT_R_JOINT_DRIVE':result={**result,'status':'UNKNOWN','reason':drive['status']}
    except ValueError as exc:result={'status':'UNKNOWN','reason':str(exc),'model_profile':PROFILE}
    return {'model_profile':PROFILE,'task':task,'spec':spec,'built':built,'result':result,'forward_drive':drive,'elapsed_seconds':time.perf_counter()-started}


def geometric_opening_status(values,tolerance):
    """Initial seam joins; every saved positive-angle pose is separated.

    Separation may decrease while remaining positive. Numerical resolution
    does not impose a physical minimum opening or a monotonicity condition.
    """
    if not values:return {'status':'UNKNOWN','reason':'NO_SEAM_HISTORY'}
    ordered=sorted(values);initial=[d for a,d in ordered if a==0];positive=[d for a,d in ordered if a>0]
    if any(not np.isfinite(d) or d<0 for a,d in ordered):return {'status':'UNKNOWN','reason':'INVALID_SEAM_DISTANCE'}
    if not initial or not positive:return {'status':'UNKNOWN','reason':'MISSING_INITIAL_OR_POSITIVE_POSE'}
    if max(initial)>tolerance:return {'status':'REJECTED','reason':'INITIAL_SEAM_NOT_CLOSED'}
    minimum=min(positive);status=noncontact_status(minimum,tolerance)
    return {'status':status,'reason':'GEOMETRIC_SEPARATION' if status=='PASSED' else 'CONTACT' if status=='REJECTED' else 'UNRESOLVED_POSITIVE_SEPARATION',
            'minimum_positive_sample_gap_mm':float(minimum),'positive_pose_count':len(positive)}
