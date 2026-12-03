"""One task and checker for both routes, including the new exterior restriction."""
import copy
from pathlib import Path
import numpy as np
from spatial_folding_wing.dual_route.storage import evidence,identity
from spatial_folding_wing.dual_route_v3.model import number,transform
from spatial_folding_wing.dual_route_v8.attachment import check as finite_check
from spatial_folding_wing.dual_route_v7.workflow import Environment as BaseEnvironment
from .unbounded import HalfStrip

SCHEMA='folding-wing-extended-task/v1'
ANGLE='WING_ROTATION_FROM_DEPLOYED_V1'
PROFILE='OUTWARD_INFINITE_PROFILE_SOLID_V1'
CHECKER='OWNER_FINITE_AND_UNBOUNDED_WINGS_V10'
ACCEPTED='ACCEPTED_SAMPLED_TASK'


def task_from_legacy(legacy,target):
    task=copy.deepcopy(legacy);task['schema']=SCHEMA;task.pop('target_angle_deg',None)
    task['task_id']=f'extended_reference_rotation{target}_v10';task['target_fold_angle_deg']=target
    task['angle_convention']=ANGLE
    task['wing_extension']={'profile':PROFILE,'G_outward_x_sign':-1,'W_outward_local_x_sign':1,
        'cap_source':'INSTALLATION_X_LIMITS_MINUS_LG_PLUS_LW','normal_bounds_source':'ACTUAL_OUTER_SKIN_PROFILE',
        'filled_exterior':True,'wing_wing_clearance_mm':0.}
    return task


def validate(task):
    if task.get('schema')!=SCHEMA or task.get('angle_convention')!=ANGLE:raise ValueError('Explicit original fold-rotation task required')
    if 'target_angle_deg' in task or 'target_wing_included_angle_deg' in task:raise ValueError('Ambiguous/included-angle task must not enter this profile')
    if not 0<task['target_fold_angle_deg']<180:raise ValueError('Current branch supports original fold rotation between0 and180deg')
    ext=task['wing_extension']
    if ext.get('profile')!=PROFILE or ext.get('G_outward_x_sign')!=-1 or ext.get('W_outward_local_x_sign')!=1 or ext.get('filled_exterior') is not True:
        raise ValueError('Declare the confirmed infinite exterior wing restriction')
    if ext['wing_wing_clearance_mm']<0:raise ValueError('Externally specified wing-wing clearance cannot be negative')
    identity(task)


def solver_task(task):
    validate(task);inner=copy.deepcopy(task);inner['schema']='folding-wing-multifamily-task/v3'
    inner['target_angle_deg']=inner.pop('target_fold_angle_deg');return inner


class Environment(BaseEnvironment):
    def __init__(self,task):
        self.external_task=copy.deepcopy(task)
        super().__init__(solver_task(task))
        from spatial_folding_wing.dual_route_v6.model import ROOT
        self.provenance.update(evidence(Path(__file__).parent.glob('*.py'),ROOT))


def extensions(task,skins):
    aircraft=task['aircraft'];r=aircraft['r'];co,si=(1-r*r)/(1+r*r),2*r/(1+r*r)
    normal=np.array([-si,co]);out={}
    for owner in ('G','W'):
        pts=np.array([[number(v) for v in p] for s in skins if s['owner']==owner for p in s['points']])
        levels=pts@normal
        x=-aircraft['LG'] if owner=='G' else aircraft['LW']
        out[owner]=HalfStrip.reference(owner,x,normal,float(levels.min()),float(levels.max()))
    return out


def extension_check(task,built,keep_rows=True):
    ext=extensions(task,built['skins']);tol=task['sampling']['tolerance_mm'];rows=[];minimum=float('inf')
    winggap=task['wing_extension']['wing_wing_clearance_mm'];rodgap=task['ordinary_clearance_mm']
    frames=built['frames'];ordered=[frames[0],frames[-1],*frames[1:-1]] if len(frames)>1 else frames
    for frame in ordered:
        posed={o:h.moved(*frame['poses'][o]) for o,h in ext.items()}
        values=[]
        for member in built['members']:
            p=transform([[number(v) for v in q] for q in member['points']],frame['poses'][member['owner']])
            for owner,h in posed.items():
                gap=h.segment_distance(*p)-number(member['radius'])
                values.append((member['id'],f'extension:{owner}',gap,rodgap,'LINK_EXTENSION'))
        for skin in built['skins']:
            p=transform([[number(v) for v in q] for q in skin['points']],frame['poses'][skin['owner']])
            opposite='W' if skin['owner']=='G' else 'G'
            values.append((skin['id'],f'extension:{opposite}',posed[opposite].polygon_distance(p),winggap,'SKIN_OPPOSITE_EXTENSION'))
        values.append(('extension:G','extension:W',posed['G'].distance(posed['W']),winggap,'EXTENSION_EXTENSION'))
        for first,second,gap,required,kind in values:
            row={'fold_angle_deg':frame['angle_deg'],'pair':[first,second],'kind':kind,'gap_mm':float(gap),'required_mm':required}
            if keep_rows:rows.append(row)
            minimum=min(minimum,float(gap-required))
            if gap<required-tol or (kind!='LINK_EXTENSION' and gap<=required+tol):
                return {'status':'SAMPLED_TASK_REJECTED','reason':'INFINITE_WING_EXTENSION_COLLISION','witness':row,
                    'pair_records':rows,'extension_geometry':{o:h.record() for o,h in ext.items()},'frames_checked':len({r['fold_angle_deg'] for r in rows})}
            if kind=='LINK_EXTENSION' and abs(gap-required)<=tol:
                return {'status':'UNKNOWN','reason':'EXTENSION_CLEARANCE_WITHIN_TOLERANCE','witness':row,'pair_records':rows}
    return {'status':ACCEPTED,'minimum_sampled_extension_margin_mm':minimum,'pair_records':rows,
        'pose_count':len(frames),'extension_geometry':{o:h.record() for o,h in ext.items()},
        'scope':'Genuine infinite half-strip distance at sampled poses; no finite-length surrogate or continuous certificate'}


def check(task,built,owner_joints):
    validate(task);base=finite_check(solver_task(task),built,owner_joints)
    if base['status']!=ACCEPTED:
        base['checker']=CHECKER;return base
    exterior=extension_check(task,built)
    if exterior['status']!=ACCEPTED:return {**exterior,'checker':CHECKER,'finite_check_status':base['status']}
    return {'status':ACCEPTED,'checker':CHECKER,'pose_count':base['pose_count'],
        'target_fold_angle_deg':task['target_fold_angle_deg'],'angle_convention':ANGLE,
        'minimum_sampled_ordinary_gap_mm':base['minimum_sampled_ordinary_gap_mm'],
        'minimum_sampled_extension_margin_mm':exterior['minimum_sampled_extension_margin_mm'],
        'finite_check':base,'extension_check':exterior,'scope':'Original wing rotation and infinite exterior-wing restriction; finite pose sampling'}
