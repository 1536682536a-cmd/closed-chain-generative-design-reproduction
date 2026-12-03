"""Finite actual-grounded-R repair actions;no invented feasible counterfactuals."""
import copy
import math
import numpy as np
from spatial_folding_wing.dual_route.storage import identity,task_key
from spatial_folding_wing.ideal_planar_v38.model import initial_geometry
from spatial_folding_wing.unit_moment.evaluation import velocity_ratio


def delta(record):
    return float(record.get('delta_deg',record.get('seed_delta_deg',0.)))


def motion_key(record):
    return identity({'task':task_key(record['task']),'spec':record['spec'],
        'drive_pair':record['drive_pair'],'drive_joint':record['drive_joint'],'delta_deg':delta(record)})


def geometry_key(record):return identity({'task':task_key(record['task']),'spec':record['spec']})


def action_features(source,candidate):
    if geometry_key(source)!=geometry_key(candidate):raise ValueError('Drive-repair action must preserve exact task/geometry/cut')
    adapter,built=initial_geometry(candidate['task'],candidate['spec'])
    old,new=delta(source),delta(candidate);pair=candidate['drive_pair']
    if 'G' not in pair or tuple(pair) not in map(tuple,adapter.pairs):
        if 'G' not in pair or tuple(reversed(pair)) not in map(tuple,adapter.pairs):raise ValueError('Actual grounded R required')
    body=next(b for b in pair if b!='G')
    try:ratio,_,_=velocity_ratio(adapter,built['initial_joints'],{b:(np.eye(2),np.zeros(2)) for b in adapter.bodies},pair)
    except (ValueError,np.linalg.LinAlgError):ratio=0.
    same=candidate['drive_joint']==source['drive_joint'];reverse=same and new*old<0
    kind=0 if same and new==old else 1 if reverse else 2 if not same else 3
    point=built['initial_joints'][candidate['drive_joint']];H=candidate['task']['aircraft']['H']
    return np.r_[float(same),float(reverse),new/180.,abs(new)/180.,(new-old)/180.,
        np.asarray(point)/H,np.clip(ratio,-20,20)/20.,np.clip(ratio*new/candidate['task']['target_fold_angle_deg'],-5,5)/5.,
        np.eye(4)[kind]].astype(np.float32)


def proposals(record,input_bounds=(.001,175.)):
    """Keep,reverse,switch grounded drive,and bounded travel changes.

    Initial derivative is only an order hint. Both signs remain addressable;
    none is pruned as physically impossible based on this local calculation.
    """
    adapter,built=initial_geometry(record['task'],record['spec']);old=delta(record);out=[]
    for j,pair in enumerate(adapter.pairs):
        if 'G' not in pair:continue
        for sign in (-1.,1.):
            for factor in (1.,.75,1.25):
                value=sign*min(input_bounds[1],max(input_bounds[0],abs(old)*factor))
                c=copy.deepcopy(record);c.update(drive_joint=list(built['initial_joints'])[j],drive_pair=list(pair),delta_deg=value)
                c['seed_delta_deg']=value
                c['repair_kind']='KEEP' if c['drive_joint']==record['drive_joint'] and value==old else 'REVERSE_DRIVE' if c['drive_joint']==record['drive_joint'] and value*old<0 and factor==1 else 'SWITCH_DRIVE' if c['drive_joint']!=record['drive_joint'] else 'INPUT_TRAVEL'
                c['repair_id']=motion_key(c);c['action_features']=action_features(record,c).tolist()
                out.append(c)
    return list({c['repair_id']:c for c in out}.values())
