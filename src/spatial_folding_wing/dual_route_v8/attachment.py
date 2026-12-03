"""Require an actual owner-side mounting model before accepting a folding wing.

The reference direct-mount profile locates fixed mounts in the fixed wing and
output mounts in the moving wing. A remote rigid bracket is not supplied by
merely giving disconnected objects the same owner tag. Explicit extensions
would need their own finite geometry and checks in a later profile.
"""
import numpy as np
from scipy.spatial import ConvexHull
from spatial_folding_wing.dual_route_v3.model import number


def owner_regions(skins):
    result={}
    for owner in ('G','W'):
        points=np.array([[number(v) for v in p] for s in skins if s['owner']==owner for p in s['points']])
        if len(points)<3:raise ValueError('OWNER_WING_REGION_NOT_AVAILABLE:'+owner)
        hull=ConvexHull(points)
        result[owner]={'vertices_mm':points[hull.vertices].tolist(),'halfplanes':hull.equations.tolist()}
    return result


def audit(built,owner_joints,tolerance=1e-8):
    regions=owner_regions(built['skins']);initial=built['frames'][0]['joints'];checks=[];violations=[]
    for owner in ('G','W'):
        H=np.array(regions[owner]['halfplanes'])
        for joint in owner_joints[owner]:
            point=np.array(initial[joint]);excess=float(np.max(H[:,:2]@point+H[:,2]))
            row={'owner':owner,'joint':joint,'point_mm':point.tolist(),'maximum_owner_halfplane_excess_mm':excess,
                 'inside_own_wing':excess<-tolerance}
            checks.append(row)
            if not row['inside_own_wing']:violations.append({'reason':'MOUNT_OUTSIDE_OWN_WING',**row})
        # Complete G/W mounting cores and eyes must fit their declared wing;
        # intermediate moving links retain the existing overall-cavity rule.
        for member in (m for m in built['members'] if m['owner']==owner):
            p=np.array([[number(v) for v in q] for q in member['points']]);radius=number(member['radius'])
            excess=float(np.max(p@H[:,:2].T+H[:,2]+radius))
            if excess>tolerance:violations.append({'reason':'OWNER_MOUNT_ENVELOPE_OUTSIDE_OWN_WING',
                'owner':owner,'object':member['id'],'maximum_owner_halfplane_excess_mm':excess})
    return {'status':'PASSED_DIRECT_OWNER_ATTACHMENT' if not violations else 'REJECTED_DIRECT_OWNER_ATTACHMENT',
            'profile':'REFERENCE_CONVEX_WING_DIRECT_MOUNT_V8','regions':regions,'mount_checks':checks,'violations':violations,
            'scope':'Direct mounting in each owner wing. Convex reference profiles only; remote bracket attachment is unproven unless explicitly modeled.'}


def check(task,built,owner_joints):
    from spatial_folding_wing.dual_route_v6.model import check as old_check
    attachment=audit(built,owner_joints,task['sampling']['tolerance_mm'])
    if attachment['status']!='PASSED_DIRECT_OWNER_ATTACHMENT':
        return {'status':'SAMPLED_TASK_REJECTED','reason':'OWNER_WING_ATTACHMENT_INVALID',
                'attachment_audit':attachment,'checker':'OWNER_ATTACHMENT_AND_COMMON_FINITE_V8'}
    result=old_check(task,built,owner_joints)
    result['attachment_audit']=attachment
    result['checker']='OWNER_ATTACHMENT_AND_COMMON_FINITE_V8'
    return result
