"""Reuse closure kernels while preserving the positive control's finite material."""
import copy
from functools import lru_cache
import numpy as np
from spatial_folding_wing.dual_route.storage import read,identity
from spatial_folding_wing.dual_route_v3.model import number,pose_angles
from spatial_folding_wing.dual_route_v3.adapters import DoubleParallelogram,capsule
from spatial_folding_wing.dual_route_v6.adapters import GenericLinkage,material,mounts
from spatial_folding_wing.dual_route_v6.model import ROOT
from spatial_folding_wing.dual_route_v6_ports.support import audit as port_audit
from spatial_folding_wing.dual_route_v7.regularity import closure_audit
from spatial_folding_wing.dual_route_v12.branches import continue_branch
from spatial_folding_wing.dual_route_v12.adapters import registry as previous_registry
from spatial_folding_wing.dual_route_v12.geometry import initial_joints

NATIVE='native_graph_general_v13'
ENUM='enumerated_r_linkage_v13'
SOURCE='results/folding_wing_infinite_extension_v10/step2_recheck/native140.json'

@lru_cache(maxsize=1)
def native_source():
    raw=read(ROOT/SOURCE);p={j:np.asarray(v,float) for j,v in raw['built']['frames'][0]['joints'].items()};bindings=[]
    for m in raw['built']['members']:
        ports=[]
        for point in m['points']:
            point=np.array([number(v) for v in point]);j=min(p,key=lambda k:np.linalg.norm(p[k]-point))
            if np.linalg.norm(p[j]-point)>1e-7:raise ValueError('Native material endpoint not bound to a known port')
            ports.append(j)
        bindings.append({'id':m['id'],'owner':m['owner'],'ports':ports,'radius_mm':number(m['radius'])})
    return raw,bindings

def native_spec():
    raw,bindings=native_source();p=raw['built']['frames'][0]['joints']
    return {'family':NATIVE,'joint_positions_mm':[copy.deepcopy(p[f'J{i}']) for i in range(1,8)],'cut':copy.deepcopy(raw['spec']['cut']),
        'material_profile':'UNCHANGED_NATIVE_FINITE_PORT_BINDINGS_V13','material_bindings':copy.deepcopy(bindings),'closure_seconds':20}

def apply_paths(built,spec):
    result=copy.deepcopy(built);paths=spec.get('rigid_paths',{})
    if not paths:return result
    known={m['id']:m for m in result['members']}
    for name,path in paths.items():
        if name not in known or not name.startswith('body:'):raise ValueError('Rigid paths may replace existing material cores only')
        old=known[name];q=np.asarray(path,float);p=np.array([[number(v) for v in v] for v in old['points']])
        if q.ndim!=2 or q.shape[1]!=2 or not 2<=len(q)<=32 or not np.isfinite(q).all():raise ValueError('Finite bounded rigid path required')
        if max(np.linalg.norm(q[0]-p[0]),np.linalg.norm(q[-1]-p[-1]))>1e-7:raise ValueError('Rigid path endpoints must preserve original port attachments')
        if np.any(np.linalg.norm(np.diff(q,axis=0),axis=1)<1e-9):raise ValueError('Degenerate path segment')
        new=[capsule(name+f':seg{i}',old['owner'],a,b,number(old['radius'])) for i,(a,b) in enumerate(zip(q[:-1],q[1:]))]
        result['members']=[m for m in result['members'] if m['id']!=name]+new
    result['intrinsic']={**result['intrinsic'],'members':result['members'],'rigid_paths':copy.deepcopy(paths)}
    return result

class GeneralAdapter(GenericLinkage):
    def build(self,environment,spec):
        p=initial_joints(spec)
        if set(p)!=set(j for ports in self.owner_joints.values() for j in ports):raise ValueError('All declared joint positions required')
        frames,continuation=continue_branch(self,p,pose_angles(environment.task),environment.task,seconds=spec.get('closure_seconds',20))
        if self.family==NATIVE:
            _,bindings=native_source()
            if identity(spec.get('material_bindings'))!=identity(bindings):raise ValueError('Positive-control material widths, eyes and port bindings must stay unchanged')
            members=[capsule(m['id'],m['owner'],p[m['ports'][0]],p[m['ports'][1]],m['radius_mm']) for m in bindings]
        else:members=material(self,p,environment.task['fourbar_section'])
        g,_=environment.geometry(spec['cut'])
        built={'members':members,'mounts':mounts(self,p),'skins':[s for s in g['objects'] if s['id'].startswith('skin:')],
            'frames':frames,'continuation_audit':continuation,'intrinsic':{'initial_joints':{j:v.tolist() for j,v in p.items()},'members':members,'material_profile':spec.get('material_profile','TASK_UNIFORM_SECTION')}}
        built=apply_paths(built,spec)
        port=port_audit(built,self.owner_joints,environment.task['port_material'])
        if port['status']!='PASSED':raise ValueError('INVALID_PORT_MATERIAL:'+port['reason'])
        audit=closure_audit(self,built,environment.task)
        if audit['status']!='PASSED_SAMPLED_AND_NO_DETECTED_SIGN_CHANGE':raise ValueError(audit['status'])
        built['port_material_audit']=port;built['independent_coordinate_audit']=audit
        return built

class PathAdapter:
    def __init__(self,base):
        self.base=base;self.family=base.family;self.bodies=base.bodies;self.pairs=base.pairs;self.owner_joints=base.owner_joints
    def build(self,env,spec):
        built=apply_paths(self.base.build(env,spec),spec);audit=port_audit(built,self.owner_joints,env.task['port_material'])
        if audit['status']!='PASSED':raise ValueError('INVALID_PORT_MATERIAL:'+audit['reason'])
        built['path_material_audit']=audit;return built

def adapter_for(spec):
    if spec['family']==NATIVE:
        a=DoubleParallelogram();return GeneralAdapter(NATIVE,a.bodies,a.pairs)
    if spec['family']==ENUM:return GeneralAdapter(ENUM,spec['graph']['body_ids'],spec['graph']['joint_pairs'])
    return PathAdapter(previous_registry()[spec['family']])
