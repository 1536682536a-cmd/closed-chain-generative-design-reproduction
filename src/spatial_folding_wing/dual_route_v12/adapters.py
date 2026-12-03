import numpy as np
from spatial_folding_wing.dual_route_v3.model import pose_angles
from spatial_folding_wing.dual_route_v6.adapters import GenericLinkage,material,mounts,registry as old_generic
from spatial_folding_wing.dual_route_v6_ports.support import audit as port_audit
from spatial_folding_wing.dual_route_v7.regularity import closure_audit
from spatial_folding_wing.dual_route_v11.workflow import registry as previous_registry
from .geometry import initial_joints
from .branches import continue_branch

GENERAL='sixbar_general_adaptive_v12'
GROUND='sixbar_ground_ternary_v12'

class AdaptiveSixbar(GenericLinkage):
    def build(self,environment,spec):
        p=initial_joints(spec);frames,audit=continue_branch(self,p,pose_angles(environment.task),environment.task,seconds=spec.get('closure_seconds',20))
        geometry,_=environment.geometry(spec['cut']);members=material(self,p,environment.task['fourbar_section'])
        built={'members':members,'intrinsic':{'initial_joints':{j:v.tolist() for j,v in p.items()},'members':members,'port_material_contract':environment.task['port_material']},
            'frames':frames,'skins':[s for s in geometry['objects'] if s['id'].startswith('skin:')],'mounts':mounts(self,p),'continuation_audit':audit}
        port=port_audit(built,self.owner_joints,environment.task['port_material'])
        if port['status']!='PASSED':raise ValueError('INVALID_PORT_MATERIAL:'+port['reason'])
        regular=closure_audit(self,built,environment.task)
        if regular['status']!='PASSED_SAMPLED_AND_NO_DETECTED_SIGN_CHANGE':raise ValueError(regular['status'])
        built['port_material_audit']=port;built['independent_coordinate_audit']=regular
        return built

def registry():
    values=previous_registry();sources=old_generic()
    for name,source in ((GENERAL,sources['sixbar_separated_ternaries']),(GROUND,sources['sixbar_ground_ternary'])):
        values[name]=AdaptiveSixbar(name,source.bodies,source.pairs)
    return values
