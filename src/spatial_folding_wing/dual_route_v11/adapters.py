"""General sixbar dimensions reuse the existing analytic-Jacobian closure solver."""
from spatial_folding_wing.dual_route_v6.adapters import GenericLinkage,registry as v6_registry
from spatial_folding_wing.dual_route_v7.regularity import closure_audit
from spatial_folding_wing.dual_route_v8.attachment import audit as attachment_audit
from spatial_folding_wing.dual_route_v6_ports.support import audit as material_audit
from spatial_folding_wing.dual_route_v10.workflow import registry as old_registry

GENERAL='sixbar_general_nonparallel_v11'


class GeneralSixbar(GenericLinkage):
    def __init__(self):
        source=v6_registry()['sixbar_separated_ternaries']
        super().__init__(GENERAL,source.bodies,source.pairs)

    def build(self,environment,spec):
        built=super().build(environment,spec)
        m=material_audit(built,self.owner_joints,environment.task['port_material'])
        if m['status']!='PASSED':raise ValueError('INVALID_PORT_MATERIAL:'+m['reason'])
        regular=closure_audit(self,built,environment.task)
        if regular['status']!='PASSED_SAMPLED_AND_NO_DETECTED_SIGN_CHANGE':raise ValueError(regular['status'])
        built['port_material_audit']=m;built['independent_coordinate_audit']=regular
        built['intrinsic']['port_material_contract']=environment.task['port_material']
        return built


def registry():
    old=old_registry()
    return {'coupled_symmetric_linkage_ports_v6':old['coupled_symmetric_linkage_ports_v6'],
            'coupler_fourbar_output_v7':old['coupler_fourbar_output_v7'],GENERAL:GeneralSixbar()}
