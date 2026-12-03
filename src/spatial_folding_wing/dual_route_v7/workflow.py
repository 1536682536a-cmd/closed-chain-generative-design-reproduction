"""Reuse the persistent dual-route controller with bounded v7 proposal domains."""
import copy
from pathlib import Path
import shutil

from spatial_folding_wing.dual_route.storage import Library,read,write_new,evidence,identity
from spatial_folding_wing.dual_route_v3.adapters import topology_code
from spatial_folding_wing.dual_route_v3.model import task_key
from spatial_folding_wing.dual_route_v5.state import State,now
from spatial_folding_wing.dual_route_v6.workflow import Controller as InheritedController
from spatial_folding_wing.dual_route_v6.model import ROOT
from spatial_folding_wing.dual_route_v6_ports.support import Environment as InheritedEnvironment,registry as inherited_registry
from .kinematics import registry as new_registry
from .regularity import closure_audit


class Environment(InheritedEnvironment):
    def __init__(self,task):
        super().__init__(task)
        self.provenance.update(evidence(Path(__file__).parent.glob('*.py'),ROOT))


class RegularAdapter:
    def __init__(self,base):
        self.base=base
        self.family,self.bodies,self.pairs,self.owner_joints=base.family,base.bodies,base.pairs,base.owner_joints

    def build(self,environment,spec):
        built=self.base.build(environment,spec)
        diagnostic=closure_audit(self.base,built,environment.task)
        if diagnostic['status']!='PASSED_SAMPLED_AND_NO_DETECTED_SIGN_CHANGE':
            raise ValueError(diagnostic['status'])
        built['independent_coordinate_audit']=diagnostic
        return built


def registry():
    return {**inherited_registry(),**{f:RegularAdapter(a) for f,a in new_registry().items()}}


def initialize(root,config_path):
    config=read(config_path);source=ROOT/config['source_campaign']
    task=read(ROOT/config['task_file']);environment=Environment(task)
    source_library=Library(source/'library')
    # Read and verify every seal before copying immutable records. Raw evidence
    # keeps its original locator, so no old numerical run is repeated or moved.
    source_records={kind:source_library.records(kind) for kind in Library.kinds}
    root.mkdir(parents=True,exist_ok=False);library=Library.create(root/'library')
    copied=[]
    for kind,records in source_records.items():
        for record in records:
            p=source/'library'/kind/f"{record['id']}.json"
            shutil.copyfile(p,root/'library'/kind/p.name);copied.append(p)
    adapters=registry();domain={family:[] for family in adapters}
    input_paths=[config_path,ROOT/config['task_file'],source/'frozen.json',*copied]
    for relative in config['proposal_checks']:
        path=ROOT/relative;record=read(path);input_paths.append(path)
        domain[record['family']].append(record['spec'])
    # Small trace-derived alternatives are frozen once. They are proposals,
    # including failures/unknowns; acceptance is never inherited from the score.
    for relative in config['proposal_traces']:
        import json
        path=ROOT/relative;input_paths.append(path)
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        family=next(f for f in new_registry() if ('fourbar' in f)==('fourbar' in relative))
        from .proposal import ProposalScore
        score=ProposalScore(environment,new_registry()[family])
        for row in sorted(rows,key=lambda r:r['value'],reverse=True):
            spec=score.spec(row['x'])
            if all(identity(spec)!=identity(old) for old in domain[family]):domain[family].append(spec)
            if len(domain[family])>=config['proposals_per_new_family']:break
    code={**environment.provenance,**evidence([*input_paths,ROOT/'scripts/folding_wing_dual_route_v7.py',
          ROOT/'src/spatial_folding_wing/dual_route_v5/state.py'],ROOT)}
    frozen={'config':config,'input_code_sha256':code,'model_key':identity(code),'created_utc':now(),
            'imported_source_library':source_library.snapshot(),'scope':'Immutable inherited cases plus independently checked v7 backends'}
    write_new(root/'frozen.json',frozen);state=State(root);state.put_meta('frozen',frozen)
    key=task_key(task);state.add_task(key,task)
    write_new(root/'proposal_domains.json',{key:{'families':domain,'diagnostics':{'source':'Frozen optimizer proposals; no repeated original A-grid'}}})
    state.put_meta('domains_sha256',evidence([root/'proposal_domains.json'],ROOT))
    inventory=[]
    for family,a in adapters.items():
        topo=library.put('topologies',{'canonical_code':topology_code(a.bodies,a.pairs)},
            {'family':family,'body_ids':a.bodies,'joint_pairs':a.pairs,'level':'FINITE_MATERIAL_AND_KINEMATIC_ADAPTER_AVAILABLE'})[0]
        inventory.append({'family':family,'topology_id':topo,'body_count':len(a.bodies),'joint_count':len(a.pairs)})
    write_new(root/'capability_inventory.json',inventory);state.close()
    return {'task_key':key,'imported':source_library.snapshot(),'proposal_counts':{f:len(p) for f,p in domain.items()}}


class Controller(InheritedController):
    def __init__(self,root):
        super().__init__(root)
        self.adapters=registry()

    def environment(self,key):
        if key not in self.environments:self.environments[key]=Environment(self.state.task(key))
        return self.environments[key]
