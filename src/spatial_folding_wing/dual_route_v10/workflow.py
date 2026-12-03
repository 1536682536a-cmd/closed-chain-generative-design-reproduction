"""Shared infinite-wing oracle for task retrieval, synthesis and accumulation.

Reuse v5 transactions and v6 round-robin/budget/recovery logic. No legacy case
is accepted into this campaign without the typed infinite-extension task.
"""
import copy
from pathlib import Path
import time
import numpy as np
from spatial_folding_wing.dual_route.storage import Library,read,write_new,evidence,evidence_current,identity
from spatial_folding_wing.dual_route_v3.adapters import topology_code
from spatial_folding_wing.dual_route_v3.model import task_key
from spatial_folding_wing.dual_route_v3.workflow import jsonable
from spatial_folding_wing.dual_route_v5.state import State,now
from spatial_folding_wing.dual_route_v6.workflow import Controller as BaseController
from spatial_folding_wing.dual_route_v6.model import ROOT
from spatial_folding_wing.dual_route_v7.workflow import registry as all_registry
from spatial_folding_wing.dual_route_v8.drive import forward_audit
from . import model
from .model import Environment,CHECKER,ACCEPTED
from .proposal import guided_seeds
from spatial_folding_wing.dual_route_v7.kinematics import registry as kinematic_registry


def registry():
    values=all_registry()
    return {f:values[f] for f in ('coupled_symmetric_linkage_ports_v6','coupler_fourbar_output_v7','sixbar_separated_constructive_v7')}


def validate_external(task):
    model.validate(task)
    ext=task['wing_extension']
    if ext.get('cap_source')!='INSTALLATION_X_LIMITS_MINUS_LG_PLUS_LW' or ext.get('normal_bounds_source')!='ACTUAL_OUTER_SKIN_PROFILE':
        raise ValueError('Unsupported extension geometry interpretation; declare a supported profile explicitly')


def store(library,raw_path,code):
    raw=read(raw_path);task=raw['task'];validate_external(task);a=registry()[raw['family']]
    if raw['result']['status']==ACCEPTED:
        drive=raw.get('drive') or raw.get('forward_drive')
        if raw['result'].get('checker')!=CHECKER or not drive or drive['status']!='PASSED_INDEPENDENT_R_JOINT_DRIVE':
            raise ValueError('Acceptance requires the new shared oracle and an independent R-joint drive record')
    topo=library.put('topologies',{'canonical_code':topology_code(a.bodies,a.pairs)},
        {'family':a.family,'body_ids':a.bodies,'joint_pairs':a.pairs})[0]
    instance=None
    if raw['built'] is not None:
        instance=library.put('instances',{'topology_id':topo,'geometry':raw['built']['intrinsic']},
            {'family':a.family,'topology_id':topo,'members':raw['built']['members']})[0]
    result=raw['result'];provenance={**code,**evidence([raw_path],ROOT)}
    metrics={k:v for k,v in result.items() if k not in ('finite_check','extension_check','pair_records','extension_geometry','attachment_audit')}
    key=task_key(task);spec_key=identity(raw['spec'])
    cid=library.put('cases',{'task_key':key,'family':a.family,'spec_key':spec_key,'checker':CHECKER,'evidence':provenance},
        {'task_key':key,'task':task,'family':a.family,'spec':raw['spec'],'spec_key':spec_key,'topology_id':topo,'instance_id':instance,
         'status':result['status'],'reason':result.get('reason'),'checker':CHECKER,'raw_record':raw_path.relative_to(ROOT).as_posix(),
         'evidence_sha256':provenance,'metrics':metrics})[0]
    return library.get('cases',cid)


def initialize(root,config_path):
    config=read(config_path);tasks=[read(ROOT/p) for p in config['tasks']]
    for task in tasks:validate_external(task)
    root.mkdir(parents=True,exist_ok=False);library=Library.create(root/'library');state=State(root)
    adapters=registry();families={f:[] for f in adapters};inputs=[config_path,*(ROOT/p for p in config['tasks'])]
    for entry in config['seed_sources']:
        folder=ROOT/entry['folder']
        for path in sorted(folder.glob(entry['pattern'])):
            raw=read(path);f=raw.get('family')
            if f in families and 'spec' in raw:
                if all(identity(s)!=identity(raw['spec']) for s in families[f]):families[f].append(raw['spec'])
                inputs.append(path)
    for family in ('coupler_fourbar_output_v7','sixbar_separated_constructive_v7'):
        from .proposal import ExtendedProposalScore
        score=ExtendedProposalScore(Environment(tasks[0]),kinematic_registry()[family])
        for x in list(guided_seeds(family))[:4]:
            spec=score.spec(x)
            if all(identity(s)!=identity(spec) for s in families[family]):families[family].append(spec)
    for raw_relative in config['import_checked_raw']:
        inputs.append(ROOT/raw_relative)
    sources={**Environment(tasks[0]).provenance,**evidence([*inputs,ROOT/'scripts/folding_wing_dual_route_v10.py',
        ROOT/'src/spatial_folding_wing/dual_route_v5/state.py'],ROOT)}
    frozen={'created_utc':now(),'config':config,'input_code_sha256':sources,'model_key':identity(sources)}
    write_new(root/'frozen.json',frozen);state.put_meta('frozen',frozen)
    domains={}
    for task in tasks:
        key=task_key(task);state.add_task(key,task);domains[key]={'families':copy.deepcopy(families),'diagnostics':{'scope':'Frozen seeds plus indexed bounded coordinate perturbations'}}
    write_new(root/'proposal_domains.json',domains);state.put_meta('domains_sha256',evidence([root/'proposal_domains.json'],ROOT))
    # Reuse only already executed NEW-profile records, including the failed old
    # fourbar. Sampling, angle and extension profile remain in exact task keys.
    step2_manifest=read(ROOT/config['import_manifest'])
    if not evidence_current(step2_manifest['source_sha256'],ROOT) or not evidence_current(step2_manifest['output_sha256'],ROOT):raise ValueError('Checked source records changed')
    imported=[]
    for relative in config['import_checked_raw']:
        case=store(library,ROOT/relative,step2_manifest['source_sha256']);imported.append(case['id'])
    write_new(root/'imported_cases.json',{'cases':imported,'scope':'No v8 finite-wing or v9 included-angle acceptance imported'})
    for a in adapters.values():library.put('topologies',{'canonical_code':topology_code(a.bodies,a.pairs)},
        {'family':a.family,'body_ids':a.bodies,'joint_pairs':a.pairs})
    state.close();return {'imported_cases':len(imported),'seed_counts':{f:len(s) for f,s in families.items()},'library':library.snapshot()}


def perturb(family,base,index):
    spec=copy.deepcopy(base);coordinate,offset_index=divmod(index,4);multipliers=(-2,-1,1,2)
    if family=='coupled_symmetric_linkage_ports_v6':
        if coordinate>=4:return None
        steps=(1.,1.,.2,.002);bounds=((-16,32),(-16,16),(-12,0),(.32,.64))
        values=np.array(spec['parameters'],dtype=float);values[coordinate]+=steps[coordinate]*multipliers[offset_index]
        if not bounds[coordinate][0]<=values[coordinate]<=bounds[coordinate][1]:return False
        spec['parameters']=values.tolist();spec['cut']['x0_mm']=float(values[2]);return spec
    fields=('A','B','C','D')
    values=np.r_[[v for j in fields for v in spec['joints'][j]],spec['cut']['x0_mm']] if 'fourbar' in family else np.r_[np.array(spec['construction_points_mm']).ravel(),spec['cut']['x0_mm']]
    if coordinate>=len(values):return None
    step=.25 if coordinate==len(values)-1 else 2.
    values[coordinate]+=step*multipliers[offset_index]
    lo,hi=(-12,0) if coordinate==len(values)-1 else ((-90,24) if coordinate%2==0 else (20,286))
    if not lo<=values[coordinate]<=hi:return False
    if 'fourbar' in family:spec['joints']={j:values[2*i:2*i+2].tolist() for i,j in enumerate(fields)}
    else:spec['construction_points_mm']=values[:-1].reshape(-1,2).tolist()
    spec['cut']['x0_mm']=float(values[-1]);return spec


class Controller(BaseController):
    def __init__(self,root):
        super().__init__(root);self.adapters=registry()
        first=next(iter(self.domains.values()))
        for row in self.state.db.execute('SELECT key FROM tasks'):
            if row[0] not in self.domains:self.domains[row[0]]=copy.deepcopy(first)

    def environment(self,key):
        if key not in self.environments:self.environments[key]=Environment(self.state.task(key))
        return self.environments[key]

    def add_external_task(self,task):
        validate_external(task);key=task_key(task)
        self.state.add_task(key,task)
        if key not in self.domains:self.domains[key]=copy.deepcopy(next(iter(self.domains.values())))
        path=self.root/'task_inputs'/f'{key}.json'
        if not path.exists():write_new(path,task)
        return key

    def fill(self,key,family):
        self.state.db.execute('INSERT OR IGNORE INTO streams(task,family) VALUES(?,?)',(key,family))
        cursor=self.state.db.execute('SELECT cursor FROM streams WHERE task=? AND family=?',(key,family)).fetchone()[0]
        seeds=self.domains[key]['families'][family]
        while seeds:
            if cursor<len(seeds):spec=copy.deepcopy(seeds[cursor])
            else:spec=perturb(family,seeds[0],cursor-len(seeds))
            if spec is None:break
            cursor+=1
            self.state.db.execute('UPDATE streams SET cursor=? WHERE task=? AND family=?',(cursor,key,family));self.state.db.commit()
            if spec is False:continue
            self.state.enqueue(key,family,spec,origin='FROZEN_SEED_OR_INDEXED_COORDINATE_PERTURBATION');return True
        return False

    def evaluate(self,job,folder):
        task=self.state.task(job['task']);validate_external(task);family=job['family'];spec=job['payload']['spec'];path=folder/f"attempt_{job['attempt_id']:06d}.json"
        cache_key=(job['task'],family,identity(spec));cached=self.cache.get(cache_key)
        if cached and evidence_current(cached['evidence_sha256'],ROOT):
            write_new(path,{'status':'CACHED','case_id':cached['id'],'raw_record':cached['raw_record'],'checker':CHECKER});return cached['status'],path,0
        env=self.environment(job['task']);a=self.adapters[family];started=time.perf_counter();built=None;drive=None
        try:
            if any(not task['cut_bounds'][field][0]<=spec['cut'][field]<=task['cut_bounds'][field][1] for field in ('x0_mm','s')):
                result={'status':'SAMPLED_TASK_REJECTED','reason':'CUT_OUTSIDE_EXTERNAL_TASK_DOMAIN'}
            else:
                built=a.build(env,spec);result=model.check(task,built,a.owner_joints)
                if result['status']==ACCEPTED:
                    drive=forward_audit(a,built,env.task,seconds=30)
                    if drive['status']!='PASSED_INDEPENDENT_R_JOINT_DRIVE':result={'status':'UNKNOWN','reason':drive['status'],'checker':CHECKER}
        except ValueError as error:result={'status':'UNKNOWN','reason':str(error),'checker':CHECKER}
        write_new(path,{'task':task,'family':family,'spec':spec,'origin':job['payload']['origin'],'built':jsonable(built),
            'result':result,'forward_drive':drive,'elapsed_seconds':time.perf_counter()-started})
        case=store(self.library,path,self.frozen['input_code_sha256'])
        if case['status'] in (ACCEPTED,'SAMPLED_TASK_REJECTED'):self.cache[cache_key]=case
        return case['status'],path,1

    def run(self,key,mode,batches=1,seconds=180):
        if seconds<=0:raise ValueError('Positive invocation budget required')
        self.state.recover();results=[];started=time.perf_counter();retrieval_used=0.;retrieval_allotment=0.
        if mode=='solve':
            if len({c['topology_id'] for c in self.selected(key)})<self.config['wanted_topologies']:
                retrieval_allotment=min(seconds*.25,self.config['retrieval_total_seconds'])
                ids={f:[] for f in self.adapters}
                for family in self.adapters:
                    pool=sorted((c for c in self.cache.values() if c['family']==family and c['status']==ACCEPTED and c['task_key']!=key
                                 and evidence_current(c['evidence_sha256'],ROOT)),key=lambda c:c['spec_key'])
                    for case in pool[:self.config['task_retrieval_per_family']]:
                        ids[family].append(self.state.enqueue(key,family,case['spec'],origin='NEW_PROFILE_LIBRARY_RETRIEVAL')[0])
                tick=time.perf_counter()
                results.append(self.batch(key,'retrieval',{'validations_per_family':self.config['task_retrieval_per_family'],'seconds_per_family':10},tick+retrieval_allotment,ids))
                retrieval_used=time.perf_counter()-tick
                # Even one indivisible retrieval check overrunning its allotted
                # time never consumes the protected core duration.
                core_duration=seconds-min(retrieval_used,retrieval_allotment)
                results.append(self.batch(key,'targeted',self.config['task_budget'],time.perf_counter()+core_duration))
        else:
            deadline=time.perf_counter()+seconds
            for _ in range(batches):
                if time.perf_counter()>=deadline or (self.root/'STOP').exists():break
                results.append(self.batch(key,'discovery',self.config['discovery_budget'],deadline))
        selected=self.selected(key);count=len({c['topology_id'] for c in selected})
        result={'mode':mode,'task_key':key,'state':'FEASIBLE_CANDIDATES_AVAILABLE' if selected else 'SEARCH_INCOMPLETE','selected':selected,
            'found_topologies':count,'diversity_target_met':count>=self.config['wanted_topologies'],'batches':results,'queue':self.state.summary(),
            'library':self.library.snapshot(),'checker':CHECKER,'angle_convention':model.ANGLE,'extension_profile':model.PROFILE,
            'budget_usage':{'elapsed_seconds':time.perf_counter()-started,'retrieval_seconds':retrieval_used,
                'retrieval_time_allotment_seconds':retrieval_allotment,'protected_core_time_seconds':seconds-retrieval_allotment if mode=='solve' else None,
                'atomic_check_overrun_policy':'Finish the current truthful oracle; record elapsed duration. Retrieval overrun never reduces the protected core duration.'},
            'scope':'Bounded resumable candidate generation. A remaining diversity gap, exhausted budget/domain or UNKNOWN is not task infeasibility.'}
        folder=self.root/'invocations';folder.mkdir(exist_ok=True)
        write_new(folder/f"invocation_{len(list(folder.glob('*.json')))+1:06d}.json",result)
        return result
