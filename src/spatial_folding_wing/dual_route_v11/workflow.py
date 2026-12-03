"""Versioned live proposal streams on the existing two-route transaction engine."""
from collections import Counter
import copy
from pathlib import Path
import time
import numpy as np
from spatial_folding_wing.dual_route.storage import Library,read,write_new,evidence,evidence_current,identity
from spatial_folding_wing.dual_route_v3.adapters import topology_code
from spatial_folding_wing.dual_route_v3.model import task_key
from spatial_folding_wing.dual_route_v5.state import State,now
from spatial_folding_wing.dual_route_v6.model import ROOT
from spatial_folding_wing.dual_route_v10.workflow import Controller as PreviousController,registry as previous_registry,validate_external,perturb
from spatial_folding_wing.dual_route_v10.model import Environment,CHECKER,ACCEPTED
from .adapters import registry as new_registry,GENERAL
from .construction import Context
from .comparison import evaluate as evaluate_layout


def registry():
    # Keep the special parallel sixbar as well as its general dimensional backend.
    return {**previous_registry(),**new_registry()}


def store(library,raw_path,code):
    raw=read(raw_path);task=raw['task'];validate_external(task);a=registry()[raw['family']]
    if raw['result']['status']==ACCEPTED:
        drive=raw.get('forward_drive') or raw.get('drive')
        if raw['result'].get('checker')!=CHECKER or not drive or drive['status']!='PASSED_INDEPENDENT_R_JOINT_DRIVE':
            raise ValueError('Accepted case needs shared infinite-wing oracle and independent drive')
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
    source_library=Library(ROOT/config['reuse_library']);source_snapshot=source_library.snapshot()
    comparison=ROOT/config['comparison'];manifest=read(comparison/'manifest.json')
    if not evidence_current(manifest['source_sha256'],ROOT) or not evidence_current(manifest['output_sha256'],ROOT):raise ValueError('Comparison evidence changed')
    families={f:[] for f in registry()};seed_meta={};source_records=[]
    for case in source_library.records('cases'):
        if not evidence_current(case['evidence_sha256'],ROOT):raise ValueError('Old evidence changed')
        if case['checker']!=CHECKER:raise ValueError('Only matching infinite-wing cases can be reused')
        if case['family'] in families and all(identity(s)!=case['spec_key'] for s in families[case['family']]):families[case['family']].append(case['spec'])
    for path in sorted(comparison.glob('*/proposals.json')):
        for row in read(path)['candidates']:
            f=row['spec'].get('family',read(path)['family']);spec=row['spec'];seed_meta[identity(spec)]=row['metadata']
            if all(identity(s)!=identity(spec) for s in families[f]):families[f].append(spec)
    # Put the new construction seeds first, without discarding the older pool.
    for family in families:families[family].sort(key=lambda s:0 if identity(s) in seed_meta else 1)
    for kind in Library.kinds:source_records.extend((source_library.path/kind).glob('*.json'))
    inputs=[config_path,comparison/'manifest.json',*comparison.glob('*/proposals.json'),*source_records,*(ROOT/p for p in config['tasks'])]
    sources=[*Path(__file__).parent.glob('*.py'),ROOT/'scripts/folding_wing_dual_route_v11.py',ROOT/'scripts/run_folding_wing_routes_v11.py']
    code={**Environment(tasks[0]).provenance,**evidence([*inputs,*sources,ROOT/'src/spatial_folding_wing/dual_route_v5/state.py'],ROOT)}
    root.mkdir(parents=True,exist_ok=False);library=Library.create(root/'library');state=State(root)
    imported={}
    for kind in sorted(Library.kinds):
        rows=source_library.records(kind)
        for row in rows:
            payload={k:v for k,v in row.items() if k not in ('schema','id','identity','record_sha256')}
            key,_=library.put(kind,row['identity'],payload)
            assert library.get(kind,key)==row
        imported[kind]=len(rows)
    # Import the executed coarse-task comparison, including all UNKNOWN records.
    comparison_cases=[]
    for path in sorted(comparison.glob('*/check_*.json')):
        comparison_cases.append(store(library,path,manifest['source_sha256'])['id'])
    for a in registry().values():library.put('topologies',{'canonical_code':topology_code(a.bodies,a.pairs)},
        {'family':a.family,'body_ids':a.bodies,'joint_pairs':a.pairs})
    frozen={'created_utc':now(),'config':config,'input_code_sha256':code,'model_key':identity(code)}
    write_new(root/'frozen.json',frozen);state.put_meta('frozen',frozen)
    domains={}
    for task in tasks:
        key=task_key(task);state.add_task(key,task);domains[key]={'families':copy.deepcopy(families),'seed_metadata':seed_meta,
            'diagnostics':{'scope':'Reuse old dimensions; interleave frozen seeds with indexed live endpoint construction'}}
    write_new(root/'proposal_domains.json',domains);state.put_meta('domains_sha256',evidence([root/'proposal_domains.json'],ROOT))
    for path in sources:
        target=root/'executed_source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    write_new(root/'imported_cases.json',{'source_snapshot':source_snapshot,'reused_sealed_records':imported,
        'comparison_cases':comparison_cases,'scope':'Original cases unchanged; UNKNOWN retained; new task sampling requires its own check.'})
    state.close();return {'imports':imported,'comparison_cases':len(comparison_cases),'seeds':{f:len(s) for f,s in families.items()},'library':library.snapshot()}


class Controller(PreviousController):
    def __init__(self,root):
        super().__init__(root);self.adapters=registry();self.contexts={}

    def cursor(self,key,family):
        self.state.db.execute('INSERT OR IGNORE INTO streams(task,family) VALUES(?,?)',(key,family));self.state.db.commit()
        return self.state.db.execute('SELECT cursor FROM streams WHERE task=? AND family=?',(key,family)).fetchone()[0]

    def fill(self,key,family):
        cursor=self.cursor(key,family);seeds=self.domains[key]['families'][family];live=family in ('coupler_fourbar_output_v7',GENERAL)
        if live and cursor>=self.config['live_generation']['stream_cursor_limit']:return {'advanced':False,'raw_attempts':0}
        seed_index=cursor//2 if live and cursor<2*len(seeds) and cursor%2==0 else None
        if not live:
            spec=copy.deepcopy(seeds[cursor]) if cursor<len(seeds) else perturb(family,seeds[0],cursor-len(seeds)) if seeds else None
            if spec is None:return {'advanced':False,'raw_attempts':0}
            meta={'method':'REUSED_SEED_OR_INDEXED_COORDINATE'};rows=[(cursor,spec,meta)]
        elif seed_index is not None:
            spec=copy.deepcopy(seeds[seed_index]);meta=self.domains[key].get('seed_metadata',{}).get(identity(spec),{'method':'REUSED_SEED'})
            rows=[(cursor,spec,meta)]
        else:
            if key not in self.contexts:self.contexts[key]=Context(self.environment(key),self.config['generator_domain'])
            ctx=self.contexts[key];rows=[];tick=time.perf_counter()
            for index in range(cursor,min(cursor+self.config['live_generation']['attempts_per_turn'],self.config['live_generation']['stream_cursor_limit'])):
                # Stop before a seed slot so raw generation never skips a saved seed.
                if index>cursor and index<2*len(seeds) and index%2==0:break
                path=self.root/'generation'/key/family/f'{index:09d}.json'
                if path.exists():
                    row=read(path);spec,meta=row['spec'],row['metadata']
                else:
                    rng=np.random.default_rng(int(identity([key,family,index,self.config['live_generation']['seed']])[:16],16))
                    spec,meta=ctx.make(family,rng,'endpoint',self.adapters[family])
                    write_new(path,{'task_key':key,'family':family,'cursor':index,'spec':spec,'metadata':meta})
                rows.append((index,spec,meta))
                if time.perf_counter()-tick>=self.config['live_generation']['seconds_per_turn']:break
            valid=[r for r in rows if r[1] is not None]
            chosen=max(valid,key=lambda r:r[2]['initial_material_proposal_margin_mm']) if valid else None
            spec=chosen[1] if chosen else None;meta=chosen[2] if chosen else None
        fresh=False
        if spec is not None and spec is not False:
            _,fresh=self.state.enqueue(key,family,spec,origin='V11_PERSISTED_SEED_OR_LIVE_ENDPOINT',extra={'proposal_metadata':meta})
        next_cursor=rows[-1][0]+1
        self.state.db.execute('UPDATE streams SET cursor=? WHERE task=? AND family=?',(next_cursor,key,family));self.state.db.commit()
        return {'advanced':True,'raw_attempts':len(rows) if live and seed_index is None else 0,'new_jobs':int(fresh)}

    def evaluate(self,job,folder):
        task=self.state.task(job['task']);validate_external(task);family=job['family'];spec=job['payload']['spec'];path=folder/f"attempt_{job['attempt_id']:06d}.json"
        cache_key=(job['task'],family,identity(spec));cached=self.cache.get(cache_key)
        if cached and evidence_current(cached['evidence_sha256'],ROOT):
            write_new(path,{'status':'CACHED','case_id':cached['id'],'raw_record':cached['raw_record'],'checker':CHECKER});return cached['status'],path,0
        if any(not task['cut_bounds'][field][0]<=spec['cut'][field]<=task['cut_bounds'][field][1] for field in ('x0_mm','s')):
            raw={'task':task,'family':family,'spec':spec,'built':None,'result':{'status':'SAMPLED_TASK_REJECTED','reason':'CUT_OUTSIDE_EXTERNAL_TASK_DOMAIN','checker':CHECKER}}
        else:raw=evaluate_layout(task,self.adapters[family],spec,job['payload'].get('proposal_metadata'))
        raw['origin']=job['payload']['origin'];write_new(path,raw);case=store(self.library,path,self.frozen['input_code_sha256'])
        if case['status'] in (ACCEPTED,'SAMPLED_TASK_REJECTED'):self.cache[cache_key]=case
        return case['status'],path,1

    def batch(self,key,mode,budget,deadline,only_ids=None):
        serial=self.state.db.execute('INSERT INTO batches(started) VALUES(?)',(now(),)).lastrowid;self.state.db.commit()
        name=f'batch_{serial:06d}';folder=self.library.new_run(name)
        write_new(folder/'frozen.json',{'task':self.state.task(key),'mode':mode,'budget':budget,'model_key':self.frozen['model_key'],'started_utc':now(),'queue_before':self.state.summary()})
        counts={f:Counter() for f in self.adapters};elapsed={f:0. for f in self.adapters}
        while time.perf_counter()<deadline and not (self.root/'STOP').exists():
            advanced=False
            for family in self.adapters:
                if time.perf_counter()>=deadline or (self.root/'STOP').exists():break
                if counts[family]['validations']>=budget['validations_per_family'] or elapsed[family]>=budget['seconds_per_family']:continue
                tick=time.perf_counter();job=self.state.take(key,family,'evaluate',name,only_ids.get(family,[]) if only_ids is not None else None)
                if job is None and only_ids is None:
                    progress=self.fill(key,family);advanced|=progress['advanced'];counts[family]['generation_attempts']+=progress['raw_attempts']
                    job=self.state.take(key,family,'evaluate',name)
                if job is not None:
                    advanced=True
                    try:status,path,fresh=self.evaluate(job,folder)
                    except Exception as error:
                        path=folder/f"failure_{job['attempt_id']:06d}.json";write_new(path,{'type':type(error).__name__,'message':str(error),'task_feasibility':'UNKNOWN'})
                        self.state.finish(job,'UNKNOWN',path,1);raise
                    self.state.finish(job,status,path,1);counts[family]['validations']+=fresh;counts[family]['cache_hits']+=1-fresh;counts[family][status]+=1
                # Generation failures also consume real budget and count as stream progress.
                elapsed[family]+=time.perf_counter()-tick
            if not advanced:break
        selected=self.selected(key);result={'mode':mode,'task_key':key,'counts':{f:dict(c) for f,c in counts.items()},'seconds_per_family':elapsed,
            'selected':selected,'queue_after':self.state.summary(),'state':'FEASIBLE_CANDIDATES_AVAILABLE' if selected else 'SEARCH_INCOMPLETE',
            'diversity_target_met':len({r['topology_id'] for r in selected})>=self.config['wanted_topologies']}
        write_new(folder/'result.json',result);self.state.db.execute('UPDATE batches SET finished=?,result_path=? WHERE id=?',(now(),str(folder/'result.json'),serial));self.state.db.commit()
        write_new(folder/'manifest.json',{'input_code_sha256':self.frozen['input_code_sha256'],'outputs_sha256':evidence(list(folder.glob('*.json')),ROOT)})
        return result
