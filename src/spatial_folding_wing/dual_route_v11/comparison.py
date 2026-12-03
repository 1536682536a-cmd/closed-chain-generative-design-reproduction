"""Bounded development comparison; endpoint certificates never replace the oracle."""
from collections import Counter
import copy
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy
from scipy.optimize import differential_evolution, NonlinearConstraint
from spatial_folding_wing.dual_route.storage import read, write_new, evidence, evidence_current, identity
from spatial_folding_wing.dual_route_v3.workflow import jsonable
from spatial_folding_wing.dual_route_v6.model import ROOT
from spatial_folding_wing.dual_route_v7.kinematics import OutputFourbar
from spatial_folding_wing.dual_route_v8.drive import forward_audit
from spatial_folding_wing.dual_route_v10.model import Environment, check, ACCEPTED, CHECKER
from spatial_folding_wing.dual_route_v10.proposal import ExtendedProposalScore
from .adapters import registry, GENERAL
from .construction import Context


class BudgetEnd(Exception):
    pass


def vector(spec):
    return np.r_[[v for j in ('A','B','C','D') for v in spec['joints'][j]],spec['cut']['x0_mm']]


def evaluate(task, adapter, spec, metadata=None):
    started=time.perf_counter();env=Environment(task);built=drive=None
    try:
        built=adapter.build(env,spec);result=check(task,built,adapter.owner_joints)
        if result['status']==ACCEPTED:
            drive=forward_audit(adapter,built,env.task,seconds=30)
            if drive['status']!='PASSED_INDEPENDENT_R_JOINT_DRIVE':
                result={'status':'UNKNOWN','reason':drive['status'],'checker':CHECKER}
    except ValueError as error:
        result={'status':'UNKNOWN','reason':str(error),'checker':CHECKER}
    agreement=None
    if built is not None and metadata and 'proposed_terminal_translation_mm' in metadata:
        T=np.array(built['frames'][-1]['poses']['W'][1])
        agreement={'terminal_translation_error_mm':float(np.linalg.norm(T-metadata['proposed_terminal_translation_mm'])),
                   'interpretation':'Diagnostic only: external task does not prescribe W translation.'}
    return {'task':task,'family':adapter.family,'spec':spec,'built':jsonable(built),'result':result,
            'forward_drive':drive,'proposal_metadata':metadata,'endpoint_branch_agreement':agreement,
            'elapsed_seconds':time.perf_counter()-started}


def generate(folder, arm, protocol, task, seed):
    folder.mkdir();budget=protocol['budget_per_arm'];policy=protocol['generator_domain'];rng=np.random.default_rng(seed)
    four='fourbar' in arm;family='coupler_fourbar_output_v7' if four else GENERAL
    adapter=registry()[family];ctx=Context(Environment(task),policy)
    score=ExtendedProposalScore(ctx.env,OutputFourbar()) if four else None
    population=np.load(ROOT/protocol['historical_warm_population'])
    warm=[(x[2:4],x[4:6]) for x in population]
    pool={};counts=Counter();started=time.perf_counter();cache={};trace=(folder/'generation.jsonl').open('x',encoding='utf-8')

    def remember(spec,meta,value):
        pool[identity(spec)]={'spec':spec,'metadata':meta,'proposal_value':float(value)}
        if len(pool)>32:
            remove=min(pool,key=lambda k:pool[k]['proposal_value']);del pool[remove]

    def emit(row):
        trace.write(json.dumps(jsonable(row),allow_nan=False)+'\n');counts[row['stage']]+=1

    def limit():
        if counts['raw_attempts']>=budget['raw_proposal_attempts'] or time.perf_counter()-started>=budget['generation_seconds']:
            raise BudgetEnd()

    def assess(x):
        x=np.array(x,dtype=float);x[-1]=min(policy['cut_grid_mm'],key=lambda q:abs(q-x[-1]));key=identity(x.tolist())
        if key in cache:return cache[key]
        limit();counts['raw_attempts']+=1;spec=score.spec(x);g=ctx.geometry(float(x[-1]));p=x[:-1].reshape(4,2)
        joints=dict(zip(('A','B','C','D'),p))
        reserve=min(float(np.min(b-A@joints[j])) for owner,ports in (('G',('A','D')),('W',('B','C')))
                    for j in ports for A,b,_ in (g[owner],))
        bore=min(np.linalg.norm(joints[u]-joints[v])-6.2 for ports in adapter.owner_joints.values() for k,u in enumerate(ports) for v in ports[k+1:])
        A,b,_=g['F'];cavity=float(np.min(b[:,None]-A@p.T));domain=float(score.domain_penalty(x)-1e-6)
        constraints=np.array([reserve,bore,cavity,domain]);value=-1e6;meta={'method':'existing_constrained_coordinate_DE'}
        stage='NECESSARY_CONSTRAINT_REJECTED'
        if min(constraints)>=0:
            counts['dimensionally_valid']+=1;value,reason=score(x);counts['coarse_score_calls']+=1
            meta.update({'stage':'DIMENSIONAL_PROPOSAL_AVAILABLE','coarse_reason':reason});stage='DIMENSIONAL_PROPOSAL_AVAILABLE'
            remember(spec,meta,value)
        emit({'attempt':counts['raw_attempts'],'stage':stage,'constraints':constraints.tolist(),'spec':spec,'value':float(value),'metadata':meta})
        cache[key]=(constraints,float(value));return cache[key]

    termination='RAW_ATTEMPT_CAP'
    try:
        if arm=='fourbar_existing_constrained_coordinate_DE':
            bounds=[[-90,24],[20,286]]*4+[[-12,0]]
            def objective(x):return -assess(x)[1]
            def constraints(x):return assess(x)[0]
            result=differential_evolution(objective,bounds,init=population,rng=rng,maxiter=1000,polish=False,
                constraints=NonlinearConstraint(constraints,0,np.inf),tol=0,atol=0)
            termination='DE_STOP';np.save(folder/'population.npy',result.population)
        else:
            method='endpoint' if 'endpoint' in arm else 'direct'
            while True:
                limit();counts['raw_attempts']+=1
                spec,meta=ctx.make(family,rng,method,adapter,warm_ports=warm if four else None)
                row={'attempt':counts['raw_attempts'],'stage':meta['stage'],'metadata':meta}
                if spec is not None:
                    counts['dimensionally_valid']+=1
                    if four:value,reason=score(vector(spec));counts['coarse_score_calls']+=1;meta['coarse_reason']=reason
                    else:value=meta['initial_material_proposal_margin_mm']
                    row.update({'spec':spec,'value':float(value)});remember(spec,meta,value)
                emit(row)
    except BudgetEnd:
        termination='GENERATION_TIME_CAP' if time.perf_counter()-started>=budget['generation_seconds'] else 'RAW_ATTEMPT_CAP'
    finally:trace.close()
    ranked=sorted(pool.values(),key=lambda p:p['proposal_value'],reverse=True);chosen=[]
    for row in ranked:
        p=vector(row['spec']) if four else np.r_[np.array(row['spec']['joint_positions_mm']).ravel(),row['spec']['cut']['x0_mm']]
        if not any(np.max(np.abs(p-q))<1 for _,q in chosen):chosen.append((row,p))
        if len(chosen)>=budget['full_evaluations']:break
    write_new(folder/'proposals.json',{'family':family,'candidates':[r for r,_ in chosen]})
    summary={'arm':arm,'family':family,'seed':seed,'counts':dict(counts),'elapsed_seconds':time.perf_counter()-started,
             'termination':termination,'ranked_candidates':len(chosen)}
    write_new(folder/'generation_summary.json',summary);return summary,[r for r,_ in chosen]


def run(output, protocol_path):
    output.mkdir(parents=True,exist_ok=False);protocol=read(protocol_path);task=read(ROOT/protocol['task_source'])
    coarse=copy.deepcopy(task);coarse['sampling']['step_deg']=1
    sources=[*Path(__file__).parent.glob('*.py'),protocol_path,ROOT/protocol['task_source'],ROOT/protocol['historical_warm_population'],ROOT/'scripts/run_folding_wing_endpoint_v11.py']
    code={**Environment(task).provenance,**evidence(sources,ROOT)}
    write_new(output/'frozen.json',{'protocol':protocol,'task':task,'coarse_task':coarse,'source_sha256':code,
        'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()}})
    for path in sources:
        target=output/'executed_source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    summaries=[]
    for index,arm in enumerate(protocol['arms']):
        folder=output/arm;summary,pool=generate(folder,arm,protocol,coarse,protocol['seed']+index)
        print(json.dumps(summary),flush=True);rows=[];started=time.perf_counter();refined=0
        for i,proposal in enumerate(pool):
            if time.perf_counter()-started>=protocol['budget_per_arm']['full_evaluation_seconds']:break
            raw=evaluate(coarse,registry()[summary['family']],proposal['spec'],proposal['metadata']);path=folder/f'check_{i:03d}.json';write_new(path,raw)
            row={'path':path.relative_to(ROOT).as_posix(),'closed_sampled_motion':raw['built'] is not None,
                 'status':raw['result']['status'],'reason':raw['result'].get('reason'),'witness':raw['result'].get('witness'),
                 'elapsed_seconds':raw['elapsed_seconds'],'endpoint_branch_agreement':raw['endpoint_branch_agreement']}
            if raw['result']['status']==ACCEPTED and refined<protocol['budget_per_arm']['fixed_refinements']:
                fine=evaluate(task,registry()[summary['family']],proposal['spec'],proposal['metadata']);fp=folder/f'fixed025_{refined:02d}.json';write_new(fp,fine)
                row['fixed025']={'status':fine['result']['status'],'path':fp.relative_to(ROOT).as_posix()};refined+=1
            rows.append(row);print(arm,i,row['status'],row['reason'],flush=True)
        summary.update({'full_evaluations':rows,'full_evaluation_elapsed_seconds':time.perf_counter()-started,
                        'closed_sampled_motion_count':sum(r['closed_sampled_motion'] for r in rows),
                        'accepted_coarse':sum(r['status']==ACCEPTED for r in rows),
                        'accepted_fixed025':sum(r.get('fixed025',{}).get('status')==ACCEPTED for r in rows)})
        write_new(folder/'summary.json',summary);summaries.append(summary)
    assert evidence_current(code,ROOT),'Executed source/input changed'
    write_new(output/'summary.json',{'kind':protocol['kind'],'arms':summaries,'interpretation':'One seed, one external task, matched caps; no statistical or general efficiency claim. Bounded failures and UNKNOWN do not prove infeasibility.'})
    write_new(output/'manifest.json',{'source_sha256':code,'output_sha256':evidence([*output.rglob('*.json'),*output.rglob('*.jsonl'),*output.rglob('*.npy')],ROOT)})
    return summaries
