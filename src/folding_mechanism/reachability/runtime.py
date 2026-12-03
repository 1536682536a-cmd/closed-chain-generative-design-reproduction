"""Run the sealed physical search with time-ordered measurement hooks."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

from collections import Counter
from contextlib import ExitStack
import math
import sqlite3
import time
from unittest.mock import patch

import numpy as np
import torch
from folding_mechanism.evaluation import audit_cache
from folding_mechanism.evaluation.evidence import verify_assets
from folding_mechanism.paths import default_work_dir
from folding_mechanism.evaluation import benchmark as bench
from folding_mechanism.physics import corpus as physics
from folding_mechanism.evaluation import online_engine as frozen
from .helpers import decode_cvae, load_critic, default_policy, read_json, write_json, load_manifest

HERE = default_work_dir()
DB = HERE / "reachability_reduction.sqlite3"
STAGE4_TASKS=((125,290),(145,280),(155,300))


def protection():
    if physics.CAD_STARTS_ALLOWED is not False:
        raise RuntimeError("external geometry execution is enabled")
    return verify_assets()


def split():
    ids=load_manifest()["division"]
    atlas=physics.role_atlas()
    train_ids=set(atlas)-set(ids["validation_archive_roles"])-set(ids["test_topologies"])
    assert len(train_ids)==115 and len(ids["test_topologies"])==17
    # Fixed representation-aware ordering before cutting the 20-role holdout.
    strata={}
    for key in sorted(train_ids):
        r=atlas[key]
        strata.setdefault((r["body_count"],r["deg_G"],r["deg_W"]),[]).append(key)
    rng=np.random.default_rng(391202)
    for group in strata.values():
        rng.shuffle(group)
    validation=[]
    original={key:len(v) for key,v in strata.items()}
    quotas={key:int(n*20/115) for key,n in original.items()}
    by_remainder=sorted(original,key=lambda k:(-(original[k]*20/115-quotas[k]),k))
    for key in by_remainder[:20-sum(quotas.values())]:
        quotas[key]+=1
    for key,amount in quotas.items():
        validation.extend(strata[key][:amount])
    training=sorted(train_ids-set(validation))
    assert len(training)==95 and len(validation)==20
    train_tasks=((130,320),(140,320),(145,320),(140,305))
    val_tasks=((130,320),(140,320),(145,320),(135,300))
    prohibited={tuple(x) for x in ids["test_tasks"]}|set(STAGE4_TASKS)
    assert not prohibited.intersection(train_tasks+val_tasks)
    receipt={"seed":391202,"train":training,"validation":sorted(validation),"train_tasks":train_tasks,
             "validation_tasks":val_tasks,"future_tasks":STAGE4_TASKS}
    return receipt


def init_worker():
    torch.set_num_threads(1)
    audit_cache.DATABASE=DB


def open_collection_cache():
    with sqlite3.connect(DB,timeout=30.) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS decisions (namespace TEXT, key TEXT, reducible INTEGER, "
                     "status TEXT, PRIMARY KEY(namespace,key))")


def features_a(parent, observation, candidate, change):
    """Condition on the actual parent and the as-generated candidate only."""
    props=parent["task"]
    label=observation["label"] if observation else {}
    ratio=label.get("last_clear_angle_deg",0.)/abs(props["target_fold_angle_deg"])
    coords=np.asarray(change,dtype=float)
    return [ratio,*geometry_features(parent),*geometry_features(candidate),
            float(np.linalg.norm(coords)),float(np.max(np.abs(coords),initial=0.)),
            float(candidate.get("candidate_source")=="unchanged")]


def geometry_features(record):
    task=record["task"]
    height=task["aircraft"]["H"]
    spec=record["spec"]
    j=np.asarray(spec["joint_positions_mm"],dtype=float)
    d=np.linalg.norm(j[:,None]-j[None,:],axis=-1)[np.triu_indices(len(j),1)]
    return [float(task["target_fold_angle_deg"])/180.,height/320.,record["body_count"]/8.,len(j)/10.,
            abs(record["delta_deg"])/180.,float(spec["cut"]["x0_mm"])/height,float(spec["cut"]["s"]),
            float(d.min()/height),float(d.mean()/height),float(d.max()/height),
            float(record.get("installation_slack_mm",0.))/height]


def features_b(record, observation, kind, pool_summary=None):
    label=observation["label"] if observation else {}
    status=label.get("status","")
    witness=label.get("first_contact_witness") or {}
    target=abs(record["task"]["target_fold_angle_deg"])
    angle=label.get("last_clear_angle_deg",0.)
    frames=observation.get("frames",[]) if observation else []
    bracket=label.get("first_contact_bracket_deg")
    width=abs(bracket[1]-bracket[0])/target if isinstance(bracket,(tuple,list)) and len(bracket)==2 else 0.
    return [*geometry_features(record),angle/target,min(len(frames),120)/120.,float(bool(witness)),width,
            float("CONTACT" in status),float("UNRESOLVED" in status),
            float("BOUNDARY" in status or "INSTALLATION" in status),float(kind=="flow"),
            *(pool_summary or (0.,0.,0.,0.))]


def label_from(observations, starting=0.):
    return {"y":any(row["qualifies"] for row in observations),
            "two_d":any(row["status"]=="TWO_D_QUALIFIED" for row in observations),
            "clear":max([starting,*[r["clear_angle_deg"] for r in observations if r["clear_angle_deg"] is not None]]),
            "qualified_ids":[row["candidate_id"] for row in observations if row["qualifies"]]}


def refine_measure(ledger, candidate, role, seed, source, level):
    refine_seed=physics.refine_seed
    elapsed=0.
    def solver(record, source_id, *, seed, max_evals, **kwargs):
        nonlocal elapsed
        start=time.perf_counter()
        try:
            return refine_seed(record,source_id,seed=seed,max_evals=level,**kwargs)
        finally:
            elapsed+=time.perf_counter()-start

    before=len(ledger.observations)
    sims=ledger.refinement_sims
    coarse=ledger.coarse_sims
    dense=ledger.dense_sims
    start=time.perf_counter()
    search=ledger.elapsed()
    if level:
        with patch.object(physics,"refine_seed",solver):
            frozen_refine(ledger,candidate,role,seed,source)
    rows=ledger.observations[before:]
    return {**label_from(rows),"refine_s":elapsed,
            "eval_after_refine_s":max(0.,time.perf_counter()-start-elapsed),
            "wall_s":time.perf_counter()-start,"search_s":ledger.elapsed()-search,
            "refinement_sims":ledger.refinement_sims-sims,
            "coarse_n":ledger.coarse_sims-coarse,"dense_n":ledger.dense_sims-dense,
            "y_post":any(row["qualifies"] for row in rows)}


frozen_refine=frozen.refine
frozen_evaluate=frozen.tiered.evaluate_candidate
frozen_query=frozen.tiered.query_row
frozen_flow=frozen.flow_candidates


def probe_refine(record, role, seed, level):
    ledger=audit_cache.CachedBudget(math.inf,math.inf)
    with ledger.instrument():
        return refine_measure(ledger,record,role,seed,record["id"],level)


def alternative(item, parent, parent_obs, role, seed, medium, parent_outcomes):
    record=item["record"]
    planned_unchanged=record["candidate_source"]=="unchanged"
    ledger=audit_cache.CachedBudget(math.inf,math.inf)
    began=time.perf_counter()
    if planned_unchanged:
        checked,hit=None,False
    else:
        with ledger.instrument():
            checked,hit=frozen_evaluate(ledger,record,role)
    started=parent_obs["label"]["last_clear_angle_deg"]
    forward=checked["label"]["last_clear_angle_deg"] if checked else 0.
    incumbent,incumbent_obs=(record,checked) if hit or forward>started else (parent,parent_obs)
    direct=label_from(ledger.observations,starting=started)
    direct["wall_s"]=time.perf_counter()-began
    direct["search_s"]=ledger.elapsed()
    direct.update(coarse_n=ledger.coarse_sims,dense_n=ledger.dense_sims)
    if frozen.completed(checked,hit):
        repair, repair2=None, None
    elif incumbent is parent:
        if not parent_outcomes:
            parent_outcomes.extend([probe_refine(parent,role,seed,5),
                                    probe_refine(parent,role,seed,2) if medium else None])
        repair,repair2=parent_outcomes
    else:
        repair=probe_refine(incumbent,role,seed,5)
        repair2=probe_refine(incumbent,role,seed,2) if medium else None
    return {"a":item["a"],"critic":item["critic"],"unchanged":planned_unchanged,"candidate_id":record["id"],
            "incumbent_id":incumbent["id"],"incumbent_is_parent":incumbent is parent,
            "b":features_b(incumbent,incumbent_obs,"flow"),"direct":direct,"full":repair,"medium":repair2,
            "y":bool(direct["y"] or repair and repair["y"])}


class StopCollection(Exception):
    pass


class TimingMismatch(ValueError):
    pass


def search(case, role_ids, seed, arm, *, limit=None, capture=False, val=False, decisions=None, address=None, clock_trace=None, skip_timing_refines=True):
    task=physics.task_at(*case)
    atlas=physics.role_atlas()
    roles=[atlas[k] for k in role_ids]
    device=bench.gpu_device()
    guide, scale=decode_cvae(seed, device)
    critic=load_critic("full", seed, device)
    static=load_critic("static", seed, device)
    learned_flow=arm in ("always_flow","reachability_flow")
    params=default_policy()
    params["max_flow_repair_ratio"]=float(learned_flow)
    rng=np.random.default_rng([address if address is not None else seed,*case,35025])
    exploration=np.random.default_rng([seed,*case,391211])
    events, pools=[],[]
    medium_jobs=[]
    exploration_log=[]
    state={}
    observations={}
    decision_counts={"flow":Counter(),"local":Counter()}
    refine_times=[]
    infer_s=0.
    began=time.perf_counter()
    event_clock=began
    search_clock=0.

    def event(kind, data):
        nonlocal event_clock,search_clock
        now=time.perf_counter()
        search_now=state["ledger"].elapsed()
        if clock_trace is not None:
            expected=clock_trace["events"][len(events)]
            if (expected["kind"]!=kind
                    or "role" in expected and expected["role"]!=data.get("role")
                    or "candidate_id" in expected and expected["candidate_id"]!=data.get("candidate_id")
                    or kind=="cold" and (expected["coarse_n"]!=data["coarse_n"]
                         or abs(expected["clear"]-data["clear"])>1.e-6)
                    or kind=="flow" and clock_trace["pools"][expected["pool"]]["selected"]!=pools[data["pool"]]["selected"]):
                raise TimingMismatch(f"event identity changed at {len(events)} in {task['task_id']}")
        events.append({"kind":kind,"wall_s":now-event_clock,"search_s":search_now-search_clock,**data})
        event_clock=now
        search_clock=search_now
        if clock_trace is not None and len(events)==len(clock_trace["events"]):
            raise StopCollection

    def make_budget(**kw):
        # Online lanes intentionally use the original 90-second audit for every
        # run, with no reusable decision from any other arm or task.
        ledger=(BudgetClass(maximum=100_000,seconds=10_000.,**kw) if clock_trace is not None else
                BudgetClass(maximum=750,seconds=480.,**kw) if capture else BudgetClass(**kw))
        state["ledger"]=ledger
        return ledger

    BudgetClass=audit_cache.CachedBudget if capture else ORIGINAL_BUDGET

    def checked(ledger, candidate, role):
        started=time.perf_counter()
        search_started=ledger.elapsed()
        coarse_n=ledger.coarse_sims
        out,hit=frozen_evaluate(ledger,candidate,role)
        cid=candidate["id"]
        if candidate["candidate_source"]!="local_refinement" and out:
            observations[cid]=out
        active=state.get("pool")
        if active and candidate["candidate_source"]=="guided_flow_repair" and active["selected"]==cid:
            if capture:
                active["actual_direct"]={**label_from(ledger.observations[-1:] if out else []),
                                         "wall_s":time.perf_counter()-started,
                                         "search_s":ledger.elapsed()-search_started,
                                         "coarse_n":ledger.coarse_sims-coarse_n}
            if frozen.completed(out,hit):
                if capture:
                    event("flow",{"pool":active["index"],"baseline_refine_wall_s":0.})
                state.pop("pool")
        if capture and candidate["candidate_source"]=="guided_initial":
            event("cold",{"role":role["role_graph_id"],"coarse_n":ledger.coarse_sims-coarse_n,
                          **label_from(ledger.observations[-1:] if out else [])})
        return out,hit

    def query(role,tsk,parent,out,**kw):
        row=frozen_query(role,tsk,parent,out,**kw)
        if out is not None:
            state.setdefault("parents",{})[id(row)]=(parent,out,role)
        return row

    def collect_flow(ledger, row, tsk, model, sd, turn, dev, pol):
        nonlocal infer_s
        exploration_log.append(("flow",ledger.elapsed()))
        if decisions and arm=="reachability_flow":
            steps=np.repeat(bench.FLOW_SCALES,bench.FLOW_SUGGESTIONS_PER_SCALE)
            candidates,_,_=frozen.guides.guided_repair_candidates(
                ledger,row,tsk,model,sd,turn,dev,pol,steps)
            scores=torch.zeros(len(candidates))
        else:
            candidates,scores=frozen_flow(ledger,row,tsk,model,sd,turn,dev,pol)
        if not (capture or decisions):
            picked=bench.preferred_action(scores,pol["min_action_gain"])
            state["pool"]={"selected":candidates[picked]["id"]}
            return candidates,scores
        parent,obs,role=state["parents"].pop(id(row))
        from folding_mechanism.generative.graph_records import action_coordinates
        coords=action_coordinates(row)
        items=[]
        start=time.perf_counter()
        for candidate,score in zip(candidates,scores.tolist(),strict=True):
            change=coords.encode(physics.geometry_payload(candidate))
            items.append({"record":candidate,"critic":float(score),"a":features_a(parent,obs,candidate,change)})
        summary=None
        if decisions:
            probs=decisions.pre([item["a"] for item in items])
            summary=decisions.pool_features(probs)
            if arm=="reachability_flow" and len(items)>1:
                ranks=np.asarray(probs,dtype=float)
                ranks[[i for i,item in enumerate(items) if item["record"]["candidate_source"]=="unchanged"]]=-1.e6
                scores=torch.as_tensor(ranks)
            infer_s+=time.perf_counter()-start
        picked=bench.preferred_action(scores,pol["min_action_gain"])
        context={"items":items,"selected":candidates[picked]["id"],"parent":parent,"obs":obs,
                 "role":role,"index":len(pools),"seed":sd+turn,"pool_features":summary}
        if capture:
            pools.append(context)
        state["pool"]=context
        return candidates,scores

    def refine(ledger, candidate, role, local_seed, source):
        nonlocal infer_s
        ctx=state.pop("pool",None)
        kind="flow" if ctx is not None else "local"
        if not (decisions or capture):
            actual=refine_measure(ledger,candidate,role,local_seed,source,5)
            refine_times.append({**actual,"kind":kind,"time":ledger.elapsed()})
            return

        obs=observations.get(candidate["id"])
        if ctx and candidate["id"]==ctx["parent"]["id"]:
            obs=ctx["obs"]  # The frozen fallback actually selected the parent.
        if frozen.completed(obs,bool(obs and obs["label"].get("qualified") is True)):
            return
        if clock_trace is not None and skip_timing_refines:
            expected=clock_trace["events"][len(events)]
            if ctx and expected["kind"]=="flow":
                saved=clock_trace["pools"][expected["pool"]]["actual_refine"]
                if not saved or saved["candidate_id"]!=candidate["id"]:
                    raise TimingMismatch("flow incumbent changed in the timing replay")
                ledger.tried.update(saved["full"]["qualified_ids"])
                event("flow",{"pool":ctx["index"]})
            elif not ctx and expected["kind"]=="local":
                ledger.tried.update(expected["full"]["qualified_ids"])
                event("local",{"role":role["role_graph_id"],"candidate_id":candidate["id"]})
            else:
                raise TimingMismatch("extension entrance changed in the timing replay")
            return
        start=time.perf_counter()
        x=features_b(candidate,obs,kind,ctx["pool_features"] if ctx else None)
        if decisions:
            level,flag=decisions.budget(x,kind,arm,exploration)
            infer_s+=time.perf_counter()-start
        else:
            level,flag=5,"full"
        decision_counts[kind][flag]+=1
        actual=refine_measure(ledger,candidate,role,local_seed,source,level)
        before=obs["label"]["last_clear_angle_deg"] if obs else 0.
        actual["delta_angle_post"]=max(0.,actual["clear"]-before)
        refine_times.append({**actual,"kind":kind,"time":ledger.elapsed()})
        if capture:
            record={"b":x,"full":actual,"role":role["role_graph_id"],"candidate_id":candidate["id"],
                    "incumbent_matches_measurement":obs is observations.get(candidate["id"]),
                    "before_deg":obs["label"]["last_clear_angle_deg"] if obs else 0.,
                    "source_status":obs["label"]["status"] if obs else "UNRESOLVED"}
            if ctx:
                ctx["actual_refine"]=record
                event("flow",{"pool":ctx["index"],"baseline_refine_wall_s":actual["wall_s"]})
            else:
                if val and len(refine_times)%5==0:
                    medium_jobs.append((record,candidate,role,local_seed))
                event("local",record)
            if limit is not None:
                enough=(len(pools)>=limit if learned_flow else decision_counts["local"]["full"]>=limit)
                if enough:
                    raise StopCollection

    def uniform_initial(ledger,proposals,*_):
        return torch.as_tensor(rng.random(len(proposals)))

    initial=frozen.guides.guided_initial

    def initial_hook(ledger,*args,**kwargs):
        exploration_log.append(("cold",ledger.elapsed()))
        return initial(ledger,*args,**kwargs)

    hooks=[patch.object(frozen,"Budget",make_budget),patch.object(frozen.tiered,"evaluate_candidate",checked),
           patch.object(frozen,"refine",refine),patch.object(frozen,"flow_candidates",collect_flow),
           patch.object(frozen.guides,"guided_initial",initial_hook)]
    if capture or decisions:
        hooks.append(patch.object(frozen.tiered,"query_row",query))
    if not learned_flow:
        hooks.append(patch.object(bench,"initial_scores",uniform_initial))
    result=None
    with torch.inference_mode(), ExitStack() as stack:
        for hook in hooks:
            stack.enter_context(hook)
        try:
            result=frozen.trial(task,roles,address if address is not None else seed,"cold-start-protocol",{},(guide,critic,scale),device,params,static)
        except StopCollection:
            pass
    ledger=state["ledger"]
    peak=max(ledger.closure_residuals,default=0.)
    if peak>1.e-12:
        raise ValueError("measured admitted closure residual exceeded the sealed tolerance")
    release={"refine_s":sum(row["refine_s"] for row in refine_times),
             "productive_refine_s":sum(row["refine_s"] for row in refine_times if row["y"]),
             "wasted_refine_s":sum(row["refine_s"] for row in refine_times if not row["y"]),
             "reachability_infer_s":infer_s,"gated_decisions":{k:dict(v) for k,v in decision_counts.items()},
             "refinement_log":refine_times,
             "exploration_at300":dict(Counter(kind for kind,s in exploration_log if s<=300.))}
    if clock_trace is not None:
        if len(events)!=len(clock_trace["events"]):
            raise TimingMismatch("clock replay did not reach the recorded event count")
        return {"cold_search_s":{str(i):e["search_s"] for i,e in enumerate(events) if e["kind"]=="cold"},
                "direct_search_s":{str(i):p["actual_direct"]["search_s"] for i,p in enumerate(pools)
                                   if p.get("actual_direct") is not None},
                "events":len(events),"cad_calls":0,"closure_max_mm":peak,
                "skipped_repeated_refines":skip_timing_refines}
    if not capture:
        return {**result,**release,"cad_calls":0,"arm":arm,"task":list(case),"seed":seed}
    # Each counterfactual starts from the bound pre-scan candidate. No candidate
    # outcome is exposed to the A feature builder.
    for record,candidate,role,local_seed in medium_jobs:
        record["medium"]=probe_refine(candidate,role,local_seed,2)
        record["medium"]["delta_angle_post"]=max(0.,record["medium"]["clear"]-record["before_deg"])
    rendered=[]
    for i,ctx in enumerate(pools):
        parent_outcomes=[]
        medium=val and i%3==0
        options=[alternative(item,ctx["parent"],ctx["obs"],ctx["role"],ctx["seed"],medium,parent_outcomes)
                 for item in ctx["items"]]
        rendered.append({"role":ctx["role"]["role_graph_id"],"selected":ctx["selected"],"options":options,
                         "actual_direct":ctx.get("actual_direct"),"actual_refine":ctx.get("actual_refine")})
    return {"events":events,"pools":rendered,"branch":arm,"task":list(case),"seed":seed,
            "roles":role_ids,"closure_max_mm":peak,"cad_calls":0,"seconds":time.perf_counter()-began}


ORIGINAL_BUDGET=frozen.Budget

