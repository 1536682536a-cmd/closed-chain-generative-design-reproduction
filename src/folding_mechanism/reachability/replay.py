"""Replay measured sequences in elapsed-time order before freezing any policy."""
from collections import Counter
from itertools import product
import math

import numpy as np

from folding_mechanism.paths import CHECKPOINTS_DIR, default_work_dir
from .helpers import read_json as read, write_json as write
HERE = default_work_dir()
from .models import Predictor, fill_pool_features, pool_features, real_records
from .timing import load_timed_rows, original_validation_paths, validation_clocks


class Policy:
    def __init__(self,config,weights):
        self.config=config
        self.pre=Predictor(weights["pre"])
        self.post=Predictor(weights["post"])
        self.cost=Predictor(weights["cost"])
        self.total=Predictor(weights["total"])
        self.c_ref=weights["c_ref"]

    pool_features=staticmethod(pool_features)

    def index(self, row):
        values=row
        p=float(self.post(values))
        seconds=max(0.,float(np.expm1(np.clip(self.cost(values),0,12))))
        return p-self.config["lambda"]*(1-p)*seconds/self.c_ref

    def budget(self,row,kind,arm,rng):
        if self.config["strategy"] in ("S0","S1","FullCritic","P_over_C"):
            return 5,"full"
        if kind=="local" and arm=="reachability_flow" and self.config["scope"]=="flow":
            return 5,"full"
        level=self.index(row)
        high,low=self.config["thresholds"][kind]
        if level>=high:
            return 5,"full"
        if level>=low:
            return 2,"reduced"
        if rng.random()<self.config["epsilon"]:
            return 5,"explore_override"
        return 0,"skipped"

    def choose(self,pool,rng):
        options=pool["options"]
        if self.config["strategy"]=="FullCritic":
            return next(o for o in options if o["candidate_id"]==pool["selected"])
        alternatives=[o for o in options if not o["unchanged"]] or options
        if self.config["strategy"]=="S0":
            return alternatives[int(rng.integers(len(alternatives)))]
        values=[o["a"] for o in alternatives]
        probabilities=self.pre(values)
        if self.config["strategy"]=="P_over_C":
            elapsed=np.expm1(np.maximum(0.,self.total(values)))
            probabilities=probabilities/(.01+elapsed)
        return alternatives[int(np.argmax(probabilities))]


EMPTY={"wall_s":0.,"search_s":0.,"y":False,"qualified_ids":[],"coarse_n":0,"refine_s":0.}


def ordered(row,policy):
    rng=np.random.default_rng([391299,row["address"]])
    delta=[]
    contexts=row["pools"]
    tax=policy.config.get("inference_event_s",0.)
    for event in row["events"]:
        kind=event["kind"]
        if kind=="cold":
            delta.append((event["search_s"],event["qualified_ids"],event["role"],event["coarse_n"],0.,False))
        elif kind=="local":
            arm="reachability_flow" if row["branch"]=="always_flow" else "reachability_local"
            cfg=policy.config
            base=event["full"]
            proposed,flag=(5,"full")
            if cfg["scope"]!="flow":
                proposed,flag=policy.budget(event["b"],kind,arm,rng)
            evaluated=EMPTY if not proposed else (event.get("medium") or base) if proposed==2 else base
            cost=max(0.,event["search_s"]-base["search_s"])+evaluated["search_s"]
            if cfg["strategy"] in ("S2","S3") and cfg["scope"]!="flow":
                cost+=tax
            delta.append((cost,evaluated["qualified_ids"],event["role"],evaluated["coarse_n"],
                          evaluated["refine_s"],proposed==2 and event.get("medium") is None))
        else:
            pool=contexts[event["pool"]]
            actual=pool["actual_direct"] or EMPTY
            old_full=pool["actual_refine"]["full"] if pool["actual_refine"] else EMPTY
            if policy.config["strategy"]=="FullCritic":
                delta.append((event["search_s"],[*actual["qualified_ids"],*old_full["qualified_ids"]],pool["role"],
                              actual.get("coarse_n",0)+old_full["coarse_n"],old_full["refine_s"],False))
                continue
            option=policy.choose(pool,rng)
            pre=option["direct"]
            overhead=max(0.,event["search_s"]-actual["search_s"]-old_full["search_s"])
            delta.append((overhead+pre["search_s"]+tax,pre["qualified_ids"],pool["role"],pre["coarse_n"],0.,False))
            if option["full"] is not None:
                proposed,flag=policy.budget(option["b"],"flow","reachability_flow",rng)
                evaluated=EMPTY if not proposed else (option["medium"] or option["full"]) if proposed==2 else option["full"]
                delta.append((evaluated["search_s"],evaluated["qualified_ids"],pool["role"],evaluated["coarse_n"],
                              evaluated["refine_s"],proposed==2 and option["medium"] is None))
    return delta


def replay(row,policy,budget):
    clock=refine_s=0.
    coarse=0
    ids=set()
    roles=set()
    q500=set()
    roles500=set()
    events=missing=0
    for cost,qualified,role,ncoarse,ref,unsupported in ordered(row,policy):
        if clock+cost>budget:
            break
        clock+=cost
        coarse+=ncoarse
        refine_s+=ref
        missing+=int(unsupported)
        events+=1
        if qualified:
            ids.update(qualified)
            roles.add(role)
            if coarse<=500:
                q500.update(qualified)
                roles500.add(role)
    return {"q":len(ids),"u":len(roles),"roles":sorted(roles),"elapsed_s":clock,"refine_s":refine_s,
            "events":events,"coarse":coarse,"unsupported_medium":missing,
            "q_within_500":len(q500),"sumu_within_500":len(roles500),"reached_500":coarse>=500}


def thresholds(rows,model,ratio,branches,levels):
    score=np.array([model.index(r["b"]) for r in rows])
    out={}
    for branch in branches:
        keep=np.array([r["branch"]==branch and r["full"]["y"] for r in rows])
        if not keep.any():
            raise ValueError(f"missing positive {branch} calibration labels")
        x=np.sort(score[keep])
        limit=lambda r:float(x[max(0,len(x)-math.ceil(r*len(x)))])
        low=limit(ratio)
        out[branch]=[low if levels==2 else limit(max(.8,ratio-.10)),low]
    return out


def evaluate(rows,model,budget):
    summaries=[replay(row,model,budget) for row in rows]
    cost=np.sum([r["refine_s"] for r in summaries])
    return {"q":sum(r["q"] for r in summaries),"sumu":sum(r["u"] for r in summaries),
            "unionu":len(set().union(*(r["roles"] for r in summaries))),
            "refine_s":float(cost),"reached_500_streams":sum(r["reached_500"] for r in summaries),
            "unsupported_medium":sum(r["unsupported_medium"] for r in summaries),
            "streams":summaries}


def branch_replay(validation,arm,weights,tax,all_gates):
    scope_options=("both",) if arm=="reachability_local" else ("flow","both")
    _,gates=real_records(validation)
    configs=[{"strategy":s,"scope":"both","lambda":0.,"epsilon":0.,"thresholds":{}}
             for s in ("FullCritic","S0","S1","P_over_C")]
    for cfg in configs:
        if cfg["strategy"] in ("S1","P_over_C"):
            cfg["inference_event_s"]=tax
    baseline=Policy(configs[0],weights)
    inclusive=[sum(cost for cost,*_ in ordered(row,baseline)) for row in validation]
    fixed=float(min(300.,max(10.,np.quantile(inclusive,.20))))
    available=set()
    gate_sources={scope:(all_gates if arm=="reachability_flow" and scope=="both" else gates)
                  for scope in scope_options}
    for strategy,scope,explore,ratio,levels in product(("S2","S3"),scope_options,(.05,.10),(.90,.95,.98),(2,3)):
        branches=(("local",) if arm=="reachability_local" else ("flow",) if scope=="flow" else ("local","flow"))
        source=gate_sources[scope]
        supported={r["branch"] for r in source if r["full"]["y"]}
        available.update(supported)
        if not set(branches)<=supported:
            continue
        for penalty in ((0.,) if strategy=="S2" else (.02,.05,.1)):
            cfg={"strategy":strategy,"scope":scope,"lambda":penalty,"epsilon":explore,"target_recall":ratio,
                 "inference_event_s":tax,"levels":levels}
            cfg["thresholds"]=thresholds(source,Policy(cfg,weights),ratio,branches,levels)
            configs.append(cfg)
    outputs=[{"configuration":cfg,**evaluate(validation,Policy(cfg,weights),fixed)} for cfg in configs]
    prior=outputs[0]
    eligible=[]
    rng=np.random.default_rng(391399)
    n=len(validation)
    reps=rng.integers(n,size=(2000,n))
    for trial in outputs:
        individual=np.array([x["refine_s"]-y["refine_s"]
                             for x,y in zip(prior["streams"],trial["streams"],strict=True)])
        interval=np.quantile(individual[reps].sum(axis=1),(.025,.975)).tolist()
        trial["refine_s_saved_ci"]=interval
        trial["delta_q"]=trial["q"]-prior["q"]
        trial["delta_sumu"]=trial["sumu"]-prior["sumu"]
        q500=sum(r["sumu_within_500"] for r in prior["streams"])
        x500=sum(r["sumu_within_500"] for r in trial["streams"])
        trial["measured_sample_efficiency_retention"]=x500/q500 if q500 else None
        if (trial["configuration"]["strategy"] in ("S2","S3")
                and trial["q"]>=prior["q"] and trial["sumu"]>=prior["sumu"]
                and (trial["delta_q"]>0 or interval[0]>0.)
                and (q500==0 or x500>=.90*q500)):
            eligible.append(trial)
    best=max(eligible,key=lambda r:(r["q"],r["sumu"],-r["refine_s"])) if eligible else None
    return {"fixed_search_s":fixed,"validation_streams":len(validation),"comparisons":outputs,
            "selected":best,"support_search_s":inclusive,"available_positive_branches":sorted(available),
            "threshold_support_by_scope":{scope:{branch:sum(r["branch"]==branch and r["full"]["y"]
                for r in source) for branch in ("local","flow")} for scope,source in gate_sources.items()}}


def stage3(stage2):
    clocks=validation_clocks()
    validation=load_timed_rows(clocks)
    weights=read(HERE/"reachability_weights.json")[str(stage2["anchor_seed"])]
    latency=stage2["results"][str(stage2["anchor_seed"])]["prediction_latency"]["p95_ms"]/1000.
    pre=Predictor(weights["pre"])
    all_validation=[read(path) for path in original_validation_paths()]
    if len(all_validation)!=14:
        raise ValueError("the locked Stage 3 calibration requires the original 14 validation streams")
    for row in validation+all_validation:
        fill_pool_features(row["pools"],pre)
    _,all_gates=real_records(all_validation)
    results,selected={},{}
    for source,arm,n in (("neural_init_physics","reachability_local",6),("always_flow","reachability_flow",8)):
        series=[r for r in validation if r["branch"]==source]
        if len(series)!=n:
            results[arm]={"selected":None,"validation_streams":len(series),"expected_streams":n,
                          "timing_gate":False,"comparisons":[]}
            continue
        result=branch_replay(series,arm,weights,latency,all_gates)
        result["timing_gate"]=True
        results[arm]=result
        if result["selected"]:
            selected[arm]={**result["selected"]["configuration"],"fixed_validation_search_s":result["fixed_search_s"]}
    output={"cad_calls":0,"stage2_seed":stage2["anchor_seed"],"stage3_stop":not selected,"arms":results,
            "selected":selected,"timing_errors":{k:v["error"] for k,v in clocks.items() if v and "error" in v}}
    write(HERE/"stage3_replay.json",output)
    if selected:
        policy={"arms":selected,"weights_seed":stage2["anchor_seed"],
                "max_w2_sumu_relative_loss":.10,"ranking_a":"generated-only pre-scan probability",
                "stage4_cases_locked":True,"cad_calls":0}
        path=HERE/"frozen_policy.json"
        if path.exists() and read(path)!=policy:
            raise ValueError("a frozen policy already exists")
        write(path,policy)
    return output
