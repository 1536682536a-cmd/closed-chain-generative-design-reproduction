"""Execute the two frozen blind tracks and report matched comparisons."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import time

import numpy as np

from folding_mechanism.paths import CHECKPOINTS_DIR
from folding_mechanism.evaluation.evidence import main_rows
from .helpers import load_manifest as manifest, read_json as read, write_json as write
from .runtime import HERE, STAGE4_TASKS, bench, init_worker, physics, search
from .replay import Policy
from folding_mechanism.evaluation.stats import km

PAIRS={"reachability_local":"neural_init_physics","reachability_flow":"always_flow"}
ARMS=("neural_init_physics","reachability_local","always_flow","reachability_flow")
MECHANICS=("F_max_N","T_max_Nm","kappa_max")


def scheduled(track,approved=None):
    div=manifest()["division"]
    cases=div["test_tasks"] if track==1 else STAGE4_TASKS
    approved=set(PAIRS) if approved is None else set(approved)
    arms=tuple(arm for arm in ARMS if arm in approved or track==2 and arm in {PAIRS[k] for k in approved})
    keys=[(track,arm,seed,angle,height) for arm in arms for seed in bench.SEEDS for angle,height in cases]
    order=np.random.default_rng(391302+track).permutation(len(keys))
    return [keys[i] for i in order]


def row_path(key):
    track,arm,seed,angle,height=key
    return HERE/"comparisons"/f"{track}-{arm}-{seed}-{angle}-{height}.json"


def run_one(key):
    track,arm,seed,angle,height=key
    policy_path=CHECKPOINTS_DIR/"frozen_policy.json"
    weights_path=CHECKPOINTS_DIR/"reachability_weights.json"
    configuration=read(policy_path)
    weights=read(weights_path)[str(configuration["weights_seed"])]
    binding=physics.identity([key, *(hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (policy_path, weights_path))])
    path=row_path(key)
    if path.exists():
        row=read(path)
        if row["binding"]!=binding or row["cad_calls"]:
            raise ValueError("stale blind-run binding")
        return path.name
    decide=Policy(configuration["arms"][arm],weights) if arm in PAIRS else None
    roles=sorted(manifest()["division"]["test_topologies"])
    result=search((angle,height),roles,seed,arm,decisions=decide)
    if result["coarse_sims"]<500 or result["search_seconds"]<300.:
        raise ValueError("blind run stopped before it covered both observation windows")
    if result["maximum_guided_closure_residual_mm"] is None or result["maximum_guided_closure_residual_mm"]>1.e-12:
        raise ValueError("blind run failed closure verification")
    if result["cad_calls"] or result["coarse_passes"]!=result["dense_candidates"]:
        raise ValueError("a mandatory dense check was bypassed")
    result.update(binding=binding,track=track,audit_cache="no cross-run or in-run reuse")
    write(path,result)
    return path.name


def original_rows(approved):
    main=main_rows()
    existing={PAIRS[key]:main[PAIRS[key]] for key in approved}
    if any(len(v)!=12 for v in existing.values()):
        raise ValueError("sealed baselines do not cover the 12 matched keys")
    return existing


def stat(row):
    clock=row["search_seconds"]
    obs=row["observations"]
    passed=[r for r in obs if r["qualifies"]]
    first=next((x["search_seconds"] for x in passed if x["search_seconds"]<=300.),None)
    windows={}
    for key,field,limit in (("w1","search_seconds",300.),("w2","coarse_sims",500)):
        hits=[r for r in passed if r[field]<=limit]
        windows[key]={"q":len(hits),"roles":sorted({x["role"] for x in hits})}
    prefix=[op for op in row["operations"] if op["started_seconds"]<=300.]
    ops=Counter(op["kind"] for op in prefix)
    measures={}
    for metric in MECHANICS:
        values=[r[metric] for r in passed if r["search_seconds"]<=300. and r.get(metric) is not None]
        measures[metric]={"median":float(np.median(values)) if values else None,
                          "best":min(values) if values else None}
    data={**windows,"case":row["task"],"seed":row["seed"],"event":{"seconds":300. if first is None else first,
          "event":first is not None},"cad_calls":row["cad_calls"],"total_search_s":clock,
          "audit_s":row["audit_s"],"audit_unresolved":row["audit_unresolved"],
          "two_d_qualified":sum(x["status"]=="TWO_D_QUALIFIED" for x in obs),
          "qualified_total":len(passed),"closure_max_mm":row["maximum_guided_closure_residual_mm"],
          "mechanics_w1":measures,
          "coarse_at300":ops["coarse_path"],"dense_at300":ops["driven_path"],
          "refinement_sims_at300":ops["position_controlled_path"],
          "initial_deployment_checks_at300":ops["batch_initial_geometry"],
          "total_sims":row["dense_sims"]+row["coarse_sims"]+row["refinement_sims"]}
    if "refine_s" in row:
        entries=[r for r in row["refinement_log"] if r["time"]<=300.]
        data.update(refine_s=row["refine_s"],productive_refine_s=row["productive_refine_s"],
                    wasted_refine_s=row["wasted_refine_s"],reachability_infer_s=row["reachability_infer_s"],
                    refine_at300_s=sum(r["refine_s"] for r in entries),
                    wasted_refine_at300_s=sum(r["refine_s"] for r in entries if not r["y"]),
                    cold_attempts_at300=row["exploration_at300"].get("cold",0),
                    flow_calls_at300=row["exploration_at300"].get("flow",0),
                    gated_decisions=row["gated_decisions"],refine_time_source="direct refine_seed timer")
    else:
        chrono=row["operations"]
        durations=[max(0.,min(300.,chrono[i+1]["started_seconds"] if i+1<len(chrono) else clock)
                         - op["started_seconds"])
                   for i,op in enumerate(chrono)
                   if op["kind"]=="position_controlled_path" and op["started_seconds"]<300.]
        data.update(refine_at300_s=sum(durations),refine_time_source="position-controlled operations spans",
                    archived_flow_calls=row.get("routes",{}).get("flow",0),
                    archived_cold_attempts=row.get("construction_or_projection_attempts"))
    return data


def aggregate(several):
    rows=[stat(row) for row in several]
    out={}
    for key in ("w1","w2"):
        entries=[row[key] for row in rows]
        out[key]={"q":sum(r["q"] for r in entries),"sumu":sum(len(r["roles"]) for r in entries),
                  "unionu":len(set().union(*(r["roles"] for r in entries)))}
    event=km([r["event"] for r in rows],"seconds")
    out.update(runs=len(rows),ttfs={**event,"censor_s":300.},
               mechanics_by_run=[r["mechanics_w1"] for r in rows],details=rows)
    for key in ("refine_s","productive_refine_s","wasted_refine_s","refine_at300_s","wasted_refine_at300_s",
                "reachability_infer_s","coarse_at300","dense_at300","refinement_sims_at300",
                "initial_deployment_checks_at300","cold_attempts_at300","flow_calls_at300",
                "total_sims","two_d_qualified","qualified_total","audit_unresolved","audit_s"):
        if all(key in r for r in rows):
            out[key]=sum(r[key] for r in rows)
    out["closure_max_mm"]=max(r["closure_max_mm"] or 0. for r in rows)
    out["mechanics_w1"]={}
    for key in MECHANICS:
        observed=[r[key] for row in several for r in row["observations"]
                  if r["qualifies"] and r["search_seconds"]<=300. and r[key] is not None]
        out["mechanics_w1"][key]={"median":float(np.median(observed)) if observed else None,
                                 "best":min(observed) if observed else None}
    return out


def compare(rows):
    conditions={arm:aggregate(rows[arm]) for arm in ARMS if arm in rows}
    paired={}
    for trial,control in PAIRS.items():
        if trial not in conditions:
            continue
        nominal=conditions[control]
        proposed=conditions[trial]
        bind=lambda row:(tuple(row["case"]),row["seed"])
        base={bind(r):r for r in nominal["details"]}
        test={bind(r):r for r in proposed["details"]}
        if len(base)!=nominal["runs"] or set(base)!=set(test):
            raise ValueError("blind pair keys differ")
        quantities={}
        for key in ("cold_attempts_at300","flow_calls_at300","coarse_at300",
                    "initial_deployment_checks_at300","refinement_sims_at300"):
            if key in nominal and key in proposed:
                quantities[key]=proposed[key]-nominal[key]
        w2=nominal["w2"]["sumu"]
        paired[trial]={"control":control,"delta_q_w1":proposed["w1"]["q"]-nominal["w1"]["q"],
                       "delta_sumu_w1":proposed["w1"]["sumu"]-nominal["w1"]["sumu"],
                       "w2_sumu_guard":None if not w2 else proposed["w2"]["sumu"]/w2>=.90,
                       "release_transfer_at300":quantities,
                       "paired_w1_q":[proposed_row["w1"]["q"]-base[k]["w1"]["q"]
                                      for k,proposed_row in sorted(test.items())]}
    return {"arms":conditions,"paired":paired}


def stage4(workers):
    if workers not in (16,17,18):
        raise ValueError("use 16 to 18 fixed workers")
    approved=tuple(read(CHECKPOINTS_DIR/"frozen_policy.json")["arms"])
    if not approved:
        raise ValueError("a blind run requires a passing replay and a frozen policy")
    init_worker()
    (HERE/"comparisons").mkdir(exist_ok=True)
    start=time.perf_counter()
    outcomes={}
    for track in (1,2):
        keys=scheduled(track,approved)
        print("track",track,"runs",len(keys),"workers",workers,flush=True)
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
            tasks=[pool.submit(run_one,key) for key in keys]
            for task in as_completed(tasks):
                print(task.result(),flush=True)
        rows=original_rows(approved) if track==1 else {}
        for arm in ARMS:
            fresh=[read(row_path(k)) for k in keys if k[1]==arm]
            if fresh:
                rows[arm]=fresh
        outcomes[str(track)]=compare(rows)
    result={"cad_calls":0,"wall_s":time.perf_counter()-start,"tracks":outcomes,
            "approved_arms":list(approved),"new_runs":sum(len(scheduled(t,approved)) for t in (1,2))}
    write(HERE/"stage4_blind.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    stage4(parser.parse_args().workers)

