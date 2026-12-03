"""Collect trace-bound training and validation labels through the sealed entrances."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import math

from .runtime import HERE, bench, init_worker, open_collection_cache, protection, read_json as read, search, split, write_json as write


def schedule(division):
    jobs=[]
    for domain,counts in (("train",(18,12)),("validation",(6,8))):
        roles=division[domain]
        tasks=division[f"{domain}_tasks"]
        for arm,n in zip(("neural_init_physics","always_flow"),counts,strict=True):
            for index in range(n):
                seed=bench.SEEDS[(index//len(tasks))%len(bench.SEEDS)]
                task=tasks[index%len(tasks)]
                # Additional captures use a disjoint proposal address.
                address=seed+2419*(index+1)
                limit=320 if arm=="neural_init_physics" else (17 if domain=="train" else 12)
                jobs.append((domain,arm,index,roles,task,seed,address,limit))
    return jobs


def run_one(job):
    domain,arm,index,roles,case,seed,address,limit=job
    path=HERE/"collection"/f"{domain}-{arm}-{index:02d}.json"
    if path.exists():
        return path.name
    result=search(tuple(case),roles,seed,arm,limit=limit,capture=True,val=domain=="validation",address=address)
    write(path,{**result,"split":domain,"address":address})
    return path.name


def inventory(incoming=None):
    if incoming is None:
        incoming=[read(path) for path in sorted((HERE/"collection").glob("*.json"))]
    summary={}
    for domain in ("train","validation"):
        records=[row for row in incoming if row["split"]==domain]
        local=[e for row in records if row["branch"]=="neural_init_physics" for e in row["events"] if e["kind"]=="local"]
        pools=[p for row in records for p in row["pools"]]
        a=[i for p in pools for i in p["options"]]
        flow=[p["actual_refine"] for p in pools if p["actual_refine"]]
        summary[domain]={"shards":len(records),"local":describe(local),"flow_refinement":describe(flow),
            "flow_pools":len(pools),"flow_candidates":len(a),"flow_positive_candidates":sum(i["y"] for i in a),
            "flow_positive_pools":sum(any(o["y"] for o in p["options"] if not o["unchanged"]) for p in pools),
            "sources":dict(Counter(e["source_status"] for e in local)),
            "max_closure_mm":max((r["closure_max_mm"] for r in records),default=0.)}
    return incoming,summary


def describe(records):
    from numpy import quantile
    success=sum(item["full"]["y"] for item in records)
    bad=[item["full"]["refine_s"] for item in records if not item["full"]["y"]]
    return {"n":len(records),"positive":success,"positive_rate":success/len(records) if records else None,
            "failed_refine_s":dict(zip(("p50","p90","p95"),quantile(bad,(.5,.9,.95)).tolist())) if bad else {}}


def training_supplement_count(positives, completed_shards, sample_deficit):
    if positives>=100 and sample_deficit<=0:
        return 0
    mean_positive=positives/completed_shards if completed_shards else 0.
    needed=math.ceil(max(0,108-positives)/mean_positive) if mean_positive>0. else 16
    return min(16,max(1,needed,math.ceil(max(0,sample_deficit)/320.)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=(16,17,18),default=16)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--supplement",action="store_true")
    args=parser.parse_args()
    seal=protection()
    division=split()
    write(HERE/"reachability_split.json",division)
    open_collection_cache()
    (HERE/"collection").mkdir(exist_ok=True)
    jobs=schedule(division)
    start=time.perf_counter()
    prior_wall=0.
    if args.supplement:
        earlier=read(HERE/"stage1_collection.json")
        prior_wall=earlier["wall_s"]
        tr,va=(earlier["results"][key] for key in ("train","validation"))
        groups=[]
        combined=tr["local"]["n"]+va["local"]["n"]
        existing,_=inventory()
        train_shards=sum(row["split"]=="train" and row["branch"]=="neural_init_physics" for row in existing)
        train_jobs=training_supplement_count(tr["local"]["positive"],train_shards,6000-combined)
        if train_jobs:
            groups.append(("train","neural_init_physics",train_jobs,320))
        if va["local"]["positive"]<25:
            observed=max(.005,va["local"]["positive"]/max(1,va["local"]["n"]))
            required=math.ceil((33-va["local"]["positive"])/(observed*320.))
            groups.append(("validation","neural_init_physics",min(8,max(2,required)),320))
        if va["flow_positive_pools"]<20:
            observed=max(.05,va["flow_positive_pools"]/max(1,va["flow_pools"]))
            required=math.ceil((24-va["flow_positive_pools"])/(16*observed))
            groups.append(("validation","always_flow",min(8,max(3,required)),16))
        jobs=[]
        for domain,arm,n,limit in groups:
            tasks=division[f"{domain}_tasks"]
            for i in range(n):
                seed=bench.SEEDS[i%len(bench.SEEDS)]
                jobs.append((domain,arm,100+i,division[domain],tasks[i%len(tasks)],seed,seed+2419*(101+i),limit))
        if not jobs:
            return
        if earlier.get("supplement_executed"):
            raise ValueError("the bounded supplemental collection has already run")
        print("supplement_plan",groups,"train_positive_per_shard",
              tr["local"]["positive"]/max(1,train_shards),flush=True)
    if args.smoke:
        init_worker()
        for _,arm,_,roles,case,seed,address,_ in (jobs[0],next(job for job in jobs if job[1]=="always_flow")):
            result=search(tuple(case),roles,seed,arm,limit=2,capture=True,val=False,address=address)
            write(HERE/"tmp"/f"smoke-{arm}.json",result)
            print(arm,len(result["events"]),len(result["pools"]),flush=True)
        return
    # Alternate held/training and local/flow so both types build coverage early.
    jobs.sort(key=lambda j:(j[2],j[0],j[1]))
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
        futures=[pool.submit(run_one,job) for job in jobs]
        for job in as_completed(futures):
            print(job.result(),round(time.perf_counter()-start,1),flush=True)
    _,summary=inventory()
    write(HERE/"stage1_collection.json",{"cad_calls":0,"split":division,"results":summary,
          "wall_s":prior_wall+time.perf_counter()-start,"supplement_executed":args.supplement,
          "verified_files":seal["protected_files"]})
    print(summary,flush=True)
    protection()


if __name__=="__main__":
    main()

