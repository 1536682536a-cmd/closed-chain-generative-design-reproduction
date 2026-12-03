"""Persistent multi-family projection-profile task and discovery controller."""
from collections import Counter
from pathlib import Path
import time
import numpy as np

from spatial_folding_wing.dual_route.storage import Library,evidence,evidence_current,identity,read,write_new
from spatial_folding_wing.dual_route_v3.adapters import topology_code
from spatial_folding_wing.dual_route_v3.model import task_key
from spatial_folding_wing.dual_route_v3.workflow import jsonable
from spatial_folding_wing.dual_route_v5.state import State,now
from . import model,generation
from .model import ROOT,ACCEPTED,CHECKER,Environment
from .adapters import registry


def initialize(root,config_path):
    config=read(config_path)
    tasks=[read(ROOT / p) for p in config["tasks"]]
    for task in tasks:
        model.validate(task)
    root.mkdir(parents=True,exist_ok=False)
    library=Library.create(root / "library")
    state=State(root)
    code=Environment(tasks[0]).provenance
    code.update(evidence([config_path,ROOT / "scripts/folding_wing_dual_route_v6.py",
        ROOT / "src/spatial_folding_wing/dual_route_v5/state.py",*(ROOT / p for p in config["tasks"])],ROOT))
    frozen={"config":config,"input_code_sha256":code,"model_key":identity(code),"created_utc":now()}
    write_new(root / "frozen.json",frozen)
    state.put_meta("frozen",frozen)
    inventory=[]
    for family,adapter in registry().items():
        topo=library.put("topologies",{"canonical_code":topology_code(adapter.bodies,adapter.pairs)},
            {"family":family,"body_ids":adapter.bodies,"joint_pairs":adapter.pairs,
             "level":"FINITE_MATERIAL_AND_KINEMATIC_ADAPTER_AVAILABLE"})[0]
        inventory.append({"family":family,"topology_id":topo,"body_count":len(adapter.bodies),
            "joint_count":len(adapter.pairs),"generic_mobility":3*(len(adapter.bodies)-1)-2*len(adapter.pairs)})
    all_domains={}
    for task in tasks:
        key=task_key(task)
        state.add_task(key,task)
        candidates,diagnostics=generation.domains(Environment(task),config["generation"])
        all_domains[key]={"families":candidates,"diagnostics":diagnostics}
    write_new(root / "proposal_domains.json",all_domains)
    state.put_meta("domains_sha256",evidence([root / "proposal_domains.json"],ROOT))
    write_new(root / "capability_inventory.json",inventory)
    state.close()
    return inventory


class Controller:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.state,self.library=State(root),Library(self.root / "library")
        self.frozen=self.state.meta("frozen")
        if not evidence_current(self.frozen["input_code_sha256"],ROOT) or not evidence_current(self.state.meta("domains_sha256"),ROOT):
            raise ValueError("Frozen code/input/domain identity changed; initialize a new campaign version")
        self.config=self.frozen["config"]
        self.domains=read(self.root / "proposal_domains.json")
        self.adapters=registry()
        self.environments={}
        self.cache={}
        for case in self.library.records("cases"):
            if case["status"] in {ACCEPTED,"SAMPLED_TASK_REJECTED"}:
                self.cache[(case["task_key"],case["family"],case["spec_key"])]=case

    def environment(self,key):
        if key not in self.environments:
            self.environments[key]=Environment(self.state.task(key))
        return self.environments[key]

    def selected(self,key):
        groups={}
        for case in self.cache.values():
            if case["task_key"]==key and case["status"]==ACCEPTED and evidence_current(case["evidence_sha256"],ROOT):
                groups.setdefault(case["topology_id"],{})[case["instance_id"]]=case
        return [{k:c[k] for k in ("id","family","instance_id","topology_id","metrics")}
                for g in groups.values() for c in sorted(g.values(),key=lambda r:r["instance_id"])[:self.config["representatives_per_topology"]]]

    def fill(self,key,family):
        self.state.db.execute("INSERT OR IGNORE INTO streams(task,family) VALUES(?,?)",(key,family))
        cursor=self.state.db.execute("SELECT cursor FROM streams WHERE task=? AND family=?",(key,family)).fetchone()[0]
        items=self.domains[key]["families"][family]
        if cursor>=len(items):
            self.state.db.commit()
            return False
        self.state.enqueue(key,family,items[cursor])
        self.state.db.execute("UPDATE streams SET cursor=? WHERE task=? AND family=?",(cursor+1,key,family))
        self.state.db.commit()
        return True

    def evaluate(self,job,folder):
        family,spec=job["family"],job["payload"]["spec"]
        cache_key=(job["task"],family,identity(spec))
        cached=self.cache.get(cache_key)
        path=folder / f"attempt_{job['attempt_id']:06d}.json"
        if cached and evidence_current(cached["evidence_sha256"],ROOT):
            write_new(path,{"status":"CACHED","case_id":cached["id"],"raw_record":cached["raw_record"]})
            return cached["status"],path,0
        environment,adapter=self.environment(job["task"]),self.adapters[family]
        started=time.perf_counter()
        built=None
        try:
            for field in ("x0_mm","s"):
                if not environment.task["cut_bounds"][field][0]<=spec["cut"][field]<=environment.task["cut_bounds"][field][1]:
                    raise ValueError("CUT_OUTSIDE_TASK_DOMAIN")
            built=adapter.build(environment,spec)
            result=model.check(environment.task,built,adapter.owner_joints)
        except ValueError as error:
            result={"status":"UNKNOWN","reason":str(error),"checker":CHECKER}
        topo=identity({"canonical_code":topology_code(adapter.bodies,adapter.pairs)})
        instance=None
        if built is not None:
            instance=self.library.put("instances",{"topology_id":topo,"geometry":jsonable(built["intrinsic"])},
                {"family":family,"topology_id":topo,"members":jsonable(built["members"]),
                 "level":"FINITE_GEOMETRY_AND_NUMERICAL_MOTION_AVAILABLE"})[0]
        raw={"task":environment.task,"family":family,"spec":spec,"origin":job["payload"]["origin"],
             "result":result,"built":jsonable(built),"owner_joints":adapter.owner_joints,
             "elapsed_seconds":time.perf_counter()-started}
        write_new(path,raw)
        provenance={**self.frozen["input_code_sha256"],**evidence([path],ROOT)}
        record={"task_key":job["task"],"family":family,"spec_key":identity(spec),"evidence":provenance}
        case_id=self.library.put("cases",record,{"task_key":job["task"],"task":environment.task,
            "family":family,"spec":spec,"spec_key":identity(spec),"topology_id":topo,"instance_id":instance,
            "status":result["status"],"reason":result.get("reason"),"checker":CHECKER,
            "raw_record":path.relative_to(ROOT).as_posix(),"evidence_sha256":provenance,
            "metrics":{k:v for k,v in result.items() if k not in {"pair_records","witness"}}})[0]
        if result["status"] in {ACCEPTED,"SAMPLED_TASK_REJECTED"}:
            self.cache[cache_key]=self.library.get("cases",case_id)
        return result["status"],path,1

    def batch(self,key,mode,budget,deadline,only_ids=None):
        serial=self.state.db.execute("INSERT INTO batches(started) VALUES(?)",(now(),)).lastrowid
        self.state.db.commit()
        name=f"batch_{serial:06d}"
        folder=self.library.new_run(name)
        write_new(folder / "frozen.json",{"task":self.state.task(key),"mode":mode,"budget":budget,
            "model_key":self.frozen["model_key"],"queue_before":self.state.summary(),"started_utc":now()})
        counts={f:Counter() for f in self.adapters}
        elapsed={f:0. for f in self.adapters}
        while time.perf_counter()<deadline and not (self.root / "STOP").exists():
            advanced=False
            for family in self.adapters:
                if time.perf_counter()>=deadline or (self.root / "STOP").exists():
                    break
                if counts[family]["validations"]>=budget["validations_per_family"] or elapsed[family]>=budget["seconds_per_family"]:
                    continue
                tick=time.perf_counter()
                job=self.state.take(key,family,"evaluate",name,only_ids.get(family,[]) if only_ids is not None else None)
                while job is None and only_ids is None and self.fill(key,family):
                    job=self.state.take(key,family,"evaluate",name)
                if job is None:
                    continue
                advanced=True
                try:
                    status,path,fresh=self.evaluate(job,folder)
                except Exception as error:
                    path=folder / f"failure_{job['attempt_id']:06d}.json"
                    write_new(path,{"type":type(error).__name__,"message":str(error),"task_feasibility":"UNKNOWN"})
                    self.state.finish(job,"UNKNOWN",path,1)
                    raise
                self.state.finish(job,status,path,1)
                counts[family]["validations"]+=fresh
                counts[family]["cache_hits"]+=1-fresh
                counts[family][status]+=1
                elapsed[family]+=time.perf_counter()-tick
            if not advanced:
                break
        selected=self.selected(key)
        result={"mode":mode,"task_key":key,"counts":{f:dict(c) for f,c in counts.items()},
            "seconds_per_family":elapsed,"selected":selected,"queue_after":self.state.summary(),
            "state":"FEASIBLE_CANDIDATES_AVAILABLE" if selected else "SEARCH_INCOMPLETE",
            "diversity_target_met":len({r["topology_id"] for r in selected})>=self.config["wanted_topologies"]}
        write_new(folder / "result.json",result)
        self.state.db.execute("UPDATE batches SET finished=?,result_path=? WHERE id=?",(now(),str(folder / "result.json"),serial))
        self.state.db.commit()
        write_new(folder / "manifest.json",{"input_code_sha256":self.frozen["input_code_sha256"],
            "outputs_sha256":evidence(list(folder.glob("*.json")),ROOT)})
        return result

    def run(self,key,mode,batches=1,seconds=120):
        self.state.recover()
        deadline=time.perf_counter()+seconds
        results=[]
        if mode=="solve":
            accepted=self.selected(key)
            if len({c["topology_id"] for c in accepted})<self.config["wanted_topologies"]:
                ids={f:[] for f in self.adapters}
                for family in self.adapters:
                    pool=sorted((c for c in self.cache.values() if c["family"]==family and c["status"]==ACCEPTED
                                 and c["task_key"]!=key and evidence_current(c["evidence_sha256"],ROOT)),key=lambda c:c["spec_key"])
                    for c in pool[:self.config["task_retrieval_per_family"]]:
                        ids[family].append(self.state.enqueue(key,family,c["spec"],origin="retrieval")[0])
                results.append(self.batch(key,"retrieval",{"validations_per_family":self.config["task_retrieval_per_family"],
                    "seconds_per_family":10},deadline,ids))
                results.append(self.batch(key,"targeted",self.config["task_budget"],deadline))
        else:
            for _ in range(batches):
                if time.perf_counter()>=deadline or (self.root / "STOP").exists():
                    break
                results.append(self.batch(key,"discovery",self.config["discovery_budget"],deadline))
        selected=self.selected(key)
        result={"mode":mode,"task_key":key,"state":"FEASIBLE_CANDIDATES_AVAILABLE" if selected else "SEARCH_INCOMPLETE",
            "selected":selected,"found_topologies":len({c["topology_id"] for c in selected}),
            "diversity_target_met":len({c["topology_id"] for c in selected})>=self.config["wanted_topologies"],
            "batches":results,"queue":self.state.summary(),"library":self.library.snapshot(),
            "scope":"Declared finite projection-crossing profile; incomplete search is not infeasibility"}
        folder=self.root / "invocations";folder.mkdir(exist_ok=True)
        write_new(folder / f"invocation_{len(list(folder.glob('*.json')))+1:06d}.json",result)
        return result
