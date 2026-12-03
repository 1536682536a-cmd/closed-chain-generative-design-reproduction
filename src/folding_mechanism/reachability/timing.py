"""Bind audit-free timing sidecars to the unchanged validation streams."""
from concurrent.futures import ProcessPoolExecutor, as_completed

from folding_mechanism.evaluation.evidence import digest
from .runtime import HERE, TimingMismatch, init_worker, read_json as read, search, write_json as write


def original_validation_paths():
    prefix="validation-"
    return sorted(path for path in (HERE/"collection").glob(f"{prefix}*.json")
                  if int(path.stem.rsplit("-",1)[1])<100)


def time_one(path):
    record=read(path)
    checksum=digest(path)
    if all("search_s" in e for e in record["events"]):
        return path.name,None
    sidecar=HERE/"timing"/path.name
    if sidecar.is_file() and read(sidecar)["input_sha256"]==checksum:
        return path.name,sidecar
    args=(tuple(record["task"]),record["roles"],record["seed"],record["branch"])
    kwargs={"capture":True,"val":False,"address":record["address"],"clock_trace":record}
    try:
        matched=search(*args,**kwargs)
    except TimingMismatch:
        # If omitting already measured local evaluations changes the exact stream,
        # regenerate the clock with the complete original processing sequence.
        matched=search(*args,**kwargs,skip_timing_refines=False)
    write(sidecar,{**matched,"input_sha256":checksum})
    return path.name,sidecar


def validation_clocks():
    (HERE/"timing").mkdir(exist_ok=True)
    paths=original_validation_paths()
    data={}
    with ProcessPoolExecutor(max_workers=16,initializer=init_worker) as pool:
        jobs={pool.submit(time_one,path):path for path in paths}
        for job in as_completed(jobs):
            try:
                name,clock=job.result()
            except TimingMismatch as error:
                name=jobs[job].name
                data[name]={"error":str(error)}
                print("search clock unmatched",name,str(error),flush=True)
                continue
            data[name]=read(clock) if clock is not None else None
            print("search clock",name,"sidecar" if clock else "captured",flush=True)
    return data


def load_timed_rows(clocks):
    rows=[]
    for path in original_validation_paths():
        row=read(path)
        clock=clocks[path.name]
        if clock is not None and "error" in clock:
            continue
        if clock is not None and clock["input_sha256"]!=digest(path):
            raise ValueError("the validation clock is bound to a different collection shard")
        for i,event in enumerate(row["events"]):
            if "search_s" not in event:
                if event["kind"]=="cold":
                    event["search_s"]=clock["cold_search_s"][str(i)]
                elif event["kind"]=="local":
                    full=event["full"]
                    event["search_s"]=max(0.,event["wall_s"]-full["wall_s"])+full["search_s"]
                else:
                    slot=event["pool"]
                    actual=row["pools"][slot].get("actual_direct")
                    direct_search=clock["direct_search_s"].get(str(slot),0.)
                    if actual is not None:
                        actual["search_s"]=direct_search
                    full=row["pools"][slot].get("actual_refine")
                    ref=full["full"]["search_s"] if full is not None else 0.
                    other=max(0.,event["wall_s"]-(actual["wall_s"] if actual else 0.)
                              - event["baseline_refine_wall_s"])
                    event["search_s"]=other+direct_search+ref
        rows.append(row)
    return rows

