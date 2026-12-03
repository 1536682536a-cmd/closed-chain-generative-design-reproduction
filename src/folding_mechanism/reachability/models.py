"""Fit and calibrate small predictors on training topologies only."""
import math
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from folding_mechanism.paths import CHECKPOINTS_DIR, default_work_dir
from .helpers import read_json as read, write_json as write
HERE = default_work_dir()
from .collector import inventory

SEEDS=(42,1024,2025)
RECALL=(.90,.95,.98)


def real_records(rows):
    a=[]
    b=[]
    for row in rows:
        for event in row["events"]:
            if event["kind"]=="local":
                b.append({**event,"branch":"local"})
        for pool in row["pools"]:
            a.append(pool)
            if pool["actual_refine"] is not None:
                b.append({**pool["actual_refine"],"branch":"flow","role":pool["role"],"selected":True})
            seen={pool["actual_refine"]["candidate_id"]} if pool["actual_refine"] else set()
            for option in pool["options"]:
                if option["full"] is not None and option["incumbent_id"] not in seen:
                    seen.add(option["incumbent_id"])
                    b.append({"b":option["b"],"full":option["full"],"branch":"flow",
                              "role":pool["role"],"selected":False})
    return a,b


def data_a(pools):
    x=[]
    y=[]
    for pool in pools:
        for option in pool["options"]:
            x.append(option["a"])
            y.append(option["y"])
    return np.asarray(x),np.asarray(y,dtype=float)


def data_b(rows):
    return (np.asarray([row["b"] for row in rows]),
            np.asarray([row["full"]["y"] for row in rows],dtype=float),
            np.asarray([row["full"]["refine_s"] for row in rows]))


def fit(x,y,seed, *, binary):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mu=x.mean(axis=0)
    sd=np.maximum(x.std(axis=0),.01)
    raw=torch.as_tensor((x-mu)/sd,dtype=torch.float32)
    answers=torch.as_tensor(y,dtype=torch.float32)
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],24),torch.nn.Tanh(),torch.nn.Linear(24,1))
    optim=torch.optim.AdamW(model.parameters(),lr=2.e-3,weight_decay=.02)
    ratio=max(1.,min(8.,math.sqrt((len(y)-y.sum())/max(1.,y.sum())))) if binary else 1.
    for epoch in range(36):
        order=rng.permutation(len(raw))
        for start in range(0,len(order),192):
            ids=order[start:start+192]
            pred=model(raw[ids]).ravel()
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(pred,answers[ids],pos_weight=pred.new_tensor(ratio))
                  if binary else torch.nn.functional.smooth_l1_loss(pred,answers[ids],beta=.15))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    w1,b1,w2,b2=[p.detach().cpu().numpy().tolist() for p in model.parameters()]
    return {"mu":mu.tolist(),"sd":sd.tolist(),"w1":w1,"bias1":b1,"w2":w2[0],"bias2":b2[0]}


class Predictor:
    def __init__(self,m):
        self.mu,self.sd,self.w1,self.w2=[np.asarray(m[k]) for k in ("mu","sd","w1","w2")]
        self.b1=np.asarray(m["bias1"] if "bias1" in m else m["b1"])
        self.b2=m["bias2"] if "bias2" in m else m["b2"]
        self.cal=m.get("platt")

    def __call__(self,x):
        hidden=np.tanh(((np.asarray(x)-self.mu)/self.sd)@self.w1.T+self.b1)
        value=hidden@self.w2+self.b2
        return expit(value*self.cal[0]+self.cal[1]) if self.cal is not None else value


def platt(score,y):
    def loss(p):
        raw=np.asarray(p[0]*score+p[1])
        value=np.logaddexp(0.,raw).mean()-(y*raw).mean()+1.e-4*(p[0]-1.)**2
        return float(value)
    opt=minimize(loss,[1.,0.],bounds=((1.e-4,20.),(-30.,30.)),method="L-BFGS-B")
    if not opt.success:
        raise ValueError(f"probability calibration failed: {opt.message}")
    return opt.x.tolist()


def metrics(y,score):
    y=np.asarray(y,dtype=bool)
    n=int(y.sum())
    if not n or n==len(y):
        return {"roc_auc":None,"pr_auc":None,"positive":n,"n":len(y)}
    roc=(rankdata(score)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
    ix=np.argsort(-np.asarray(score),kind="stable")
    ordered=np.asarray(score)[ix]
    cuts=np.r_[np.flatnonzero(ordered[1:]!=ordered[:-1]),len(ix)-1]
    tp=np.cumsum(y[ix])[cuts]
    pr=(np.diff(np.r_[0,tp])*tp/(cuts+1)).sum()/n
    return {"roc_auc":float(roc),"pr_auc":float(pr),"positive":n,"n":len(y)}


def flow_metrics(pools,pre):
    values={"reachability":[],"full_critic":[],"random":[]}
    for pool in pools:
        # All methods compare over the same generated alternatives.
        generated=[option for option in pool["options"] if not option["unchanged"]]
        if not generated:
            continue
        y=np.array([i["y"] for i in generated],dtype=float)
        scores=pre([i["a"] for i in generated])
        width=min(3,len(y))
        discounts=1/np.log2(np.arange(width)+2)
        ideal=np.sort(y)[::-1][:width]@discounts
        def quality(score):
            rank=np.argsort(-np.asarray(score),kind="stable")[:width]
            return [y[rank[0]],float(y[rank].any()),float(y[rank]@discounts/ideal) if ideal else 0.]
        values["reachability"].append(quality(scores))
        values["full_critic"].append(quality([i["critic"] for i in generated]))
        misses=len(y)-int(y.sum())
        values["random"].append([float(y.mean()),1-(math.comb(misses,width)/math.comb(len(y),width)
                             if misses>=width else 0.),float(y.mean()*discounts.sum()/ideal) if ideal else 0.])
    return {name:{**dict(zip(("hit1","hit3","ndcg3"),np.mean(observed,axis=0).tolist())),"pools":len(observed)}
            for name,observed in values.items()}


def retention_cut(score,positive,r):
    qualifiers=np.sort(score[positive])
    if not len(qualifiers):
        raise ValueError("no positive sample for retention calibration")
    return float(qualifiers[max(0,len(qualifiers)-math.ceil(r*len(qualifiers)))])


def gate_metrics(rows, post):
    bx,y,cost=data_b(rows)
    group=np.asarray([r["role"] for r in rows])
    positive=y.astype(bool)
    estimate=post(bx)
    result={}
    for name in ("local","flow","flow_selected","all"):
        branch=np.array([r["branch"]==name or name=="all" or
                         (name=="flow_selected" and r["branch"]=="flow" and r.get("selected",False))
                         for r in rows])
        score,obs,c=estimate[branch],positive[branch],cost[branch]
        roles=group[branch]
        if not obs.any() or obs.all():
            if name!="flow_selected":
                raise ValueError(f"insufficient observed gate labels for {name}")
            result[name]={str(r):{"threshold":None,"retained_positive":None,"failure_interception":None,
                                  "wasted_seconds_saved_ratio":None,"wasted_seconds_saved_ci":None,
                                  "eligible_failures":int((~obs).sum()),"observed_positives":int(obs.sum()),
                                  "saved_refine_s":None} for r in RECALL}
            continue
        domain={}
        units=np.unique(roles)
        seq=np.random.default_rng(391252)
        groups=[np.flatnonzero(roles==role) for role in units]
        draws=[np.concatenate([groups[i] for i in seq.integers(len(groups),size=len(groups))]) for _ in range(1200)]
        for recall in RECALL:
            threshold=retention_cut(score,obs,recall)
            intercepted=~obs & (score<threshold)
            failure=~obs
            fraction=float(c[intercepted].sum()/max(np.finfo(float).tiny,c[failure].sum()))
            ci=[float(c[index][intercepted[index]].sum()/c[index][failure[index]].sum())
                for index in draws if c[index][failure[index]].sum()>0]
            domain[str(recall)]={"threshold":threshold,"retained_positive":float((score[obs]>=threshold).mean()),
                "failure_interception":float(intercepted.sum()/failure.sum()),"wasted_seconds_saved_ratio":fraction,
                "wasted_seconds_saved_ci":np.quantile(ci,(.025,.975)).tolist() if ci else None,
                "eligible_failures":int(failure.sum()),"observed_positives":int(obs.sum()),
                "saved_refine_s":float(c[intercepted].sum())}
        result[name]=domain
    return result


def validation_latency(pre,post,cost,a,b):
    durations=[]
    for _ in range(300):
        start=time.perf_counter()
        pre(a[:24])
        post(b[0])
        cost(b[0])
        durations.append(1000*(time.perf_counter()-start))
    return dict(zip(("p50_ms","p95_ms","p99_ms"),np.quantile(durations,(.5,.95,.99)).tolist()))


def topology_folds(roles, seed=391118):
    values=sorted(set(roles))
    rng=np.random.default_rng(seed)
    rng.shuffle(values)
    return {role:i%3 for i,role in enumerate(values)}


def fold_logits(x,y,groups,seed):
    scores=np.empty(len(y),dtype=float)
    for fold in range(3):
        hold=groups==fold
        if not (y[~hold].any() and (~y[~hold].astype(bool)).any() and hold.any()):
            raise ValueError("one decision point lacks positive labels in a topology fold")
        scores[hold]=Predictor(fit(x[~hold],y[~hold],seed+fold,binary=True))(x[hold])
    return scores


def pool_features(probabilities):
    scores=np.sort(probabilities)
    return [float(scores[-1]),float(scores[-3:].mean()),float(scores.std()),len(scores)/24.]


def set_pool_features(pool,probabilities):
    values=pool_features(probabilities)
    for option in pool["options"]:
        option["b"][-4:]=values
    if pool["actual_refine"] is not None:
        pool["actual_refine"]["b"][-4:]=values


def fill_pool_features(pools,pre):
    for pool in pools:
        set_pool_features(pool,pre([option["a"] for option in pool["options"]]))


def stage2(rows=None, output=None):
    torch.set_num_threads(1)
    rows,collection=inventory(rows)
    training=[row for row in rows if row["split"]=="train"]
    validation=[row for row in rows if row["split"]=="validation"]
    train_pools,_=real_records(training)
    val_pools,_=real_records(validation)
    ax,ay=data_a(train_pools)
    vx,vy=data_a(val_pools)
    if not ay.any() or not vy.any():
        raise ValueError("one decision point lacks positive labels")
    folds=topology_folds([role for row in training for role in row["roles"]])
    a_groups=np.asarray([folds[p["role"]] for p in train_pools for _ in p["options"]])
    total_s=[option["direct"]["search_s"]+(option["full"]["search_s"] if option["full"] else 0.)
             for pool in train_pools for option in pool["options"]]
    report,model_set={},{}
    for seed in SEEDS:
        a_oof=fold_logits(ax,ay,a_groups,seed)
        a_cal=platt(a_oof,ay)
        a={**fit(ax,ay,seed,binary=True),"platt":a_cal}
        pre=Predictor(a)
        oof_prob=np.empty(len(ay))
        for fold in range(3):
            held=a_groups==fold
            slope,bias=platt(a_oof[~held],ay[~held])
            oof_prob[held]=expit(slope*a_oof[held]+bias)
        cursor=0
        for pool in train_pools:
            size=len(pool["options"])
            set_pool_features(pool,oof_prob[cursor:cursor+size])
            cursor+=size
        assert cursor==len(oof_prob)
        fill_pool_features(val_pools,pre)
        _,train_b=real_records(training)
        _,val_b=real_records(validation)
        bx,by,bc=data_b(train_b)
        ux,uy,uc=data_b(val_b)
        if not by.any() or not uy.any():
            raise ValueError("one decision point lacks positive labels")
        assert np.all(bx[[r["branch"]=="local" for r in train_b],-4:]==0)
        assert np.all(ux[[r["branch"]=="local" for r in val_b],-4:]==0)
        b_groups=np.asarray([folds[r["role"]] for r in train_b])
        b_oof=fold_logits(bx,by,b_groups,seed+300)
        b={**fit(bx,by,seed,binary=True),"platt":platt(b_oof,by)}
        c=fit(bx[by==0],np.log1p(bc[by==0]),seed,binary=False)
        total=fit(ax,np.log1p(total_s),seed,binary=False)
        post,cost=Predictor(b),Predictor(c)
        flow=flow_metrics(val_pools,pre)
        gate=gate_metrics(val_b,post)
        clock=validation_latency(pre,post,cost,vx,ux)
        neg=uy==0
        logcost=np.log1p(uc[neg])
        report[str(seed)]={"classification_a":metrics(vy,pre(vx)),"classification_b":metrics(uy,post(ux)),
                           "failed_cost_mae_log_s":float(np.mean(np.abs(cost(ux[neg])-logcost))),
                           "flow_order":flow,"gate":gate,"prediction_latency":clock,
                           "b_features":int(bx.shape[1]),"a_train_oof":len(a_oof),"b_train_oof":len(b_oof),
                           "val_pool_features":len(val_pools),"pool_features_from_stage_a":4}
        model_set[str(seed)]={"pre":a,"post":b,"cost":c,"total":total,
                             "c_ref":max(1e-5,float(np.median(bc[by==0])))}
        print(seed,clock,flow["reachability"],flush=True)
    anchor=str(SEEDS[0])
    result=report[anchor]
    gate=result["gate"]
    flow=result["flow_order"]
    local_save=gate["local"]["0.9"]["wasted_seconds_saved_ratio"]
    flow_save=gate["flow"]["0.9"]["wasted_seconds_saved_ratio"]
    stopped=(local_save<.15 and flow_save<.15 and flow["reachability"]["hit1"]<=flow["full_critic"]["hit1"]
             and flow["reachability"]["hit1"]<=flow["random"]["hit1"])
    variability={}
    for name,series in {
        "flow_hit1":[r["flow_order"]["reachability"]["hit1"] for r in report.values()],
        "local_saved_at90":[r["gate"]["local"]["0.9"]["wasted_seconds_saved_ratio"] for r in report.values()],
        "flow_saved_at90":[r["gate"]["flow"]["0.9"]["wasted_seconds_saved_ratio"] for r in report.values()],
    }.items():
        variability[name]={"mean":float(np.mean(series)),"sd":float(np.std(series,ddof=1))}
    unchanged={"pools":len(val_pools),
               "full_critic_selected_unchanged":sum(any(o["unchanged"] and o["candidate_id"]==p["selected"]
                                                        for o in p["options"]) for p in val_pools),
               "reachability_selected_unchanged":sum(all(o["unchanged"] for o in p["options"]) for p in val_pools)}
    measurements={"cad_calls":0,"anchor_seed":int(anchor),"hard_stop":stopped,"results":report,"variability":variability,
                  "unchanged_selection":unchanged,"probability_calibration":"three topology folds within Reach-Train",
                  "fit_topologies":sorted(folds),"folds":folds,
                  "latency_pass":all(v["prediction_latency"]["p95_ms"]<1. for v in report.values())}
    destination = HERE if output is None else output
    write(destination/"reachability_weights.json",model_set)
    write(destination/"stage2_validation.json",measurements)
    return measurements
