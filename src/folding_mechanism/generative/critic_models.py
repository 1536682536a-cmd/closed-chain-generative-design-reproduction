"""Three-seed observed-outcome Critic feature and head comparisons."""
from collections import defaultdict
from copy import deepcopy
import math
import time

import numpy as np
from scipy.stats import rankdata
from scipy.optimize import minimize_scalar
import torch

from folding_mechanism.paths import CHECKPOINTS_DIR
from folding_mechanism.evaluation import benchmark as bench
from .evidence_data import VARIANTS, features
from .networks import Critic, critic_losses

EPOCHS = 8
BATCH = 128
PAIR_BATCH = 4
POSITIVE_BATCH = 4
ORDER_WEIGHT = 0.3


def critic_lane(variant, seed):
    return CHECKPOINTS_DIR / f"seed{seed}" / f"critic_{variant}.pt"


def batch(dataset, indices, device):
    kwargs = {"device": device}
    condition = {k: torch.as_tensor(v[indices], **kwargs) for k, v in dataset["condition"].items()}
    labels = {k: torch.as_tensor(v[indices], **kwargs) for k, v in dataset["fitness"].items()}
    actions = torch.as_tensor(dataset["action"][indices], **kwargs)
    weights = torch.as_tensor(dataset["weight"][indices], **kwargs)
    return condition, labels, actions, weights


def repair_scale(dataset):
    action, valid = dataset["action"], dataset["condition"]["action_valid"]
    rms = np.sqrt((action**2).sum(axis=0) / valid.sum(axis=0).clip(1))
    floors = np.array([.004] * 20 + [.002, .002, .004], dtype=np.float32)
    return np.maximum(rms, floors).astype(np.float32)


def calibration(logits, labels):
    def error(log_temperature):
        value = logits / math.exp(log_temperature)
        return float(np.mean(np.logaddexp(0., value) - labels * value))
    found = minimize_scalar(error, bounds=(-3., 3.), method="bounded")
    return math.exp(float(found.x))


class FeatureCritic(Critic):
    def __init__(self, variant, action_scale=None):
        super().__init__(True, action_scale=action_scale)
        self.variant = variant

    def forward(self, condition, action):
        return super().forward(features(condition,self.variant),action)


def apscore(y, score):
    order=np.argsort(-score,kind="stable")
    sorted_scores=score[order]
    y=y[order]
    boundaries=np.r_[np.flatnonzero(sorted_scores[1:]!=sorted_scores[:-1]),len(y)-1]
    tp=np.cumsum(y)[boundaries]
    rise=np.diff(np.r_[0,tp])
    return float(np.sum(rise*tp/(boundaries+1))/tp[-1])


def auc(y,score):
    n=int(y.sum()); m=len(y)-n
    return float((rankdata(score)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None


def clustered_auc(y,score,clusters,seed=35008):
    keys=np.unique(clusters)
    if len(keys)<2 or auc(y,score) is None:
        return None
    rng=np.random.default_rng(seed)
    by=[np.flatnonzero(clusters==key) for key in keys]
    values=[]
    for _ in range(300):
        ix=np.concatenate([by[i] for i in rng.integers(len(keys),size=len(keys))])
        result=auc(y[ix],score[ix])
        if result is not None:
            values.append(result)
    return np.quantile(values,[.025,.975]).tolist() if values else None


def metadata(rows):
    return {"height":np.asarray([r["H"] for r in rows]),
            "progress":np.asarray([(r.get("parent_outcome") or {}).get("last_clear_angle_deg",float("nan"))
                                   /abs(r["target_fold_angle_deg"]) for r in rows]),
            "topology":np.asarray([r["role_graph_id"] for r in rows])}


@torch.inference_mode()
def predictions(model,data,device):
    model.eval()
    result=defaultdict(list)
    for start in range(0,len(data["action"]),512):
        ix=np.arange(start,min(start+512,len(data["action"])))
        condition, _, actions, _=batch(data,ix,device)
        with torch.autocast("cuda",torch.bfloat16):
            prediction=model(condition,actions)
        for name,value in (("full",bench.prediction_scores(model,prediction)),("feasibility",prediction["logit"]),
                           ("ranking",prediction["rank"]),("progress",prediction["quantiles"][:,0,1])):
            result[name].extend(value.float().cpu().tolist())
    return {k:np.asarray(v) for k,v in result.items()}


def assess(data, meta, score, *, bootstrap=True):
    valid=data["fitness"]["qualified_known"].astype(bool)
    y=data["fitness"]["qualified"].astype(bool)
    outcome={}
    groups={"all":valid,"H320":valid & (meta["height"]==320),"H260":valid & (meta["height"]==260),
            "early":valid & (meta["progress"]<.4),"late":valid & (meta["progress"]>=.7)}
    for key,index in groups.items():
        yt, p = y[index],score[index]
        roc=auc(yt,p)
        siblings=[auc(y[selected],score[selected]) for g in data["siblings"]
                  if len(selected:=np.asarray(g)[index[np.asarray(g)]])>1]
        values=[i for i in siblings if i is not None]
        outcome[key]={"n":len(yt),"positives":int(yt.sum()),"roc_auc":roc,"pr_auc":apscore(yt,p) if yt.any() else None,
                      "within_group_auc":float(np.mean(values)) if values else None,"informative_parents":len(values),
                      "cluster_ci":clustered_auc(yt,p,meta["topology"][index]) if bootstrap and roc is not None else None}
    return outcome


def fit(variant, seed, data, pairs, tune, tune_pairs, meta, device, lane):
    from .train import average_parameters, save_checkpoint

    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    model=FeatureCritic(variant,repair_scale(data)).to(device)
    ema=deepcopy(model).eval()
    optim=torch.optim.AdamW(model.parameters(),lr=2.e-4,weight_decay=.03,fused=True)
    history=[]; best=-1.; updates=0; start=time.perf_counter()
    positives=np.flatnonzero(data["fitness"]["qualified"]>0.)
    size=BATCH-2*PAIR_BATCH-POSITIVE_BATCH
    for epoch in range(EPOCHS):
        model.train()
        ids=rng.permutation(len(data["action"]))
        total=math.ceil(len(ids)/size)
        loss_values=[]
        for index,offset in enumerate(range(0,len(ids),size)):
            selected=ids[offset:offset+size]
            pair=pairs[rng.integers(len(pairs),size=PAIR_BATCH)]
            positive=rng.choice(positives,size=POSITIVE_BATCH,replace=True)
            condition,y,actions,_=batch(data,np.r_[selected,positive,pair.ravel()],device)
            start_pair=len(selected)+len(positive)
            anchors=torch.arange(start_pair,start_pair+pair.size,device=device).reshape(-1,2)
            fraction=(epoch+index/total)/EPOCHS
            optim.param_groups[0]["lr"]=2.e-4*(.1+.9*(1.+math.cos(math.pi*fraction))/2.)
            with torch.autocast("cuda",torch.bfloat16):
                terms=critic_losses(model(condition,actions),y,(anchors[:,0],anchors[:,1]))
                loss=terms["qualification"]+terms["quantiles"]+ORDER_WEIGHT*terms["ordering"]
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optim.step()
            updates+=1
            average_parameters(ema,model,min(.99,(updates+1)/(updates+10)))
            loss_values.append(float(loss.detach()))
        prediction=predictions(ema,tune,device)
        tune_valid=tune["fitness"]["qualified_known"].astype(bool)
        tune_truth=tune["fitness"]["qualified"][tune_valid].astype(bool)
        temperature=calibration(prediction["feasibility"][tune_valid],tune_truth)
        ema.temperature.fill_(temperature)
        result=assess(tune,meta,prediction["feasibility"],bootstrap=False)["all"]
        result["temperature"]=temperature
        ordering=prediction["ranking"][tune_pairs[:,0]]-prediction["ranking"][tune_pairs[:,1]]
        result["d33_sibling_order_auc"]=float(np.mean((ordering>0.)+.5*(ordering==0.))) if len(ordering) else None
        score=.5*(result["roc_auc"]+result["d33_sibling_order_auc"]) if len(ordering) else result["roc_auc"]
        if score>best+.0005:
            best=score
            save_checkpoint(lane/"critic.pt",{"model":ema.state_dict(),"epoch":epoch+1,"temperature":temperature})
        history.append({"epoch":epoch+1,"train_loss":float(np.mean(loss_values)),"validation":result})
        print(variant,seed,epoch+1,score,"T=",round(temperature,4),flush=True)
    return {"train_s":time.perf_counter()-start,"curves":history,"updates":updates,
            "parameters":sum(p.numel() for p in model.parameters()),"stopping":"epoch_limit"}


def load_cohort(name):
    import hashlib
    import json

    from folding_mechanism.paths import DATA_DIR

    directory = DATA_DIR / "evidence" / "critic"
    entry = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))[name]
    path = directory / (name + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"critic cohort digest changed: {name}")
    with np.load(path, allow_pickle=False) as source:
        parts = {field: {k.split("__", 1)[1]: source[k] for k in source if k.startswith(field+"__")}
                 for field in ("condition", "fitness", "meta")}
        data = {key: source[key] for key in ("action", "weight")}
        pairs = source["pairs"]
        groups = defaultdict(list)
        moving = np.any(np.abs(data["action"]) > 1.e-7, axis=1)
        for index, group in enumerate(source["group"]):
            if moving[index]:
                groups[int(group)].append(index)
    siblings = [members for members in groups.values() if len(members) > 1]
    condition = parts["condition"]
    if condition["time_valid"][~moving].any() or condition["witness_valid"][~moving].any():
        raise ValueError("zero-action cohort contains motion or witness inputs")
    if any(np.any(condition["witness_valid"][members] != condition["witness_valid"][members[0]])
           for members in siblings):
        raise ValueError("siblings do not share parent witness validity")
    data.update(condition=condition, fitness=parts["fitness"], siblings=siblings)
    return data, pairs, parts["meta"]


def reproduce_diagnostics():
    from folding_mechanism.paths import DATA_DIR
    from folding_mechanism.reachability.helpers import load_critic, read_json

    if not torch.cuda.is_available():
        raise RuntimeError("the archived critic diagnostic uses CUDA bfloat16 inference")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    index = read_json(DATA_DIR / "evidence" / "critic" / "manifest.json")
    data = {name: load_cohort(name) for name in index if name != "train"}
    result = {}
    for variant in VARIANTS:
        result[variant] = {}
        for seed in bench.SEEDS:
            model = load_critic(variant, seed, device)
            values = {}
            for name, (cohort, _, meta) in data.items():
                scores = predictions(model, cohort, device)
                values[name] = assess(cohort, meta, scores["feasibility"])
                if name.startswith("ranking_"):
                    values[name]["heads"] = {
                        head: assess(cohort, meta, scores[head], bootstrap=False)["all"]
                        for head in ("ranking", "progress", "full")
                    }
            result[variant][str(seed)] = values
    return result
