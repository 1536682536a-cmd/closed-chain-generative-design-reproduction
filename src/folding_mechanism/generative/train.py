"""Training entrypoints around the archived optimizer and data splits."""
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from folding_mechanism.evaluation.evidence import records
from folding_mechanism.paths import CHECKPOINTS_DIR, DATA_DIR
from folding_mechanism.reachability.helpers import read_json, write_json
from .generators import ConditionalGuide
from .guided_closure import GUIDE_SIZE

BATCH = 128

def save_checkpoint(path, state):
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    pending.replace(path)


def average_parameters(shadow, current, decay):
    with torch.no_grad():
        torch._foreach_lerp_(list(shadow.parameters()), list(current.parameters()), 1. - decay)


def guide_scales(train):
    scales = []
    for direct in (True, False):
        chosen = train["direct"] == direct
        values = train["endpoints"][chosen]
        valid = train["condition"]["guide_valid"][chosen]
        if not len(values):
            raise ValueError("the flow requires both generation and repair examples")
        scales.append(np.maximum(np.sqrt((values**2).sum(axis=0) / valid.sum(axis=0).clip(1)), .015))
    return np.asarray(scales, dtype=np.float32)


def guide_batch(dataset, ids, scale, device):
    condition = {key: torch.as_tensor(value[ids], device=device) for key, value in dataset["condition"].items()}
    kind = torch.as_tensor(~dataset["direct"][ids], device=device).long()
    values = torch.as_tensor(dataset["endpoints"][ids], device=device) / scale[kind]
    return condition, values


@torch.no_grad()
def validate(model, dataset, scale, device):
    model.eval()
    rng = np.random.default_rng(350021)
    cuda_rng = torch.Generator(device=device).manual_seed(350022)
    result = {}
    for direct in (True, False):
        eligible = np.flatnonzero(dataset["direct"] == direct)
        ids = rng.choice(eligible, size=min(96, len(eligible)), replace=False)
        costs = []
        for offset in range(0, len(ids), 32):
            condition, target = guide_batch(dataset, ids[offset:offset + 32], scale, device)
            valid = condition["guide_valid"]
            vectors = .45 * torch.randn((2, len(target), GUIDE_SIZE), generator=cuda_rng, device=device)
            a, b = [model.sample(condition, z) for z in vectors]

            def distance(x, y):
                return (((x - y).square() * valid).sum(-1) / valid.sum(-1)).sqrt()

            costs.extend((.5 * (distance(a,target) + distance(b,target) - distance(a,b))).tolist())
        result["direct" if direct else "repair"] = float(np.mean(costs))
    return result


def training_epoch(model, ema, optimizer, dataset, scale, device, rng, epoch, updates):
    model.train()
    direct = np.flatnonzero(dataset["direct"])
    repair = rng.permutation(np.flatnonzero(~dataset["direct"]))
    train_losses = []
    for off in range(0, len(repair), BATCH - 32):
        ids = np.r_[repair[off:off + BATCH - 32], rng.choice(direct, 32)]
        condition, endpoint = guide_batch(dataset, ids, scale, device)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model.objective(condition, endpoint, torch.randn_like(endpoint),
                                   torch.rand((len(ids), 1), device=device), anneal=min(1., (epoch + 1) / 6.))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        average_parameters(ema, model, min(.99, (updates + 1.) / (updates + 10.)))
        train_losses.append(float(loss.detach()))
    return float(np.mean(train_losses)), updates


def train_one(family, variant, seed, hyper, datasets, scale, device, *, maximum, checkpoint=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    rng = np.random.default_rng(seed)
    kwargs = {k: v for k, v in hyper.items() if k != "lr"}
    model = ConditionalGuide(family, variant=variant, **kwargs).to(device)
    ema = deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=hyper["lr"], weight_decay=.03, fused=True)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=.5, threshold=.003)
    best, best_model, progress_best = math.inf, None, math.inf
    stale = updates = 0
    history = []
    start = time.perf_counter()
    for epoch in range(maximum):
        loss, updates = training_epoch(model, ema, optimizer, datasets["train"], scale, device, rng, epoch, updates)
        measures = validate(ema, datasets["tune"], scale, device)
        score = .5 * sum(measures.values())
        schedule.step(score)
        if score < best:
            best, best_model = score, deepcopy(ema).eval()
            if checkpoint is not None:
                save_checkpoint(checkpoint, {"model": best_model.state_dict(), "epoch": epoch + 1,
                     "family": family, "variant": variant, "config": kwargs, "scales": scale.cpu()})
        if score < progress_best * .99:
            stale, progress_best = 0, score
        else:
            stale += 1
        history.append({"epoch": epoch + 1, "loss": loss, "validation": measures, "mean_energy_score": score,
                        "lr": optimizer.param_groups[0]["lr"]})
        print(family, variant, seed, history[-1], flush=True)
        if epoch >= 7 and stale >= 4:
            break
    result = {"family": family, "variant": variant, "seed": seed, "hyperparameters": hyper,
              "train_s": time.perf_counter() - start, "updates": updates, "validation": best,
              "parameters": sum(p.numel() for p in model.parameters()),
              "stopping": "validation_plateau" if stale >= 4 and len(history)>=8 else "epoch_limit", "curves": history}
    if checkpoint is not None and family == "reg":
        values = []
        for sigma in (.0, .15, .30, .45, .70, 1.0):
            best_model.sigma = sigma
            values.append({"sigma": sigma, **validate(best_model, datasets["tune"], scale, device)})
        picked = min(values, key=lambda x: x["direct"] + x["repair"])
        result["exploration_calibration"] = values
        result["exploration_sigma"] = picked["sigma"]
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights["config"]["sigma"] = picked["sigma"]
        save_checkpoint(checkpoint, weights)
    return result

def extend(lane, datasets, device):
    path=lane/"summary.json"
    original=read_json(path)
    checkpoint=lane/"guide.pt"
    config=torch.load(checkpoint,weights_only=True,map_location=device)
    model=ConditionalGuide(config["family"],variant=config["variant"],**config["config"]).to(device)
    model.load_state_dict(config["model"])
    ema=deepcopy(model).eval()
    scale=config["scales"]
    rng=np.random.default_rng(original["seed"]+35061)
    torch.manual_seed(original["seed"]+35061)
    optimizer=torch.optim.AdamW(model.parameters(),lr=original["hyperparameters"]["lr"]*.25,
                                fused=True,weight_decay=.03)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=2,factor=.5,threshold=.003)
    best_score=progress_best=.5*sum(validate(ema,datasets["tune"],scale,device).values())
    best_model=deepcopy(ema).eval()
    stale=updates=0; additional=[]
    start=time.perf_counter()
    for i in range(28):
        epoch=len(original["curves"])+i
        loss,updates=training_epoch(model,ema,optimizer,datasets["train"],scale,device,rng,epoch,updates)
        scores=validate(ema,datasets["tune"],scale,device)
        value=.5*sum(scores.values())
        scheduler.step(value)
        if value<best_score:
            best_model=deepcopy(ema).eval()
            config["model"],config["epoch"]=best_model.state_dict(),epoch+1
            best_score=value
        if value < progress_best*.99:
            stale,progress_best=0,value
        else:
            stale+=1
        row={"epoch":epoch+1,"loss":loss,"validation":scores,"mean_energy_score":value,
             "lr":optimizer.param_groups[0]["lr"],"stage":"lower_lr_continuation"}
        additional.append(row)
        print(lane.name,row,flush=True)
        if i>=5 and stale>=4:
            break
    if config["family"]=="reg":
        choices=[]
        for sigma in (.0,.15,.30,.45,.70,1.):
            best_model.sigma=sigma
            choices.append({"sigma":sigma,**validate(best_model,datasets["tune"],scale,device)})
        picked=min(choices,key=lambda r:r["direct"]+r["repair"])
        config["config"]["sigma"]=picked["sigma"]
        original.update(exploration_sigma=picked["sigma"],exploration_calibration=choices)
    save_checkpoint(checkpoint,config)
    write_json(path,{**original,"stopping":"validation_plateau" if stale>=4 else "continued_epoch_limit",
                "curves":original["curves"]+additional,"train_s":original["train_s"]+time.perf_counter()-start,
                "updates":original["updates"]+updates,"validation":best_score,"continued_from_best":True})


def generator_dataset():
    evidence = DATA_DIR / "evidence"
    receipt = read_json(evidence / "generator_training.json")
    sets = {}
    for split in ("train", "tune"):
        shards = []
        for name, digest in sorted(receipt["sha256"].items()):
            if not name.startswith(f"generator_{split}_"):
                continue
            path = evidence / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"training input hash mismatch: {name}")
            with np.load(path, allow_pickle=False) as source:
                shards.append(dict(source))
        if not shards:
            raise ValueError(f"missing generator data for {split}")
        merged = {k: np.concatenate([shard[k] for shard in shards]) for k in shards[0]}
        sets[split] = {
            "direct": merged["direct"], "endpoints": merged["endpoints"],
            "condition": {k.removeprefix("condition__"): value
                          for k, value in merged.items() if k.startswith("condition__")},
        }
    return sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        choices=("reachability", "critic", "ddim", "cvae", "reg", "cfm", "archived-cfm"))
    parser.add_argument("--variant", choices=("full", "static", "prefix", "witness"), default="full")
    parser.add_argument("--seed", type=int, choices=(42, 1024, 2025), default=42)
    parser.add_argument("--output", type=Path, required=True, help="fresh scratch output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a fresh directory")
    if args.output.resolve().is_relative_to(CHECKPOINTS_DIR):
        parser.error("training output must stay outside the sealed checkpoint directory")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.model == "reachability":
        from folding_mechanism.reachability.models import stage2

        rows = [row["data"] for row in records("predictor_labels")]
        args.output.mkdir(parents=True)
        stage2(rows, args.output)
        return
    if not torch.cuda.is_available():
        parser.error("the generator and critic training protocols require CUDA")
    if args.model == "archived-cfm":
        from .archived_flow_train import fit, training_inputs

        if args.variant not in ("full", "static"):
            parser.error("the inherited checkpoint has only full and static variants")
        guides, ranks, binding = training_inputs()
        args.output.mkdir(parents=True)
        fit(args.seed, args.variant == "full", guides, ranks, binding, torch.device("cuda"), args.output)
        return
    if args.model == "critic":
        from .critic_models import fit, load_cohort

        train, pairs, _ = load_cohort("train")
        tune, tune_pairs, meta = load_cohort("known_nonzero")
        args.output.mkdir(parents=True)
        result = fit(args.variant, args.seed, train, pairs, tune, tune_pairs, meta, torch.device("cuda"), args.output)
        write_json(args.output / "summary.json", result)
        return
    if args.variant != "full" and not (args.model == "cfm" or (args.model, args.variant) == ("cvae", "static")):
        parser.error("the selected family and variant do not have a frozen training protocol")
    device = torch.device("cuda")
    datasets = generator_dataset()
    scale = torch.as_tensor(guide_scales(datasets["train"]), device=device)
    receipt = read_json(CHECKPOINTS_DIR / f"{args.model}_training.json")
    args.output.mkdir(parents=True)
    result = train_one(args.model, args.variant, args.seed, receipt["chosen"], datasets, scale, device,
                       maximum=36, checkpoint=args.output / "guide.pt")
    write_json(args.output / "summary.json", result)
    if result["stopping"] != "validation_plateau":
        extend(args.output, datasets, device)


if __name__ == "__main__":
    main()
