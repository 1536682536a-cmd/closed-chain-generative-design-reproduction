"""Rebuild the inherited flow checkpoint using the historical training schedule."""
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
import torch

from folding_mechanism.paths import DATA_DIR
from folding_mechanism.physics.corpus import identity
from folding_mechanism.reachability.helpers import read_json, write_json
from .critic_models import batch, calibration, repair_scale
from .guide_flow import GuidedFlow
from .networks import Critic, critic_losses
from .train import average_parameters, guide_batch, guide_scales, save_checkpoint

BATCH = 128
DIRECT_BATCH = 32
PAIR_BATCH = 12
POSITIVE_BATCH = 4
EPOCHS = 8


def binary_auc(scores, truth):
    p = int(truth.sum())
    n = len(truth) - p
    if not p or not n:
        return None
    return float((rankdata(scores)[truth].sum() - p * (p + 1) / 2.) / (p * n))


@torch.no_grad()
def validate_critic(model, data, pairs, device):
    model.eval()
    logits, ranking = [], []
    for start in range(0, len(data["action"]), BATCH):
        ids = np.arange(start, min(start + BATCH, len(data["action"])))
        condition, _, actions, _ = batch(data, ids, device)
        predicted = model(condition, actions)
        logits.extend(predicted["logit"].cpu().tolist())
        ranking.extend(predicted["rank"].cpu().tolist())
    logits, ranking = np.asarray(logits), np.asarray(ranking)
    valid = data["fitness"]["qualified_known"]
    truth = data["fitness"]["qualified"][valid].astype(bool)
    temperature = calibration(logits[valid], truth)
    model.temperature.fill_(temperature)
    pair_difference = ranking[pairs[:, 0]] - ranking[pairs[:, 1]]
    return {"qualification_auc": binary_auc(logits[valid], truth),
            "sibling_order_auc": float((pair_difference > 0.).mean() + .5 * (pair_difference == 0.).mean()),
            "qualified_count": int(truth.sum()), "temperature": temperature,
            "calibrated_brier": float(np.mean((expit(logits[valid] / temperature) - truth)**2))}


def optimizer_update(model, shadow, optimizer, epoch, index, total, loss):
    fraction = (epoch + index / total) / EPOCHS
    optimizer.param_groups[0]["lr"] = 2.e-4 * (.1 + .9 * (1. + math.cos(math.pi * fraction)) / 2.)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    steps = epoch * total + index + 1
    average_parameters(shadow, model, min(.99, (steps + 1.) / (steps + 10.)))


def guide_epoch(model, shadow, optimizer, data, scale, rng, epoch, device):
    model.train()
    direct = np.flatnonzero(data["direct"])
    repairs = rng.permutation(np.flatnonzero(~data["direct"]))
    size = BATCH - DIRECT_BATCH
    total = math.ceil(len(repairs) / size)
    loss_total = 0.
    for index, start in enumerate(range(0, len(repairs), size)):
        ids = np.r_[repairs[start:start + size], rng.choice(direct, DIRECT_BATCH)]
        condition, endpoint = guide_batch(data, ids, scale, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.flow_loss(condition, endpoint, torch.randn_like(endpoint),
                                   torch.rand((len(ids), 1), device=device))
        optimizer_update(model, shadow, optimizer, epoch, index, total, loss)
        loss_total += float(loss.detach())
    return loss_total / total


@torch.no_grad()
def guide_validation(model, data, scale, device):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(330420)
    metrics = {}
    for direct in (True, False):
        ids = np.flatnonzero(data["direct"] == direct)
        totals = 0.
        for offset in range(0, len(ids), BATCH):
            picked = ids[offset:offset + BATCH]
            condition, endpoint = guide_batch(data, picked, scale, device)
            loss = model.flow_loss(condition, endpoint,
                                   torch.randn(endpoint.shape, generator=rng, device=device),
                                   torch.rand((len(picked), 1), generator=rng, device=device))
            totals += len(picked) * float(loss)
        metrics["direct" if direct else "repair"] = totals / len(ids)
    return metrics


def critic_epoch(model, shadow, optimizer, data, pairs, rng, epoch, device):
    model.train()
    sample = rng.permutation(len(data["action"]))
    positives = np.flatnonzero(data["fitness"]["qualified"] > 0.)
    size = BATCH - 2 * PAIR_BATCH - POSITIVE_BATCH
    total = math.ceil(len(sample) / size)
    loss_total = 0.
    for index, start in enumerate(range(0, len(sample), size)):
        examples = sample[start:start + size]
        picked = pairs[rng.integers(len(pairs), size=PAIR_BATCH)]
        ids = np.r_[examples, rng.choice(positives, POSITIVE_BATCH), picked.ravel()]
        condition, labels, actions, _ = batch(data, ids, device)
        link = torch.arange(len(examples) + POSITIVE_BATCH, len(ids), device=device).reshape(-1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms = critic_losses(model(condition, actions), labels, (link[:, 0], link[:, 1]))
            loss = terms["qualification"] + terms["quantiles"] + .8 * terms["ordering"]
        optimizer_update(model, shadow, optimizer, epoch, index, total, loss)
        loss_total += float(loss.detach())
    return loss_total / total


def fit(seed, motion, guides, ranks, binding, device, lane):
    branch = "motion" if motion else "static"
    manifest = lane / "summary.json"
    signature = identity([binding, seed, motion, EPOCHS])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    guide_train, guide_valid = guides
    (rank_train, pairs), (rank_valid, val_pairs) = ranks
    scales = torch.as_tensor(guide_scales(guide_train), device=device)
    flow, rank = GuidedFlow(motion).to(device), Critic(motion, action_scale=repair_scale(rank_train)).to(device)
    shadow_f, shadow_c = deepcopy(flow), deepcopy(rank)
    opt_f = torch.optim.AdamW(flow.parameters(), lr=2.e-4, weight_decay=.03, fused=True)
    opt_c = torch.optim.AdamW(rank.parameters(), lr=2.e-4, weight_decay=.03, fused=True)
    history, best_flow, best_rank = [], math.inf, -math.inf
    for epoch in range(EPOCHS):
        flow_loss = guide_epoch(flow, shadow_f, opt_f, guide_train, scales, rng, epoch, device)
        flow_val = guide_validation(shadow_f, guide_valid, scales, device)
        if sum(flow_val.values()) < best_flow:
            best_flow = sum(flow_val.values())
            save_checkpoint(lane / "guide.pt", {"run": signature, "model": shadow_f.state_dict(),
                                                "scales": scales.cpu(), "epoch": epoch + 1})
        rank_loss = critic_epoch(rank, shadow_c, opt_c, rank_train, pairs, rng, epoch, device)
        rank_val = validate_critic(shadow_c, rank_valid, val_pairs, device)
        score = rank_val["qualification_auc"] + rank_val["sibling_order_auc"]
        if score > best_rank:
            best_rank = score
            save_checkpoint(lane / "critic.pt", {"run": signature, "model": shadow_c.state_dict(),
                                                 "epoch": epoch + 1})
        row = {"epoch": epoch + 1, "flow_loss": flow_loss, "flow_validation": flow_val,
               "rank_loss": rank_loss, "rank_validation": rank_val}
        history.append(row)
        write_json(lane / "curves.json", history)
        print(seed, branch, row, flush=True)
    write_json(manifest, {"run": signature, "complete": True, "seed": seed, "motion": motion,
                           "guide_direct": int(guide_train["direct"].sum()),
                           "guide_repair": int((~guide_train["direct"]).sum()),
                           "calibration_direct": int(guide_valid["direct"].sum()),
                           "calibration_repair": int((~guide_valid["direct"]).sum()),
                           "critic_train": len(rank_train["action"]), "critic_val": len(rank_valid["action"]),
                           "critic_pairs": len(pairs), "critic_calibration_pairs": len(val_pairs),
                           "cad_calls": 0})

def training_inputs():
    root = DATA_DIR / "evidence" / "archived_flow"
    receipt = read_json(root / "manifest.json")

    def load(prefix):
        pieces = []
        for name, digest in sorted(receipt.items()):
            if not name.startswith(prefix):
                continue
            path = root / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"training input hash mismatch: {name}")
            with np.load(path, allow_pickle=False) as arrays:
                pieces.append(dict(arrays))
        if not pieces:
            raise ValueError(f"missing arrays for {prefix}")
        joined = {k: np.concatenate([piece[k] for piece in pieces]) for k in pieces[0]}
        result = {}
        for key, value in joined.items():
            field, split, component = key.partition("__")
            if split:
                result.setdefault(field, {})[component] = value
            else:
                result[field] = value
        return result

    guides = [load("guide_"+name+"_") for name in ("train", "tune")]
    ranks = [(load("rank_"+name+"_"), load("pairs_"+name+".")["pairs"]) for name in ("train", "tune")]
    return guides, ranks, receipt
