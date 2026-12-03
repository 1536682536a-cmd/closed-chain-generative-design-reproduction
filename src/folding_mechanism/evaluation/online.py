"""Run the frozen cold-search protocols using the bundled checkpoints."""
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from folding_mechanism.paths import CHECKPOINTS_DIR, default_work_dir
from folding_mechanism.physics import corpus as physics
from folding_mechanism.reachability.helpers import (
    default_policy, load_critic, load_generator, load_manifest, read_json, write_json,
)
from . import audit_cache, benchmark as bench, manifold_cma, online_engine
from .evidence import records

PRIMARY = ("physics", "cfm", "ddim", "cvae", "reg", "cma")
ABLATIONS = ("random", "always_local", "always_flow", "decoupled", "neural_init_physics")
ADAPTIVE = ("reachability_local", "reachability_flow")
METHODS = PRIMARY + ABLATIONS + ADAPTIVE


def configure_worker():
    torch.set_num_threads(1)


def audit_seed_rows():
    return (item["run"] for item in records("audit_seed"))


def snapshots(result):
    for axis, field, limits in (("coarse_snapshots", "coarse_sims", (100, 250, 500)),
                                ("dense_snapshots", "dense_sims", (1, 5, 10, 25, 50)),
                                ("wall_snapshots", "search_seconds", (15, 30, 60, 180, 300))):
        result[axis] = online_engine.tiered.snapshots(result, field, limits)


def neural_trial(arm, seed, case, task, roles, family):
    device = bench.gpu_device()
    if device.type != "cuda":
        raise RuntimeError("Frozen online neural benchmarks require a CUDA device")
    variant = "static" if arm == "decoupled" else "full"
    generator, scales = load_generator(family, variant, seed, device)
    critic = load_critic("full", seed, device)
    static = load_critic("static", seed, device)
    policy = default_policy()
    if arm in ("always_local", "always_flow", "neural_init_physics"):
        policy["max_flow_repair_ratio"] = float(arm == "always_flow")
    if arm == "neural_init_physics":
        audit_cache.DATABASE = default_work_dir() / "neural_initialization.sqlite3"
        audit_cache.initialize()
    else:
        audit_cache.DATABASE = default_work_dir() / "reduction_cache.sqlite3"
    ledger = None

    def budget(*args, **kwargs):
        nonlocal ledger
        ledger = audit_cache.CachedBudget(*args, **kwargs)
        return ledger

    rng = np.random.default_rng([seed, *case, 35025])
    with ExitStack() as stack:
        stack.enter_context(patch.object(online_engine, "Budget", budget))
        if arm in ("random", "neural_init_physics"):
            stack.enter_context(patch.object(bench, "initial_scores",
                lambda ledger, proposals, *_: torch.as_tensor(rng.random(len(proposals)))))
            stack.enter_context(patch.object(bench, "score_repairs",
                lambda ledger, critic, condition, actions: torch.as_tensor(rng.random(len(actions)))))
            stack.enter_context(patch.object(bench, "failure_priorities",
                lambda ledger, critic, rows, device: rng.random(len(rows)).tolist()))
        result = online_engine.trial(task, roles, seed, "cold-start-protocol", {},
                                     (generator, critic, scales), device, policy, static)
    result["projection_stats"] = dict(ledger.projection_stats)
    return result


def run(arm, seed, case, *, fresh_track=False):
    case = tuple(case)
    config = read_json(CHECKPOINTS_DIR / "online_config.json")
    atlas = physics.role_atlas()
    role_ids = sorted(load_manifest()["division"]["test_topologies"])
    roles = [atlas[role] for role in role_ids]
    task = physics.task_at(*case)
    family = config["backbone"]["selected"] if arm in ABLATIONS else arm
    if fresh_track or arm in ADAPTIVE:
        from folding_mechanism.reachability.replay import Policy
        from folding_mechanism.reachability.runtime import search

        if arm not in (*ADAPTIVE, "always_flow", "neural_init_physics"):
            raise ValueError("method is outside the blind-track protocol")
        frozen = read_json(CHECKPOINTS_DIR / "frozen_policy.json")
        weights = read_json(CHECKPOINTS_DIR/"reachability_weights.json")[str(frozen["weights_seed"])]
        decisions = Policy(frozen["arms"][arm], weights) if arm in ADAPTIVE else None
        result = search(case, role_ids, seed, arm, decisions=decisions)
    elif arm == "cma":
        result = manifold_cma.trial(task, roles, seed)
    elif arm == "physics":
        result = online_engine.trial(task, roles, seed, "baseline_phys", {}, None,
                                     bench.gpu_device(), default_policy(), None)
    else:
        result = neural_trial(arm, seed, case, task, roles, family)
    if physics.CAD_STARTS_ALLOWED is not False:
        raise RuntimeError("external geometry execution is enabled")
    if result["coarse_sims"] < 500 or result["search_seconds"] < 300:
        raise RuntimeError("result fails to cover both observation windows")
    if (result["maximum_guided_closure_residual_mm"] or 0.) > 1.e-12:
        raise RuntimeError("admitted candidate violates closure tolerance")
    result.update(arm=arm, seed=seed, task=list(case), cad_calls=0, backbone=family)
    return result


def execute(job):
    output, arm, seed, case, fresh_track = job
    path = output / f"{arm}-{seed}-{case[0]}-{case[1]}.json"
    if path.exists():
        raise FileExistsError(f"choose a fresh output folder: {path.name}")
    write_json(path, run(arm, seed, case, fresh_track=fresh_track))
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=bench.SEEDS, default=42)
    parser.add_argument("--task", type=int, nargs=2, metavar=("ANGLE", "HEIGHT"))
    parser.add_argument("--suite", choices=("main", "original-blind", "locked-blind"))
    parser.add_argument("--locked-track", action="store_true", help="use the blind protocol for one task")
    parser.add_argument("--workers", type=int, choices=range(1,19), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--list", action="store_true", help="enumerate jobs without running the benchmark")
    args = parser.parse_args()
    tasks = load_manifest()["division"]["test_tasks"]
    if args.suite:
        if args.arm or args.task or args.locked_track:
            parser.error("choose either a suite or a single task")
        from folding_mechanism.reachability.runner import scheduled

        if args.suite == "main":
            keys = [(arm, seed, case) for arm in (*PRIMARY, *ABLATIONS)
                    for seed in bench.SEEDS for case in tasks]
        else:
            keys = [(arm, seed, [a, h]) for _, arm, seed, a, h in
                    scheduled(1 if args.suite == "original-blind" else 2)]
    else:
        if not args.arm or not args.task:
            parser.error("supply --arm and --task, or --suite")
        keys = [(args.arm, args.seed, args.task)]
    locked = args.suite == "locked-blind" or args.locked_track
    jobs = [(args.output, *key, locked) for key in keys]
    if args.list:
        for _, arm, seed, case, _ in jobs:
            print(arm, seed, *case)
    else:
        if any(arm not in ("physics", "neural_init_physics", *ADAPTIVE)
               and not locked for arm, _, _ in keys):
            audit_cache.initialize(audit_seed_rows())
        if args.workers == 1:
            configure_worker()
            for job in jobs:
                print(execute(job), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_worker) as pool:
                for saved in pool.map(execute, jobs):
                    print(saved, flush=True)


if __name__ == "__main__":
    main()
