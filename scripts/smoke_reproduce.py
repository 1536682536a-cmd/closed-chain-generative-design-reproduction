"""Minimal end-to-end runnable verification inside an isolated temporary workspace.

Demonstrates:
  1. Loading the 134-topology atlas, benchmark task spec, CVAE generative prior,
     Full & Static Critics, and calibrated Reachability predictors (seed 42).
  2. Sampling cross-topology candidates (4-link four-bar, 6-link seven-joint six-bar,
     8-link ten-joint eight-bar) and projecting via FP64 Barrier-SVD (<= 1e-12 mm).
  3. Running tiered coarse verification, Critic ranking, Reachability outcome
     prediction, and adaptive budget allocation gating with 0 external CAD calls.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main():
    parser = argparse.ArgumentParser(description="Standalone minimal smoke verification")
    parser.add_argument("--angle", type=int, default=120)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="folding_mech_smoke_") as tmpdir:
        os.environ["FOLDING_MECH_WORK_DIR"] = tmpdir
        from folding_mechanism.paths import CHECKPOINTS_DIR, DATA_DIR
        from folding_mechanism.physics import corpus as physics
        from folding_mechanism.generative.guided_closure import cold_condition, guidance_base, solve_guide
        from folding_mechanism.generative.guided_proposals import sample_guidance
        from folding_mechanism.evaluation import benchmark as bench
        from folding_mechanism.evaluation import online_engine as frozen
        from folding_mechanism.reachability.helpers import decode_cvae, default_policy, load_critic, load_manifest, read_json
        from folding_mechanism.reachability.replay import Policy
        from folding_mechanism.reachability.runtime import features_b

        assert physics.CAD_STARTS_ALLOWED is False, "CAD calls must remain disabled"

        device = torch.device("cpu")
        atlas = physics.role_atlas()
        manifest = load_manifest()
        test_roles = sorted(manifest["division"]["test_topologies"])
        task = physics.task_at(args.angle, args.height)

        guide, scales = decode_cvae(args.seed, device)
        critic_full = load_critic("full", args.seed, device)
        critic_static = load_critic("static", args.seed, device)
        frozen_policy = read_json(CHECKPOINTS_DIR / "frozen_policy.json")
        rweights = read_json(CHECKPOINTS_DIR / "reachability_weights.json")[str(frozen_policy["weights_seed"])]
        alloc_policy = Policy(frozen_policy["arms"]["reachability_local"], rweights)
        params = default_policy()

        ledger = frozen.Budget(500, 300.0)
        closed_records = []
        max_residual = 0.0

        # Sample across up to 8 test topologies covering 4-link, 6-link (7R), and 8-link (10R)
        with torch.inference_mode():
            for draw_idx, role_id in enumerate(test_roles[:8]):
                role = atlas[role_id]
                row = cold_condition(task, role)
                _, proposals = sample_guidance(
                    ledger, row, True, (guide, critic_full, scales), args.seed, draw_idx + 1, device, params["prior_scale"], 1
                )
                rec = solve_guide(task, row, guidance_base(row, True) + proposals[0], direct=True)
                if rec is not None:
                    res = float(rec["closure_residual_mm"])
                    assert res <= 1.0e-12, f"Closure residual exceeded 1e-12 mm: {res}"
                    max_residual = max(max_residual, res)
                    closed_records.append((rec, role))

            # Score closed initial proposals with Static Critic vs Full Critic
            if closed_records:
                batch = [(rec, role, None) for rec, role in closed_records]
                static_scores = bench.initial_scores(ledger, batch, task, critic_static, device).tolist()
                full_scores = bench.initial_scores(ledger, batch, task, critic_full, device).tolist()
                best_rec, best_role = closed_records[int(np.argmax(static_scores))]
                with ledger.instrument():
                    checked, hit = frozen.tiered.evaluate_candidate(ledger, best_rec, best_role)
                feat_vec = features_b(best_rec, checked, "local")
                prob = float(alloc_policy.post(feat_vec))
                budget_steps, decision_flag = alloc_policy.budget(
                    feat_vec, "local", "reachability_local", np.random.default_rng(args.seed)
                )
            else:
                static_scores, full_scores = [], []
                checked, hit, prob, budget_steps, decision_flag = None, False, 0.0, 0, "none"

        summary = {
            "cad_calls": 0,
            "task": [args.angle, args.height],
            "atlas_topologies": len(atlas),
            "test_topologies": len(test_roles),
            "sampled_topologies": min(8, len(test_roles)),
            "barrier_svd_closed": len(closed_records),
            "max_closure_residual_mm": max_residual,
            "top1_clear_angle_deg": float(checked["label"]["last_clear_angle_deg"]) if checked else 0.0,
            "top1_qualified": bool(hit),
            "reachability_prob": round(prob, 4),
            "allocated_refine_evals": int(budget_steps),
            "allocation_decision": decision_flag,
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
