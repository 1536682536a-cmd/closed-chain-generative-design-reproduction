"""Replay the recorded seed-42, 140-degree qualified mechanism."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from folding_mechanism.evaluation import online_engine as frozen
from folding_mechanism.generative import guided_proposals
from folding_mechanism.generative.guided_closure import cold_condition, guidance_base
from folding_mechanism.paths import CHECKPOINTS_DIR, DATA_DIR
from folding_mechanism.physics import corpus as physics
from .helpers import decode_cvae, default_policy, read_json, write_json
from .replay import Policy
from .runtime import features_b, refine_measure


def replay_example(*, regenerate):
    golden = read_json(DATA_DIR / "qualified_example.json")
    parent = golden["parent"]
    device = torch.device("cuda" if regenerate else "cpu")
    if regenerate and not torch.cuda.is_available():
        raise RuntimeError("the archived generator uses the CUDA random stream")
    task = physics.task_at(*golden["case"])
    role = physics.role_atlas()[parent["role"]]
    condition = cold_condition(task, role)
    ledger = frozen.Budget()
    recorded_delta = np.asarray(parent["generated_delta"], dtype=np.float32)
    if regenerate:
        guide, scale = decode_cvae(parent["seed"], device)
        with torch.inference_mode():
            _, sampled = guided_proposals.sample_guidance(
                ledger, condition, True, (guide, None, scale), parent["seed"],
                parent["address"], device, default_policy()["prior_scale"], 1,
            )
        np.testing.assert_allclose(sampled[0], recorded_delta, rtol=2e-5, atol=2e-6)
        delta = sampled[0]
    else:
        delta = recorded_delta
    candidate = frozen.guides.admissible(
        ledger, task, condition, guidance_base(condition, True) + delta, True,
    )
    assert candidate is not None and candidate["closure_residual_mm"] <= 1e-12
    assert candidate["id"] == parent["record_id"]
    config = read_json(CHECKPOINTS_DIR / "frozen_policy.json")
    weights = read_json(CHECKPOINTS_DIR / "reachability_weights.json")[str(config["weights_seed"])]
    method = golden["arm"]
    predictor = Policy(config["arms"][method], weights)
    rng = np.random.default_rng()
    rng.bit_generator.state = golden["decision_rng_state"]
    with ledger.instrument():
        coarse, qualified = frozen.tiered.evaluate_candidate(ledger, candidate, role)
        assert not qualified and coarse["verification_stage"] == "coarse"
        assert coarse["label"]["status"] == golden["parent_outcome"]["status"]
        np.testing.assert_allclose(coarse["label"]["last_clear_angle_deg"],
                                   golden["parent_outcome"]["clear_angle_deg"], atol=1e-8)
        features = features_b(candidate, coarse, "local")
        probability = float(predictor.post(features))
        np.testing.assert_allclose(probability, golden["probability"], rtol=1e-8)
        decision = predictor.budget(features, "local", method, rng)
        assert decision == (golden["level"], golden["decision"])
        outcome = refine_measure(ledger, candidate, role, golden["refine_seed"],
                                 golden["source_candidate"], decision[0])
    expected = golden["child"]
    assert outcome["qualified_ids"] == [expected["candidate_id"]]
    child = ledger.observations[-1]
    for name in ("status", "verification_stage", "qualifies", "reducible"):
        assert child[name] == expected[name]
    for name in ("clear_angle_deg", "F_max_N", "kappa_max", "T_max_Nm", "D_lug_max_mm"):
        np.testing.assert_allclose(child[name], expected[name], rtol=1e-7, atol=1e-8)
    assert ledger.dense_candidates == ledger.coarse_passes == 1
    assert ledger.refinement_sims > 0 and ledger.audit_seconds > 0.
    assert physics.CAD_STARTS_ALLOWED is False
    return {"task": golden["case"], "generation": "cuda" if regenerate else "recorded vector",
            "closure_mm": candidate["closure_residual_mm"], "initial_clear_deg": golden["parent_outcome"]["clear_angle_deg"],
            "probability": probability, "decision": list(decision),
            "audit_s": ledger.audit_seconds, "child": {name: child[name] for name in expected},
            "cad_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded-vector", action="store_true", help="start from the sealed generated vector")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay_example(regenerate=not args.recorded_vector)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
