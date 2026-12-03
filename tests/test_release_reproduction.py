"""Regression checks against the frozen experimental records."""
from collections import Counter
import hashlib

import pytest
import torch

from folding_mechanism.evaluation.evidence import blind_rows, main_rows, online_rows, records
from folding_mechanism.evaluation.manuscript import extract_design_kinematics
from folding_mechanism.evaluation.paper import WINDOWS, paired_blind, window_counts
from folding_mechanism.paths import CHECKPOINTS_DIR
from folding_mechanism.reachability.example import replay_example
from folding_mechanism.reachability.helpers import read_json
from folding_mechanism.reachability.models import Predictor, data_a, fill_pool_features, metrics, real_records


def test_checkpoint_inventory_and_seeds():
    checks = read_json(CHECKPOINTS_DIR / "manifest.json")
    assert len(checks) == 44
    for name, entry in checks.items():
        path = CHECKPOINTS_DIR.parent / name
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
    for variant in ("cvae_full", "cfm_full", "ddim_full", "reg_full", "critic_full", "critic_static"):
        assert len({checks[f"checkpoints/seed{seed}/{variant}.pt"]["sha256"]
                    for seed in (42, 1024, 2025)}) == 3


def test_raw_rows_reproduce_windows_and_pairing():
    assert Counter(row.get("track", 0) for row in online_rows()) == {0: 120, 1: 24, 2: 36}
    assert len(main_rows()) == 11
    tracks = blind_rows()
    expected = {(1, "reachability_local"): (39, 33, 10), (1, "reachability_flow"): (45, 39, 12),
                (2, "reachability_local"): (34, 29, 11), (2, "reachability_flow"): (36, 31, 11)}
    for (track, method), value in expected.items():
        result = window_counts(tracks[track][method], (WINDOWS["w1"],))
        assert (result["q"], result["sumu"], result["unionu"]) == value
    loops = paired_blind(tracks)
    assert loops["reachability_local"]["n"] == loops["reachability_flow"]["n"] == 21
    assert loops["reachability_local"]["difference"] == 9
    assert loops["reachability_flow"]["difference"] == 23


def test_frozen_prediction_probabilities_from_real_candidate_pools():
    shards = [r["data"] for r in records("predictor_labels") if r["data"]["split"] == "validation"]
    pools, _ = real_records(shards)
    x, y = data_a(pools)
    weights = read_json(CHECKPOINTS_DIR / "reachability_weights.json")
    stage2 = next(r["data"] for r in records("offline_receipts") if r["record"] == "stage2_validation")
    for seed, models in weights.items():
        pre = Predictor(models["pre"])
        result = metrics(y, pre(x))
        assert result["roc_auc"] == pytest.approx(stage2["results"][seed]["classification_a"]["roc_auc"])
        fill_pool_features(pools, pre)
        assert all(len(option["b"][-4:]) == 4 for pool in pools for option in pool["options"])


def test_qualified_example_kinematics_and_allocation():
    torch.set_num_threads(1)
    result = replay_example(regenerate=torch.cuda.is_available())
    assert result["child"]["qualifies"]
    assert result["decision"] == [5, "full"]
    assert result["closure_mm"] <= 1e-12


@pytest.mark.parametrize(("task", "candidate"), [([150, 320], "5631334d"), ([150, 260], "0d0281a8")])
def test_archived_mechanisms_reconstruct_to_matching_dense_results(task, candidate):
    rows = blind_rows()[1]["reachability_flow"]
    row = next(run for run in rows if run["seed"] == 42 and run["task"] == task)
    result = extract_design_kinematics(row, candidate, "archived case")
    assert not result["mechanics"]["reducible"]
    assert len(result["frames"]) == 3
    assert result["frames"][-1]["actual_angle_deg"] == pytest.approx(150., abs=1e-6)
