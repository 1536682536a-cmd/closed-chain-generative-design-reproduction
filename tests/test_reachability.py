"""Unit tests for reachability feature invariance, calibration, policy allocation, and closure precision."""

import numpy as np

from folding_mechanism.physics import corpus as physics
from folding_mechanism.reachability import runtime as rt
from folding_mechanism.reachability.models import data_b, gate_metrics, retention_cut, set_pool_features, topology_folds
from folding_mechanism.reachability.replay import Policy, replay, thresholds
from folding_mechanism.reachability.collector import training_supplement_count
from folding_mechanism.reachability.runner import scheduled


def candidate(key):
    return {
        "id": key,
        "task": {"target_fold_angle_deg": 140, "aircraft": {"H": 320}},
        "body_count": 4,
        "delta_deg": 45.0,
        "candidate_source": "guided_flow_repair",
        "installation_slack_mm": 2.0,
        "spec": {
            "cut": {"x0_mm": 5.0, "s": 0.1},
            "joint_positions_mm": [[0.0, 0.0], [5.0, 0.0], [2.0, 4.0], [1.0, 3.0]],
        },
    }


def test_point_a_is_invariant_to_unseen_candidate_outcome():
    parent, child = candidate("parent"), candidate("proposal")
    before = {"label": {"last_clear_angle_deg": 40}}
    evidence = rt.features_a(parent, before, child, np.zeros(23))
    changed = {**child, "outcome": {"qualified": True}, "candidate_coarse": {"angle": 140}}
    assert rt.features_a(parent, before, changed, np.zeros(23)) == evidence


def test_point_b_measures_the_winning_incumbent(monkeypatch):
    parent, child = candidate("parent"), candidate("proposal")
    parent_result = {"label": {"last_clear_angle_deg": 40, "status": "COARSE_CONTACT"}, "frames": []}
    child_result = {"label": {"last_clear_angle_deg": 15, "status": "COARSE_CONTACT"}, "frames": []}

    def evaluate(*_):
        return child_result, False

    calls = []

    def refine(record, role, seed, level):
        calls.append((record["id"], level))
        return {"y": False}

    monkeypatch.setattr(rt, "frozen_evaluate", evaluate)
    monkeypatch.setattr(rt, "probe_refine", refine)
    out = rt.alternative({"record": child, "a": [], "critic": 0.5}, parent, parent_result, {}, 42, True, [])
    assert calls == [("parent", 5), ("parent", 2)]
    assert out["incumbent_id"] == "parent" and out["b"][11] == 40 / 140


def test_replay_never_jumps_an_unaffordable_event():
    class Stub:
        config = {"strategy": "FullCritic"}

    events = [
        {"kind": "cold", "wall_s": 99.0, "search_s": 6.0, "qualified_ids": ["missed"], "role": "one", "coarse_n": 1},
        {"kind": "cold", "wall_s": 99.0, "search_s": 1.0, "qualified_ids": ["later"], "role": "two", "coarse_n": 1},
    ]
    out = replay({"events": events, "pools": [], "address": 1}, Stub(), 5.0)
    assert out["events"] == out["q"] == out["coarse"] == 0
    completed = replay({"events": events, "pools": [], "address": 1}, Stub(), 7.0)
    assert completed["q"] == 2 and completed["elapsed_s"] == 7.0


def test_recall_cut_retains_the_required_number():
    sample = np.arange(10.0)
    cut = retention_cut(sample, np.ones(10, dtype=bool), 0.90)
    assert cut == 1.0 and sum(sample >= cut) == 9


def test_frozen_splits_and_blind_schedule():
    split = rt.split()
    assert len(split["train"]) == 95 and len(split["validation"]) == 20
    assert not set(split["train"]) & set(split["validation"])
    for track, expected in ((1, 24), (2, 36)):
        keys = scheduled(track)
        assert len(set(keys)) == expected
        assert keys == scheduled(track)


def test_pool_predictions_are_copied_into_all_b_rows():
    actual = {"b": [10.0, 0.0, 0.0, 0.0, 0.0], "full": {"y": False, "refine_s": 0.5}}
    option = {"b": [20.0, 0.0, 0.0, 0.0, 0.0]}
    pool = {"actual_refine": actual, "options": [option]}
    set_pool_features(pool, np.array([0.1, 0.2, 0.9, 0.4]))
    assert np.allclose(actual["b"][-4:], [0.9, 0.5, np.std([0.1, 0.2, 0.9, 0.4]), 4 / 24])
    assert option["b"][-4:] == actual["b"][-4:]
    matrix, _, _ = data_b([actual])
    assert matrix.shape == (1, 5) and matrix[0, -1] == 4 / 24
    gate = Policy.__new__(Policy)
    gate.config = {"lambda": 0.0}
    gate.post = lambda vector: vector[-1]
    gate.cost = lambda vector: 0.0
    gate.c_ref = 1.0
    assert gate.index(actual["b"]) == 4 / 24


def test_topology_folds_keep_roles_disjoint_and_reproducible():
    values = [f"role-{i}" for i in range(95)]
    split = topology_folds(values + values)
    assert split == topology_folds(reversed(values))
    assert set(split.values()) == {0, 1, 2}
    assert sorted([sum(k == fold for k in split.values()) for fold in range(3)]) == [31, 32, 32]


def test_two_levels_and_independent_arm_dispatch():
    score = lambda row: row[0]
    fake = type("Scores", (), {"index": staticmethod(score)})()
    samples = [{"b": [x], "branch": "local", "full": {"y": True}} for x in range(20)]
    cuts = thresholds(samples, fake, 0.90, ("local",), 2)
    assert cuts["local"][0] == cuts["local"][1]
    p = Policy.__new__(Policy)
    p.index = score
    p.config = {"strategy": "S2", "scope": "both", "thresholds": cuts, "epsilon": 0.0}
    rng = np.random.default_rng(9)
    assert p.budget([0.0], "local", "reachability_local", rng) == (0, "skipped")
    assert p.budget([10.0], "local", "reachability_local", rng) == (5, "full")
    assert len(scheduled(1, ["reachability_local"])) == 12
    assert {k[1] for k in scheduled(2, ["reachability_local"])} == {"reachability_local", "neural_init_physics"}


def test_selected_flow_gate_keeps_its_own_denominator():
    labels = [
        ("local", True, False, 0.8),
        ("local", False, False, 0.1),
        ("flow", True, True, 0.8),
        ("flow", False, True, 0.2),
        ("flow", True, False, 0.9),
        ("flow", False, False, 0.9),
    ]
    rows = [
        {"b": [score], "branch": kind, "selected": selected, "role": f"role-{i}", "full": {"y": label, "refine_s": 2.0}}
        for i, (kind, label, selected, score) in enumerate(labels)
    ]
    result = gate_metrics(rows, lambda x: x[:, 0])
    assert result["flow_selected"]["0.9"]["eligible_failures"] == 1
    assert result["flow_selected"]["0.9"]["wasted_seconds_saved_ratio"] == 1.0
    assert result["flow"]["0.9"]["eligible_failures"] == 2
    assert result["flow"]["0.9"]["wasted_seconds_saved_ratio"] == 0.5


def test_single_supplement_targets_buffer_and_caps_at_16():
    assert training_supplement_count(26, 8, 0) == 16
    assert training_supplement_count(80, 16, 0) == 6
    assert training_supplement_count(100, 16, 0) == 0
    assert training_supplement_count(105, 16, 640) == 2


def test_joint_thresholds_use_all_validation_gates(monkeypatch):
    from folding_mechanism.reachability import replay as reach_replay

    flow = {"b": [0.5], "branch": "flow", "full": {"y": True}}
    local = [{"b": [p], "branch": "local", "full": {"y": True}} for p in (0.3, 0.6, 0.9)]
    monkeypatch.setattr(reach_replay, "real_records", lambda _: ([], [flow]))
    one = {"mu": [0.0], "sd": [1.0], "w1": [[1.0]], "bias1": [0.0], "w2": [1.0], "bias2": 0.0}
    weights = {"pre": one, "post": one, "cost": one, "total": one, "c_ref": 1.0}
    summary = reach_replay.branch_replay(
        [{"events": [], "pools": [], "address": 1}], "reachability_flow", weights, 0.0, [flow, *local]
    )
    assert summary["threshold_support_by_scope"] == {"flow": {"local": 0, "flow": 1}, "both": {"local": 3, "flow": 1}}
    assert any(
        r["configuration"]["strategy"] == "S2"
        and r["configuration"]["scope"] == "both"
        and set(r["configuration"]["thresholds"]) == {"local", "flow"}
        for r in summary["comparisons"]
    )


def test_physics_kernel_zero_cad_and_atlas_integrity():
    assert physics.CAD_STARTS_ALLOWED is False
    roles = physics.role_atlas()
    assert len(roles) == 134
    task = physics.task_at(120, 320)
    assert task["target_fold_angle_deg"] == 120 and task["aircraft"]["H"] == 320
