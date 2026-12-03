"""Manuscript plotting data computed from the bundled observations."""
from collections import Counter, defaultdict
from copy import deepcopy
import itertools
import math

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

from folding_mechanism.evaluation import benchmark as bench
from folding_mechanism.evaluation.evidence import blind_rows, main_rows, records
from folding_mechanism.evaluation.paper import prediction
from folding_mechanism.evaluation.stats import km
from folding_mechanism.generative.graph_records import ORIGIN
from folding_mechanism.generative.guided_closure import ANCHORS, CUT, cold_condition, moving_links
from folding_mechanism.paths import CHECKPOINTS_DIR
from folding_mechanism.physics import corpus as physics
from folding_mechanism.reachability.helpers import read_json
from folding_mechanism.reachability.models import Predictor, data_b, fill_pool_features, real_records, retention_cut
from folding_mechanism.reachability.replay import branch_replay
from folding_mechanism.reachability.runner import compare
from spatial_folding_wing.task_topology.driven_review import startup_cut_face_diagnostics


def projection_table():
    pooled = defaultdict(list)
    for item in records("offline_candidates"):
        if item["record"].startswith("projection-"):
            method = item["record"].rsplit("-", 1)[-1]
            pooled[method].extend(t for parent in item["data"]["parents"] for t in parent["trials"])
    labels = {"raw": "Raw neural output", "no_barrier_ls": "No-barrier least squares",
              "fp32_svd": "FP32 SVD projection", "fp64_barrier": "FP64 interior-barrier SVD"}
    rows = []
    for method, label in labels.items():
        trials = pooled[method]
        emitted = [t for t in trials if t["output"]]
        failed = [t for t in emitted if not t["qualified"]]
        after = [t["post_residual_mm"] for t in trials if t["post_residual_mm"] is not None]
        before = [t["pre_residual_mm"] for t in trials if t["pre_residual_mm"] is not None]
        n, e, r = len(trials), len(emitted), len(after)
        p50, p95, p99, maximum = np.quantile(after, [.5, .95, .99, 1.]).tolist()
        strict = sum(v < 1e-12 for v in after)
        engineering = sum(v < 1e-3 for v in after)
        passes = [t for t in failed if t["post_residual_mm"] is not None and t["post_residual_mm"] <= 1e-3]
        counts = Counter(t["failure_category"] for t in passes)
        complete = sum(t["stroke_complete"] for t in emitted)
        qualified = sum(t["qualified"] for t in emitted)
        rows.append({
            "method_key": method, "name": label, "proposals": n, "emitted": e, "emitted_rate": e/n,
            "pre_p50_mm": float(np.median(before)), "post_p50_mm": p50, "post_p95_mm": p95,
            "post_p99_mm": p99, "post_max_mm": maximum, "strict_1e12_of_emitted": strict/r,
            "strict_1e12_of_proposals": strict/n, "eng_1e3_of_emitted": engineering/r,
            "eng_1e3_of_proposals": engineering/n, "full_stroke_of_proposals": complete/n,
            "full_stroke_of_emitted": complete/e, "qualified_count": qualified,
            "qualified_of_proposals": qualified/n, "qualified_of_emitted": qualified/e,
            "placement_ms_mean": float(np.mean([t["placement_s"] for t in trials])) * 1000.,
            "initial_domain_pass_rate_of_emitted": 1-sum(
                t["failure_category"] == "initial_assembly_tolerance" for t in failed)/e,
            "staged_failures": {"failed_emitted": len(failed), "stage1_closure_gt_1e3": len(failed)-len(passes),
                                "stage2_initial_assembly": counts["initial_assembly_tolerance"],
                                "stage2_singularity_branch": counts["kinematic_singularity_or_branch"],
                                "stage2_collision": counts["geometric_collision"]},
        })
    return {"methods": rows}


def validation_replay(stage2):
    clocks = {r["record"]: r["data"] for r in records("replay_timings")}
    archives = [r for r in records("predictor_labels") if r["record"].startswith("validation-")
                and int(r["record"].rsplit("-", 1)[-1]) < 100]
    assert len(archives) == 14
    val = [r["data"] for r in archives]
    for item in archives:
        row = item["data"]
        clock = clocks.get(item["record"])
        if clock and clock["input_sha256"] != item["archive_sha256"]:
            raise ValueError("clock provenance differs from its collection shard")
        for i, event in enumerate(row["events"]):
            if "search_s" in event:
                continue
            if event["kind"] == "cold":
                event["search_s"] = clock["cold_search_s"][str(i)]
            elif event["kind"] == "local":
                full = event["full"]
                event["search_s"] = max(0., event["wall_s"]-full["wall_s"])+full["search_s"]
            else:
                slot = event["pool"]
                pool = row["pools"][slot]
                direct, full = pool.get("actual_direct"), pool.get("actual_refine")
                direct_s = clock["direct_search_s"].get(str(slot), 0.)
                if direct is not None:
                    direct["search_s"] = direct_s
                other = max(0., event["wall_s"] - (direct["wall_s"] if direct else 0.)
                            - event["baseline_refine_wall_s"])
                event["search_s"] = other + direct_s + (full["full"]["search_s"] if full else 0.)
    seed = str(stage2["anchor_seed"])
    weights = read_json(CHECKPOINTS_DIR/"reachability_weights.json")[seed]
    pre = Predictor(weights["pre"])
    for row in val:
        fill_pool_features(row["pools"], pre)
    _, gates = real_records(val)
    tax = stage2["results"][seed]["prediction_latency"]["p95_ms"]/1000.
    arms = {}
    for method, origin in (("reachability_local", "neural_init_physics"), ("reachability_flow", "always_flow")):
        arms[method] = branch_replay([r for r in val if r["branch"] == origin], method, weights, tax, gates)
    return {"arms": arms}


def archived_geometry(task, role, observation):
    row=cold_condition(task,role)
    guide=np.asarray(observation["parent_guide"],dtype=np.float64)
    links=moving_links(row["bodies"])
    rotations={body:math.pi*q for body,q in zip(links,guide[2:CUT.start])}
    options=[]
    for a,b in row["pairs"]:
        if "G" in (a,b):
            member=b if a=="G" else a
            q=rotations[member] if member!="W" else math.radians(task["target_fold_angle_deg"])
            delta=math.degrees(math.atan2(math.sin(q),math.cos(q)))
            options.append((abs(delta),member,delta))
    _,drive,delta=max(options)
    points=(row["H"]*guide[ANCHORS:ANCHORS+2*row["joint_count"]].reshape(-1,2)+ORIGIN).tolist()
    cut={"x0_mm":row["H"]*guide[CUT.start],"s":guide[CUT.start+1]}
    return {**row,"drive_pair":["G",drive],"delta_deg":delta,"initial_joints":points,"cut":cut,
            "task_fingerprint":physics.task_key(task)}


def exact_sign_flip_p(diffs: list[int | float]) -> float:
    """Exact two-sided paired sign-flip permutation test p-value."""
    nz = np.asarray([float(d) for d in diffs if abs(d) > 1e-12], dtype=float)
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(float(nz.sum()))
    if m <= 21:
        # Exact enumeration via bitmask chunks for speed
        # Split into two halves (meet-in-the-middle) or direct vectorization for m<=21
        k1 = m // 2
        k2 = m - k1
        signs1 = np.array(list(itertools.product((-1.0, 1.0), repeat=k1)), dtype=float)
        sums1 = signs1 @ nz[:k1]
        signs2 = np.array(list(itertools.product((-1.0, 1.0), repeat=k2)), dtype=float)
        sums2 = np.sort(signs2 @ nz[k1:])
        # Count pairs where |s1 + s2| >= obs - 1e-12
        eps = 1e-12
        # s1 + s2 >= obs - eps  => s2 >= obs - eps - s1
        idx_hi = np.searchsorted(sums2, obs - eps - sums1, side="left")
        cnt_hi = int(np.sum(len(sums2) - idx_hi))
        # s1 + s2 <= -(obs - eps) => s2 <= -(obs - eps) - s1
        idx_lo = np.searchsorted(sums2, -(obs - eps) - sums1, side="right")
        cnt_lo = int(np.sum(idx_lo))
        # Since obs > 0, the two tails are strictly disjoint
        return float((cnt_hi + cnt_lo) / (2**m))
    rng = np.random.default_rng(20261203)
    signs = rng.choice([-1.0, 1.0], size=(200000, m))
    sim = np.abs(signs @ nz)
    return float((np.sum(sim >= obs - 1e-12) + 1) / (len(sim) + 1))


def exact_wilcoxon_p(diffs: list[int | float]) -> float:
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    res = wilcoxon(nz, alternative="two-sided", method="exact")
    return float(res.pvalue)


def compute_discovery_curve(runs: list[dict], t_grid: list[float]) -> dict:
    """Compute step-exact cumulative Q(t), sumU(t), unionU(t) over t in [0, 300]."""
    events = sorted(
        (float(o["search_seconds"]), i, o["role"])
        for i, r in enumerate(runs)
        for o in r["observations"]
        if o["qualifies"] and o["search_seconds"] <= 300.0
    )
    step_t = [0.0]
    step_q = [0]
    seen_pairs = set()
    step_sumu = [0]
    seen_roles = set()
    step_unionu = [0]
    for ts, run_i, role in events:
        seen_pairs.add((run_i, role))
        seen_roles.add(role)
        step_t.append(ts)
        step_q.append(step_q[-1] + 1)
        step_sumu.append(len(seen_pairs))
        step_unionu.append(len(seen_roles))
    if step_t[-1] < 300.0:
        step_t.append(300.0)
        step_q.append(step_q[-1])
        step_sumu.append(step_sumu[-1])
        step_unionu.append(step_unionu[-1])

    cum_q, cum_sumu, cum_unionu = [], [], []
    for t in t_grid:
        q_tot = 0
        sumu_tot = 0
        union_roles = set()
        for r in runs:
            hits = [o for o in r["observations"] if o["qualifies"] and o["search_seconds"] <= t]
            q_tot += len(hits)
            roles = {o["role"] for o in hits}
            sumu_tot += len(roles)
            union_roles.update(roles)
        cum_q.append(q_tot)
        cum_sumu.append(sumu_tot)
        cum_unionu.append(len(union_roles))
    return {
        "t_s": t_grid,
        "cum_Q": cum_q,
        "cum_sumU": cum_sumu,
        "cum_unionU": cum_unionu,
        "step_t_s": step_t,
        "step_Q": step_q,
        "step_sumU": step_sumu,
        "step_unionU": step_unionu,
    }


def measured_refine_spans_seconds(row: dict, limit_s: float | None = None) -> float:
    """Exact wall-clock sum of position_controlled_path spans from operations log."""
    clock = float(row["search_seconds"])
    cap = clock if limit_s is None else min(limit_s, clock)
    ops = row["operations"]
    total = 0.0
    for i, op in enumerate(ops):
        if op["kind"] != "position_controlled_path":
            continue
        t0 = float(op["started_seconds"])
        if t0 >= cap:
            continue
        t1 = float(ops[i + 1]["started_seconds"]) if i + 1 < len(ops) else clock
        total += max(0.0, min(cap, t1) - t0)
    return total


def extract_table1(runs_t1, stage4):
    """Table 1: All 13 online arms on Track 1 + 300s discovery curves (Fig. 3)."""
    display_names = [
        ("physics", "Physics-Only"),
        ("cma", "Manifold-CMA-ES"),
        ("cfm", "CFM"),
        ("ddim", "DDIM-32"),
        ("reg", "Reg-Prior"),
        ("decoupled", "Decoupled (Static CVAE + Critic)"),
        ("neural_init_physics", "CVAE-Prior (Neural-Init + Physics)"),
        ("random", "Random Critic"),
        ("always_local", "Always-Local"),
        ("cvae", "Full CVAE (Adaptive)"),
        ("always_flow", "Always-Flow"),
        ("reachability_local", "Reachability-Local"),
        ("reachability_flow", "Reachability-Flow"),
    ]

    t1_s4 = stage4["tracks"]["1"]["arms"]

    arms_table = []
    per_run_q_w1 = {}
    per_run_u_w1 = {}
    per_run_q_w2 = {}
    per_run_u_w2 = {}
    t_grid = [float(x) for x in range(0, 301, 5)]
    discovery_curves = {}

    for key, label in display_names:
        if len(runs_t1[key]) == 12:
            rows = runs_t1[key]
            q_w1_list, u_w1_list = [], []
            q_w2_list, u_w2_list = [], []
            roles_w1, roles_w2 = set(), set()
            events = []
            sims_list = []
            search_s_list = []
            for r in rows:
                obs_q = [o for o in r["observations"] if o["qualifies"]]
                h1 = [o for o in obs_q if o["search_seconds"] <= 300.0]
                h2 = [o for o in obs_q if o["coarse_sims"] <= 500]
                q_w1_list.append(len(h1))
                u_w1_list.append(len({o["role"] for o in h1}))
                roles_w1.update(o["role"] for o in h1)
                q_w2_list.append(len(h2))
                u_w2_list.append(len({o["role"] for o in h2}))
                roles_w2.update(o["role"] for o in h2)
                first = next((o["search_seconds"] for o in h1), None)
                events.append({"seconds": 300.0 if first is None else first, "event": first is not None})
                sims_list.append(r["coarse_sims"] + r["refinement_sims"] + r["dense_sims"])
                search_s_list.append(r["search_seconds"])
            simulation_kinds = {"coarse_path", "position_controlled_path", "driven_path"}
            sims_at_300 = [
                sum(op["kind"] in simulation_kinds and op["started_seconds"] <= 300.0
                    for op in row["operations"])
                for row in rows
            ]
            km_res = km(events, "seconds")
            entry = {
                "arm_key": key,
                "name": label,
                "n_runs": 12,
                "w1_300s": {
                    "Q": int(sum(q_w1_list)),
                    "sumU": int(sum(u_w1_list)),
                    "unionU": int(len(roles_w1)),
                    "unionU_frac": f"{len(roles_w1)}/17",
                    "hit": int(sum(1 for x in q_w1_list if x > 0)),
                    "hit_rate": float(sum(1 for x in q_w1_list if x > 0) / 12.0),
                    "km_median_ttfs_s": km_res["median"],
                    "per_run_Q": q_w1_list,
                    "per_run_U": u_w1_list,
                    "mean_sims_at300": float(np.mean(sims_at_300)),
                    "sum_sims_at300": sum(sims_at_300),
                },
                "w2_500": {
                    "Q": int(sum(q_w2_list)),
                    "sumU": int(sum(u_w2_list)),
                    "unionU": int(len(roles_w2)),
                    "unionU_frac": f"{len(roles_w2)}/17",
                    "hit": int(sum(1 for x in q_w2_list if x > 0)),
                    "per_run_Q": q_w2_list,
                    "per_run_U": u_w2_list,
                },
                "mean_total_sims": float(np.mean(sims_list)),
                "sum_total_sims": int(sum(sims_list)),
                "mean_search_s": float(np.mean(search_s_list)),
            }
            # Cross-check against sealed summary JSONs!
            if key in t1_s4:
                assert entry["w1_300s"]["Q"] == t1_s4[key]["w1"]["q"], f"Mismatch S4 W1 Q for {key}"
                assert entry["w1_300s"]["sumU"] == t1_s4[key]["w1"]["sumu"], f"Mismatch S4 W1 sumU for {key}"
                assert entry["w2_500"]["Q"] == t1_s4[key]["w2"]["q"], f"Mismatch S4 W2 Q for {key}"
                assert entry["w2_500"]["sumU"] == t1_s4[key]["w2"]["sumu"], f"Mismatch S4 W2 sumU for {key}"

            discovery_curves[key] = compute_discovery_curve(rows, t_grid)
        else:
            raise ValueError(f"expected 12 rows for {key}")
        arms_table.append(entry)
        per_run_q_w1[key] = entry["w1_300s"]["per_run_Q"]
        per_run_u_w1[key] = entry["w1_300s"]["per_run_U"]
        per_run_q_w2[key] = entry["w2_500"]["per_run_Q"]
        per_run_u_w2[key] = entry["w2_500"]["per_run_U"]

    atlas = physics.role_atlas()
    unseen_roles_set = {
        o["role"]
        for rows in runs_t1.values()
        for r in rows
        for o in r["observations"]
    }
    assert len(unseen_roles_set) == 17, f"Expected 17 unseen roles, got {len(unseen_roles_set)}"
    unseen_roles = sorted(
        unseen_roles_set,
        key=lambda rid: (atlas[rid]["body_count"], atlas[rid]["deg_G"], atlas[rid]["deg_W"], rid),
    )
    topo_meta = [
        {
            "role_id": rid,
            "body_count": atlas[rid]["body_count"],
            "joint_count": atlas[rid]["joint_count"],
            "ground_deg": atlas[rid]["deg_G"],
            "wing_deg": atlas[rid]["deg_W"],
        }
        for rid in unseen_roles
    ]
    topo_matrix = {}
    for key, _ in display_names:
        if key in runs_t1:
            mat_counts = {}
            for rid in unseen_roles:
                run_hits = sum(
                    1
                    for r in runs_t1[key]
                    if any(o["qualifies"] and o["search_seconds"] <= 300.0 and o["role"] == rid for o in r["observations"])
                )
                mat_counts[rid] = int(run_hits)
            assert sum(mat_counts.values()) == next(a["w1_300s"]["sumU"] for a in arms_table if a["arm_key"] == key)
            assert sum(1 for v in mat_counts.values() if v > 0) == next(a["w1_300s"]["unionU"] for a in arms_table if a["arm_key"] == key)
            topo_matrix[key] = mat_counts

    # 13-arm Friedman tests across the 12 paired runs
    keys_13 = [k for k, _ in display_names]
    f_q_w1 = friedmanchisquare(*[per_run_q_w1[k] for k in keys_13])
    f_u_w1 = friedmanchisquare(*[per_run_u_w1[k] for k in keys_13])
    f_q_w2 = friedmanchisquare(*[per_run_q_w2[k] for k in keys_13])
    f_u_w2 = friedmanchisquare(*[per_run_u_w2[k] for k in keys_13])

    stats = {
        "friedman_13_arms_w1_Q": {"chi2": float(f_q_w1.statistic), "p": float(f_q_w1.pvalue)},
        "friedman_13_arms_w1_sumU": {"chi2": float(f_u_w1.statistic), "p": float(f_u_w1.pvalue)},
        "friedman_13_arms_w2_Q": {"chi2": float(f_q_w2.statistic), "p": float(f_q_w2.pvalue)},
        "friedman_13_arms_w2_sumU": {"chi2": float(f_u_w2.statistic), "p": float(f_u_w2.pvalue)},

    }

    return {
        "arms": arms_table,
        "statistics": stats,
        "unseen_topology_metadata": topo_meta,
        "topology_discovery_matrix_w1": topo_matrix,
    }, discovery_curves


def extract_table3_and_tradeoff_curves(s2: dict, s3: dict) -> dict:
    """Table 3 + exact continuous risk-saving trade-off curve with 95% topology-clustered CI + Stage 3 replay."""
    seeds = ["42", "1024", "2025"]
    res = s2["results"]

    def mean_sd(vals):
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}

    pre_roc = [res[s]["classification_a"]["roc_auc"] for s in seeds]
    pre_pr = [res[s]["classification_a"]["pr_auc"] for s in seeds]
    post_roc = [res[s]["classification_b"]["roc_auc"] for s in seeds]
    post_pr = [res[s]["classification_b"]["pr_auc"] for s in seeds]
    lat_p50 = [res[s]["prediction_latency"]["p50_ms"] for s in seeds]
    lat_p95 = [res[s]["prediction_latency"]["p95_ms"] for s in seeds]
    lat_p99 = [res[s]["prediction_latency"]["p99_ms"] for s in seeds]

    weights = read_json(CHECKPOINTS_DIR / "reachability_weights.json")
    val_rows = [item["data"] for item in records("predictor_labels")
                if item["data"]["split"] == "validation"]

    # Verify seed 42 reproduces stage2_validation.json gate numbers exactly, and sweep continuous target recall
    recall_grid = [round(r, 3) for r in np.linspace(0.50, 1.00, 51)]
    curves_by_seed = {}
    for seed in seeds:
        # Deep copy validation rows via reload to cleanly set pool features per seed
        v_rows_seed = deepcopy(val_rows)
        val_pools, _ = real_records(v_rows_seed)
        pre_model = Predictor(weights[seed]["pre"])
        post_model = Predictor(weights[seed]["post"])
        fill_pool_features(val_pools, pre_model)
        _, val_b = real_records(v_rows_seed)
        bx, by, bc = data_b(val_b)
        roles_all = np.asarray([r["role"] for r in val_b])
        scores_all = post_model(bx)
        pos_all = by.astype(bool)

        seed_curves = {}
        for branch_name in ("local", "flow", "all"):
            mask = np.asarray([r["branch"] == branch_name or branch_name == "all" for r in val_b])
            sc = scores_all[mask]
            obs = pos_all[mask]
            cost = bc[mask]
            roles = roles_all[mask]

            # Exact same topology-clustered bootstrap draws as reach_models.py!
            units = np.unique(roles)
            rng = np.random.default_rng(391252)
            groups = [np.flatnonzero(roles == u) for u in units]
            draws = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]) for _ in range(1200)]

            # Assert exact match to sealed stage2_validation.json at 0.9, 0.95, 0.98
            for target_r_str in ("0.9", "0.95", "0.98"):
                th = retention_cut(sc, obs, float(target_r_str))
                inter = (~obs) & (sc < th)
                fail = ~obs
                ratio = float(cost[inter].sum() / cost[fail].sum())
                sealed_ratio = res[seed]["gate"][branch_name][target_r_str]["wasted_seconds_saved_ratio"]
                assert abs(ratio - sealed_ratio) < 1e-9, f"Curve mismatch {seed} {branch_name} {target_r_str}: {ratio} vs {sealed_ratio}"

            pts = []
            for r_tgt in recall_grid:
                th = retention_cut(sc, obs, r_tgt)
                inter = (~obs) & (sc < th)
                fail = ~obs
                actual_ret = float((sc[obs] >= th).mean())
                fail_int = float(inter.sum() / fail.sum())
                saved_ratio = float(cost[inter].sum() / cost[fail].sum())
                ci_vals = [
                    float(cost[idx][inter[idx]].sum() / cost[idx][fail[idx]].sum())
                    for idx in draws
                    if cost[idx][fail[idx]].sum() > 0
                ]
                ci_lo, ci_hi = np.quantile(ci_vals, (0.025, 0.975)).tolist()
                pts.append(
                    {
                        "target_recall": r_tgt,
                        "actual_retention": actual_ret,
                        "failure_interception": fail_int,
                        "wasted_time_saved_ratio": saved_ratio,
                        "ci_low": float(ci_lo),
                        "ci_high": float(ci_hi),
                    }
                )
            seed_curves[branch_name] = pts
        curves_by_seed[seed] = seed_curves

    # Stage 3 streaming replay summary for Fig. 5c
    stage3_summary = {}
    for arm_key in ("reachability_local", "reachability_flow"):
        ev = s3["arms"][arm_key]
        best_by_cfg = {}
        for row in ev["comparisons"]:
            cfg = row["configuration"]
            k = (cfg["strategy"], cfg["scope"], cfg.get("levels"))
            if k not in best_by_cfg or (row["q"], row["sumu"], -row["refine_s"]) > (
                best_by_cfg[k]["q"],
                best_by_cfg[k]["sumu"],
                -best_by_cfg[k]["refine_s"],
            ):
                best_by_cfg[k] = row
        entries = []
        for (strat, scope, levels), row in best_by_cfg.items():
            entries.append(
                {
                    "strategy": strat,
                    "scope": scope,
                    "levels": levels,
                    "Q": row["q"],
                    "sumU": row["sumu"],
                    "unionU": row["unionu"],
                    "refine_s": row["refine_s"],
                    "delta_Q": row["delta_q"],
                    "delta_sumU": row["delta_sumu"],
                }
            )
        stage3_summary[arm_key] = {
            "fixed_search_s": ev["fixed_search_s"],
            "validation_streams": ev["validation_streams"],
            "selected": ev["selected"]["configuration"] if ev.get("selected") else None,
            "strategies": entries,
        }

    # Gate 3-seed means for Table 3
    gate_3seed = {}
    for branch_name in ("local", "flow", "all"):
        gate_3seed[branch_name] = {}
        for r_str in ("0.9", "0.95", "0.98"):
            gate_3seed[branch_name][r_str] = {
                "anchor_seed42": res["42"]["gate"][branch_name][r_str],
                "retained_positive_3seed": mean_sd([res[s]["gate"][branch_name][r_str]["retained_positive"] for s in seeds]),
                "failure_interception_3seed": mean_sd([res[s]["gate"][branch_name][r_str]["failure_interception"] for s in seeds]),
                "wasted_seconds_saved_ratio_3seed": mean_sd([res[s]["gate"][branch_name][r_str]["wasted_seconds_saved_ratio"] for s in seeds]),
            }

    return {
        "n_holdout_topologies": 20,
        "seeds": [42, 1024, 2025],
        "anchor_seed": 42,
        "pre_scan": {
            "per_seed": {s: res[s]["classification_a"] for s in seeds},
            "roc_auc": mean_sd(pre_roc),
            "pr_auc": mean_sd(pre_pr),
        },
        "post_coarse": {
            "per_seed": {s: res[s]["classification_b"] for s in seeds},
            "roc_auc": mean_sd(post_roc),
            "pr_auc": mean_sd(post_pr),
            "failed_cost_mae_log_s": mean_sd([res[s]["failed_cost_mae_log_s"] for s in seeds]),
        },
        "flow_ranking_anchor": res["42"]["flow_order"],
        "gate": gate_3seed,
        "latency_ms": {
            "per_seed": {s: res[s]["prediction_latency"] for s in seeds},
            "p50": mean_sd(lat_p50),
            "p95": mean_sd(lat_p95),
            "p99": mean_sd(lat_p99),
        },
        "continuous_tradeoff_curves": curves_by_seed,
        "stage3_streaming_replay": stage3_summary,
    }


def extract_table4(stage4: dict, runs_t1: dict[str, list[dict]], runs_t2: dict[str, list[dict]]) -> dict:
    """Table 4: Dual-track online paired comparison (Track 1 n=12, Track 2 n=9, Pooled n=21)."""
    pairs_spec = [
        ("reachability_flow", "always_flow", "Reachability-Flow vs Always-Flow"),
        ("reachability_local", "neural_init_physics", "Reachability-Local vs CVAE-Prior"),
    ]
    out = {"tracks": {}, "paired_tests": {}}

    for tr_id, runs_map in (("1", runs_t1), ("2", runs_t2)):
        tr_s4 = stage4["tracks"][tr_id]
        arms_out = {}
        for arm in ("neural_init_physics", "reachability_local", "always_flow", "reachability_flow"):
            av = tr_s4["arms"][arm]
            arms_out[arm] = {
                "runs": av["runs"],
                "w1_300s": av["w1"],
                "w2_500": av["w2"],
                "hit_rate": av["ttfs"]["hit_rate"],
                "km_median_ttfs_s": av["ttfs"]["median"],
                "refine_at300_s": av["refine_at300_s"],
                "wasted_refine_at300_s": av.get("wasted_refine_at300_s"),
                "reachability_infer_s": av.get("reachability_infer_s"),
                "coarse_at300": av["coarse_at300"],
                "dense_at300": av["dense_at300"],
                "refinement_sims_at300": av["refinement_sims_at300"],
                "sims_at300": av["coarse_at300"] + av["refinement_sims_at300"] + av["dense_at300"],
                "initial_deployment_checks_at300": av["initial_deployment_checks_at300"],
                "total_sims": av["total_sims"],
                "two_d_qualified": av["two_d_qualified"],
                "qualified_total": av["qualified_total"],
                "audit_unresolved": av["audit_unresolved"],
                "closure_max_mm": av["closure_max_mm"],
            }
        out["tracks"][tr_id] = {
            "arms": arms_out,
            "paired_summary": tr_s4["paired"],
        }

    # Exact per-run paired deltas for Track 1 (n=12), Track 2 (n=9), and Pooled (n=21)
    for trial, ctrl, label in pairs_spec:
        pair_res = {"label": label, "trial": trial, "control": ctrl}
        all_dq, all_du, all_labels = [], [], []
        for tr_id, runs_map in (("1", runs_t1), ("2", runs_t2)):
            t_rows = { (tuple(r["task"]), r["seed"]): r for r in runs_map[trial] }
            c_rows = { (tuple(r["task"]), r["seed"]): r for r in runs_map[ctrl] }
            keys = sorted(t_rows.keys())
            assert set(keys) == set(c_rows.keys())
            dq_list, du_list, run_meta = [], [], []
            for k in keys:
                ht = [o for o in t_rows[k]["observations"] if o["qualifies"] and o["search_seconds"] <= 300.0]
                hc = [o for o in c_rows[k]["observations"] if o["qualifies"] and o["search_seconds"] <= 300.0]
                qt, qc = len(ht), len(hc)
                ut, uc = len({o["role"] for o in ht}), len({o["role"] for o in hc})
                dq_list.append(qt - qc)
                du_list.append(ut - uc)
                run_meta.append(
                    {
                        "track": int(tr_id),
                        "task": list(k[0]),
                        "seed": k[1],
                        "trial_Q": qt,
                        "control_Q": qc,
                        "delta_Q": qt - qc,
                        "trial_U": ut,
                        "control_U": uc,
                        "delta_U": ut - uc,
                    }
                )
            # Cross-check against stage4 paired_w1_q!
            assert dq_list == stage4["tracks"][tr_id]["paired"][trial]["paired_w1_q"], f"Paired mismatch {trial} track {tr_id}"
            pair_res[f"track{tr_id}"] = {
                "n": len(keys),
                "delta_Q_sum": int(sum(dq_list)),
                "delta_U_sum": int(sum(du_list)),
                "wins_ties_losses_Q": [
                    sum(1 for d in dq_list if d > 0),
                    sum(1 for d in dq_list if d == 0),
                    sum(1 for d in dq_list if d < 0),
                ],
                "wins_ties_losses_U": [
                    sum(1 for d in du_list if d > 0),
                    sum(1 for d in du_list if d == 0),
                    sum(1 for d in du_list if d < 0),
                ],
                "wilcoxon_p_Q": exact_wilcoxon_p(dq_list),
                "permutation_p_Q": exact_sign_flip_p(dq_list),
                "wilcoxon_p_U": exact_wilcoxon_p(du_list),
                "permutation_p_U": exact_sign_flip_p(du_list),
                "per_run": run_meta,
            }
            all_dq.extend(dq_list)
            all_du.extend(du_list)
            all_labels.extend(run_meta)

        pair_res["pooled"] = {
            "n": len(all_dq),
            "delta_Q_sum": int(sum(all_dq)),
            "delta_U_sum": int(sum(all_du)),
            "wins_ties_losses_Q": [
                sum(1 for d in all_dq if d > 0),
                sum(1 for d in all_dq if d == 0),
                sum(1 for d in all_dq if d < 0),
            ],
            "wins_ties_losses_U": [
                sum(1 for d in all_du if d > 0),
                sum(1 for d in all_du if d == 0),
                sum(1 for d in all_du if d < 0),
            ],
            "wilcoxon_p_Q": exact_wilcoxon_p(all_dq),
            "permutation_p_Q": exact_sign_flip_p(all_dq),
            "wilcoxon_p_U": exact_wilcoxon_p(all_du),
            "permutation_p_U": exact_sign_flip_p(all_du),
        }
        out["paired_tests"][trial] = pair_res
    return out


def summarize_dist(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None, "mean": None, "best": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "mean": float(np.mean(arr)),
        "best": float(np.min(arr)),
    }


def extract_table5(runs_t1: dict[str, list[dict]], runs_t2: dict[str, list[dict]]) -> dict:
    """Table 5: Mechanical performance (all qualified @300s AND Best-of-Run on commonly solved runs)."""
    t1_arms = [
        "physics",
        "cfm",
        "ddim",
        "reg",
        "cvae",
        "neural_init_physics",
        "always_flow",
        "reachability_local",
        "reachability_flow",
    ]
    t2_arms = ["neural_init_physics", "reachability_local", "always_flow", "reachability_flow"]
    metrics = ("F_max_N", "T_max_Nm", "kappa_max")

    def build_track_mech(runs_map: dict[str, list[dict]], arm_list: list[str]) -> dict:
        all_qual = {}
        raw_values = {}
        per_run_best = {}
        closure_max = {}
        for arm in arm_list:
            if arm not in runs_map:
                continue
            vals = {m: [] for m in metrics}
            run_best = {}
            cmax = 0.0
            for r in runs_map[arm]:
                k = (tuple(r["task"]), r["seed"])
                c_res = r.get("maximum_guided_closure_residual_mm")
                if c_res is not None:
                    cmax = max(cmax, float(c_res))
                hits = [o for o in r["observations"] if o["qualifies"] and o["search_seconds"] <= 300.0]
                if hits:
                    run_best[k] = {}
                    for m in metrics:
                        mv = [float(o[m]) for o in hits if o.get(m) is not None]
                        vals[m].extend(mv)
                        if mv:
                            run_best[k][m] = min(mv)
            all_qual[arm] = {m: summarize_dist(vals[m]) for m in metrics}
            all_qual[arm]["max_closure_residual_mm"] = cmax if cmax > 0 else None
            raw_values[arm] = vals
            per_run_best[arm] = run_best
            closure_max[arm] = cmax

        # Common solved runs across neural comparison arms (excluding physics)
        neural_arms = [a for a in arm_list if a != "physics" and a in per_run_best]
        common_neural = sorted(set.intersection(*(set(per_run_best[a].keys()) for a in neural_arms)))
        bor_neural = {
            "matched_runs": len(common_neural),
            "keys": [[list(k[0]), k[1]] for k in common_neural],
            "arms": {
                a: {m: summarize_dist([per_run_best[a][k][m] for k in common_neural if m in per_run_best[a][k]]) for m in metrics}
                for a in neural_arms
            },
        }
        # Focus 4-arm matched intersection (CVAE-Prior, Always-Flow, Reachability-Local, Reachability-Flow)
        focus4 = [a for a in ("neural_init_physics", "always_flow", "reachability_local", "reachability_flow") if a in per_run_best]
        common_4 = sorted(set.intersection(*(set(per_run_best[a].keys()) for a in focus4)))
        bor_focus4 = {
            "matched_runs": len(common_4),
            "keys": [[list(k[0]), k[1]] for k in common_4],
            "arms": {
                a: {m: summarize_dist([per_run_best[a][k][m] for k in common_4 if m in per_run_best[a][k]]) for m in metrics}
                for a in focus4
            },
        }
        return {
            "all_qualified_at300s": all_qual,
            "best_of_run_common_neural": bor_neural,
            "best_of_run_common_4arms": bor_focus4,
            "raw_values_at300s": raw_values,
        }

    return {
        "track1": build_track_mech(runs_t1, t1_arms),
        "track2": build_track_mech(runs_t2, t2_arms),
    }


def extract_fig4_data(runs_t1: dict[str, list[dict]], opr: dict, table2: dict) -> dict:
    """Fig. 4 data: projection closure (4a), oracle replay feasibility & cost asymmetry (4b), wall-clock decomposition (4c)."""
    # 4b: Oracle pool replay
    repair_pools = [p for p in opr["pools"] if p["pool_type"] == "flow_repair"]
    all_pools = opr["pools"]

    def pool_stats(pools):
        items = [it for p in pools for it in p["items"]]
        pre_p = sum(any(it["pre"]["qualified"] for it in p["items"]) for p in pools)
        post_p = sum(any(it["post"]["qualified"] for it in p["items"]) for p in pools)
        pos_c = [float(it["post"]["cost_s"]) for it in items if it["post"]["qualified"]]
        neg_c = [float(it["post"]["cost_s"]) for it in items if not it["post"]["qualified"]]
        return {
            "n_pools": len(pools),
            "n_candidates": len(items),
            "pre_feasible_pools": pre_p,
            "pre_feasible_rate": pre_p / len(pools),
            "post_feasible_pools": post_p,
            "post_feasible_rate": post_p / len(pools),
            "pos_costs_s": pos_c,
            "neg_costs_s": neg_c,
            "pos_median_s": float(np.median(pos_c)),
            "neg_median_s": float(np.median(neg_c)),
            "pos_mean_s": float(np.mean(pos_c)),
            "neg_mean_s": float(np.mean(neg_c)),
            "median_cost_ratio": float(np.median(pos_c) / np.median(neg_c)),
            "mean_cost_ratio": float(np.mean(pos_c) / np.mean(neg_c)),
        }

    # 4c: Exact measured wall-clock decomposition on Track 1 (n=12 runs)
    # Explicitly separate measured position_controlled_path spans from coarse/dense/guide_solve/gpu/residual!
    decomp_arms = [
        ("cvae", "Full CVAE"),
        ("always_flow", "Always-Flow"),
        ("neural_init_physics", "CVAE-Prior"),
        ("reachability_local", "Reachability-Local"),
        ("reachability_flow", "Reachability-Flow"),
    ]
    wall_decomp = []
    for arm_key, label in decomp_arms:
        rows = runs_t1[arm_key]
        # Full-run exact timing decomposition (mean per run)
        search_s = [float(r["search_seconds"]) for r in rows]
        coarse_s = [float(r.get("coarse_s", 0.0)) for r in rows]
        dense_s = [float(r.get("dense_s", 0.0)) for r in rows]
        guide_s = [float(r.get("guide_solve_s", 0.0)) + float(r.get("guide_recovery_s", 0.0)) for r in rows]
        gpu_s = [float(r.get("gpu_s", 0.0)) for r in rows]
        # Exact measured refinement time: direct refine_s if present, else measured position_controlled_path spans
        ref_full_s = [
            float(r["refine_s"]) if "refine_s" in r else measured_refine_spans_seconds(r, limit_s=None)
            for r in rows
        ]
        # Exact measured 300s refinement time
        ref_300_s = [
            sum(e["refine_s"] for e in r["refinement_log"] if e["time"] <= 300.0)
            if "refinement_log" in r
            else measured_refine_spans_seconds(r, limit_s=300.0)
            for r in rows
        ]
        # Note: in runs with direct refine_s, coarse_s/dense_s inside refine_seed are NOT double counted in refine_s
        # Wait: let's check whether coarse_s + dense_s + guide_s + gpu_s + ref_full_s <= search_s!
        resid_s = [
            max(0.0, s - (c + d + g + gp + rf))
            for s, c, d, g, gp, rf in zip(search_s, coarse_s, dense_s, guide_s, gpu_s, ref_full_s)
        ]
        # Also compute 300s operation-span decomposition for ALL 5 arms on identical 300s window!
        op_buckets_300 = defaultdict(list)
        for r in rows:
            ops = r["operations"]
            clock = float(r["search_seconds"])
            b = defaultdict(float)
            for i, op in enumerate(ops):
                t0 = float(op["started_seconds"])
                if t0 >= 300.0:
                    continue
                t1 = float(ops[i + 1]["started_seconds"]) if i + 1 < len(ops) else clock
                dt = max(0.0, min(300.0, t1) - t0)
                k = op["kind"]
                if k == "position_controlled_path":
                    b["refine_path_s"] += dt
                elif k == "coarse_path":
                    b["coarse_path_s"] += dt
                elif k == "driven_path":
                    b["dense_path_s"] += dt
                elif k in ("guide_solve", "refinement_proposal"):
                    b["guide_and_proposal_s"] += dt
                elif k in ("batch_initial_geometry", "candidate_precheck", "task_geometry_preparation"):
                    b["init_and_precheck_s"] += dt
                else:
                    b["other_ops_s"] += dt
            for bk in ("refine_path_s", "coarse_path_s", "dense_path_s", "guide_and_proposal_s", "init_and_precheck_s", "other_ops_s"):
                op_buckets_300[bk].append(b[bk])

        wall_decomp.append(
            {
                "arm_key": arm_key,
                "name": label,
                "refine_source": "direct_refine_timer" if "refine_s" in rows[0] else "measured_position_controlled_path_spans",
                "full_run_mean_s": {
                    "search_s": float(np.mean(search_s)),
                    "measured_refine_s": float(np.mean(ref_full_s)),
                    "coarse_s": float(np.mean(coarse_s)),
                    "dense_s": float(np.mean(dense_s)),
                    "guide_solve_s": float(np.mean(guide_s)),
                    "gpu_s": float(np.mean(gpu_s)),
                    "residual_search_s": float(np.mean(resid_s)),
                    "refine_share": float(np.mean(ref_full_s) / np.mean(search_s)),
                },
                "window_300s_mean_s": {
                    "measured_refine_at300_s": float(np.mean(ref_300_s)),
                    "refine_share_of_300s": float(np.mean(ref_300_s) / 300.0),
                    "op_spans_300s": {bk: float(np.mean(op_buckets_300[bk])) for bk in op_buckets_300},
                },
            }
        )

    return {
        "oracle_repair_pools": pool_stats(repair_pools),
        "oracle_all_pools": pool_stats(all_pools),
        "wall_clock_decomposition": wall_decomp,
    }


def extract_design_kinematics(run_data: dict, cid_prefix: str, design_tag: str) -> dict:
    """Reconstruct a real sealed qualified mechanism and extract 3 exact frames (Deployed/Mid-fold/Folded)."""
    atlas = physics.role_atlas()
    obs = next(o for o in run_data["observations"] if o["candidate_id"].startswith(cid_prefix))
    task = physics.task_at(*run_data["task"])
    row = archived_geometry(task, atlas[obs["role"]], obs)
    spec = {
        "model_profile": task["model_profile"],
        "family": "enumerated_r_linkage_v13",
        "closure_seconds": 5,
        "graph": {"body_ids": row["bodies"], "joint_pairs": row["pairs"]},
        "joint_positions_mm": row["initial_joints"],
        "cut": row["cut"],
    }
    record = {
        "id": obs["candidate_id"],
        "task": task,
        "spec": spec,
        "role_graph_id": row["role_graph_id"],
        "body_count": row["body_count"],
        "joint_count": row["joint_count"],
        "drive_pair": row["drive_pair"],
        "delta_deg": row["delta_deg"],
    }
    measured = bench.check_generated(record, compactness=True)
    lbl = measured["label"]
    frames = measured["frames"]
    geom = measured["geom"]

    # Hard verification against sealed observation metrics!
    assert lbl["status"] == "TWO_D_QUALIFIED", f"Unexpected status for {design_tag}: {lbl['status']}"
    assert abs(lbl["F_max_N"] - obs["F_max_N"]) < 1e-4, "F_max mismatch"
    assert abs(lbl["T_max_Nm"] - obs["T_max_Nm"]) < 1e-4, "T_max mismatch"
    assert abs(lbl["kappa_max"] - obs["kappa_max"]) < 1e-3, "kappa_max mismatch"

    bevel = startup_cut_face_diagnostics(geom, row["drive_pair"], row["delta_deg"])

    target_deg = float(task["target_fold_angle_deg"])
    mid_deg = 0.5 * target_deg

    # Find closest frames to 0, mid_deg, target_deg
    def pick_frame(tgt_angle: float) -> dict:
        idx = min(range(len(frames)), key=lambda i: abs(abs(float(frames[i]["angle_deg"])) - tgt_angle))
        return frames[idx]

    selected_frames = [
        ("Deployed", 0.0, pick_frame(0.0)),
        ("Mid-fold", mid_deg, pick_frame(mid_deg)),
        ("Folded", target_deg, pick_frame(target_deg)),
    ]

    built = geom.built
    init_joints = {k: [float(v[0]), float(v[1])] for k, v in built["initial_joints"].items()}
    # Map each joint index to its owner bodies for transforming joints cleanly
    joint_names = sorted(init_joints.keys(), key=lambda s: int(s[1:]))
    joint_body_map = {}
    for m in built["members"]:
        owner = m["owner"]
        for pt_name in m.get("ports", []):
            if pt_name not in joint_body_map or owner == "G":
                joint_body_map[pt_name] = owner

    def transform_pt(pt: list[float], pose: tuple) -> list[float]:
        R, t = pose
        p = np.asarray(R, dtype=float) @ np.asarray(pt, dtype=float) + np.asarray(t, dtype=float)
        return [float(p[0]), float(p[1])]

    extracted_frames = []
    for stage_name, nominal_deg, fr in selected_frames:
        poses = fr["poses"]
        # Transform members (pure link segments)
        members_out = []
        for m in built["members"]:
            owner = m["owner"]
            pose = poses[owner]
            pts_w = [transform_pt(pt, pose) for pt in m["points"]]
            members_out.append(
                {
                    "id": m["id"],
                    "owner": owner,
                    "ports": m.get("ports", []),
                    "points": pts_w,
                }
            )
        # Transform skins
        skins_out = []
        for s in built["skins"]:
            owner = s["owner"]
            pose = poses[owner]
            pts_w = [transform_pt(pt, pose) for pt in s["points"]]
            skins_out.append({"id": s["id"], "owner": owner, "points": pts_w})
        # Transform rays (extend 180 mm along ray direction for clean plotting)
        rays_out = []
        for ry in built["rays"]:
            owner = ry["owner"]
            R, t = poses[owner]
            orig = transform_pt(ry["origin"], (R, t))
            d_vec = np.asarray(R, dtype=float) @ np.asarray(ry["direction"], dtype=float)
            end = [float(orig[0] + 200.0 * d_vec[0]), float(orig[1] + 200.0 * d_vec[1])]
            rays_out.append({"id": ry["id"], "owner": owner, "origin": orig, "end": end})
        # Transform joints
        joints_w = {}
        for jn in joint_names:
            owner = joint_body_map[jn]
            joints_w[jn] = transform_pt(init_joints[jn], poses[owner])

        extracted_frames.append(
            {
                "stage": stage_name,
                "nominal_angle_deg": nominal_deg,
                "actual_angle_deg": float(abs(fr["angle_deg"])),
                "signed_angle_deg": float(fr["angle_deg"]),
                "closure_residual_mm": float(fr.get("closure_residual_mm", 0.0)),
                "members": members_out,
                "skins": skins_out,
                "rays": rays_out,
                "joints": joints_w,
            }
        )

    # Identify ground mounts, wing mounts, and drive joint
    ground_joints = [mt["joint"] for mt in built["mounts"] if mt["owner"] == "G"]
    wing_joints = [mt["joint"] for mt in built["mounts"] if mt["owner"] == "W"]
    # Drive joint is the joint connecting drive_pair[0] and drive_pair[1]
    drive_set = set(row["drive_pair"])
    drive_joint = None
    for idx, pair in enumerate(row["pairs"]):
        if set(pair) == drive_set:
            drive_joint = f"J{idx + 1}"
            break

    # Serialize bevel diagnostics cleanly
    def clean_obj(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, dict):
            return {str(k): clean_obj(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean_obj(x) for x in o]
        return o

    return {
        "design_tag": design_tag,
        "run_key": [run_data["track"], run_data["arm"], run_data["seed"], *run_data["task"]],
        "arm": run_data["arm"],
        "seed": run_data["seed"],
        "task": run_data["task"],
        "aircraft": clean_obj(task["aircraft"]),
        "family": obs["family"],
        "body_count": row["body_count"],
        "joint_count": row["joint_count"],
        "role_id": obs["role"],
        "candidate_id": obs["candidate_id"],
        "candidate_source": obs["candidate_source"],
        "bodies": row["bodies"],
        "joint_pairs": row["pairs"],
        "drive_pair": row["drive_pair"],
        "drive_joint": drive_joint,
        "delta_deg": float(row["delta_deg"]),
        "ground_joints": ground_joints,
        "wing_joints": wing_joints,
        "cut": clean_obj(row["cut"]),
        "mechanics": {
            "F_max_N": float(lbl["F_max_N"]),
            "T_max_Nm": float(lbl["T_max_Nm"]),
            "kappa_max": float(lbl["kappa_max"]),
            "D_lug_max_mm": float(obs.get("D_lug_max_mm", 0.0)),
            "dense_frame_count": len(frames),
            "reducible": bool(obs.get("reducible", False)),
        },
        "bevel_diagnostics": clean_obj(bevel),
        "frames": extracted_frames,
    }


def manuscript_data():
    tracks = blind_rows()
    main = {**main_rows(), **tracks[1]}
    receipts = {r["record"]: r["data"] for r in records("offline_receipts")}
    stage4 = {"tracks": {str(k): compare(rows) for k, rows in tracks.items()}}
    stage2 = deepcopy(receipts["stage2_validation"])
    recalculated, _ = prediction()
    for seed, stats in recalculated.items():
        for output, field in (("classification_a", "pre"), ("classification_b", "post"),
                              ("failed_cost_mae_log_s", "failed_cost_mae_log_s"),
                              ("flow_order", "flow_order"), ("gate", "gate")):
            stage2["results"][seed][output] = stats[field]
    table1, curves = extract_table1(main, stage4)
    table2 = projection_table()
    table3 = extract_table3_and_tradeoff_curves(stage2, validation_replay(stage2))
    examples = {}
    for tag, task, cid in (("design_a", [150, 320], "5631334d"), ("design_b", [150, 260], "0d0281a8")):
        row = next(r for r in tracks[1]["reachability_flow"] if r["task"] == task and r["seed"] == 42)
        examples[tag] = extract_design_kinematics(row, cid, tag)
    return {"table1": table1, "fig3_discovery_curves": curves, "table2": table2, "table3": table3,
            "table4": extract_table4(stage4, tracks[1], tracks[2]),
            "table5": extract_table5(main, tracks[2]),
            "fig4_data": extract_fig4_data(main, receipts["oracle_pool_replay"], table2),
            "fig8_mechanisms": examples}
