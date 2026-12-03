"""Recompute the manuscript endpoints from observations, labels, and timing records."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from folding_mechanism.paths import CHECKPOINTS_DIR
from folding_mechanism.reachability.helpers import read_json, write_json
from folding_mechanism.reachability.models import (
    Predictor, data_a, data_b, fill_pool_features, flow_metrics, gate_metrics, metrics, real_records,
)
from folding_mechanism.reachability.runner import MECHANICS, PAIRS, compare
from .evidence import blind_rows, main_rows, records, run_key
from .stats import bootstrap_paired, event, km, mechanics_test, paired_test

WINDOWS = {"w1": ("search_seconds", 300), "w2": ("coarse_sims", 500)}


def qualified(row, window):
    return [o for o in row["observations"] if o["qualifies"]
            and all(o[field] <= limit for field, limit in window)]


def window_counts(rows, window):
    hits = [qualified(row, window) for row in rows]
    roles = [{o["role"] for o in run} for run in hits]
    return {"q": sum(map(len, hits)), "sumu": sum(map(len, roles)),
            "unionu": len(set().union(*roles)), "hit_runs": sum(map(bool, hits))}


def first_at(row, field, limit):
    times = [o[field] for o in qualified(row, ((field, limit),))]
    return {field: min(times) if times else min(row[field], limit), "event": bool(times)}


def online_tables(groups):
    windows = {key: (window,) for key, window in WINDOWS.items()}
    windows.update(intersection=tuple(WINDOWS.values()), completion=())
    out = {}
    for window, limits in windows.items():
        out[window] = {arm: window_counts(rows, limits) for arm, rows in groups.items()}
    for arm, rows in groups.items():
        out["w1"][arm]["ttfs"] = km([first_at(r, *WINDOWS["w1"]) for r in rows], "search_seconds")
        out["w2"][arm]["ttfs"] = km([first_at(r, *WINDOWS["w2"]) for r in rows], "coarse_sims")
        out["completion"][arm]["ttfs"] = {field: km([event(r) for r in rows], field)
                                            for field in ("seconds", "evaluations")}
    return out


def main_tests(groups):
    results = {}
    for window, limit in WINDOWS.items():
        trials = {arm: {run_key(r): qualified(r, (limit,)) for r in rows} for arm, rows in groups.items()}
        results[window] = {
            "qualification": paired_test({arm: {k: len(rows) for k, rows in runs.items()}
                                          for arm, runs in trials.items()}),
            "topology_coverage": paired_test({arm: {k: len({o["role"] for o in rows}) for k, rows in runs.items()}
                                             for arm, runs in trials.items()}),
        }
    return results


def paired_blind(tracks):
    report = {}
    for adaptive, baseline in PAIRS.items():
        rows = {}
        for key in (adaptive, baseline):
            data = [row for groups in tracks.values() for row in groups[key]]
            rows[key] = {run_key(r): len(qualified(r, (WINDOWS["w1"],))) for r in data}
        keys = sorted(rows[adaptive])
        if set(keys) != set(rows[baseline]):
            raise ValueError("pooled blind pair keys do not match")
        delta = np.array([rows[adaptive][k] - rows[baseline][k] for k in keys])
        observed = abs(delta.sum())
        differences = delta[delta != 0]
        # Sign flips give the exact paired null distribution for the mean difference.
        null = Counter({0: 1})
        for value in map(int, differences):
            updated = Counter()
            for total, repetitions in null.items():
                updated[total + value] += repetitions
                updated[total - value] += repetitions
            null = updated
        report[adaptive] = {
            "control": baseline, "n": len(keys), "pair_keys": keys, "deltas": delta.tolist(),
            "difference": int(delta.sum()), "mean_difference": float(delta.mean()),
            "wilcoxon_p": float(wilcoxon(differences, method="exact").pvalue) if len(differences) else 1.,
            "sign_flip_p": sum(n for total, n in null.items() if abs(total) >= observed) / sum(null.values()),
            "crossed_task_seed_ci": bootstrap_paired(delta, keys),
        }
    return report


def mechanical(groups):
    matched = set.intersection(*[{run_key(r) for r in rows if qualified(r, (WINDOWS["w1"],))}
                                 for rows in groups.values()])
    report = {"common_solved_keys": sorted(matched)}
    for metric in MECHANICS:
        measured = {arm: {run_key(row): [o[metric] for o in qualified(row, (WINDOWS["w1"],))
                                       if o.get(metric) is not None] for row in rows}
                    for arm, rows in groups.items()}
        measured_all = {arm: [v for values in by_key.values() for v in values]
                        for arm, by_key in measured.items()}
        measured_best = {arm: [min(by_key[key]) for key in sorted(matched) if by_key[key]]
                         for arm, by_key in measured.items()}

        def summarize(values):
            return {arm: {"n": len(v), "median": float(np.median(v)) if v else None,
                          "best": min(v, default=None)} for arm, v in values.items()}

        report[metric] = {"designs": summarize(measured_all), "best_of_common_run": summarize(measured_best),
                          "candidate_distribution_tests": mechanics_test(measured_all)}
    return report


def projection():
    result = {}
    for envelope in records("offline_candidates"):
        name = envelope["record"]
        if not name.startswith("projection-"):
            continue
        rows = [row for parent in envelope["data"]["parents"] for row in parent["trials"]]
        post = [row["post_residual_mm"] for row in rows if row["post_residual_mm"] is not None]
        n = len(rows)
        result[name.removeprefix("projection-")] = {
            "proposals": n, "post_residual_n": len(post),
            "post_residual_mm": dict(zip(("p50", "p95", "p99", "max"),
                                         np.quantile(post, [.5, .95, .99, 1]).tolist())) if post else {},
            "passes_1e-3_mm_per_proposal": sum(x < 1e-3 for x in post)/n,
            "passes_1e-3_mm_among_reported": sum(x < 1e-3 for x in post)/len(post) if post else None,
            "output_rate": sum(x["output"] for x in rows)/n,
            "full_stroke_rate": sum(x["stroke_complete"] for x in rows)/n,
            "qualification_rate": sum(x["qualified"] for x in rows)/n,
            "outcomes": dict(Counter(x["failure_category"] or "unclassified" for x in rows)),
        }
    return result


def offline_proposals():
    result = {}
    for envelope in records("offline_candidates"):
        name = envelope["record"]
        parents = envelope["data"]["parents"]
        if not isinstance(parents, list):
            continue
        proposals = [trial for parent in parents for trial in parent["trials"]]
        best = [max(t["delta_ratio"] for t in p["trials"]) for p in parents]
        n = len(proposals)
        result[name] = {
            "parents": len(parents), "proposals": n,
            "strict_projection_rate": sum(r["strict_closure"] for r in proposals)/n,
            "mean_progress_delta": float(np.mean([r["delta_ratio"] for r in proposals])),
            "mean_best_parent_progress_delta": float(np.mean(best)),
            "improvement_rate": sum(r["delta_ratio"] > 0 for r in proposals)/n,
            "full_stroke_rate": sum(r["stroke_complete"] for r in proposals)/n,
            "qualification_rate": sum(r["qualified"] for r in proposals)/n,
        }
    return result


def prediction():
    validation = [item["data"] for item in records("predictor_labels")
                  if item["data"]["split"] == "validation"]
    weight_sets = read_json(CHECKPOINTS_DIR / "reachability_weights.json")
    pools, _ = real_records(validation)
    a, y = data_a(pools)
    results = {}
    curves = {}
    for seed, weights in weight_sets.items():
        pre, post = (Predictor(weights[k]) for k in ("pre", "post"))
        fill_pool_features(pools, pre)
        _, gates = real_records(validation)
        x, z, seconds = data_b(gates)
        scores = post(x)
        results[seed] = {"pre": metrics(y, pre(a)), "post": metrics(z, scores),
                         "gate": gate_metrics(gates, post), "flow_order": flow_metrics(pools, pre),
                         "failed_cost_mae_log_s": float(np.mean(np.abs(
                             Predictor(weights["cost"])(x[z == 0])-np.log1p(seconds[z == 0]))))}
        curves[seed] = {"pre": [y.tolist(), pre(a).tolist()], "post": [z.tolist(), scores.tolist()]}
    return results, curves


def table_csv(path, groups):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["method", "window", "qualified", "summed_run_coverage", "union_coverage", "hit_runs"])
        for window in ("w1", "w2", "intersection", "completion"):
            for method, v in groups[window].items():
                writer.writerow([method, window, *(v[k] for k in ("q", "sumu", "unionu", "hit_runs"))])


def recompute(destination: Path):
    main = main_rows()
    tracks = blind_rows()
    track_one = {**main, **{k: v for k, v in tracks[1].items() if k in PAIRS}}
    if len(main) != 11 or len(track_one) != 13 or any(len(v) != 12 for v in track_one.values()):
        raise ValueError("the primary 13-arm table is incomplete")
    counts = online_tables(track_one)
    predictor, _ = prediction()
    report = {"main_table": counts, "main_tests": main_tests(track_one), "projection": projection(),
              "offline_proposals": offline_proposals(), "prediction": predictor,
              "blind_tracks": {str(k): compare(v) for k, v in tracks.items()},
              "pooled_blind_pairs": paired_blind(tracks),
              "mechanics": {"track_1": mechanical(tracks[1]), "track_2": mechanical(tracks[2]),
                            "main": mechanical(track_one)}}
    destination.mkdir(parents=True, exist_ok=True)
    table_csv(destination / "main_table.csv", counts)
    write_json(destination / "recomputed_statistics.json", report)
    return report
