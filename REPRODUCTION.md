# Evidence and manuscript mapping

## Online run counts and comparison windows

The primary archive contains 180 unique runs. It includes 108 original online runs for nine arms, 12 Neural-Init + Physics runs, and 60 blind runs. Twelve earlier Physics-Only runs are included separately for the main benchmark. The paper's original-task table has **13 arms × 12 runs**. Eleven use the original and historical groups and two use the first 24 blind runs. The first blind track reports four methods × 12 runs, with its two controls drawn from the same original-task records. The locked track has four methods × 9 fresh runs. The blinded pairwise pooled tests use 21 matched task and seed keys per comparison.

| File under `data/evidence/` | Contents |
|---|---|
| `main_online.jsonl.gz` | 108 native run ledgers with observations, candidate IDs, operations, and timing |
| `neural_initialization.jsonl.gz` | 12 Neural-Init + Physics controls |
| `historical_physics.jsonl.gz` | 12 earlier Physics-Only rows with a canonical public arm name |
| `blind_online.jsonl.gz` | 24 original-task adaptive runs and 36 locked-task blind runs |
| `offline_candidates.jsonl.gz` | Per-parent and per-proposal projection, critic ranking, inference-step, repair-input and counterfactual diagnostics, plus the archived aggregate progress-routing sweep |
| `predictor_labels.jsonl.gz` | 57 source-disjoint streams containing measured before/after labels and exact candidate features |
| `replay_timings.jsonl.gz` | 14 original validation timing sidecars bound to their corresponding collection digests |
| `offline_receipts.jsonl.gz` | Oracle candidate pools, measured latency and calibration receipts, and sealed cross-checks |
| `critic/`, `generator_*.npz`, `archived_flow/` | Frozen critic tensors, generator training and tuning tensors, and inherited flow training inputs |

Each archived JSON envelope includes the SHA-256 of the original input, where available. Compact serialization and terminology cleanup can change the derivative's hash. Task keys, candidate IDs, order, measured values, and pairing fields are preserved. The packaged atlas has 134 topologies. Outcome-predictor fitting uses 95 development topologies and fixed validation uses 20. Two other topologies belong to the archive's validation split, and 17 are reserved for online testing. Seed keys are 42, 1024, and 2025. The initial four blind task geometries are 120°/320 mm, 140°/260 mm, 150°/260 mm, and 150°/320 mm. The second track uses 125°/290 mm, 145°/280 mm, and 155°/300 mm.

The 300 s budget includes qualifications at or before 300 search seconds and excludes structural-audit time from the search clock. The 500-scan window includes qualifications at or before 500 coarse evaluations. The intersection requires both conditions. In `main_table.csv`, the `window` column encodes the 300 s budget (`w1`) and the 500-scan window (`w2`). A qualification requires the frozen dense validity and non-reducibility criteria. The report distinguishes the number of qualifications, per-run topology counts summed across runs, and the union of topology IDs. TTFS is right-censored for runs without a qualification in the stated window. Measured refinement time is reported directly for instrumented runs and from position-controlled operation spans for historical controls.

In Always-Flow and Reachability-Flow, “Flow” refers to the failure-conditioned CVAE repair workflow. CFM is the conditional flow matching baseline.

## Prediction inputs and decision policy

`runtime.geometry_features` defines a common 11-component vector in stored order. It contains normalized target angle and cavity height, body and joint counts, input stroke, cut offset and slope, all-pair joint-distance minimum/mean/maximum, and installation slack. The pre-scan vector `a` begins with the parent's clear-angle fraction, followed by the parent and proposal geometry vectors, the action norm, the largest absolute action coordinate, and an unchanged indicator. A pool candidate's own scan never enters this vector. Its observed label is positive if the direct evaluation or subsequent permitted measured continuation qualified.

The post-coarse vector `b` starts with the incumbent's geometry and appends clear-angle fraction, normalized frame count, witness flag, normalized bracket width, contact/unresolved/boundary flags, and a flow-source flag. The last four entries summarize the pre-scan pool probabilities with their maximum, top-three mean, standard deviation, and pool size divided by 24. Local rows have four zeros. The label comes from the measured continuation and its required dense verification and reduction audit. The negative-only cost target is `log1p(refine_s)`. `events`, `direct`, `full`, and `medium` preserve measured outcomes and clocks. Missing medium observations remain missing.

The split is in `data/reachability_split.json`. Training estimates pool features and Platt probabilities using three topology-grouped folds entirely inside the 95 training topologies. `checkpoints/reachability_weights.json` preserves feature normalization, predictor tensors and Platt slope/intercept for each seed. The deployed policy uses seed 42 for every online run and the thresholds in `checkpoints/frozen_policy.json`. It allocates full, reduced, or skipped continuation with the archived exploration rule. A coarse-pass candidate always receives the mandatory dense check before further gating.

## Manuscript sources

| Item | Reproduction input and transformation |
|---|---|
| Table 1 / Figure 3 | 13 original-task arms from run observations. Recalculate counts and coverage for the 300 s budget and the 500-scan window, along with censored TTFS, Friedman tests, and discovery curves. |
| Table 2 / Figure 4a | Four projection methods × 576 proposals per method. Recalculate residual quantiles, emitted and proposal denominators, engineering tolerance, and the staged failure breakdown. |
| Table 3 / Figure 5 | Validation outcome labels with frozen predictor probabilities, topology-clustered intervals, timing sidecars and fixed-window policy replay. Measured latency remains an archived observation. |
| Table 4 / Figure 6 | Raw paired blind observations and operation clocks. Recompute track totals, 21-pair Wilcoxon and exact sign-flip tests, refinement timing and released-budget measures. |
| Table 5 / Figure 7 | Qualified candidate mechanics under the 300 s budget. Recalculate distributions and best-of-run on common solved keys. |
| Figure 1 | Installation domains and deployed geometry from the first mechanism in Figure 8. |
| Figure 2 | Diagram of the frozen runtime path and decision locations. |
| Figure 4b–c | Recorded oracle candidate pools and per-operation search-clock ledger. |
| Figure 8 | Two exact archived candidate IDs. Reconstruct from their stored target guides, trace three poses, and check sealed mechanical values. |

The metrics entrypoint also emits a 13-arm paired analysis with Wilcoxon–Holm, crossed task/seed bootstrap intervals, Mann–Whitney U and Cliff's delta. The two pooled comparisons preserve the exact paired-test convention. The commands in the README write plot inputs to `outputs/metrics/` and figures to `outputs/figures/`.
