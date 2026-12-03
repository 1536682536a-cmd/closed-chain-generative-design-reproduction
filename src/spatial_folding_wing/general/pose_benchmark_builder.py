"""Leakage-resistant selection helpers for multi-search pose benchmarks."""

from __future__ import annotations

import hashlib
import json
import re
from math import isfinite
from typing import Any

import numpy as np

from .dimension_surrogate import DimensionCoordinateSpec, encode_dimension_coordinates
from .region_gnn_surrogate import task_sdf_channels

SCORE_FIELDS = (
    "invalid",
    "motion_screen_unavailable",
    "closure_failure_count",
    "initial_entity_failure",
    "jacobian_near_singular_count",
    "wing_violation_count",
    "entity_violation_count",
    "maximum_closure_residual",
    "total_initial_link_length",
)


def audit_coarse_search_ledger_qualification(
    experiment: dict[str, Any],
    *,
    minimum_task_family_count: int = 5,
    minimum_search_seed_count: int = 3,
    minimum_topology_count: int = 2,
    minimum_candidates_per_topology: int = 2,
    required_candidate_generation_policy: str = "STRATIFIED_MAXIMIN_V1",
    maximum_candidates_per_ledger: int = 3,
) -> dict[str, Any]:
    """Audit whether a multi-search ledger is eligible *before dense replay*.

    This gate only inspects run/case/topology metadata and ``candidate_ledger``
    coarse scores.  It deliberately never reads ``detailed_records`` or any
    dense pose labels.  A passing result means that the source ledger is
    structurally suitable for a predeclared benchmark; it does not establish
    model performance, non-degenerate dense labels, or continuous safety.
    """

    requirements = {
        "minimum_task_family_count": minimum_task_family_count,
        "minimum_search_seed_count": minimum_search_seed_count,
        "minimum_topology_count": minimum_topology_count,
        "minimum_candidates_per_topology": minimum_candidates_per_topology,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in requirements.values()
    ):
        raise ValueError("qualification minimums must be positive integers")
    if not isinstance(required_candidate_generation_policy, str) or not required_candidate_generation_policy:
        raise ValueError("required candidate generation policy must be non-empty")
    if (
        isinstance(maximum_candidates_per_ledger, bool)
        or not isinstance(maximum_candidates_per_ledger, int)
        or not 1 <= maximum_candidates_per_ledger <= 5
    ):
        raise ValueError("maximum candidates per ledger must be an integer in [1, 5]")

    failures: list[str] = []
    runs = experiment.get("runs") if isinstance(experiment, dict) else None
    if not isinstance(runs, list) or not runs:
        failures.append("MISSING_RUNS")
        runs = []
    seeds: list[int] = []
    task_keys: set[tuple[str, str]] = set()
    task_ids: set[str] = set()
    task_hashes_by_id: dict[str, set[str]] = {}
    topology_ids: set[str] = set()
    ledger_record_by_id: dict[str, dict[str, Any]] = {}
    seen_ledger_ids: set[str] = set()
    policy_values: set[str] = set()
    generation_hashes: set[str] = set()
    case_identity_seen: set[str] = set()
    provenance_failures = 0
    dense_field_failures = 0

    for run in runs:
        if not isinstance(run, dict):
            failures.append("RUN_NOT_OBJECT")
            continue
        try:
            seed = int(run["base_random_seed"])
        except (KeyError, TypeError, ValueError):
            failures.append("MISSING_BASE_RANDOM_SEED")
            continue
        seeds.append(seed)
        result = run.get("result")
        cases = result.get("cases") if isinstance(result, dict) else None
        if not isinstance(cases, list) or not cases:
            failures.append(f"SEED_{seed}_MISSING_CASES")
            continue
        for case in cases:
            if not isinstance(case, dict):
                failures.append(f"SEED_{seed}_CASE_NOT_OBJECT")
                continue
            task_id = str(case.get("task_id", ""))
            task_hash = str(case.get("task_sha256", ""))
            if not task_id or not task_hash:
                failures.append(f"SEED_{seed}_CASE_IDENTITY_MISSING")
                continue
            task_ids.add(task_id)
            task_keys.add((task_id, task_hash))
            task_hashes_by_id.setdefault(task_id, set()).add(task_hash)
            if len(task_hashes_by_id[task_id]) > 1:
                failures.append(f"{task_id}:INCONSISTENT_TASK_HASH")
            ledger_id = f"{task_id}:base-seed-{seed}:case-sha256-{task_hash}"
            if ledger_id in case_identity_seen:
                failures.append(f"{ledger_id}:DUPLICATE_INDEPENDENT_SEARCH_LEDGER")
            case_identity_seen.add(ledger_id)
            ledger_record = ledger_record_by_id.setdefault(
                ledger_id,
                {
                    "search_ledger_id": ledger_id,
                    "base_random_seed": seed,
                    "task_id": task_id,
                    "task_sha256": task_hash,
                    "topology_ids": [],
                    "candidate_counts": {},
                },
            )
            search = case.get("search")
            topologies = search.get("topology_results") if isinstance(search, dict) else None
            if not isinstance(topologies, list) or not topologies:
                failures.append(f"{task_id}:MISSING_TOPOLOGY_RESULTS")
                continue
            for topology in topologies:
                if not isinstance(topology, dict):
                    failures.append(f"{task_id}:TOPOLOGY_NOT_OBJECT")
                    continue
                topology_id = str(topology.get("topology_id", ""))
                if not topology_id:
                    failures.append(f"{task_id}:TOPOLOGY_ID_MISSING")
                    continue
                topology_ids.add(topology_id)
                if topology_id in ledger_record["candidate_counts"]:
                    failures.append(f"{ledger_id}:{topology_id}:DUPLICATE_TOPOLOGY")
                policy = topology.get("candidate_generation_policy")
                if isinstance(policy, str):
                    policy_values.add(policy)
                if policy != required_candidate_generation_policy:
                    failures.append(f"{task_id}:{topology_id}:UNEXPECTED_GENERATION_POLICY")
                generation_hash = topology.get("candidate_generation_hash")
                if isinstance(generation_hash, str):
                    generation_hashes.add(generation_hash)
                else:
                    failures.append(f"{task_id}:{topology_id}:MISSING_GENERATION_HASH")
                provenance = topology.get("candidate_generation_provenance")
                if not isinstance(provenance, dict) or (
                    provenance.get("dense_labels_used") is not False
                    or provenance.get("posterior_screen_used") is not False
                ):
                    provenance_failures += 1
                    failures.append(f"{task_id}:{topology_id}:COARSE_ONLY_PROVENANCE_FAILED")
                candidates = topology.get("candidate_ledger")
                if not isinstance(candidates, list) or len(candidates) < minimum_candidates_per_topology:
                    failures.append(f"{task_id}:{topology_id}:INSUFFICIENT_CANDIDATE_LEDGER")
                    candidates = []
                ledger_record["topology_ids"].append(topology_id)
                ledger_record["candidate_counts"][topology_id] = len(candidates)
                for candidate in candidates:
                    if not isinstance(candidate, dict):
                        failures.append(f"{task_id}:{topology_id}:CANDIDATE_NOT_OBJECT")
                        continue
                    if any(
                        forbidden in candidate
                        for forbidden in ("pose_ledger", "dense_validation", "dense_pose_labels")
                    ):
                        dense_field_failures += 1
                        failures.append(f"{task_id}:{topology_id}:DENSE_FIELD_IN_SELECTION_SOURCE")
                    score = candidate.get("score")
                    if not isinstance(score, dict):
                        failures.append(f"{task_id}:{topology_id}:COARSE_SCORE_MISSING")
            seen_ledger_ids.update(ledger_record_by_id)

    if len(set(seeds)) != len(seeds):
        failures.append("DUPLICATE_SEARCH_SEED")
    if len(task_ids) < minimum_task_family_count:
        failures.append("INSUFFICIENT_TASK_FAMILIES")
    if len(set(seeds)) < minimum_search_seed_count:
        failures.append("INSUFFICIENT_SEARCH_SEEDS")
    if len(topology_ids) < minimum_topology_count:
        failures.append("INSUFFICIENT_TOPOLOGY_COVERAGE")
    if len(seen_ledger_ids) < 3:
        failures.append("INSUFFICIENT_INDEPENDENT_SEARCH_LEDGERS")
    if len(policy_values) > 1:
        failures.append("MIXED_GENERATION_POLICIES")
    if len(generation_hashes) != 1:
        failures.append("GENERATION_HASH_NOT_UNIQUE")

    selection_preview_count = 0
    if not failures:
        try:
            selection_preview_count = len(
                select_stratified_search_candidates(
                    experiment,
                    maximum_candidates_per_ledger=maximum_candidates_per_ledger,
                )
            )
        except (KeyError, TypeError, ValueError):
            failures.append("COARSE_SELECTOR_PREVIEW_FAILED")

    unique_failures = tuple(dict.fromkeys(failures))
    return {
        "schema_version": "coarse-search-ledger-qualification.v1",
        "verdict": "PASS_COARSE_ONLY" if not unique_failures else "FAIL_COARSE_ONLY",
        "requirements": requirements,
        "required_candidate_generation_policy": required_candidate_generation_policy,
        "maximum_candidates_per_ledger": maximum_candidates_per_ledger,
        "task_family_count": len(task_ids),
        "task_identity_count": len(task_keys),
        "search_seed_count": len(set(seeds)),
        "topology_count": len(topology_ids),
        "independent_search_ledger_count": len(seen_ledger_ids),
        "generation_policy_values": sorted(policy_values),
        "generation_hash_count": len(generation_hashes),
        "selection_preview_count": selection_preview_count,
        "ledger_records": [
            {
                **row,
                "topology_ids": sorted(row["topology_ids"]),
                "candidate_counts": {
                    key: row["candidate_counts"][key]
                    for key in sorted(row["candidate_counts"])
                },
            }
            for row in sorted(
                ledger_record_by_id.values(),
                key=lambda item: item["search_ledger_id"],
            )
        ],
        "failure_codes": list(unique_failures),
        "selection_reads_dense_pose_labels": False,
        "dense_labels_used_for_qualification": False,
        "posterior_screen_used_for_qualification": False,
        "continuous_safety": "NOT_PROVEN",
        "evidence_scope": "COARSE_SEARCH_METADATA_AND_CANDIDATE_LEDGER_ONLY",
        "provenance_failure_count": provenance_failures,
        "dense_field_failure_count": dense_field_failures,
    }


def audit_pose_benchmark_degeneracy(
    ledger: dict[str, Any],
    *,
    danger_threshold: float = 0.5,
    minimum_dangerous_fraction: float = 0.05,
    maximum_dangerous_fraction: float = 0.95,
) -> dict[str, Any]:
    """Describe whether finite pose labels can separate sampling methods.

    This is a descriptive pre-registration gate.  It never changes candidate
    inclusion and never selects a threshold from the pose labels.
    """
    if not all(isfinite(float(value)) for value in (
        danger_threshold, minimum_dangerous_fraction, maximum_dangerous_fraction
    )):
        raise ValueError("degeneracy thresholds must be finite")
    if not 0.0 <= danger_threshold or not 0.0 <= minimum_dangerous_fraction:
        raise ValueError("degeneracy thresholds must be non-negative")
    if maximum_dangerous_fraction > 1.0 or minimum_dangerous_fraction > maximum_dangerous_fraction:
        raise ValueError("degeneracy fraction bounds are invalid")
    candidates = ledger.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("ledger needs at least one candidate")
    records = []
    for candidate in candidates:
        rows = candidate.get("pose_ledger")
        if not isinstance(rows, list) or not rows:
            raise ValueError("candidate pose ledger must be non-empty")
        dangerous = [
            float(row["minimum_entity_gap"]) <= danger_threshold for row in rows
        ]
        if not all(isfinite(float(row["minimum_entity_gap"])) for row in rows):
            raise ValueError("pose labels must be finite")
        fraction = sum(dangerous) / len(dangerous)
        event_count = sum(
            current and (index == 0 or not dangerous[index - 1])
            for index, current in enumerate(dangerous)
        )
        records.append({
            "candidate_id": str(candidate.get("candidate_id", "")),
            "search_ledger_id": str(candidate.get("search_ledger_id", "")),
            "pose_count": len(rows),
            "dangerous_pose_count": sum(dangerous),
            "dangerous_fraction": fraction,
            "dangerous_event_count": event_count,
            "eligible_for_non_degenerate_comparison": (
                minimum_dangerous_fraction <= fraction <= maximum_dangerous_fraction
            ),
        })
    eligible = sum(item["eligible_for_non_degenerate_comparison"] for item in records)
    return {
        "schema_version": "pose-benchmark-degeneracy-audit.v1",
        "danger_threshold": danger_threshold,
        "eligibility_fraction_bounds": [minimum_dangerous_fraction, maximum_dangerous_fraction],
        "candidate_count": len(records),
        "eligible_candidate_count": eligible,
        "eligible_candidate_fraction": eligible / len(records),
        "all_candidates_eligible": eligible == len(records),
        "records": records,
        "labels_used_for_candidate_selection": False,
        "continuous_safety": "NOT_PROVEN",
    }


def select_independent_search_candidates(
    experiment: dict[str, Any],
    *,
    run_start: int = 0,
    run_limit: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Freeze one lexicographic candidate per task and base search seed.

    Selection consumes only the coarse search ledger.  Dense pose labels do
    not exist at this boundary and therefore cannot influence inclusion.
    """

    if isinstance(run_start, bool) or not isinstance(run_start, int) or run_start < 0:
        raise ValueError("run start must be a non-negative integer")
    if run_limit is not None and (
        isinstance(run_limit, bool) or not isinstance(run_limit, int) or run_limit < 1
    ):
        raise ValueError("run limit must be a positive integer")
    runs = experiment.get("runs", ())[run_start:]
    if run_limit is not None:
        runs = runs[:run_limit]
    selected = []
    identities: set[str] = set()
    for run in runs:
        base_seed = int(run["base_random_seed"])
        for case in run["result"]["cases"]:
            task_id = str(case["task_id"])
            task_hash = str(case["task_sha256"])
            search_ledger_id = (
                f"{task_id}:base-seed-{base_seed}:case-sha256-{task_hash}"
            )
            if search_ledger_id in identities:
                raise ValueError("duplicate independent search ledger identity")
            identities.add(search_ledger_id)
            choices = [
                (topology, candidate)
                for topology in case["search"]["topology_results"]
                for candidate in topology["candidate_ledger"]
            ]
            if not choices:
                raise ValueError("independent search ledger has no candidates")
            topology, candidate = min(choices, key=_candidate_sort_key)
            selected.append(
                {
                    "base_random_seed": base_seed,
                    "task_id": task_id,
                    "task_sha256": task_hash,
                    "search_ledger_id": search_ledger_id,
                    "topology_result": topology,
                    "candidate": candidate,
                    "selection_rule": (
                        "LEXICOGRAPHIC_BEST_RECORDED_DIMENSION_CANDIDATE"
                    ),
                    "selection_reads_dense_pose_labels": False,
                }
            )
    if len(selected) < 3:
        raise ValueError("at least three independent search ledgers are required")
    return tuple(
        sorted(
            selected,
            key=lambda row: (
                int(row["base_random_seed"]),
                str(row["task_id"]),
                str(row["search_ledger_id"]),
            ),
        )
    )


def select_stratified_search_candidates(
    experiment: dict[str, Any],
    *,
    run_start: int = 0,
    run_limit: int | None = None,
    maximum_candidates_per_ledger: int = 3,
    coarse_clearance_threshold: float = 0.5,
) -> tuple[dict[str, Any], ...]:
    """Freeze coarse-risk strata before any dense pose replay.

    The strata are deliberately defined only from recorded coarse-search
    fields: the lexicographic best candidate, the candidate closest to a
    predeclared one-violation boundary, and (when available) the best
    candidate from a topology different from the best candidate.  Missing
    strata are omitted deterministically; no dense pose label is read.
    """
    if (
        isinstance(maximum_candidates_per_ledger, bool)
        or not isinstance(maximum_candidates_per_ledger, int)
        or not 1 <= maximum_candidates_per_ledger <= 5
    ):
        raise ValueError("maximum candidates per ledger must be an integer in [1, 5]")
    if not isfinite(float(coarse_clearance_threshold)):
        raise ValueError("coarse clearance threshold must be finite")
    if isinstance(run_start, bool) or not isinstance(run_start, int) or run_start < 0:
        raise ValueError("run start must be a non-negative integer")
    if run_limit is not None and (
        isinstance(run_limit, bool) or not isinstance(run_limit, int) or run_limit < 1
    ):
        raise ValueError("run limit must be a positive integer")
    # Reuse the existing validation and independent-ledger window semantics.
    runs = experiment.get("runs", ())[run_start:]
    if run_limit is not None:
        runs = runs[:run_limit]
    selected: list[dict[str, Any]] = []
    identities: set[str] = set()
    for run in runs:
        base_seed = int(run["base_random_seed"])
        for case in run["result"]["cases"]:
            task_id = str(case["task_id"])
            task_hash = str(case["task_sha256"])
            ledger_id = f"{task_id}:base-seed-{base_seed}:case-sha256-{task_hash}"
            if ledger_id in identities:
                raise ValueError("duplicate independent search ledger identity")
            identities.add(ledger_id)
            choices = [
                (topology, candidate)
                for topology in case["search"]["topology_results"]
                for candidate in topology["candidate_ledger"]
            ]
            if not choices:
                raise ValueError("independent search ledger has no candidates")
            ordered = sorted(choices, key=_candidate_sort_key)
            best = ordered[0]
            strata: list[tuple[str, tuple[dict[str, Any], dict[str, Any]]]] = [
                ("COARSE_BEST", best)
            ]
            if maximum_candidates_per_ledger >= 2:
                has_clearance = any(
                    choice[1].get("coarse_minimum_gaps") for choice in ordered
                )
                boundary = min(
                    ordered,
                    key=(
                        (lambda choice: _coarse_boundary_key(
                            choice, coarse_clearance_threshold
                        ))
                        if has_clearance
                        else (lambda choice: (
                            abs(_coarse_violation_total(choice) - 1),
                            _coarse_risk_key(choice),
                            str(choice[0]["topology_id"]),
                            str(choice[1]["seed_id"]),
                        ))
                    ),
                )
                if not _same_candidate(boundary, best):
                    strata.append(("COARSE_NEAR_BOUNDARY", boundary))
            if maximum_candidates_per_ledger >= 3:
                diverse = min(
                    (
                        choice for choice in ordered
                        if str(choice[0]["topology_id"])
                        != str(best[0]["topology_id"])
                    ),
                    key=_candidate_sort_key,
                    default=None,
                )
                if diverse is not None and not any(
                    _same_candidate(diverse, choice) for _, choice in strata
                ):
                    strata.append(("COARSE_ALTERNATE_TOPOLOGY", diverse))
            if maximum_candidates_per_ledger >= 4:
                median = ordered[(len(ordered) - 1) // 2]
                if not any(_same_candidate(median, choice) for _, choice in strata):
                    strata.append(("COARSE_MEDIAN_RISK", median))
            if maximum_candidates_per_ledger >= 5:
                high_risk = ordered[-1]
                if not any(_same_candidate(high_risk, choice) for _, choice in strata):
                    strata.append(("COARSE_HIGH_RISK", high_risk))
            selection_config = {
                "algorithm": "PREDECLARED_COARSE_STRATIFIED_V2",
                "coarse_clearance_threshold": float(coarse_clearance_threshold),
                "maximum_candidates_per_ledger": maximum_candidates_per_ledger,
                "dense_labels_used": False,
            }
            selection_hash = hashlib.sha256(
                json.dumps(selection_config, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            for stratum, (topology, candidate) in strata[:maximum_candidates_per_ledger]:
                selected.append(
                    {
                        "base_random_seed": base_seed,
                        "task_id": task_id,
                        "task_sha256": task_hash,
                        "search_ledger_id": ledger_id,
                        "topology_result": topology,
                        "candidate": candidate,
                        "selection_rule": f"PREDECLARED_COARSE_STRATIFIED_{stratum}",
                        "selection_rule_hash": selection_hash,
                        "selection_config": selection_config,
                        "selection_reads_dense_pose_labels": False,
                        "coarse_stratum": stratum,
                    }
                )
    if len({row["search_ledger_id"] for row in selected}) < 3:
        raise ValueError("at least three independent search ledgers are required")
    return tuple(
        sorted(
            selected,
            key=lambda row: (
                int(row["base_random_seed"]),
                str(row["task_id"]),
                str(row["search_ledger_id"]),
                str(row["coarse_stratum"]),
                str(row["topology_result"]["topology_id"]),
                str(row["candidate"]["seed_id"]),
            ),
        )
    )


def build_pose_candidate_record(
    selection: dict[str, Any],
    task: dict[str, Any],
    dense: dict[str, Any],
    coordinate_spec: DimensionCoordinateSpec,
) -> dict[str, Any]:
    """Package one dense replay without upgrading its finite evidence scope."""

    topology = selection["topology_result"]
    candidate = selection["candidate"]
    topology_id = str(topology["topology_id"])
    match = re.fullmatch(r"PT-(\d+)R-.+", topology_id)
    if match is None:
        raise ValueError("topology ID does not expose joint count")
    channels = task_sdf_channels(task, resolution=24)
    region_summary = np.concatenate(
        (
            channels.mean(axis=(1, 2)),
            channels.std(axis=(1, 2)),
            channels.min(axis=(1, 2)),
            channels.max(axis=(1, 2)),
        )
    )
    features = np.asarray(
        [
            int(match.group(1)) / 10.0,
            *map(float, region_summary),
            *map(float, encode_dimension_coordinates(candidate, coordinate_spec)),
        ],
        dtype=float,
    )
    if not np.isfinite(features).all():
        raise ValueError("candidate features must be finite")
    pose_ledger = []
    for row in dense.get("pose_ledger", ()):
        gap = float(row["minimum_entity_gap"])
        parameter = float(row["motion_parameter"])
        if not isfinite(gap) or gap < 0.0 or not isfinite(parameter):
            raise ValueError("dense pose labels must be finite and non-negative")
        pose_ledger.append(
            {
                "pose_id": f"pose-{int(row['pose_index']):04d}",
                "motion_parameter": parameter,
                "minimum_entity_gap": gap,
            }
        )
    if len(pose_ledger) < 3:
        raise ValueError("dense replay needs at least three poses")
    return {
        "candidate_id": (
            f"{selection['search_ledger_id']}:{topology_id}:{candidate['seed_id']}"
        ),
        "task_id": selection["task_id"],
        "topology_id": topology_id,
        "search_ledger_id": selection["search_ledger_id"],
        "candidate_features": features.tolist(),
        "selection_rule": selection["selection_rule"],
        "selection_reads_dense_pose_labels": False,
        "pose_ledger": pose_ledger,
        "pose_ledger_semantics": dense["pose_ledger_semantics"],
        "verification_authority": "FINITE_DENSE_POSE_GRID_ONLY",
        "continuous_safety": "NOT_PROVEN",
    }


def _candidate_sort_key(choice: tuple[dict[str, Any], dict[str, Any]]) -> tuple[Any, ...]:
    topology, candidate = choice
    score = candidate.get("score")
    if not isinstance(score, dict):
        raise ValueError("candidate score is missing")
    values = tuple(float(score[field]) for field in SCORE_FIELDS)
    if not all(isfinite(value) for value in values):
        raise ValueError("candidate score must be finite")
    return (*values, str(topology["topology_id"]), str(candidate["seed_id"]))


def _coarse_violation_total(
    choice: tuple[dict[str, Any], dict[str, Any]],
) -> int:
    score = choice[1].get("score")
    if not isinstance(score, dict):
        raise ValueError("candidate score is missing")
    return int(score["wing_violation_count"]) + int(score["entity_violation_count"])


def _coarse_boundary_key(
    choice: tuple[dict[str, Any], dict[str, Any]], threshold: float
) -> tuple[Any, ...]:
    """Rank candidates near a frozen clearance boundary using coarse data only."""
    gaps = choice[1].get("coarse_minimum_gaps", ())
    finite_gaps = [float(value) for value in gaps if isfinite(float(value))]
    margin = min(finite_gaps, key=lambda value: abs(value - threshold)) if finite_gaps else None
    return (
        0 if margin is not None else 1,
        abs(margin - threshold)
        if margin is not None
        else abs(_coarse_violation_total(choice) - 1),
        _coarse_risk_key(choice),
        str(choice[0]["topology_id"]),
        str(choice[1]["seed_id"]),
    )


def _coarse_risk_key(
    choice: tuple[dict[str, Any], dict[str, Any]],
) -> tuple[Any, ...]:
    score = choice[1].get("score")
    if not isinstance(score, dict):
        raise ValueError("candidate score is missing")
    return (
        int(score["invalid"]),
        int(score["motion_screen_unavailable"]),
        int(score["closure_failure_count"]),
        int(score["initial_entity_failure"]),
        int(score["jacobian_near_singular_count"]),
        _coarse_violation_total(choice),
        float(score["maximum_closure_residual"]),
        float(score["total_initial_link_length"]),
    )


def _same_candidate(
    left: tuple[dict[str, Any], dict[str, Any]],
    right: tuple[dict[str, Any], dict[str, Any]],
) -> bool:
    return (
        str(left[0]["topology_id"]) == str(right[0]["topology_id"])
        and str(left[1]["seed_id"]) == str(right[1]["seed_id"])
    )
