"""Deterministic Pareto summaries for bounded exploratory mechanisms.

The ranking is intentionally descriptive: it compares only metrics already
available in the finite numerical search and never changes feasibility or
verification authority.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def dominates(
    first: Mapping[str, float],
    second: Mapping[str, float],
    directions: Mapping[str, str],
) -> bool:
    """Return whether ``first`` is no worse in every metric and better in one."""

    better = False
    for name, direction in directions.items():
        left = float(first[name])
        right = float(second[name])
        if direction == "min":
            if left > right:
                return False
            better = better or left < right
        elif direction == "max":
            if left < right:
                return False
            better = better or left > right
        else:  # pragma: no cover - guarded by callers
            raise ValueError(f"unsupported Pareto direction: {direction}")
    return better


def summarize_exploratory_pareto(
    candidates: Sequence[Mapping[str, Any]],
    *,
    scope: str,
) -> dict[str, Any]:
    """Build a stable non-dominated set from already computed diagnostics."""

    directions = {
        "joint_count": "min",
        "active_drive_count": "min",
        "closure_error": "min",
        "minimum_clearance": "max",
        "total_link_length": "min",
    }
    records: list[dict[str, Any]] = []
    for item in candidates:
        metrics = dict(item.get("metrics", {}))
        if not all(name in metrics for name in directions):
            continue
        records.append(
            {
                "scheme_id": str(item["scheme_id"]),
                "source": str(item.get("source", "EXPLORATION")),
                "state": "NOT_VERIFIED",
                "is_feasible": False,
                "metrics": {name: float(metrics[name]) for name in directions},
            }
        )
    front: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not any(
            dominates(other["metrics"], record["metrics"], directions)
            for other_index, other in enumerate(records)
            if other_index != index
        ):
            front.append(record)
    front.sort(
        key=lambda item: (
            tuple(item["metrics"][name] for name in directions),
            item["scheme_id"],
        )
    )
    ranks = {record["scheme_id"]: rank + 1 for rank, record in enumerate(front)}
    for record in records:
        record["pareto_rank"] = ranks.get(record["scheme_id"])
    front_ids = [record["scheme_id"] for record in front]
    return {
        "state": "EXPLORATORY_PARETO_SUMMARY",
        "is_feasible": False,
        "verification_authority": "FINITE_NUMERICAL_DIAGNOSTIC_ONLY",
        "scope": scope,
        "objective_directions": directions,
        "population_count": len(records),
        "front_count": len(front),
        "front_scheme_ids": front_ids,
        "front": front,
        "all_records": records,
        "reason_codes": [
            "PARETO_RANKING_IS_WITHIN_FINITE_SEARCH_POPULATION",
            "NO_GLOBAL_OPTIMALITY_PROOF",
            "CONTINUOUS_SAFETY_NOT_VERIFIED",
        ],
    }


def metrics_for_candidate(candidate: Mapping[str, Any]) -> dict[str, float]:
    links = candidate.get("links", [])
    drives = candidate.get("drives", [])
    clearance = candidate.get("clearance", {})
    return {
        "joint_count": float(len(candidate.get("joints", []))),
        "active_drive_count": float(len(drives)),
        "closure_error": float(
            candidate.get("verification", {})
            .get("branch_tracking", {})
            .get(
                "maximum_closure_residual",
                candidate.get("objectives", {}).get("terminal_fold_error_deg", 0.0),
            )
        ),
        "minimum_clearance": float(clearance.get("global_minimum", 0.0)),
        "total_link_length": float(sum(float(link.get("arc_length", 0.0)) for link in links)),
    }
