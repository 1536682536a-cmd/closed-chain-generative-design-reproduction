"""Leakage-safe stratification of finite coarse motion-risk observations.

This module is deliberately independent of dense replay.  It can only consume
the gaps revealed during candidate generation and is intended to reject
degenerate search ledgers before expensive model training.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite


@dataclass(frozen=True, slots=True)
class CoarseRiskSummary:
    sample_count: int
    dangerous_count: int
    dangerous_fraction: float
    minimum_gap: float
    threshold_distance: float
    stratum: str

    def payload(self) -> dict[str, int | float | str]:
        return {
            "sample_count": self.sample_count,
            "dangerous_count": self.dangerous_count,
            "dangerous_fraction": self.dangerous_fraction,
            "minimum_gap": self.minimum_gap,
            "threshold_distance": self.threshold_distance,
            "stratum": self.stratum,
        }


def summarize_coarse_risk(
    gaps: Sequence[float],
    *,
    clearance_threshold: float,
    mixed_fraction: tuple[float, float] = (0.05, 0.95),
    near_threshold_band: float = 0.10,
) -> CoarseRiskSummary:
    """Classify a finite candidate using only already-revealed coarse gaps."""

    if not gaps:
        raise ValueError("gaps must be non-empty")
    if not isfinite(clearance_threshold) or clearance_threshold < 0:
        raise ValueError("clearance_threshold must be finite and non-negative")
    low, high = mixed_fraction
    if not (0.0 < low < high < 1.0):
        raise ValueError("mixed_fraction must satisfy 0 < low < high < 1")
    if not isfinite(near_threshold_band) or near_threshold_band < 0:
        raise ValueError("near_threshold_band must be finite and non-negative")
    values = tuple(float(value) for value in gaps)
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("gaps must be finite and non-negative")
    dangerous = sum(value <= clearance_threshold for value in values)
    fraction = dangerous / len(values)
    minimum = min(values)
    distance = min(abs(value - clearance_threshold) for value in values)
    if low <= fraction <= high:
        stratum = "MIXED"
    elif fraction == 0.0:
        stratum = "ALL_SAFE_NEAR_THRESHOLD" if distance <= near_threshold_band else "ALL_SAFE"
    elif fraction == 1.0:
        stratum = "ALL_DANGEROUS_NEAR_THRESHOLD" if distance <= near_threshold_band else "ALL_DANGEROUS"
    else:
        stratum = "IMBALANCED"
    return CoarseRiskSummary(len(values), dangerous, fraction, minimum, distance, stratum)


def selection_rule_hash(*, mixed_fraction: tuple[float, float], near_threshold_band: float) -> str:
    """Hash the frozen, auditable candidate-screening policy."""

    policy = {
        "mixed_fraction": list(mixed_fraction),
        "near_threshold_band": near_threshold_band,
        "label_source": "candidate_generation_coarse_gaps_only",
        "dense_labels_allowed": False,
    }
    encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def extract_gap_sequence(record: Mapping[str, object]) -> tuple[float, ...]:
    """Extract gaps from a finite motion diagnostic without guessing fields."""

    screen = record.get("entity_screen")
    chain = screen.get("discrete_entity_witness_chain") if isinstance(screen, Mapping) else None
    frames = chain.get("frames") if isinstance(chain, Mapping) else None
    if not isinstance(frames, Sequence) or isinstance(frames, (str, bytes)):
        raise ValueError("record has no finite entity witness frames")
    gaps: list[float] = []
    for frame in frames:
        witnesses = frame.get("witnesses") if isinstance(frame, Mapping) else None
        if not isinstance(witnesses, Sequence) or isinstance(witnesses, (str, bytes)):
            continue
        values = [
            float(witness["minimum_gap"])
            for witness in witnesses
            if isinstance(witness, Mapping) and "minimum_gap" in witness
        ]
        if values:
            gaps.append(min(values))
    if not gaps:
        raise ValueError("record has no finite minimum gaps")
    return tuple(gaps)
