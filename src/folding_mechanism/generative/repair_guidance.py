"""Preserve a parent's actual pose when applying a fractional guide update."""

import math
import time

import numpy as np
import torch

from folding_mechanism.physics import corpus as physics
from .candidate_runtime import from_action, record_for
from .graph_records import ACTION_SIZE, action_coordinates
from .guided_closure import (
    CUT, GUIDE_SIZE, CLOSURE_TOLERANCE_MM, cold_condition, encode_guide,
    guidance_base, moving_links, solve_guide,
)
from .guided_proposals import sample_guidance
from spatial_folding_wing.task_topology.driven_review import trace_driven


def is_goal_frame(frame, task):
    aircraft = task["aircraft"]
    scale = max(aircraft["H"], aircraft["LG"] + aircraft["LW"])
    tolerance = math.degrees(task["sampling"]["closure_tolerance_mm"] / scale)
    return abs(frame["angle_deg"] - task["target_fold_angle_deg"]) <= tolerance


def parent_guidance(row, task, *, geom=None, ledger=None, recover=True):
    """Recover a parent guide at the same target angle used by the closure solver."""
    saved = row.get("parent_guide")
    if saved is not None:
        guide = np.asarray(saved, dtype=np.float64)
        if guide.shape != (GUIDE_SIZE,) or not np.isfinite(guide).all():
            raise ValueError("invalid stored parent guide")
        return guide
    frames = row.get("keyframes") or ()
    if frames and is_goal_frame(frames[-1], task):
        return encode_guide(row, row, frames[-1]["poses"])
    if not recover or row.get("parent_guide_attempted"):
        return None

    start = time.perf_counter()
    try:
        if geom is None:
            record = record_for(row, row, task=task)
            if row.get("physical_members"):
                record["spec"]["physical_members"] = row["physical_members"]
            canonical = physics.canonical_record(record)
            geom = physics.build_geometry(task, canonical["spec"])
        if ledger is not None:
            ledger.charge("guide_recovery_path")
        frames, _, _ = trace_driven(
            geom, row["drive_pair"], row["delta_deg"], step_deg=2., fold_step_deg=2.,
            certify_intervals=False, refine_depth=0, stop_at_contact=False,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        if not isinstance(exc, np.linalg.LinAlgError) and str(exc) not in physics.NUMERIC_GEOMETRY_REJECTIONS:
            raise
        return None
    finally:
        if ledger is not None:
            ledger.guide_recovery_s += time.perf_counter() - start
    if frames and is_goal_frame(frames[-1], task):
        return encode_guide(row, row, frames[-1]["poses"])
    return None


def interpolate_guidance(parent, target, step, body_ids):
    """Blend all coordinates with normalized shortest arcs for the active angles."""
    if not 0. <= step <= 1.:
        raise ValueError("invalid guide interpolation fraction")
    difference = np.asarray(target, dtype=np.float64) - parent
    angles = slice(2, 2 + len(moving_links(body_ids)))
    delta = math.pi * difference[angles]
    difference[angles] = np.arctan2(np.sin(delta), np.cos(delta)) / math.pi
    return parent + step * difference


def repair_vector(base, target, parent, step, body_ids):
    if parent is not None:
        return interpolate_guidance(parent, target, step, body_ids)
    guide = np.array(target, dtype=np.float64, copy=True)
    guide[CUT.start:] = base[CUT.start:] + step * (target[CUT.start:] - base[CUT.start:])
    return guide


def with_parent_guide(row, record, guide):
    """Keep the applied pose, realized joint anchors and clipped cut."""
    realized = np.array(guide, dtype=np.float64, copy=True)
    geometry = physics.geometry_payload(record)
    realized[CUT.start:] = guidance_base({**row, **geometry}, False)[CUT.start:]
    return {**record, "parent_guide": realized.tolist()}


def admissible(ledger, task, row, guide, direct):
    ledger.charge("guide_solve")
    start = time.perf_counter()
    try:
        record = solve_guide(task, row, guide, direct=direct)
    finally:
        ledger.guide_solve_s += time.perf_counter() - start
    if record is None:
        return None
    residual = record["closure_residual_mm"]
    if not math.isfinite(residual) or residual > CLOSURE_TOLERANCE_MM:
        raise ValueError("admitted guide exceeds the closure tolerance")
    ledger.closure_residuals.append(residual)
    return with_parent_guide(row, record, guide)


def guided_initial(ledger, role, task, weights, seed, draw, device, policy):
    row = cold_condition(task, role)
    address = int(role["role_graph_id"][:8], 16) + 4_294_967_296 * draw
    _, proposals = sample_guidance(ledger, row, True, weights, seed, address, device, policy["prior_scale"], 1)
    return admissible(ledger, task, row, guidance_base(row, True) + proposals[0], True)


def guided_repair_candidates(ledger, row, task, weights, seed, visit, device, policy, steps):
    condition, proposals = sample_guidance(ledger, row, False, weights, seed, visit, device,
                                          policy["prior_scale"], len(steps))
    parent = parent_guidance(row, task, ledger=ledger)
    ledger.parent_guide_available = parent is not None
    base = guidance_base(row, False)
    coords = action_coordinates(row)
    candidates, actions, seen = [], [], set()
    for step, proposal in zip(steps, proposals):
        if step > policy.get("max_guide_step", 1.):
            continue
        target = base + proposal.astype(np.float64)
        guide = repair_vector(base, target, parent, step, row["bodies"])
        record = admissible(ledger, task, row, guide, False)
        if record is None or record["id"] in seen:
            continue
        seen.add(record["id"])
        geometry = physics.geometry_payload(record)
        actions.append(coords.encode(geometry))
        candidates.append({**record, "guide_step": float(step)})
    zero = np.zeros(ACTION_SIZE, dtype=np.float32)
    unchanged = {**from_action(row, zero, False, task=task), "candidate_source": "unchanged"}
    if parent is not None:
        unchanged["parent_guide"] = parent.tolist()
    candidates.append(unchanged)
    actions.append(zero)
    return candidates, condition, torch.as_tensor(np.stack(actions), device=device)
