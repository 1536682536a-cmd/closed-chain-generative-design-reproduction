"""Decode conditional-flow proposals using the frozen closure solver."""

import time

import numpy as np
import torch

from .candidate_runtime import from_action
from .graph_records import ACTION_SIZE, action_coordinates
from .guided_closure import CUT, GUIDE_SIZE, cold_condition, guidance_base, guide_condition, solve_guide


@torch.no_grad()
def sample_guidance(ledger, row, direct, weights, seed, draw, device, prior_scale, count):
    generator, _, stage_scales = weights
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    start = time.perf_counter()
    condition = {k: torch.as_tensor(value[None], device=device) for k, value in guide_condition(row, direct).items()}
    rng = torch.Generator(device=device).manual_seed(seed * 100_003 + draw)
    prior = prior_scale * torch.randn((count, GUIDE_SIZE), generator=rng, device=device)
    scale = stage_scales[0 if direct else 1]
    proposals = (scale * generator.sample(condition, prior)).cpu().numpy()
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    ledger.inference_seconds += time.perf_counter() - start
    return condition, proposals


def admissible(ledger, task, row, guide, direct):
    ledger.charge("guide_solve")
    record = solve_guide(task, row, guide, direct=direct)
    if record is not None:
        ledger.closure_residuals.append(record["closure_residual_mm"])
    return record


def guided_initial(ledger, role, task, weights, seed, draw, device, policy):
    row = cold_condition(task, role)
    address = int(role["role_graph_id"][:8], 16) + 4_294_967_296 * draw
    _, proposals = sample_guidance(ledger, row, True, weights, seed, address, device, policy["prior_scale"], 1)
    return admissible(ledger, task, row, guidance_base(row, True) + proposals[0], True)


def guided_repair_candidates(ledger, row, task, weights, seed, visit, device, policy, steps):
    condition, proposals = sample_guidance(ledger, row, False, weights, seed, visit, device,
                                          policy["prior_scale"], len(steps))
    base = guidance_base(row, False)
    coords = action_coordinates(row)
    candidates, actions, seen = [], [], set()
    for step, proposal in zip(steps, proposals):
        update = proposal.astype(np.float64)
        update[CUT.start:] *= step
        record = admissible(ledger, task, row, base + update, False)
        if record is None or record["id"] in seen:
            continue
        seen.add(record["id"])
        spec = record["spec"]
        actions.append(coords.encode({"initial_joints": spec["joint_positions_mm"], "cut": spec["cut"],
                                      "delta_deg": record["delta_deg"]}))
        candidates.append(record)
    zero = np.zeros(ACTION_SIZE, dtype=np.float32)
    candidates.append({**from_action(row, zero, False, task=task), "candidate_source": "unchanged"})
    actions.append(zero)
    return candidates, condition, torch.as_tensor(np.stack(actions), device=device)
