"""Routing, budgets and audit timing over physical checks."""

from collections import Counter
import math
import time
from unittest.mock import patch

import numpy as np

from folding_mechanism.evaluation import benchmark as bench
from folding_mechanism.physics import corpus as physics
from folding_mechanism.generative import repair_guidance as guides
from folding_mechanism.evaluation import tiered
from spatial_folding_wing.task_topology import structural_reduction

TIME_LIMITS = (15, 30, 60, 180, 300)
COARSE_LIMITS = {"cold": (100, 250, 500), "warm": (50, 100, 150)}
DENSE_LIMITS = {"cold": (1, 5, 10, 25, 50, 100, 250, 500), "warm": (1, 5, 10, 25, 50)}
REDUCTION_TIMEOUT_SECONDS = 90.


class ReductionDeadline(TimeoutError):
    pass


class Budget(tiered.Budget):
    def __init__(self, maximum=500, seconds=300., *, warm=False):
        super().__init__(maximum, seconds)
        self.warm = warm
        self.reduction_deadline = None

    def exhausted(self):
        return self.elapsed() >= self.seconds and (self.warm or self.coarse_sims >= self.maximum)

    def check_reduction_time(self):
        if self.reduction_deadline is not None and time.monotonic() >= self.reduction_deadline:
            raise ReductionDeadline

    def bounded_reduction(self, function, *args, **kwargs):
        previous = self.reduction_deadline
        self.reduction_deadline = time.monotonic() + REDUCTION_TIMEOUT_SECONDS
        try:
            result = function(*args, **kwargs)
            self.check_reduction_time()
            return result
        except ReductionDeadline:
            self.audit_unresolved += 1
            return {"status": "REDUCTION_TIMEOUT", "reducible": None, "trials": []}
        finally:
            self.reduction_deadline = previous

    def instrument(self):
        stack = super().instrument()
        traced = structural_reduction.trace_driven

        def reduction_path(*args, **kwargs):
            self.check_reduction_time()
            result = traced(*args, **kwargs)
            self.check_reduction_time()
            return result

        stack.enter_context(patch.object(structural_reduction, "trace_driven", reduction_path))
        return stack

    def register(self, record, role, checked):
        super().register(record, role, checked)
        self.observations[-1]["reducible"] = checked["label"]["reducible"] if (
            checked and "reducible" in checked["label"]) else None


def completed(observation, hit):
    return hit or bool(observation and observation["label"].get("status") == "TWO_D_QUALIFIED")


def repair_route(observation, hit, learned, target, policy):
    if completed(observation, hit):
        return "skip"
    label = observation["label"] if observation else {}
    if (learned and label.get("first_contact_witness") and len(observation["frames"]) > 1
            and label["last_clear_angle_deg"] / abs(target) < policy["max_flow_repair_ratio"]):
        return "flow"
    return "local"


def initial_admitted(ledger, record):
    return ledger.warm or bench.deployed_initial(ledger, record)


def flow_candidates(ledger, row, task, model, seed, turn, device, policy):
    steps = np.repeat(bench.FLOW_SCALES, bench.FLOW_SUGGESTIONS_PER_SCALE)
    candidates, condition, actions = guides.guided_repair_candidates(
        ledger, row, task, model, seed, turn, device, policy, steps)
    return candidates, bench.score_repairs(ledger, model[1], condition, actions)


def refine(ledger, candidate, role, seed, source):
    # The original refiner calls the same two-stage candidate verifier to admit its result.
    with patch.object(bench, "evaluate_candidate", tiered.evaluate_candidate):
        bench.repair(ledger, candidate, role, seed, source or candidate["id"])


def trial(task, questions, seed, arm, archive, model, device, policy, static_prefilter):
    warm = arm == "warm_start" or arm.endswith("-warm")
    learned = arm not in ("baseline_phys", "warm_start")
    target = task["target_fold_angle_deg"]
    ledger = Budget(warm=warm)
    roles = bench.role_order(questions, seed)
    visits = Counter()
    routes = Counter()
    archive_sizes = {role["role_graph_id"]: len(archive.get(role["role_graph_id"], ())) for role in roles}
    archive_stream = ((role, i) for i in range(max(archive_sizes.values(), default=0))
                      for role in roles if i < archive_sizes[role["role_graph_id"]])
    pool, pending, outcomes = [], [], []
    attempts = 0
    archive_exhausted = False
    reason = "budget"

    def next_initial(cache):
        nonlocal attempts
        if warm:
            entry = next(archive_stream, None)
            if entry is None:
                return None
            role, i = entry
            ledger.charge("normal_coordinate_projection")
            attempts += 1
            found = bench.warm_start(role, archive, task, i)
            return (*found, role) if found is not None else (None, None, role)
        role = roles[attempts % len(roles)]
        key = role["role_graph_id"]
        index = visits[key]
        visits[key] += 1
        attempts += 1
        candidate = (guides.guided_initial(ledger, role, task, model, seed, index, device, policy)
                     if learned else bench.cold_start(role, task, seed, index, cache))
        return candidate, None, role

    def ranked_initial(cache):
        nonlocal archive_exhausted
        pool[:] = [(score, proposal) for score, proposal in pool if proposal[0]["id"] not in ledger.tried]
        seen = {proposal[0]["id"] for _, proposal in pool}
        offered = []
        while not archive_exhausted and len(pool) + len(offered) < bench.INITIAL_BATCH:
            proposal = next_initial(cache)
            if proposal is None:
                archive_exhausted = True
                break
            record = proposal[0]
            if record is None or record["id"] in seen or record["id"] in ledger.tried:
                continue
            if initial_admitted(ledger, record):
                offered.append(proposal)
                seen.add(record["id"])
            else:
                routes["cold_initial_screened"] += 1
        if offered:
            for_scoring = [(record, role, source) for record, source, role in offered]
            scores = bench.initial_scores(ledger, for_scoring, task, static_prefilter, device)
            pool.extend(zip(scores.tolist(), offered))
        if not pool:
            return None
        i = max(range(len(pool)), key=lambda k: pool[k][0])
        return pool.pop(i)[1]

    def flow_repair(turn, initial, role, source, before, row):
        candidates, scores = flow_candidates(ledger, row, task, model, seed, turn, device, policy)
        proposal = candidates[bench.preferred_action(scores, policy["min_action_gain"])]
        angle = start = before["label"]["last_clear_angle_deg"]
        after, hit = None, False
        incumbent = initial
        if proposal["candidate_source"] != "unchanged":
            after, hit = tiered.evaluate_candidate(ledger, proposal, role)
            angle = after["label"]["last_clear_angle_deg"] if after is not None else None
            if hit or (angle is not None and angle > start):
                incumbent = proposal
        outcomes.append({"before": start, "after": angle, "hit": hit,
                         "candidate_source": proposal["candidate_source"]})
        if not completed(after, hit):
            refine(ledger, incumbent, role, seed + turn, source)

    def drain_cold():
        if not pending:
            return
        ledger.draining = True
        try:
            scores = bench.failure_priorities(ledger, model[1], [item[-1] for item in pending], device)
            for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
                flow_repair(*pending[i])
            pending.clear()
        finally:
            ledger.draining = False

    try:
        with ledger.instrument():
            ledger.charge("task_geometry_preparation")
            cache = None if warm or learned else physics.constructor.prepare_task_cache(task)
            for turn in range(100_000):
                if ledger.exhausted():
                    break
                proposal = ranked_initial(cache) if learned else next_initial(cache)
                if proposal is None:
                    reason = "archive_exhausted" if warm else "generation_exhausted"
                    break
                initial, source, role = proposal
                if initial is None or initial["id"] in ledger.tried:
                    continue
                before, hit = tiered.evaluate_candidate(ledger, initial, role)
                if warm and ledger.exhausted():
                    routes["wall_cutoff"] += 1
                    break
                route = repair_route(before, hit, learned, target, policy)
                routes[route] += 1
                if route == "local":
                    refine(ledger, initial, role, seed + turn, source)
                elif route == "flow":
                    row = tiered.query_row(role, task, initial, before, ledger=ledger)
                    item = (turn, initial, role, source, before, row)
                    if warm:
                        flow_repair(*item)
                    else:
                        pending.append(item)
                        if len(pending) == bench.FAILURE_BATCH:
                            drain_cold()
    except bench.FinishTrial:
        reason = "budget"
    if not warm and pending:
        with ledger.instrument():
            drain_cold()

    elapsed = ledger.elapsed()
    durations = {"gpu_s": ledger.inference_seconds, "guide_solve_s": ledger.guide_solve_s,
                 "guide_recovery_s": ledger.guide_recovery_s, "coarse_s": ledger.coarse_s,
                 "dense_s": ledger.dense_s}
    result = {
        "arm": arm, "seed": seed, "task": [target, task["aircraft"]["H"]], "domain": "warm" if warm else "cold",
        "search_seconds": elapsed, "coarse_sims": ledger.coarse_sims, "dense_sims": ledger.dense_sims,
        "refinement_sims": ledger.refinement_sims, "guide_recovery_sims": ledger.guide_recovery_sims,
        "coarse_passes": ledger.coarse_passes, "dense_candidates": ledger.dense_candidates,
        "reduction_simulations": ledger.reduction_simulations, "audit_s": ledger.audit_seconds,
        "audit_seconds": ledger.audit_seconds, "audit_unresolved": ledger.audit_unresolved,
        "guided_closed": len(ledger.closure_residuals),
        "maximum_guided_closure_residual_mm": max(ledger.closure_residuals, default=None),
        "observations": ledger.observations, "operations": ledger.rows, "repair_outcomes": outcomes,
        "routes": dict(routes), "construction_or_projection_attempts": attempts, "stop_reason": reason,
        **durations, "other_search_s": max(0., elapsed - sum(durations.values())),
    }
    result["coarse_snapshots"] = tiered.snapshots(result, "coarse_sims", COARSE_LIMITS[result["domain"]])
    result["dense_snapshots"] = tiered.snapshots(result, "dense_sims", DENSE_LIMITS[result["domain"]])
    result["wall_snapshots"] = tiered.snapshots(result, "search_seconds", TIME_LIMITS)
    return result
