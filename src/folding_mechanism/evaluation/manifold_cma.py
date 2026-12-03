"""Covariance-matrix adaptation with the same geometric and physical admission."""
import time

import numpy as np

from . import benchmark as bench
from folding_mechanism.physics import corpus as physics
from folding_mechanism.physics.corpus import role_atlas, atomic_json as write
from folding_mechanism.reachability.helpers import load_manifest as manifest
from .online_engine import tiered
from .audit_cache import CachedBudget
from folding_mechanism.generative.guided_closure import CUT, cold_condition, encode_guide
from folding_mechanism.generative import repair_guidance as guides


class CMA:
    """Small full-covariance CMA-ES with weighted rank-one and rank-mu updates."""

    def __init__(self, dimensions, rng, *, sigma=.5):
        self.rng, self.n = rng, dimensions
        self.size = 4 + int(3 * np.log(dimensions))
        self.mu = self.size // 2
        weights = np.log(self.mu + .5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / weights.sum()
        mu = self.mueff = 1 / np.dot(self.weights, self.weights)
        n = dimensions
        self.cc = (4 + mu/n) / (n + 4 + 2*mu/n)
        self.cs = (mu + 2) / (n + mu + 5)
        self.c1 = 2 / ((n + 1.3)**2 + mu)
        self.cmu = min(1-self.c1, 2*(mu-2+1/mu) / ((n+2)**2+mu))
        self.damping = 1 + 2*max(0., np.sqrt((mu-1)/(n+1))-1) + self.cs
        self.expected_norm = np.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
        self.sigma = sigma
        self.mean = np.zeros(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.cov = np.eye(n)
        self.generation = 0
        self.slot = 0
        self.vectors = None
        self.values = []

    def ask(self):
        if self.slot == 0:
            eigen, rotation = np.linalg.eigh(self.cov)
            root = np.sqrt(np.maximum(eigen, 1.e-12))
            self.inverse = (rotation / root) @ rotation.T
            draws = self.mean + self.sigma * ((self.rng.normal(size=(self.size,self.n)) * root) @ rotation.T)
            self.vectors = np.clip(draws, -3., 3.)
        result = self.vectors[self.slot]
        self.slot += 1
        return result

    def tell(self, value):
        self.values.append(value)
        if self.slot != self.size:
            return
        order = np.argsort(-np.asarray(self.values), kind="stable")[:self.mu]
        chosen = self.vectors[order]
        steps = (chosen - self.mean) / self.sigma
        average = self.weights @ steps
        self.mean = self.weights @ chosen
        self.generation += 1
        self.ps = (1-self.cs)*self.ps + np.sqrt(self.cs*(2-self.cs)*self.mueff)*(self.inverse @ average)
        norm = np.linalg.norm(self.ps)
        h = norm / np.sqrt(1 - (1-self.cs)**(2*self.generation)) / self.expected_norm < 1.4 + 2/(self.n+1)
        self.pc = (1-self.cc)*self.pc + h*np.sqrt(self.cc*(2-self.cc)*self.mueff)*average
        rank_mu = (steps.T * self.weights) @ steps
        self.cov = ((1-self.c1-self.cmu + (1-int(h))*self.c1*self.cc*(2-self.cc))*self.cov
                    + self.c1*np.outer(self.pc,self.pc) + self.cmu*rank_mu)
        self.sigma = float(np.clip(self.sigma * np.exp(self.cs/self.damping*(norm/self.expected_norm-1)), .025, 3.))
        self.slot = 0
        self.values.clear()


def search_coordinates(task, row):
    height = row["H"]
    links = row["body_count"] - 2
    active = np.r_[np.arange(2 + links), np.arange(CUT.start, CUT.stop + 2*row["joint_count"])]
    x_low, x_high = task["cut_bounds"]["x0_mm"]
    s_low, s_high = task["cut_bounds"]["s"]
    scale = np.r_[16./height, 12./height, np.full(links, 12./180.),
                  .18*(x_high-x_low)/height, .18*(s_high-s_low),
                  np.tile([16./height, 10./height], row["joint_count"])]
    return active, scale


def geometry_center(ledger, task, row, role, rng, task_cache):
    """Sample a two-position layout using only task geometry and the role graph."""
    ledger.charge("cma_geometry_seed")
    start = time.perf_counter()
    try:
        candidate, diagnostics = physics.constructor.construct_layout(
            task, role, rng=rng, task_cache=task_cache,
            proposal_strategy="installation_guided", initial_only=True,
        )
    finally:
        ledger.guide_solve_s += time.perf_counter() - start
    closure = diagnostics.get("exploration_closure", diagnostics.get("closure"))
    if closure is not None:
        ledger.charge("cma_seed_svd")
    if candidate is None:
        return None
    ledger.charge("cma_geometry_seed_realized")
    poses = {body: (data["rotation"], data["translation_mm"])
             for body, data in diagnostics["guide_poses"][-1]["poses"].items()}
    spec = candidate["spec"]
    return encode_guide(row, {"cut": spec["cut"], "initial_joints": spec["joint_positions_mm"]}, poses)


def projected(ledger, task, row, center, coordinates, active, scale):
    target = center.copy()
    target[active] += scale * coordinates
    return guides.admissible(ledger, task, row, target, True)


class RoleSearch:
    def __init__(self, task, role, seed):
        self.role = role
        self.row = cold_condition(task, role)
        self.active, self.scale = search_coordinates(task, self.row)
        self.rng = np.random.default_rng([seed, int(role["role_graph_id"][:8], 16)])
        self.center = None
        self.optimizer = None
        self.passes = 0
        self.proposals = 0
        self.restarts = 0
        self.generations = 0

    def propose(self, ledger, task, task_cache):
        # Refresh after sustained projection failure or a full local search.
        reset = self.optimizer is not None and self.optimizer.slot == 0 and (
            self.optimizer.generation >= 24 or (self.proposals >= 2*self.optimizer.size and self.passes == 0)
        )
        if reset:
            self.generations += self.optimizer.generation
            self.restarts += 1
            self.center, self.optimizer = None, None
            self.proposals, self.passes = 0, 0
        self.centered_trial = self.center is None
        if self.centered_trial:
            self.center = geometry_center(ledger, task, self.row, self.role, self.rng, task_cache)
            if self.center is None:
                return None, False, None
            self.optimizer = CMA(len(self.active), self.rng)
            point = np.zeros(len(self.active))
        else:
            point = self.optimizer.ask()
        record = projected(ledger, task, self.row, self.center, point, self.active, self.scale)
        self.proposals += 1
        self.passes += int(record is not None)
        if self.centered_trial and record is None:
            self.center, self.optimizer = None, None
            self.proposals, self.passes = 0, 0
        return record, True, point

    def update(self, value):
        if not self.centered_trial:
            self.optimizer.tell(value)


def snapshots(result):
    from .online import snapshots as _snaps
    return _snaps(result)


def trial(task, questions, seed, *, smoke_seconds=None):
    ledger = CachedBudget(500, 300.)
    states = [RoleSearch(task, role, seed) for role in bench.role_order(questions, seed)]
    task_cache = physics.constructor.prepare_task_cache(task)
    projection_checks, coarse_progress = [], []
    start_wall = time.monotonic()
    try:
        with ledger.instrument():
            for i in range(100_000):
                if ledger.exhausted() or (smoke_seconds is not None and time.monotonic()-start_wall >= smoke_seconds):
                    break
                state = states[i % len(states)]
                candidate, attempted, point = state.propose(ledger, task, task_cache)
                if not attempted:
                    continue
                if len(projection_checks) < 200:
                    projection_checks.append(candidate is not None)
                value = -1. - .002*float(np.linalg.norm(point))
                if candidate is not None and bench.deployed_initial(ledger, candidate):
                    previous_coarse = ledger.coarse_sims
                    after, hit = tiered.evaluate_candidate(ledger, candidate, state.role)
                    if after is not None:
                        label = after["label"]
                        value = label["last_clear_angle_deg"] / abs(task["target_fold_angle_deg"])
                    value += .003*min(candidate["installation_slack_mm"], 5.)
                    if hit:
                        value += .25
                    if ledger.coarse_sims > previous_coarse and len(coarse_progress) < 50:
                        coarse_progress.append({"coarse_sims": ledger.coarse_sims,
                                                "angle_deg": after["label"]["last_clear_angle_deg"] if after else None,
                                                "qualifies": bool(hit)})
                state.update(value)
            else:
                raise ValueError("CMA could not finish both observation windows within the proposed-attempt ceiling")
    except bench.FinishTrial:
        pass
    result = {"search_seconds": ledger.elapsed(), "coarse_sims": ledger.coarse_sims,
              "dense_sims": ledger.dense_sims, "coarse_passes":ledger.coarse_passes,
              "dense_candidates":ledger.dense_candidates, "audit_s":ledger.audit_seconds,
              "audit_unresolved":ledger.audit_unresolved, "guided_closed":len(ledger.closure_residuals),
              "maximum_guided_closure_residual_mm": max(ledger.closure_residuals,default=None),
              "observations":ledger.observations,"operations":ledger.rows,"repair_outcomes":[],
              "gpu_s":0., "guide_solve_s":ledger.guide_solve_s, "coarse_s":ledger.coarse_s,"dense_s":ledger.dense_s,
              "cma_generations":{s.role["role_graph_id"]: s.generations +
                                 (s.optimizer.generation if s.optimizer else 0) for s in states},
              "cma_restarts":sum(s.restarts for s in states), "refinement_sims":0,
              "projection_stats":dict(ledger.projection_stats)}
    if smoke_seconds is not None:
        result["smoke"] = {"elapsed_wall_s":time.monotonic()-start_wall,
                           "projection_attempts":len(projection_checks),
                           "projection_successes":sum(projection_checks),
                           "first_50_coarse":coarse_progress}
    snapshots(result)
    return result
