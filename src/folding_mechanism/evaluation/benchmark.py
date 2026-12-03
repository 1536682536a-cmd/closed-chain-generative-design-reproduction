"""Four-arm comparisons with measured physical operations and synchronized GPU time."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import wraps
from itertools import permutations
import json
import math
from pathlib import Path
from folding_mechanism.paths import DATA_DIR, CHECKPOINTS_DIR, default_work_dir
import sys
import time
from unittest.mock import patch

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from folding_mechanism.physics import corpus as physics
from folding_mechanism.generative.candidate_runtime import check_generated, from_action
from folding_mechanism.generative.graph_records import ACTION_SIZE, action_coordinates, encode_condition
from folding_mechanism.generative.networks import Critic, Generator
# Standalone device and seed definitions
SEEDS = (42, 1024, 2025)


def gpu_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


from spatial_folding_wing.task_topology import driven_review, structural_reduction
from spatial_folding_wing.task_topology.shared_geometry import screen_deployment

TRACKS = {"cold": ("baseline_phys", "static_prior-cold", "cold-start-protocol"), "warm": ("warm_start", "static_prior-warm", "cold_prior-warm")}
RUN = Path(__file__).resolve().parent
INITIAL_BATCH = 8
FLOW_SCALES = (.15, .45, 1.)
FLOW_SUGGESTIONS_PER_SCALE = 8
FLOW_BATCH = len(FLOW_SCALES) * FLOW_SUGGESTIONS_PER_SCALE
REPAIR_PROTOCOL = "bench-stage1-fair"
FAILURE_BATCH = 4
EVAL_LIMITS = (100, 250, 500)
TIME_LIMITS = (15, 30, 60, 180)
REDUCTION_TIMEOUT_SECONDS = 60.
MECHANICS = ("F_max_N", "kappa_max", "T_max_Nm", "D_lug_max_mm", "N_layer")
MOTION_OPERATIONS = frozenset({"driven_path", "position_controlled_path"})
PHYSICAL_OPERATIONS = MOTION_OPERATIONS | {"constructor_draw", "refinement_proposal"}


class FinishTrial(Exception):
    pass


class Budget:
    """Track the physical, trajectory-only and wall-clock axes of one search."""

    def __init__(self, maximum, seconds):
        self.maximum = maximum
        self.seconds = seconds
        self.rows = []
        self.hits = []
        self.observations = []
        self.tried = set()
        self.evaluations = 0
        self.motion_simulations = 0
        self.reduction_simulations = 0
        self.constructor_draws = 0
        self.auxiliary_geometry_checks = 0
        self.inference_seconds = 0.
        self.start = time.perf_counter()
        self.audit_seconds = 0.
        self.audit_started = None
        self.audit_unresolved = 0
        self.draining = False
        self.closure_residuals = []

    def elapsed(self):
        now = time.perf_counter()
        active_audit = now - self.audit_started if self.audit_started is not None else 0.
        return now - self.start - self.audit_seconds - active_audit

    def exhausted(self):
        return self.motion_simulations >= self.maximum and self.elapsed() >= self.seconds

    def charge(self, kind):
        auditing = self.audit_started is not None or kind == "reduction_path"
        if not auditing and not self.draining and self.exhausted():
            raise FinishTrial
        physical = kind in PHYSICAL_OPERATIONS or kind == "reduction_path"
        self.evaluations += int(physical)
        self.motion_simulations += int(not auditing and kind in MOTION_OPERATIONS)
        self.reduction_simulations += int(kind == "reduction_path")
        self.constructor_draws += int(kind == "constructor_draw")
        self.auxiliary_geometry_checks += int(not physical)
        self.rows.append({"kind": kind, "started_seconds": self.elapsed(), "evaluations": self.evaluations,
                          "search_motion_sims": self.motion_simulations,
                          "reduction_simulations": self.reduction_simulations})

    @contextmanager
    def auditing(self):
        outer = self.audit_started is None
        if outer:
            self.audit_started = time.perf_counter()
        try:
            yield
        finally:
            if outer:
                self.audit_seconds += time.perf_counter() - self.audit_started
                self.audit_started = None

    def bounded_reduction(self, function, *args, **kwargs):
        deadline = time.monotonic() + REDUCTION_TIMEOUT_SECONDS
        calls = 0

        def clock(_frame, event, _value):
            nonlocal calls
            if event == "call":
                calls += 1
                if calls % 2048 == 0 and time.monotonic() >= deadline:
                    raise TimeoutError

        previous = sys.getprofile()
        sys.setprofile(clock)
        try:
            return function(*args, **kwargs)
        except TimeoutError:
            self.audit_unresolved += 1
            return {"status": "REDUCTION_TIMEOUT", "reducible": None, "trials": []}
        finally:
            sys.setprofile(previous)

    def instrument(self):
        stack = ExitStack()
        functions = (
            (physics.constructor, "construct_layout", "constructor_draw"),
            (physics.refiner, "_proposal", "refinement_proposal"),
            (physics.refiner, "_trace", "position_controlled_path"),
            (physics, "trace_driven", "driven_path"),
            (physics.physical_review, "trace_driven", "driven_path"),
            (driven_review, "trace_driven", "driven_path"),
            (structural_reduction, "trace_driven", "reduction_path"),
        )

        def wrapped(function, kind):
            @wraps(function)
            def call(*args, **kwargs):
                if kind == "audit":
                    with self.auditing():
                        return function(*args, **kwargs)
                if kind == "bounded_audit":
                    with self.auditing():
                        return self.bounded_reduction(function, *args, **kwargs)
                if kind == "reduction_path":
                    with self.auditing():
                        self.charge(kind)
                        return function(*args, **kwargs)
                self.charge(kind)
                return function(*args, **kwargs)
            return call

        for module, name, label in functions:
            stack.enter_context(patch.object(module, name, wrapped(getattr(module, name), label)))
        stack.enter_context(patch.object(structural_reduction, "review_reduction",
                                        wrapped(structural_reduction.review_reduction, "bounded_audit")))
        for module, name in ((physics, "compute_geometric_compactness_extended"),
                             (physics, "compute_exact_3d_layer_assignment")):
            stack.enter_context(patch.object(module, name, wrapped(getattr(module, name), "audit")))
        return stack

    def register(self, record, role, checked):
        result = checked["label"] if checked is not None else {}
        witness = result.get("first_contact_witness") or {}
        row = {
            "evaluations": self.evaluations, "search_motion_sims": self.motion_simulations,
            "search_seconds": self.elapsed(), "candidate_id": record["id"],
            "role": role["role_graph_id"], "family": [role["body_count"], role["deg_G"], role["deg_W"]],
            "qualifies": result.get("qualified") is True, "first_contact": witness.get("kind"),
            "clear_angle_deg": result.get("last_clear_angle_deg"), "status": result.get("status"),
            "candidate_source": record.get("candidate_source", "physical_constructor"),
            **{metric: result.get(metric) for metric in MECHANICS},
        }
        self.observations.append(row)
        if row["qualifies"]:
            self.hits.append(row)


def role_order(roles, seed):
    strata = defaultdict(list)
    for role in roles:
        strata[role["body_count"], role["deg_G"], role["deg_W"]].append(role)
    queues, output = [], []
    random = np.random.default_rng(seed)
    for group in sorted(strata):
        queue = list(sorted(strata[group], key=lambda row: row["role_graph_id"]))
        random.shuffle(queue)
        queues.append(queue)
    while any(queues):
        for queue in queues:
            if queue:
                output.append(queue.pop())
    return output


def best_geometry(rows):
    return min(rows, key=lambda row: (row["F_max_N"], row["kappa_max"], row["T_max_Nm"],
                                       -row["D_lug_max_mm"], row["N_layer"])) if rows else None


def ordered_edge(pair):
    return tuple(sorted(pair))


def remap_donor(archive, role, task):
    src = archive["record"]
    graph = src["spec"]["graph"]
    target = role["graph"]
    if set(graph["body_ids"]) != set(target["body_ids"]):
        return None
    pivots = sorted(set(graph["body_ids"]) - {"G", "W"})
    needs = tuple(map(ordered_edge, target["joint_pairs"]))
    needed = set(needs)

    def mapped(order):
        mapping = dict(zip(pivots, order))
        mapping.update({"G": "G", "W": "W"})
        edges = {ordered_edge((mapping[a], mapping[b])): i
                 for i, (a, b) in enumerate(graph["joint_pairs"])}
        return mapping, edges

    grounding = [edge for edge in needs if "G" in edge]
    mapping, available = max((mapped(order) for order in permutations(pivots)),
                             key=lambda item: (len(needed.intersection(item[1])),
                                               len(set(grounding).intersection(item[1]))))
    unpaired = set(available) - needed
    indices = []
    for edge in needs:
        if edge not in available:
            def preference(old):
                return (sum((owner in old) == (owner in edge) for owner in ("G", "W")),
                        len(set(old).intersection(edge)), old)
            chosen = max(unpaired, key=preference)
            available[edge] = available[chosen]
            unpaired.remove(chosen)
        indices.append(available[edge])
    row = project_to(src, task)
    if row["role_graph_id"] == role["role_graph_id"] and graph == target:
        return row
    layout = row["spec"]
    layout["graph"] = deepcopy(target)
    layout["joint_positions_mm"] = [layout["joint_positions_mm"][i] for i in indices]
    for field in ("physical_members", "member_segments"):
        layout.pop(field, None)
    drive = [mapping[b] for b in archive["drive_pair"]]
    if ordered_edge(drive) not in needed:
        drive = ["G", next(b for b in grounding[0] if b != "G")]
    return {**row, "role_graph_id": role["role_graph_id"], "drive_pair": drive,
            "id": physics.identity([task["task_id"], layout, drive, row["delta_deg"]])}


def warm_start(role, archived, task, visit):
    exact = archived.get(role["role_graph_id"], ())
    if exact:
        arc = exact[visit % len(exact)]
    else:
        options = [rows[0] for rows in archived.values() if rows[0]["body_count"] == role["body_count"]]
        if not options:
            return None
        options.sort(key=lambda a: (abs(a["deg_G"] - role["deg_G"]) + abs(a["deg_W"] - role["deg_W"]),
                                   a["metrics"][F], a["candidate_id"]))
        arc = options[visit % min(5, len(options))]
    record = remap_donor(arc, role, task)
    if record is not None:
        record["candidate_source"] = "projected_reference"
    return record, arc["candidate_id"]


def cold_start(role, task, seed, draw, cache):
    n = role["body_count"]
    strategy = ("uniform", "rotation_conditioned",
                "assembly_guided_fourbar" if n == 4 else "installation_guided")[draw % 3]
    address = [seed, int(role["role_graph_id"][:8], 16), draw]
    initial, diagnostic = physics.constructor.construct_layout(
        task, role, rng=np.random.default_rng(address), seed_address=address,
        proposal_strategy=strategy, task_cache=cache, initial_only=True)
    if initial is None:
        return None
    drive, travel = physics.initial_drive(initial, diagnostic)
    return {**initial, "drive_pair": drive, "delta_deg": travel}


def evaluate_candidate(ledger, candidate, role):
    if candidate is None or candidate["id"] in ledger.tried:
        return None, False
    ledger.charge("candidate_precheck")
    ledger.tried.add(candidate["id"])
    measured = check_generated(candidate)
    ledger.register(candidate, role, measured)
    return measured, measured is not None and measured["label"]["qualified"] is True


def repair(ledger, record, role, seed, source_id):
    if record is None:
        return
    try:
        result, _ = physics.refine_seed(record, source_id, seed=seed, max_evals=5)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, np.linalg.LinAlgError) or str(exc) in physics.NUMERIC_GEOMETRY_REJECTIONS:
            return
        raise
    if result["spec"] == record["spec"]:
        return
    pair = record["drive_pair"]
    travel = result.get("delta_deg", record["delta_deg"])
    if result.get("drive_pair") != pair or not result["feasible"]:
        frames, _, _ = physics.refiner._trace(result["task"], result["spec"], .25, 5.)
        if len(frames) > 1:
            series = physics.angle_series(frames, pair)
            travel = math.degrees(float(series[-1] - series[0]))
    result.update(drive_pair=pair, delta_deg=travel, id=physics.identity([result["spec"], pair, travel]),
                  candidate_source="local_refinement")
    evaluate_candidate(ledger, result, role)


def query_row(role, task, parent, observation):
    aircraft = task["aircraft"]
    graph = role["graph"]
    pair = parent["drive_pair"]
    joints, cut = parent["spec"]["joint_positions_mm"], parent["spec"]["cut"]
    travel = parent["delta_deg"]
    frames = physics.keyframes(observation) if observation else []
    witness = observation["label"]["first_contact_witness"] if observation else None
    return {**{k: role[k] for k in ("role_graph_id", "body_count", "joint_count", "deg_G", "deg_W")},
            **{k: aircraft[k] for k in ("H", "LG", "LW", "r")},
            "bodies": graph["body_ids"], "pairs": graph["joint_pairs"],
            "target_fold_angle_deg": task["target_fold_angle_deg"], "initial_joints": joints, "cut": cut,
            "delta_deg": travel, "drive_pair": pair, "keyframes": frames, "first_contact_witness": witness}


def restore_deployed_sites(record):
    """Move out-of-domain points toward the interior of their existing installation domain."""
    task, spec = record["task"], record["spec"]
    ac, cut = task["aircraft"], spec["cut"]
    r = ac["r"]
    co, si = (1. - r * r) / (1. + r * r), 2. * r / (1. + r * r)
    reference = np.array([0., 150.])
    normal = np.array([-si, co])
    lo, hi = ac["lower_normal_level"], ac["lower_normal_level"] + ac["H"]
    bounds = [np.array([-1., 0.]), np.array([1., 0.]), -normal, normal]
    limits = [ac["LG"], ac["LW"], -lo, hi]
    tol = 8. * task["sampling"]["tolerance_mm"]
    points = np.asarray(spec["joint_positions_mm"], dtype=float)
    restored = []
    for original, pair in zip(points, spec["graph"]["joint_pairs"]):
        point = original - reference
        limits_here = list(limits)
        bounds_here = list(bounds)
        x = .5 * (ac["LW"] - ac["LG"])
        if "G" in pair or "W" in pair:
            sign = 1. if "G" in pair else -1.
            bounds_here.append(sign * np.array([1., cut["s"]]))
            limits_here.append(sign * cut["x0_mm"])
            x = -.5 * ac["LG"] if sign > 0. else .5 * ac["LW"]
        anchor = np.array([x, (.5 * (hi + lo) + si * x) / co])
        inequalities = np.asarray(bounds_here)
        limit = np.asarray(limits_here) - tol
        actual, interior = inequalities @ point, inequalities @ anchor
        excess = actual > limit
        if excess.any() and (interior < limit).all():
            blend = np.max((actual[excess] - limit[excess]) / (actual[excess] - interior[excess]))
            original = (1. - blend) * point + blend * anchor + reference
        restored.append(original.tolist())
    updated = {**spec, "joint_positions_mm": restored}
    return {**record, "spec": updated, "id": physics.identity(
        [physics.task_key(task), updated, record["drive_pair"], record["delta_deg"]])}


def packed_conditions(rows, device):
    encoded = [encode_condition(row, direct=False) for row in rows]
    return {key: torch.as_tensor(np.stack([item[key] for item in encoded]), device=device)
            for key in encoded[0]}


def ranking_scores(critic, condition, actions):
    prediction = critic(condition, actions)
    return prediction_scores(critic, prediction)


def prediction_scores(critic, prediction):
    return critic.probability(prediction) + .25 * prediction["rank"].sigmoid()


def ranked_index(critic, condition, actions):
    return int(ranking_scores(critic, condition, actions).argmax())


@torch.no_grad()
def initial_scores(ledger, proposals, task, critic, device):
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    start = time.perf_counter()
    condition = packed_conditions([query_row(role, task, record, None)
                                   for record, role, _ in proposals], device)
    actions = torch.zeros((len(proposals), ACTION_SIZE), device=device)
    scores = ranking_scores(critic, condition, actions).cpu()
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    ledger.inference_seconds += time.perf_counter() - start
    return scores


def centered_cut_action(row, task, spec):
    """Center the cut in the widest interval certified on the observed poses."""
    action = np.zeros(ACTION_SIZE, dtype=np.float64)
    if not row.get("keyframes"):
        return action
    intervals, _, _ = physics.refiner.full_path_cut_intersection(task, spec, row["keyframes"])
    lower, upper = task["cut_bounds"]["x0_mm"]
    margin = 8. * task["sampling"]["tolerance_mm"]
    slope = row["cut"]["s"]
    for (x, y), pair in zip(row["initial_joints"], row["pairs"]):
        intercept = x + slope * (y - 150.)
        if "G" in pair:
            lower = max(lower, intercept + margin)
        if "W" in pair:
            upper = min(upper, intercept - margin)
    allowed = [(max(lo, lower), min(hi, upper)) for lo, hi in intervals]
    lo, hi = max(allowed, key=lambda interval: interval[1] - interval[0], default=(0., 0.))
    if lo < hi:
        action[-3] = (lo + (hi - lo) / 2. - row["cut"]["x0_mm"]) / row["H"]
    return action


@torch.no_grad()
def repair_candidates(ledger, row, task, weights, seed, visit, device, policy):
    generator, _, scale = weights
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    started = time.perf_counter()
    condition = packed_conditions([row], device)
    flow_condition = {key: value.expand(FLOW_BATCH, *value.shape[1:]) for key, value in condition.items()}
    rng = torch.Generator(device=device).manual_seed(seed * 100_003 + visit)
    prior = policy["prior_scale"] * torch.randn((FLOW_BATCH, ACTION_SIZE), generator=rng, device=device)
    steps = prior.new_tensor(FLOW_SCALES).clamp(max=policy["repair_fraction"])
    steps = steps.repeat_interleave(FLOW_SUGGESTIONS_PER_SCALE).unsqueeze(1)
    flow_actions = (generator.sample(flow_condition, prior) * scale * steps).cpu().numpy()
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    ledger.inference_seconds += time.perf_counter() - started

    candidates, projected = [], []
    coordinates = action_coordinates(row, direct=False)
    base = from_action(row, np.zeros(ACTION_SIZE), False, task=task)
    ledger.charge("cut_interval_check")
    actions = [*flow_actions, centered_cut_action(row, task, base["spec"])]
    for index, action in enumerate(actions):
        candidate = from_action(row, action, False, task=task)
        ledger.charge("deployment_projection")
        candidate = restore_deployed_sites(candidate)
        candidate["candidate_source"] = "cut_recentering" if index == FLOW_BATCH else "flow_repair"
        spec = candidate["spec"]
        candidates.append(candidate)
        projected.append(coordinates.encode({"initial_joints": spec["joint_positions_mm"], "cut": spec["cut"],
                                              "delta_deg": candidate["delta_deg"]}))
    candidates.append({**base, "candidate_source": "unchanged"})
    projected.append(np.zeros(ACTION_SIZE, dtype=np.float32))
    return candidates, condition, torch.as_tensor(np.stack(projected), device=device)


@torch.no_grad()
def score_repairs(ledger, critic, condition, actions):
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    started = time.perf_counter()
    encoded = tuple(x.expand(len(actions), *x.shape[1:]) for x in critic.encoder(condition))
    prediction = critic.predict(encoded, actions, condition["action_valid"], condition["joint_valid"])
    scores = prediction_scores(critic, prediction).cpu()
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    ledger.inference_seconds += time.perf_counter() - started
    return scores


def repair_top_one(ledger, row, task, weights, seed, visit, device, policy):
    if getattr(weights[0], "guided", False):
        from folding_mechanism.generative.guided_proposals import guided_repair_candidates

        steps = np.repeat(np.minimum(FLOW_SCALES, policy["repair_fraction"]), FLOW_SUGGESTIONS_PER_SCALE)
        candidates, condition, actions = guided_repair_candidates(
            ledger, row, task, weights, seed, visit, device, policy, steps)
    else:
        candidates, condition, actions = repair_candidates(ledger, row, task, weights, seed, visit, device, policy)
    scores = score_repairs(ledger, weights[1], condition, actions)
    return candidates[preferred_action(scores, policy.get("min_action_gain", 0.))]


def preferred_action(scores, margin):
    if len(scores) == 1:
        return 0
    index = int(scores[:-1].argmax())
    return index if float(scores[index] - scores[-1]) > margin else len(scores) - 1


@torch.no_grad()
def failure_priorities(ledger, critic, rows, device):
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    started = time.perf_counter()
    condition = packed_conditions(rows, device)
    prediction = critic(condition, torch.zeros((len(rows), ACTION_SIZE), device=device))
    scores = (prediction_scores(critic, prediction) + .25 * prediction["quantiles"][:, 0, 1]).cpu()
    (torch.cuda.synchronize() if torch.cuda.is_available() else None)
    ledger.inference_seconds += time.perf_counter() - started
    return scores.tolist()


def deployed_initial(ledger, record):
    ledger.charge("batch_initial_geometry")
    try:
        rec = physics.canonical_record(record)
        geom = physics.build_geometry(rec["task"], rec["spec"])
        return screen_deployment(geom)["allowed"]
    except (ValueError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, np.linalg.LinAlgError) or str(exc) in physics.NUMERIC_GEOMETRY_REJECTIONS:
            return False
        raise


def trial(task, questions, seed, arm, archived, weights, device, eval_limit, seconds, policy=None,
          *, static_prefilter=None):
    roles = role_order(questions, seed)
    ledger = Budget(eval_limit, seconds)
    visit = Counter()
    warm = arm == "warm_start" or arm.endswith("-warm")
    learned = arm not in ("baseline_phys", "warm_start")
    guided = learned and weights is not None and getattr(weights[0], "guided", False)
    policy = policy or {"prior_scale": 1., "repair_fraction": 1.}
    candidate_batch_sizes = []
    closed_attempts = 0
    stop_reason = "budget"
    archive_sizes = {role["role_graph_id"]: len(archived.get(role["role_graph_id"], ())) for role in roles}
    archive_stream = ((role, index) for index in range(max(archive_sizes.values(), default=0))
                      for role in roles if index < archive_sizes[role["role_graph_id"]])
    initial_pool = []
    archive_exhausted = False
    pending_failures = []
    repair_outcomes = []

    def process_failures():
        if not pending_failures:
            return
        scores = failure_priorities(ledger, weights[1], [entry[-1] for entry in pending_failures], device)
        chosen = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        for index in chosen:
            turn, initial, role, source, before, row = pending_failures[index]
            candidate = repair_top_one(ledger, row, task, weights, seed, turn, device, policy)
            start = before["label"]["last_clear_angle_deg"]
            incumbent = initial
            angle = start
            hit = False
            if candidate["candidate_source"] != "unchanged":
                after, hit = evaluate_candidate(ledger, candidate, role)
                angle = after["label"]["last_clear_angle_deg"] if after is not None else None
                if hit or (angle is not None and angle > start):
                    incumbent = candidate
            repair_outcomes.append({"before": start, "after": angle, "hit": hit,
                                    "candidate_source": candidate["candidate_source"]})
            if not hit:
                repair(ledger, incumbent, role, seed + turn, source or initial["id"])
        pending_failures.clear()

    def refine_frontier():
        ledger.draining = True
        try:
            process_failures()
        finally:
            ledger.draining = False

    def next_initial():
        nonlocal closed_attempts
        if warm:
            pair = next(archive_stream, None)
            if pair is None:
                return None
            role, attempt = pair
            closed_attempts += 1
            ledger.charge("normal_coordinate_projection")
            found = warm_start(role, archived, task, attempt)
            return (*found, role) if found is not None else (None, None, role)
        role = roles[closed_attempts % len(roles)]
        if closed_attempts >= 100_000:
            return None
        closed_attempts += 1
        key = role["role_graph_id"]
        attempt = visit[key]
        visit[key] += 1
        if guided:
            from folding_mechanism.generative.guided_proposals import guided_initial

            return guided_initial(ledger, role, task, weights, seed, attempt, device, policy), None, role
        return cold_start(role, task, seed, attempt, cache), None, role

    try:
        with ledger.instrument():
            ledger.charge("task_geometry_preparation")
            cache = None if warm or guided else physics.constructor.prepare_task_cache(task)
            for turn in range(100_000):
                if ledger.exhausted():
                    refine_frontier()
                    break
                if learned:
                    initial_pool[:] = [(score, proposal) for score, proposal in initial_pool
                                    if proposal[0]["id"] not in ledger.tried]
                    offered = []
                    seen = {proposal[0]["id"] for _, proposal in initial_pool}
                    while not archive_exhausted and len(initial_pool) + len(offered) < INITIAL_BATCH:
                        fresh = next_initial()
                        if fresh is None:
                            archive_exhausted = True
                            break
                        candidate, root, candidate_role = fresh
                        if (candidate is not None and candidate["id"] not in seen
                                and candidate["id"] not in ledger.tried and deployed_initial(ledger, candidate)):
                            offered.append((candidate, candidate_role, root))
                            seen.add(candidate["id"])
                    if offered:
                        candidate_batch_sizes.append(len(offered))
                        scores = initial_scores(ledger, offered, task, static_prefilter, device)
                        initial_pool.extend(zip(scores.tolist(), offered))
                    if not initial_pool:
                        refine_frontier()
                        raise FinishTrial("archive_exhausted" if warm else "generation_exhausted")
                    index = max(range(len(initial_pool)), key=lambda i: initial_pool[i][0])
                    _, (initial, role, source) = initial_pool.pop(index)
                else:
                    fresh = next_initial()
                    if fresh is None:
                        raise FinishTrial("archive_exhausted" if warm else "generation_exhausted")
                    initial, source, role = fresh
                if initial is None:
                    continue
                before, hit = evaluate_candidate(ledger, initial, role)
                if hit:
                    continue
                if not learned:
                    repair(ledger, initial, role, seed + turn, source or initial["id"])
                elif (before is not None and len(before["frames"]) > 1
                      and before["label"]["first_contact_witness"]):
                    row = query_row(role, task, initial, before)
                    pending_failures.append((turn, initial, role, source, before, row))
                    if len(pending_failures) == FAILURE_BATCH:
                        refine_frontier()
            refine_frontier()
    except FinishTrial as exc:
        stop_reason = str(exc) or stop_reason
        if pending_failures:
            with ledger.instrument():
                refine_frontier()
    counts = Counter(row["kind"] for row in ledger.rows)
    return {"arm": arm, "seed": seed, "task": [task["target_fold_angle_deg"], task["aircraft"]["H"]],
            "roles": len(roles), "elapsed": ledger.elapsed(), "physical_evaluations": ledger.evaluations,
            "search_motion_sims": ledger.motion_simulations, "search_seconds": ledger.elapsed(),
            "reduction_simulations": ledger.reduction_simulations, "audit_seconds": ledger.audit_seconds,
            "audit_unresolved": ledger.audit_unresolved,
            "constructor_draws": ledger.constructor_draws, "stop_reason": stop_reason,
            "guided_closed": len(ledger.closure_residuals),
            "maximum_guided_closure_residual_mm": max(ledger.closure_residuals, default=None),
            "initial_rank_batches": candidate_batch_sizes, "construction_or_projection_attempts": closed_attempts,
            "gpu_inference_seconds": ledger.inference_seconds,
            "physical_counts": {kind: count for kind, count in counts.items() if kind in PHYSICAL_OPERATIONS},
            "auxiliary_geometry_checks": ledger.auxiliary_geometry_checks,
            "auxiliary_geometry_counts": {kind: count for kind, count in counts.items() if kind not in PHYSICAL_OPERATIONS},
            "operations": ledger.rows, "observations": ledger.observations, "repair_outcomes": repair_outcomes}


def compute_metrics(result, *, evaluations=None, motion_simulations=None, seconds=None):
    rows = [row for row in result["observations"]
            if (evaluations is None or row["evaluations"] <= evaluations)
            and (motion_simulations is None or row["search_motion_sims"] <= motion_simulations)
            and (seconds is None or row["search_seconds"] <= seconds)]
    hits = [row for row in rows if row["qualifies"]]
    first = hits[0] if hits else {}
    family_counts = defaultdict(Counter)
    for row in rows:
        group = "/".join(map(str, row["family"]))
        family_counts[group]["samples"] += 1
        family_counts[group]["qualified"] += int(row["qualifies"])
        if row["first_contact"]:
            family_counts[group][row["first_contact"]] += 1
    return {"hit": bool(hits), "candidates": len(rows), "qualified_candidates": len(hits),
            "first_evaluations": first.get("evaluations"), "first_motion_simulations": first.get("search_motion_sims"),
            "first_seconds": first.get("search_seconds"),
            "topology_count": len({row["role"] for row in hits}),
            "family_count": len({tuple(row["family"]) for row in hits}),
            "best": best_geometry(hits), "family_counts": dict(family_counts)}


def add_budget_snapshots(result, eval_limit=EVAL_LIMITS[-1]):
    eval_limits = sorted(set(EVAL_LIMITS) | {eval_limit})
    result["motion_sim_snapshots"] = {
        b: {**compute_metrics(result, motion_simulations=b), "budget_reached": result["search_motion_sims"] >= b}
        for b in eval_limits
    }
    result["wall_snapshots"] = {s: compute_metrics(result, seconds=s) for s in TIME_LIMITS}
    return result


def network_weights(seed, motion, device):
    folder = BasePrior / "fits" / f"{seed}-{'motion' if motion else 'static'}"
    run = physics.read_json(folder / "summary.json")
    if not run["complete"] or run["seed"] != seed or run["motion"] != motion:
        raise ValueError("comparison requires both independently stopped networks")
    flow = torch.load(folder / "best_generator.pt", weights_only=True, map_location=device)
    rank = torch.load(folder / "best_critic.pt", weights_only=True, map_location=device)
    if flow["run"] != rank["run"] or run["critic_run"] != rank["critic_run"]:
        raise ValueError("incompatible repair and ranking checkpoints")
    generator = Generator(motion, dropout=.15, repair_only=True).to(device).eval()
    critic = Critic(motion).to(device).eval()
    generator.load_state_dict(flow["model"])
    critic.load_state_dict(rank["model"])
    return generator, critic, flow["action_scale"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-check", action="store_true")
    parser.add_argument("--calibrate-repairs", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Run comparisons for one trained seed")
    parser.add_argument("--task", metavar="ANGLE-H")
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument("--eval-limit", type=int, default=EVAL_LIMITS[-1])
    args = parser.parse_args()
    while (RUN / ".cutover-in-progress").is_file():
        time.sleep(.25)
    frozen = physics.OUT / "phase-b-final"
    manifest = physics.read_json(frozen / "manifest.json")
    division = manifest["division"]
    tasks = division["test_tasks"]
    if args.task:
        tasks = [(angle, height) for angle, height in tasks if args.task == f"{angle}-{height}"]
        if not tasks:
            parser.error("--task must be one of the frozen comparison tasks")
    if args.eval_limit < 1:
        parser.error("--eval-limit must be positive")
    tracks = {args.track: TRACKS[args.track]} if args.track else TRACKS
    if args.calibrate_repairs:
        from stage1_slice import calibrate as validate
        validate()
        return
    test_topologies = set(division["test_topologies"])
    roles = physics.role_atlas()
    withheld = test_topologies | set(division["validation_archive_roles"])
    archives = defaultdict(list)
    for record in load_pool().values():
        role_id = record["role_graph_id"]
        if role_id not in withheld and record["drive_tier"] == "FIXED_WING_G":
            archives[role_id].append(record)
    for donor in archives.values():
        donor.sort(key=lambda record: (record["metrics"][F], record["metrics"][K], record["metrics"][T]))
    cohorts = {"cold": [roles[role] for role in sorted(test_topologies)],
               "warm": [roles[role] for role in sorted(archives)]}
    if args.physical_check:
        role = next(role for role in roles.values() if role["body_count"] == 4)
        checks = [add_budget_snapshots(trial(physics.task_at(135, 300), [role], 42, arm,
                                            archives, None, None, 50, 1.))
                  for arm in ("baseline_phys", "warm_start")]
        physics.atomic_json(RUN / "physical_check.json", checks)
        print([(r["arm"], r["physical_counts"]) for r in checks], flush=True)
        return
    device = gpu_device()
    output = RUN / ("comparisons" if args.eval_limit == EVAL_LIMITS[-1] else f"comparisons-{args.eval_limit}")
    output.mkdir(exist_ok=True)
    calibration_path = RUN / "validation_policies.json"
    chosen = physics.read_json(calibration_path) if calibration_path.is_file() else {}
    if chosen.get("protocol") != REPAIR_PROTOCOL or not chosen.get("gate_passed"):
        raise ValueError("run BasePrior validation before comparisons")
    policy = chosen["policy"]
    for seed in SEEDS if args.seed is None else (args.seed,):
        models = {motion: network_weights(seed, motion, device) for motion in (False, True)}
        shared = models[False][1]
        for angle, height in tasks:
            for track, arms in tracks.items():
                order = np.random.default_rng([seed, angle, height, int(track == "warm")]).permutation(arms)
                for arm in order:
                    path = output / f"{angle}-{height}-{track}-{seed}-{arm}.json"
                    if path.is_file() and physics.read_json(path).get("repair_protocol") == REPAIR_PROTOCOL:
                        continue
                    motion = arm.startswith("cold_prior")
                    model = models[motion] if arm.startswith(("static_prior", "cold_prior")) else None
                    result = trial(physics.task_at(angle, height), cohorts[track], seed, arm, archives,
                                   model, device, args.eval_limit, TIME_LIMITS[-1], policy,
                                   static_prefilter=shared)
                    result.update(domain=track, repair_protocol=REPAIR_PROTOCOL, eval_limit=args.eval_limit)
                    add_budget_snapshots(result, args.eval_limit)
                    physics.atomic_json(path, result)
                    print(path.name, result["physical_evaluations"], result["elapsed"], flush=True)


if __name__ == "__main__":
    main()
