"""Test in-place lower-order skeletons and select task-level Pareto representatives."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from spatial_folding_wing.dual_route_v13.adapters import ENUM
from spatial_folding_wing.postcheck_v86.virtual import rings

from .driven_review import DENSE_STEP_DEG, DrivenBranch, trace_driven
from .shared_geometry import build_geometry, declare_port_paths, resolve_member_geometry, review_trajectory, screen_deployment

OBJECTIVES = (
    "peak_joint_reaction_N", "velocity_condition_number_peak",
    "kinematically_derived_unit_load_input_torque_Nm",
)


@dataclass(frozen=True)
class Skeleton:
    bodies: tuple
    edges: tuple  # Original joint index followed by its two retained owners.
    operations: tuple = ()

    @property
    def pairs(self):
        return tuple((a, b) for _, a, b in self.edges)


def _valid(skeleton):
    bodies, pairs = skeleton.bodies, skeleton.pairs
    if len(bodies) not in (4, 6) or 3 * (len(bodies) - 1) - 2 * len(pairs) != 1:
        return False
    counts = Counter(body for pair in pairs for body in pair)
    if any(counts[b] < 2 for b in bodies) or len(set(map(frozenset, pairs))) != len(pairs):
        return False
    connected = {"G"}
    for _ in bodies:
        for a, b in pairs:
            if a in connected or b in connected:
                connected.update((a, b))
    return connected == set(bodies)


def _smaller(skeleton, near_pairs):
    bodies, edges = skeleton.bodies, skeleton.edges
    internal = [b for b in bodies if b not in ("G", "W")]
    for a, b in combinations(internal, 2):
        removed = {a, b}
        incident = [(j, u, v) for j, u, v in edges if {u, v} & removed]
        if len(incident) == 3 and any({u, v} == removed for _, u, v in incident):
            yield Skeleton(tuple(u for u in bodies if u not in removed),
                           tuple(edge for edge in edges if edge not in incident),
                           (*skeleton.operations, ("REMOVE_RRR_DYAD", a, b)))
    for cycle, indices in rings(bodies, skeleton.pairs):
        if {"G", "W"} <= set(cycle):
            yield Skeleton(tuple(u for u in bodies if u in cycle),
                           tuple(edges[i] for i in sorted(indices)),
                           (*skeleton.operations, ("KEEP_FOUR_BODY_LOOP", *cycle)))
    for a, b in near_pairs:
        if not {a, b} <= set(bodies) or {a, b} == {"G", "W"}:
            continue
        keep, merge = (b, a) if b in ("G", "W") else (a, b)
        for drop in internal:
            if drop in (a, b):
                continue
            welded = []
            for joint, u, v in edges:
                if drop in (u, v) or {u, v} == {keep, merge}:
                    continue
                welded.append((joint, keep if u == merge else u, keep if v == merge else v))
            yield Skeleton(tuple(u for u in bodies if u not in (merge, drop)), tuple(welded),
                           (*skeleton.operations, ("WELD_BODY_PAIR_AND_REMOVE_SUPPORT", keep, merge, drop)))
    loop_pairs = {tuple(sorted(skeleton.pairs[i])) for _, ids in rings(bodies, skeleton.pairs) for i in ids
                  if set(skeleton.pairs[i]) <= set(internal)}
    for first, second in combinations(dict.fromkeys([*near_pairs, *sorted(loop_pairs)]), 2):
        if len(set(first + second)) != 4 or not set(first + second) <= set(bodies):
            continue
        if any(set(pair) == {"G", "W"} for pair in (first, second)):
            continue
        replacement = {}
        for a, b in (first, second):
            keep, merge = (b, a) if b in ("G", "W") else (a, b)
            replacement[merge] = keep
        merged_bodies = tuple(body for body in bodies if body not in replacement)
        merged_edges = [(j, replacement.get(a, a), replacement.get(b, b)) for j, a, b in edges]
        merged_edges = tuple(edge for edge in merged_edges if edge[1] != edge[2])
        retained_count = (3 * (len(merged_bodies) - 1) - 1) // 2
        for retained in combinations(merged_edges, retained_count):
            removed = tuple(j for j, _, _ in edges if j not in {site for site, _, _ in retained})
            yield Skeleton(merged_bodies, retained,
                           (*skeleton.operations, ("WELD_PAIRS_AND_RELEASE_JOINTS", first, second, removed)))


def candidate_skeletons(adapter, relative_spans):
    """Enumerate lower-order graph witnesses using the existing joint sites."""
    source = Skeleton(tuple(adapter.bodies), tuple((i, a, b) for i, (a, b) in enumerate(adapter.pairs, 1)))
    near_pairs = [tuple(sorted(row["pair"])) for row in relative_spans[:2]]
    queue = [source]
    candidates = {}
    for parent in queue:
        for child in _smaller(parent, near_pairs):
            key = (child.bodies, tuple((j, *sorted((a, b))) for j, a, b in child.edges))
            if key in candidates or not _valid(child):
                continue
            candidates[key] = child
            if len(child.bodies) > 4:
                queue.append(child)
    return sorted(candidates.values(), key=lambda child:len(child.bodies))


def _bound_spec(geom, skeleton):
    old_joints = [f"J{j}" for j, _, _ in skeleton.edges]
    from_source = {j:f"J{i}" for i, j in enumerate(old_joints, 1)}
    spec = {"family":ENUM, "model_profile":geom.spec["model_profile"], "cut":geom.spec["cut"],
            "graph":{"body_ids":list(skeleton.bodies), "joint_pairs":[list(pair) for pair in skeleton.pairs]},
            "joint_positions_mm":[geom.built["initial_joints"][j].tolist() for j in old_joints]}
    spec = declare_port_paths(geom.task, spec)
    for body, shape in geom.spec.get("physical_members", {}).items():
        ports = [j for j, a, b in skeleton.edges if body in (a, b)]
        original_ports = set(geom.adapter.owner_joints[body])
        if body not in skeleton.bodies or {f"J{j}" for j in ports} != original_ports:
            continue
        carried = dict(shape)
        for field in ("ports", "outline_ports"):
            if field in shape:
                carried[field] = [from_source[j] for j in shape[field]]
        for field in ("segments", "removed_edges"):
            if field in shape:
                carried[field] = [[from_source[j] for j in edge] for edge in shape[field]]
        spec["physical_members"][body] = carried
    return spec, old_joints


def _metric_values(transmission):
    if transmission.get("status") != "CHECKED":
        return None
    values = tuple(transmission.get(key) for key in OBJECTIVES)
    return values if all(isinstance(v, (int, float)) and math.isfinite(v) for v in values) else None


def _drive_trials(geom, preferred_pair, drive_limits):
    target = geom.task["target_fold_angle_deg"]
    pairs = [pair for pair in geom.adapter.pairs if {"G", "W"} & set(pair)]
    pairs.sort(key=lambda p:frozenset(p) != frozenset(preferred_pair))
    stroke_limit = float(drive_limits.get("maximum_input_stroke_deg", 360.))
    for pair in pairs:
        owner = "G" if "G" in pair else "W"
        ordered = (owner, next(other for other in pair if other != owner))
        if drive_limits.get("drive_pair") and set(ordered) != set(drive_limits["drive_pair"]):
            continue
        try:
            branch = DrivenBranch(geom, ordered)
            jacobian = branch.system(np.zeros(branch.n), 0., jacobian=True)
            rhs = np.zeros(branch.n)
            rhs[-1] = 1.
            rate = np.linalg.solve(jacobian, rhs)[branch.slots["W"]+2]
        except (ValueError, np.linalg.LinAlgError) as error:
            yield ordered, None, str(error)
            continue
        directions = (1., -1.) if rate == 0. else (math.copysign(1., target * rate),)
        for direction in directions:
            yield ordered, direction * stroke_limit, None


def _run_drive(geom, pair, stroke):
    from .physical_review import sampled_geometry_coverage

    frames, _, failure = trace_driven(geom, pair, stroke, fold_step_deg=DENSE_STEP_DEG,
                                     certify_intervals=False)
    trajectory = review_trajectory(geom, frames, sampling_source="REDUCED_DRIVEN_CLOSED_CHAIN")
    coverage = sampled_geometry_coverage(geom, frames, trajectory, failure)
    return frames, trajectory, coverage


def _try_shape_repair(geom, pair, stroke, trajectory):
    failed = trajectory["first_contact"]
    if failed is None or not geom.polygons:
        return None
    parts = {edge for _, edges in geom.polygons.values() for edge in edges}
    if not any(parts.intersection(w["pair"]) for w in failed["contacts"]):
        return None
    frames, _, _ = trace_driven(geom, pair, stroke, fold_step_deg=DENSE_STEP_DEG,
                                certify_intervals=False, stop_at_contact=False)
    if len(frames) < 2:
        return None
    spec, evidence = resolve_member_geometry(geom.task, geom.spec, frames)
    return (build_geometry(geom.task, spec), evidence) if evidence["status"] == "SAMPLED_CLEAR" else None


def review_reduction(geom, drive_pair, functional, transmission):
    """Replay each in-place skeleton under the same task and unit output couple."""
    from .physical_review import evaluate_transmission

    trials = []
    parent_values = _metric_values(transmission)
    if parent_values is None:
        return {"status":"ORIGINAL_TRANSMISSION_UNRESOLVED", "reducible":None, "trials":[]}
    spans = functional["all_body_pair_spans_deg"]
    drive_limits = geom.task.get("drive_constraints", {})
    for skeleton in candidate_skeletons(geom.adapter, spans):
        row = {"body_count":len(skeleton.bodies), "operations":skeleton.operations, "drives":[]}
        trials.append(row)
        try:
            spec, joints = _bound_spec(geom, skeleton)
            lower = build_geometry(geom.task, spec)
            row.update(spec=spec, retained_original_joints=joints, deployment=screen_deployment(lower))
        except (KeyError, ValueError) as error:
            row.update(status="SKELETON_BUILD_UNRESOLVED", reason=str(error))
            continue
        if not row["deployment"]["allowed"] and row["deployment"]["reason"] != "CONTACT":
            row["status"] = "DEPLOYMENT_REJECTED"
            continue
        for pair, stroke, error in _drive_trials(lower, drive_pair, drive_limits):
            attempt = {"drive_pair":list(pair), "signed_input_limit_deg":stroke}
            row["drives"].append(attempt)
            if error:
                attempt.update(status="STARTUP_UNRESOLVED", reason=error)
                continue
            used = lower
            try:
                reduced_frames, trajectory, coverage = _run_drive(used, pair, stroke)
                shape = _try_shape_repair(used, pair, stroke, trajectory)
                if shape is not None:
                    used, shape_evidence = shape
                    attempt.update(repaired_spec=used.spec, member_shape_evidence=shape_evidence)
                    reduced_frames, trajectory, coverage = _run_drive(used, pair, stroke)
            except (ValueError, np.linalg.LinAlgError) as exc:
                attempt.update(status="DRIVE_UNRESOLVED", reason=str(exc))
                continue
            attempt.update(geometry_id=used.signature, trajectory_geometry=trajectory, sampled_admission=coverage)
            if not coverage["covered"] or not screen_deployment(used)["allowed"]:
                attempt["status"] = "GEOMETRY_OR_BRANCH_NOT_QUALIFIED"
                continue
            lower_mechanics = evaluate_transmission(used, reduced_frames[:trajectory["pose_count"]], pair)
            values = _metric_values(lower_mechanics)
            attempt.update(transmission=lower_mechanics)
            if values is None or not lower_mechanics.get("input_order_consistent"):
                attempt["status"] = "MECHANICS_UNRESOLVED"
                continue
            comparison = {key:{"lower":low, "original":high, "no_worse":low <= high,
                               "lower_over_original":low / high if high else None}
                          for key, low, high in zip(OBJECTIVES, values, parent_values, strict=True)}
            attempt.update(comparison=comparison, status="NO_WORSE" if all(v["no_worse"] for v in comparison.values())
                           else "WORSE_TRANSMISSION")
            if attempt["status"] == "NO_WORSE":
                row["status"] = "REDUCIBLE_WITNESS"
                return {"status":"IN_PLACE_LOWER_ORDER_WITNESS", "reducible":True,
                        "closest_body_pairs":spans[:2], "trials":trials,
                        "witness":{"trial_index":len(trials)-1, "drive_index":len(row["drives"])-1}}
        row["status"] = "NO_QUALIFYING_DRIVE"
    return {"status":"NO_QUALIFYING_IN_PLACE_SKELETON" if trials else "NO_IN_PLACE_SKELETON",
            "reducible":False, "closest_body_pairs":spans[:2], "trials":trials}


def select_pareto_representatives(rows):
    """Apply strict coordinate-wise dominance within a common external task."""
    from .physical_review import is_qualified_review

    groups = {}
    result = []
    for row in rows:
        review = {**row.get("review", {}), "inRepresentativeSet":False, "dominated_by_candidate_id":None}
        values = _metric_values(review.get("transmission", {}))
        eligible = is_qualified_review(review) and review.get("structural_reduction", {}).get("reducible") is False
        entry = {**row, "review":review, "pareto_objectives":None}
        result.append(entry)
        if eligible and values is not None:
            vector = (row["body_count"], *values)
            entry["pareto_objectives"] = list(vector)
            groups.setdefault(row["task_fingerprint"], []).append((vector, entry))
    for group in groups.values():
        def dominates(a, b):
            return a != b and all(x <= y for x, y in zip(a, b, strict=True))

        ordered = sorted(group, key=lambda item:(item[0], item[1]["candidate_id"]))
        front = [pair for pair in ordered if not any(dominates(v, pair[0]) for v, _ in ordered)]
        for vector, entry in ordered:
            champion = next((r["candidate_id"] for v, r in front if dominates(v, vector)), None)
            entry["review"].update(inRepresentativeSet=champion is None, dominated_by_candidate_id=champion)
    return result
