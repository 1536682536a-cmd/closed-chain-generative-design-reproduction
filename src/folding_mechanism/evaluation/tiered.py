"""Use one coarse gate and the frozen dense verifier across all search arms."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np

from folding_mechanism.evaluation import benchmark as bench
from folding_mechanism.physics import corpus as physics
from folding_mechanism.generative import guided_proposals as reference_proposals
from folding_mechanism.generative import repair_guidance
from spatial_folding_wing.task_topology.driven_review import trace_driven
from spatial_folding_wing.task_topology.shared_geometry import review_trajectory, screen_deployment


COARSE_STEP_DEG = 2.
COARSE_LIMITS = (100, 250, 500)
DENSE_LIMITS = (1, 5, 10, 25, 100, 250, 500)
TIME_LIMITS = (15, 30, 60, 180, 300)
_ALLOWED_SAMPLED_TRACE = "SAME_BRANCH_BOUND_MISSING_SAMPLED_SOLVE"
_original_query_row = bench.query_row


def coarse_check(record, charge):
    """Return sampled prefix and first contact, or a full sampled pass."""
    try:
        canonical = physics.canonical_record(record)
        geom = physics.build_geometry(canonical["task"], canonical["spec"])
        deployment = screen_deployment(geom)
        if not deployment["allowed"]:
            witness = next(iter(deployment.get("pose", {}).get("contacts", ())), None)
            return False, {"geom": geom, "frames": [],
                           "label": {"status": deployment["reason"], "qualified": False,
                                     "last_clear_angle_deg": 0., "first_contact_witness": witness}}
        charge("coarse_path")
        frames, _, failure = trace_driven(
            geom, record["drive_pair"], record["delta_deg"], step_deg=COARSE_STEP_DEG,
            fold_step_deg=COARSE_STEP_DEG, certify_intervals=False, refine_depth=0,
        )
        path = review_trajectory(geom, frames)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, np.linalg.LinAlgError) or str(exc) in physics.NUMERIC_GEOMETRY_REJECTIONS:
            return False, None
        raise

    witness = next(iter((path["first_contact"] or {}).get("contacts", ())), None)
    safe_count = path["last_sampled_clear_index"] + 1
    safe = frames[:safe_count]
    branch_ready = not failure or failure["reason"] == _ALLOWED_SAMPLED_TRACE
    passed = (path["target_sampled"] and safe_count == path["pose_count"] and len(safe) > 1
              and branch_ready and not path["first_contact"]
              and not path["first_numerical_uncertainty"] and not path["departure_violation"])
    return passed, {
        "geom": geom, "frames": safe,
        "label": {"status": "COARSE_PASS" if passed else "COARSE_CONTACT" if witness else "COARSE_UNRESOLVED",
                  "qualified": False if witness else None,
                  "last_clear_angle_deg": abs(path["last_sampled_clear_angle_deg"] or 0.),
                  "first_contact_witness": witness,
                  "first_contact_bracket_deg": (path["first_contact"] or {}).get("bracket_deg"),
                  "trace_failure": failure},
    }


class Budget(bench.Budget):
    """Track candidate checks separately from the refiner's internal path surveys."""

    def __init__(self, maximum, seconds):
        super().__init__(maximum, seconds)
        self.coarse_sims = 0
        self.dense_sims = 0
        self.refinement_sims = 0
        self.coarse_passes = 0
        self.dense_candidates = 0
        self.coarse_s = self.dense_s = self.guide_solve_s = self.guide_recovery_s = 0.
        self.guide_recovery_sims = 0

    def exhausted(self):
        return self.coarse_sims >= self.maximum and self.elapsed() >= self.seconds

    def charge(self, kind):
        super().charge(kind)
        if self.audit_started is None:
            self.coarse_sims += int(kind == "coarse_path")
            self.dense_sims += int(kind == "driven_path")
            self.refinement_sims += int(kind == "position_controlled_path")
            self.guide_recovery_sims += int(kind == "guide_recovery_path")
        entry = self.rows[-1]
        del entry["search_motion_sims"]
        entry.update(coarse_sims=self.coarse_sims, dense_sims=self.dense_sims,
                     refinement_sims=self.refinement_sims, guide_recovery_sims=self.guide_recovery_sims)

    def register(self, record, role, checked):
        super().register(record, role, checked)
        entry = self.observations[-1]
        del entry["search_motion_sims"]
        entry.update(coarse_sims=self.coarse_sims, dense_sims=self.dense_sims,
                     verification_stage=checked["verification_stage"] if checked else None,
                     parent_guide=record.get("parent_guide"), guide_step=record.get("guide_step"),
                     prefix_keyframes=len(checked.get("keyframes", ())) if checked else 0,
                     first_contact_witness=checked["label"].get("first_contact_witness") if checked else None)


def evaluate(ledger, candidate, *, compactness=True):
    start = ledger.elapsed()
    try:
        passed, assessment = coarse_check(candidate, ledger.charge)
        if assessment is not None:
            assessment["keyframes"] = physics.keyframes(assessment) if assessment["frames"] else []
    finally:
        ledger.coarse_s += ledger.elapsed() - start
    if not passed:
        if assessment is not None:
            assessment["verification_stage"] = "coarse"
        return assessment
    ledger.coarse_passes += 1
    start = ledger.elapsed()
    try:
        # This dense check belongs to the candidate already admitted to the trial.
        # Let it finish even if the coarse trace crossed the budget boundary.
        draining = ledger.draining
        ledger.draining = True
        ledger.dense_candidates += 1
        try:
            measured = bench.check_generated(candidate, compactness=compactness)
            if measured is not None:
                measured["keyframes"] = physics.keyframes(measured) if measured.get("frames") else []
        finally:
            ledger.draining = draining
    finally:
        ledger.dense_s += ledger.elapsed() - start
    if measured is not None:
        measured["verification_stage"] = "dense"
    return measured


def evaluate_candidate(ledger, candidate, role):
    if candidate is None or candidate["id"] in ledger.tried:
        return None, False
    ledger.charge("candidate_precheck")
    ledger.tried.add(candidate["id"])
    measured = evaluate(ledger, candidate)
    if candidate.get("candidate_source") not in ("guided_initial", "guided_flow_repair"):
        candidate.pop("parent_guide", None)
        frames = measured.get("keyframes") if measured is not None else None
        if frames:
            graph = candidate["spec"]["graph"]
            row = {"H": candidate["task"]["aircraft"]["H"], "bodies": graph["body_ids"],
                   "joint_count": len(graph["joint_pairs"]), "keyframes": frames,
                   **physics.geometry_payload(candidate)}
            guide = repair_guidance.parent_guidance(row, candidate["task"], recover=False)
            if guide is not None:
                candidate["parent_guide"] = guide.tolist()
    ledger.register(candidate, role, measured)
    return measured, measured is not None and measured["label"]["qualified"] is True


def query_row(role, task, parent, observation, *, ledger=None):
    row = _original_query_row(role, task, parent, None)
    row["parent_guide"] = parent.get("parent_guide")
    if observation is not None:
        row.update(keyframes=observation["keyframes"],
                   first_contact_witness=observation["label"]["first_contact_witness"])
        if ledger is not None and row["parent_guide"] is None:
            draining = ledger.draining
            ledger.draining = True
            try:
                guide = repair_guidance.parent_guidance(row, task, geom=observation["geom"], ledger=ledger)
            finally:
                ledger.draining = draining
            row["parent_guide_attempted"] = True
            if guide is not None:
                row["parent_guide"] = parent["parent_guide"] = guide.tolist()
            last = ledger.observations[-1]
            if last["candidate_id"] == parent["id"]:
                last.update(parent_guide=row["parent_guide"], parent_guide_recovered=guide is not None)
    return row


def trial(task, roles, seed, arm, archive, model, device, policy, static_prefilter):
    with ExitStack() as hooks:
        ledger = None

        def make_budget(maximum, seconds):
            nonlocal ledger
            ledger = Budget(maximum, seconds)
            return ledger

        def query_with_budget(role, task, parent, observation):
            return query_row(role, task, parent, observation, ledger=ledger)

        for owner, name, function in (
            (bench, "Budget", make_budget), (bench, "evaluate_candidate", evaluate_candidate),
            (bench, "query_row", query_with_budget),
            (reference_proposals, "guided_initial", repair_guidance.guided_initial),
            (reference_proposals, "guided_repair_candidates", repair_guidance.guided_repair_candidates),
        ):
            hooks.enter_context(patch.object(owner, name, function))
        result = bench.trial(task, roles, seed, arm, archive, model, device,
                             COARSE_LIMITS[-1], TIME_LIMITS[-1], policy, static_prefilter=static_prefilter)
    result.pop("search_motion_sims")
    if ledger.coarse_passes != ledger.dense_candidates:
        raise ValueError("coarse pass did not receive dense verification")
    result.update(coarse_sims=ledger.coarse_sims, dense_sims=ledger.dense_sims,
                  refinement_sims=ledger.refinement_sims, coarse_passes=ledger.coarse_passes,
                  dense_candidates=ledger.dense_candidates,
                  gpu_s=result["gpu_inference_seconds"], guide_solve_s=ledger.guide_solve_s,
                  guide_recovery_s=ledger.guide_recovery_s, guide_recovery_sims=ledger.guide_recovery_sims,
                  coarse_s=ledger.coarse_s, dense_s=ledger.dense_s, audit_s=ledger.audit_seconds)
    result["other_search_s"] = max(
        0., result["search_seconds"] - sum(result[key] for key in
                                            ("gpu_s", "guide_solve_s", "guide_recovery_s", "coarse_s", "dense_s")))
    result["coarse_snapshots"] = snapshots(result, "coarse_sims", COARSE_LIMITS)
    result["dense_snapshots"] = snapshots(result, "dense_sims", DENSE_LIMITS)
    result["wall_snapshots"] = snapshots(result, "search_seconds", TIME_LIMITS)
    return result


def snapshots(result, field, budgets):
    return {str(budget): summarize(
        [row for row in result["observations"] if row[field] <= budget],
        reached=result[field] >= budget,
    ) for budget in budgets}


def summarize(rows, *, reached):
    hits = [row for row in rows if row["qualifies"]]
    return {"hit": bool(hits), "qualified_candidates": len(hits), "budget_reached": reached,
            "topology_count": len({row["role"] for row in hits}),
            "first_seconds": hits[0]["search_seconds"] if hits else None,
            "best": bench.best_geometry(hits)}
