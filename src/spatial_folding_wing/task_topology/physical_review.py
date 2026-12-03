"""Single-drive evidence for the four-state research library."""
from itertools import combinations
import math

import numpy as np

from spatial_folding_wing.postcheck_v86.virtual import dyads, fixed_center, rings
from spatial_folding_wing.unit_moment.evaluation import angle_series

from .driven_review import DENSE_STEP_DEG, DrivenBranch, startup_cut_face_diagnostics, trace_driven
from .mechanics_eval import classify_revolute_joint_tier, solve_pose_statics
from .shared_geometry import RULE, build_geometry, review_trajectory, screen_deployment

RESEARCH_SCHEMA = "folding-wing-research-library-review/v2"
# Existing bindings import the rule identifier under this name.
POLICY = RESEARCH_SCHEMA


def is_qualified_review(review: dict) -> bool:
    return review.get("displayStatus") == "TWO_D_QUALIFIED"


def functional_review(geom, frames, drive_pair):
    adapter = geom.adapter
    points = geom.built["initial_joints"]
    adjacency = set(map(frozenset,adapter.pairs))
    phase = {b:np.unwrap([math.atan2(f["poses"][b][0][1,0],f["poses"][b][0][0,0]) for f in frames])
             for b in adapter.bodies}
    structure = {"body_count":len(phase),"joint_count":len(adjacency),
                 "counted_mobility":3*(len(phase)-1)-2*len(adapter.pairs),
                 "four_body_circuits":len(list(rings(adapter.bodies,adapter.pairs))),
                 "rrr_dyad_decomposition":dyads(adapter.bodies,adapter.pairs,drive_pair)}
    if len(frames)<2:
        return {"status":"INSUFFICIENT_VERIFIED_MOTION","available":False,"structure":structure}
    tol = geom.task["sampling"]["closure_tolerance_mm"]
    rel = []
    for a,b in combinations(adapter.bodies,2):
        probes = np.asarray([points[j] for j in adapter.owner_joints[b]])
        positions = []
        for f in frames:
            A,T = f["poses"][a]
            B,U = f["poses"][b]
            positions.append((probes@B.T+U-T)@A)
        movement = float(np.max(np.linalg.norm(np.asarray(positions)-positions[0],axis=-1)))
        rel.append({"pair":[a,b],"adjacent":frozenset((a,b)) in adjacency,
                    "span_deg":math.degrees(float(np.ptp(phase[b]-phase[a]))),
                    "relative_joint_site_excursion_mm":movement,
                    "motion_unresolved_at_closure_precision":movement <= tol})
    rel.sort(key=lambda row:row["span_deg"])
    joints = [next(iter(set(adapter.owner_joints[a]) & set(adapter.owner_joints[b]))) for a,b in adapter.pairs]
    loop_rows = []
    for circuit, indices in rings(adapter.bodies,adapter.pairs):
        sites = np.asarray([points[joints[k]] for k in indices])
        chords = np.roll(sites,-1,axis=0)-sites
        loop_rows.append({"bodies":list(circuit),"opposite_chord_sum_mm":
                          [float(np.linalg.norm(chords[k]+chords[k+2])) for k in range(2)]})
    Rp = np.asarray([f["poses"]["W"][0] for f in frames])
    Tp = np.asarray([f["poses"]["W"][1] for f in frames])
    unresolved = [row for row in rel if row["motion_unresolved_at_closure_precision"]]
    return {"available":True,"structure":structure,"all_body_pair_spans_deg":rel,
            "minimum_all_body_pair_span_deg":rel[0]["span_deg"],"near_sync_pairs":unresolved,
            "fixed_center_fit":fixed_center(Rp,Tp),"four_body_loop_diagnostics":loop_rows,
            "status":("INVALID_MOBILITY" if structure["counted_mobility"] != 1 else
                      "RELATIVE_MOTION_UNRESOLVED" if unresolved else "SAMPLED_RELATIVE_MOTION_RESOLVED")}


def evaluate_transmission(geom, frames, drive_pair):
    tier = classify_revolute_joint_tier(drive_pair)
    if len(frames)<2:
        return {"status":"INSUFFICIENT_VERIFIED_MOTION","tier":tier}
    aircraft = geom.task["aircraft"]
    scale = max(aircraft["H"],aircraft["LG"]+aircraft["LW"])
    rows = []
    for index, frame in enumerate(frames):
        result = solve_pose_statics(geom.adapter,geom.built["initial_joints"],frame["poses"],drive_pair,
                                    geom.task["target_fold_angle_deg"],scale_mm=scale)
        if not result["resolved"]:
            return {"status":"UNRESOLVED","tier":tier,"first_unresolved":
                    {"pose_index":index,"angle_deg":frame["angle_deg"],**result}}
        rows.append(result)
    torque = max(range(len(rows)),key=lambda i:rows[i]["input_torque_Nm"])
    condition = max(range(len(rows)),key=lambda i:rows[i]["velocity_condition_number"])
    reaction = max(range(len(rows)),key=lambda i:rows[i]["max_joint_reaction_N"])
    phi = np.asarray(angle_series(frames,drive_pair))
    dphi = np.diff(phi)
    return {"status":"CHECKED","tier":tier,"task_scale_mm":scale,
            "matrix_dimension":3*(len(geom.adapter.bodies)-1),"pose_count":len(rows),
            "unresolved_velocity_poses":0,
            "smallest_scaled_singular_value":min(row["minimum_scaled_singular_value"] for row in rows),
            "velocity_condition_number_peak":rows[condition]["velocity_condition_number"],
            "condition_peak_pose_index":condition,"condition_peak_angle_deg":frames[condition]["angle_deg"],
            "kinematically_derived_unit_load_input_torque_Nm":rows[torque]["input_torque_Nm"],
            "torque_peak_pose_index":torque,"torque_peak_angle_deg":frames[torque]["angle_deg"],
            "peak_joint_reaction_N":rows[reaction]["max_joint_reaction_N"],
            "reaction_peak_angle_deg":frames[reaction]["angle_deg"],
            "peak_reaction_joint":rows[reaction]["max_reaction_joint_id"],
            "joint_reaction_peaks_N":{j:max(row["joint_reactions_N"][j] for row in rows)
                                     for j in rows[0]["joint_reactions_N"]},
            "input_travel_deg":math.degrees(float(np.abs(dphi).sum())),
            "signed_input_travel_deg":math.degrees(float(phi[-1]-phi[0])),
            "input_order_consistent":bool(np.all(dphi>0.) or np.all(dphi<0.)),
            "minimum_signed_wing_rate":min(row["dtheta_dphi"] for row in rows),
            "maximum_signed_wing_rate":max(row["dtheta_dphi"] for row in rows),
            "maximum_equilibrium_residual":max(row["equilibrium_residual"] for row in rows),
            "maximum_velocity_residual":max(row["velocity_residual"] for row in rows),
            "maximum_virtual_work_residual":max(row["virtual_work_check_err"] for row in rows),
            "adams_unit_load_torque":{"status":"NOT_MEASURED","peak_input_torque_Nm":None}}


def bind_saved_branch(geom, frames, drive_pair):
    """Express solver-saved poses in the same driven coordinates, in saved order."""
    branch = DrivenBranch(geom,drive_pair)
    phases = {b:np.unwrap([math.atan2(f["poses"][b][0][1,0],f["poses"][b][0][0,0]) for f in frames])
              for b in branch.bodies}
    bound = []
    for k,f in enumerate(frames):
        x = np.zeros(branch.n)
        for b in branch.bodies:
            i = branch.slots[b]
            R,T = f["poses"][b]
            c = branch.centers[b]
            x[i:i+2] = (R@c+T-c)/branch.scale
            x[i+2] = phases[b][k]
        q = float(branch.drive@x)
        if k == 0:
            error = max(float(np.max(np.linalg.norm(np.asarray([p for p in geom.built["initial_joints"].values()])
                          @(np.asarray(R)-np.eye(2)).T+T,axis=1))) for R,T in f["poses"].values())
            if error <= geom.task["sampling"]["closure_tolerance_mm"]:
                bound.append({**f,**branch.frame(np.zeros(branch.n),0.),
                              "original_saved_angle_deg":f["angle_deg"]})
                continue
        bound.append({**f,"_drive_state":x,"_drive_radians":q,"input_angle_deg":math.degrees(q)})
    return bound,branch.adaptive_certificate


def sampled_geometry_coverage(geom, frames, trajectory, trace_failure=None):
    """Report the observed path, independently of the conservative interval proof."""
    count = trajectory["pose_count"]
    checked = frames[:count]
    folds = [f["angle_deg"] for f in checked]
    inputs = [f.get("input_angle_deg") for f in checked]
    output_step = max((abs(b-a) for a,b in zip(folds, folds[1:])), default=0.)
    has_input = bool(inputs) and all(v is not None and math.isfinite(v) for v in inputs)
    input_step = max((abs(b-a) for a,b in zip(inputs, inputs[1:])), default=0.) if has_input else None
    aircraft = geom.task["aircraft"]
    precision = math.degrees(geom.task["sampling"]["closure_tolerance_mm"] /
                             max(aircraft["H"], aircraft["LG"] + aircraft["LW"]))
    limit = DENSE_STEP_DEG + precision
    dense = output_step <= limit and input_step is not None and input_step <= limit
    branch_interrupted = bool(trace_failure and trace_failure["reason"] != "SAME_BRANCH_BOUND_MISSING_SAMPLED_SOLVE")
    clear = (bool(folds) and abs(folds[0]) <= precision and has_input and
             not any(trajectory.get(k) for k in ("first_contact", "departure_violation", "first_numerical_uncertainty"))
             and trajectory["last_sampled_clear_index"] == count-1)
    return {"covered":clear and dense and trajectory["target_sampled"] and not branch_interrupted,
            "sampled_clear":clear, "dense":dense, "maximum_fold_step_deg":output_step,
            "maximum_input_step_deg":input_step, "step_limit_deg":DENSE_STEP_DEG,
            "branch_interrupted":branch_interrupted, "trace_failure":trace_failure}


def review_frames(record, frames, *, historical=False, certificate=None, saved=False, trace_failure=None):
    geom = build_geometry(record["task"],record["spec"],historical=historical)
    deployment = screen_deployment(geom)
    if saved and frames:
        frames,certificate = bind_saved_branch(geom,frames,record["drive_pair"])
    source = "SAVED_CAD_POSES" if saved else "DRIVEN_CLOSED_CHAIN"
    review = review_trajectory(geom,frames,certificate=certificate,sampling_source=source)
    if "target_sampled" in review:
        coverage = sampled_geometry_coverage(geom, frames, review, trace_failure)
        if coverage["sampled_clear"] and not coverage["dense"] and review["target_sampled"] and len(frames)>1:
            start, end = frames[0].get("input_angle_deg"), frames[review["pose_count"]-1].get("input_angle_deg")
            if start == 0. and end:
                frames, certificate, trace_failure = trace_driven(
                    geom,record["drive_pair"],end,fold_step_deg=DENSE_STEP_DEG)
                review = review_trajectory(geom,frames,certificate=certificate,sampling_source="DENSE_INDEPENDENT_REPLAY")
                coverage = sampled_geometry_coverage(geom, frames, review, trace_failure)
    else:
        # Older precomputed trajectory summaries carry their original certification.
        coverage = {"covered":review["status"] == "CLEAR"}
    stop = review["last_sampled_clear_index"]
    checked = frames[:stop+1]
    motion = functional_review(geom,checked,record["drive_pair"])
    mechanics = evaluate_transmission(geom,checked,record["drive_pair"])
    flags = []
    if not deployment["allowed"]:
        flags.append(deployment["reason"])
    if not coverage["covered"]:
        flags.append("CONTACT_DETECTED" if review["first_contact"] else "UNVERIFIED_TARGET_GEOMETRY")
    if motion["status"] != "SAMPLED_RELATIVE_MOTION_RESOLVED":
        flags.append(motion["status"])
    if mechanics["status"] != "CHECKED" or not mechanics.get("input_order_consistent"):
        flags.append("DRIVE_UNRESOLVED")
    if mechanics["tier"] == "FLOATING_INTERNAL":
        flags.append("FLOATING_DRIVE_SEPARATE")
    if len(checked)>1 and "delta_deg" in record:
        q = mechanics.get("signed_input_travel_deg")
        if q is None or q*float(record["delta_deg"]) <= 0.:
            flags.append("DRIVE_DIRECTION_MISMATCH")
    geometry_covered = deployment["allowed"] and coverage["covered"]
    verified_angle = abs(review.get("last_sampled_clear_angle_deg", review["last_certified_clear_angle_deg"]) or 0.)
    failure = mechanics.get("first_unresolved", {})
    rank_deficient = "matrix_rank" in failure and failure["matrix_rank"] < failure["matrix_size"]
    evidence_complete = deployment["allowed"] and not review.get("departure_violation") and not any(
        flag in flags for flag in ("DRIVE_UNRESOLVED", "FLOATING_DRIVE_SEPARATE", "DRIVE_DIRECTION_MISMATCH")
    ) and (motion["status"] == "SAMPLED_RELATIVE_MOTION_RESOLVED" or (
        geometry_covered and motion["status"] == "RELATIVE_MOTION_UNRESOLVED"))
    reduction = {"status":"GEOMETRY_OR_DRIVE_NOT_QUALIFIED", "reducible":None, "trials":[]}
    if geometry_covered and evidence_complete:
        if motion["structure"].get("body_count", 4) > 4:
            from .structural_reduction import review_reduction
            reduction = review_reduction(geom, record["drive_pair"], motion, mechanics)
        else:
            reduction = {"status":"BASE_ORDER", "reducible":False, "trials":[]}
    if reduction["reducible"]:
        status, review_status, reason = "DEGENERATE_REFERENCE", "DEGENERATE", "STRUCTURALLY_REDUCIBLE_REDUNDANT_LINK"
    elif motion["structure"]["counted_mobility"] != 1 or rank_deficient:
        status, review_status, reason = "DEGENERATE_REFERENCE", "DEGENERATE", "FUNCTIONAL_OR_MECHANICS_DEGENERACY"
    elif evidence_complete and geometry_covered:
        status, review_status, reason = "TWO_D_QUALIFIED", "COMPLETE", "QUALIFIED"
    elif evidence_complete and verified_angle > 0.:
        status, review_status, reason = "PARTIAL_ATTAINED", "COMPLETE", "PARTIAL_RANGE"
    else:
        status, review_status, reason = "DEGENERACY_REVIEW_PENDING", "PENDING", "INSUFFICIENT_REVIEW_EVIDENCE"
    first = review["first_contact"]
    minimum = review["sampled_minimum"]
    obs = review["last_sampled_clear_index"]
    limit = (review.get("first_numerical_uncertainty") or review.get("departure_violation") or trace_failure
             or review["first_unverified_interval"]) if not geometry_covered else None
    if first:
        limit = {"pose_index":first["pose_index"], "angle_deg":first["bracket_deg"][-1], "status":"REJECTED_CONTACT"}
    cut_face_diagnostics = startup_cut_face_diagnostics(geom, record["drive_pair"], record.get("delta_deg"))
    return {"schema":RESEARCH_SCHEMA, "engineering_rule_revision":RESEARCH_SCHEMA, "geometry_rule":RULE,
            "displayStatus":status, "review_status":review_status, "reason":reason,
            "backend_excluded":status == "DEGENERATE_REFERENCE",
            "inRepresentativeSet":False,
            "reusableForSmallerTarget":status == "PARTIAL_ATTAINED",
            "geometry_goal_covered":geometry_covered,
            "maximum_checked_noninterfering_angle_deg":verified_angle,
            "last_clear_pose_index":stop,"last_sampled_clear_pose_index":obs,
            "first_limiting_pose":limit,
            "first_interference_witnesses":first["contacts"] if first else [],
            "keepout_first_limit":next((c for c in first["contacts"] if "KEEPOUT" in c["kind"]),None) if first else None,
            "contact_coverage":{"pose_count":review["pose_count"],"pairs_per_pose":review["contacts_checked"],
                                "minimum_sampled_margin_mm":minimum["gap_mm"] if minimum else None,
                                "status":("SAMPLED_CLEAR" if geometry_covered else review["status"])},
            "sampled_admission":coverage,
            "interval_certification":{"certified_to_target":review["status"] == "CLEAR",
                                      "last_certified_clear_angle_deg":review["last_certified_clear_angle_deg"],
                                      "first_unverified_interval":review["first_unverified_interval"]},
            "trajectory_geometry":review,"deployment":deployment,"virtual_constraint_audit":motion,
            "transmission":mechanics,"flags":flags,
            "structural_reduction":reduction,
            "startup_cut_face_diagnostics":cut_face_diagnostics,
            "declared_drive":list(record["drive_pair"])}


def _task_phase(frames):
    """Use explicit common task progress, otherwise uniform fractions of each drive."""
    if len(frames) < 2:
        return None, None
    if all("task_phase" in f for f in frames):
        phase = np.asarray([f["task_phase"] for f in frames], dtype=float)
        basis = "DECLARED_TASK_PHASE"
    elif all("input_angle_deg" in f for f in frames):
        drive = np.asarray([f["input_angle_deg"] for f in frames], dtype=float)
        stroke = drive[-1] - drive[0]
        if not math.isfinite(stroke) or stroke == 0.:
            return None, None
        phase = (drive - drive[0]) / stroke
        basis = "NORMALIZED_REALIZED_INPUT_TRAVEL"
    else:
        return None, None
    if not np.all(np.isfinite(phase)) or not np.all(np.diff(phase) > 0.):
        return None, None
    return phase, basis


def _wing_track(frames, phase, grid):
    rotations, translations = zip(*(f["poses"]["W"] for f in frames))
    angles = np.unwrap([math.atan2(r[1, 0], r[0, 0]) for r in rotations])
    angles = np.interp(grid, phase, angles)
    translations = np.asarray(translations).T
    shift = np.stack([np.interp(grid, phase, c) for c in translations], axis=1)
    c, s = np.cos(angles), np.sin(angles)
    return angles, np.stack((c, -s, s, c), axis=1).reshape(-1,2,2), shift


def verify_lower_order(original, original_frames, lower, lower_frames, *, certificate,
                       original_certificate=None, position_tolerance_mm=None, rotation_tolerance_deg=None):
    """Compare wing motion under explicit functional tolerances and a shared phase."""
    if original["task"] != lower["task"]:
        raise ValueError("LOWER_ORDER_TASK_MISMATCH")
    task = original["task"]
    high = build_geometry(task, original["spec"], historical=True)
    candidate = build_geometry(task, lower["spec"])
    if len(candidate.adapter.bodies) >= len(high.adapter.bodies):
        raise ValueError("REPLACEMENT_MUST_HAVE_FEWER_BODIES")
    tolerance = task.get("functional_equivalence", {})
    pos_limit = tolerance.get("position_tolerance_mm") if position_tolerance_mm is None else position_tolerance_mm
    rot_limit = tolerance.get("rotation_tolerance_deg") if rotation_tolerance_deg is None else rotation_tolerance_deg
    for limit in (pos_limit, rot_limit):
        if limit is not None and (not math.isfinite(limit) or limit < 0.):
            raise ValueError("INVALID_TASK_FUNCTIONAL_EQUIVALENCE_TOLERANCE")
    original_review = review_frames(original, original_frames, historical=True, certificate=original_certificate)
    candidate_review = review_frames(lower, lower_frames, certificate=certificate)
    result = {"position_tolerance_mm":pos_limit, "rotation_tolerance_deg":rot_limit,
              "tolerance_source":"EXPLICIT_ARGUMENTS" if position_tolerance_mm is not None or rotation_tolerance_deg is not None
              else "TASK_FUNCTIONAL_EQUIVALENCE", "original_review":original_review,
              "candidate_review":candidate_review}
    a, basis = _task_phase(original_frames)
    b, basis_b = _task_phase(lower_frames)
    if a is None or b is None or basis != basis_b or max(a[0],b[0]) >= min(a[-1],b[-1]):
        return {**result,"status":"POSE_ALIGNMENT_REQUIRED"}
    union = np.union1d(a,b)
    grid = union[(union >= max(a[0],b[0])) & (union <= min(a[-1],b[-1]))]
    th_a, r_a, t_a = _wing_track(original_frames,a,grid)
    th_b, r_b, t_b = _wing_track(lower_frames,b,grid)
    probes = np.asarray([p for s in high.built["skins"] if s["owner"]=="W" for p in s["points"]])
    position = np.max(np.linalg.norm(np.einsum("kij,pj->kpi",r_a-r_b,probes)+(t_a-t_b)[:,None],axis=2),axis=1)
    delta = th_a - th_b
    rotation = np.degrees(np.abs(np.arctan2(np.sin(delta),np.cos(delta))))
    i,j = int(np.argmax(position)),int(np.argmax(rotation))
    passed = pos_limit is not None and rot_limit is not None and position[i] <= pos_limit and rotation[j] <= rot_limit
    full_path = (a[0] == b[0] == 0. and a[-1] == b[-1] == 1.
                 and original_review["geometry_goal_covered"] and candidate_review["displayStatus"] == "TWO_D_QUALIFIED")
    status = ("PHYSICAL_EQUIVALENCE_TOLERANCES_REQUIRED" if pos_limit is None or rot_limit is None else
              "WITHIN_DECLARED_TOLERANCES_AT_COMPARED_PHASES" if passed and full_path else "SUSPECTED_EQUIVALENCE"
              if passed or not full_path else "OUTSIDE_DECLARED_TOLERANCES")
    return {**result,"status":status,"phase_basis":basis,"phase_interval":[float(grid[0]),float(grid[-1])],
            "full_task_paths_checked":full_path,"pose_comparison_scope":"SHARED_PHASE_SAMPLES_WITH_LINEAR_INTERPOLATION",
            "compared_phase_count":len(grid),"max_path_error_mm":float(position[i]),"position_peak_phase":float(grid[i]),
            "max_rotation_error_deg":float(rotation[j]),"rotation_peak_phase":float(grid[j])}
