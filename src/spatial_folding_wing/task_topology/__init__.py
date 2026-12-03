"""R-05 multi-topology enumeration, Occam screening, cold-start synthesis, and legacy alignment.

Strictly isolated from external CAD execution (CAD_STARTS_ALLOWED = False) and
frozen legacy/legacy/core/vnext runtime pipelines. All generated specs strictly conform
to ``ideal_planar_v38`` and ``motion_repair_v66`` variable-length graph schemas.
"""

from __future__ import annotations

SCHEMA = "FOLDING_WING_TOPOLOGY_ATLAS_KERNEL"
CAD_STARTS_ALLOWED = False

from .enumeration import (
    LAYER1_REJECTION_REASONS,
    annotate_topology_assur_and_loops,
    enumerate_layer1_atlas,
    layer1_screen_graph,
    verify_layer1_against_history,
)
from .constructor import (
    construct_cold_start_batch,
    construct_cold_start_candidate,
    construct_layout,
    intersect_feasible_x0_intervals,
    prepare_task_cache,
    solve_two_pose_interior,
    startup_seam_separating,
)
from .geometry_kernel import (
    check_task_geometry_kernel,
    pose_angles_kernel,
    static_screen_kernel,
)
from .occam_protocol import (
    OCCAM_VERDICTS,
    cluster_diverse_solutions,
    evaluate_occam_admission,
)
from .refiner import (
    evaluate_continuous_path,
    full_path_cut_intersection,
    refine_candidate,
)
from .graph_adapter import (
    MAX_BODIES,
    MAX_JOINTS,
    MAX_NODES,
    build_dynamic_relation_tensor,
    cross_topology_action_spec,
    encode_variable_candidate_graph,
)
from .nondegeneracy_audit import (
    audit_mechanism_structure_and_virtual_constraints,
    audit_record_nondegeneracy,
    compute_ternary_angles,
)
from .drive_census import (
    audit_all_joint_drives_on_frames,
    classify_revolute_joint_tier,
    run_all_joint_drive_census,
)
from .source_synthesis import (
    apply_proposal1_local_repair,
    construct_proposal3_candidate,
    diagnose_crowding_and_quality,
    run_d21_paired_benchmark,
)
from .mechanics_eval import (
    evaluate_path_mechanics,
    select_best_tiered_drive,
    solve_pose_statics,
)
_OPTIONAL_EXPORTS = {
    "KAPPA_CONCORDANCE_PROTOCOL": "validate_v86_queue_handoff",
    "evaluate_kappa_cad_concordance": "validate_v86_queue_handoff",
    "postcheck_cad_frames_keepout": "validate_v86_queue_handoff",
    "render_mechanism_figure": "visualize_d22",
    "render_overview_grid": "visualize_d22",
}


def __getattr__(name):
    if name not in _OPTIONAL_EXPORTS:
        raise AttributeError(name)
    from importlib import import_module

    return getattr(import_module("." + _OPTIONAL_EXPORTS[name], __name__), name)


__all__ = [
    "CAD_STARTS_ALLOWED",
    "KAPPA_CONCORDANCE_PROTOCOL",
    "LAYER1_REJECTION_REASONS",
    "MAX_BODIES",
    "MAX_JOINTS",
    "MAX_NODES",
    "OCCAM_VERDICTS",
    "SCHEMA",
    "annotate_topology_assur_and_loops",
    "apply_proposal1_local_repair",
    "audit_all_joint_drives_on_frames",
    "audit_mechanism_structure_and_virtual_constraints",
    "audit_record_nondegeneracy",
    "build_dynamic_relation_tensor",
    "check_task_geometry_kernel",
    "classify_revolute_joint_tier",
    "cluster_diverse_solutions",
    "compute_ternary_angles",
    "construct_cold_start_batch",
    "construct_cold_start_candidate",
    "construct_layout",
    "construct_proposal3_candidate",
    "cross_topology_action_spec",
    "diagnose_crowding_and_quality",
    "encode_variable_candidate_graph",
    "enumerate_layer1_atlas",
    "evaluate_continuous_path",
    "evaluate_kappa_cad_concordance",
    "evaluate_occam_admission",
    "evaluate_path_mechanics",
    "full_path_cut_intersection",
    "intersect_feasible_x0_intervals",
    "layer1_screen_graph",
    "pose_angles_kernel",
    "postcheck_cad_frames_keepout",
    "prepare_task_cache",
    "refine_candidate",
    "render_mechanism_figure",
    "render_overview_grid",
    "run_all_joint_drive_census",
    "run_d21_paired_benchmark",
    "select_best_tiered_drive",
    "solve_pose_statics",
    "solve_two_pose_interior",
    "startup_seam_separating",
    "static_screen_kernel",
    "verify_layer1_against_history",
]
