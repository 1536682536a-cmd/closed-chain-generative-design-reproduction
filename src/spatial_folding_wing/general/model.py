"""Versioned contracts and fail-closed validation for general planar synthesis.

The older S021/S022 contracts deliberately remain narrow, proof-carrying
profiles.  This module describes the wider geometry-first 4R--10R problem and
does not let a numerical candidate inherit their ``SAFE`` authority.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import cos, isfinite, pi, sin
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ..collision import WingSeparationStatus, check_wing_separation_at_time

Point = tuple[float, float]

_SCHEMA_DIRECTORY = Path(__file__).resolve().parents[3] / "schemas"
_TASK_SCHEMA_PATH = _SCHEMA_DIRECTORY / "general_synthesis_task_v0.1.schema.json"
_RESULT_SCHEMA_PATH = _SCHEMA_DIRECTORY / "general_synthesis_result_v0.1.schema.json"
_EPSILON = 1e-9


class GeneralResultState(StrEnum):
    """General search states, ordered to prevent optimistic feasibility claims."""

    VERIFIED = "VERIFIED"
    SAMPLED_CLEAR = "SAMPLED_CLEAR"
    SAMPLED_VIOLATION = "SAMPLED_VIOLATION"
    NO_CERTIFICATE = "NO_CERTIFICATE"
    EXPLORATORY = "EXPLORATORY"
    INFEASIBLE = "INFEASIBLE"
    INVALID = "INVALID"
    UNKNOWN = "UNKNOWN"


class VerificationAuthority(StrEnum):
    """Authority behind an outcome, rather than a presentation label."""

    CONTINUOUS_SAFETY_PROOF = "CONTINUOUS_SAFETY_PROOF"
    CONSERVATIVE_CCD = "CONSERVATIVE_CCD"
    DISCRETE_NUMERICAL_SCREEN = "DISCRETE_NUMERICAL_SCREEN"
    NONE = "NONE"


# The order and names mirror the hard conditions in the project target
# (section 19).  Keeping this list in one place makes the UI and validators
# consume the same audit vocabulary.
FEASIBILITY_CONSTRAINT_IDS: tuple[str, ...] = (
    "topology_legal",
    "initial_assembly",
    "fixed_installation_points",
    "moving_installation_points",
    "intermediate_space",
    "continuous_motion_path",
    "target_fold_angle",
    "wing_separation",
    "wing_surface_clearance",
    "keep_out_clearance",
    "self_collision",
    "minimum_clearance",
    "drive_realizability",
    "manufacturing_constraints",
)


class GeneralTaskValidationError(ValueError):
    """Raised when callers request a typed task from invalid input."""


@dataclass(frozen=True, slots=True)
class GeneralSynthesisTask:
    """Validated, mechanism-independent task input.

    ``payload`` stays JSON-shaped so future geometry, topology, and optimiser
    modules can evolve independently while sharing one versioned boundary.
    """

    task_id: str
    payload: dict[str, Any]

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> GeneralSynthesisTask:
        errors = validate_general_task(payload)
        if errors:
            raise GeneralTaskValidationError("; ".join(errors))
        return cls(task_id=str(payload["task_id"]), payload=_json_clone(payload))


@dataclass(frozen=True, slots=True)
class GeneralSynthesisResult:
    """Validated outcome for a general synthesis run.

    Only ``VERIFIED`` with conservative or proof authority may report
    ``is_feasible=true``.  Search samples therefore remain useful without
    being confused with a continuous collision-free certificate.
    """

    state: GeneralResultState
    is_feasible: bool
    authority: VerificationAuthority
    payload: dict[str, Any]

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> GeneralSynthesisResult:
        errors = validate_general_result(payload)
        if errors:
            raise GeneralTaskValidationError("; ".join(errors))
        return cls(
            state=GeneralResultState(str(payload["state"])),
            is_feasible=bool(payload["is_feasible"]),
            authority=VerificationAuthority(str(payload["verification_authority"])),
            payload=_json_clone(payload),
        )


def load_general_task_schema(version: str = '0.1') -> dict[str, Any]:
    path = _SCHEMA_DIRECTORY / f'general_synthesis_task_v{version}.schema.json' if version == '0.2' else _TASK_SCHEMA_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def load_general_result_schema(version: str = '0.1') -> dict[str, Any]:
    path = _SCHEMA_DIRECTORY / f'general_synthesis_result_v{version}.schema.json' if version == '0.2' else _RESULT_SCHEMA_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def validate_general_task(payload: object) -> list[str]:
    """Return schema and geometry precondition failures without mutating input."""

    if not isinstance(payload, Mapping):
        return ["TASK_NOT_OBJECT"]
    errors = _schema_errors(load_general_task_schema(str(payload.get('schema_version', '0.1'))), payload)
    if errors:
        return errors
    return _task_semantic_errors(payload)


def validate_general_result(payload: object) -> list[str]:
    """Return failures including the no-false-SAFE authority invariant."""

    if not isinstance(payload, Mapping):
        return ["RESULT_NOT_OBJECT"]
    errors = _schema_errors(load_general_result_schema(str(payload.get('schema_version', '0.1'))), payload)
    if errors:
        return errors
    state = payload["state"]
    feasible = payload["is_feasible"]
    authority = payload["verification_authority"]
    if feasible and state != GeneralResultState.VERIFIED.value:
        errors.append("FEASIBLE_REQUIRES_VERIFIED_STATE")
    if feasible and authority not in {
        VerificationAuthority.CONTINUOUS_SAFETY_PROOF.value,
        VerificationAuthority.CONSERVATIVE_CCD.value,
    }:
        errors.append("FEASIBLE_REQUIRES_CONTINUOUS_OR_CONSERVATIVE_AUTHORITY")
    if (
        state == GeneralResultState.EXPLORATORY.value
        and authority != VerificationAuthority.DISCRETE_NUMERICAL_SCREEN.value
    ):
        errors.append("EXPLORATORY_REQUIRES_DISCRETE_NUMERICAL_SCREEN")
    if state in {
        GeneralResultState.SAMPLED_CLEAR.value,
        GeneralResultState.SAMPLED_VIOLATION.value,
    }:
        if feasible:
            errors.append("SAMPLED_STATE_CANNOT_BE_FEASIBLE")
        if authority != VerificationAuthority.DISCRETE_NUMERICAL_SCREEN.value:
            errors.append("SAMPLED_STATE_REQUIRES_DISCRETE_NUMERICAL_SCREEN")
    if state == GeneralResultState.NO_CERTIFICATE.value:
        if feasible:
            errors.append("NO_CERTIFICATE_CANNOT_BE_FEASIBLE")
        if authority != VerificationAuthority.NONE.value:
            errors.append("NO_CERTIFICATE_REQUIRES_NONE_AUTHORITY")
    if (
        state
        in {
            GeneralResultState.INVALID.value,
            GeneralResultState.INFEASIBLE.value,
            GeneralResultState.UNKNOWN.value,
            GeneralResultState.NO_CERTIFICATE.value,
        }
        and authority != VerificationAuthority.NONE.value
    ):
        errors.append("NON_CANDIDATE_STATE_REQUIRES_NONE_AUTHORITY")
    audit = payload.get("feasibility_audit")
    if audit is not None:
        errors.extend(_feasibility_audit_errors(audit))
        if audit.get("verdict") == "FEASIBLE" and not feasible:
            errors.append("FEASIBILITY_AUDIT_FEASIBLE_REQUIRES_RESULT_FEASIBLE")
        if feasible and audit.get("verdict") != "FEASIBLE":
            errors.append("RESULT_FEASIBLE_REQUIRES_FEASIBILITY_AUDIT_FEASIBLE")
    elif feasible:
        errors.append("RESULT_FEASIBLE_REQUIRES_FEASIBILITY_AUDIT")
    candidate_ids: set[str] = set()
    for index, candidate in enumerate(payload["candidates"]):
        errors.extend(_candidate_semantic_errors(candidate, index))
        candidate_id = candidate.get("candidate_id")
        if candidate_id in candidate_ids:
            errors.append(f"CANDIDATE:{index}:CANDIDATE_ID_DUPLICATE")
        elif isinstance(candidate_id, str):
            candidate_ids.add(candidate_id)
    return errors


def attach_feasibility_audit(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a result copy with a conservative, machine-readable audit.

    ``UNKNOWN`` is intentional whenever the result lacks an explicit
    continuous/proof-bearing field.  A sampled clearance pass can therefore
    never silently become a ``PASS`` in this audit.
    """

    result = _json_clone(payload)
    result["feasibility_audit"] = build_feasibility_audit(result)
    return result


def build_feasibility_audit(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize evidence for all hard feasibility constraints.

    The function is deliberately evidence-driven: only explicit ``PROVEN`` /
    ``PASS`` markers are promoted to ``PASS``.  Existing exploratory records
    mostly provide sampled evidence, so their audit remains ``UNKNOWN``.
    """

    candidate = _first_mapping(payload.get("candidates"))
    checks = {
        constraint_id: _audit_unknown(
            "No proof-bearing evidence was returned for this constraint.",
            "AUDIT_EVIDENCE_MISSING",
        )
        for constraint_id in FEASIBILITY_CONSTRAINT_IDS
    }
    if candidate is not None:
        topology = candidate.get("topology", {})
        count = topology.get("revolute_joint_count")
        pair_count = len(topology.get("revolute_joint_pairs", ()))
        if isinstance(count, int) and 4 <= count <= 10 and count == pair_count:
            checks["topology_legal"] = _audit_pass(
                "Candidate topology is structurally valid and has a 4R-10R joint count.",
                "TOPOLOGY_SCHEMA_AND_COUNT_VALID",
            )
        verification = candidate.get("verification", {})
        _apply_explicit_verification(checks, verification)
        _apply_motion_evidence(checks, candidate.get("motion", {}))

    statuses = [entry["status"] for entry in checks.values()]
    summary = {
        "pass": statuses.count("PASS"),
        "fail": statuses.count("FAIL"),
        "unknown": statuses.count("UNKNOWN"),
    }
    # FEASIBLE is intentionally unreachable for current exploratory outputs:
    # every item must be an explicit PASS and the producer must carry proof
    # authority.  This guard is the central fail-closed invariant.
    authority = str(payload.get("verification_authority", "NONE"))
    all_pass = summary["pass"] == len(FEASIBILITY_CONSTRAINT_IDS)
    proof_authority = authority in {
        VerificationAuthority.CONTINUOUS_SAFETY_PROOF.value,
        VerificationAuthority.CONSERVATIVE_CCD.value,
    }
    feasible = all_pass and proof_authority and str(payload.get("state")) == "VERIFIED"
    verdict = "FEASIBLE" if feasible else "UNDETERMINED"
    if summary["fail"] and not summary["unknown"]:
        # This means every hard constraint was explicitly evaluated and at
        # least one failed; it is the only conservative route to INFEASIBLE.
        verdict = "INFEASIBLE"
    reasons = _collect_infeasible_reasons(payload, candidate, checks)
    return {
        "verdict": verdict,
        "is_feasible": feasible,
        "unknown_semantics": "UNKNOWN_IS_NOT_FEASIBLE",
        "summary": summary,
        "constraints": [checks[constraint_id] | {"id": constraint_id} for constraint_id in FEASIBILITY_CONSTRAINT_IDS],
        "infeasible_reasons": reasons,
        "minimum_clearance_witness": _minimum_clearance_witness(candidate),
    }


def _collect_infeasible_reasons(
    payload: Mapping[str, Any],
    candidate: Mapping[str, Any] | None,
    checks: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Return stable observed blockers without claiming a global proof.

    A reason is an evidence pointer, not a verdict.  In particular, finite
    search exhaustion and sampled violations remain visible while the audit
    stays ``UNDETERMINED`` whenever other hard constraints are unknown.
    """

    reasons: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(code: str, constraint_id: str, message: str, evidence_scope: str) -> None:
        if code in seen:
            return
        seen.add(code)
        reasons.append(
            {
                "code": code,
                "constraint_id": constraint_id,
                "message": message,
                "evidence_scope": evidence_scope,
            }
        )

    for constraint_id in FEASIBILITY_CONSTRAINT_IDS:
        check = checks[constraint_id]
        if check.get("status") != "FAIL":
            continue
        codes = check.get("reason_codes", ())
        code = next((str(item) for item in codes if item), "CONSTRAINT_VIOLATION_WITNESSED")
        add(code, constraint_id, str(check.get("evidence", "Constraint violation was witnessed.")), "CANDIDATE_SCREEN")

    candidates = payload.get("candidates")
    has_candidates = isinstance(candidates, Sequence) and not isinstance(candidates, str | bytes) and bool(candidates)
    if not has_candidates:
        add(
            "NO_VERIFIED_CANDIDATE",
            "continuous_motion_path",
            "No candidate with a verified continuous motion path was returned.",
            "SEARCH_RESULT",
        )
    state = str(payload.get("state", "UNKNOWN"))
    authority = str(payload.get("verification_authority", "NONE"))
    if state in {"EXPLORATORY", "UNKNOWN"} or authority == VerificationAuthority.DISCRETE_NUMERICAL_SCREEN.value:
        add(
            "FINITE_SEARCH_NOT_PROOF",
            "continuous_motion_path",
            "The evaluated finite samples do not prove the full continuous motion interval.",
            "SEARCH_SCOPE",
        )
    scope_limit = str(payload.get("scope_limit", ""))
    if scope_limit or payload.get("highr_dimensional_exploration") or payload.get("multidrive_exploration"):
        add(
            "TOPOLOGY_SCOPE_NOT_EXHAUSTIVE",
            "topology_legal",
            scope_limit or "Only a bounded topology or drive subset was explored.",
            "SEARCH_SCOPE",
        )
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, Sequence) and not isinstance(diagnostics, str | bytes):
        for diagnostic in diagnostics:
            if not isinstance(diagnostic, Mapping):
                continue
            code = str(diagnostic.get("code", ""))
            severity = str(diagnostic.get("severity", ""))
            if not code or severity not in {"ERROR", "WARNING"}:
                continue
            if code in {"4R_SEARCH_BUDGET_EXHAUSTED", "CONTINUOUS_CCD_NOT_PROVEN"}:
                continue
            constraint_id = (
                "topology_legal"
                if "TOPOLOG" in code or "TOPOLOGY" in code
                else "manufacturing_constraints"
                if code.startswith("MANUFACTURING_")
                else "continuous_motion_path"
            )
            add(code, constraint_id, str(diagnostic.get("message", code)), "SEARCH_RESULT")
    return reasons


def _minimum_clearance_witness(candidate: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Project the candidate clearance minimum into the audit evidence layer."""

    if candidate is None:
        return None
    clearance = candidate.get("clearance")
    if not isinstance(clearance, Mapping):
        return None
    required = ("global_minimum", "motion_parameter", "fold_angle_deg", "object_pair", "closest_points", "method")
    if any(key not in clearance for key in required):
        return None
    witness = {key: _json_clone(clearance)[key] for key in required}
    witness["proof_status"] = (
        "PROVEN" if clearance.get("method") in {"CONTINUOUS_PROOF", "CONSERVATIVE_CCD"} else "NOT_PROVEN"
    )
    return witness


def _feasibility_audit_errors(audit: object) -> list[str]:
    if not isinstance(audit, Mapping):
        return ["FEASIBILITY_AUDIT_NOT_OBJECT"]
    constraints = audit.get("constraints")
    errors: list[str] = []
    if isinstance(constraints, Sequence) and not isinstance(constraints, str | bytes):
        ids = [item.get("id") for item in constraints if isinstance(item, Mapping)]
        if tuple(ids) != FEASIBILITY_CONSTRAINT_IDS:
            errors.append("FEASIBILITY_AUDIT_CONSTRAINT_ORDER_OR_SET_INVALID")
        summary = audit.get("summary")
        if isinstance(summary, Mapping):
            expected = {
                "pass": sum(item.get("status") == "PASS" for item in constraints if isinstance(item, Mapping)),
                "fail": sum(item.get("status") == "FAIL" for item in constraints if isinstance(item, Mapping)),
                "unknown": sum(item.get("status") == "UNKNOWN" for item in constraints if isinstance(item, Mapping)),
            }
            if any(summary.get(key) != value for key, value in expected.items()):
                errors.append("FEASIBILITY_AUDIT_SUMMARY_MISMATCH")
        if audit.get("is_feasible") != (audit.get("verdict") == "FEASIBLE"):
            errors.append("FEASIBILITY_AUDIT_VERDICT_BOOLEAN_MISMATCH")
    reasons = audit.get("infeasible_reasons")
    if isinstance(reasons, Sequence) and not isinstance(reasons, str | bytes):
        codes = [item.get("code") for item in reasons if isinstance(item, Mapping)]
        if any(not code for code in codes) or len(codes) != len(set(codes)):
            errors.append("FEASIBILITY_AUDIT_REASON_CODES_INVALID")
    witness = audit.get("minimum_clearance_witness")
    if witness is not None and not isinstance(witness, Mapping):
        errors.append("FEASIBILITY_AUDIT_CLEARANCE_WITNESS_INVALID")
    return errors


def _first_mapping(value: object) -> Mapping[str, Any] | None:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        first = value[0] if value else None
        return first if isinstance(first, Mapping) else None
    return None


def _audit_unknown(evidence: str, reason_code: str) -> dict[str, Any]:
    return {"status": "UNKNOWN", "evidence": evidence, "reason_codes": [reason_code]}


def _audit_pass(evidence: str, reason_code: str) -> dict[str, Any]:
    return {"status": "PASS", "evidence": evidence, "reason_codes": [reason_code]}


def _audit_fail(evidence: str, reason_code: str) -> dict[str, Any]:
    return {"status": "FAIL", "evidence": evidence, "reason_codes": [reason_code]}


def _apply_explicit_verification(
    checks: dict[str, dict[str, Any]], verification: object
) -> None:
    if not isinstance(verification, Mapping):
        return
    wing = verification.get("wing_separation")
    if isinstance(wing, Mapping):
        if wing.get("sampling_status") == "UNSAFE" or wing.get("status") == "UNSAFE":
            failure = _audit_fail(
                "A wing-separation screen witnessed an unsafe pose.",
                "WING_SEPARATION_VIOLATION_WITNESSED",
            )
            checks["wing_separation"] = failure
            checks["minimum_clearance"] = failure | {
                "evidence": "The reported wing clearance is below the required threshold at a sampled pose."
            }
        elif wing.get("continuous_proof") in {"PROVEN", "CONTINUOUS_PROOF"}:
            checks["wing_separation"] = _audit_pass(
                "Continuous wing separation proof was explicitly returned.",
                "WING_SEPARATION_CONTINUOUS_PROOF",
            )
    for key in ("interval_sweep_screen", "rigid_interval_sweep_screen", "adaptive_rigid_interval_sweep_screen"):
        screen = verification.get(key)
        if not isinstance(screen, Mapping):
            continue
        status = str(screen.get("status", ""))
        if any(token in status for token in ("VIOLATION", "COLLISION", "UNSAFE", "FAIL")):
            failure = _audit_fail(
                f"{key} reported a clearance or collision violation.",
                f"{key.upper()}_VIOLATION_WITNESSED",
            )
            checks["wing_surface_clearance"] = failure
            checks["keep_out_clearance"] = failure
            checks["self_collision"] = failure
            checks["minimum_clearance"] = failure
        elif screen.get("continuous_proof") in {"PROVEN", "CONTINUOUS_PROOF"}:
            checks["wing_surface_clearance"] = _audit_pass(
                f"{key} returned an explicit continuous proof.",
                f"{key.upper()}_CONTINUOUS_PROOF",
            )
    kinematic = verification.get("kinematic_lipschitz_screen")
    if isinstance(kinematic, Mapping):
        status = str(kinematic.get("status", ""))
        if "NOT_CLEAR" in status or "INVALID" in status:
            failure = _audit_fail(
                "The kinematic Lipschitz lower bound did not meet the required clearance.",
                "KINEMATIC_LIPSCHITZ_BOUND_NOT_CLEAR",
            )
            checks["continuous_motion_path"] = failure
            checks["minimum_clearance"] = failure
        elif kinematic.get("proof_status") in {"PROVEN", "CONTINUOUS_PROOF"}:
            passed = _audit_pass(
                "Analytic 4R branch rates and endpoint solid distances prove the declared continuous bound.",
                "KINEMATIC_LIPSCHITZ_CONTINUOUS_PROOF",
            )
            checks["continuous_motion_path"] = passed
            checks["wing_surface_clearance"] = passed
            checks["keep_out_clearance"] = passed
            checks["self_collision"] = passed
            checks["minimum_clearance"] = passed
    proof_fields = {
        "initial_assembly": "INITIAL_ASSEMBLY_PROOF",
        "fixed_installation_points": "FIXED_INSTALLATION_POINTS_PROOF",
        "moving_installation_points": "MOVING_INSTALLATION_POINTS_PROOF",
        "intermediate_space": "INTERMEDIATE_SPACE_PROOF",
        "drive_realizability": "DRIVE_REALIZABILITY_PROOF",
        "manufacturing_constraints": "MANUFACTURING_CONSTRAINTS_PROOF",
    }
    for field, reason_code in proof_fields.items():
        marker = verification.get(field)
        if marker in {"PROVEN", "PASS", True}:
            checks[field] = _audit_pass(
                f"{field} was explicitly certified by the synthesis stage.", reason_code
            )


def _apply_motion_evidence(checks: dict[str, dict[str, Any]], motion: object) -> None:
    if not isinstance(motion, Mapping):
        return
    if motion.get("continuous_proof") in {"PROVEN", "CONTINUOUS_PROOF"}:
        checks["continuous_motion_path"] = _audit_pass(
            "Continuous motion path proof was explicitly returned.",
            "CONTINUOUS_MOTION_PROOF",
        )
    if motion.get("target_reached") is True:
        checks["target_fold_angle"] = _audit_pass(
            "Target fold angle was explicitly certified within tolerance.",
            "TARGET_ANGLE_CERTIFIED",
        )


def _candidate_semantic_errors(candidate: Mapping[str, Any], index: int) -> list[str]:
    """Reject internally inconsistent candidate records at the public boundary."""

    errors: list[str] = []
    prefix = f"CANDIDATE:{index}"
    topology = candidate["topology"]
    body_ids = set(topology["body_ids"])
    fixed_body = topology["fixed_wing_body_id"]
    moving_body = topology["moving_wing_body_id"]
    if fixed_body not in body_ids or moving_body not in body_ids or fixed_body == moving_body:
        errors.append(f"{prefix}:WING_BODY_IDS_INVALID")

    pairs = [tuple(pair) for pair in topology["revolute_joint_pairs"]]
    canonical_pairs: set[tuple[str, str]] = set()
    for pair in pairs:
        if pair[0] not in body_ids or pair[1] not in body_ids or pair[0] == pair[1]:
            errors.append(f"{prefix}:REVOLUTE_PAIR_BODY_INVALID")
            continue
        canonical_pair = tuple(sorted(pair))
        if canonical_pair in canonical_pairs:
            errors.append(f"{prefix}:REVOLUTE_PAIR_DUPLICATE")
        canonical_pairs.add(canonical_pair)
    if topology["revolute_joint_count"] != len(pairs):
        errors.append(f"{prefix}:REVOLUTE_COUNT_MISMATCH")

    joint_ids: set[str] = set()
    actuated_joint_ids: set[str] = set()
    recorded_pairs: set[tuple[str, str]] = set()
    for joint in candidate["joints"]:
        joint_id = joint["joint_id"]
        if joint_id in joint_ids:
            errors.append(f"{prefix}:JOINT_ID_DUPLICATE")
        joint_ids.add(joint_id)
        pair = tuple(sorted((joint["body_i"], joint["body_j"])))
        if pair not in canonical_pairs:
            errors.append(f"{prefix}:JOINT_PAIR_NOT_IN_TOPOLOGY")
        else:
            if pair in recorded_pairs:
                errors.append(f"{prefix}:JOINT_PAIR_RECORD_DUPLICATE")
            recorded_pairs.add(pair)
        kind = joint["installation_kind"]
        if kind == "FIXED_WING" and fixed_body not in pair:
            errors.append(f"{prefix}:FIXED_INSTALL_JOINT_NOT_ON_FIXED_BODY")
        if kind == "MOVING_WING" and moving_body not in pair:
            errors.append(f"{prefix}:MOVING_INSTALL_JOINT_NOT_ON_MOVING_BODY")
        if joint["actuated"]:
            actuated_joint_ids.add(joint_id)
    if len(candidate["joints"]) != len(pairs):
        errors.append(f"{prefix}:JOINT_RECORD_COUNT_MISMATCH")
    if recorded_pairs != canonical_pairs:
        errors.append(f"{prefix}:JOINT_RECORDS_DO_NOT_COVER_TOPOLOGY")

    for link in candidate["links"]:
        if link["body_id"] not in body_ids:
            errors.append(f"{prefix}:LINK_BODY_NOT_IN_TOPOLOGY")
        if any(joint_id not in joint_ids for joint_id in link["joint_ids"]):
            errors.append(f"{prefix}:LINK_REFERENCES_UNKNOWN_JOINT")
    drive_ids: set[str] = set()
    for drive in candidate["drives"]:
        joint_id = drive["joint_id"]
        if joint_id in drive_ids:
            errors.append(f"{prefix}:DRIVE_JOINT_DUPLICATE")
        drive_ids.add(joint_id)
        if joint_id not in actuated_joint_ids:
            errors.append(f"{prefix}:DRIVE_MUST_REFERENCE_ACTUATED_JOINT")
    return errors


def _schema_errors(schema: Mapping[str, Any], payload: Mapping[str, Any]) -> list[str]:
    return [
        f"SCHEMA:{'/'.join(str(part) for part in error.absolute_path)}:{error.message}"
        for error in sorted(
            Draft202012Validator(schema).iter_errors(payload),
            key=lambda item: tuple(str(part) for part in item.absolute_path),
        )
    ]


def _task_semantic_errors(task: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    mechanism_scope = task["mechanism_scope"]
    if task['schema_version'] == '0.2':
        links = mechanism_scope['link_count']
        if links['minimum'] > links['maximum']:
            errors.append('LINK_COUNT_INTERVAL_REVERSED')
        if not isfinite(float(task['fold_requirement']['target_angle_deg'])):
            errors.append('TARGET_FOLD_ANGLE_NONFINITE')
        if 'minimum_hinge_spacing' in task['manufacturing_constraints']:
            errors.append('ADDITIONAL_HINGE_CONSTRAINT_FORBIDDEN')
    else:
        joint_count = mechanism_scope["revolute_joint_count"]
        if joint_count["minimum"] > joint_count["maximum"]:
            errors.append("REVOLUTE_JOINT_COUNT_INTERVAL_REVERSED")
        if mechanism_scope["maximum_drives"] > joint_count["maximum"]:
            errors.append("MAXIMUM_DRIVES_EXCEEDS_MAXIMUM_JOINTS")
    manufacturing = task["manufacturing_constraints"]
    if (
        "minimum_link_length" in manufacturing
        and "maximum_link_length" in manufacturing
        and manufacturing["minimum_link_length"] > manufacturing["maximum_link_length"]
    ):
        errors.append("LINK_LENGTH_INTERVAL_REVERSED")
    errors.extend(_drive_constraint_errors(task))
    fixed = _world_polygon(task["fixed_wing"], "fixed_wing", errors)
    moving = _world_polygon(task["moving_wing"], "moving_wing", errors)
    if fixed is None or moving is None:
        return errors

    common_pairs = _common_full_edge_pairs(fixed, moving)
    partial_pairs = _partial_collinear_overlap_pairs(fixed, moving)
    if partial_pairs:
        errors.append("COMMON_EDGE_PARTIAL_OVERLAP")
    if len(common_pairs) != 1:
        errors.append(f"FULL_COMMON_EDGE_COUNT:{len(common_pairs)}")
    if _polygon_interiors_overlap(fixed, moving):
        errors.append("WING_INTERIORS_OVERLAP")
    if _has_extra_boundary_contact(fixed, moving, set(common_pairs)):
        errors.append("WING_BOUNDARY_EXTRA_CONTACT")

    if len(common_pairs) == 1:
        fixed_edge_index, moving_edge_index = common_pairs[0]
        separation = check_wing_separation_at_time(
            fixed,
            moving,
            time=0.0,
            required_clearance=float(task["minimum_safe_clearance"]),
            initial_common_edge=_edges(fixed)[fixed_edge_index],
            tolerance=_EPSILON,
        )
        if separation.status is not WingSeparationStatus.SAFE:
            errors.append(f"INITIAL_WING_CONTACT_SEMANTICS:{separation.reason}")

    errors.extend(_installation_zone_errors(task, fixed, moving))
    errors.extend(_explicit_open_domain_errors(task, fixed, moving, common_pairs))
    errors.extend(_keep_out_errors(task))
    return errors


def _explicit_open_domain_errors(
    task: Mapping[str, Any],
    fixed: list[Point],
    moving: list[Point],
    common_pairs: list[tuple[int, int]],
) -> list[str]:
    """Validate optional strict-open skin/interface/drive declarations.

    These declarations make the distinction between a geometric polygon and
    its admissible *open* interior explicit.  Candidate-level containment is a
    later proof obligation; this function only validates that the task asks
    for it consistently and that the declared eroded domain fits the wings.
    """

    errors: list[str] = []
    skin = task.get("skin_and_installation")
    if isinstance(skin, Mapping):
        if skin["installation_domain_boundary_mode"] != "OPEN":
            errors.append("INSTALLATION_DOMAIN_MUST_BE_STRICT_OPEN")
        if skin["initial_full_entity_containment_required"] is not True:
            errors.append("INITIAL_FULL_ENTITY_CONTAINMENT_REQUIRED")
        domain = _geometry_polygon(
            skin["unified_installation_domain"],
            "skin_and_installation.unified_installation_domain",
            errors,
        )
        if domain is not None:
            common_edge = (
                _edges(fixed)[common_pairs[0][0]] if len(common_pairs) == 1 else None
            )
            samples = list(domain) + [
                ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
                for start, end in _edges(domain)
            ]
            if any(
                not (
                    _point_in_polygon(point, fixed, strict=True)
                    or _point_in_polygon(point, moving, strict=True)
                    or (
                        common_edge is not None
                        and _on_segment(point, common_edge)
                        and not any(_same_point(point, endpoint) for endpoint in common_edge)
                    )
                )
                for point in samples
            ):
                errors.append("UNIFIED_INSTALLATION_DOMAIN_NOT_STRICTLY_INSIDE_WINGS")
            if len(common_pairs) == 1:
                fixed_common, moving_common = common_pairs[0]
                exterior_edges = [
                    edge for index, edge in enumerate(_edges(fixed)) if index != fixed_common
                ] + [
                    edge
                    for index, edge in enumerate(_edges(moving))
                    if index != moving_common
                ]
                measured = min(
                    _segment_distance(domain_edge, exterior_edge)
                    for domain_edge in _edges(domain)
                    for exterior_edge in exterior_edges
                )
                if abs(measured - float(skin["skin_thickness"])) > _EPSILON:
                    errors.append("UNIFIED_INSTALLATION_DOMAIN_SKIN_OFFSET_MISMATCH")
        if any(zone.get("boundary_mode") != "OPEN" for zone in task["installation_zones"]):
            errors.append("ANCHOR_INSTALLATION_ZONES_MUST_BE_STRICT_OPEN")

    interface = task.get("interface_constraint")
    if isinstance(interface, Mapping) and len(common_pairs) == 1:
        actual = _edges(fixed)[common_pairs[0][0]]
        declared = tuple(tuple(float(value) for value in point) for point in interface["common_edge"])
        passage = tuple(
            tuple(float(value) for value in point)
            for point in interface["open_passage_segment"]
        )
        if not _same_edge(actual, declared):
            errors.append("DECLARED_INTERFACE_DOES_NOT_MATCH_COMMON_EDGE")
        if (
            _collinear_overlap_length(actual, passage) + _EPSILON < _distance(*passage)
            or any(_same_point(point, endpoint) for point in passage for endpoint in actual)
        ):
            errors.append("OPEN_PASSAGE_NOT_STRICTLY_INSIDE_COMMON_EDGE")

    fold = task["fold_requirement"]
    if fold.get("moving_wing_translation") not in {None, "MECHANISM_GENERATED"}:
        errors.append("MOVING_WING_TRANSLATION_MUST_BE_MECHANISM_GENERATED")
    if fold.get("prescribed_fixed_pivot") is True:
        errors.append("PRESCRIBED_FIXED_PIVOT_FORBIDDEN")

    strategy = task.get("drive_strategy")
    if isinstance(strategy, Mapping):
        expected = [
            "SINGLE_DRIVE_ONE_DOF",
            "SINGLE_MOTOR_MECHANICAL_SYNCHRONIZATION",
            "DUAL_DRIVE",
            "MORE_DRIVES_ONLY_IF_NECESSARY",
        ]
        if list(strategy["priority"]) != expected:
            errors.append("DRIVE_STRATEGY_PRIORITY_INVALID")
    return errors


def _drive_constraint_errors(task: Mapping[str, Any]) -> list[str]:
    """Validate relationships that JSON Schema cannot express for drive limits.

    Speed and acceleration are dimensional quantities, so a duration is
    required before a candidate can be screened against either limit.  The
    checks intentionally reject contradictory task declarations early rather
    than allowing an unmeasured constraint to look satisfied.
    """

    constraints = task.get("drive_constraints")
    if constraints is None:
        return []
    if not isinstance(constraints, Mapping):  # guarded by schema, defensive for callers
        return ["DRIVE_CONSTRAINTS_NOT_OBJECT"]
    fold = task["fold_requirement"]
    initial = float(fold["initial_angle_deg"])
    target = float(fold["target_angle_deg"])
    sweep = target - initial
    errors: list[str] = []
    maximum_angle = constraints.get("maximum_angle_deg")
    if maximum_angle is not None and max(abs(initial), abs(target)) > float(maximum_angle) + _EPSILON:
        errors.append("DRIVE_MAXIMUM_ANGLE_INSUFFICIENT")
    maximum_stroke = constraints.get("maximum_stroke_deg")
    if maximum_stroke is not None and abs(sweep) > float(maximum_stroke) + _EPSILON:
        errors.append("DRIVE_MAXIMUM_STROKE_INSUFFICIENT")
    direction = constraints.get("direction")
    if direction == "POSITIVE" and sweep < -_EPSILON:
        errors.append("DRIVE_DIRECTION_CONFLICT")
    elif direction == "NEGATIVE" and sweep > _EPSILON:
        errors.append("DRIVE_DIRECTION_CONFLICT")
    if (
        "maximum_angular_velocity_deg_s" in constraints
        or "maximum_angular_acceleration_deg_s2" in constraints
    ) and "motion_duration_s" not in constraints:
        errors.append("DRIVE_MOTION_DURATION_REQUIRED")
    return errors


def _installation_zone_errors(
    task: Mapping[str, Any], fixed: list[Point], moving: list[Point]
) -> list[str]:
    errors: list[str] = []
    zones = task["installation_zones"]
    owners = [zone["owner"] for zone in zones]
    if owners.count("FIXED_WING") != 1:
        errors.append("FIXED_INSTALLATION_ZONE_COUNT_NOT_ONE")
    if owners.count("MOVING_WING") != 1:
        errors.append("MOVING_INSTALLATION_ZONE_COUNT_NOT_ONE")
    for index, zone in enumerate(zones):
        owner = zone["owner"]
        expected_frame = "world" if owner == "FIXED_WING" else "moving-wing-local"
        if zone["coordinate_frame_id"] != expected_frame:
            errors.append(f"INSTALLATION_ZONE_FRAME_INVALID:{index}")
            continue
        zone_polygon = _geometry_polygon(
            zone["geometry"], f"installation_zones[{index}]", errors
        )
        if zone_polygon is None:
            continue
        if owner == "MOVING_WING":
            pose = task["moving_wing"]["initial_pose_in_world"]
            zone_polygon = _transform(zone_polygon, pose)
        unrestricted = task.get('anchor_placement_policy') == 'UNRESTRICTED_WITHIN_INITIAL_ENTITY_DOMAIN'
        host = task['skin_and_installation']['unified_installation_domain']['vertices'] if unrestricted else fixed if owner == "FIXED_WING" else moving
        if unrestricted and (len(zone_polygon) != len(host) or any(not _same_point(a, b) for a, b in zip(zone_polygon, host, strict=True))):
            errors.append(f'UNRESTRICTED_ANCHORS_REQUIRE_FULL_INSTALLATION_DOMAIN:{index}')
        if not _polygon_within(zone_polygon, host):
            errors.append(f"INSTALLATION_ZONE_OUTSIDE_OWNER:{index}")
        margin = float(zone.get("minimum_edge_margin", 0.0))
        if margin > 0 and _polygon_boundary_distance(zone_polygon, host) + _EPSILON < margin:
            errors.append(f"INSTALLATION_ZONE_EDGE_MARGIN_VIOLATED:{index}")
    return errors


def _keep_out_errors(task: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    zone_ids: set[str] = set()
    for index, zone in enumerate(task["keep_out_zones"]):
        zone_id = zone["zone_id"]
        if zone_id in zone_ids:
            errors.append(f"KEEP_OUT_ID_DUPLICATE:{zone_id}")
        zone_ids.add(zone_id)
        if zone["coordinate_frame_id"] != "world":
            errors.append(f"KEEP_OUT_FRAME_INVALID:{index}")
        _geometry_polygon(zone["geometry"], f"keep_out_zones[{index}]", errors)
    return errors


def _world_polygon(
    record: Mapping[str, Any], field: str, errors: list[str]
) -> list[Point] | None:
    polygon = _geometry_polygon(record["geometry"], field, errors)
    if polygon is None:
        return None
    if field == "moving_wing":
        return _transform(polygon, record["initial_pose_in_world"])
    return polygon


def _geometry_polygon(
    value: Mapping[str, Any], field: str, errors: list[str]
) -> list[Point] | None:
    if value["type"] != "POLYGON":
        errors.append(f"GEOMETRY_NOT_YET_COMPILED_TO_POLYGON:{field}")
        return None
    polygon = [(float(point[0]), float(point[1])) for point in value["vertices"]]
    if not _is_simple_polygon(polygon):
        errors.append(f"POLYGON_NOT_SIMPLE_OR_DEGENERATE:{field}")
        return None
    return polygon


def _transform(points: Sequence[Point], pose: Mapping[str, Any]) -> list[Point]:
    tx, ty = (float(value) for value in pose["translation"])
    angle = float(pose["rotation_deg"]) * pi / 180.0
    return [
        (tx + cos(angle) * x - sin(angle) * y, ty + sin(angle) * x + cos(angle) * y)
        for x, y in points
    ]


def _is_simple_polygon(polygon: Sequence[Point]) -> bool:
    if len(polygon) < 3 or abs(_signed_area(polygon)) <= _EPSILON:
        return False
    if any(not isfinite(value) for point in polygon for value in point):
        return False
    edges = _edges(polygon)
    if any(_distance(a, b) <= _EPSILON for a, b in edges):
        return False
    for first_index, first in enumerate(edges):
        for second_index, second in enumerate(edges[first_index + 1 :], start=first_index + 1):
            if second_index in {first_index + 1, (first_index + len(edges) - 1) % len(edges)}:
                continue
            if _segments_intersect(first, second):
                return False
    return True


def _polygon_interiors_overlap(first: Sequence[Point], second: Sequence[Point]) -> bool:
    if any(_point_in_polygon(point, second, strict=True) for point in first):
        return True
    if any(_point_in_polygon(point, first, strict=True) for point in second):
        return True
    return any(_proper_intersection(a, b) for a in _edges(first) for b in _edges(second))


def _common_full_edge_pairs(
    first: Sequence[Point], second: Sequence[Point]
) -> list[tuple[int, int]]:
    return [
        (index_a, index_b)
        for index_a, edge_a in enumerate(_edges(first))
        for index_b, edge_b in enumerate(_edges(second))
        if _same_edge(edge_a, edge_b)
    ]


def _partial_collinear_overlap_pairs(
    first: Sequence[Point], second: Sequence[Point]
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for index_a, edge_a in enumerate(_edges(first)):
        for index_b, edge_b in enumerate(_edges(second)):
            if _collinear_overlap_length(edge_a, edge_b) > _EPSILON and not _same_edge(
                edge_a, edge_b
            ):
                pairs.append((index_a, index_b))
    return pairs


def _has_extra_boundary_contact(
    first: Sequence[Point], second: Sequence[Point], common_pairs: set[tuple[int, int]]
) -> bool:
    shared_endpoints = {
        endpoint
        for first_index, second_index in common_pairs
        for endpoint in (*_edges(first)[first_index], *_edges(second)[second_index])
    }
    for index_a, edge_a in enumerate(_edges(first)):
        for index_b, edge_b in enumerate(_edges(second)):
            if (index_a, index_b) in common_pairs or not _segments_intersect(edge_a, edge_b):
                continue
            contacts = _segment_contact_points(edge_a, edge_b)
            if not contacts or any(
                not any(_same_point(contact, shared) for shared in shared_endpoints)
                for contact in contacts
            ):
                return True
    return False


def _polygon_within(inner: Sequence[Point], outer: Sequence[Point]) -> bool:
    if any(not _point_in_polygon(point, outer, strict=False) for point in inner):
        return False
    for start, end in _edges(inner):
        midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        if not _point_in_polygon(midpoint, outer, strict=False):
            return False
        if any(_proper_intersection((start, end), outer_edge) for outer_edge in _edges(outer)):
            return False
    return True


def _polygon_boundary_distance(first: Sequence[Point], second: Sequence[Point]) -> float:
    return min(
        _segment_distance(edge_a, edge_b)
        for edge_a in _edges(first)
        for edge_b in _edges(second)
    )


def _edges(polygon: Sequence[Point]) -> list[tuple[Point, Point]]:
    return list(zip(polygon, polygon[1:] + polygon[:1], strict=True))


def _same_edge(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    return (_same_point(first[0], second[0]) and _same_point(first[1], second[1])) or (
        _same_point(first[0], second[1]) and _same_point(first[1], second[0])
    )


def _same_point(first: Point, second: Point) -> bool:
    return _distance(first, second) <= _EPSILON


def _segments_intersect(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    a, b = first
    c, d = second
    ab_c = _cross(a, b, c)
    ab_d = _cross(a, b, d)
    cd_a = _cross(c, d, a)
    cd_b = _cross(c, d, b)
    if (ab_c > _EPSILON and ab_d < -_EPSILON or ab_c < -_EPSILON and ab_d > _EPSILON) and (
        cd_a > _EPSILON and cd_b < -_EPSILON or cd_a < -_EPSILON and cd_b > _EPSILON
    ):
        return True
    return any(
        _on_segment(point, segment)
        for point, segment in ((a, second), (b, second), (c, first), (d, first))
    )


def _proper_intersection(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    a, b = first
    c, d = second
    return (_cross(a, b, c) * _cross(a, b, d) < -_EPSILON) and (
        _cross(c, d, a) * _cross(c, d, b) < -_EPSILON
    )


def _collinear_overlap_length(first: tuple[Point, Point], second: tuple[Point, Point]) -> float:
    a, b = first
    c, d = second
    if abs(_cross(a, b, c)) > _EPSILON or abs(_cross(a, b, d)) > _EPSILON:
        return 0.0
    direction = (b[0] - a[0], b[1] - a[1])
    length = _distance(a, b)
    if length <= _EPSILON:
        return 0.0
    first_interval = (0.0, length)
    second_interval = (
        ((c[0] - a[0]) * direction[0] + (c[1] - a[1]) * direction[1]) / length,
        ((d[0] - a[0]) * direction[0] + (d[1] - a[1]) * direction[1]) / length,
    )
    return max(
        0.0,
        min(max(first_interval), max(second_interval))
        - max(min(first_interval), min(second_interval)),
    )


def _point_in_polygon(point: Point, polygon: Sequence[Point], *, strict: bool) -> bool:
    if any(_on_segment(point, edge) for edge in _edges(polygon)):
        return not strict
    inside = False
    px, py = point
    for (x1, y1), (x2, y2) in _edges(polygon):
        if (y1 > py) != (y2 > py) and px < (x2 - x1) * (py - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _on_segment(point: Point, segment: tuple[Point, Point]) -> bool:
    start, end = segment
    return abs(_cross(start, end, point)) <= _EPSILON and (
        min(start[0], end[0]) - _EPSILON <= point[0] <= max(start[0], end[0]) + _EPSILON
        and min(start[1], end[1]) - _EPSILON <= point[1] <= max(start[1], end[1]) + _EPSILON
    )


def _segment_distance(first: tuple[Point, Point], second: tuple[Point, Point]) -> float:
    if _segments_intersect(first, second):
        return 0.0
    return min(
        *(_point_segment_distance(point, second) for point in first),
        *(_point_segment_distance(point, first) for point in second),
    )


def _point_segment_distance(point: Point, segment: tuple[Point, Point]) -> float:
    start, end = segment
    dx, dy = end[0] - start[0], end[1] - start[1]
    denominator = dx * dx + dy * dy
    if denominator <= _EPSILON:
        return _distance(point, start)
    ratio = max(
        0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denominator)
    )
    return _distance(point, (start[0] + ratio * dx, start[1] + ratio * dy))


def _segment_contact_points(
    first: tuple[Point, Point], second: tuple[Point, Point]
) -> list[Point]:
    """Return finite contact points; collinear overlaps remain an illegal extra contact."""

    if _collinear_overlap_length(first, second) > _EPSILON:
        return []
    return [
        point
        for point in (*first, *second)
        if _on_segment(point, first) and _on_segment(point, second)
    ]


def _cross(first: Point, second: Point, point: Point) -> float:
    return (second[0] - first[0]) * (point[1] - first[1]) - (second[1] - first[1]) * (
        point[0] - first[0]
    )


def _distance(first: Point, second: Point) -> float:
    return ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5


def _signed_area(polygon: Sequence[Point]) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in _edges(polygon)) / 2.0


def _json_clone(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(value))
