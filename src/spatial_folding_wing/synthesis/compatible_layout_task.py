"""Task adapter for the existing finite-link/skin constructive research family.

The verified geometry and acceptance implementations remain in their original
research modules. This adapter requires the portable workspace, not just the
installed package, and never edits an executed protocol or previous result.
"""
from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = ROOT / "schemas/folding_wing_compatible_layout_task_v1.schema.json"
SOURCE_PROTOCOL = ROOT / "experiments/folding_wing_layout_method_comparison_v2.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_task(task):
    Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8"))).validate(task)

    def finite(value):
        if isinstance(value, dict):
            return all(finite(x) for x in value.values())
        if isinstance(value, (float, int)):
            return math.isfinite(value)
        return True

    if not finite(task):
        raise ValueError("All task numbers must be finite")


def load_context(task):
    """Bind external requirements once; legacy defaults cannot override them."""
    validate_task(task)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    legacy = importlib.import_module("scripts.compare_folding_wing_layout_methods_v2")
    protocol = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    _, config, reference, controls, paths = legacy.load_inputs(ROOT / protocol["source_protocol"])
    control = copy.deepcopy(controls[0])
    control.update(id=task["task_id"], environment_id=task["task_id"], aircraft=copy.deepcopy(task["aircraft"]))
    config = dict(config, fixed_aircraft_section=copy.deepcopy(task["aircraft"]),
                  target_angle_deg=task["target_angle_deg"],
                  target_angles_for_map_deg=[task["target_angle_deg"]],
                  rod_skin_margin_mm=task["ordinary_clearance_mm"],
                  startup_skin_margin_mm=task["seam_opening_mm"])
    return legacy, protocol, config, reference, control, [SOURCE_PROTOCOL, *paths]


def fixed_j7_installation(legacy, control, reference, margin):
    """Exact necessary right-wall bound, limited to this fixed parameter family."""
    material = legacy.study.material
    radii = []
    for obj in reference["objects"]:
        if obj["id"].startswith("body:"):
            incident = "J7" in material.ENDPOINTS[obj["owner"]]
        elif obj["id"].startswith("endeye:"):
            incident = material.EYE_JOINTS[obj["id"]] == "J7"
        else:
            continue
        if incident:
            radii.append(Fraction(str(obj["radius"])))
    if not radii:
        raise ValueError("The inherited geometry has no registered J7 material")
    vector = control["layout_vector"]
    centre = Fraction(str(vector[0])) + Fraction(str(vector[4]))
    required = centre + max(radii) + Fraction(str(margin))
    available = Fraction(str(control["aircraft"]["LW"]))
    return {"joint": "J7", "required_LW_mm_exact": str(required),
            "available_LW_mm_exact": str(available), "radius_mm_exact": str(max(radii)),
            "passed": available >= required, "scope": "FIXED_C_B_AND_MEMBER_SECTIONS"}


def run_task_file(task_path, output):
    """Construct one task with full inherited acceptance and bounded backtracking."""
    start, started = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    task_path, output = Path(task_path).resolve(), Path(output).resolve()
    task = json.loads(task_path.read_text(encoding="utf-8"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON number: {x}")))
    legacy, protocol, config, reference, control, paths = load_context(task)
    output.mkdir(parents=True, exist_ok=False)
    inputs = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p)
              for p in [task_path, SCHEMA, *paths]}
    source_paths = {Path(module.__file__).resolve() for name, module in tuple(sys.modules.items())
                    if name.startswith("scripts.") and getattr(module, "__file__", None)}
    source_paths.update([Path(__file__), ROOT / "src/spatial_folding_wing/cli.py"])
    code = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(source_paths)}
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True))
    write_new(output / "frozen_before_execution.json", {
        "task": task, "input_sha256": inputs, "code_sha256": code,
        "git_head": git_head, "git_tracked_dirty": git_dirty,
        "fixed_parameter_bounds": protocol["shared_parameter_bounds"],
        "fixed_grids": protocol["shared_grids"],
        "inherited_acceptance": "Same material, installation, target-pose and full-stroke checks as v2, with task-specified clearance and opening thresholds",
        "execution_type": "EXPLORATORY_EXTERNAL_TASK_INTEGRATION"})
    counts, trace, attempts = Counter(), [], []
    generation_seconds = 0.0
    state = "FIXED_FAMILY_INSTALLATION_EXCLUDED"
    try:
        tick = time.perf_counter()
        prescreen = fixed_j7_installation(legacy, control, reference, task["ordinary_clearance_mm"])
        prescreen_seconds = time.perf_counter() - tick
        if prescreen["passed"]:
            initial = legacy.prior.make_spec(control, "initial", protocol["shared_initial_parameters"])
            generator = legacy.constraint_candidates(
                control, reference, config, task["target_angle_deg"], protocol, counts, trace,
                {tuple(protocol["shared_initial_parameters"])})

            def proposals():
                yield initial
                yield from generator

            proposals_iter = proposals()
            state = "NO_ACCEPTED_CANDIDATE_WITHIN_BUDGET"
            for index in range(task["max_candidate_validations"]):
                tick = time.perf_counter()
                try:
                    spec = next(proposals_iter)
                except StopIteration:
                    generation_seconds += time.perf_counter() - tick
                    state = "CONSTRUCTION_GRID_EXHAUSTED"
                    break
                generation_seconds += time.perf_counter() - tick
                spec["id"] = f"{task['task_id']}_{index:03d}"
                record = legacy.validate(spec, config, reference, task["target_angle_deg"], output)
                attempts.append(record)
                if record["status"] == legacy.ACCEPTED:
                    state = legacy.ACCEPTED
                    break
        exported = 0
        tick = time.perf_counter()
        if state == legacy.ACCEPTED:
            geometry = legacy.study.rebuild(attempts[-1]["spec"], reference, config)
            exported = 1
            objects = [{k: obj[k] for k in ("id", "owner", "shape", "points", "radius", "holes") if k in obj}
                       for obj in geometry["objects"]]
            write_new(output / "selected_planar_layout.json", {
                "schema": "folding-wing-planar-layout-export/v1", "task": task,
                "spec": attempts[-1]["spec"], "objects": objects,
                "joints_deployed_mm": geometry["joints_deployed_mm"], "motions": geometry["motions"],
                "registered_pairs": legacy.study.parent.registry(geometry, config),
                "verification_record": attempts[-1], "full_assembly": False})
        export_seconds = time.perf_counter() - tick
        result = {"task": task, "state": state, "prescreen": prescreen,
                  "candidate_count": len(attempts), "generation_counts": dict(counts),
                  "export_geometry_reconstructions": exported,
                  "total_geometry_reconstructions": len(attempts) + counts["generation_geometry_reconstructions"] + exported,
                  "full_stroke_calls": sum(x["full_stroke_calls"] for x in attempts),
                  "generation_seconds": generation_seconds,
                  "prescreen_seconds": prescreen_seconds, "export_seconds": export_seconds,
                  "validation_seconds": sum(x["elapsed_seconds"] for x in attempts),
                  "elapsed_seconds": time.perf_counter() - start,
                  "attempt_states": dict(Counter(x["status"] for x in attempts)),
                  "attempts": attempts,
                  "claim_scope": "Bounded inherited planar family; empty construction region or finite-budget failure is not global infeasibility"}
        for name, expected in {**inputs, **code}.items():
            if digest(ROOT / name) != expected:
                raise RuntimeError(f"Input or code changed during execution: {name}")
        write_new(output / "generation_trace.json", trace)
        write_new(output / "summary.json", result)
    except Exception as error:
        write_new(output / "failure.json", {"type": type(error).__name__, "message": str(error),
                                           "attempts": attempts, "generation_trace": trace,
                                           "termination": "EXCEPTION", "completion": "INCOMPLETE"})
        raise
    write_new(output / "execution_manifest.json", {
        "started_utc": started, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - start, "input_sha256": inputs, "code_sha256": code,
        "argv": sys.argv, "python": sys.version, "numpy": legacy.np.__version__,
        "outputs_sha256": {p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*.json")},
        "termination": "NORMAL_COMPLETION", "completion": state})
    return result
