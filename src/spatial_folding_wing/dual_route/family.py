"""Thin adapter to the existing coupled symmetric linkage geometry and acceptance."""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path
import sys

from spatial_folding_wing.synthesis import compatible_layout_task as api
from spatial_folding_wing.general.planar_topology import canonical_planar_topology_code
from .storage import evidence, identity, task_key

ROOT = api.ROOT
FAMILY = "inherited_coupled_symmetric_linkage_v1"
BODY_IDS = ("G", "W", "L0", "L1", "L2", "L3")
JOINTS = (("G", "L0"), ("G", "L1"), ("L0", "L2"), ("L1", "L2"),
          ("L0", "L3"), ("L3", "W"), ("L2", "W"))


def topology(library):
    code = canonical_planar_topology_code(BODY_IDS, JOINTS)
    return library.put("topologies", {"canonical_code": code}, {
        "body_ids": BODY_IDS, "joint_pairs": JOINTS,
        "family": FAMILY, "level": "NAMED_DIMENSIONAL_FAMILY_AVAILABLE",
        "joint_count": 7, "body_count_including_ground_and_wing": 6,
        "task_adapter": "coupled_symmetric_linkage_fixed_family_v1"})[0]


def add_layout(library, task, spec, geometry, record, provenance, origin):
    """Do not put cavity, skin cut or clearance into intrinsic mechanism identity."""
    topo = topology(library)
    members = [{k: obj[k] for k in ("id", "owner", "shape", "points", "radius", "holes")
                if k in obj} for obj in geometry["objects"] if not obj["id"].startswith("skin:")]
    intrinsic = {"family": FAMILY, "topology_id": topo, "layout_vector": spec["layout_vector"],
                 "members": members, "motions": geometry["motions"],
                 "drive": {"joint": "J1", "member": "L0", "coordinate": "theta_deg"}}
    instance, fresh = library.put("instances", intrinsic, {
        "family": FAMILY, "topology_id": topo, "level": "KINEMATIC_MODEL_AVAILABLE",
        "spec_template": spec, "members": members, "motions": geometry["motions"],
        "units": {"length": "mm", "angle": "degree"},
        "origin": origin})
    diagnostic = record.get("full_stroke", {}).get("diagnostics", {})
    case_identity = {"instance_id": instance, "task_key": task_key(task), "cut": spec["cut"],
                     "status": record["status"], "evidence": provenance}
    case, case_fresh = library.put("cases", case_identity, {
        "instance_id": instance, "family": FAMILY, "task": task,
        "task_key": task_key(task), "spec": spec, "status": record["status"],
        "origin": origin, "evidence_sha256": provenance,
        "metrics": {"target_angle_deg": task["target_angle_deg"],
                    "installation": record.get("installation"),
                    "ordinary_target_sample": diagnostic.get("ordinary_target_min"),
                    "seam_samples": diagnostic.get("seam_diagnostics"),
                    "angle_bracket_deg_exact": record.get("angle_bracket_deg_exact"),
                    "limiting_pair": record.get("limiting_pair")},
        "acceptance_scope": "Inherited fixed family: 21 objects/99 registered pairs; not full assembly or general topology acceptance",
        "full_stroke_calls": record.get("full_stroke_calls", 0)})
    return {"instance_id": instance, "case_id": case, "new_instance": fresh, "new_case": case_fresh}


class Context:
    def __init__(self, task):
        self.task = copy.deepcopy(task)
        self.legacy, self.protocol, self.config, self.reference, self.control, paths = api.load_context(task)
        sources = {Path(m.__file__).resolve() for n, m in tuple(sys.modules.items())
                   if n.startswith("scripts.") and getattr(m, "__file__", None)}
        sources.update(Path(__file__).parent.glob("*.py"))
        self.provenance = evidence([api.SCHEMA, *paths, Path(api.__file__), *sources], ROOT)

    def spec(self, parameters, name):
        return self.legacy.prior.make_spec(self.control, name, parameters)

    def transplant(self, stored, name):
        spec = copy.deepcopy(stored)
        spec.update(id=name, aircraft=copy.deepcopy(self.task["aircraft"]),
                    environment_id=self.task["task_id"], role="LIBRARY_RECHECK")
        return spec

    def evaluate(self, library, spec, directory, origin):
        record = self.legacy.validate(spec, self.config, self.reference,
                                      self.task["target_angle_deg"], directory)
        geometry = self.legacy.study.rebuild(spec, self.reference, self.config)
        provenance = {**self.provenance, **evidence(list(Path(directory).glob(spec["id"] + "*.json")), ROOT)}
        addresses = add_layout(library, self.task, spec, geometry, record, provenance, origin)
        return {**addresses, "status": record["status"],
                "full_stroke_calls": record["full_stroke_calls"],
                "geometry_reconstructions": 2, "elapsed_seconds": record["elapsed_seconds"]}

    def adapt_fixed_pivot(self, stored, name):
        """Keep retrieved A; jointly solve the inherited cut/station window."""
        ax = stored["layout_vector"][2] - self.control["layout_vector"][2]
        ay = stored["layout_vector"][3] - self.control["layout_vector"][3]
        # The inherited affine laws use absolute v measured from the zero-cut
        # probe, not an increment from the retrieved cut. Use the same station
        # reference as the inherited generator before deriving coefficients.
        spec = self.spec([ax, ay, 0, self.protocol["shared_initial_parameters"][3]], name)
        geometry = self.legacy.study.rebuild(spec, self.reference, self.config)
        counts = Counter(generation_geometry_reconstructions=1)
        window = self.legacy.window_from_geometry(spec, geometry, self.config,
                                                  self.task["target_angle_deg"], self.protocol, counts)
        point = self.legacy.nearest_grid_point(window, self.protocol, counts)
        if point is None:
            return None, {"state": "EMPTY_WINDOW_OR_NO_GRID_POINT", "counts": dict(counts)}
        candidate = self.spec([ax, ay, point["v_mm"], point["t"]], name)
        return candidate, {"state": "ADAPTED_CANDIDATE", "counts": dict(counts), "point": point}
