"""Reuse finite skin checks, with the user's explicit rod projection convention."""
from pathlib import Path
import sys

from spatial_folding_wing.dual_route.storage import evidence, read
from spatial_folding_wing.dual_route_v3 import model as previous

ROOT=previous.ROOT
REFERENCE=ROOT / "results/folding_wing_external_task_integration_v1_attempt2/reference_130_gap0p5/selected_planar_layout.json"
CHECKER="COMMON_FINITE_PROJECTED_LINKAGE_V6"
ACCEPTED="ACCEPTED_SAMPLED_TASK"


def validate(task):
    previous.validate_task(task)
    if task["collision_policy"]["rod_rod"]!="PROJECTION_OVERLAP_ALLOWED":
        raise ValueError("This research profile allows rod projection crossings")
    if "local_joint_contact" in task:
        raise ValueError("Local same-layer rod contact is outside this research profile")


class Environment(previous.Environment):
    def __init__(self,task):
        validate(task)
        super().__init__(task)
        sources=[Path(m.__file__) for name,m in tuple(sys.modules.items())
                 if name.startswith("spatial_folding_wing.general.") and getattr(m,"__file__",None)]
        self.provenance.update(evidence([REFERENCE,*Path(__file__).parent.glob("*.py"),*sources],ROOT))


def check(task,built,owner_joints):
    result=previous.check(task,built,built["frames"],built["skins"],built["mounts"],owner_joints)
    result["checker"]=CHECKER
    result["scope"]="Finite pose sampling; rod projection crossings permitted and never create joints. Rod/skin, skin/skin, installation, opening and numerical closure checked."
    return result


def reference_task(target,step=1):
    import copy
    original=read(REFERENCE)["task"]
    aircraft=original["aircraft"]
    r=aircraft["r"]
    co,si=(1-r*r)/(1+r*r),2*r/(1+r*r)
    def p(x,n):
        return [x,150+(n+si*x)/co]
    lo,hi=aircraft["lower_normal_level"],aircraft["lower_normal_level"]+aircraft["H"]
    zone=[p(-aircraft["LG"],lo),p(aircraft["LW"],lo),p(aircraft["LW"],hi),p(-aircraft["LG"],hi)]
    return {"schema":"folding-wing-multifamily-task/v3","task_id":f"v6_reference_{target}",
        "aircraft":copy.deepcopy(aircraft),"target_angle_deg":target,
        "ordinary_clearance_mm":original["ordinary_clearance_mm"],"seam_opening_mm":original["seam_opening_mm"],
        "installation_boundary_mode":"OPEN","installation_center_zones":{"G":zone,"W":copy.deepcopy(zone)},
        "installation_semantics":"INHERITED_UNIFIED_SLOPED_CAVITY",
        "cut_bounds":{"x0_mm":[-12,0],"s":[.075,.075]},
        "fourbar_section":{"rod_radius_mm":3.4,"eye_radius_mm":6},
        "search_seed_transform":{"scale":1,"translation_mm":[0,0]},
        "collision_policy":{"rod_rod":"PROJECTION_OVERLAP_ALLOWED"},
        "sampling":{"step_deg":step,"startup_angles_deg":[.01,.1,.5],"tolerance_mm":1e-8,
                    "closure_tolerance_mm":1e-6,"singularity_floor":1e-6}}
