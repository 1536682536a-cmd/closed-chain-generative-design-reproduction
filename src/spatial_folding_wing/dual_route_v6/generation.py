"""Reuse original constraint windows and bind new topology ports to finite seeds."""
from collections import Counter
import copy
import numpy as np

from spatial_folding_wing.dual_route.storage import read
from spatial_folding_wing.dual_route_v3.model import number
from .model import REFERENCE


def domains(environment,policy):
    original=read(REFERENCE)
    cut=copy.deepcopy(original["spec"]["cut"])
    points={j:np.array([number(v) for v in p]) for j,p in original["joints_deployed_mm"].items()}
    native={"family":"coupled_symmetric_linkage","parameters":[0,0,cut["x0_mm"],original["spec"]["station_t"]],"cut":cut}
    result={"coupled_symmetric_linkage":[native]}
    context=environment.context
    constructor=copy.deepcopy(context.protocol)
    constructor["shared_parameter_bounds"]["Ax_shift_mm"]=policy["native_Ax_bounds_mm"]
    constructor["shared_parameter_bounds"]["Ay_shift_mm"]=policy["native_Ay_bounds_mm"]
    constructor["shared_grids"]["A_mm"]=policy["native_A_grid_mm"]
    counts,trace=Counter(),[]
    stream=context.legacy.constraint_candidates(context.control,context.reference,context.config,
        environment.task["target_angle_deg"],constructor,counts,trace,{tuple(native["parameters"])})
    exhausted=False
    for _ in range(policy["proposals_per_family"]-1):
        try:
            spec=next(stream)
        except StopIteration:
            exhausted=True
            break
        vector=spec["layout_vector"]
        result["coupled_symmetric_linkage"].append({"family":"coupled_symmetric_linkage","cut":spec["cut"],
            "parameters":[vector[2]-context.control["layout_vector"][2],vector[3]-context.control["layout_vector"][3],spec["cut"]["x0_mm"],vector[8]]})
    from .adapters import registry
    adapters=registry()
    for family,adapter in adapters.items():
        if family=="coupled_symmetric_linkage":
            continue
        proposals=[]
        for index in range(policy["proposals_per_family"]):
            shifted=((0,0),(8,-8),(-8,8),(16,0))[index//4%4]
            G=[points["J1"]+shifted,points["J2"]+shifted,np.array([-55.,135.])+shifted]
            W=[points["J6"],points["J7"]]
            if index%2:
                G[:2]=G[:2][::-1]
            if index//2%2:
                W=W[::-1]
            F=[points[j] for j in ("J3","J4","J5")]
            F=F[index%3:]+F[:index%3]
            trial_cut={"x0_mm":(-10.3,-12.,-8.,-4.)[index//4%4],"s":cut["s"]}
            if family=="single_hinge":
                hinge=[(-15,280),(-10,280),(-20,270),(-15,290)][index%4]
                proposals.append({"family":family,"cut":trial_cut,"hinge_mm":list(hinge)})
                continue
            if family=="coupler_fourbar":
                proposals.append({"family":family,"cut":trial_cut,
                    "joints":{j:p.tolist() for j,p in zip(("A","D","B","C"),[*G[:2],*W])},
                    "maximum_input_sweep_deg":170})
                continue
            assigned=[]
            gi=wi=fi=0
            for a,b in adapter.pairs:
                if {a,b}=={"G","W"}:
                    point=np.array([-15.,280.])
                elif "G" in (a,b):
                    point=G[gi];gi+=1
                elif "W" in (a,b):
                    point=W[wi];wi+=1
                else:
                    point=F[fi%len(F)];fi+=1
                assigned.append(point.tolist())
            proposals.append({"family":family,"cut":trial_cut,"joint_positions_mm":assigned,
                              "maximum_nfev":policy["maximum_nfev"],"closure_seconds":policy["closure_seconds"]})
        result[family]=proposals
    return result,{"native_generation_counts":dict(counts),"native_generation_trace":trace,
                   "native_stream_exhausted":exhausted,
                   "scope":"Finite binding seeds; two generic sixbar topologies reuse exact derivatives and closed-chain residuals. No task feasibility inherited from a topology graph."}
