"""Reuse the original bore-wall/ligament criterion with connected rigid paths."""
import copy
from itertools import combinations
from pathlib import Path
import numpy as np

from spatial_folding_wing.dual_route.storage import evidence
from spatial_folding_wing.dual_route_v3.adapters import capsule
from spatial_folding_wing.dual_route_v3.model import number
from spatial_folding_wing.dual_route_v6 import adapters as base_adapters,model as base_model
from spatial_folding_wing.dual_route_v4.planner import segment_distance


def audit(built,owner_joints,contract):
    joints=built["frames"][0]["joints"]
    joints={j:np.asarray(p,dtype=float) for j,p in joints.items()}
    checks=[]
    for owner,ports in owner_joints.items():
        objects=[m for m in built["members"] if m["owner"]==owner]
        for joint in ports:
            point=joints[joint][None,:]
            covers=[]
            for obj in objects:
                p=np.array([[number(v) for v in xy] for xy in obj["points"]])
                reserve=number(obj["radius"])-contract["bore_radius_mm"]-contract["minimum_wall_mm"]-float(segment_distance(point,*p)[0])
                if reserve>=-1e-8:
                    covers.append(obj["id"])
            if not covers:
                return {"status":"FAILED","reason":f"BORE_EDGE_MATERIAL:{owner}:{joint}","checks":checks}
            checks.append({"owner":owner,"joint":joint,"covering_components":covers})
        for a,b in combinations(ports,2):
            if np.linalg.norm(joints[a]-joints[b])<2*contract["bore_radius_mm"]+contract["minimum_ligament_mm"]-1e-8:
                return {"status":"FAILED","reason":f"INTERBORE_MATERIAL:{owner}","checks":checks}
        # All finite parts assigned to one body must form a connected union.
        reached={0}
        while True:
            before=len(reached)
            for i in list(reached):
                a=objects[i]
                from spatial_folding_wing.dual_route_v3.model import gap,solid
                for k,b in enumerate(objects):
                    if k not in reached and gap(solid(a,(np.eye(2),np.zeros(2))),solid(b,(np.eye(2),np.zeros(2))))<=1e-8:
                        reached.add(k)
            if len(reached)==before:
                break
        if len(reached)!=len(objects):
            return {"status":"FAILED","reason":f"DISCONNECTED_RIGID_MATERIAL:{owner}","checks":checks}
    return {"status":"PASSED","checks":checks,"contract":contract,
            "scope":"Conservative single-component bore-wall coverage, interbore distance and connected finite union; no axial or force model"}


class Environment(base_model.Environment):
    def __init__(self,task):
        super().__init__(task)
        if task.get("port_material")!={"bore_radius_mm":2.6,"minimum_wall_mm":1,"minimum_ligament_mm":1}:
            raise ValueError("Declare the inherited planar bore-material requirements")
        self.provenance.update(evidence(list(Path(__file__).parent.glob("*.py")),base_model.ROOT))


class PortAdapter:
    def __init__(self,base):
        self.base=base
        self.base_family=base.family
        self.family=base.family+"_ports_v6"
        self.bodies,self.pairs,self.owner_joints=base.bodies,base.pairs,base.owner_joints

    def build(self,environment,spec):
        built=self.base.build(environment,spec)
        initial=audit(built,self.owner_joints,environment.task["port_material"])
        changes=[]
        if initial["status"]!="PASSED" and self.base_family=="coupled_symmetric_linkage":
            # Keep the original sections and motion. Replace only a deficient
            # ternary straight core with two connected rigid material segments.
            joints=built["frames"][0]["joints"]
            for owner,ports in self.owner_joints.items():
                if len(ports)<=2:
                    continue
                original=[m for m in built["members"] if m["id"].startswith(f"body:{owner}:")]
                if len(original)!=1:
                    raise ValueError("Unsupported inherited rigid core")
                radius=number(original[0]["radius"])
                ordered=sorted((float(np.linalg.norm(joints[a]-joints[b])),a,b)
                    for i,a in enumerate(ports) for b in ports[i+1:])
                sets={j:{j} for j in ports}
                added=[]
                for _,a,b in ordered:
                    if sets[a] is sets[b]:continue
                    group=sets[a]|sets[b]
                    for j in group:sets[j]=group
                    added.append(capsule(f"body:{owner}:{len(added)}",owner,joints[a],joints[b],radius))
                built["members"]=[m for m in built["members"] if m not in original]+added
                changes.append({"owner":owner,"radius_mm":radius,"segments":len(added),"new_joints":0})
        final=audit(built,self.owner_joints,environment.task["port_material"])
        if final["status"]!="PASSED":
            raise ValueError("INVALID_PORT_MATERIAL:"+final["reason"])
        built["port_material_audit"]={"before":initial,"after":final,"geometry_changes":changes}
        built["intrinsic"]={**built["intrinsic"],"members":copy.deepcopy(built["members"]),
                            "port_material_contract":environment.task["port_material"]}
        return built


def registry():
    values=[PortAdapter(a) for a in base_adapters.registry().values()]
    return {a.family:a for a in values}
