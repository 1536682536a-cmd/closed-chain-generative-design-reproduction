"""Independent topology adapters sharing cavity, poses and sampled acceptance."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from spatial_folding_wing.planar.fourbar import FourBarGeometry, solve_configuration, closure_residual
from spatial_folding_wing.general.planar_topology import canonical_planar_topology_code
from spatial_folding_wing.dual_route.storage import evidence, read
from .model import ROOT, number, pose_angles, rotation, transform

I = np.eye(2)
ZERO = np.zeros(2)
FOURBAR_SOURCE = ROOT / "results/upward_fold_4r_120_baseline.json"


def topology_code(bodies, pairs):
    return canonical_planar_topology_code(bodies, pairs)


def capsule(name, owner, first, second, radius):
    return {"id": name, "owner": owner, "shape": "CAPSULE",
            "points": np.array([first, second]).tolist(), "radius": float(radius)}


class DoubleParallelogram:
    family = "coupled_symmetric_linkage"
    bodies = ("G", "W", "L0", "L1", "L2", "L3")
    pairs = (("G", "L0"), ("G", "L1"), ("L0", "L2"), ("L1", "L2"), ("L0", "L3"), ("L3", "W"), ("L2", "W"))
    owner_joints = {"G": ["J1", "J2"], "L0": ["J1", "J3", "J5"],
                    "L1": ["J2", "J4"], "L2": ["J3", "J4", "J7"],
                    "L3": ["J5", "J6"], "W": ["J6", "J7"]}

    def proposals(self, environment, cuts):
        initial = environment.context.protocol["shared_initial_parameters"]
        for cut in cuts:
            for ax, ay, station in ((0, 0, initial[3]), (0, 0, .583), (1, -1, .587)):
                yield {"family": self.family, "cut": cut, "parameters": [ax, ay, cut["x0_mm"], station]}

    def build(self, environment, spec):
        geometry, old_spec = environment.geometry(spec["cut"], spec["parameters"])
        members = [{k: obj[k] for k in ("id", "owner", "shape", "points", "radius")}
                   for obj in geometry["objects"] if not obj["id"].startswith("skin:")]
        skins = [o for o in geometry["objects"] if o["id"].startswith("skin:")]
        vector = old_spec["layout_vector"]
        C, A, b, g = [np.array(vector[i:i + 2]) for i in (0, 2, 4, 6)]
        station = vector[8]
        initial_joints = {k: np.array([number(v) for v in p]) for k, p in geometry["joints_deployed_mm"].items()}
        frames = []
        for angle in pose_angles(environment.task):
            R, poses = rotation(angle), {}
            for owner, motion in geometry["motions"].items():
                if motion["kind"] == "FIXED":
                    poses[owner] = (I, ZERO)
                elif motion["kind"] == "ROTATE":
                    pivot = np.array(motion["pivot_mm"])
                    poses[owner] = (R, pivot - R @ pivot)
                elif motion["kind"] == "TRANSLATE":
                    vector_b = np.array(motion["vector_mm"])
                    poses[owner] = (I, R @ vector_b - vector_b)
                else:
                    raise ValueError("Unsupported rigid motion")
            rb = R @ b
            joints = {"J1": A, "J2": A + g, "J3": A + rb, "J4": A + g + rb,
                      "J5": A + station * rb, "J6": C + station * rb, "J7": C + rb}
            residual = max(float(np.linalg.norm(transform([initial_joints[joint]], poses[owner])[0] - joints[joint]))
                           for owner, joint_ids in self.owner_joints.items() for joint in joint_ids)
            sine = abs(float(np.linalg.det(np.array([g, rb])))) / (np.linalg.norm(g) * np.linalg.norm(rb))
            frames.append({"angle_deg": angle, "poses": poses, "joints": joints,
                           "closure_residual_mm": residual, "singularity_measure": float(sine)})
        mounts = [{"owner": owner, "joint": joint, "point": initial_joints[joint].tolist()}
                  for owner in ("G", "W") for joint in self.owner_joints[owner]]
        return {"members": members, "intrinsic": {"layout_vector": vector, "members": members},
                "frames": frames, "skins": skins, "mounts": mounts}


class Fourbar:
    family = "coupler_fourbar"
    bodies = ("G", "W", "L0", "L1")
    pairs = (("G", "L0"), ("L0", "W"), ("W", "L1"), ("L1", "G"))
    owner_joints = {"G": ["A", "D"], "L0": ["A", "B"], "W": ["B", "C"], "L1": ["D", "C"]}

    def __init__(self):
        self.source = read(FOURBAR_SOURCE)

    def proposals(self, environment, cuts):
        scale = environment.task["search_seed_transform"]["scale"]
        offset = np.array(environment.task["search_seed_transform"]["translation_mm"])
        original = self.source["joints"]
        joints = {key: (scale * np.array(original[name]) + offset).tolist()
                  for key, name in (("A", "A"), ("B", "B_initial"), ("C", "C_initial"), ("D", "D"))}
        for cut in cuts:
            for shift in (0., 1., -1.):
                moved = {key: [point[0] + shift, point[1]] for key, point in joints.items()}
                yield {"family": self.family, "cut": cut, "joints": moved,
                       "maximum_input_sweep_deg": self.source["drive"]["sweep_deg"] * 1.15}

    def build(self, environment, spec):
        A, B, C, D = [np.array(spec["joints"][key]) for key in ("A", "B", "C", "D")]
        ground = np.linalg.norm(D - A)
        phi = math.atan2((D - A)[1], (D - A)[0])
        local_to_world = rotation(math.degrees(phi))
        theta0 = math.atan2((B - A)[1], (B - A)[0]) - phi
        beta0_world = math.atan2((C - B)[1], (C - B)[0])
        gamma0_world = math.atan2((C - D)[1], (C - D)[0])
        geom = FourBarGeometry(float(ground), float(np.linalg.norm(B - A)),
                               float(np.linalg.norm(C - B)), float(np.linalg.norm(C - D)))
        determinant = float(np.linalg.det(np.array([D - B, C - B])))
        if abs(determinant) < 1e-9:
            raise ValueError("UNKNOWN_INITIAL_ASSEMBLY_SINGULARITY")
        sign = 1 if determinant > 0 else -1

        def configuration(delta):
            value = solve_configuration(geom, theta0 + math.radians(delta), assembly_sign=sign)
            b, c = A + local_to_world @ value.moving_pivot_b, A + local_to_world @ value.moving_pivot_c
            beta = math.atan2((c - b)[1], (c - b)[0])
            fold = math.degrees(math.atan2(math.sin(beta - beta0_world), math.cos(beta - beta0_world)))
            return value, b, c, fold

        target = environment.task["target_angle_deg"]
        bracket, previous = None, (0., 0.)
        for delta in np.linspace(0, spec["maximum_input_sweep_deg"], 257)[1:]:
            try:
                fold = configuration(float(delta))[3]
            except ValueError:
                break
            if fold < previous[1] - 1e-7:
                raise ValueError("UNKNOWN_NONMONOTONE_FOURBAR_BRANCH")
            if fold >= target:
                bracket = (previous[0], float(delta))
                break
            previous = (float(delta), fold)
        if bracket is None:
            raise ValueError("UNKNOWN_TARGET_NOT_REACHED_BEFORE_BRANCH_OR_DRIVE_LIMIT")
        terminal = brentq(lambda x: configuration(x)[3] - target, *bracket, xtol=1e-11)
        frames = []
        for angle in pose_angles(environment.task):
            delta = 0. if angle == 0 else (terminal if angle == target else brentq(
                lambda x: configuration(x)[3] - angle, 0., terminal, xtol=1e-11))
            value, b, c, fold = configuration(delta)
            input_R = rotation(delta)
            output_R = rotation(math.degrees(math.atan2((c - D)[1], (c - D)[0]) - gamma0_world))
            wing_R = rotation(fold)
            poses = {"G": (I, ZERO), "L0": (input_R, A - input_R @ A),
                     "L1": (output_R, D - output_R @ D), "W": (wing_R, b - wing_R @ B)}
            residual = float(np.linalg.norm(closure_residual(geom, value.input_angle, value.coupler_angle, value.output_angle)))
            residual = max(residual, abs(fold - angle) * max(geom.input_link, geom.output_link) * math.pi / 180)
            frames.append({"angle_deg": angle, "input_delta_deg": delta, "poses": poses,
                           "joints": {"A": A, "B": b, "C": c, "D": D},
                           "closure_residual_mm": residual,
                           "singularity_measure": abs(math.sin(value.coupler_angle - value.output_angle))})
        section = environment.task["fourbar_section"]
        members = []
        initial = {"A": A, "B": B, "C": C, "D": D}
        for owner, joints in self.owner_joints.items():
            first, second = (initial[j] for j in joints)
            members.append(capsule(f"body:{owner}:0", owner, first, second, section["rod_radius_mm"]))
            for joint in joints:
                point = initial[joint]
                members.append(capsule(f"endeye:{owner}:{joint}", owner, point, point, section["eye_radius_mm"]))
        geometry, _ = environment.geometry(spec["cut"])
        skins = [o for o in geometry["objects"] if o["id"].startswith("skin:")]
        mounts = [{"owner": owner, "joint": joint, "point": initial[joint].tolist()}
                  for owner in ("G", "W") for joint in self.owner_joints[owner]]
        return {"members": members, "intrinsic": {"joints": spec["joints"], "section": section,
                    "members": members, "assembly_sign": sign},
                "frames": frames, "skins": skins, "mounts": mounts}


def registry():
    return {adapter.family: adapter for adapter in (DoubleParallelogram(), Fourbar())}
