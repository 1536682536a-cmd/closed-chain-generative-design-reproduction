"""Build source-disjoint training, tuning and confirmation evidence."""
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
import torch

from folding_mechanism.physics import corpus as physics
from .guided_closure import guide_condition
from .guide_data import guide_arrays, held
from .training_scope import allowed_training

VARIANTS = ("static", "witness", "prefix", "full")
MODES = ("correct", "shuffled", "perturbed", "no_witness")


def features(condition, variant):
    """Keep the frozen encoder interface, including the witness-only motion flag."""
    result = dict(condition)
    if variant in ("static", "witness"):
        result["time_valid"] = torch.zeros_like(result["time_valid"])
    if variant in ("static", "prefix"):
        result["witness_valid"] = torch.zeros_like(result["witness_valid"])
    if variant in ("static", "witness"):
        result["motion_valid"] = (result["witness_valid"] if variant == "witness"
                                  else torch.zeros_like(result["motion_valid"]))
    return result


def causal_check(row, division):
    if not allowed_training(row, division):
        raise ValueError("reserved task, role or ancestor in learning data")
    parent_angle = row["parent_outcome"]["last_clear_angle_deg"]
    frames = row["keyframes"]
    inputs = np.asarray([f["input_angle_deg"] for f in frames])
    monotone = not len(inputs) or np.all(np.diff(inputs) * np.sign(inputs[-1]) >= -1.e-8)
    if (not frames or not monotone or abs(abs(frames[-1]["angle_deg"]) - abs(parent_angle)) > 1.e-6
            or row["drive_pair"] != row["terminal"]["drive_pair"]
            or row.get("direct") is not False):
        raise ValueError("input features do not describe the measured pre-repair parent")


def bucket(root, source, tuning_sources):
    if not held(root):
        return "excluded" if source in tuning_sources else "train"
    return "tune" if physics.identity(["bench", root])[0] in "01234567" else "confirm"


def source_data(manifest, roots, recovered, repairs, binding):
    """Partition already-loaded and bound training records by parent lineage."""
    recovered = recovered["guides"]
    for row in repairs:
        if row["source_root_id"] in recovered:
            causal_check(row, manifest["division"])
    valid = [r for r in repairs if r["source_root_id"] in recovered]
    # A physical parent can feed several children. It never crosses a split.
    raw = defaultdict(set)
    for row in valid:
        root = row["source_root_id"]
        raw[row["source_id"]].add(bucket(root, row["source_id"], ()))
    owner = {key: next(iter(values)) for key, values in raw.items() if len(values) == 1}
    sets = {key: [] for key in ("train", "tune", "confirm")}
    for row in valid:
        name = owner.get(row["source_id"])
        if name in sets:
            sets[name].append(row)
    for name, rows in sets.items():
        if not rows:
            raise ValueError(f"empty lineage-isolated {name} partition")
    return manifest, roots, recovered, sets, binding, len(raw) - len(owner)


def guide_examples(roots, recovered, sets):
    result = {}
    for name in ("train", "tune"):
        allowed = {r["source_root_id"] for r in sets[name]}
        direct = [(roots[k], np.asarray(v), True) for k, v in recovered.items()
                  if (k in allowed or (name == "train" and not held(k)))]
        repairs = [(r, np.asarray(recovered[r["source_root_id"]]), False) for r in sets[name]]
        result[name] = guide_arrays(direct + repairs)
    return result


def representative(rows, *, count=48, focus=False):
    def progress(r):
        return r["parent_outcome"]["last_clear_angle_deg"] / abs(r["target_fold_angle_deg"])
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: physics.identity(["bench-parent", r["source_id"], r["record_id"]])):
        if not r.get("first_contact_witness") or len(r["keyframes"]) < 2:
            continue
        ratio = progress(r)
        if focus and not .2 <= ratio <= .8:
            continue
        groups[0 if ratio < .3 else 2 if ratio >= .7 else 1].append(r)
    chosen, parents, roots = [], set(), set()
    while len(chosen) < count and any(groups.values()):
        for bin_ in sorted(groups):
            while groups[bin_]:
                r = groups[bin_].pop(0)
                if r["source_id"] not in parents and r["source_root_id"] not in roots:
                    parents.add(r["source_id"])
                    roots.add(r["source_root_id"])
                    chosen.append(r)
                    break
            if len(chosen) == count:
                break
    if len(chosen) < count:
        raise ValueError(f"need {count} independent parents, obtained {len(chosen)}")
    return chosen


def variants(rows, seed):
    rng = np.random.default_rng(seed)
    output = []
    for row in rows:
        actual = row["first_contact_witness"]
        options = [peer for peer in rows if peer["source_id"] != row["source_id"]
                   and peer["body_count"] == row["body_count"]
                   and peer["first_contact_witness"]["kind"] == actual["kind"]
                   and abs(peer["last_clear_angle_deg"] / peer["target_fold_angle_deg"] -
                           row["last_clear_angle_deg"] / row["target_fold_angle_deg"]) <= .15]
        peer = min(options, key=lambda r: abs(r["last_clear_angle_deg"] / r["target_fold_angle_deg"] -
                                             row["last_clear_angle_deg"] / row["target_fold_angle_deg"])) if options else None
        shuffled = None
        if peer:
            witness = deepcopy(peer["first_contact_witness"])
            witness["angle_deg"] = actual["angle_deg"]
            shuffled = {**row, "first_contact_witness": witness}
        perturbed = deepcopy(actual)
        if "witness_points_mm" in perturbed:
            shift = rng.uniform(-2., 2., size=2)
            perturbed["witness_points_mm"] = (np.asarray(perturbed["witness_points_mm"]) + shift).tolist()
        perturbed["gap_mm"] = float(max(0., perturbed.get("gap_mm", 0.) + rng.uniform(.05, .25)))
        output.append({"correct": row, "shuffled": shuffled,
                       "perturbed": {**row, "first_contact_witness": perturbed},
                       "no_witness": {**row, "first_contact_witness": None}, "shuffled_donor": peer["source_id"] if peer else None})
    return output


def tensors(row, device, variant="full"):
    raw = {k: torch.as_tensor(v[None], device=device) for k, v in guide_condition(row, False).items()}
    return features(raw, variant)
