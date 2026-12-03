"""Transform lineage-bound records into guide training tensors."""
import numpy as np

from folding_mechanism.physics.corpus import identity
from .guided_closure import guidance_base, guide_condition


def held(group):
    return int(identity(["bench-calibration", group])[:8], 16) % 5 == 0


def guide_arrays(examples):
    conditions, endpoints, direct = [], [], []
    for row, target, is_direct in examples:
        condition = guide_condition(row, is_direct)
        endpoint = np.where(condition["guide_valid"], target - guidance_base(row, is_direct), 0.)
        conditions.append(condition)
        endpoints.append(endpoint)
        direct.append(is_direct)
    return {"condition": {key: np.stack([c[key] for c in conditions]) for key in conditions[0]},
            "endpoints": np.asarray(endpoints, dtype=np.float32), "direct": np.asarray(direct, dtype=np.bool_)}


def guide_split(roots, recovered, causal):
    train, valid = [], []
    guides = recovered["guides"]
    for key, values in guides.items():
        example = (roots[key], np.asarray(values), True)
        (valid if held(key) else train).append(example)
    for row in causal:
        key = row["source_root_id"]
        if key in guides:
            example = (row, np.asarray(guides[key]), False)
            (valid if held(key) else train).append(example)
    return guide_arrays(train), guide_arrays(valid)
