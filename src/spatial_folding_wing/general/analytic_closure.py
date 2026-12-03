"""Exact derivatives of declared 2D point-coincidence closure residuals."""
from math import cos, sin
import numpy as np


def closure_jacobian(joints, intermediate, values):
    values = np.asarray(values, dtype=float)
    if values.shape != (2 + 3 * len(intermediate),) or not np.all(np.isfinite(values)):
        raise ValueError("invalid closure state")
    offsets = {body: 2 + 3*i for i, body in enumerate(intermediate)}
    matrix = np.zeros((2 * len(joints), len(values)), dtype=float)
    for j, joint in enumerate(joints):
        for body, anchor, sign in ((joint.body_i, joint.local_anchor_i, 1),
                                   (joint.body_j, joint.local_anchor_j, -1)):
            if body == "G":
                continue
            offset = 0 if body == "W" else offsets[body]
            matrix[2*j, offset] += sign
            matrix[2*j+1, offset+1] += sign
            if body != "W":
                angle = values[offset+2]
                x, y = anchor
                matrix[2*j, offset+2] += sign * (-sin(angle)*x - cos(angle)*y)
                matrix[2*j+1, offset+2] += sign * (cos(angle)*x - sin(angle)*y)
    return matrix
