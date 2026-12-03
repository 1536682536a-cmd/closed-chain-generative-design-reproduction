"""Conditional flow matching for endpoint poses, cuts and interior anchors."""

import math

import torch
from torch import nn

from .graph_records import MAX_JOINTS
from .guided_closure import ANCHORS, GUIDE_SIZE
from .networks import D_MODEL, GraphEncoder, active


class GuidedFlow(nn.Module):
    guided = True

    def __init__(self, motion, width=D_MODEL):
        super().__init__()
        self.encoder = GraphEncoder(motion, width, dropout=.10)
        self.time = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.state = nn.Linear(GUIDE_SIZE, width)
        self.layers = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                                 nn.SiLU(), nn.Linear(2 * width, width)) for _ in range(4))
        self.guide = nn.Linear(width, ANCHORS)
        self.anchor = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, 2))

    def velocity(self, encoding, state, time, valid):
        context, joints = encoding
        state = active(state, valid)
        angles = time * (torch.arange(1, 5, device=time.device, dtype=time.dtype) * math.pi)
        hidden = context + self.state(state) + self.time(torch.cat((time, angles.sin(), angles.cos()), dim=-1))
        for layer in self.layers:
            hidden = hidden + layer(hidden)
        points = state[:, ANCHORS:].reshape(-1, MAX_JOINTS, 2)
        anchors = self.anchor(torch.cat((joints, hidden[:, None].expand_as(joints), points), dim=-1))
        return active(torch.cat((self.guide(hidden), anchors.flatten(1)), dim=-1), valid)

    def flow_loss(self, condition, endpoint, prior, time):
        valid = condition["guide_valid"]
        prior, endpoint = active(prior, valid), active(endpoint, valid)
        prediction = self.velocity(self.encoder(condition), torch.lerp(prior, endpoint, time), time, valid)
        error = active((prediction - endpoint + prior).square(), valid)
        return (error.sum(-1) / valid.sum(-1)).mean()

    @torch.no_grad()
    def sample(self, condition, prior, steps=16):
        valid = condition["guide_valid"]
        encoding = self.encoder(condition)
        if len(valid) == 1:
            encoding = tuple(x.expand(len(prior), *x.shape[1:]) for x in encoding)
        state = active(prior, valid)
        for i in range(steps):
            now = state.new_full((len(state), 1), i / steps)
            delta = 1. / steps
            before = self.velocity(encoding, state, now, valid)
            after = self.velocity(encoding, state + delta * before, now + delta, valid)
            state = active(state + .5 * delta * (before + after), valid)
        return state
