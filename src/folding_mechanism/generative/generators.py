"""Graph-conditioned generator families with one shared guide interface."""
import math

import torch
from torch import nn

from folding_mechanism.evaluation import benchmark as bench
from .evidence_data import features
from .guide_flow import GuidedFlow
from .guided_closure import GUIDE_SIZE
from .networks import D_MODEL, active

FAMILIES = ("ddim", "cvae", "reg")
NFE = {"ddim": 32, "cvae": 1, "reg": 1, "cfm": 32}


def squared_error(predicted, target, valid):
    return (active((predicted - target).square(), valid).sum(-1) / valid.sum(-1)).mean()


def cosine_alpha(t):
    return (torch.cos((t + .008) / 1.008 * math.pi / 2).square()
            / math.cos(.008 / 1.008 * math.pi / 2)**2).clamp(min=1.e-4, max=1.)


class ConditionalGuide(GuidedFlow):
    def __init__(self, family, *, variant="full", latent=16, beta=.003, sigma=.45, width=D_MODEL):
        super().__init__(True, width=width)
        if family not in FAMILIES + ("cfm",):
            raise ValueError(family)
        self.family, self.variant = family, variant
        self.latent, self.beta, self.sigma = latent, beta, sigma
        if family == "cvae":
            self.posterior = nn.Sequential(nn.Linear(width + GUIDE_SIZE, width), nn.SiLU(),
                                           nn.Linear(width, 2 * latent))
            self.latent_state = nn.Linear(latent, GUIDE_SIZE)

    def encode(self, condition):
        return self.encoder(features(condition, self.variant))

    def objective(self, condition, endpoint, prior, t, *, anneal=1.):
        valid = condition["guide_valid"]
        y, z = active(endpoint, valid), active(prior, valid)
        h = self.encode(condition)
        zero = torch.zeros_like(t)
        if self.family == "cfm":
            estimate = self.velocity(h, torch.lerp(z, y, t), t, valid)
            return squared_error(estimate, y - z, valid)
        if self.family == "ddim":
            a = cosine_alpha(t)
            noisy = a.sqrt() * y + (1 - a).sqrt() * z
            estimate = self.velocity(h, noisy, t, valid)
            return squared_error(estimate, z, valid)
        if self.family == "reg":
            estimate = self.velocity(h, torch.zeros_like(y), zero, valid)
            return squared_error(estimate, y, valid)
        mu, logvar = self.posterior(torch.cat((h[0], y), dim=-1)).chunk(2, dim=-1)
        logvar = logvar.clamp(-10., 8.)
        latent = mu + (logvar * .5).exp() * prior[:, :self.latent]
        estimate = self.velocity(h, self.latent_state(latent), zero, valid)
        kl = (mu.square() + logvar.exp() - 1. - logvar).mean() * .5
        return squared_error(estimate, y, valid) + self.beta * anneal * kl

    @torch.no_grad()
    def sample(self, condition, prior, steps=None):
        valid = condition["guide_valid"]
        encoded = self.encode(condition)
        if len(valid) == 1:
            encoded = tuple(x.expand(len(prior), *x.shape[1:]) for x in encoded)
        zero = prior.new_zeros((len(prior), 1))
        state = active(prior, valid)
        if self.family == "reg":
            value = self.velocity(encoded, torch.zeros_like(state), zero, valid)
            return active(value + self.sigma * state / .45, valid)
        if self.family == "cvae":
            return self.velocity(encoded, self.latent_state(prior[:, :self.latent] / .45), zero, valid)
        if steps is None:
            steps = 16 if self.family == "cfm" else 32
        if self.family == "cfm":
            for i in range(steps):
                t = zero + i / steps
                one = self.velocity(encoded, state, t, valid)
                two = self.velocity(encoded, state + one / steps, t + 1. / steps, valid)
                state = active(state + .5 * (one + two) / steps, valid)
            return state
        state = state / .45
        for i in range(steps, 0, -1):
            t = zero + i / steps
            a, previous = cosine_alpha(t), cosine_alpha(t - 1. / steps)
            eps = self.velocity(encoded, state, t, valid)
            y = ((state - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-8., 8.)
            state = active(previous.sqrt() * y + (1 - previous).sqrt() * eps, valid)
        return state
