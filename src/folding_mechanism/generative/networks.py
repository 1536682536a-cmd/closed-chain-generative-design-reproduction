"""Independent static and motion-conditioned flow and ranking networks."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .graph_records import ACTION_SIZE, CONTEXT_FEATURES, FRAME_FEATURES, MAX_JOINTS, NODE_FEATURES, WITNESS_FEATURES

D_MODEL = 192
HEADS = 6
GRAPH_LAYERS = 4
TEMPORAL_LAYERS = 3
INTEGRATION_STEPS = 16


def active(value, indicator):
    return torch.where(indicator, value, 0.)


class RelationalAttention(nn.Module):
    def __init__(self, width, heads, dropout=0.):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.relation_bias = nn.Embedding(6, heads)
        self.output = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x, valid, relations):
        b, t, n, width = x.shape
        head = width // self.heads
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, n, 3, self.heads, head).permute(3, 0, 1, 4, 2, 5)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(head)
        bias = self.relation_bias(relations).permute(0, 3, 1, 2)
        scores = (scores + bias[:, None]).masked_fill(~valid[:, None, None, None, :],
                                                       torch.finfo(scores.dtype).min)
        attended = (scores.softmax(dim=-1).to(v.dtype) @ v).transpose(-3, -2).reshape(b, t, n, width)
        x = x + self.dropout(self.output(attended))
        return active(x + self.dropout(self.mlp(self.norm2(x))), valid[:, None, :, None])


def pooled(tokens, valid):
    values = active(tokens, valid[..., None])
    return values.sum(dim=-2) / valid.sum(dim=-1, keepdim=True).clamp_min(1).to(values.dtype)


class GraphEncoder(nn.Module):
    def __init__(self, motion, width=D_MODEL, heads=HEADS, dropout=0.):
        super().__init__()
        self.motion = motion
        self.node_input = nn.Linear(NODE_FEATURES, width)
        self.task = nn.Sequential(nn.Linear(CONTEXT_FEATURES, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.spatial = nn.ModuleList(RelationalAttention(width, heads, dropout) for _ in range(GRAPH_LAYERS))
        self.static_norm = nn.LayerNorm(width)
        if motion:
            self.time_input = nn.Linear(FRAME_FEATURES, width)
            layer = nn.TransformerEncoderLayer(width, heads, 2 * width, batch_first=True,
                                               dropout=max(.05, dropout), norm_first=True, activation="gelu")
            self.temporal = nn.TransformerEncoder(layer, TEMPORAL_LAYERS, nn.LayerNorm(width),
                                                 enable_nested_tensor=False)
            self.witness_input = nn.Sequential(nn.Linear(WITNESS_FEATURES + 1, width), nn.SiLU())
            self.fusion = nn.Sequential(nn.Linear(3 * width + 1, width), nn.SiLU(), nn.LayerNorm(width))

    def forward(self, condition):
        node_valid = condition["node_valid"]
        pair_valid = node_valid[:, :, None] & node_valid[:, None, :]
        relations = torch.where(pair_valid, condition["relations"], 0)
        static = condition["static_nodes"]
        scale, shift = self.task(condition["context"]).chunk(2, dim=-1)
        def spatial(raw, valid, edges, scale, shift):
            values = self.node_input(active(raw, valid[..., None]))
            values = active((1 + scale[:, None]) * values + shift[:, None], valid[..., None])
            values = values[:, None]
            for layer in self.spatial:
                values = layer(values, valid, edges)
            return values[:, 0]

        if self.motion:
            has_motion = condition["motion_valid"]
            time_valid = condition["time_valid"] & has_motion[:, None]
            first = torch.ones_like(time_valid[:, :1])
            time_indicator = torch.cat((first, time_valid), dim=1)
            frame_rows, frame_slots = time_indicator.nonzero(as_tuple=True)
            raw = torch.cat((static[:, None], condition["nodes"]), dim=1)[frame_rows, frame_slots]
            encoded = spatial(raw, node_valid[frame_rows], relations[frame_rows], scale[frame_rows], shift[frame_rows])
            values = pooled(encoded, node_valid[frame_rows])
            sequence = values.new_zeros((*time_indicator.shape, values.shape[-1]))
            sequence[frame_rows, frame_slots] = values
            nodes = encoded[frame_slots == 0]
            static_geometry = self.static_norm(sequence[:, 0])
            frames = sequence[:, 1:]
        else:
            nodes = spatial(static, node_valid, relations, scale, shift)
            static_geometry = self.static_norm(pooled(nodes, node_valid))
        if self.motion:
            positions = self.time_input(active(condition["frame_input"], time_valid[..., None]))
            frames = active(frames + positions, time_valid[..., None])
            # Include the static token so missing trajectories never create an all-empty sequence.
            time_tokens = torch.cat((static_geometry[:, None], frames), dim=1)
            sequence = self.temporal(time_tokens, src_key_padding_mask=~time_indicator)
            encoded_motion = active(pooled(sequence[:, 1:], time_valid), has_motion[:, None])
            has_witness = condition["witness_valid"] & has_motion
            evidence = active(condition["witness"], has_witness[:, None])
            witness = self.witness_input(torch.cat((evidence, has_witness[:, None]), dim=-1))
            static_geometry = self.fusion(torch.cat((static_geometry, encoded_motion, witness,
                                                      has_motion[:, None]), dim=-1))
        points = torch.where(condition["joint_valid"][..., None], condition["joint_nodes"], 0)
        batch = torch.arange(len(points), device=points.device)[:, None, None]
        joints = nodes[batch, points].mean(dim=-2)
        joints = active(joints, condition["joint_valid"][..., None])
        return static_geometry, joints


class Generator(nn.Module):
    def __init__(self, motion, width=D_MODEL, *, dropout=0., repair_only=False):
        super().__init__()
        self.repair_only = repair_only
        self.encoder = GraphEncoder(motion, width, dropout=dropout)
        self.time = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.action = nn.Linear(ACTION_SIZE, width)
        self.flow_dropout = nn.Dropout(dropout)
        self.body = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
            for _ in range(4)
        )
        self.joint_head = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, 2))
        self.task_head = nn.Linear(width, 3)

    def velocity(self, encoded, state, time, action_valid):
        condition, joints = encoded
        state = active(state, action_valid)
        angles = time * (torch.arange(1, 5, device=time.device, dtype=time.dtype) * math.pi)
        t = torch.cat((time, angles.sin(), angles.cos()), dim=-1)
        h = condition + self.time(t) + self.action(state)
        for layer in self.body:
            h = h + self.flow_dropout(layer(h))
        xy = state[:, :2 * MAX_JOINTS].reshape(-1, MAX_JOINTS, 2)
        updates = self.joint_head(torch.cat((joints, h[:, None].expand_as(joints), xy), dim=-1))
        velocity = torch.cat((updates.flatten(1), self.task_head(h)), dim=-1)
        return active(velocity, action_valid)

    def forward(self, condition, state, time):
        if self.repair_only and not condition["has_layout"].all():
            raise ValueError("repair requires a physical initial layout")
        return self.velocity(self.encoder(condition), state, time, condition["action_valid"])

    def flow_loss(self, condition, endpoint, prior, time, weights):
        valid = condition["action_valid"]
        a, b = active(prior, valid), active(endpoint, valid)
        path = torch.lerp(a, b, time)
        err = active((self(condition, path, time) - (b - a)).square(), valid)
        per_example = err.sum(-1) / valid.sum(-1)
        return (per_example * weights).sum() / weights.sum().clamp_min(1.)

    @torch.no_grad()
    def sample(self, condition, prior, *, steps=INTEGRATION_STEPS):
        if steps < 1:
            raise ValueError("ODE integration requires at least one step")
        if self.repair_only and not condition["has_layout"].all():
            raise ValueError("repair requires a physical initial layout")
        valid = condition["action_valid"]
        encoded = self.encoder(condition)
        x = active(prior, valid)
        for i in range(steps):
            t = x.new_full((len(x), 1), i / steps)
            dt = 1. / steps
            first = self.velocity(encoded, x, t, valid)
            predictor = active(x + dt * first, valid)
            second = self.velocity(encoded, predictor, t + dt, valid)
            x = active(x + dt * .5 * (first + second), valid)
        return x


class Critic(nn.Module):
    def __init__(self, motion, width=D_MODEL, *, action_scale=None):
        super().__init__()
        self.encoder = GraphEncoder(motion, width)
        self.register_buffer("action_scale", torch.ones(ACTION_SIZE) if action_scale is None
                             else torch.as_tensor(action_scale, dtype=torch.float32).clone())
        self.action_embedding = nn.Sequential(nn.Linear(ACTION_SIZE, width), nn.LayerNorm(width))
        self.candidate_joint = nn.Sequential(nn.Linear(width + 2, width), nn.SiLU(), nn.Linear(width, width))
        self.score = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.SiLU(),
                                   nn.Linear(2 * width, width), nn.SiLU())
        self.qualified = nn.Linear(width, 1)
        self.regression = nn.Linear(width, 4 * 3)
        self.ranking = nn.Linear(width, 1)
        self.register_buffer("temperature", torch.ones(()))

    def predict(self, encoded, action, action_valid, joint_valid):
        geometry, joints = encoded
        action = active(action / self.action_scale, action_valid)
        embedding = self.action_embedding(action)
        points = action[:, :2 * MAX_JOINTS].reshape(-1, MAX_JOINTS, 2)
        features = self.candidate_joint(torch.cat((joints + embedding[:, None], points), dim=-1))
        z = self.score(torch.cat((geometry, pooled(features, joint_valid), embedding), dim=-1))
        residual = self.regression(z).reshape(-1, 4, 3)
        center, lower, upper = residual.unbind(dim=-1)
        quantiles = torch.stack((center - F.softplus(lower), center, center + F.softplus(upper)), dim=-1)
        # Safe angle is scaled by 180 degrees and lug size by the cavity height.
        quantiles = torch.stack((quantiles[:, 0].sigmoid(), quantiles[:, 1], quantiles[:, 2],
                                 F.softplus(quantiles[:, 3])), dim=1)
        return {"logit": self.qualified(z).squeeze(-1), "quantiles": quantiles,
                "rank": self.ranking(z).squeeze(-1)}

    def forward(self, condition, action):
        return self.predict(self.encoder(condition), action, condition["action_valid"], condition["joint_valid"])

    def probability(self, prediction):
        return (prediction["logit"] / self.temperature).sigmoid()


def critic_losses(prediction, target, pairs):
    logits = prediction["logit"]
    obs = target["qualified_known"]
    classification = active(F.binary_cross_entropy_with_logits(logits, target["qualified"], reduction="none"),
                            obs).sum() / obs.sum().clamp_min(1)
    estimate = prediction["quantiles"].float()
    level = estimate.new_tensor([.1, .5, .9])
    distance = level * (target["lower"][..., None] - estimate).relu()
    distance = distance + (1 - level) * (estimate - target["upper"][..., None]).relu()
    known = target["regression_known"]
    field_loss = active(distance.mean(dim=-1), known).sum(dim=0) / known.sum(dim=0).clamp_min(1)
    regression = field_loss.sum() / known.any(dim=0).sum().clamp_min(1)
    better, worse = pairs
    rankings = prediction["rank"][better] - prediction["rank"][worse]
    ranking = F.softplus(-rankings.float()).sum() / max(1, len(better))
    return {"qualification": classification, "quantiles": regression, "ordering": ranking}
