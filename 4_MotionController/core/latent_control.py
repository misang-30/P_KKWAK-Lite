"""Continuous, goal-attended Kkwak policy and independent MuJoCo actuator path."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

def rotate_world_to_body(vector, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = float(vector[0]), float(vector[1])
    return np.asarray([c*x+s*y, -s*x+c*y])

DT = 0.04
HISTORY = 4
OBS = 38
TOKENS = 8
TOKEN_DIM = 8
LATENT = 24
SERVO_NAMES = ("R1", "R2", "L1", "L2", "R3", "R4", "L3", "L4")
ACTION_SCALE = np.deg2rad([50.0] * 4 + [48.0] * 4)


def wrap(value):
    return (value + np.pi) % (2. * np.pi) - np.pi


def scene_tokens(pose, route, red=()):
    """Encode local route/obstacle observations; vectors are never fed to the decoder."""
    x, y, yaw = pose
    output = np.zeros((TOKENS, TOKEN_DIM), dtype=np.float32)
    if not len(route):
        raise ValueError("requires at least one route point")
    for index, (gx, gy, heading) in enumerate(route[:4]):
        forward, lateral = rotate_world_to_body(np.array([gx - x, gy - y]), yaw)
        output[index] = [forward / .10, lateral / .10, np.sin(heading - yaw),
                         np.cos(heading - yaw), index / 3., 1., 0., 1.]
    ordered = sorted(red, key=lambda point: (point[0] - x)**2 + (point[1] - y)**2)
    for index, (gx, gy) in enumerate(ordered[:4], start=4):
        forward, lateral = rotate_world_to_body(np.array([gx - x, gy - y]), yaw)
        output[index] = [forward / .10, lateral / .10, 0., 0., 0., 0., 1., 1.]
    return output


class LatentPolicy(nn.Module):
    """Fixed-coordinate posterior, distribution self-attention, goal cross-attention."""

    def __init__(self, *, context_fraction=1.):
        super().__init__()
        if not 0. <= context_fraction <= 1.:
            raise ValueError("context_fraction must be between zero and one")
        self.context_fraction = context_fraction
        self.state = nn.Sequential(nn.Linear(OBS, 64), nn.SiLU(), nn.Linear(64, 2 * LATENT))
        self.q = nn.Linear(2 * LATENT, LATENT)
        self.k = nn.Linear(2 * LATENT, LATENT)
        self.v = nn.Linear(2 * LATENT, LATENT)
        self.scene = nn.Sequential(nn.Linear(TOKEN_DIM - 1, 48), nn.SiLU(), nn.Linear(48, LATENT))
        self.scene_query = nn.Linear(2 * LATENT, LATENT)
        self.scene_attention = nn.MultiheadAttention(LATENT, num_heads=4, batch_first=True)
        self.context = nn.Sequential(nn.Linear(3 * LATENT, 64), nn.SiLU(), nn.Linear(64, LATENT))
        self.reconstruct = nn.Linear(LATENT, OBS)
        self.controller = nn.Sequential(nn.Linear(OBS + LATENT, 128), nn.Tanh(),
                                        nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 8))
        self.critic = nn.Sequential(nn.Linear(OBS + LATENT, 128), nn.Tanh(), nn.Linear(128, 1))
        self.log_std = nn.Parameter(torch.full((8,), -2.6))

    def encode(self, history, tokens):
        mu, logvar = self.state(history).chunk(2, dim=-1)
        logvar = logvar.clamp(-8., 3.)
        sigma = torch.exp(.5 * logvar)
        posterior = torch.cat((mu, .5 * logvar), dim=-1)
        # Current query and stored past share the same encoder coordinates.
        distance = ((mu[:, -1:] - mu[:, :-1]).square()
                    + (sigma[:, -1:] - sigma[:, :-1]).square()).mean(-1)
        content = (self.q(posterior[:, -1:]) * self.k(posterior[:, :-1])).sum(-1) / math.sqrt(LATENT)
        weights = (content - distance).softmax(-1)
        memory = (weights.unsqueeze(-1) * self.v(posterior[:, :-1])).sum(1)
        support = torch.exp(-.5 * distance.min(dim=-1).values)
        kv = self.scene(tokens[..., :-1])
        query = self.scene_query(torch.cat((mu[:, -1], memory), dim=-1)).unsqueeze(1)
        goal, scene_weights = self.scene_attention(query, kv, kv,
                                                   key_padding_mask=tokens[..., -1] <= 0.)
        if self.context_fraction < 1.:
            # Preserve the next waypoint signal while training the broader scene
            # to modulate it. Both values come from the learned attention.
            primary, _ = self.scene_attention(query, kv[:, :1], kv[:, :1], need_weights=False)
            goal = primary.lerp(goal, self.context_fraction)
            primary_weight = torch.zeros_like(scene_weights)
            primary_weight[..., 0] = 1.
            scene_weights = primary_weight.lerp(scene_weights, self.context_fraction)
        context = self.context(torch.cat((mu[:, -1], memory * support.unsqueeze(-1),
                                          goal.squeeze(1)), dim=-1))
        return context, mu, logvar, weights, scene_weights.squeeze(1), support

    def decode(self, local_sensor, context):
        return self.controller(torch.cat((local_sensor, context), dim=-1))

    def forward(self, history, tokens, context_override=None):
        context, mu, logvar, memory_weights, scene_weights, support = self.encode(history, tokens)
        if context_override is not None:
            context = context_override
        local = history[:, -1]
        action = self.decode(local, context)
        value = self.critic(torch.cat((local, context), dim=-1)).squeeze(-1)
        return action, value, (mu, logvar, memory_weights, scene_weights, support)

    def reconstruction_loss(self, history, mu, logvar):
        sample = mu + (.5 * logvar).exp() * torch.randn_like(mu)
        mse = (self.reconstruct(sample) - history).square().mean()
        kl = .5 * (mu.square() + logvar.exp() - 1. - logvar).mean()
        return mse + .001 * kl


class JointPolicy(LatentPolicy):
    """A uses the trained projection. D and E use the three attention features directly."""
    def __init__(self, variant, fraction):
        super().__init__(context_fraction=fraction)
        self.variant = variant
        if variant in ("D", "E"):
            self.context = nn.Identity()
            width = 3 * LATENT + (OBS if variant == "D" else 0)
            self.controller[0] = nn.Linear(width, 128)
            self.critic[0] = nn.Linear(width, 128)
        elif variant != "A":
            raise ValueError("Unsupported joint variant")

    def features(self, history, tokens):
        context, *aux = self.encode(history, tokens)
        features = context if self.variant == "E" else torch.cat((history[:, -1], context), dim=-1)
        return features, aux

    def forward(self, history, tokens):
        features, aux = self.features(history, tokens)
        return self.controller(features), self.critic(features).squeeze(-1), aux


def load_policy(path):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if snapshot["schema"] == "kkwak-studio-joint-v1":
        actor = JointPolicy(snapshot["variant"], snapshot["context_fraction"])
        actor.load_state_dict(snapshot["policy"])
        actor.steps = snapshot["steps"]
        return actor.eval()
    if snapshot["schema"] != "kkwak-latent-24-direct-8-v1":
        raise ValueError("incompatible policy checkpoint")
    actor = LatentPolicy(context_fraction=snapshot.get("context_fraction", 1.))
    actor.load_state_dict(snapshot["policy"])
    return actor.eval()
