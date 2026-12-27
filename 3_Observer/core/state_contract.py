"""Shared state and geometry contract extracted from original latent_control.py."""
from __future__ import annotations

import math

import numpy as np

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


