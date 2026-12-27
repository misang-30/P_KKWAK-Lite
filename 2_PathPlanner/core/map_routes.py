"""Load the held-out board maps and their existing PPO waypoints."""
import json
import math
from pathlib import Path

import numpy as np

from .led_rl.policy_unlocked import PolicyV6, plan_route

CELL_M = 0.14
STARTS = {"exam": (4, 2), "expert": (0, 1)}


def load_grid(name, *, root):
    payload = json.loads((root / "cvgame" / "output" / f"{name}.json").read_text(encoding="utf-8"))
    return np.asarray(payload["matrix"], dtype=int)


def policy_route(name, *, root):
    grid = load_grid(name, root=root)
    actor = PolicyV6.load(root / "models" / "ppo_policy_v6_universal_unlocked.npz")
    result = plan_route(actor, grid, STARTS[name], direction=0, max_steps=40, deterministic=True)
    if not result.success:
        raise RuntimeError(f"actual PPO route failed for {name}: {result.event}")
    return [tuple(map(int, value)) for value in result.path]


def cell_center(cell):
    row, col = cell
    return np.asarray([(col - 2.0) * CELL_M, (2.0 - row) * CELL_M], dtype=float)


def position_cell(position):
    col = int(math.floor((float(position[0]) + 2.5 * CELL_M) / CELL_M))
    row = int(math.floor((2.5 * CELL_M - float(position[1])) / CELL_M))
    return (row, col) if 0 <= row < 5 and 0 <= col < 5 else None


def red_cell_centers(grid):
    return [cell_center(tuple(value)) for value in np.argwhere(grid == 1)]
