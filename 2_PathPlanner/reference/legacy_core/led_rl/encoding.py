from __future__ import annotations

import numpy as np

from .constants import Cell


OBSERVATION_SIZE = 136
HISTORY_CAP = 4


def encode_observation(
    grid: np.ndarray,
    robot_pos: tuple[int, int],
    direction: int,
    remaining_ratio: float,
    phase_visits: np.ndarray | None = None,
    previous_action: int = -1,
    stagnant_ratio: float = 0.0,
) -> np.ndarray:
    """105 legacy features + 25 phase visits + last action (5) + stagnation."""
    size = grid.shape[0]
    if grid.shape != (5, 5):
        raise ValueError(f"expected a 5x5 grid, got {grid.shape}")
    channels = []
    robot = np.zeros((size, size), dtype=np.float32)
    robot[robot_pos] = 1.0
    channels.append(robot.reshape(-1))
    channels.append((grid == Cell.GREEN).astype(np.float32).reshape(-1))
    channels.append((grid == Cell.RED).astype(np.float32).reshape(-1))
    channels.append((grid == Cell.BLUE).astype(np.float32).reshape(-1))
    direction_one_hot = np.zeros(4, dtype=np.float32)
    direction_one_hot[int(direction) % 4] = 1.0
    visits = (
        np.zeros((5, 5), dtype=np.float32)
        if phase_visits is None
        else np.asarray(phase_visits, dtype=np.float32)
    )
    last_action = np.zeros(5, dtype=np.float32)
    if previous_action >= 0:
        last_action[int(previous_action)] = 1.0
    obs = np.concatenate(
        [
            *channels,
            direction_one_hot,
            np.array([remaining_ratio], dtype=np.float32),
            np.clip(visits.reshape(25), 0, HISTORY_CAP) / HISTORY_CAP,
            last_action,
            np.array([np.clip(stagnant_ratio, 0, 1)], dtype=np.float32),
        ]
    )
    if obs.shape != (OBSERVATION_SIZE,):
        raise AssertionError(obs.shape)
    return obs


def angle_to_direction(angle_degrees: float) -> int:
    """Map image angle to UP, RIGHT, DOWN, LEFT indices (0,3,1,2 actions differ)."""
    normalized = angle_degrees % 360.0
    return int(np.floor((normalized + 45.0) / 90.0)) % 4
