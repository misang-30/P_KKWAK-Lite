"""Shared V6 rule identity and staged reward defaults."""

from collections import deque

import numpy as np


RULESET = "collect-all-blue-history-v2"


def potential(grid: np.ndarray, position: tuple[int, int]) -> float:
    """BFS distance to the next target, used only for reward shaping."""
    blue_remaining = bool(np.any(grid == 4))
    targets = grid == (4 if blue_remaining else 3)
    if not targets.any():
        return 0.0

    queue = deque([(tuple(position), 0)])
    seen = {tuple(position)}
    distance = 40
    while queue:
        (row, col), current_distance = queue.popleft()
        if targets[row, col]:
            distance = current_distance
            break
        for next_row, next_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ):
            if not (0 <= next_row < 5 and 0 <= next_col < 5):
                continue
            if (next_row, next_col) in seen:
                continue
            if grid[next_row, next_col] in (1, -1):
                continue
            if blue_remaining and grid[next_row, next_col] == 3:
                continue
            seen.add((next_row, next_col))
            queue.append(((next_row, next_col), current_distance + 1))
    return -float(distance + 2 * np.count_nonzero(grid == 4))
