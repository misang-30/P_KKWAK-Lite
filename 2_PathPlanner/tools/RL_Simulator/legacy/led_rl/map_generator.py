from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import Cell
from .grid_utils import reachable, collect_all_path


@dataclass(frozen=True)
class GeneratedMap:
    grid: np.ndarray
    start: tuple[int, int]
    goal: tuple[int, int]


class MapGenerator:
    def __init__(self, size: int = 5, seed: int | None = None):
        self.size = size
        self.rng = np.random.default_rng(seed)

    def generate(
        self,
        obstacle_range: tuple[int, int] = (1, 6),
        blue_range: tuple[int, int] = (1, 3),
        max_attempts: int = 2_000,
    ) -> GeneratedMap:
        total = self.size * self.size
        for _ in range(max_attempts):
            grid = np.full((self.size, self.size), Cell.WHITE, dtype=np.int8)
            start_idx, goal_idx = self.rng.choice(total, size=2, replace=False)
            start = divmod(int(start_idx), self.size)
            goal = divmod(int(goal_idx), self.size)

            remaining = [i for i in range(total) if i not in {start_idx, goal_idx}]
            self.rng.shuffle(remaining)
            n_obs = int(self.rng.integers(obstacle_range[0], obstacle_range[1] + 1))
            n_blue = int(self.rng.integers(blue_range[0], blue_range[1] + 1))
            n_obs = min(n_obs, len(remaining))
            n_blue = min(n_blue, len(remaining) - n_obs)

            for idx in remaining[:n_obs]:
                grid[divmod(idx, self.size)] = Cell.RED
            for idx in remaining[n_obs : n_obs + n_blue]:
                grid[divmod(idx, self.size)] = Cell.BLUE
            grid[goal] = Cell.GREEN
            grid[start] = Cell.WHITE
            if reachable(grid, start, goal):
                path = collect_all_path(grid,start)
                if path and len(path)-1 <= 40:
                    return GeneratedMap(grid=grid, start=start, goal=goal)
        raise RuntimeError("failed to generate a reachable map")
