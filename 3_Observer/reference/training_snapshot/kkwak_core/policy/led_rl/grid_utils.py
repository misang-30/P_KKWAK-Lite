from __future__ import annotations

from collections import deque
import heapq
from typing import Iterable

import numpy as np

from .constants import ACTION_DELTAS, Action, Cell


def in_bounds(pos: tuple[int, int], size: int = 5) -> bool:
    return 0 <= pos[0] < size and 0 <= pos[1] < size


def traversable(grid: np.ndarray, pos: tuple[int, int]) -> bool:
    return in_bounds(pos, grid.shape[0]) and int(grid[pos]) not in {
        Cell.RED,
        Cell.UNKNOWN,
    }


def reachable(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> bool:
    if not traversable(grid, start) or not traversable(grid, goal):
        return False
    q = deque([start])
    seen = {start}
    while q:
        cur = q.popleft()
        if cur == goal:
            return True
        for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            dr, dc = ACTION_DELTAS[action]
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt not in seen and traversable(grid, nxt):
                seen.add(nxt)
                q.append(nxt)
    return False


def astar_path(
    grid: np.ndarray,
    start: tuple[int, int],
    goals: Iterable[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Evaluation-only A* path. It is never used to override the RL policy."""
    if goals is None:
        goals = list(map(tuple, np.argwhere(grid == Cell.GREEN)))
    goal_set = set(goals)
    if not goal_set:
        return []

    def h(p: tuple[int, int]) -> int:
        return min(abs(p[0] - g[0]) + abs(p[1] - g[1]) for g in goal_set)

    frontier: list[tuple[int, int, tuple[int, int]]] = [(h(start), 0, start)]
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    best_cost = {start: 0}
    while frontier:
        _, cost, cur = heapq.heappop(frontier)
        if cur in goal_set:
            path = []
            node: tuple[int, int] | None = cur
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        if cost != best_cost[cur]:
            continue
        for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            dr, dc = ACTION_DELTAS[action]
            nxt = (cur[0] + dr, cur[1] + dc)
            if not traversable(grid, nxt):
                continue
            new_cost = cost + 1
            if new_cost < best_cost.get(nxt, 10**9):
                best_cost[nxt] = new_cost
                parent[nxt] = cur
                heapq.heappush(frontier, (new_cost + h(nxt), new_cost, nxt))
    return []


def action_for_step(a: tuple[int, int], b: tuple[int, int]) -> Action:
    delta = (b[0] - a[0], b[1] - a[1])
    for action, candidate in ACTION_DELTAS.items():
        if delta == candidate:
            return action
    raise ValueError(f"positions are not adjacent: {a} -> {b}")
