"""Standalone adapter for the original unlocked PPO policy (no hardware)."""
from pathlib import Path
import json
import numpy as np
from core.led_rl.policy_unlocked import PolicyV6, plan_route, route_is_safe
from core.led_rl.constants import Cell, Action

ROOT = Path(__file__).resolve().parent

class PathPlanner:
    def __init__(self, config=ROOT / 'config/planner.json'):
        self.config = json.loads(Path(config).read_text(encoding='utf-8'))
        self.policy = PolicyV6.load(ROOT / self.config['model'])

    def plan(self, matrix, start, direction=0):
        grid = np.asarray(matrix)
        if grid.shape != (5, 5) or not np.isin(grid, list(Cell)).all():
            raise ValueError('Expected 5x5 matrix of valid cell codes')
        if len(start) != 2 or any(not isinstance(v, (int, np.integer)) for v in start):
            raise ValueError('Expected integer row, column')
        if direction not in (0, 1, 2, 3):
            raise ValueError('Direction must be 0..3')
        start = tuple(start)
        result = plan_route(self.policy, grid, start, direction=direction,
                            max_steps=self.config['max_steps'], deterministic=self.config['deterministic'])
        remaining = {tuple(p) for p in np.argwhere(grid == Cell.BLUE)} - set(result.path)
        safe = route_is_safe(grid, result.path, start)
        return {'success': bool(result.success), 'mission_complete': bool(result.success and safe and not remaining),
                'safe': bool(safe), 'event': result.event, 'score': float(result.score),
                'path': [list(map(int,p)) for p in result.path], 'actions': [Action(a).name for a in result.actions],
                'remaining_blue': [list(map(int,p)) for p in sorted(remaining)]}
