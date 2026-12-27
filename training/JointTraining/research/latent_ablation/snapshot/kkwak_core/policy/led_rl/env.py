from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import ACTION_DELTAS, Action, Cell
from .encoding import HISTORY_CAP, OBSERVATION_SIZE, encode_observation
from .map_generator import MapGenerator
from .rules import potential

try:
    import gymnasium as gym
    from gymnasium import spaces

    _BaseEnv = gym.Env
except ImportError:  # A zero-extra-dependency fallback used by the bundled NumPy PPO.
    gym = None
    spaces = None
    _BaseEnv = object


@dataclass(frozen=True)
class RewardConfig:
    goal: float = 200.0
    blue_first: float = 30.0
    all_blue: float = 50.0
    locked_goal: float = -20.0
    shaping_weight: float = 0.5
    shaping_gamma: float = 0.99
    red: float = -100.0
    out_of_bounds: float = -20.0
    revisit: float = -2.0
    normal_move: float = -1.0
    loop_penalty: float = -2.0
    timeout: float = -100.0


class LEDGridEnv(_BaseEnv):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        seed: int | None = None,
        max_steps: int = 40,
        reward_config: RewardConfig | None = None,
        obstacle_range: tuple[int, int] = (1, 6),
        blue_range: tuple[int, int] = (1, 3),
        terminate_on_red: bool = True,
    ):
        super().__init__()
        self.size = 5
        self.max_steps = max_steps
        self.rewards = reward_config or RewardConfig()
        self.generator = MapGenerator(size=self.size, seed=seed)
        self.obstacle_range = obstacle_range
        self.blue_range = blue_range
        self.terminate_on_red = terminate_on_red
        if spaces is not None:
            self.action_space = spaces.Discrete(5)
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
            )
        self.grid = np.zeros((5, 5), dtype=np.int8)
        self.robot_pos = (0, 0)
        self.direction = 0
        self.steps = 0
        self.score = 0.0
        self.visited: set[tuple[int, int]] = set()
        self.path: list[tuple[int, int]] = []
        self.last_event = "reset"
        self.phase_visits = np.zeros((5, 5), dtype=np.int64)
        self.previous_action = -1
        self.stagnant_steps = 0
        self.loop_steps = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if gym is not None:
            super().reset(seed=seed)
        if seed is not None:
            self.generator = MapGenerator(size=self.size, seed=seed)
        options = options or {}
        if "grid" in options:
            self.grid = np.asarray(options["grid"], dtype=np.int8).copy()
            self.robot_pos = tuple(options["robot_pos"])
        else:
            generated = self.generator.generate(self.obstacle_range, self.blue_range)
            self.grid = generated.grid.copy()
            self.robot_pos = generated.start
        self.direction = int(options.get("direction", 0)) % 4
        self.steps = 0
        self.score = 0.0
        self.visited = {self.robot_pos}
        self.path = [self.robot_pos]
        self.last_event = "reset"
        self.phase_visits = np.zeros((5, 5), dtype=np.int64)
        self.phase_visits[self.robot_pos] = 1
        self.previous_action = -1
        self.stagnant_steps = 0
        self.loop_steps = 0
        return self._observation(), self._info()

    def _observation(self) -> np.ndarray:
        remaining = max(0.0, 1.0 - self.steps / self.max_steps)
        return encode_observation(
            self.grid,
            self.robot_pos,
            self.direction,
            remaining,
            self.phase_visits,
            self.previous_action,
            self.stagnant_steps / self.max_steps,
        )

    def _info(self) -> dict[str, Any]:
        return {
            "position": self.robot_pos,
            "direction": self.direction,
            "score": self.score,
            "steps": self.steps,
            "event": self.last_event,
            "path": list(self.path),
            "remaining_blue": int(np.count_nonzero(self.grid == Cell.BLUE)),
            "goal_unlocked": not np.any(self.grid == Cell.BLUE),
            "action_mask": self.action_mask().tolist(),
            "loop_steps": self.loop_steps,
            "stagnant_steps": self.stagnant_steps,
        }

    def action_mask(self) -> np.ndarray:
        """Allow safe moves; lock green until every blue cell is collected."""
        mask = np.ones(5, dtype=bool)
        has_blue = np.any(self.grid == Cell.BLUE)
        for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            dr, dc = ACTION_DELTAS[action]
            candidate = (self.robot_pos[0] + dr, self.robot_pos[1] + dc)
            if not (0 <= candidate[0] < self.size and 0 <= candidate[1] < self.size):
                mask[action] = False
            elif int(self.grid[candidate]) in {Cell.RED, Cell.UNKNOWN}:
                mask[action] = False
            elif int(self.grid[candidate]) == Cell.GREEN and has_blue:
                mask[action] = False
        mask[Action.WAIT] = not mask[:4].any()
        return mask

    def step(self, action: int):
        before_potential = potential(self.grid, self.robot_pos)
        blue_before = int(np.count_nonzero(self.grid == Cell.BLUE))
        action_enum = Action(int(action))
        self.steps += 1
        terminated = False
        truncated = False

        if action_enum != Action.WAIT:
            self.direction = {
                Action.UP: 0,
                Action.RIGHT: 1,
                Action.DOWN: 2,
                Action.LEFT: 3,
            }[action_enum]
        dr, dc = ACTION_DELTAS[action_enum]
        candidate = (self.robot_pos[0] + dr, self.robot_pos[1] + dc)
        destination_visits = (
            int(self.phase_visits[candidate])
            if 0 <= candidate[0] < 5 and 0 <= candidate[1] < 5
            else 0
        )

        if not (0 <= candidate[0] < self.size and 0 <= candidate[1] < self.size):
            reward = self.rewards.out_of_bounds
            self.last_event = "out_of_bounds"
        elif int(self.grid[candidate]) in {Cell.RED, Cell.UNKNOWN}:
            reward = self.rewards.red
            self.last_event = "red_collision"
            terminated = self.terminate_on_red
        elif int(self.grid[candidate]) == Cell.GREEN and blue_before:
            reward = self.rewards.locked_goal
            self.last_event = "goal_locked"
        elif int(self.grid[candidate]) == Cell.GREEN:
            self.robot_pos = candidate
            self.path.append(candidate)
            reward = self.rewards.goal
            self.last_event = "goal"
            terminated = True
        elif int(self.grid[candidate]) == Cell.BLUE:
            self.robot_pos = candidate
            self.path.append(candidate)
            self.visited.add(candidate)
            self.grid[candidate] = Cell.WHITE  # A blue reward is collectible only once.
            reward = self.rewards.blue_first + (
                self.rewards.all_blue if blue_before == 1 else 0.0
            )
            self.last_event = "blue_collected"
        elif destination_visits:
            self.robot_pos = candidate
            self.path.append(candidate)
            reward = self.rewards.revisit
            self.last_event = "revisit"
        else:
            self.robot_pos = candidate
            self.path.append(candidate)
            self.visited.add(candidate)
            reward = self.rewards.normal_move
            self.last_event = "move"

        loop = self.last_event in {"move", "revisit"} and destination_visits >= 2
        if loop:
            reward += self.rewards.loop_penalty * min(destination_visits - 1, 3)
            self.loop_steps += 1
        self.previous_action = int(action_enum)
        self.stagnant_steps = min(self.stagnant_steps + 1, self.max_steps)
        if self.last_event == "blue_collected":
            self.phase_visits.fill(0)
            self.phase_visits[self.robot_pos] = 1
            self.stagnant_steps = 0
        elif self.last_event in {"goal", "move", "revisit"}:
            self.phase_visits[self.robot_pos] = min(
                HISTORY_CAP, int(self.phase_visits[self.robot_pos]) + 1
            )

        if not terminated and self.steps >= self.max_steps:
            truncated = True
            reward = self.rewards.timeout
            self.last_event = "timeout"
        after_potential = (
            0.0 if terminated or truncated else potential(self.grid, self.robot_pos)
        )
        reward += self.rewards.shaping_weight * (
            self.rewards.shaping_gamma * after_potential - before_potential
        )
        self.score += float(reward)
        return self._observation(), float(reward), terminated, truncated, self._info()

    def render(self) -> str:
        symbols = {
            Cell.UNKNOWN: "?",
            Cell.OFF: ".",
            Cell.RED: "X",
            Cell.WHITE: "·",
            Cell.GREEN: "G",
            Cell.BLUE: "B",
        }
        lines = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                row.append("R" if (r, c) == self.robot_pos else symbols[Cell(int(self.grid[r, c]))])
            lines.append(" ".join(row))
        return "\n".join(lines)
