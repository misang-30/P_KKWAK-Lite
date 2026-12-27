from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import Action
from .env import LEDGridEnv
from .numpy_ppo import NumpyPPO


@dataclass(frozen=True)
class PlanResult:
    success: bool
    score: float
    path: list[tuple[int, int]]
    actions: list[int]
    event: str


def plan_route(
    policy: NumpyPPO,
    grid: np.ndarray,
    robot_pos: tuple[int, int],
    direction: int = 0,
    max_steps: int = 40,
    deterministic: bool = True,
) -> PlanResult:
    env = LEDGridEnv(max_steps=max_steps)
    obs, _ = env.reset(
        options={"grid": np.asarray(grid), "robot_pos": robot_pos, "direction": direction}
    )
    actions: list[int] = []
    info = {"event": "reset"}
    for _ in range(max_steps):
        if deterministic:
            probabilities = policy.probabilities(obs)[0]
            probabilities[~env.action_mask()] = -1.0
            action = int(np.argmax(probabilities))
        else:
            probabilities = policy.probabilities(obs)[0]
            probabilities[~env.action_mask()] = 0.0
            probabilities /= probabilities.sum()
            action = int(policy.rng.choice(5, p=probabilities))
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return PlanResult(
        success=info["event"] == "goal",
        score=env.score,
        path=list(env.path),
        actions=actions,
        event=str(info["event"]),
    )


def action_names(actions: list[int]) -> list[str]:
    names = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]
    return [names[Action(a)] for a in actions]
