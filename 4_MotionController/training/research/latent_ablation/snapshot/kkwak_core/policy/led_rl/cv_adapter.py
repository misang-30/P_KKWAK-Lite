from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import Cell
from .encoding import angle_to_direction, encode_observation


@dataclass(frozen=True)
class VisionState:
    grid: np.ndarray
    row: int
    col: int
    angle_degrees: float
    remaining_ratio: float = 1.0
    valid: bool = True

    def validate(self) -> None:
        if self.grid.shape != (5, 5):
            raise ValueError(f"vision grid must be 5x5, got {self.grid.shape}")
        allowed = {int(c) for c in Cell}
        invalid_values = set(map(int, np.unique(self.grid))) - allowed
        if invalid_values:
            raise ValueError(f"invalid LED codes: {sorted(invalid_values)}")
        if not (0 <= self.row < 5 and 0 <= self.col < 5):
            raise ValueError("robot position is outside the 5x5 grid")
        if not self.valid:
            raise ValueError("vision observation is marked invalid")
        if np.any(self.grid == Cell.UNKNOWN):
            raise ValueError("unknown cells remain; stop and request re-observation")
        if not np.any(self.grid == Cell.GREEN):
            raise ValueError("no green goal was detected")
        if int(self.grid[self.row, self.col]) == Cell.RED:
            raise ValueError("robot position overlaps a red obstacle")

    def observation(self) -> np.ndarray:
        self.validate()
        direction = angle_to_direction(self.angle_degrees)
        return encode_observation(
            self.grid,
            (self.row, self.col),
            direction,
            float(np.clip(self.remaining_ratio, 0.0, 1.0)),
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VisionState":
        robot = payload.get("robot", {})
        return cls(
            grid=np.asarray(payload["grid"], dtype=np.int8),
            row=int(robot["row"]),
            col=int(robot["col"]),
            angle_degrees=float(robot.get("angle_deg", 0.0)),
            remaining_ratio=float(payload.get("remaining_ratio", 1.0)),
            valid=bool(payload.get("valid", True)),
        )
