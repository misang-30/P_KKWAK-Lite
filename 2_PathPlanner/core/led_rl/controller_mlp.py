from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .numpy_nn import Adam, MLP, save_npz


def wrap_angle(angle: np.ndarray | float):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def controller_features(
    current_xy: tuple[float, float],
    heading_rad: float,
    target_xy: tuple[float, float],
) -> np.ndarray:
    dx = float(target_xy[0] - current_xy[0])
    dy = float(target_xy[1] - current_xy[1])
    distance = min(np.hypot(dx, dy), 2.0) / 2.0
    desired = np.arctan2(dy, dx)
    error = float(wrap_angle(desired - heading_rad))
    return np.asarray([distance, np.sin(error), np.cos(error), 1.0], dtype=np.float32)


def teacher_control(features: np.ndarray) -> np.ndarray:
    distance = features[:, 0]
    sin_error = features[:, 1]
    cos_error = features[:, 2]
    error = np.arctan2(sin_error, cos_error)
    linear = np.clip(1.4 * distance * np.maximum(cos_error, 0.0), 0.0, 1.0)
    angular = np.clip(1.6 * error / np.pi, -1.0, 1.0)
    return np.column_stack([linear, angular]).astype(np.float32)


@dataclass
class ControllerTrainingResult:
    final_mse: float
    epochs: int
    samples: int


class MotionControllerMLP:
    """Waypoint follower: [distance, heading error] -> [linear, angular] command."""

    def __init__(self, seed: int = 0, learning_rate: float = 1e-3):
        self.network = MLP([4, 32, 32, 2], seed=seed)
        self.optimizer = Adam(self.network.parameters, learning_rate=learning_rate)
        self.rng = np.random.default_rng(seed)

    def predict(
        self,
        current_xy: tuple[float, float],
        heading_rad: float,
        target_xy: tuple[float, float],
    ) -> tuple[float, float]:
        features = controller_features(current_xy, heading_rad, target_xy)[None, :]
        output = self.network.forward(features)[0]
        return float(np.clip(output[0], 0.0, 1.0)), float(np.clip(output[1], -1.0, 1.0))

    def train_synthetic(
        self,
        samples: int = 20_000,
        epochs: int = 120,
        batch_size: int = 256,
    ) -> ControllerTrainingResult:
        distance = self.rng.uniform(0.0, 1.0, size=samples)
        error = self.rng.uniform(-np.pi, np.pi, size=samples)
        features = np.column_stack(
            [distance, np.sin(error), np.cos(error), np.ones(samples)]
        ).astype(np.float32)
        targets = teacher_control(features)
        final_mse = float("nan")
        for _ in range(epochs):
            order = self.rng.permutation(samples)
            for start in range(0, samples, batch_size):
                idx = order[start : start + batch_size]
                pred, cache = self.network.forward(features[idx], cache=True)
                error_batch = pred - targets[idx]
                grad = 2.0 * error_batch / len(idx)
                grads = self.network.backward(grad, cache)
                self.optimizer.step(grads, max_grad_norm=2.0)
            pred = self.network.forward(features)
            final_mse = float(np.mean((pred - targets) ** 2))
        return ControllerTrainingResult(final_mse, epochs, samples)

    def save(self, path: str | Path) -> None:
        save_npz(path, self.network.state_dict("controller"))

    @classmethod
    def load(cls, path: str | Path) -> "MotionControllerMLP":
        data = np.load(path)
        model = cls()
        model.network.load_state_dict(data, "controller")
        model.optimizer = Adam(model.network.parameters, learning_rate=1e-3)
        return model
