from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class MLP:
    """Small tanh MLP with a linear output and explicit NumPy backpropagation."""

    def __init__(self, sizes: list[int], seed: int = 0):
        self.sizes = list(sizes)
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(
                rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)
            )
            self.biases.append(np.zeros(fan_out, dtype=np.float32))

    @property
    def parameters(self) -> list[np.ndarray]:
        params: list[np.ndarray] = []
        for w, b in zip(self.weights, self.biases):
            params.extend([w, b])
        return params

    def forward(self, x: np.ndarray, cache: bool = False):
        a = np.asarray(x, dtype=np.float32)
        activations = [a]
        preacts = []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            preacts.append(z)
            a = z if i == len(self.weights) - 1 else np.tanh(z)
            activations.append(a)
        return (a, (activations, preacts)) if cache else a

    def backward(self, grad_output: np.ndarray, cache_data):
        activations, preacts = cache_data
        grad = np.asarray(grad_output, dtype=np.float32)
        grad_w = [np.empty_like(w) for w in self.weights]
        grad_b = [np.empty_like(b) for b in self.biases]
        for i in reversed(range(len(self.weights))):
            if i < len(self.weights) - 1:
                grad = grad * (1.0 - np.tanh(preacts[i]) ** 2)
            grad_w[i] = activations[i].T @ grad
            grad_b[i] = grad.sum(axis=0)
            grad = grad @ self.weights[i].T
        grads: list[np.ndarray] = []
        for gw, gb in zip(grad_w, grad_b):
            grads.extend([gw, gb])
        return grads

    def state_dict(self, prefix: str) -> dict[str, np.ndarray]:
        data = {f"{prefix}_sizes": np.asarray(self.sizes, dtype=np.int32)}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            data[f"{prefix}_w{i}"] = w
            data[f"{prefix}_b{i}"] = b
        return data

    def load_state_dict(self, data, prefix: str) -> None:
        self.weights = []
        self.biases = []
        self.sizes = list(map(int, data[f"{prefix}_sizes"]))
        for i in range(len(self.sizes) - 1):
            self.weights.append(np.asarray(data[f"{prefix}_w{i}"], dtype=np.float32))
            self.biases.append(np.asarray(data[f"{prefix}_b{i}"], dtype=np.float32))


@dataclass
class Adam:
    parameters: list[np.ndarray]
    learning_rate: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8

    def __post_init__(self):
        self.m = [np.zeros_like(p) for p in self.parameters]
        self.v = [np.zeros_like(p) for p in self.parameters]
        self.t = 0

    def step(self, grads: list[np.ndarray], max_grad_norm: float = 0.5) -> None:
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
        scale = min(1.0, max_grad_norm / (norm + 1e-8))
        self.t += 1
        for i, (param, grad) in enumerate(zip(self.parameters, grads)):
            g = grad * scale
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1.0 - self.beta1**self.t)
            v_hat = self.v[i] / (1.0 - self.beta2**self.t)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def state_dict(self, prefix: str) -> dict[str, np.ndarray]:
        data = {
            f"{prefix}_learning_rate": np.asarray([self.learning_rate], dtype=np.float64),
            f"{prefix}_beta1": np.asarray([self.beta1], dtype=np.float64),
            f"{prefix}_beta2": np.asarray([self.beta2], dtype=np.float64),
            f"{prefix}_epsilon": np.asarray([self.epsilon], dtype=np.float64),
            f"{prefix}_t": np.asarray([self.t], dtype=np.int64),
            f"{prefix}_count": np.asarray([len(self.parameters)], dtype=np.int32),
        }
        for i, (m, v) in enumerate(zip(self.m, self.v)):
            data[f"{prefix}_m{i}"] = m
            data[f"{prefix}_v{i}"] = v
        return data

    def load_state_dict(self, data, prefix: str) -> bool:
        """Restore optimizer momentum. Returns False for legacy weight-only files."""
        if f"{prefix}_t" not in data:
            return False
        count = int(data[f"{prefix}_count"][0])
        if count != len(self.parameters):
            raise ValueError(
                f"optimizer parameter mismatch: file={count}, model={len(self.parameters)}"
            )
        self.learning_rate = float(data[f"{prefix}_learning_rate"][0])
        self.beta1 = float(data[f"{prefix}_beta1"][0])
        self.beta2 = float(data[f"{prefix}_beta2"][0])
        self.epsilon = float(data[f"{prefix}_epsilon"][0])
        self.t = int(data[f"{prefix}_t"][0])
        self.m = [np.asarray(data[f"{prefix}_m{i}"], dtype=np.float32).copy() for i in range(count)]
        self.v = [np.asarray(data[f"{prefix}_v{i}"], dtype=np.float32).copy() for i in range(count)]
        return True


def save_npz(path: str | Path, data: dict[str, np.ndarray]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
