from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .constants import Cell


def save_route_plot(
    grid: np.ndarray,
    path: list[tuple[int, int]],
    output_path: str | Path,
    title: str = "5x5 LED Map - PPO Route",
) -> None:
    display = np.zeros_like(grid, dtype=int)
    mapping = {
        Cell.OFF: 0,
        Cell.WHITE: 1,
        Cell.RED: 2,
        Cell.GREEN: 3,
        Cell.BLUE: 4,
        Cell.UNKNOWN: 5,
    }
    for cell, idx in mapping.items():
        display[grid == cell] = idx
    cmap = ListedColormap(["#34495e", "#ecf0f1", "#e74c3c", "#2ecc71", "#3498db", "#7f8c8d"])
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.imshow(display, cmap=cmap, vmin=0, vmax=5)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="#2c3e50", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    if path:
        xs = [p[1] for p in path]
        ys = [p[0] for p in path]
        ax.plot(xs, ys, color="#8e44ad", linewidth=3, marker="o", markersize=6)
        ax.scatter(xs[0], ys[0], s=180, c="#f1c40f", marker="*", edgecolors="black", zorder=5)
    ax.set_title(title)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_training_plot(history: list[dict], output_path: str | Path) -> None:
    steps = [row["total_steps"] for row in history]
    returns = [row["mean_episode_return"] for row in history]
    success = [row["rollout_success_rate"] for row in history]
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(steps, returns, color="#8e44ad")
    axes[0].set_ylabel("Mean rollout return")
    axes[0].grid(alpha=0.25)
    axes[1].plot(steps, success, color="#27ae60")
    axes[1].set_ylabel("Rollout success rate")
    axes[1].set_xlabel("Environment steps")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)
    fig.suptitle("NumPy PPO training")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
