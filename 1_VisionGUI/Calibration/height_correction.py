#!/usr/bin/env python3
"""Robot-marker height/parallax correction for the fixed CVgame camera.

The board homography maps an elevated ArUco marker along its camera ray onto
the floor.  This module corrects that floor intersection either from measured
camera geometry or from cell-centre samples fitted as R = a P + b.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Iterable

import numpy as np


def correct_robot_position(
    x_pred: float,
    y_pred: float,
    correction: dict[str, Any] | None,
) -> tuple[float, float]:
    """Correct an elevated marker position expressed in continuous cell units."""
    x, y = float(x_pred), float(y_pred)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("predicted robot coordinates must be finite")
    cfg = correction or {}
    if not bool(cfg.get("enabled", False)):
        return x, y
    mode = str(cfg.get("mode", "fitted"))
    if mode == "fitted":
        scale = float(cfg["scale"])
        bx, by = (float(v) for v in cfg["offset_cells"])
        if not 0.0 < scale < 1.0 or not all(map(math.isfinite, (bx, by))):
            raise ValueError("invalid fitted robot-height correction")
        return scale * x + bx, scale * y + by
    if mode == "fitted_affine":
        matrix = np.asarray(cfg["matrix"], dtype=np.float64)
        offset = np.asarray(cfg["offset_cells"], dtype=np.float64)
        if matrix.shape != (2, 2) or offset.shape != (2,):
            raise ValueError("fitted affine correction requires a 2x2 matrix and 2D offset")
        if not np.isfinite(matrix).all() or not np.isfinite(offset).all():
            raise ValueError("invalid fitted affine correction values")
        singular = np.linalg.svd(matrix, compute_uv=False)
        if np.linalg.det(matrix) <= 0.0 or np.any(singular < 0.5) or np.any(singular > 2.0):
            raise ValueError("fitted affine correction is nonphysical or unstable")
        corrected = matrix @ np.asarray([x, y], dtype=np.float64) + offset
        return float(corrected[0]), float(corrected[1])
    if mode == "geometry":
        camera_height = float(cfg["camera_height_cm"])
        marker_height = float(cfg.get("robot_marker_height_cm", 10.0))
        cx, cy = (float(v) for v in cfg["camera_floor_xy_cells"])
        if not 0.0 <= marker_height < camera_height:
            raise ValueError("require 0 <= robot marker height < camera height")
        if not all(map(math.isfinite, (camera_height, marker_height, cx, cy))):
            raise ValueError("invalid camera geometry values")
        ratio = marker_height / camera_height
        return x + ratio * (cx - x), y + ratio * (cy - y)
    raise ValueError(f"unknown robot-height correction mode: {mode}")


def fit_height_correction(
    predicted_points: Iterable[Iterable[float]],
    real_points: Iterable[Iterable[float]],
) -> dict[str, Any]:
    """Fit the physical shared-scale model R=aP+b from fixed-camera samples."""
    pred = np.asarray(list(predicted_points), dtype=np.float64)
    real = np.asarray(list(real_points), dtype=np.float64)
    if pred.shape != real.shape or pred.ndim != 2 or pred.shape[1] != 2 or len(pred) < 4:
        raise ValueError("provide at least four matching 2D calibration samples")
    if not np.isfinite(pred).all() or not np.isfinite(real).all():
        raise ValueError("calibration samples must be finite")
    pred_centered = pred - pred.mean(axis=0)
    real_centered = real - real.mean(axis=0)
    denominator = float(np.sum(pred_centered * pred_centered))
    if denominator <= 1e-9:
        raise ValueError("calibration samples must cover different board positions")
    scale = float(np.sum(pred_centered * real_centered) / denominator)
    scalar_offset = np.mean(real - scale * pred, axis=0)
    scalar_estimated = scale * pred + scalar_offset
    scalar_error = np.linalg.norm(scalar_estimated - real, axis=1)
    scalar_rmse = float(np.sqrt(np.mean(scalar_error * scalar_error)))

    # The ideal height-only model has one shared scale below one.  Real boards
    # can also contain vertical/horizontal Homography scale error or marker
    # mounting offset.  Fit a guarded 2D affine fallback rather than rejecting
    # otherwise excellent cell-centre measurements.
    design = np.column_stack([pred, np.ones(len(pred))])
    coefficients, _residuals, rank, _singular = np.linalg.lstsq(design, real, rcond=None)
    if rank < 3:
        raise ValueError("calibration samples must include non-collinear board positions")
    matrix = coefficients[:2, :].T
    affine_offset = coefficients[2, :]
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    determinant = float(np.linalg.det(matrix))
    if determinant <= 0.0 or np.any(singular_values < 0.5) or np.any(singular_values > 2.0):
        raise ValueError("fitted affine correction is mirrored or unstable; repeat the samples")
    affine_estimated = pred @ matrix.T + affine_offset
    affine_error = np.linalg.norm(affine_estimated - real, axis=1)
    affine_rmse = float(np.sqrt(np.mean(affine_error * affine_error)))

    if 0.0 < scale < 1.0 and scalar_rmse <= max(0.02, affine_rmse * 1.5):
        return {
            "enabled": True,
            "mode": "fitted",
            "scale": scale,
            "offset_cells": [float(scalar_offset[0]), float(scalar_offset[1])],
            "sample_count": int(len(pred)),
            "rmse_cells": scalar_rmse,
            "max_error_cells": float(np.max(scalar_error)),
        }
    return {
        "enabled": True,
        "mode": "fitted_affine",
        "matrix": matrix.tolist(),
        "offset_cells": [float(affine_offset[0]), float(affine_offset[1])],
        "sample_count": int(len(pred)),
        "rmse_cells": affine_rmse,
        "max_error_cells": float(np.max(affine_error)),
        "shared_scale_diagnostic": scale,
        "shared_scale_rmse_cells": scalar_rmse,
        "reason": "axis-dependent board/homography scale required affine correction",
    }


def load_correction(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("height-correction JSON must contain an object")
    # Validate with a harmless finite coordinate when enabled.
    correct_robot_position(0.0, 0.0, value)
    return value


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def collect_raw_sample(
    state_path: Path,
    *,
    duration_seconds: float = 2.0,
    poll_seconds: float = 0.05,
) -> tuple[float, float, int]:
    """Collect distinct exported frames and return the robust median raw position."""
    deadline = time.monotonic() + duration_seconds
    seen_frames: set[int] = set()
    values: list[tuple[float, float]] = []
    last_problem = "state file not updated"
    while time.monotonic() < deadline:
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            robot = payload.get("robot")
            if not payload.get("map_locked", False):
                last_problem = "map is not locked"
            elif not isinstance(robot, dict) or not robot.get("detected", False):
                last_problem = "robot marker is not detected"
            else:
                # An elevated marker may be projected outside the floor board
                # before correction, especially at edge cells.  Those samples
                # are valid and useful for fitting, so do not reject them.
                frame = int(payload.get("frame_index", -1))
                if frame not in seen_frames:
                    seen_frames.add(frame)
                    values.append((
                        float(robot.get("x_cells_uncorrected", robot["x_cells"])),
                        float(robot.get("y_cells_uncorrected", robot["y_cells"])),
                    ))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            last_problem = str(exc)
        time.sleep(poll_seconds)
    if len(values) < 3:
        raise RuntimeError(
            f"only {len(values)} valid camera frames were collected: {last_problem}"
        )
    return (
        float(statistics.median(v[0] for v in values)),
        float(statistics.median(v[1] for v in values)),
        len(values),
    )


def interactive_calibration(args: argparse.Namespace) -> None:
    state_path = Path(args.state).resolve()
    output_path = Path(args.output).resolve()
    samples: list[dict[str, Any]] = []
    print("=" * 68)
    print("Kkwak robot-marker height calibration")
    print("Keep the camera and board fixed. Lock the 5x5 map in CVgame first.")
    print("Place the ROBOT BASE centre at a cell centre, then type: row col")
    print("Use at least four widely separated cells. Commands: list, reset, fit, quit")
    print("=" * 68)
    while True:
        command = input("calibration> ").strip().lower()
        if command in {"quit", "q", "exit"}:
            return
        if command == "list":
            for i, sample in enumerate(samples, 1):
                print(f"{i}: cell={sample['cell']} raw={sample['predicted_xy']} frames={sample['frames']}")
            continue
        if command == "reset":
            samples.clear()
            print("samples cleared")
            continue
        if command == "fit":
            try:
                result = fit_height_correction(
                    [s["predicted_xy"] for s in samples],
                    [s["actual_xy"] for s in samples],
                )
            except ValueError as exc:
                print(f"fit failed: {exc}")
                print("samples are preserved; use list/reset or add more cells and try fit again")
                continue
            result["samples"] = samples
            result["coordinate_system"] = "continuous cells: x=col, y=row"
            save_json(output_path, result)
            print(f"saved: {output_path}")
            print(f"mode={result['mode']}")
            if result["mode"] == "fitted":
                print(f"scale={result['scale']:.8f}")
            else:
                print(f"matrix={result['matrix']}")
            print(f"offset={result['offset_cells']}")
            print(f"RMSE={result['rmse_cells']:.4f} cells, max={result['max_error_cells']:.4f} cells")
            print("Close and restart CVgame to apply this correction.")
            return
        parts = command.replace(",", " ").split()
        if len(parts) != 2:
            print("enter row col, for example: 0 0")
            continue
        try:
            row, col = (int(v) for v in parts)
            if not (0 <= row < args.rows and 0 <= col < args.cols):
                raise ValueError()
            x, y, frames = collect_raw_sample(
                state_path, duration_seconds=args.seconds
            )
        except (ValueError, RuntimeError) as exc:
            print(f"sample failed: {exc}")
            continue
        sample = {
            "cell": [row, col],
            "predicted_xy": [x, y],
            "actual_xy": [col + 0.5, row + 0.5],
            "frames": frames,
        }
        samples.append(sample)
        print(
            f"sample {len(samples)}: cell=({row},{col}) raw=({x:.4f},{y:.4f}) "
            f"from {frames} frames"
        )


def main() -> None:
    here = Path(__file__).resolve().parent
    project = here.parent
    parser = argparse.ArgumentParser(description="Fit elevated ArUco marker correction")
    parser.add_argument("--state", default=str(project / "output" / "state.json"))
    parser.add_argument("--output", default=str(here / "robot_height_correction.json"))
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.rows < 1 or args.cols < 1 or args.seconds <= 0:
        parser.error("rows/cols/seconds must be positive")
    interactive_calibration(args)


if __name__ == "__main__":
    main()
