#!/usr/bin/env python3
"""Projective ArUco centre/heading and guarded temporal pose filtering."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def diagonal_intersection(quad: np.ndarray) -> np.ndarray:
    """Return the projectively correct centre of a four-corner marker.

    ArUco corner order is TL, TR, BR, BL.  A square's centre projects to the
    intersection of diagonals (TL-BR and TR-BL); it is not generally the
    arithmetic mean of the four projected corners.
    """
    points = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    p0, p1, p2, p3 = points
    a = np.column_stack((p2 - p0, -(p3 - p1)))
    b = p1 - p0
    determinant = float(np.linalg.det(a))
    if not math.isfinite(determinant) or abs(determinant) < 1e-9:
        raise ValueError("ArUco diagonals are parallel or degenerate")
    t, _s = np.linalg.solve(a, b)
    centre = p0 + float(t) * (p2 - p0)
    if not np.isfinite(centre).all():
        raise ValueError("ArUco projective centre is not finite")
    return centre


def rectified_marker_geometry(corners: np.ndarray, H: np.ndarray) -> dict[str, Any]:
    """Transform all marker corners first, then calculate centre and heading."""
    source = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    warped = cv2.perspectiveTransform(source.reshape(1, 4, 2), H).reshape(4, 2)
    centre = diagonal_intersection(warped)
    centre_image = diagonal_intersection(source)
    # The marker's top edge denotes robot-forward.  Calculate it only after
    # rectification so camera perspective does not rotate the control heading.
    front = 0.5 * (warped[0].astype(np.float64) + warped[1].astype(np.float64))
    vector = front - centre
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("ArUco forward edge is degenerate")
    heading = float((math.degrees(math.atan2(vector[0], -vector[1])) + 360.0) % 360.0)
    return {
        "warped_corners": warped.astype(np.float64),
        "centre_rectified": centre,
        "centre_image": centre_image,
        "front_rectified": front,
        "heading_deg": heading,
    }


def _angle_delta(target: float, source: float) -> float:
    return (float(target) - float(source) + 180.0) % 360.0 - 180.0


def filter_robot_pose(
    state: dict[str, Any] | None,
    measurement_xy: tuple[float, float],
    heading_deg: float,
    settings: dict[str, Any] | None,
) -> tuple[dict[str, Any], tuple[float, float], float, dict[str, Any]]:
    """Weak low-pass filter with persistent-jump reacquisition.

    A one-frame ArUco jump is held.  A real large movement is accepted after
    nearby measurements persist for ``jump_confirm_frames`` frames.
    """
    cfg = settings or {}
    x, y = (float(value) for value in measurement_xy)
    heading = float(heading_deg) % 360.0
    if not bool(cfg.get("enabled", True)):
        new_state = {"xy": [x, y], "heading": heading, "pending": None, "pending_count": 0}
        return new_state, (x, y), heading, {"filtered": False, "jump_rejected": False}

    alpha = min(1.0, max(0.05, float(cfg.get("position_alpha", 0.62))))
    heading_alpha = min(1.0, max(0.05, float(cfg.get("heading_alpha", 0.55))))
    gate = max(0.05, float(cfg.get("max_single_frame_jump_cells", 0.45)))
    confirm = max(1, int(cfg.get("jump_confirm_frames", 3)))
    pending_radius = max(0.02, float(cfg.get("pending_cluster_radius_cells", 0.20)))

    if not isinstance(state, dict) or not isinstance(state.get("xy"), list):
        new_state = {"xy": [x, y], "heading": heading, "pending": None, "pending_count": 0}
        return new_state, (x, y), heading, {"filtered": True, "jump_rejected": False, "initialized": True}

    previous = np.asarray(state["xy"], dtype=np.float64)
    measured = np.asarray([x, y], dtype=np.float64)
    distance = float(np.linalg.norm(measured - previous))
    jump_rejected = False
    reacquired = False

    if distance > gate:
        pending_raw = state.get("pending")
        pending = np.asarray(pending_raw, dtype=np.float64) if isinstance(pending_raw, list) else None
        if pending is not None and pending.shape == (2,) and float(np.linalg.norm(measured - pending)) <= pending_radius:
            count = int(state.get("pending_count", 0)) + 1
            pending = 0.5 * pending + 0.5 * measured
        else:
            count = 1
            pending = measured.copy()
        if count < confirm:
            output = previous
            output_heading = float(state.get("heading", heading)) % 360.0
            jump_rejected = True
            new_state = {
                "xy": output.tolist(), "heading": output_heading,
                "pending": pending.tolist(), "pending_count": count,
            }
        else:
            output = pending
            output_heading = heading
            reacquired = True
            new_state = {
                "xy": output.tolist(), "heading": output_heading,
                "pending": None, "pending_count": 0,
            }
    else:
        output = (1.0 - alpha) * previous + alpha * measured
        previous_heading = float(state.get("heading", heading)) % 360.0
        output_heading = (previous_heading + heading_alpha * _angle_delta(heading, previous_heading)) % 360.0
        new_state = {
            "xy": output.tolist(), "heading": output_heading,
            "pending": None, "pending_count": 0,
        }

    info = {
        "filtered": True,
        "measurement_delta_cells": round(distance, 5),
        "jump_rejected": jump_rejected,
        "reacquired": reacquired,
    }
    return new_state, (float(output[0]), float(output[1])), float(output_heading), info
