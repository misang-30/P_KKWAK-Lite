"""Original GUI export schema: map, raw observations, CSV and image snapshots."""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from vision_core import (MapReader, BoardTracker, COLOR_NAMES, BLUE_COIN,
                         save_json, save_runtime_json, now_iso)

def save_output(directory: Path, map_reader: MapReader, board: BoardTracker,
                robot: Optional[dict], frame_index: int, calibration_used: bool,
                overlay: Optional[np.ndarray], rectified: Optional[np.ndarray],
                *, full_artifacts: bool = True, capture_status: str = "ok",
                capture_error: Optional[str] = None,
                collected_blue_cells: tuple[tuple[int, int], ...] = ()) -> dict:
    """실제 알고리즘이 읽어낸 맵/로봇 상태를 JSON+CSV+이미지로 저장."""
    directory.mkdir(parents=True, exist_ok=True)
    state = {
        "timestamp": now_iso(),
        "frame_index": int(frame_index),
        "grid_shape": [map_reader.rows, map_reader.cols],
        "coordinate_rule": "row 0=top, col 0=left, zero-based",
        "map_locked": bool(map_reader.locked),
        "camera_calibrated": bool(calibration_used),
        "capture_status": str(capture_status),
        "capture_error": capture_error,
        "homography_status": board.status,
        "board_cache": getattr(board,"cache_info",{}),
        "board_polygon_image_px": (
            [[round(float(v), 2) for v in p] for p in board.last_polygon]
            if board.last_polygon is not None and board.status != "missing" else None
        ),
        "legend": {str(k): v for k, v in COLOR_NAMES.items()},
        "matrix": map_reader.terrain,
        "matrix_labels": map_reader.labels(),
        "collected_blue_cells": [list(cell) for cell in sorted(collected_blue_cells)],
        "collected_blue_count": len(collected_blue_cells),
        "remaining_blue_count": max(
            0,
            sum(value == BLUE_COIN for row in map_reader.terrain for value in row)
            - len(collected_blue_cells),
        ),
        # 각 셀의 마지막 색 판정(raw/픽셀 비율/색별 카운트)을 기록해
        # HSV 임계값 조정과 실패 사례 디버깅에 사용할 수 있다.
        "cell_observations": map_reader.last_observations,
        "robot": robot,  # 로봇이 안 보이면 null. 값을 임의로 유지하지 않는다.
    }
    (save_json if full_artifacts else save_runtime_json)(directory / "state.json", state)
    if full_artifacts:
        save_json(directory / "map.json", {
            "grid_shape": [map_reader.rows, map_reader.cols],
            "legend": state["legend"],
            "matrix": state["matrix"],
            "matrix_labels": state["matrix_labels"],
        })
        map_reader.save_csv(directory)
        if overlay is not None:
            cv2.imwrite(str(directory / "latest_camera_overlay.png"), overlay)
        if rectified is not None:
            cv2.imwrite(str(directory / "latest_rectified.png"), rectified)
    return state



def save_map_snapshot(directory, reader, mode):
    """Only a validated operator snapshot is published at the output root."""
    matrix = [list(row) for row in reader.terrain]
    save_json(directory / "map.json", {
        "timestamp": now_iso(), "mode": mode,
        "grid_shape": [reader.rows,reader.cols],
        "legend": {str(k):v for k,v in COLOR_NAMES.items()},
        "matrix":matrix,"matrix_labels":reader.labels()})
    return matrix
