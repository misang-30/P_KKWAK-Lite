#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CvGame: 5x5 인쇄 맵 인식 / 로봇 위치 추적 그래픽 인터페이스
========================================================
다른 모듈과 의존 관계:
  calibration.py      : CameraCalibration.load / undistort
  aruco_detector.py   : MarkerDetector.detect
  homography.py       : BoardTracker.update / warp, perspective_point
  main.py             : 색상 판독, 로봇 좌표, 5x5 행렬, GUI, 저장

실행: python main.py
데모: python main.py --demo
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Optional
# tkinter.Tk() 생성 전에 Python 설치 경로의 Tcl/Tk를 연결한다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR.parent))  # shared camera transport lives under app/
from runtime_support import configure_tk_paths
from performance import (configure_native_environment, configure_opencv, env_int,
                         frame_delay_ms, FrameProfile)
if __name__ == "__main__":
    configure_native_environment()
configure_tk_paths()
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
# Dashboard/main.py에서 상위 폴더의 Calibration 및 Mapper 모듈을 불러옵니다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "Calibration"))
sys.path.insert(0, str(PROJECT_DIR / "Mapper"))

from calibration import CameraCalibration
from height_correction import correct_robot_position, load_correction
from aruco_detector import MarkerDetector
from homography import BoardTracker, perspective_point
from robot_pose_geometry import rectified_marker_geometry
from board_setup import order_marker_ids, preview_to_frame


UNKNOWN = -1
OFF = 0
RED_OBSTACLE = 1
WHITE_PATH = 2
GREEN_GOAL = 3
BLUE_COIN = 4

COLOR_NAMES = {
    UNKNOWN: "UNKNOWN",
    OFF: "OFF",
    RED_OBSTACLE: "RED_OBSTACLE",
    WHITE_PATH: "WHITE_PATH",
    GREEN_GOAL: "GREEN_GOAL",
    BLUE_COIN: "BLUE_COIN",
}

# OpenCV에 그림을 그릴 때 사용하는 색상. 주의: BGR 순서임!
DRAW_COLORS_BGR = {
    UNKNOWN: (90, 90, 90),
    OFF: (20, 20, 20),
    RED_OBSTACLE: (0, 0, 230),
    WHITE_PATH: (240, 240, 240),
    GREEN_GOAL: (0, 200, 0),
    BLUE_COIN: (230, 80, 0),
}

DEFAULT_CONFIG: dict[str, Any] = {
    # 마커 5개가 반드시 '같은' ArUco 사전을 사용해야 한다.
    "aruco_dictionary": "DICT_4X4_50",
    # 행렬의 좌표계는 화면에서 위->아래가 행 증가, 왼쪽->오른쪽이 열 증가.
    "grid_rows": 5,
    "grid_cols": 5,
    "fixed_marker_alpha": 0.2,
    "fixed_marker_jump_px": 8.0,
    "cell_pixels": 120,  # 호모그래피로 펼친 이미지 한 칸의 픽셀 수
    # 네 꼭짓점 마커 ID. 배열 순서는 [좌상, 우상, 우하, 좌하].
    "board_marker_ids": [0, 1, 2, 3],
    # printed_side_markers: 제공된 A0 Demo/Expert PDF의 측면 마커 배치
    # inner_corner: 마커의 안쪽 모서리가 실제 판 모서리인 옛 배치
    # marker_center: 마커 중심이 실제 판 모서리인 배치
    "board_corner_mode": "printed_side_markers",
    "printed_board_width_cm": 82.0,
    "printed_board_height_cm": 82.0,
    # PDF 기준 ID 0,1,2,3의 보드 좌표(TL,TR,BR,BL), 단위 cm.
    "printed_marker_centers_cm": [
        [-8.0, 6.0], [90.0, 6.0], [90.0, 76.0], [-8.0, 76.0]
    ],
    "printed_line_width_cm": 2.0,
    "robot_marker_id": 10,
    "robot_secondary_markers": [],  # Opt-in, same-height, measured offsets in cells.
    "grace_frames": 8,  # 한시적으로 마커가 가려졌을 때 마지막 H 재사용하는 프레임 수
    "min_board_area_px": 2500,  # 화면에 찍힌 격자가 너무 작은 경우 무시
    # 색 판별: 각 셀 중앙의 작은 ROI만 샘플링하여 격자 선 영향을 줄임.
    "cell_roi_ratio": 0.60,
    "cell_roi_offset_x": 0.0,  # -0.4~0.4: 셀 중심 기준 X 오프셋(셀 크기 비율)
    "cell_roi_offset_y": 0.0,
    # 작은 LED도 인식할 수 있게 '최소 색 픽셀 개수'와 '최소 비율' 둘 다 확인한다.
    "min_color_pixels": 8,
    "min_color_ratio": 0.01,
    "min_dominance_ratio": 1.20,  # 1위/2위 색 픽셀 수 차이가 너무 작으면 UNKNOWN
    "off_median_v_max": 62,  # 색 픽셀이 없고 밝기 중앙값이 낮을 때 OFF
    # HSV 범위(OpenCV H:0~179, S/V:0~255). 촬영 조건에 맞게 보정해야 함.
    "hsv": {
        "red_low": [[0, 12], [85, 255], [75, 255]],
        "red_high": [[168, 179], [85, 255], [75, 255]],
        "green": [[35, 89], [70, 255], [70, 255]],
        "blue": [[90, 134], [70, 255], [70, 255]],
        "white": [[0, 179], [0, 70], [175, 255]],
    },
    "color_history_size": 5,  # 최근 N번의 색상 후보들에 대한 다수결
    "min_votes": 1,  # 다수결 후보가 몇 회 이상 관측되어야 반영되는지
    # 로봇 주변 셀은 로봇 본체가 LED를 가릴 수 있으므로 새로 읽지 않는다.
    # 단위: '셀 한 변'의 배수. 셀 중심과 로봇 중심 사이의 유클리드 거리.
    "robot_exclusion_radius_cells": 0.75,
    "auto_load_calibration": False,
    "auto_reconnect_camera": True,
    "camera_reconnect_ms": 1000,
    "camera_reconnect_max_ms": 5000,
    "auto_export_interval_frames": 5,
    "robot_height_correction_file": "Calibration/robot_height_correction.json",
    "robot_height_correction": {"enabled": False},
    # 값은 CVgame 상단 입력창에서 즉시 변경하고 config_5x5.json에 저장한다.
    "robot_geometry_correction": {
        "enabled": False,
        "pose_source": "solvepnp",
        "camera_height_cm": None,
        "marker_height_cm": None,
        "angle_from_vertical_deg": 47.5,
        "camera_azimuth_deg": 180.0,
        "cell_width_cm": 14.0,
        "cell_height_cm": 14.0,
        "marker_centered": True,
        "marker_forward_offset_cm": 0.0,
        "marker_right_offset_cm": 0.0,
    },
}


def camera_floor_from_angle(
    *,
    camera_height_cm: float,
    angle_from_vertical_deg: float,
    camera_azimuth_deg: float,
    cell_width_cm: float,
    cell_height_cm: float,
    grid_cols: int,
    grid_rows: int,
) -> tuple[float, float]:
    """Return the camera floor point in continuous board-cell coordinates.

    The camera is assumed to look at the board centre. ``angle`` is measured
    from the downward vertical; azimuth is clockwise from board-up:
    0=above row 0, 90=right, 180=below the last row, 270=left.
    """
    values = (
        camera_height_cm, angle_from_vertical_deg, camera_azimuth_deg,
        cell_width_cm, cell_height_cm,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("카메라 각도 보정값은 모두 유한한 숫자여야 합니다.")
    height = float(camera_height_cm)
    angle = float(angle_from_vertical_deg)
    if height <= 0.0:
        raise ValueError("카메라 수직 높이는 0보다 커야 합니다.")
    if not 0.0 <= angle < 89.0:
        raise ValueError("수직 기준 각도는 0도 이상 89도 미만이어야 합니다.")
    if cell_width_cm <= 0.0 or cell_height_cm <= 0.0:
        raise ValueError("칸 가로·세로 크기는 0보다 커야 합니다.")
    horizontal_cm = height * math.tan(math.radians(angle))
    azimuth = math.radians(float(camera_azimuth_deg) % 360.0)
    centre_x = float(grid_cols) / 2.0
    centre_y = float(grid_rows) / 2.0
    return (
        centre_x + horizontal_cm * math.sin(azimuth) / float(cell_width_cm),
        centre_y - horizontal_cm * math.cos(azimuth) / float(cell_height_cm),
    )


def lens_calibration_command(
    python_executable: str,
    script_path: Path,
    *,
    camera_index: int,
    capture_dir: Path,
    output_path: Path,
) -> list[str]:
    """Build the fixed 9x7-square, 25 mm checkerboard command.

    OpenCV wants inner intersections, therefore a 9x7 square board is 8x6.
    """
    return [
        str(python_executable), str(script_path),
        "--camera", str(int(camera_index)), "--backend", "dshow",
        "--cols", "8", "--rows", "6", "--captures", "25",
        "--square-mm", "25", "--width", "640", "--height", "480",
        "--capture-dir", str(capture_dir), "--output", str(output_path),
    ]


def now_iso() -> str:
    """JSON 파일에 기록할 시간(현지 시간대를 포함한 ISO 8601 문자열)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save_json(path: Path, value: Any) -> None:
    """OneDrive의 짧은 파일 잠금에도 런타임 상태 저장을 계속한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2)
    temp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temp.write_text(data, encoding="utf-8")
    try:
        for attempt in range(5):
            try:
                temp.replace(path)
                return
            except PermissionError:
                time.sleep(0.03 * (attempt + 1))
        # os.replace만 OneDrive에 막히는 경우 기존 파일에 직접 기록한다.
        path.write_text(data, encoding="utf-8")
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def save_runtime_json(path: Path, value: Any) -> None:
    """One atomic attempt: a locked file must never stall camera tracking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        temp.replace(path)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def read_config(path: Optional[str]) -> dict[str, Any]:
    """기본 설정 + 사용자가 지정한 JSON 설정을 결합해 설정을 만든다."""
    # 얕은 복사가 아닌 JSON 왕복으로 중첩된 hsv 사전도 별도 객체가 되게 한다.
    result = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(user, dict):
            raise ValueError("config 파일의 최상위 데이터는 JSON 객체여야 합니다.")
        for k, v in user.items():
            if k == "hsv" and isinstance(v, dict):
                result["hsv"].update(v)
            else:
                result[k] = v

    # 설정 오류를 미리 잡아 실제 구동 중 불필요한 디버깅을 막는다.
    if any(isinstance(result[k], bool) or not isinstance(result[k], int) or result[k] < 1 for k in ("grid_rows", "grid_cols")):
        raise ValueError("grid_rows/grid_cols는 1 이상의 정수여야 합니다.")
    ids = [int(v) for v in result["board_marker_ids"]] + [int(result["robot_marker_id"])]
    if len(result["board_marker_ids"]) != 4 or len(set(ids)) != 5:
        raise ValueError("board_marker_ids 4개와 robot_marker_id 1개는 모두 달라야 합니다.")
    if not 0 < float(result["fixed_marker_alpha"]) <= 1 or not 0 < float(result["fixed_marker_jump_px"]) <= 30:
        raise ValueError("Invalid fixed marker filter settings.")
    if result["board_corner_mode"] not in {
        "inner_corner", "marker_center", "printed_side_markers", "measured_corners"
    }:
        raise ValueError(
            "board_corner_mode는 inner_corner, marker_center 또는 "
            "printed_side_markers 또는 measured_corners여야 합니다."
        )
    if result["board_corner_mode"] == "measured_corners":
        result["studio_homography"] = True
    if not 0.1 <= float(result["cell_roi_ratio"]) <= 0.9:
        raise ValueError("cell_roi_ratio는 0.1~0.9 범위여야 합니다.")
    if int(result["cell_pixels"]) < 24:
        raise ValueError("cell_pixels는 24 이상이어야 합니다.")
    if int(result["color_history_size"]) < 1 or int(result["min_votes"]) < 1:
        raise ValueError("color_history_size와 min_votes는 1 이상이어야 합니다.")
    if int(result["min_votes"]) > int(result["color_history_size"]):
        raise ValueError("min_votes는 color_history_size보다 클 수 없습니다.")
    return result


def load_configured_height_correction(
    config: dict[str, Any], project_dir: Path = PROJECT_DIR
) -> dict[str, Any]:
    """Load the locally measured parallax correction, without invented defaults."""
    geometry = config.get("robot_geometry_correction") or {}
    if bool(geometry.get("enabled", False)):
        # 카메라 자세가 잡힌 첫 프레임에서 geometry 모드 값으로 교체된다.
        value = {"enabled": False, "mode": "waiting_for_camera_pose"}
        config["robot_height_correction"] = value
        return value
    value = config.get("robot_height_correction") or {"enabled": False}
    configured_path = str(config.get("robot_height_correction_file", "")).strip()
    if configured_path:
        path = Path(configured_path)
        if not path.is_absolute():
            path = project_dir / path
        if path.is_file():
            value = load_correction(path)
            value = dict(value)
            value["source_file"] = str(path.resolve())
            # A correction fitted on the former 2x4 board must not be
            # extrapolated over the 5x5 board. Besides producing bad robot
            # positions, the old affine fit can move a visually inside marker
            # beyond the matrix and used to crash the Tk camera callback.
            samples = value.get("samples")
            if bool(value.get("enabled", False)) and isinstance(samples, list):
                sample_cells: list[tuple[int, int]] = []
                for sample in samples:
                    cell = sample.get("cell") if isinstance(sample, dict) else None
                    if not isinstance(cell, (list, tuple)) or len(cell) != 2:
                        continue
                    try:
                        sample_cells.append((int(cell[0]), int(cell[1])))
                    except (TypeError, ValueError, OverflowError):
                        continue
                if sample_cells:
                    row_span = max(row for row, _ in sample_cells) - min(
                        row for row, _ in sample_cells
                    )
                    col_span = max(col for _, col in sample_cells) - min(
                        col for _, col in sample_cells
                    )
                    required_row_span = max(0.0, (int(config["grid_rows"]) - 1) * 0.5)
                    required_col_span = max(0.0, (int(config["grid_cols"]) - 1) * 0.5)
                    if row_span < required_row_span or col_span < required_col_span:
                        value = {
                            "enabled": False,
                            "source_file": str(path.resolve()),
                            "disabled_reason": (
                                "height correction samples do not cover the configured "
                                f"{config['grid_rows']}x{config['grid_cols']} board"
                            ),
                        }
                        print(
                            "WARNING: robot height correction was disabled because its "
                            "samples do not cover the current board. Run "
                            "RUN.bat calibrate-height again for this board."
                        )
    correct_robot_position(0.0, 0.0, value)
    config["robot_height_correction"] = value
    return value


def terrain_cell_is_valid(terrain: Any, cell: Any) -> bool:
    """Return True only for a real integer cell inside the current matrix."""
    if not isinstance(terrain, (list, tuple)) or not isinstance(cell, (list, tuple)):
        return False
    if len(cell) != 2:
        return False
    try:
        row, col = int(cell[0]), int(cell[1])
        # Reject fractional values instead of silently truncating them.
        if row != cell[0] or col != cell[1]:
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    if not 0 <= row < len(terrain):
        return False
    terrain_row = terrain[row]
    return isinstance(terrain_row, (list, tuple)) and 0 <= col < len(terrain_row)


def update_camera_geometry_correction(
    board: BoardTracker,
    calibration: Optional[CameraCalibration],
    frame_shape: tuple[int, ...],
    config: dict[str, Any],
) -> tuple[bool, str]:
    """Estimate the camera's floor point and activate height correction.

    The four real board corners and the calibrated camera matrix provide the
    camera pose. The user-entered camera/marker heights then remove the
    elevated ArUco parallax in continuous cell coordinates.
    """
    settings = config.get("robot_geometry_correction") or {}
    if not bool(settings.get("enabled", False)):
        return False, "중심보정 OFF"
    pose_source = str(settings.get("pose_source", "solvepnp")).lower()
    camera_height = float(settings["camera_height_cm"])
    marker_height = float(settings["marker_height_cm"])
    if not 0.0 <= marker_height < camera_height:
        config["robot_height_correction"] = {
            "enabled": False, "mode": "invalid_height_settings"
        }
        return False, "중심보정 오류: 마커 높이는 카메라보다 낮아야 함"

    if pose_source == "manual_angle":
        try:
            angle = float(settings["angle_from_vertical_deg"])
            azimuth = float(settings["camera_azimuth_deg"])
            cell_width = float(settings["cell_width_cm"])
            cell_height = float(settings["cell_height_cm"])
            camera_floor = camera_floor_from_angle(
                camera_height_cm=camera_height,
                angle_from_vertical_deg=angle,
                camera_azimuth_deg=azimuth,
                cell_width_cm=cell_width,
                cell_height_cm=cell_height,
                grid_cols=int(config["grid_cols"]),
                grid_rows=int(config["grid_rows"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            config["robot_height_correction"] = {
                "enabled": False,
                "mode": "invalid_manual_angle_settings",
                "error": str(exc),
            }
            return False, f"각도보정 입력 오류: {exc}"
        config["robot_height_correction"] = {
            "enabled": True,
            "mode": "geometry",
            "pose_source": "manual_angle",
            "camera_height_cm": camera_height,
            "robot_marker_height_cm": marker_height,
            "camera_floor_xy_cells": [float(camera_floor[0]), float(camera_floor[1])],
            "estimated_camera_height_cm": camera_height,
            "angle_from_vertical_deg": angle,
            "camera_azimuth_deg": azimuth % 360.0,
            "cell_size_cm": [cell_width, cell_height],
        }
        return (
            True,
            f"각도·높이 보정 ON | 수직 {angle:.1f}° | 방향 {azimuth % 360.0:.1f}°",
        )

    if pose_source != "solvepnp":
        config["robot_height_correction"] = {
            "enabled": False, "mode": "unknown_pose_source"
        }
        return False, f"중심보정 오류: 알 수 없는 자세 방식 {pose_source}"
    if calibration is None:
        config["robot_height_correction"] = {
            "enabled": False, "mode": "waiting_for_lens_calibration"
        }
        return False, "중심보정 대기: 렌즈 보정 JSON 필요"
    if board.last_polygon is None or board.status == "missing":
        config["robot_height_correction"] = {
            "enabled": False, "mode": "waiting_for_board"
        }
        return False, "중심보정 대기: 맵 경계 검출 필요"

    board_width = float(config.get("printed_board_width_cm", 82.0))
    board_height = float(config.get("printed_board_height_cm", 82.0))
    if config.get('studio_homography') and (board.manual_polygon is not None or config.get('board_corner_mode') in ('inner_corner','marker_center')):
        board_width=float(settings['cell_width_cm'])*int(config['grid_cols'])
        board_height=float(settings['cell_height_cm'])*int(config['grid_rows'])
    if board_width <= 0.0 or board_height <= 0.0:
        return False, "중심보정 오류: 실제 맵 크기 확인"
    object_points = np.asarray(
        [[0.0, 0.0, 0.0], [board_width, 0.0, 0.0],
         [board_width, board_height, 0.0], [0.0, board_height, 0.0]],
        dtype=np.float64,
    )
    image_points = np.asarray(board.last_polygon, dtype=np.float64).reshape(4, 2)

    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    sx, sy = frame_w / calibration.width, frame_h / calibration.height
    camera_matrix = calibration.K.copy()
    camera_matrix[0, 0] *= sx
    camera_matrix[0, 2] *= sx
    camera_matrix[1, 1] *= sy
    camera_matrix[1, 2] *= sy
    try:
        ok, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            np.zeros((5, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise ValueError("solvePnP failed")
        rotation, _ = cv2.Rodrigues(rotation_vector)
        camera_xyz = (-rotation.T @ translation_vector).reshape(3)
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        config["robot_height_correction"] = {
            "enabled": False, "mode": "camera_pose_failed"
        }
        return False, "중심보정 대기: 카메라 자세 계산 실패"
    if not np.isfinite(camera_xyz).all():
        return False, "중심보정 대기: 카메라 자세가 불안정함"

    pitch_x = board_width / float(config["grid_cols"])
    pitch_y = board_height / float(config["grid_rows"])
    measured_floor = np.asarray(
        [camera_xyz[0] / pitch_x, camera_xyz[1] / pitch_y], dtype=np.float64
    )
    previous = config.get("_geometry_camera_floor_xy_cells")
    if isinstance(previous, (list, tuple)) and len(previous) == 2:
        old = np.asarray(previous, dtype=np.float64)
        if np.isfinite(old).all():
            measured_floor = 0.15 * measured_floor + 0.85 * old
    config["_geometry_camera_floor_xy_cells"] = measured_floor.tolist()
    estimated_height = abs(float(camera_xyz[2]))
    config["robot_height_correction"] = {
        "enabled": True,
        "mode": "geometry",
        "pose_source": "solvepnp",
        "camera_height_cm": camera_height,
        "robot_marker_height_cm": marker_height,
        "camera_floor_xy_cells": measured_floor.tolist(),
        "estimated_camera_height_cm": estimated_height,
        "board_size_cm": [board_width, board_height],
    }
    return (
        True,
        f"중심보정 ON | 자세추정 높이 {estimated_height:.1f} cm",
    )

def make_hsv_mask(hsv_image: np.ndarray, ranges: list[list[int]]) -> np.ndarray:
    """HSV 각 축의 최솟값/최댓값 범위에 들어오는 픽셀은 255, 아니면 0."""
    lo = np.array([v[0] for v in ranges], dtype=np.uint8)
    hi = np.array([v[1] for v in ranges], dtype=np.uint8)
    return cv2.inRange(hsv_image, lo, hi)


def classify_color(roi_bgr: np.ndarray, config: dict) -> tuple[int, float, dict[str, int]]:
    """
    단일 셀 중앙 ROI의 색을 결정한다.

    단계 1. BGR -> HSV 변환(조명 변동에 상대적으로 강함)
    단계 2. 빨강/초록/파랑/흰색 범위에 들어간 픽셀 각각 계수
    단계 3. 최대 빈도의 색을 결정, 그러나 너무 작거나 색끼리 경합하면 UNKNOWN
    단계 4. 모두 색이 거의 없고 매우 어두우면 OFF

    반환 (색 코드, 최고 색이 차지한 비율, {색이름: 해당 픽셀 수})
    """
    if roi_bgr.size == 0:
        return UNKNOWN, 0.0, {}
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    thresholds = config["hsv"]
    red1 = make_hsv_mask(hsv, thresholds["red_low"])
    red2 = make_hsv_mask(hsv, thresholds["red_high"])
    masks = {
        RED_OBSTACLE: cv2.bitwise_or(red1, red2),
        GREEN_GOAL: make_hsv_mask(hsv, thresholds["green"]),
        BLUE_COIN: make_hsv_mask(hsv, thresholds["blue"]),
        WHITE_PATH: make_hsv_mask(hsv, thresholds["white"]),
    }
    counts = {code: int(cv2.countNonZero(mask)) for code, mask in masks.items()}
    candidates = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    winner_code, winner_count = candidates[0]
    runnerup_count = candidates[1][1]
    pixel_total = int(roi_bgr.shape[0] * roi_bgr.shape[1])
    fraction = winner_count / max(1, pixel_total)
    named_counts = {COLOR_NAMES[k]: v for k, v in counts.items()}

    if (winner_count >= int(config["min_color_pixels"]) and
            fraction >= float(config["min_color_ratio"])):
        if runnerup_count > 0 and winner_count / runnerup_count < float(config["min_dominance_ratio"]):
            return UNKNOWN, fraction, named_counts
        return winner_code, fraction, named_counts

    # 어떤 유효한 LED 색도 찾지 못한 경우, 진짜 검은 '소등'인지 판단한다.
    median_value = float(np.median(hsv[:, :, 2]))
    if median_value <= float(config["off_median_v_max"]):
        return OFF, 1.0 - median_value / 255.0, named_counts
    return UNKNOWN, fraction, named_counts


def cell_roi_bounds(row: int, col: int, config: dict) -> tuple[int, int, int, int]:
    """(행,열)의 중앙 ROI를 (x1,y1,x2,y2) 정수 픽셀 범위로 반환."""
    size = int(config["cell_pixels"])
    side = float(config["cell_roi_ratio"]) * size
    cx = (col + 0.5 + float(config["cell_roi_offset_x"])) * size
    cy = (row + 0.5 + float(config["cell_roi_offset_y"])) * size
    board_w = int(config["grid_cols"]) * size
    board_h = int(config["grid_rows"]) * size
    x1 = max(col * size, min(int(round(cx - side / 2)), (col + 1) * size - 1))
    y1 = max(row * size, min(int(round(cy - side / 2)), (row + 1) * size - 1))
    x2 = min(board_w, (col + 1) * size, int(round(cx + side / 2)))
    y2 = min(board_h, (row + 1) * size, int(round(cy + side / 2)))
    return x1, y1, x2, y2


class MapReader:
    """
    맵 읽기의 상태 담당.

    terrain[row][col]: 지금까지 읽어낸 맵 (UNKNOWN은 아직 읽지 못한 셀)
    locked: True면 맵 내용 업데이트를 멈추고 로봇 위치만 계속 읽는다.
    history: 셀마다 최근 분류 결과를 저장한 deque(시간 다수결)
    """

    def __init__(self, config: dict):
        self.config = config
        self.rows = int(config["grid_rows"])
        self.cols = int(config["grid_cols"])
        self.terrain = [[UNKNOWN for _ in range(self.cols)] for _ in range(self.rows)]
        self.locked = False
        self.history: list[list[deque[int]]] = [
            [deque(maxlen=int(config["color_history_size"])) for _ in range(self.cols)]
            for _ in range(self.rows)
        ]
        self.last_observations: list[list[dict[str, Any]]] = [
            [{} for _ in range(self.cols)] for _ in range(self.rows)
        ]

    def load(self, path: Path) -> None:
        """기존 맵 JSON에서 정수 행렬을 불러와 다시 쓰기 가능하게 한다."""
        data = json.loads(path.read_text(encoding="utf-8"))
        matrix = data.get("matrix", data.get("terrain_matrix"))
        if not isinstance(matrix, list) or len(matrix) != self.rows:
            raise ValueError(f"{path}: matrix는 {self.rows}행이어야 합니다.")
        for row in matrix:
            if not isinstance(row, list) or len(row) != self.cols:
                raise ValueError(f"{path}: 각 행은 {self.cols}열이어야 합니다.")
            if any(not isinstance(v, int) or v not in COLOR_NAMES for v in row):
                raise ValueError(f"{path}: 인식하지 못하는 색 코드가 있습니다.")
        self.terrain = [row.copy() for row in matrix]
        self.locked = True  # 로봇이 맵을 가리는 경우를 대비해 기본은 잠금

    def update(self, warped: np.ndarray, robot: Optional[dict[str, Any]]) -> None:
        """로봇이 가리지 않는 셀의 최근 HSV 분류값을 다수결하여 맵을 보강."""
        if self.locked:
            return
        robot_x = robot.get("x_cells") if robot and robot.get("inside_board") else None
        robot_y = robot.get("y_cells") if robot and robot.get("inside_board") else None

        for row in range(self.rows):
            for col in range(self.cols):
                # 셀 중앙과 로봇 간 거리가 가까우면 몸체의 그림자/마커로 오염될 수 있음.
                # 중요한 점: 기존 terrain 값을 지우지 않고 이번 샘플만 건너뛴다.
                if robot_x is not None and robot_y is not None:
                    distance = math.hypot(col + 0.5 - robot_x, row + 0.5 - robot_y)
                    if distance <= float(self.config["robot_exclusion_radius_cells"]):
                        self.last_observations[row][col] = {"skipped": "robot_occlusion"}
                        continue

                x1, y1, x2, y2 = cell_roi_bounds(row, col, self.config)
                raw, confidence, counts = classify_color(warped[y1:y2, x1:x2], self.config)
                self.last_observations[row][col] = {
                    "raw": COLOR_NAMES[raw], "score": round(float(confidence), 4), "counts": counts
                }
                if raw == UNKNOWN:
                    # 해석 불가능한 프레임은 기존의 유효한 맵을 덮어쓰지 않는다.
                    continue
                self.history[row][col].append(raw)
                majority_code, votes = Counter(self.history[row][col]).most_common(1)[0]
                if votes >= int(self.config["min_votes"]):
                    self.terrain[row][col] = int(majority_code)

    def labels(self) -> list[list[str]]:
        """정수 행렬과 같은 구조지만 요소는 문자열인 5x5 행렬."""
        return [[COLOR_NAMES[value] for value in row] for row in self.terrain]

    def save_csv(self, out_dir: Path) -> None:
        """Excel에서 바로 열 수 있도록 행렬을 CSV 두 종류로 출력."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for filename, data in (("grid_codes.csv", self.terrain), ("grid_labels.csv", self.labels())):
            with (out_dir / filename).open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(data)

def locate_robot(markers: dict[int, np.ndarray], H: Optional[np.ndarray], config: dict) -> Optional[dict]:
    """
    로봇에 부착한 별도 ArUco의 중심을 맵 평면으로 투영한다.

    출력 row/col은 정수 셀 인덱스(0~4). x_cells/y_cells는 연속 실수 좌표.
    heading_deg_clockwise_from_up은 로봇에 부착한 ArUco의 '위쪽 변' 방향:
      0°=화면 위, 90°=오른쪽, 180°=아래, 270°=왼쪽.
    로봇의 전면이 마커의 위쪽을 향하도록 부착해야 방향이 일치한다.
    """
    marker_id = int(config["robot_marker_id"])
    if H is None or marker_id not in markers:
        return None
    corners = markers[marker_id]
    try:
        marker_geometry = rectified_marker_geometry(corners, H)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return None
    center_image = marker_geometry["centre_image"]
    center_u, center_v = marker_geometry["centre_rectified"]

    cell_size = int(config["cell_pixels"])
    board_w = int(config["grid_cols"]) * cell_size
    board_h = int(config["grid_rows"]) * cell_size
    uncorrected_inside = 0 <= center_u < board_w and 0 <= center_v < board_h
    x_uncorrected = center_u / cell_size
    y_uncorrected = center_v / cell_size
    correction = config.get("robot_height_correction") or {"enabled": False}
    x_cells, y_cells = correct_robot_position(
        x_uncorrected, y_uncorrected, correction
    )

    # 검출된 마커 꼭짓점 순서: (마커 기준) TL,TR,BR,BL.
    # 마커 상단 변의 중점을 앞으로 향하는 벡터로 정의한다.
    heading = float(marker_geometry["heading_deg"])

    # 마커가 실제 로봇 중심 바로 위에 있지 않으면 로봇 진행방향 기준
    # 전후/좌우 장착 오프셋을 회전시켜 실제 바닥 중심으로 되돌린다.
    geometry = config.get("robot_geometry_correction") or {}
    offset_applied = False
    if (
        bool(correction.get("enabled", False))
        and correction.get("mode") == "geometry"
        and bool(geometry.get("enabled", False))
        and not bool(geometry.get("marker_centered", True))
    ):
        forward_cm = float(geometry.get("marker_forward_offset_cm", 0.0))
        right_cm = float(geometry.get("marker_right_offset_cm", 0.0))
        board_width = float(config.get("printed_board_width_cm", 82.0))
        board_height = float(config.get("printed_board_height_cm", 82.0))
        pitch_x = board_width / float(config["grid_cols"])
        pitch_y = board_height / float(config["grid_rows"])
        angle = math.radians(heading)
        x_cells -= (
            forward_cm * math.sin(angle) + right_cm * math.cos(angle)
        ) / pitch_x
        y_cells -= (
            -forward_cm * math.cos(angle) + right_cm * math.sin(angle)
        ) / pitch_y
        offset_applied = True

    # `inside_board` must describe the final coordinates that consumers
    # actually index with, after both height and mounting-offset correction.
    inside = (
        math.isfinite(x_cells)
        and math.isfinite(y_cells)
        and 0.0 <= x_cells < float(config["grid_cols"])
        and 0.0 <= y_cells < float(config["grid_rows"])
    )
    center_corrected_u = x_cells * cell_size
    center_corrected_v = y_cells * cell_size

    return {
        "marker_id": marker_id,
        "detected": True,
        "inside_board": bool(inside),
        "inside_board_uncorrected": bool(uncorrected_inside),
        "row": int(math.floor(y_cells)) if inside else None,
        "col": int(math.floor(x_cells)) if inside else None,
        "x_cells": round(float(x_cells), 4),
        "y_cells": round(float(y_cells), 4),
        "x_cells_uncorrected": round(float(x_uncorrected), 4),
        "y_cells_uncorrected": round(float(y_uncorrected), 4),
        "center_rectified_px": [round(center_corrected_u, 2), round(center_corrected_v, 2)],
        "center_rectified_uncorrected_px": [round(center_u, 2), round(center_v, 2)],
        "center_original_px": [round(float(x), 2) for x in center_image],
        "heading_deg_clockwise_from_up": round(heading, 2),
        "height_correction_applied": bool(correction.get("enabled", False)),
        "height_correction_mode": correction.get("mode") if correction.get("enabled", False) else None,
        "marker_center_offset_applied": offset_applied,
    }

def locate_robot_multi(markers, H, config):
    """Use genuine decoded secondary IDs only with explicit mounting calibration.
    All configured markers must lie in the same plane/height as primary ID 10.
    Offsets are relative to the robot center in cell units, in robot coordinates.
    Never silently average disagreeing observations.
    """
    primary=locate_robot(markers,H,config)
    candidates=[primary] if primary is not None else []
    primary_id=int(config['robot_marker_id']);blocked={primary_id,*map(int,config['board_marker_ids'])}
    for item in config.get('robot_secondary_markers',[]):
        if not isinstance(item,dict) or item.get('validated') is not True:continue
        try:
            ident=int(item['id']);forward=float(item['forward_cells']);right=float(item['right_cells']);offset=float(item['heading_offset_deg'])
            if ident in blocked or not np.isfinite([forward,right,offset]).all() or abs(forward)>1 or abs(right)>1:continue
        except (KeyError,TypeError,ValueError):continue
        blocked.add(ident)
        if ident not in markers:continue
        local=dict(config,robot_marker_id=ident,robot_geometry_correction=dict(config.get('robot_geometry_correction') or {},marker_centered=True))
        pose=locate_robot(markers,H,local)
        if pose is None:continue
        heading=(pose['heading_deg_clockwise_from_up']-offset)%360;angle=math.radians(heading)
        x=pose['x_cells']-forward*math.sin(angle)-right*math.cos(angle)
        y=pose['y_cells']+forward*math.cos(angle)-right*math.sin(angle)
        inside=0<=x<config['grid_cols'] and 0<=y<config['grid_rows']
        pose.update(x_cells=x,y_cells=y,heading_deg_clockwise_from_up=heading,inside_board=inside,
                    row=math.floor(y) if inside else None,col=math.floor(x) if inside else None,
                    center_rectified_px=[x*config['cell_pixels'],y*config['cell_pixels']],
                    marker_center_offset_applied=True,secondary_calibrated=True)
        candidates.append(pose)
    if not candidates:return None
    for p in candidates:
        if not p['inside_board']:return p  # conservative raw out-of-board interlock
    result=candidates[0]
    for other in candidates[1:]:
        delta=math.hypot(other['x_cells']-result['x_cells'],other['y_cells']-result['y_cells'])
        angle=abs((other['heading_deg_clockwise_from_up']-result['heading_deg_clockwise_from_up']+180)%360-180)
        if delta>.15 or angle>15:return None
    result['measured_marker_ids']=[p['marker_id'] for p in candidates]
    return result

def draw_overlay(frame: np.ndarray, markers: dict[int, np.ndarray], board: BoardTracker,
                 robot: Optional[dict], config: dict) -> np.ndarray:
    """원본 영상에 ID/격자 테두리/로봇 위치를 표시한다."""
    result = frame.copy()
    for marker_id, corners in markers.items():
        pts = np.round(corners).astype(np.int32)
        cv2.polylines(result, [pts], True, (0, 200, 255), 2)
        center = tuple(np.round(corners.mean(axis=0)).astype(int))
        cv2.putText(result, f"ID {marker_id}", center, 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(result, f"ID {marker_id}", center,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    if board.last_polygon is not None and board.status != "missing":
        color = (0, 255, 0) if board.status in {"fresh", "manual"} else (0, 165, 255)
        cv2.polylines(result, [np.round(board.last_polygon).astype(np.int32)], True, color, 3)
        if board.last_H is not None:
            # 바둑판의 행/열 선을 역호모그래피로 원본 영상에 다시 투영.
            invH = np.linalg.inv(board.last_H)
            size = int(config["cell_pixels"])
            w, h = board.width - 1, board.height - 1
            segments=[[[[n*size,0]],[[n*size,h]]] for n in range(1,int(config['grid_cols']))]
            segments += [[[[0,n*size]],[[w,n*size]]] for n in range(1,int(config['grid_rows']))]
            if segments:
                pts=cv2.perspectiveTransform(np.asarray(segments,np.float32).reshape(-1,1,2),invH).reshape(-1,2,2)
                for points in pts:
                    cv2.line(result, tuple(np.round(points[0]).astype(int)),tuple(np.round(points[1]).astype(int)),color,1)

    if robot and robot["inside_board"]:
        u, v = map(int, robot["center_original_px"])
        cv2.circle(result, (u, v), 8, (255, 0, 255), -1)
        cv2.putText(result, f"ROBOT r={robot['row']} c={robot['col']}", (u + 12, v - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    cv2.putText(result, f"Board H: {board.status}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return result


def draw_rectified(warped: np.ndarray, map_reader: MapReader,
                   robot: Optional[dict], config: dict) -> np.ndarray:
    """펼친 영상 위에 5x5 경계, 색 코드, 로봇 좌표를 덧그린다."""
    result = warped.copy()
    size = int(config["cell_pixels"])
    for row in range(map_reader.rows):
        for col in range(map_reader.cols):
            x, y = col * size, row * size
            code = map_reader.terrain[row][col]
            label = COLOR_NAMES[code].replace("_OBSTACLE", "").replace("_PATH", "")
            label = label.replace("_GOAL", "").replace("_COIN", "")
            x1, y1, x2, y2 = cell_roi_bounds(row, col, config)
            cv2.rectangle(result, (x1, y1), (x2, y2), (120, 120, 120), 1)
            cv2.rectangle(result, (x, y), (x + size, y + size), (255, 255, 0), 2)
            # 가독성을 위해 글씨 뒤에 검은 배경선을 한 번 더 그린다.
            cv2.putText(result, label, (x + 6, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 3)
            cv2.putText(result, label, (x + 6, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 255), 1)
            cv2.putText(result, f"({row},{col})", (x + 6, y + size - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
            cv2.putText(result, f"({row},{col})", (x + 6, y + size - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    if robot and robot["inside_board"]:
        cx, cy = (int(round(v)) for v in robot["center_rectified_px"])
        angle = math.radians(robot["heading_deg_clockwise_from_up"])
        fx = cx + int(round(45 * math.sin(angle)))
        fy = cy - int(round(45 * math.cos(angle)))
        cv2.circle(result, (cx, cy), 12, (255, 0, 255), -1)
        cv2.arrowedLine(result, (cx, cy), (fx, fy), (255, 0, 255), 4, tipLength=0.4)

    lock = "LOCKED" if map_reader.locked else "READING"
    cv2.putText(result, lock, (8, 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 4)
    cv2.putText(result, lock, (8, 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2)
    return result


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


def read_one_frame(frame: np.ndarray, detector: MarkerDetector,
                   board: BoardTracker, map_reader: MapReader,
                   calibration: Optional[CameraCalibration], config: dict,
                   *, render: bool = True, visual_state: Optional[dict] = None
                   ) -> tuple[Optional[dict], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    한 프레임의 전체 파이프라인을 정확한 실행 순서로 묶은 함수.

    ① 카메라 왜곡 제거 → ② ArUco 검출 → ③ H 계산/갱신
    ④ 로봇 좌표 추정 → ⑤ 보정된 영상에서 색 인식/맵 업데이트
    ⑥ 시각화 이미지 생성
    """
    corrected = calibration.undistort(frame) if calibration is not None else frame
    required = None
    if config.get("observer_export"):
        required = [int(config["robot_marker_id"])]
        if board.manual_polygon is None and (board.last_H is None or board.frame_idx % 5 == 0):
            # Raw detection still scans every marker every frame. Once calibrated,
            # avoid expensive enhancement retries for occluded fixed markers except periodically.
            required += [int(x) for x in config["board_marker_ids"]]
    detector.robot_marker_id=int(config["robot_marker_id"])
    markers = detector.detect(corrected, required_ids=required) if required else detector.detect(corrected)
    board.geometry_locked = bool(map_reader.locked)
    H = board.update(markers)
    # The fixed-board pose changes only with geometry, calibration or settings.
    geo=config.get('robot_geometry_correction') or {}
    if getattr(board,'coherent',None) is not None and geo.get('enabled'):
        key=(board.status=='missing',None if H is None else H.tobytes(),
             None if calibration is None else (calibration.K.tobytes(),calibration.dist.tobytes(),calibration.width,calibration.height),
             corrected.shape[:2],json.dumps(geo,sort_keys=True),config.get('printed_board_width_cm'),config.get('printed_board_height_cm'))
        if getattr(board,'_geometry_pose_key',None)!=key:
            update_camera_geometry_correction(board,calibration,corrected.shape,config)
            board._geometry_pose_key=key
    else:
        update_camera_geometry_correction(board, calibration, corrected.shape, config)
    robot = locate_robot_multi(markers, H, config)
    # Optical flow has no decoded identity: export a separate diagnostic pose only.
    info=getattr(detector,"tracking_info",{})
    flow=info.get("optical_flow")
    if flow is not None and H is not None and board.status in {"fresh","manual","locked","cached_verified"}:
        relative=locate_robot({int(config["robot_marker_id"]):np.asarray(flow["corners"],dtype=np.float32)},H,config)
        if relative and relative.get("inside_board"):
            flow["relative_board_pose"]={k:relative[k] for k in ("x_cells","y_cells","heading_deg_clockwise_from_up")}

    rectified_image = None
    if H is not None and (render or (not map_reader.locked and board.status in {"fresh", "manual"})):
        rectified_image = board.warp(corrected, H)
        if board.status in {"fresh", "manual"}:
            map_reader.update(rectified_image, robot)
    if visual_state is not None:
        visual_state.update(corrected=corrected, markers=markers, H=H, rectified_image=rectified_image)
    if not render:
        return robot, None, None
    rectified = draw_rectified(rectified_image, map_reader, robot, config) if rectified_image is not None else None
    overlay = draw_overlay(corrected, markers, board, robot, config)
    return robot, overlay, rectified

def make_demo_image(config: dict, robot: bool) -> np.ndarray:
    """
    장비 없이 파이프라인을 점검하기 위한 가상 5x5 판을 직접 만든다.
    실제 LED/카메라 데이터와는 다르게 전체 셀에 색을 채운 이상적인 테스트 영상.
    """
    detector = MarkerDetector(config["aruco_dictionary"])
    rows, cols = int(config["grid_rows"]), int(config["grid_cols"])
    cell, left, top, marker_size = 130, 210, 175, 110
    canvas = np.full((top + rows * cell + 160, left + cols * cell + 160, 3), 230, dtype=np.uint8)
    target = [
        [RED_OBSTACLE, WHITE_PATH, WHITE_PATH, BLUE_COIN, GREEN_GOAL],
        [RED_OBSTACLE, WHITE_PATH, RED_OBSTACLE, WHITE_PATH, WHITE_PATH],
        [BLUE_COIN, WHITE_PATH, WHITE_PATH, WHITE_PATH, RED_OBSTACLE],
        [WHITE_PATH, RED_OBSTACLE, WHITE_PATH, BLUE_COIN, WHITE_PATH],
        [WHITE_PATH, WHITE_PATH, WHITE_PATH, RED_OBSTACLE, GREEN_GOAL],
    ]
    target = [[target[r % 5][c % 5] for c in range(cols)] for r in range(rows)]
    for r in range(rows):
        for c in range(cols):
            color = DRAW_COLORS_BGR[target[r][c]]
            x1, y1 = left + c * cell, top + r * cell
            cv2.rectangle(canvas, (x1, y1), (x1 + cell, y1 + cell), color, -1)
            cv2.rectangle(canvas, (x1, y1), (x1 + cell, y1 + cell), (25, 25, 25), 3)

    if config.get("board_corner_mode") == "printed_side_markers":
        board_width_cm = float(config.get("printed_board_width_cm", 82.0))
        board_height_cm = float(config.get("printed_board_height_cm", 82.0))
        layout = config.get(
            "printed_marker_centers_cm",
            [[-8.0, 6.0], [90.0, 6.0], [90.0, 76.0], [-8.0, 76.0]],
        )
        scale_x = cols * cell / board_width_cm
        scale_y = rows * cell / board_height_cm
        positions = [
            (
                int(round(left + float(x_cm) * scale_x - marker_size / 2)),
                int(round(top + float(y_cm) * scale_y - marker_size / 2)),
            )
            for x_cm, y_cm in layout
        ]
    else:
        # 옛 배치: 각 마커의 안쪽 모서리가 격자 모서리와 맞닿는다.
        positions = [
            (left - marker_size, top - marker_size),
            (left + cols * cell, top - marker_size),
            (left + cols * cell, top + rows * cell),
            (left - marker_size, top + rows * cell),
        ]
    for marker_id, (x, y) in zip(config["board_marker_ids"], positions):
        image = cv2.aruco.generateImageMarker(detector.dictionary, int(marker_id), marker_size)
        canvas[y:y + marker_size, x:x + marker_size] = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if robot:
        # 로봇은 0-index 기준 (row=2,col=1)에 놓아 테스트한다.
        cx = int(left + (min(1, cols - 1) + 0.5) * cell)
        cy = int(top + (min(2, rows - 1) + 0.5) * cell)
        size = 80
        image = cv2.aruco.generateImageMarker(detector.dictionary,
                                              int(config["robot_marker_id"]), size)
        canvas[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2] = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )
    return canvas


# ---------------------------------------------------------------------------
# 6. Tkinter 그래픽 인터페이스: 나머지 기능은 여기서 통합
# ---------------------------------------------------------------------------

class CvGameApp:
    """
    5x5 프로젝트의 사용자 인터페이스.

    영상처리용 별도 GUI 스레드를 만들지 않고 tkinter의 after() 이벤트 루프에서
    카메라를 1프레임씩 처리한다. 따라서 Tk 위젯을 다른 스레드에서 수정하는
    흔한 오류를 피하고, 버튼을 눌렀을 때 바로 상태를 갱신할 수 있다.

    역할 구분:
      - 외부 모듈 3개: 보정 / 마커 검출 / 투시변환(기하학)
      - 이 클래스: 영상 열기, 25칸 색 읽기, 로봇 상태, GUI, 결과 저장
    """

    def __init__(self, root: tk.Tk, config: dict, camera_index: int = 0, config_path=None):
        self.root = root
        self.config = config
        self.config_path = Path(config_path) if config_path else PROJECT_DIR / "config.json"
        self._last_frame = None
        self._last_preview_frame = None
        self._visual_state = {}
        self._preview_transform = None
        self._cv_fps = env_int("KKWAK_CV_FPS", 30, 15, 60)
        self._cv_preview_fps = env_int("KKWAK_CV_PREVIEW_FPS", 10, 5, 30)
        self._cv_profile_enabled = os.environ.get("KKWAK_CV_PROFILE") == "1"
        self._cv_profile = None
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.root.title(f"꽥꽥이 스튜디오 | CVgame · {config['grid_rows']}×{config['grid_cols']} 맵 인식")
        self.root.geometry("1420x940")
        self.root.minsize(1120, 800)

        # 분석 객체를 최초 1회 생성하고, 입력 소스가 바뀌면 상태를 적절히 초기화한다.
        self.detector = MarkerDetector(config["aruco_dictionary"])
        self.board = BoardTracker(config)
        self.reader = MapReader(config)
        self.collected_blue_cells: set[tuple[int, int]] = set()
        self._blue_candidate: Optional[tuple[int, int]] = None
        self._blue_candidate_frames = 0
        self.calibration: Optional[CameraCalibration] = None
        self.calibration_path: Optional[Path] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.after_id: Optional[str] = None
        self._capture_source: Optional[int | str] = None
        self._capture_failure_count = 0
        self.frame_index = -1
        self.robot: Optional[dict] = None
        self.overlay: Optional[np.ndarray] = None
        self.rectified: Optional[np.ndarray] = None
        self.output_dir = PROJECT_DIR / "output"
        self._lens_calibration_process: Optional[subprocess.Popen] = None
        self._lens_calibration_resume_source: Optional[int] = None
        self._lens_calibration_output: Optional[Path] = None

        # Label이 표시하는 이미지 객체를 보존해야 PhotoImage가 GC에 지워지지 않는다.
        self._camera_photo: Optional[ImageTk.PhotoImage] = None
        self._rectified_photo: Optional[ImageTk.PhotoImage] = None

        # tkinter StringVar는 GUI에 보이는 설명과 내부 상태를 자동 연결한다.
        self.camera_var = tk.StringVar(value=str(camera_index))
        self.status_var = tk.StringVar(value="대기: 카메라 시작 / 이미지 열기 / 데모 실행")
        self.calib_var = tk.StringVar(value="렌즈 보정 OFF: 내 카메라의 보정 JSON만 불러오세요.")
        self.board_var = tk.StringVar(value="호모그래피: missing")
        self.robot_var = tk.StringVar(value="로봇: 검출되지 않음")
        self.collection_var = tk.StringVar(value="파랑 수집: 0 / 0  |  남은 파랑: 0")
        self.path_var = tk.StringVar(value=f"저장 경로: {self.output_dir}")
        geometry = config.get("robot_geometry_correction") or {}
        self.camera_height_var = tk.StringVar(
            value="" if geometry.get("camera_height_cm") is None
            else str(geometry.get("camera_height_cm"))
        )
        self.marker_height_var = tk.StringVar(
            value="" if geometry.get("marker_height_cm") is None
            else str(geometry.get("marker_height_cm"))
        )
        self.camera_angle_var = tk.StringVar(
            value=str(geometry.get("angle_from_vertical_deg", 47.5))
        )
        self.camera_azimuth_var = tk.StringVar(
            value=str(geometry.get("camera_azimuth_deg", 180.0))
        )
        self.cell_width_cm_var = tk.StringVar(
            value=str(geometry.get("cell_width_cm", 14.0))
        )
        self.cell_height_cm_var = tk.StringVar(
            value=str(geometry.get("cell_height_cm", 14.0))
        )
        self.marker_centered_var = tk.BooleanVar(
            value=bool(geometry.get("marker_centered", True))
        )
        self.marker_forward_offset_var = tk.StringVar(
            value=str(geometry.get("marker_forward_offset_cm", 0.0))
        )
        self.marker_right_offset_var = tk.StringVar(
            value=str(geometry.get("marker_right_offset_cm", 0.0))
        )
        self.geometry_status_var = tk.StringVar(
            value="중심보정 ON: 자세 계산 대기"
            if geometry.get("enabled", False) else "중심보정 OFF"
        )
        self._build_gui()
        self._refresh_matrix()
        self._try_load_default_calibration()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_gui(self) -> None:
        """상단 도구모음과 하단 3개 영역(카메라/정면 맵/행렬)을 배치한다."""
        style=ttk.Style(self.root)
        if 'clam' in style.theme_names():style.theme_use('clam')
        style.configure('TFrame',background='#eef2f7')
        style.configure('TLabel',background='#eef2f7',foreground='#26384a',font=('Malgun Gothic',10))
        style.configure('TLabelframe',background='#eef2f7',bordercolor='#c7d5e4',relief='solid')
        style.configure('TLabelframe.Label',background='#eef2f7',foreground='#213d53',font=('Malgun Gothic',10,'bold'))
        style.configure('TButton',font=('Malgun Gothic',9),padding=(7,4))
        self.root.configure(background='#eef2f7')
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        header=tk.Frame(outer,bg='#17354a',padx=14,pady=9)
        header.pack(fill='x',pady=(0,8))
        tk.Label(header,text='CVgame  /  맵 인식 및 보정',font=('Malgun Gothic',15,'bold'),bg='#17354a',fg='white').pack(side='left')
        tk.Label(header,text='좌표계 검증  ·  실시간 관측  ·  5×5',font=('Malgun Gothic',10),bg='#17354a',fg='#b9d9e7').pack(side='right')
        # 첫 줄: 카메라 관련 제어. 카메라 번호는 Windows USB카메라에 따라 0/1/2.
        bar1 = ttk.Frame(outer)
        bar1.pack(fill="x", pady=(0, 6))
        ttk.Label(bar1, text="카메라 번호:").pack(side="left")
        ttk.Entry(bar1, textvariable=self.camera_var, width=4).pack(side="left", padx=(4, 10))
        ttk.Button(bar1, text="카메라 시작", command=self.start_camera).pack(side="left", padx=2)
        ttk.Button(bar1, text="영상 열기", command=self.open_video).pack(side="left", padx=2)
        ttk.Button(bar1, text="사진 열기", command=self.open_image).pack(side="left", padx=2)
        ttk.Button(bar1, text="입력 중지", command=self.stop_source).pack(side="left", padx=2)
        ttk.Button(bar1, text="데모 테스트", command=self.show_demo).pack(side="left", padx=2)
        ttk.Button(bar1, text="보정 JSON 불러오기", command=self.load_calibration).pack(side="left", padx=12)
        ttk.Button(
            bar1,
            text="렌즈 보정 시작 (9×7, 25mm)",
            command=self.start_lens_calibration,
        ).pack(side="left", padx=2)

        # 둘째 줄: 색상맵의 잠금/불러오기/저장. 실시간 로봇 추적과 맵 고정은 독립.
        bar2 = ttk.Frame(outer)
        bar2.pack(fill="x", pady=(0, 8))
        self.lock_button = ttk.Button(bar2, text="맵 잠금", command=self.toggle_lock)
        self.lock_button.pack(side="left", padx=2)
        ttk.Button(bar2, text="맵 초기화", command=self.reset_map).pack(side="left", padx=2)
        ttk.Button(bar2, text="기존 맵 불러오기", command=self.load_map).pack(side="left", padx=2)
        ttk.Button(bar2, text="결과 저장", command=self.save_results).pack(side="left", padx=2)
        ttk.Button(bar2, text="저장 폴더 변경", command=self.change_output_dir).pack(side="left", padx=2)
        ttk.Label(bar2, textvariable=self.calib_var, foreground="#376D83").pack(side="left", padx=12)

        bar3 = ttk.Frame(outer)
        bar3.pack(fill="x", pady=(0, 6))
        ttk.Button(bar3, text="맵 영역 4점 지정", command=self.begin_corner_selection).pack(side="left", padx=2)
        ttk.Button(bar3, text="선택 취소", command=self.cancel_corner_selection).pack(side="left", padx=2)
        ttk.Button(bar3, text="마커 자동 모드", command=self.use_marker_mode).pack(side="left", padx=2)
        ttk.Button(bar3, text="마커 배치 설정", command=self.edit_marker_setup).pack(side="left", padx=2)
        ttk.Button(bar3, text="정밀 보정 설정", command=self.edit_homography_profile).pack(side="left", padx=2)
        ttk.Button(bar3, text="렌즈 보정 끄기", command=self.disable_calibration).pack(side="left", padx=2)
        ttk.Label(bar3, text="4점: 좌상 → 우상 → 우하 → 좌하").pack(side="left", padx=10)

        # 실제 높이 기반 로봇 중심 보정. Enter/포커스 이동 또는 적용 버튼으로
        # 현재 프레임부터 즉시 반영하고 config_5x5.json에도 저장한다.
        bar4 = ttk.LabelFrame(outer, text="로봇 실제 중심 자동 보정 (cm)", padding=(5, 3))
        bar4.pack(fill="x", pady=(0, 6))
        geometry_fields = [
            ("카메라 높이", self.camera_height_var),
            ("ArUco 높이", self.marker_height_var),
            ("색상칸 가로", self.cell_width_cm_var),
            ("색상칸 세로", self.cell_height_cm_var),
        ]
        geometry_entries = []
        for label_text, variable in geometry_fields:
            ttk.Label(bar4, text=label_text).pack(side="left", padx=(5, 2))
            entry = ttk.Entry(bar4, textvariable=variable, width=6)
            entry.pack(side="left", padx=(0, 4))
            geometry_entries.append(entry)
        ttk.Checkbutton(
            bar4,
            text="ArUco가 중심 바로 위",
            variable=self.marker_centered_var,
            command=lambda: self.apply_geometry_settings(show_errors=False),
        ).pack(side="left", padx=5)
        ttk.Label(bar4, text="앞 오프셋").pack(side="left", padx=(5, 2))
        forward_entry = ttk.Entry(
            bar4, textvariable=self.marker_forward_offset_var, width=5
        )
        forward_entry.pack(side="left", padx=(0, 4))
        ttk.Label(bar4, text="오른쪽 오프셋").pack(side="left", padx=(5, 2))
        right_entry = ttk.Entry(
            bar4, textvariable=self.marker_right_offset_var, width=5
        )
        right_entry.pack(side="left", padx=(0, 4))
        geometry_entries.extend([forward_entry, right_entry])
        for entry in geometry_entries:
            entry.bind(
                "<Return>",
                lambda _event: self.apply_geometry_settings(show_errors=True),
            )
            entry.bind(
                "<FocusOut>",
                lambda _event: self.apply_geometry_settings(show_errors=False),
            )
        ttk.Button(
            bar4, text="자동 자세(PnP) 적용",
            command=lambda: self.apply_geometry_settings(show_errors=True),
        ).pack(side="left", padx=6)
        ttk.Button(bar4, text="보정 끄기", command=self.disable_geometry_correction).pack(
            side="left", padx=2
        )
        ttk.Label(
            bar4, textvariable=self.geometry_status_var, foreground="#7A3E00"
        ).pack(side="left", padx=8)

        # 팀 공유 기하식: 카메라가 보드 중심을 바라본다는 조건에서
        # 수직 기준 각도와 카메라가 놓인 방향으로 직하점 C를 계산한다.
        bar5 = ttk.LabelFrame(outer, text="카메라 각도 기반 로봇 높이·시차 보정", padding=(5, 3))
        bar5.pack(fill="x", pady=(0, 6))
        ttk.Label(bar5, text="수직 기준 각도°").pack(side="left", padx=(5, 2))
        ttk.Entry(bar5, textvariable=self.camera_angle_var, width=6).pack(
            side="left", padx=(0, 6)
        )
        ttk.Label(bar5, text="카메라 방향°").pack(side="left", padx=(5, 2))
        ttk.Entry(bar5, textvariable=self.camera_azimuth_var, width=6).pack(
            side="left", padx=(0, 6)
        )
        ttk.Label(
            bar5,
            text="방향: 위=0  오른쪽=90  아래(4행 바깥)=180  왼쪽=270",
        ).pack(side="left", padx=6)
        ttk.Button(
            bar5,
            text="각도·높이 보정 적용",
            command=lambda: self.apply_angle_height_settings(show_errors=True),
        ).pack(side="left", padx=8)
        ttk.Label(
            bar5,
            text="※ 높이는 대각선 거리가 아니라 바닥까지의 수직 거리",
            foreground="#8A3A20",
        ).pack(side="left", padx=6)

        # 각 영역은 ttk.LabelFrame로 구분; 별도의 OpenCV imshow 창 없이 한 화면에 표시.
        panels = ttk.Frame(outer)
        panels.pack(fill="both", expand=True)
        panels.columnconfigure(0, weight=5)
        panels.columnconfigure(1, weight=4)
        panels.columnconfigure(2, weight=3)
        panels.rowconfigure(0, weight=1)

        camera_box = ttk.LabelFrame(panels, text="1. 원본 영상 + ArUco 검출")
        camera_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.camera_label = tk.Label(camera_box, text="카메라/이미지 입력 대기",
                                     bg="#1B222B", fg="white", font=("Arial", 12))
        self.camera_label.pack(fill="both", expand=True, padx=6, pady=6)
        self.camera_label.bind("<Button-1>", self.on_corner_click)
        self.root.bind("<Escape>", lambda event: self.cancel_corner_selection())

        rectified_box = ttk.LabelFrame(panels, text="2. 호모그래피 정면 보정")
        rectified_box.grid(row=0, column=1, sticky="nsew", padx=6)
        self.rectified_label = tk.Label(rectified_box, text="모서리 마커 4개 필요",
                                        bg="#1B222B", fg="white", font=("Arial", 12))
        self.rectified_label.pack(fill="both", expand=True, padx=6, pady=6)

        matrix_box = ttk.LabelFrame(panels, text=f"3. {self.reader.rows}×{self.reader.cols} 색상 행렬")
        matrix_box.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        ttk.Label(matrix_box, text="행(row): 위→아래 / 열(col): 왼쪽→오른쪽",
                  justify="center").pack(pady=(10, 3))
        matrix_area = ttk.Frame(matrix_box)
        matrix_area.pack(padx=6, pady=8, fill="x")
        self.cells: list[list[tk.Label]] = []
        for r in range(self.reader.rows):
            row_widgets: list[tk.Label] = []
            matrix_area.rowconfigure(r, weight=1)
            for c in range(self.reader.cols):
                matrix_area.columnconfigure(c, weight=1)
                cell_label = tk.Label(matrix_area, text="?", bg="#777777", fg="white",
                                      relief="ridge", borderwidth=2,
                                      font=("Consolas", 12, "bold"),
                                      height=2, width=3)
                cell_label.grid(row=r, column=c, padx=2, pady=2, sticky="nsew")
                row_widgets.append(cell_label)
            self.cells.append(row_widgets)

        ttk.Label(matrix_box, text="-1 미분류  |  0 OFF  |  1 빨강(장애물)\n"
                                     "2 흰색(경로)  |  3 초록(도착)  |  4 파랑(코인)",
                  justify="center").pack(pady=6)
        ttk.Label(matrix_box, textvariable=self.board_var, font=("Arial", 10)).pack(pady=5)
        ttk.Label(matrix_box, textvariable=self.robot_var,
                  font=("Arial", 10, "bold"), wraplength=300).pack(pady=5)
        ttk.Label(matrix_box, textvariable=self.collection_var,
                  foreground="#175AA8", font=("Arial", 11, "bold")).pack(pady=4)
        ttk.Label(matrix_box, text="숫자 행렬 (row-major)").pack(pady=(10, 0))
        self.matrix_text = tk.Text(matrix_box, height=6, width=26, wrap="none",
                                   font=("Consolas", 11), state="disabled")
        self.matrix_text.pack(fill="x", padx=9, pady=5)

        # 아래 상태 표시줄. 보정 경고 및 저장 경로를 계속 보여준다.
        ttk.Separator(outer).pack(fill="x", pady=(7, 3))
        ttk.Label(outer, textvariable=self.status_var, foreground="#116B58").pack(anchor="w")
        ttk.Label(outer, textvariable=self.path_var).pack(anchor="w")

    def _reset_source(self):
        """새 입력에는 새 좌표계·색상맵을 사용한다. 데모 잠금도 해제한다."""
        self._reset_geometry()
        self.reader = MapReader(self.config)
        self._reset_blue_collection()
        self._last_frame = None
        self._last_preview_frame = None
        self._visual_state = {}
        self._last_live_gui = -1e9
        self._cv_profile = None
        self.frame_index = -1
        self.overlay = None
        self._preview_transform = None
        self._sync_lock_button()
        self._refresh_matrix()

    def _reset_blue_collection(self) -> None:
        self.collected_blue_cells = set()
        self._blue_candidate = None
        self._blue_candidate_frames = 0

    def _update_blue_collection(self) -> None:
        """Confirm a robot-on-blue observation and persist it for the policy."""
        if not hasattr(self, "collected_blue_cells"):
            self._reset_blue_collection()
        if (
            not self.reader.locked
            or self.robot is None
            or not self.robot.get("inside_board", False)
        ):
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            return
        cell = (int(self.robot["row"]), int(self.robot["col"]))
        if not terrain_cell_is_valid(self.reader.terrain, cell):
            # ArUco can briefly jump outside the board at an edge or during a
            # homography refresh. Treat that frame as unusable, not fatal.
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            return
        if (
            cell in self.collected_blue_cells
            or self.reader.terrain[cell[0]][cell[1]] != BLUE_COIN
        ):
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            return
        if cell == self._blue_candidate:
            self._blue_candidate_frames += 1
        else:
            self._blue_candidate = cell
            self._blue_candidate_frames = 1
        required = max(1, int(self.config.get("blue_collection_confirm_frames", 2)))
        if self._blue_candidate_frames >= required:
            self.collected_blue_cells.add(cell)
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            self.status_var.set(f"파랑 수집 완료: ({cell[0]}, {cell[1]})")

    def _save_config_without_runtime_pose(self) -> None:
        """Persist user settings without transient per-frame PnP values."""
        saved = json.loads(json.dumps(self.config))
        for key in list(saved):
            if key.startswith("_"):
                saved.pop(key, None)
        # This value is regenerated from the live camera pose every frame.
        saved["robot_height_correction"] = {"enabled": False}
        save_json(self.config_path, saved)

    def apply_geometry_settings(self, *, show_errors: bool = True) -> bool:
        """Apply height/size entries immediately and persist them."""
        try:
            camera_height = float(self.camera_height_var.get().strip())
            marker_height = float(self.marker_height_var.get().strip())
            cell_width = float(self.cell_width_cm_var.get().strip())
            cell_height = float(self.cell_height_cm_var.get().strip())
            forward_offset = float(self.marker_forward_offset_var.get().strip() or "0")
            right_offset = float(self.marker_right_offset_var.get().strip() or "0")
            values = [camera_height, marker_height, cell_width, cell_height,
                      forward_offset, right_offset]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("모든 값은 유한한 숫자여야 합니다.")
            if camera_height <= 0.0:
                raise ValueError("카메라 렌즈 중심 높이는 0보다 커야 합니다.")
            if marker_height < 0.0 or marker_height >= camera_height:
                raise ValueError("ArUco 중심 높이는 0 이상이고 카메라 높이보다 낮아야 합니다.")
            if cell_width <= 0.0 or cell_height <= 0.0:
                raise ValueError("칸 가로·세로 크기는 0보다 커야 합니다.")

            # 제공된 PDF의 기준 치수(색상칸 14 cm, 전체 82 cm)를 사용한다.
            # 인쇄 크기가 달라졌다면 입력한 칸 크기 비율대로 전체 배치와
            # 측면 ArUco 좌표를 함께 스케일한다.
            scale_x = cell_width / 14.0
            scale_y = cell_height / 14.0
            board_width = 82.0 * scale_x
            board_height = 82.0 * scale_y
            self.config["board_corner_mode"] = "printed_side_markers"
            self.config["printed_board_width_cm"] = board_width
            self.config["printed_board_height_cm"] = board_height
            self.config["printed_marker_centers_cm"] = [
                [-8.0 * scale_x, 6.0 * scale_y],
                [90.0 * scale_x, 6.0 * scale_y],
                [90.0 * scale_x, 76.0 * scale_y],
                [-8.0 * scale_x, 76.0 * scale_y],
            ]
            self.config["robot_geometry_correction"] = {
                "enabled": True,
                "pose_source": "solvepnp",
                "camera_height_cm": camera_height,
                "marker_height_cm": marker_height,
                "angle_from_vertical_deg": float(
                    self.config.get("robot_geometry_correction", {}).get(
                        "angle_from_vertical_deg", 47.5
                    )
                ),
                "camera_azimuth_deg": float(
                    self.config.get("robot_geometry_correction", {}).get(
                        "camera_azimuth_deg", 180.0
                    )
                ),
                "cell_width_cm": cell_width,
                "cell_height_cm": cell_height,
                "marker_centered": bool(self.marker_centered_var.get()),
                "marker_forward_offset_cm": forward_offset,
                "marker_right_offset_cm": right_offset,
            }
            self.config["robot_height_correction"] = {
                "enabled": False, "mode": "waiting_for_camera_pose"
            }
            self.config.pop("_geometry_camera_floor_xy_cells", None)
            self._save_config_without_runtime_pose()
            self._reset_geometry()
            self.reader = MapReader(self.config)
            self._reset_blue_collection()
            self._sync_lock_button()
            self._refresh_matrix()
            self.geometry_status_var.set("중심보정 ON: 카메라 자세 계산 대기")
            self.status_var.set(
                "로봇 중심 보정값 저장 완료. 자동 마커 경계와 다음 프레임부터 즉시 적용합니다."
            )
            if self._last_frame is not None and not self._selecting_corners:
                self._process_frame(self._last_frame)
            return True
        except (ValueError, OSError) as exc:
            if show_errors:
                messagebox.showerror("로봇 중심 보정 입력 오류", str(exc))
            return False

    def apply_angle_height_settings(self, *, show_errors: bool = True) -> bool:
        """Apply the team's angle-based parallax model independently of PnP."""
        try:
            camera_height = float(self.camera_height_var.get().strip())
            marker_height = float(self.marker_height_var.get().strip())
            cell_width = float(self.cell_width_cm_var.get().strip())
            cell_height = float(self.cell_height_cm_var.get().strip())
            angle = float(self.camera_angle_var.get().strip())
            azimuth = float(self.camera_azimuth_var.get().strip())
            forward_offset = float(self.marker_forward_offset_var.get().strip() or "0")
            right_offset = float(self.marker_right_offset_var.get().strip() or "0")
            values = (
                camera_height, marker_height, cell_width, cell_height,
                angle, azimuth, forward_offset, right_offset,
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError("모든 값은 유한한 숫자여야 합니다.")
            if marker_height < 0.0 or marker_height >= camera_height:
                raise ValueError("ArUco 높이는 0 이상이고 카메라 수직 높이보다 낮아야 합니다.")
            camera_floor = camera_floor_from_angle(
                camera_height_cm=camera_height,
                angle_from_vertical_deg=angle,
                camera_azimuth_deg=azimuth,
                cell_width_cm=cell_width,
                cell_height_cm=cell_height,
                grid_cols=int(self.config["grid_cols"]),
                grid_rows=int(self.config["grid_rows"]),
            )

            # Keep the printed marker layout metrically consistent with the
            # user's measured cell size, exactly as the automatic PnP mode.
            scale_x = cell_width / 14.0
            scale_y = cell_height / 14.0
            self.config["board_corner_mode"] = "printed_side_markers"
            self.config["printed_board_width_cm"] = 82.0 * scale_x
            self.config["printed_board_height_cm"] = 82.0 * scale_y
            self.config["printed_marker_centers_cm"] = [
                [-8.0 * scale_x, 6.0 * scale_y],
                [90.0 * scale_x, 6.0 * scale_y],
                [90.0 * scale_x, 76.0 * scale_y],
                [-8.0 * scale_x, 76.0 * scale_y],
            ]
            self.config["robot_geometry_correction"] = {
                "enabled": True,
                "pose_source": "manual_angle",
                "camera_height_cm": camera_height,
                "marker_height_cm": marker_height,
                "angle_from_vertical_deg": angle,
                "camera_azimuth_deg": azimuth % 360.0,
                "cell_width_cm": cell_width,
                "cell_height_cm": cell_height,
                "marker_centered": bool(self.marker_centered_var.get()),
                "marker_forward_offset_cm": forward_offset,
                "marker_right_offset_cm": right_offset,
            }
            self.config["robot_height_correction"] = {
                "enabled": True,
                "mode": "geometry",
                "pose_source": "manual_angle",
                "camera_height_cm": camera_height,
                "robot_marker_height_cm": marker_height,
                "camera_floor_xy_cells": list(camera_floor),
                "estimated_camera_height_cm": camera_height,
                "angle_from_vertical_deg": angle,
                "camera_azimuth_deg": azimuth % 360.0,
            }
            self.config.pop("_geometry_camera_floor_xy_cells", None)
            self._save_config_without_runtime_pose()
            self._reset_geometry()
            self.reader = MapReader(self.config)
            self._reset_blue_collection()
            self._sync_lock_button()
            self._refresh_matrix()
            self.geometry_status_var.set(
                f"각도·높이 보정 ON | 수직 {angle:.1f}° | 방향 {azimuth % 360.0:.1f}°"
            )
            self.status_var.set(
                "각도 기반 시차 보정 저장 완료: "
                f"카메라 직하점=({camera_floor[0]:.2f}, {camera_floor[1]:.2f})칸"
            )
            if self._last_frame is not None and not self._selecting_corners:
                self._process_frame(self._last_frame)
            return True
        except (ValueError, OSError, KeyError) as exc:
            if show_errors:
                messagebox.showerror("각도·높이 보정 입력 오류", str(exc))
            return False

    def disable_geometry_correction(self) -> None:
        geometry = dict(self.config.get("robot_geometry_correction") or {})
        geometry["enabled"] = False
        self.config["robot_geometry_correction"] = geometry
        self.config["robot_height_correction"] = {"enabled": False}
        self.config.pop("_geometry_camera_floor_xy_cells", None)
        try:
            self._save_config_without_runtime_pose()
        except OSError as exc:
            messagebox.showerror("설정 저장 실패", str(exc))
            return
        self.geometry_status_var.set("중심보정 OFF")
        self.status_var.set("로봇 실제 중심 높이 보정을 껐습니다.")
        if self._last_frame is not None and not self._selecting_corners:
            self._process_frame(self._last_frame)

    def disable_calibration(self):
        self.calibration = None
        self.calibration_path = None
        self.calib_var.set("렌즈 보정 OFF")
        self._reset_geometry()
        self.reset_map()
        self.status_var.set("렌즈 보정 해제: 맵 좌표와 색을 다시 읽습니다.")

    def begin_corner_selection(self):
        if self.overlay is None or self._last_frame is None:
            messagebox.showinfo("입력 필요", "먼저 카메라를 시작하거나 사진을 여세요.")
            return
        self._selecting_corners = True
        self._selection_points = []
        self._selection_overlay = self.overlay.copy()
        # Corner selection must refer to the exact raw frame shown in the GUI.
        if getattr(self, "_last_preview_frame", None) is not None:
            self._last_frame = self._last_preview_frame
        self.board_var.set("맵 영역 선택 중: 관측 일시 정지")
        self.robot_var.set("4점 선택 완료 후 추적을 재개합니다.")
        self.status_var.set("서보 전원 OFF · 실제 격자의 좌상 → 우상 → 우하 → 좌하 모서리. ESC: 취소")

    def cancel_corner_selection(self):
        if not self._selecting_corners:
            return
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        if self._last_frame is not None:
            self._process_frame(self._last_frame)
        self.status_var.set("영역 선택 취소: 기존 보정으로 돌아갑니다.")

    def on_corner_click(self, event):
        if not self._selecting_corners or self._preview_transform is None:
            return
        displayed, original = self._preview_transform
        point = preview_to_frame(event.x, event.y,
            (self.camera_label.winfo_width(), self.camera_label.winfo_height()),
            displayed, original)
        if point is None:
            return
        self._selection_points.append(point)
        preview = self._selection_overlay.copy()
        for i, (x, y) in enumerate(self._selection_points):
            xy = (int(x), int(y))
            cv2.circle(preview, xy, 7, (255, 0, 255), -1)
            cv2.putText(preview, str(i+1), (xy[0]+10, xy[1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        self._set_preview(self.camera_label, preview, "camera")
        if len(self._selection_points) < 4:
            self.status_var.set(f"{len(self._selection_points)}/4점 선택. 다음 모서리를 클릭하세요. ESC: 취소")
            return
        try:
            self.board.set_manual_polygon(self._selection_points)
        except ValueError as exc:
            self._selection_points = []
            self._set_preview(self.camera_label, self._selection_overlay, "camera")
            messagebox.showerror("영역 선택 오류", str(exc))
            return
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.reader = MapReader(self.config)
        self._reset_blue_collection()
        self._sync_lock_button()
        self._process_frame(self._last_frame)
        self.status_var.set("4점 보정 완료. 실제 격자와 청록색 선이 맞는지 확인하세요. 카메라 이동 시 다시 지정하세요.")

    def use_marker_mode(self):
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.board.clear_manual_polygon()
        self.reset_map()
        if self.config.get("board_corner_mode") == "printed_side_markers":
            self.status_var.set(
                "자동 마커 모드: 제공된 A0 PDF의 측면 ArUco 위치로 실제 5×5 경계를 계산합니다."
            )
        else:
            self.status_var.set("자동 마커 모드: 설정된 4개 마커 배치를 사용합니다.")

    def edit_homography_profile(self):
        """Explicit measured layout, never infer real board dimensions from pixels."""
        dialog=tk.Toplevel(self.root);dialog.title('정밀 호모그래피 보정');dialog.transient(self.root);dialog.grab_set()
        modes={'인쇄맵 측면 마커 중심':'printed_side_markers','격자 모서리에 붙인 마커':'inner_corner','마커 중심이 격자 모서리':'marker_center','실측 마커 코너 16개':'measured_corners'}
        reverse={v:k for k,v in modes.items()};mode=tk.StringVar(value=reverse.get(self.config.get('board_corner_mode'),'인쇄맵 측면 마커 중심'))
        width=tk.StringVar(value=str(self.config.get('printed_board_width_cm',82)))
        height=tk.StringVar(value=str(self.config.get('printed_board_height_cm',82)))
        centers=tk.StringVar(value=json.dumps(self.config.get('printed_marker_centers_cm',[[-8,6],[90,6],[90,76],[-8,76]])))
        corners=tk.StringVar(value=json.dumps(self.config.get('measured_marker_corners_cm',{})))
        hidden=tk.StringVar(value=str(self.config.get('homography_all_hidden_limit_s',2)))
        ttk.Label(dialog,text='서보 전원을 끄고 보정하세요. 실제 LED 격자의 경계와 마커 위치를 사용합니다.',wraplength=550).grid(row=0,column=0,columnspan=2,padx=14,pady=12,sticky='w')
        ttk.Label(dialog,text='마커 배치 방식').grid(row=1,column=0,padx=12,sticky='w')
        ttk.Combobox(dialog,textvariable=mode,values=list(modes),state='readonly',width=32).grid(row=1,column=1,sticky='ew',padx=12)
        for r,(label,var) in enumerate([('격자 전체 가로(cm)',width),('격자 전체 세로(cm)',height),('마커 중심 4개 (cm JSON)',centers),('실측 코너 16개 (JSON)',corners),('전부 가려짐 허용(초)',hidden)],2):
            ttk.Label(dialog,text=label).grid(row=r,column=0,padx=12,pady=5,sticky='w');ttk.Entry(dialog,textvariable=var,width=48).grid(row=r,column=1,padx=12,pady=5,sticky='ew')
        ttk.Label(dialog,text='좌표 원점은 실제 격자 좌상단, 오른쪽 +X / 아래 +Y. 마커 중심은 설정된 ID 순서. 실측 코너는 ID별 ArUco 디코딩 순서 4점. 0초는 고정 카메라 전제의 무제한 가림 허용이므로 주의.',wraplength=540).grid(row=7,column=0,columnspan=2,padx=14,pady=8,sticky='w')
        def apply():
            try:
                updated=json.loads(json.dumps(self.config)); m=modes[mode.get()];w,h=float(width.get()),float(height.get());limit=float(hidden.get())
                if not all(np.isfinite([w,h,limit])) or min(w,h)<=0 or not 0<=limit<=60:raise ValueError('크기와 가림 제한을 확인하세요.')
                pos=np.asarray(json.loads(centers.get()),float)
                if pos.shape!=(4,2) or not np.isfinite(pos).all():raise ValueError('마커 중심 4개의 X,Y 좌표가 필요합니다.')
                data=json.loads(corners.get())
                if m=='measured_corners':
                    for i in updated['board_marker_ids']:
                        a=np.asarray(data[str(i)],np.float32)
                        if a.shape!=(4,2) or not np.isfinite(a).all() or not cv2.isContourConvex(a) or cv2.contourArea(a,oriented=True)<=0:raise ValueError('ID별 실측 코너 4개와 순서를 확인하세요.')
                geo=updated.get('robot_geometry_correction',{})
                expected=(float(geo.get('cell_width_cm',14))*updated['grid_cols'],float(geo.get('cell_height_cm',14))*updated['grid_rows'])
                if m in ('printed_side_markers','measured_corners') and max(abs(w-expected[0]),abs(h-expected[1]))>1:
                    if not messagebox.askyesno('규격 차이 확인',f'격자 {w:g}×{h:g}cm, 셀 간격 기준 {expected[0]:g}×{expected[1]:g}cm입니다. 실제 격자 경계와 셀 간격을 확인했나요?',parent=dialog):return
                updated.update(board_corner_mode=m,printed_board_width_cm=w,printed_board_height_cm=h,printed_marker_centers_cm=pos.tolist(),measured_marker_corners_cm=data,studio_homography=True,homography_all_hidden_limit_s=limit)
                self.config=updated;self._save_config_without_runtime_pose();self._reset_geometry();self.reset_map();dialog.destroy()
            except (ValueError,KeyError,TypeError,OSError,cv2.error) as e:messagebox.showerror('설정 오류',str(e),parent=dialog)
        ttk.Button(dialog,text='실측 규격 적용 및 재보정',command=apply).grid(row=8,column=0,columnspan=2,pady=12)

    def edit_marker_setup(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("맵 모서리 마커 배치")
        dialog.transient(self.root)
        dialog.grab_set()
        variables = [tk.StringVar(value=str(i)) for i in self.config["board_marker_ids"]]
        robot = tk.StringVar(value=str(self.config["robot_marker_id"]))
        for row, (name, var) in enumerate(zip(["좌상", "우상", "우하", "좌하", "로봇"], variables+[robot])):
            ttk.Label(dialog, text=name+" ID").grid(row=row, column=0, padx=12, pady=5)
            ttk.Entry(dialog, textvariable=var, width=8).grid(row=row, column=1, padx=12, pady=5)
        def sort_by_camera():
            try:
                if self._last_frame is None:
                    raise ValueError("먼저 카메라를 시작하거나 사진을 여세요.")
                frame = self.calibration.undistort(self._last_frame) if self.calibration else self._last_frame
                ids = [int(v.get()) for v in variables]
                ordered = order_marker_ids(self.detector.detect(frame), ids)
                for v, marker_id in zip(variables, ordered):
                    v.set(str(marker_id))
            except (ValueError, cv2.error) as exc:
                messagebox.showerror("자동 정렬 실패", str(exc), parent=dialog)
        def apply():
            try:
                ids = [int(v.get()) for v in variables]
                rid = int(robot.get())
                maximum = int(self.detector.dictionary.bytesList.shape[0])
                if len(set(ids+[rid])) != 5 or any(i < 0 or i >= maximum for i in ids+[rid]):
                    raise ValueError(f"마커 ID는 0~{maximum-1} 사이의 서로 다른 값이어야 합니다.")
                updated = json.loads(json.dumps(self.config))
                updated["board_marker_ids"] = ids
                updated["robot_marker_id"] = rid
                self.config = updated
                self._save_config_without_runtime_pose()
                self._reset_geometry()
                self.reset_map()
                self.status_var.set("마커 배치 저장 완료: " + str(ids) + " (좌상, 우상, 우하, 좌하)")
                dialog.destroy()
            except (ValueError, OSError) as exc:
                messagebox.showerror("설정 저장 실패", str(exc), parent=dialog)
        ttk.Button(dialog, text="화면 기준 자동 정렬", command=sort_by_camera).grid(row=5, column=0, columnspan=2, padx=10, pady=7)
        ttk.Label(
            dialog,
            text="제공된 Demo/Expert PDF 기준: 0 좌상, 1 우상, 2 우하, 3 좌하.\n"
                 "수동 4점 지정은 자동 경계가 실패할 때만 사용하세요."
        ).grid(row=6, column=0, columnspan=2, padx=12, pady=7)
        ttk.Button(dialog, text="적용·저장", command=apply).grid(row=7, column=0, columnspan=2, pady=10)

    def start_lens_calibration(self) -> None:
        """Release CVgame's camera and launch the guided lens calibration."""
        if (
            self._lens_calibration_process is not None
            and self._lens_calibration_process.poll() is None
        ):
            messagebox.showinfo("렌즈 보정 진행 중", "이미 렌즈 보정 창이 실행 중입니다.")
            return
        try:
            camera_index = int(self.camera_var.get())
            if camera_index < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("카메라 번호 오류", "0 이상의 카메라 번호를 입력하세요.")
            return
        if not messagebox.askokcancel(
            "렌즈 보정 시작",
            "9×7 사각형 체커보드(내부 코너 8×6), 한 칸 25 mm를 사용합니다.\n\n"
            "별도 촬영 창에서 체커보드를 화면 중앙·네 모서리·기울인 자세로 "
            "옮기면서 SPACE를 25번 누르세요.\n"
            "CVgame 카메라는 보정 중 잠시 정지하며 완료 후 자동 재개됩니다.",
        ):
            return

        calibration_dir = PROJECT_DIR / "Calibration"
        calibration_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_dir = calibration_dir / f"captures_{stamp}"
        output_path = calibration_dir / "camera_calibration.json"
        if output_path.is_file():
            backup = calibration_dir / f"camera_calibration_backup_{stamp}.json"
            try:
                shutil.copy2(output_path, backup)
            except OSError as exc:
                messagebox.showerror("기존 보정 백업 실패", str(exc))
                return

        self._lens_calibration_resume_source = camera_index
        self.stop_source(silent=True)
        command = lens_calibration_command(
            sys.executable,
            calibration_dir / "calibration.py",
            camera_index=camera_index,
            capture_dir=capture_dir,
            output_path=output_path,
        )
        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_CONSOLE"):
            creationflags = int(subprocess.CREATE_NEW_CONSOLE)
        try:
            self._lens_calibration_process = subprocess.Popen(
                command,
                cwd=str(PROJECT_DIR.parent),
                creationflags=creationflags,
            )
        except OSError as exc:
            self._lens_calibration_process = None
            self.status_var.set(f"렌즈 보정 실행 실패: {exc}")
            self._open_capture(camera_index)
            messagebox.showerror("렌즈 보정 실행 실패", str(exc))
            return
        self._lens_calibration_output = output_path
        self.status_var.set(
            "렌즈 보정 진행 중: 9×7칸·25mm 체커보드를 다양한 위치에서 25장 촬영하세요."
        )
        self.root.after(500, self._poll_lens_calibration)

    def _poll_lens_calibration(self) -> None:
        process = self._lens_calibration_process
        if process is None:
            return
        return_code = process.poll()
        if return_code is None:
            self.root.after(500, self._poll_lens_calibration)
            return
        output_path = self._lens_calibration_output
        resume_source = self._lens_calibration_resume_source
        self._lens_calibration_process = None
        self._lens_calibration_output = None
        self._lens_calibration_resume_source = None
        if return_code == 0 and output_path is not None and output_path.is_file():
            try:
                self._set_calibration(output_path)
                self.config["auto_load_calibration"] = True
                self._save_config_without_runtime_pose()
                details = json.loads(output_path.read_text(encoding="utf-8"))
                rms = float(details.get("rms_reprojection_error_px", float("nan")))
                self.status_var.set(
                    f"렌즈 보정 완료·자동 적용: RMS {rms:.3f}px / {output_path.name}"
                )
                messagebox.showinfo(
                    "렌즈 보정 완료",
                    f"새 보정값을 저장하고 적용했습니다.\nRMS 재투영 오차: {rms:.3f}px",
                )
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                messagebox.showerror("보정 결과 적용 실패", str(exc))
        else:
            self.status_var.set(f"렌즈 보정이 완료되지 않았습니다. 종료 코드={return_code}")
            messagebox.showwarning(
                "렌즈 보정 미완료",
                "촬영이 취소되었거나 유효한 체커보드 사진이 부족합니다. 다시 실행해 주세요.",
            )
        if resume_source is not None:
            self._open_capture(resume_source)

    def _try_load_default_calibration(self) -> None:
        """프로젝트 옆에 calibration JSON이 있으면 자동으로 적용한다."""
        if not self.config.get("auto_load_calibration", False):
            return
        path = PROJECT_DIR / "Calibration" / "camera_calibration.json"
        if path.is_file():
            try:
                self._set_calibration(path)
            except Exception as exc:
                self.status_var.set(f"기본 보정 JSON 로드 실패: {exc}")

    def _set_calibration(self, path: Path) -> None:
        # 별도 모듈에서 파일을 읽고, 프레임 처리 시작 시 undistort()를 수행한다.
        self.calibration = CameraCalibration.load(str(path))
        self.calibration_path = path
        self.calib_var.set(f"렌즈 보정 ON: {path.name}")
        self._reset_geometry()  # 좌표계가 변하므로 이전 H는 절대로 재사용하지 않음.
        self.reset_map()
        self.status_var.set(f"카메라 캘리브레이션 로드 완료: {path}")

    def load_calibration(self) -> None:
        path = filedialog.askopenfilename(title="camera_calibration.json 선택",
                                          initialdir=PROJECT_DIR,
                                          filetypes=[("JSON", "*.json"), ("모든 파일", "*.*")])
        if path:
            try:
                self._set_calibration(Path(path))
            except Exception as exc:
                messagebox.showerror("캘리브레이션 로드 실패", str(exc))

    def _reset_geometry(self) -> None:
        """카메라/영상/보정이 변경되면 옛 좌표계의 H를 반드시 무효화한다."""
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.board = BoardTracker(self.config)
        self._last_live_gui = -1e9
        self._visual_state = {}
        self.config.pop('_geometry_camera_floor_xy_cells',None)
        self.detector._robot_track=None
        self.robot = None
        self.rectified = None
        self.board_var.set("호모그래피: missing")
        self.robot_var.set("로봇: 검출되지 않음")
        self.rectified_label.configure(image="", text="모서리 마커 4개 필요")
        self._rectified_photo = None

    def _create_capture(self, source: int | str) -> Optional[cv2.VideoCapture]:
        """카메라 핸들을 만든다. 자동 재연결에서도 같은 함수를 사용한다."""
        if isinstance(source, int) and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            return None
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if isinstance(source,int):
                for key,prop in (("KKWAK_CAMERA_AUTO_EXPOSURE","CAP_PROP_AUTO_EXPOSURE"),("KKWAK_CAMERA_EXPOSURE","CAP_PROP_EXPOSURE"),("KKWAK_CAMERA_AUTOFOCUS","CAP_PROP_AUTOFOCUS"),("KKWAK_CAMERA_FOCUS","CAP_PROP_FOCUS")):
                    if key in os.environ and hasattr(cv2,prop):
                        try:cap.set(getattr(cv2,prop),float(os.environ[key]))
                        except (ValueError,cv2.error):pass
        except (AttributeError, cv2.error):
            pass
        return cap

    def _open_capture(self, source: int | str) -> None:
        """사용자가 고른 새 입력을 열 때만 맵과 좌표계를 초기화한다."""
        self.stop_source(silent=True)
        # Remember even an initially unavailable device so plugging it back in
        # resumes operation without another button press.
        self._capture_source = source
        self._capture_failure_count = 0
        try:
            cap = self._create_capture(source)
        except (cv2.error, OSError, RuntimeError):
            cap = None
        if cap is None:
            if isinstance(source, int):
                self._schedule_camera_reconnect("camera_open_failed")
            else:
                self._capture_source = None
                messagebox.showerror("입력 열기 실패", f"동영상을 열 수 없습니다: {source}")
            return
        self.cap = cap
        self._capture_failure_count = 0
        self._reset_source()
        self.status_var.set(f"영상 처리 중: {source}")
        self._schedule_tick()

    def _write_capture_failure_state(self, reason: str) -> None:
        """제어기가 stale 대신 실제 카메라 원인을 읽도록 heartbeat를 남긴다."""
        if not self.config.get("auto_export", False) or not self.reader.locked:
            return
        try:
            save_output(
                self.output_dir, self.reader, self.board, None, self.frame_index,
                self.calibration is not None, None, None,
                full_artifacts=False,
                capture_status="reconnecting",
                capture_error=reason,
                collected_blue_cells=tuple(self.collected_blue_cells),
            )
        except (OSError, ValueError) as exc:
            self.status_var.set(f"카메라 오류 및 상태 저장 실패: {exc}")

    def _schedule_camera_reconnect(self, reason: str) -> None:
        """맵 잠금은 보존하고 카메라가 돌아올 때까지 자동 재연결한다."""
        self._capture_failure_count += 1
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.robot = None
        self._write_capture_failure_state(reason)
        if not self.config.get("auto_reconnect_camera", True) or self._capture_source is None:
            self.status_var.set(f"카메라 중지: {reason}")
            return
        delay = self._camera_reconnect_delay_ms()
        self.status_var.set(
            f"카메라 읽기 실패: {reason} / {delay}ms 후 자동 재연결 "
            f"({self._capture_failure_count}회)"
        )
        self.after_id = self.root.after(delay, self._attempt_camera_reconnect)

    def _camera_reconnect_delay_ms(self) -> int:
        """Use a bounded backoff so unplugged cameras do not busy-loop."""
        initial = max(100, int(self.config.get("camera_reconnect_ms", 1000)))
        maximum = max(initial, int(self.config.get("camera_reconnect_max_ms", 5000)))
        exponent = max(0, min(self._capture_failure_count - 1, 6))
        return min(maximum, initial * (2 ** exponent))

    def _attempt_camera_reconnect(self) -> None:
        self.after_id = None
        if self._capture_source is None:
            return
        try:
            cap = self._create_capture(self._capture_source)
        except (cv2.error, OSError, RuntimeError):
            cap = None
        if cap is None:
            self._capture_failure_count += 1
            self._write_capture_failure_state("camera_reopen_failed")
            delay = self._camera_reconnect_delay_ms()
            self.status_var.set(
                f"카메라 재연결 대기 ({self._capture_failure_count}회, {delay}ms): "
                f"USB·카메라 번호 {self._capture_source} 확인 / 연결되면 자동 재개"
            )
            self.after_id = self.root.after(delay, self._attempt_camera_reconnect)
            return
        self.cap = cap
        coherent=getattr(self.board,'coherent',None)
        if coherent is not None:
            if self.board.manual_polygon is not None:
                # Manual geometry cannot be confirmed after a device reconnect.
                self.board.cache_invalid=True
            else:coherent.needs_full_check=True
        attempts = self._capture_failure_count
        self._capture_failure_count = 0
        self.status_var.set(f"카메라 자동 재연결 성공 ({attempts}회 시도): {self._capture_source}")
        self._schedule_tick()

    def start_camera(self) -> None:
        """카메라 번호를 정수로 해석하여 OpenCV 카메라 장치를 연다."""
        try:
            camera_num = int(self.camera_var.get())
            if camera_num < 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror("카메라 번호 오류", "0 이상의 정수를 입력하세요.")
            return
        self._open_capture(camera_num)

    def open_video(self) -> None:
        path = filedialog.askopenfilename(title="영상 파일 열기", initialdir=PROJECT_DIR,
                                          filetypes=[("영상", "*.mp4 *.avi *.mov *.mkv"),
                                                     ("모든 파일", "*.*")])
        if path:
            self._open_capture(path)

    def open_image(self) -> None:
        """사진 1장을 분석; 한국어 파일 경로에서도 사용할 수 있도록 fromfile 이용."""
        path = filedialog.askopenfilename(title="사진 파일 열기", initialdir=PROJECT_DIR,
                                          filetypes=[("이미지", "*.png *.jpg *.jpeg *.bmp"),
                                                     ("모든 파일", "*.*")])
        if not path:
            return
        self.stop_source(silent=True)
        self._reset_source()
        try:
            image_data = np.fromfile(path, dtype=np.uint8)
            frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("이미지 디코딩 실패")
            if getattr(self.board,'coherent',None) is not None:
                from collections import deque
                self.board.coherent.samples=deque(maxlen=1);self.board.coherent.bootstrap=1 # static image, no live timestamps/export
            self._process_frame(frame)
            self.status_var.set(f"사진 분석 완료: {path}")
        except Exception as exc:
            messagebox.showerror("사진 분석 오류", str(exc))

    def show_demo(self) -> None:
        """장비 없는 검증: 로봇 없는 장면으로 맵을 읽고 로봇 장면으로 전환."""
        self.stop_source(silent=True)
        self._reset_source()
        try:
            no_robot = make_demo_image(self.config, robot=False)
            yes_robot = make_demo_image(self.config, robot=True)
            # 캘리브레이션은 실제 카메라 전용이므로 가상 이미지에는 적용하지 않는다.
            active_calib = self.calibration
            self.calibration = None
            try:
                if getattr(self.board,'coherent',None) is not None:
                    from collections import deque
                    self.board.coherent.samples=deque(maxlen=1);self.board.coherent.bootstrap=1 # synthetic demo only
                self._process_frame(no_robot)
                self.reader.locked = True
                self._sync_lock_button()
                self._process_frame(yes_robot)
            finally:
                self.calibration = active_calib
            self.status_var.set(f"합성 데모: {self.reader.rows}×{self.reader.cols} 행렬 생성 (좌표는 0부터 시작)")
        except Exception as exc:
            messagebox.showerror("데모 오류", str(exc))

    def _schedule_tick(self) -> None:
        """이미 예약한 콜백이 있다면 중복 예약하지 않는다."""
        if self.cap is not None and self.after_id is None:
            delay = 30
            if isinstance(getattr(self, "_capture_source", None), int) and not self._selecting_corners:
                now = time.perf_counter()
                delay = frame_delay_ms(getattr(self, "_tick_started", now), now,
                                       getattr(self, "_cv_fps", 30))
            self.after_id = self.root.after(delay, self._tick)

    def _tick(self) -> None:
        """매 GUI 이벤트 사이에 단 1프레임 처리해 창 버튼 조작을 유지한다."""
        self.after_id = None
        if self.cap is None:
            return
        if self._selecting_corners:
            self._schedule_tick()
            return
        read_started = time.perf_counter()
        self._tick_started = read_started
        if getattr(self, "_cv_profile_enabled", False) and getattr(self, "_cv_profile", None) is None:
            self._cv_profile = FrameProfile()
        try:
            ok, frame = self.cap.read()
        except (cv2.error, OSError, RuntimeError) as exc:
            self._schedule_camera_reconnect(f"frame_read_exception: {exc}")
            return
        if not ok or frame is None:
            self._schedule_camera_reconnect("frame_read_failed")
            return
        try:
            capture_s = time.monotonic() if isinstance(self._capture_source, int) else None
            qpc=time.perf_counter()
            previous_qpc=getattr(self,"_previous_capture_qpc",None)
            self._frame_gap_ms=(qpc-previous_qpc)*1000 if previous_qpc is not None else None
            self._previous_capture_qpc=qpc
            self._camera_capture_pair = (capture_s,qpc) if capture_s is not None else None
            self._camera_read_ms = (time.perf_counter()-read_started)*1000
            self._process_frame(frame, capture_s=capture_s)
            profile = getattr(self, "_cv_profile", None)
            if profile is not None:
                end = time.perf_counter()
                report = profile.add((end-read_started)*1000, (end-qpc)*1000)
                if report:
                    print(report, flush=True)
        except (cv2.error, ValueError, KeyError, RuntimeError) as exc:
            self._schedule_camera_reconnect(f"frame_processing_failed: {exc}")
            return
        self._schedule_tick()

    def _process_frame(self, frame: np.ndarray, *, capture_s: float | None = None) -> None:
        """세 모듈을 이용한 한 프레임 파이프라인 + 인터페이스 갱신."""
        if self._last_frame is not None and self._last_frame.shape != frame.shape:
            self._reset_geometry()
            self.reader = MapReader(self.config)
            self._reset_blue_collection()
            self._sync_lock_button()
        # VideoCapture/imdecode returns an owned array; the pipeline only reads it.
        # Static/manual previews still keep their reference to the precise frame.
        self._last_frame = frame
        self.frame_index += 1
        # Decide before rendering, not after the expensive warp/overlay work.
        live = capture_s is not None
        render = (not live or getattr(self, "overlay", None) is None or
                  time.perf_counter()-getattr(self, "_last_live_gui", -1e9) >=
                  1.0/getattr(self, "_cv_preview_fps", 10))
        self._visual_state = {}
        self.robot, overlay, rectified = read_one_frame(
            frame, self.detector, self.board, self.reader, self.calibration, self.config,
            render=render, visual_state=self._visual_state
        )
        if render:
            self.overlay, self.rectified = overlay, rectified
            self._last_preview_frame = self._last_frame
            self._last_render_index = self.frame_index
        self._update_blue_collection()
        if self.config.get("observer_export") and capture_s is not None:
            observer_frame = {
                "schema": "kkwak-live-camera-v1", "capture_s": capture_s,
                "frame_index": self.frame_index, "grid_shape": [self.reader.rows, self.reader.cols],
                "capture_status": "ok", "map_locked": bool(self.reader.locked),
                "homography_status": self.board.status,
                "board_cache": getattr(self.board,"cache_info",{}),
                "matrix": self.reader.terrain, "robot": self.robot,
                "tracking_quality": getattr(self.detector,"tracking_info",{}),
                "collected_blue_cells":[list(c) for c in sorted(self.collected_blue_cells)],
                "producer_timing": {"read_ms":getattr(self,"_camera_read_ms",None),
                    "processing_ms":max(0.,(time.perf_counter()-(self._camera_capture_pair[1] if getattr(self,"_camera_capture_pair",None) else time.perf_counter()))*1000),
                    "previous_gui_ms":getattr(self,"_previous_gui_ms",None),
                    "frame_gap_ms":getattr(self,"_frame_gap_ms",None),
                    "preview_rendered":render,"cv_threads":cv2.getNumThreads(),
                    "target_fps":getattr(self,"_cv_fps",30)},
            }
            pair=getattr(self,"_camera_capture_pair",None)
            if pair is not None and pair[0]==capture_s:
                observer_frame["capture_qpc_s"]=pair[1]
            path = self.output_dir / "observer_state.json"
            temporary = path.with_suffix(f".tmp.{os.getpid()}")
            shared_ok=False
            if os.name=='nt' and os.environ.get('KKWAK_CAMERA_FILE_ONLY')!='1':
                try:
                    from real_observer.camera_channel import SharedFrame
                    if getattr(self,'_observer_shared_path',None)!=path:
                        old=getattr(self,'_observer_shared',None)
                        if old is not None:old.close()
                        self._observer_shared=SharedFrame(path)
                        self._observer_shared_path=path
                    self._observer_shared.publish(observer_frame)
                    shared_ok=True
                except (ImportError,OSError,ValueError):
                    pass  # Original JSON path remains available.
            # Shared transport is the real-time channel. Keep the file fallback
            # current at 12.5Hz, or every frame if mapping is unavailable.
            qpc=time.perf_counter()
            if not shared_ok or qpc-getattr(self,"_last_observer_disk",-1e9)>=.080:
                try:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    temporary.write_text(json.dumps(observer_frame, allow_nan=False), encoding="utf-8")
                    temporary.replace(path)
                    self._last_observer_disk=qpc
                except (OSError, ValueError):
                    pass  # never restamp a stale frame
                finally:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
        # Runtime export is deliberately JSON-only.  Writing PNG/CSV every ten
        # frames used to block Tk/OpenCV long enough to look like a camera
        # disconnect, especially inside OneDrive.  Missing robot/board data is
        # still exported as a heartbeat so the controller can name the cause
        # and remain stopped until valid tracking returns.
        if (
            self.config.get("auto_export", False)
            and self.reader.locked
            and self.frame_index % int(self.config.get("auto_export_interval_frames", 5)) == 0
        ):
            try:
                save_output(
                    self.output_dir, self.reader, self.board, self.robot,
                    self.frame_index, self.calibration is not None,
                    self.overlay, self.rectified,
                    full_artifacts=False,
                    capture_status="ok",
                    collected_blue_cells=tuple(self.collected_blue_cells),
                )
            except (OSError, ValueError) as exc:
                self.status_var.set(f"상태 JSON 저장 지연: {exc}")

        gui_start=time.perf_counter()
        if not render:
            return  # capture/detection/export were not throttled
        self._last_live_gui=gui_start
        self._set_preview(self.camera_label, self.overlay, "camera")
        if self.rectified is not None:
            self._set_preview(self.rectified_label, self.rectified, "rectified")
        else:
            msg="카메라/맵 이동 감지: 마커 재보정 필요" if getattr(self.board,"cache_invalid",False) else "모서리 마커 4개 필요"
            self.rectified_label.configure(image="", text=msg)
            self._rectified_photo = None
        quality=getattr(self.board,'cache_info',{})
        names={'fresh':'정상','cached_verified':'고정 좌표계 유지','manual':'수동 보정','missing':'재보정 필요','cached':'이전 좌표계'}
        text=names.get(self.board.status,self.board.status)
        if quality.get('reason')=='collecting_stable_frames':text=f"안정 프레임 {quality.get('bootstrap_count',0)}/{quality.get('bootstrap_required',3)}"
        if quality.get('reason')=='all_markers_hidden_timeout':text='마커 전체 가림 시간 초과'
        if quality.get('reason')=='reconnect_waiting_full_markers':text='재연결 후 마커 4개 확인 대기' 
        if quality.get('rms_px') is not None:text+=f" | RMS {quality['rms_px']:.2f}px"
        self.board_var.set(f"호모그래피: {text} | 맵: {'잠금' if self.reader.locked else '읽는 중'}")
        geometry = self.config.get("robot_geometry_correction") or {}
        correction = self.config.get("robot_height_correction") or {}
        if hasattr(self, "geometry_status_var"):
            if not geometry.get("enabled", False):
                self.geometry_status_var.set("중심보정 OFF")
            elif correction.get("enabled", False) and correction.get("mode") == "geometry":
                if correction.get("pose_source") == "manual_angle":
                    angle = float(correction.get("angle_from_vertical_deg", 0.0))
                    azimuth = float(correction.get("camera_azimuth_deg", 0.0))
                    self.geometry_status_var.set(
                        f"각도·높이 보정 ON | 수직 {angle:.1f}° | 방향 {azimuth:.1f}°"
                    )
                else:
                    estimated = float(correction.get("estimated_camera_height_cm", 0.0))
                    self.geometry_status_var.set(
                        f"중심보정 ON | 자세추정 높이 {estimated:.1f} cm"
                    )
            elif self.calibration is None:
                self.geometry_status_var.set("중심보정 대기: 렌즈 보정 필요")
            elif self.board.status == "missing":
                self.geometry_status_var.set("중심보정 대기: 맵 경계 필요")
            else:
                self.geometry_status_var.set("중심보정 자세 계산 중")
        if self.robot is None:
            self.robot_var.set("로봇 ArUco: 미검출")
        elif not self.robot["inside_board"]:
            self.robot_var.set("로봇 ArUco: 검출됨 (맵 범위 밖)")
        else:
            raw_text = ""
            if self.robot.get("height_correction_applied"):
                raw_text = (
                    f" | raw=({self.robot['x_cells_uncorrected']:.2f},"
                    f"{self.robot['y_cells_uncorrected']:.2f})"
                )
            self.robot_var.set(
                f"로봇 (row={self.robot['row']}, col={self.robot['col']})  "
                f"방향={self.robot['heading_deg_clockwise_from_up']:.1f}°{raw_text}"
            )
        self._refresh_matrix()
        self._previous_gui_ms=(time.perf_counter()-gui_start)*1000

    def _set_preview(self, label: tk.Label, bgr: np.ndarray, kind: str) -> None:
        """BGR 영상 -> RGB -> Pillow -> Tk.PhotoImage, 레이아웃에 맞게 축소."""
        limit = (535, 420) if kind == "camera" else (420, 420)
        # Keep status/controls visible at smaller window heights. Tk may report 1px
        # before first layout; the default is intentionally modest in that case.
        actual=(label.winfo_width(),label.winfo_height())
        if min(actual)>80:limit=(min(limit[0],max(80,actual[0]-8)),min(limit[1],max(80,actual[1]-8)))
        if self.config.get("observer_export") or isinstance(getattr(self, "_capture_source", None), int):
            h, w = bgr.shape[:2]
            scale = min(1., limit[0]/w, limit[1]/h)
            small = cv2.resize(bgr, (max(1, round(w*scale)), max(1, round(h*scale))),
                               interpolation=cv2.INTER_AREA) if scale < 1. else bgr
            image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        else:
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image.thumbnail(limit, Image.Resampling.LANCZOS)
        if kind == "camera":
            self._preview_transform = ((image.width, image.height), (bgr.shape[1], bgr.shape[0]))
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo, text="")
        if kind == "camera":
            self._camera_photo = photo
        else:
            self._rectified_photo = photo

    def _refresh_matrix(self) -> None:
        """25개 셀의 실제 코드와 로봇이 밟은 칸을 동시에 표현한다."""
        robot_cell = ((self.robot["row"], self.robot["col"])
                      if self.robot is not None and self.robot.get("inside_board") else None)
        signature = (id(self.reader), tuple(tuple(row) for row in self.reader.terrain),
                     tuple(sorted(getattr(self, "collected_blue_cells", set()))), robot_cell)
        if signature == getattr(self, "_matrix_signature", None):
            return
        self._matrix_signature = signature
        bg = {
            UNKNOWN: "#666666", OFF: "#1C1C1C", RED_OBSTACLE: "#D64343",
            WHITE_PATH: "#ECECEC", GREEN_GOAL: "#37B968", BLUE_COIN: "#3978DB",
        }
        for row in range(self.reader.rows):
            for col in range(self.reader.cols):
                value = self.reader.terrain[row][col]
                blue_collected = (row, col) in getattr(self, "collected_blue_cells", set())
                robot_here = (
                    self.robot is not None and self.robot["inside_board"]
                    and self.robot["row"] == row and self.robot["col"] == col
                )
                self.cells[row][col].configure(
                    text=(f"4\n획득{' R' if robot_here else ''}"
                          if blue_collected else f"{value}{'  R' if robot_here else ''}"),
                    bg="#244A86" if blue_collected else bg[value],
                    fg="#111111" if value == WHITE_PATH and not blue_collected else "white",
                    relief="solid" if robot_here else "ridge",
                    borderwidth=4 if robot_here else 2,
                    highlightbackground=("#FFCC00" if robot_here else
                                         "#244A86" if blue_collected else bg[value]),
                )
        total_blue = sum(value == BLUE_COIN for row in self.reader.terrain for value in row)
        collected = len(getattr(self, "collected_blue_cells", set()))
        if hasattr(self, "collection_var"):
            self.collection_var.set(
                f"파랑 수집: {collected} / {total_blue}  |  남은 파랑: {max(0, total_blue-collected)}"
            )
        lines = ["[" + ", ".join(f"{item:2d}" for item in row) + "]"
                 for row in self.reader.terrain]
        self.matrix_text.configure(state="normal")
        self.matrix_text.delete("1.0", "end")
        self.matrix_text.insert("1.0", "\n".join(lines))
        self.matrix_text.configure(state="disabled")

    def _sync_lock_button(self) -> None:
        self.lock_button.configure(text="맵 다시 읽기" if self.reader.locked else "맵 잠금")

    def toggle_lock(self) -> None:
        """로봇이 맵을 가리기 전에 잠그면 읽어 둔 25칸 정보가 유지된다."""
        if not self.reader.locked and self.config.get('studio_homography'):
            if self.board.status not in ('fresh','manual','cached_verified') or self.board.last_H is None:
                self.status_var.set('유효한 보정이 먼저 필요합니다.');return
            if any(v in (-1,0) for row in self.reader.terrain for v in row):
                self.status_var.set('25칸 색상 인식 완료 후 잠그세요.');return
        self.reader.locked = not self.reader.locked
        self._sync_lock_button()
        self.status_var.set("맵 고정 완료: 로봇만 추적" if self.reader.locked
                            else "맵 업데이트 재개: LED 색상 변경을 다시 반영")
        self._refresh_matrix()

    def reset_map(self) -> None:
        """5x5 색상 정보만 초기화하고 카메라 및 캘리브레이션은 그대로 유지."""
        self.reader = MapReader(self.config)
        self._reset_blue_collection()
        self._sync_lock_button()
        self._refresh_matrix()
        self.status_var.set("맵 초기화 완료: 잠금 해제 후 현재 영상에서 다시 읽습니다.")
        if self._last_frame is not None and not self._selecting_corners:
            self._process_frame(self._last_frame)

    def load_map(self) -> None:
        """이전에 저장한 map.json을 읽고, 보호를 위해 맵 자동 잠금."""
        path = filedialog.askopenfilename(title="map.json 불러오기",
                                          initialdir=self.output_dir,
                                          filetypes=[("JSON", "*.json")])
        if path:
            try:
                self.reader.load(Path(path))
                self._reset_blue_collection()
                self._sync_lock_button()
                self._refresh_matrix()
                self.status_var.set(f"저장된 맵을 불러오고 잠금: {path}")
            except Exception as exc:
                messagebox.showerror("맵 불러오기 실패", str(exc))

    def change_output_dir(self) -> None:
        directory = filedialog.askdirectory(title="결과 저장 폴더 선택",
                                            initialdir=self.output_dir)
        if directory:
            self.output_dir = Path(directory)
            self.path_var.set(f"저장 경로: {self.output_dir}")

    def save_results(self) -> None:
        """UI에 보이는 맵/위치/영상 이미지와 CSV, JSON을 한 번에 저장한다."""
        if self._selecting_corners:
            messagebox.showinfo("영역 선택 중", "4점 선택을 완료하거나 취소한 뒤 저장하세요.")
            return
        if self.frame_index < 0:
            messagebox.showinfo("저장할 데이터 없음", "먼저 사진/영상/데모를 실행하세요.")
            return
        try:
            overlay, rectified = self.overlay, self.rectified
            visual = getattr(self, "_visual_state", {})
            if visual and getattr(self, "_last_render_index", None) != self.frame_index:
                corrected, H = visual["corrected"], visual["H"]
                overlay = draw_overlay(corrected, visual["markers"], self.board, self.robot, self.config)
                rectified = None
                if H is not None:
                    warped = visual["rectified_image"]
                    if warped is None:
                        warped = self.board.warp(corrected, H)
                    rectified = draw_rectified(warped, self.reader, self.robot, self.config)
            save_output(self.output_dir, self.reader, self.board, self.robot,
                        self.frame_index, self.calibration is not None,
                        overlay, rectified,
                        collected_blue_cells=tuple(self.collected_blue_cells))
            self.status_var.set(f"저장 완료: {self.output_dir}")
        except Exception as exc:
            messagebox.showerror("파일 저장 실패", str(exc))

    def stop_source(self, silent: bool = False) -> None:
        """카메라 자원을 반환하고, 이미 예약한 GUI 반복 호출을 취소한다."""
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._capture_source = None
        self._capture_failure_count = 0
        if not silent:
            self.status_var.set("입력 중지 (현재 행렬은 유지)")

    def _on_close(self) -> None:
        if (
            self._lens_calibration_process is not None
            and self._lens_calibration_process.poll() is None
        ):
            self._lens_calibration_process.terminate()
        self.stop_source(silent=True)
        self.root.destroy()


def main() -> None:
    """최상위 실행 진입점. 모듈을 import하는 것만으로 창이 뜨지 않게 분리한다."""
    parser = argparse.ArgumentParser(description="CvGame 5x5 인쇄 맵 GUI")
    parser.add_argument("--config", default=None, help="설정 JSON (기본은 config.json 자동 인식)")
    parser.add_argument("--camera", type=int, default=0, help="기본 USB 카메라 번호")
    parser.add_argument("--demo", action="store_true", help="실제 장비 없이 합성 이미지 테스트")
    parser.add_argument(
        "--auto-export",
        action="store_true",
        help="잠긴 유효 맵과 로봇 상태를 output/state.json에 주기적으로 저장",
    )
    parser.add_argument("--observer-export", action="store_true",
                        help="Export time-stamped live USB camera frames for Observer.")
    parser.add_argument("--rows", type=int, default=5, help="행 수 (기본 5)")
    parser.add_argument("--cols", type=int, default=5, help="열 수 (기본 5)")
    args = parser.parse_args()
    if args.rows < 1 or args.cols < 1:
        parser.error("행과 열은 1 이상이어야 합니다.")
    config_file = args.config
    if config_file is None and (PROJECT_DIR / "config.json").is_file():
        config_file = str(PROJECT_DIR / "config.json")
    config = read_config(config_file)
    # 명령행 크기를 설정 파일보다 우선한다.
    config.update(
        grid_rows=args.rows,
        grid_cols=args.cols,
        auto_export=args.auto_export,
        observer_export=args.observer_export,
        auto_export_interval_frames=2,
    )
    load_configured_height_correction(config, PROJECT_DIR)
    threads = configure_opencv(cv2)
    print(f"CVgame revision: R4.0-stable-geometry | OpenCV threads={threads} | "
          f"camera cap={env_int('KKWAK_CV_FPS',30,15,60)} FPS | "
          f"preview={env_int('KKWAK_CV_PREVIEW_FPS',10,5,30)} FPS", flush=True)
    root = tk.Tk()
    app = CvGameApp(root, config, camera_index=args.camera, config_path=config_file)
    if args.demo:
        root.after(150, app.show_demo)  # GUI가 준비된 뒤 테스트 이미지 처리
    root.mainloop()


if __name__ == "__main__":
    main()
