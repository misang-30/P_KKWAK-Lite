"""KKWAK vision algorithms. No window, camera or file is opened on import."""
from __future__ import annotations
import csv
import json
import math
import os
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Optional
PROJECT_DIR = Path(__file__).resolve().parent
import cv2
import numpy as np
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
    # 값은 별도 보정 도구에서 즉시 변경하고 config_5x5.json에 저장한다.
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
                            "Calibration/height_correction.py for this board."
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
