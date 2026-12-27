
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Homography 모듈

기능:
1. ArUco 마커 4개 검출
2. 맵의 네 꼭짓점 계산
3. Homography Matrix 계산
4. 5x5 맵을 정면 영상으로 변환
5. 카메라 Calibration 결과 적용
6. 웹캠 실시간 실행
7. 이미지 및 변환 행렬 저장

마커 배치:
    ID 0 -------- ID 1
      |              |
      |   5x5 GRID   |
      |              |
    ID 3 -------- ID 2

주의:
- 마커는 맵 외곽에 배치
- 마커의 안쪽 꼭짓점이 실제 맵의 꼭짓점과
  일치하도록 설치하는 것이 기본 방식
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ============================================================
# 1. 프로젝트 경로 설정
# ============================================================

# 현재 homography.py의 상위 폴더
# 예: CVgame/Mapper/homography.py

ROOT = Path(__file__).resolve().parents[1]

# 별도 폴더로 분리한 모듈을 import하기 위한 경로 설정
for module_dir in (
    ROOT / "Calibration",
    ROOT / "Mapper",
):
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))


from aruco_detector import (
    MarkerDetector,
    draw_detected_markers,
)

from calibration import CameraCalibration
from board_setup import validate_quad
from stable_geometry import CoherentGeometry, checked_geometry, fit_measured_corners
from robot_pose_geometry import diagonal_intersection

def projective_marker_center(corners):
    return diagonal_intersection(corners).astype(np.float32)


# ============================================================
# 2. 맵의 네 꼭짓점 계산
# ============================================================

def get_board_polygon(
    markers: dict[int, np.ndarray],
    config: dict
) -> Optional[np.ndarray]:

    """
    ArUco 검출 결과를 이용해서
    5x5 맵의 네 꼭짓점 좌표를 계산한다.

    Parameters
    ----------
    markers:
        ArUco 검출 결과

        {
            marker_id: np.ndarray(shape=(4, 2))
        }

    config:
        맵 설정 정보

    Returns
    -------
    polygon:
        네 꼭짓점 좌표

        순서:
        0: Top Left
        1: Top Right
        2: Bottom Right
        3: Bottom Left

    검출 실패 시 None 반환
    """

    # 맵 모서리에 있는 마커 ID
    required = [
        int(i)
        for i in config["board_marker_ids"]
    ]

    # 네 마커가 모두 검출되었는지 확인
    if not all(
        marker_id in markers
        for marker_id in required
    ):
        return None

    # 각 ArUco 마커의 중심 좌표 계산
    try:
        marker_centers = np.asarray([projective_marker_center(markers[i]) for i in required],dtype=np.float32)
    except (ValueError,np.linalg.LinAlgError):
        return None

    # 네 마커 중심의 평균
    # 맵의 대략적인 중앙 좌표
    board_center = marker_centers.mean(axis=0)

    # 마커 중심을 기준점으로 사용할 경우
    if config["board_corner_mode"] == "marker_center":

        polygon = marker_centers.copy()

    else:
        # 각 마커의 네 꼭짓점 중에서
        # 맵 중앙에 가장 가까운 점을 선택
        #
        # ArUco 마커가 회전해 있어도
        # 안쪽 꼭짓점을 선택할 수 있다.

        polygon = np.array(
            [
                corners[
                    int(
                        np.argmin(
                            np.linalg.norm(
                                corners - board_center,
                                axis=1
                            )
                        )
                    )
                ]
                for corners in (
                    markers[i]
                    for i in required
                )
            ],
            dtype=np.float32
        )

    # 사각형이 볼록한 형태인지 검사
    if not cv2.isContourConvex(
        polygon.reshape(-1, 1, 2)
    ):
        return None

    # 맵의 면적이 너무 작으면 무시
    area = abs(cv2.contourArea(polygon))

    if area < float(config["min_board_area_px"]):
        return None

    # 네 변의 길이가 너무 짧으면 무시
    for a in range(4):

        p1 = polygon[a]
        p2 = polygon[(a + 1) % 4]

        distance = np.linalg.norm(p1 - p2)

        if distance < 30:
            return None

    return polygon


def get_printed_layout_homography(
    markers: dict[int, np.ndarray],
    config: dict,
    width: int,
    height: int,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return image-to-board H for the supplied A0 printed-map layout.

    Demo_Map and Expert_Map place the four board markers beside the board,
    rather than with an ArUco corner touching a grid corner.  The old
    ``inner_corner`` rule consequently produced a wide, vertically shortened
    green outline.  Marker centres have known metric coordinates in the PDF,
    so four centre correspondences recover the actual 820 x 820 mm board.
    """
    required = [int(value) for value in config["board_marker_ids"]]
    if len(required) != 4 or not all(marker_id in markers for marker_id in required):
        return None

    board_width = float(config.get("printed_board_width_cm", 82.0))
    board_height = float(config.get("printed_board_height_cm", 82.0))
    if board_width <= 0.0 or board_height <= 0.0:
        return None
    layout = np.asarray(
        config.get(
            "printed_marker_centers_cm",
            [[-8.0, 6.0], [90.0, 6.0], [90.0, 76.0], [-8.0, 76.0]],
        ),
        dtype=np.float32,
    )
    if layout.shape != (4, 2) or not np.isfinite(layout).all():
        return None

    try:
        image_centres = np.asarray([projective_marker_center(markers[i]) for i in required],dtype=np.float32)
    except (ValueError,np.linalg.LinAlgError):
        return None
    destination_centres = np.column_stack(
        [
            layout[:, 0] / board_width * float(width - 1),
            layout[:, 1] / board_height * float(height - 1),
        ]
    ).astype(np.float32)
    H = cv2.getPerspectiveTransform(image_centres, destination_centres)
    if not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
        return None

    destination_corners = np.asarray(
        [[[0.0, 0.0]], [[width - 1.0, 0.0]],
         [[width - 1.0, height - 1.0]], [[0.0, height - 1.0]]],
        dtype=np.float32,
    )
    try:
        polygon = cv2.perspectiveTransform(
            destination_corners, np.linalg.inv(H)
        ).reshape(4, 2)
    except (cv2.error, np.linalg.LinAlgError):
        return None
    if not np.isfinite(polygon).all():
        return None
    if not cv2.isContourConvex(np.round(polygon).astype(np.int32).reshape(-1, 1, 2)):
        return None
    if abs(float(cv2.contourArea(polygon.astype(np.float32)))) < float(
        config["min_board_area_px"]
    ):
        return None
    return H, polygon.astype(np.float32)


# ============================================================
# 3. Homography 계산 및 관리 클래스
# ============================================================

class BoardTracker:

    """
    ArUco 마커 기반 Homography 관리 클래스

    주요 기능:
    - Homography Matrix 계산
    - 이전 Homography 저장
    - 마커가 잠깐 가려졌을 때 이전 값 사용
    - Perspective Transformation
    """

    def __init__(self, config: dict):

        self.config = config

        # 출력 영상 크기
        # 기본값: 5 * 120 = 600 pixel

        self.width = (
            int(config["grid_cols"])
            * int(config["cell_pixels"])
        )

        self.height = (
            int(config["grid_rows"])
            * int(config["cell_pixels"])
        )

        # 마지막 Homography Matrix
        self.last_H: Optional[np.ndarray] = None
        self.manual_polygon: Optional[np.ndarray] = None

        # 마지막 검출된 맵 영역
        self.last_polygon: Optional[np.ndarray] = None

        # 마지막으로 성공한 프레임
        self.last_seen: Optional[int] = None

        self.frame_idx = -1

        # 상태
        self.status = "missing"
        self.marker_cache = {}
        self.marker_anchor = {}
        self.marker_seen = {}
        self.cache_invalid = False
        self.cache_info = {}
        self.coherent = CoherentGeometry(config) if config.get('studio_homography',False) else None
        self.geometry_locked = False

    def _fit_coherent(self, markers):
        mode=self.config.get('board_corner_mode')
        minimum=float(self.config['min_board_area_px'])
        if mode=='measured_corners':
            return fit_measured_corners(markers,self.config['board_marker_ids'],self.config.get('measured_marker_corners_cm',{}),
                (self.config['printed_board_width_cm'],self.config['printed_board_height_cm']),(self.width,self.height),
                self.config.get('homography_ransac_px',2.5),minimum)
        if mode=='printed_side_markers':
            result=get_printed_layout_homography(markers,self.config,self.width,self.height)
            if result is None:raise ValueError('printed_layout_invalid')
            H,_=result
        else:
            polygon=get_board_polygon(markers,self.config)
            if polygon is None:raise ValueError('board_polygon_missing')
            validate_quad(polygon,minimum)
            H=cv2.getPerspectiveTransform(polygon,np.array([[0,0],[self.width-1,0],[self.width-1,self.height-1],[0,self.height-1]],np.float32))
        return H,checked_geometry(H,self.width,self.height,minimum),{'fit':'four_point','rms_px':None}

    def _reset_marker_cache(self):
        self.marker_cache.clear(); self.marker_anchor.clear(); self.marker_seen.clear()
        self.cache_invalid = False; self.cache_info = {}
        if self.coherent is not None:self.coherent.reset()

    def _fixed_markers(self, markers):
        ids = [int(i) for i in self.config['board_marker_ids']]
        visible = {}
        for i in ids:
            if i not in markers: continue
            a = np.asarray(markers[i], dtype=np.float32)
            if a.shape == (4,2) and np.isfinite(a).all() and cv2.isContourConvex(a) and abs(cv2.contourArea(a)) > 4:
                visible[i] = a
        # Never blend a displaced camera/board into a previously locked coordinate frame.
        # A full calibration/reset is required after a material visible-marker jump.
        limit = float(self.config.get('fixed_marker_jump_px', 8.0))
        alpha = float(self.config.get('fixed_marker_alpha', .2))
        if not (0 < alpha <= 1 and limit > 0): raise ValueError('Invalid fixed marker filter settings')
        if any(float(np.max(np.linalg.norm(a-self.marker_anchor[i],axis=1))) > limit
               for i,a in visible.items() if i in self.marker_anchor):
            self.cache_invalid = True
        self.cache_info = dict(visible_ids=sorted(visible), cached_ids=sorted(set(ids)-set(visible)),
                               valid=False, assumption='fixed_camera_and_board')
        if self.cache_invalid: return None
        # Bootstrap only from a complete simultaneous observation, not an arbitrary mosaic.
        if not self.marker_cache and len(visible)!=len(ids): return None
        for i,a in visible.items():
            if i not in self.marker_anchor:self.marker_anchor[i]=a.copy()
            self.marker_cache[i] = (self.marker_cache[i]+alpha*(a-self.marker_cache[i])).astype(np.float32) if i in self.marker_cache else a.copy()
            self.marker_seen[i] = self.frame_idx
        if not all(i in self.marker_cache for i in ids): return None
        self.cache_info['valid'] = True
        self.cache_info['age_frames'] = {str(i):self.frame_idx-self.marker_seen[i] for i in ids}
        return self.marker_cache

    def set_manual_polygon(self, points):
        self._reset_marker_cache()
        self.manual_polygon = validate_quad(points, self.config["min_board_area_px"])
        self.last_H = None
        self.last_polygon = None
        self.last_seen = None

    def clear_manual_polygon(self):
        self._reset_marker_cache()
        self.manual_polygon = None
        self.last_H = None
        self.last_polygon = None
        self.last_seen = None
        self.status = "missing"

    def update(
        self,
        markers: dict[int, np.ndarray]
    ) -> Optional[np.ndarray]:

        """
        현재 프레임의 ArUco 검출 결과를 이용하여
        Homography Matrix를 갱신한다.
        """

        self.frame_idx += 1
        if self.coherent is not None and self.manual_polygon is None:
            result, self.cache_info=self.coherent.update(markers,self.frame_idx,time.perf_counter(),self.geometry_locked,self._fit_coherent)
            self.cache_invalid=self.coherent.invalid
            if result is None:
                self.status='missing'
                return None
            self.last_H,self.last_polygon=result
            self.last_seen=self.frame_idx
            self.status='cached_verified' if self.cache_info['cached_ids'] else 'fresh'
            return self.last_H

        if self.coherent is not None and self.manual_polygon is not None:
            ids=self.config['board_marker_ids']
            visible={i:np.asarray(markers[i],np.float32) for i in ids if i in markers and np.shape(markers[i])==(4,2) and np.isfinite(markers[i]).all()}
            if self.coherent.manual_ref is None and len(visible)==4:
                self.coherent.manual_ref={i:a.copy() for i,a in visible.items()}
            if self.coherent.manual_ref is not None and any(np.max(np.linalg.norm(a-self.coherent.manual_ref[i],axis=1))>float(self.config.get('fixed_marker_jump_px',8)) for i,a in visible.items()):
                self.cache_invalid=True
            if self.cache_invalid:
                self.status='missing';self.cache_info={'valid':False,'reason':'camera_or_board_moved'};return None
        # 네 꼭짓점 계산. 인쇄맵 모드는 마커가 실제 격자 모서리에서
        # 떨어져 있으므로 마커 중심의 알려진 평면 좌표를 사용한다.
        direct_homography = None
        if self.manual_polygon is None:
            markers = self._fixed_markers(markers)
            if markers is None:
                self.status = 'missing'
                return None
        if self.manual_polygon is not None:
            polygon = self.manual_polygon.copy()
        elif self.config.get("board_corner_mode") == "printed_side_markers":
            printed = get_printed_layout_homography(
                markers, self.config, self.width, self.height
            )
            if printed is None:
                polygon = None
            else:
                direct_homography, polygon = printed
        else:
            polygon = get_board_polygon(markers, self.config)

        if polygon is not None:

            # 목적지 좌표 정의
            # 출력 이미지의 네 모서리

            destination = np.array(
                [
                    [0, 0],
                    [self.width - 1, 0],
                    [self.width - 1, self.height - 1],
                    [0, self.height - 1]
                ],
                dtype=np.float32
            )

            # Homography Matrix 계산
            H = (
                direct_homography
                if direct_homography is not None
                else cv2.getPerspectiveTransform(polygon, destination)
            )

            # 계산 결과 유효성 확인
            if np.all(np.isfinite(H)) and abs(float(np.linalg.det(H))) > 1e-12:

                self.last_H = H
                self.last_polygon = polygon
                self.last_seen = self.frame_idx

                self.status = ("manual" if self.manual_polygon is not None else
                               "cached_verified" if self.cache_info.get('cached_ids') else "fresh")

                return self.last_H

        # 일부 프레임에서 마커 검출이 실패하더라도
        # 지정된 프레임 수 동안 이전 H 재사용

        if (
            self.last_H is not None
            and self.last_seen is not None
            and self.frame_idx - self.last_seen
            <= int(self.config["grace_frames"])
        ):

            self.status = "cached"

            return self.last_H

        # Homography를 사용할 수 없는 경우
        self.status = "missing"

        return None

    def warp(
        self,
        frame: np.ndarray,
        H: np.ndarray
    ) -> np.ndarray:

        """
        원본 영상에 Homography를 적용하여
        정면에서 바라본 5x5 맵 영상 생성
        """

        rectified = cv2.warpPerspective(
            frame,
            H,
            (
                self.width,
                self.height
            )
        )

        return rectified


# ============================================================
# 4. 한 점의 좌표를 Homography로 변환
# ============================================================

def perspective_point(
    H: np.ndarray,
    xy: np.ndarray
) -> tuple[float, float]:

    """
    원본 영상 좌표 (x, y)를
    변환된 맵 좌표 (u, v)로 변환한다.

    추후 로봇 ArUco의 중심 좌표를
    5x5 격자 좌표로 변환할 때 사용 가능
    """

    src = np.asarray(
        xy,
        dtype=np.float32
    ).reshape(1, 1, 2)

    result = cv2.perspectiveTransform(
        src,
        H
    ).reshape(2)

    return (
        float(result[0]),
        float(result[1])
    )


# ============================================================
# 5. 입력 경로 처리
# ============================================================

def resolve_input_path(raw: str) -> Path:

    """
    파일 경로를 찾는다.

    1. 현재 작업 폴더
    2. CVgame 프로젝트 루트
    """

    path = Path(raw)

    if path.is_file():
        return path

    candidate = ROOT / path

    if candidate.is_file():
        return candidate

    return path


# ============================================================
# 6. 설정값 생성
# ============================================================

def make_config(
    config_file: Optional[str]
) -> dict:

    """
    Homography 기본 설정값

    config.json이 있다면
    해당 파일의 값으로 덮어쓴다.
    """

    config = {

        # ArUco 종류
        "aruco_dictionary": "DICT_4X4_50",

        # 맵 모서리 마커 ID
        # TL, TR, BR, BL
        "board_marker_ids": [0, 1, 2, 3],

        # 마커에서 맵 꼭짓점을 선택하는 방식
        "board_corner_mode": "inner_corner",

        # 최소 맵 영역
        "min_board_area_px": 2500,

        # 격자 크기
        "grid_rows": 5,
        "grid_cols": 5,

        # 한 칸의 픽셀 크기
        "cell_pixels": 120,

        # 마커 검출 실패 시
        # 이전 Homography를 유지할 프레임 수
        "grace_frames": 8,
    }

    if config_file:

        path = resolve_input_path(config_file)

        loaded_config = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        config.update(loaded_config)

    return config


# ============================================================
# 7. 검출 상태 시각화
# ============================================================

def draw_board_overlay(
    frame: np.ndarray,
    markers: dict[int, np.ndarray],
    board: BoardTracker,
    config: dict
) -> np.ndarray:

    """
    원본 영상 위에 다음 정보를 표시한다.

    - 검출된 ArUco 마커
    - 맵의 네 꼭짓점
    - 맵 영역 테두리
    - Homography 상태
    - 검출되지 않은 마커 ID
    """

    canvas = draw_detected_markers(
        frame,
        markers
    )

    # 맵의 네 꼭짓점
    corners = get_board_polygon(
        markers,
        config
    )

    if corners is not None:

        # 맵 테두리 표시
        cv2.polylines(
            canvas,
            [np.int32(corners)],
            True,
            (0, 255, 0),
            2
        )

        # 각 꼭짓점 표시
        for i, point in enumerate(corners):

            p = tuple(np.int32(point))

            cv2.circle(
                canvas,
                p,
                5,
                (0, 0, 255),
                -1
            )

            text_position = tuple(
                np.int32(point) + [5, -5]
            )

            cv2.putText(
                canvas,
                f"P{i}",
                text_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

    # 반드시 필요한 마커 목록
    required = [
        int(i)
        for i in config["board_marker_ids"]
    ]

    # 누락된 마커 ID
    missing = [
        i
        for i in required
        if i not in markers
    ]

    # 현재 상태 표시
    status_text = (
        f"IDs: {sorted(markers)} "
        f"/ Board: {board.status}"
    )

    cv2.putText(
        canvas,
        status_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        3
    )

    cv2.putText(
        canvas,
        status_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (50, 255, 50)
        if board.status == "fresh"
        else (0, 0, 255),
        2
    )

    # 누락된 마커 표시
    if missing:

        cv2.putText(
            canvas,
            f"Missing corner IDs: {missing}",
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    return canvas


# ============================================================
# 8. 이미지 한 장으로 Homography 실행
# ============================================================

def run_image(
    args: argparse.Namespace,
    config: dict,
    detector: MarkerDetector,
    board: BoardTracker,
    calibration: Optional[CameraCalibration]
) -> None:

    """
    이미지 한 장을 입력받아서
    Homography 결과를 저장한다.
    """

    path = resolve_input_path(args.image)

    frame = cv2.imread(str(path))

    if frame is None:
        raise FileNotFoundError(
            f"이미지 읽기 실패: {path}"
        )

    # 렌즈 왜곡 보정
    if calibration is not None:
        frame = calibration.undistort(frame)

    # ArUco 마커 검출
    markers = detector.detect(frame)

    # Homography 계산
    H = board.update(markers)

    print(
        f"검출 ID: {sorted(markers)}"
    )

    print(
        f"보드 상태: {board.status}"
    )

    if H is None:

        missing = sorted(
            set(config["board_marker_ids"])
            - set(markers)
        )

        print(
            "Homography 계산 실패"
        )

        print(
            f"누락된 마커: {missing}"
        )

        return

    # Perspective Warp
    rectified = board.warp(
        frame,
        H
    )

    # 저장 경로
    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 영상 저장
    if not cv2.imwrite(
        str(output),
        rectified
    ):
        raise OSError(
            f"이미지 저장 실패: {output}"
        )

    print("\nHomography Matrix:")

    print(H)

    print(
        f"\n결과 저장: {output.resolve()}"
    )

    # 결과를 화면에 표시
    if args.show:

        overlay = draw_board_overlay(
            frame,
            markers,
            board,
            config
        )

        cv2.imshow(
            "ArUco + Board",
            overlay
        )

        cv2.imshow(
            "Rectified 5x5",
            rectified
        )

        cv2.waitKey(0)

        cv2.destroyAllWindows()


# ============================================================
# 9. 웹캠 실시간 Homography 실행
# ============================================================

def run_camera(
    args: argparse.Namespace,
    config: dict,
    detector: MarkerDetector,
    board: BoardTracker,
    calibration: Optional[CameraCalibration]
) -> None:

    """
    웹캠 영상을 입력받아 실시간으로
    Homography를 수행한다.

    조작:
    Q : 종료
    S : 현재 보정 영상 및 H 저장
    """

    # Windows 카메라 백엔드 설정
    backend = {

        "auto": cv2.CAP_ANY,

        "dshow": getattr(
            cv2,
            "CAP_DSHOW",
            cv2.CAP_ANY
        ),

        "msmf": getattr(
            cv2,
            "CAP_MSMF",
            cv2.CAP_ANY
        ),

    }[args.backend]

    # 카메라 열기
    cap = cv2.VideoCapture(
        args.camera,
        backend
    )

    # 선택한 백엔드로 실패하면 기본 API 재시도
    if (
        not cap.isOpened()
        and args.backend != "auto"
    ):

        cap.release()

        print(
            "선택한 카메라 백엔드 실패. "
            "기본 API로 재시도합니다."
        )

        cap = cv2.VideoCapture(
            args.camera
        )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"카메라 {args.camera}번 열기 실패"
        )

    # Calibration 결과의 해상도 사용
    if calibration is not None:

        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            calibration.width
        )

        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            calibration.height
        )

    print("\n실시간 Homography 시작")

    print("Q : 종료")

    print("S : 결과 저장\n")

    last_rectified: Optional[np.ndarray] = None

    last_H: Optional[np.ndarray] = None

    try:

        while True:

            # 웹캠 프레임 읽기
            ok, frame = cap.read()

            if not ok:

                print(
                    "웹캠 프레임 읽기 실패"
                )

                break

            # 카메라 렌즈 왜곡 보정
            if calibration is not None:

                try:

                    frame = calibration.undistort(
                        frame
                    )

                except ValueError as exc:

                    print(
                        f"Calibration 오류: {exc}"
                    )

                    break

            # ArUco 검출
            markers = detector.detect(
                frame
            )

            # Homography 갱신
            H = board.update(
                markers
            )

            # 원본 화면에 검출 결과 표시
            view = draw_board_overlay(
                frame,
                markers,
                board,
                config
            )

            # Homography 성공 시
            if H is not None:

                # 정면 영상 생성
                rectified = board.warp(
                    frame,
                    H
                )

                last_rectified = rectified

                last_H = H

                # 정면 영상 출력
                cv2.imshow(
                    "Rectified 5x5",
                    rectified
                )

            # 원본 웹캠 영상 출력
            cv2.imshow(
                "Camera - ArUco + Board",
                view
            )

            # 키 입력 확인
            key = cv2.waitKey(1) & 0xFF

            # Q 또는 ESC 종료
            if key in (
                ord("q"),
                27
            ):
                break

            # S 키로 결과 저장
            if key == ord("s"):

                if (
                    last_rectified is None
                    or last_H is None
                ):

                    print(
                        "저장할 Homography가 없습니다."
                    )

                    continue

                # 저장할 이미지 경로
                out = Path(args.output)

                out.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # 정면 영상 저장
                success = cv2.imwrite(
                    str(out),
                    last_rectified
                )

                if success:

                    # Homography 행렬도 저장
                    np.save(
                        str(
                            out.with_suffix(".npy")
                        ),
                        last_H
                    )

                    print(
                        f"이미지 저장: {out.resolve()}"
                    )

                    print(
                        "Homography Matrix 저장 완료"
                    )

                else:

                    print(
                        f"저장 실패: {out}"
                    )

    finally:

        # 웹캠 자원 해제
        cap.release()

        # OpenCV 창 닫기
        cv2.destroyAllWindows()


# ============================================================
# 10. 메인 함수
# ============================================================

def main() -> None:

    """
    프로그램 실행 옵션 설정
    """

    parser = argparse.ArgumentParser(
        description=(
            "4개의 ArUco 마커를 이용한 "
            "5x5 Homography"
        )
    )

    # 이미지 모드 / 카메라 모드
    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--image",
        help="입력 이미지 경로"
    )

    group.add_argument(
        "--camera",
        type=int,
        default=0,
        help="웹캠 번호"
    )

    # Windows 카메라 백엔드
    parser.add_argument(
        "--backend",
        choices=[
            "auto",
            "dshow",
            "msmf"
        ],
        default="auto"
    )

    # 출력 이미지 경로
    parser.add_argument(
        "--output",
        default=str(
            ROOT / "output" / "rectified.png"
        )
    )

    # 설정 파일
    parser.add_argument(
        "--config",
        help="JSON 설정 파일"
    )

    # Calibration 결과
    parser.add_argument(
        "--calibration",
        help="camera_calibration.json 경로"
    )

    # 이미지 모드에서 결과 출력 여부
    parser.add_argument(
        "--show",
        action="store_true"
    )

    args = parser.parse_args()

    # 설정값 읽기
    config = make_config(
        args.config
    )

    # ArUco 검출기 생성
    detector = MarkerDetector(
        config["aruco_dictionary"]
    )

    # BoardTracker 생성
    board = BoardTracker(
        config
    )

    # Calibration 결과 읽기
    calibration = None

    if args.calibration:

        calibration_path = resolve_input_path(
            args.calibration
        )

        calibration = CameraCalibration.load(
            str(calibration_path)
        )

    # 이미지 모드
    if args.image:

        run_image(
            args,
            config,
            detector,
            board,
            calibration
        )

    # 카메라 모드
    else:

        run_camera(
            args,
            config,
            detector,
            board,
            calibration
        )


# ============================================================
# 11. 프로그램 시작
# ============================================================

if __name__ == "__main__":

    main()
