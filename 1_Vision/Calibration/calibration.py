#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVgame 카메라 캘리브레이션 (Windows / VS Code)
================================================

[수정한 핵심 문제]
이전 버전은 매 프레임마다 체커보드 검출(SB -> 일반 -> CLAHE)을
끝낸 다음 cv2.imshow()를 호출했다. 체커보드가 안 잡힐 때 검출에
시간이 오래 걸리면 웹캠 화면 자체가 멈춘 것처럼 보일 수 있었다.

이번 버전에서는 역할을 나눈다.
  메인 스레드  : 웹캠 읽기, 실시간 화면 표시, 키보드 입력
  작업 스레드  : 체커보드 코너 검출 (느려도 화면 표시는 계속됨)

검출 결과를 얻으면 '검출한 바로 그 프레임'과 코너를 함께 보관한다.
Space를 누르면 현재 화면을 막연히 저장하지 않고, 검출 결과와
좌표가 일치하는 프레임만 저장한다.

[준비]
  pip install opencv-contrib-python numpy

[실행]
  python calibration.py --camera 0 --cols 8 --rows 6 --captures 18
  python calibration.py --camera 0 --backend dshow --probe
  python calibration.py --camera 1 --backend msmf --cols 8 --rows 5
  python calibration.py --images calibration_photos --cols 9 --rows 6

[키 조작]
  SPACE  : 최근에 체커보드 검출에 성공한 프레임을 수집
  Q / ESC: 중단

[중요]
  --cols, --rows는 검은/흰 사각형 개수가 아닌 '내부 교차점' 수이다.
  10 x 7개의 사각형을 가진 보드 => --cols 9 --rows 6

[호환성]
  main.py에서 사용하던 CameraCalibration.load() / undistort()와
  보정 결과 camera_calibration.json의 키를 유지했다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np


def now_iso() -> str:
    """파일에 저장할 현지 날짜·시간 문자열."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save_json(path: Path, data: dict) -> None:
    """출력 경로가 없는 경우 폴더를 생성하고 UTF-8 JSON 저장."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_chessboard_corners(image: np.ndarray, cols: int, rows: int) -> Optional[np.ndarray]:
    """
    한 장의 사진에서 체커보드 '내부 교차점' 좌표를 검출한다.

    입력:  image = BGR/GRAY 영상, cols/rows = 내부 코너 수
    출력:  성공 -> shape=(cols*rows, 1, 2)의 float32 좌표
           실패 -> None

    1) findChessboardCornersSB: 조명/원근에 강한 Sector-Based 방식
    2) findChessboardCorners: 빠른 기본 방식으로 재시도
    3) CLAHE: 국소 명암비를 높인 영상으로 마지막 재시도

    주의: 이 함수는 CPU 사용량이 많을 수 있다. 라이브 화면을
    업데이트하는 메인 스레드에서 직접 호출하지 않는다.
    """
    if image is None or image.size == 0:
        return None
    if cols < 2 or rows < 2:
        raise ValueError("내부 코너 개수는 가로와 세로 모두 2 이상이어야 합니다.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    pattern = (int(cols), int(rows))

    # SB는 결과 자체가 서브픽셀 좌표이므로 별도 cornerSubPix가 필수는 아니다.
    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            ok, corners = cv2.findChessboardCornersSB(
                gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if ok and corners is not None:
                return np.asarray(corners, dtype=np.float32)
        except cv2.error:
            pass

    # 일반 검출기로 재시도 (SB가 실패했을 때만 수행).
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    variants = [gray, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)]
    for candidate in variants:
        try:
            ok, corners = cv2.findChessboardCorners(candidate, pattern, flags)
            if not ok or corners is None:
                continue
            # 최종 코너는 원본(gray)에서 서브픽셀 위치로 보정한다.
            criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001,
            )
            cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return np.asarray(corners, dtype=np.float32)
        except cv2.error:
            continue
    return None


def make_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """
    실제 체커보드의 3D 기준점을 만든다. 평평한 보드이므로 Z=0이다.
    예: (0,0,0), (25,0,0), (50,0,0), ... 단위 mm
    """
    if cols < 2 or rows < 2:
        raise ValueError("cols와 rows는 2 이상이어야 합니다.")
    if square_mm <= 0:
        raise ValueError("--square-mm은 양수여야 합니다.")
    obj = np.zeros((cols * rows, 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] *= float(square_mm)
    return obj


def calibrate_points(
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    cols: int,
    rows: int,
    square_mm: float,
) -> dict:
    """
    여러 장의 이미지에서 얻은 코너 좌표로 카메라 보정값 계산.
    - K: 초점거리와 주점이 들어 있는 3x3 카메라 내부행렬
    - dist: 방사/접선 렌즈 왜곡계수
    - rms: 관측 코너와 재투영 코너 사이의 전체 RMS 오차

    JSON 필드는 기존 main.py의 CameraCalibration.load()와 호환된다.
    """
    if len(image_points) < 8:
        raise RuntimeError(
            f"유효한 촬영본이 {len(image_points)}장입니다. 최소 8장, 권장 15~25장 필요합니다."
        )
    if image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError("이미지 해상도가 잘못되었습니다.")

    expected = cols * rows
    for i, corners in enumerate(image_points):
        if np.asarray(corners).reshape(-1, 2).shape[0] != expected:
            raise ValueError(f"{i + 1}번 촬영본의 코너 개수가 {expected}개가 아닙니다.")

    obj = make_object_points(cols, rows, square_mm)
    objs = [obj.copy() for _ in image_points]
    imgs = [np.asarray(p, dtype=np.float32).reshape(-1, 1, 2) for p in image_points]

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objs, imgs, image_size, None, None
    )
    if not np.isfinite(rms) or not np.all(np.isfinite(K)):
        raise RuntimeError("보정 결과가 유효하지 않습니다. 다양한 자세의 사진을 다시 촬영하세요.")

    # 각 촬영본별 재투영 오차로 이상한 사진을 나중에 확인할 수 있도록 한다.
    errors = []
    for object_xyz, image_xy, rv, tv in zip(objs, imgs, rvecs, tvecs):
        projected, _ = cv2.projectPoints(object_xyz, rv, tv, K, dist)
        pixel_error = np.linalg.norm(
            image_xy.reshape(-1, 2) - projected.reshape(-1, 2), axis=1
        )
        errors.append(float(np.mean(pixel_error)))

    return {
        "created_at": now_iso(),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "chessboard_inner_corners": [int(cols), int(rows)],
        "square_mm": float(square_mm),
        "valid_images": len(image_points),
        "rms_reprojection_error_px": float(rms),
        "mean_per_image_error_px": float(np.mean(errors)),
        "per_image_mean_errors_px": errors,
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.reshape(-1).tolist(),
    }


def calibrate_images(images: list[np.ndarray], cols: int, rows: int, square_mm: float) -> dict:
    """이미 수집한 사진 배열 목록을 이용해 캘리브레이션 (기존 함수명 유지)."""
    points: list[np.ndarray] = []
    size = None
    for image in images:
        if image is None:
            continue
        h, w = image.shape[:2]
        if size is None:
            size = (w, h)
        if size != (w, h):
            raise ValueError("캘리브레이션 사진의 해상도가 모두 같아야 합니다.")
        corners = detect_chessboard_corners(image, cols, rows)
        if corners is not None:
            points.append(corners)
    if size is None:
        raise RuntimeError("입력 이미지가 없습니다.")
    return calibrate_points(points, size, cols, rows, square_mm)


@dataclass(frozen=True)
class DetectionResult:
    """검출 좌표와 반드시 같은 시점의 프레임을 묶어 보관한다."""

    frame_id: int
    frame: np.ndarray
    corners: Optional[np.ndarray]
    captured_at: float  # monotonic: 메인 스레드에서 프레임을 얻은 시각
    processed_at: float  # 검출 종료 시각


class AsyncChessboardDetector:
    """
    실시간 영상 표시를 방해하지 않는 비동기 체커보드 검출기.

    - 메인 스레드는 submit()으로 최신 프레임을 전달하고 곧바로 반환.
    - 검출 스레드는 입력 프레임 1장만 보유한다. 쌓인 프레임을
      줄줄이 처리하지 않고, 다음 검사에는 가장 새로운 프레임을 쓴다.
    - latest()는 메인 스레드에서 안전하게 읽을 수 있는 결과를 돌려준다.
    """

    def __init__(
        self,
        cols: int,
        rows: int,
        max_side: int = 1200,
        detect_fn: Optional[Callable[[np.ndarray, int, int], Optional[np.ndarray]]] = None,
    ) -> None:
        self.cols = cols
        self.rows = rows
        self.max_side = max_side
        self.detect_fn = detect_fn or detect_chessboard_corners
        self._condition = threading.Condition()
        self._pending: Optional[tuple[int, np.ndarray, float]] = None
        self._latest: Optional[DetectionResult] = None
        self._busy = False
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run, name="CVgameChessboardDetector", daemon=True
        )
        self._thread.start()

    def submit(self, frame_id: int, frame: np.ndarray, captured_at: float) -> None:
        """오래된 처리 대기 프레임은 버리고 최신 프레임 한 장만 유지."""
        with self._condition:
            if self._stopping:
                return
            self._pending = (frame_id, frame.copy(), captured_at)
            self._condition.notify()

    def latest(self) -> tuple[Optional[DetectionResult], bool]:
        """(최근 처리 결과, 현재 검출 작업이 실행 중인지) 반환."""
        with self._condition:
            return self._latest, self._busy

    def close(self) -> None:
        """종료 신호만 보낸다. 느린 OpenCV 검출이 끝날 때까지 GUI를 기다리지 않는다."""
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify_all()
        # daemon 스레드이므로 긴 연산을 강제로 기다리지 않는다.

    def _detect_scaled(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        고해상도 프레임은 검출용으로만 축소해 연산량을 줄인다.
        최종 코너 좌표는 원본 영상 픽셀 기준으로 복원한다.
        """
        h, w = frame.shape[:2]
        if self.max_side > 0 and max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            small = cv2.resize(frame, (round(w * scale), round(h * scale)),
                               interpolation=cv2.INTER_AREA)
            corners = self.detect_fn(small, self.cols, self.rows)
            if corners is None:
                return None
            # 실제 리사이즈의 가로/세로 배율을 정확히 이용한다.
            corners = np.asarray(corners, dtype=np.float32).copy()
            corners[:, :, 0] *= w / small.shape[1]
            corners[:, :, 1] *= h / small.shape[0]
            return corners
        return self.detect_fn(frame, self.cols, self.rows)

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                frame_id, frame, captured_at = self._pending
                self._pending = None
                self._busy = True

            try:
                corners = self._detect_scaled(frame)
            except (cv2.error, ValueError) as exc:
                print(f"[검출 오류] {exc}")
                corners = None

            result = DetectionResult(frame_id, frame, corners, captured_at, time.monotonic())
            with self._condition:
                self._latest = result
                self._busy = False


def _backend_modes(choice: str) -> list[tuple[str, int]]:
    """Windows에서 장치 드라이버별 백엔드를 시도한다."""
    modes = {"auto": cv2.CAP_ANY}
    if sys.platform.startswith("win"):
        modes.update({"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF})
    if choice != "auto":
        if choice not in modes:
            raise ValueError(f"현재 OS에서는 {choice} 백엔드를 사용할 수 없습니다.")
        return [(choice, modes[choice])]
    # 기본 방법 먼저, Windows에서 기본 방식이 실패하면 DirectShow로 재시도.
    attempt = [("auto", modes["auto"])]
    if "dshow" in modes:
        attempt.append(("dshow", modes["dshow"]))
    return attempt


def open_camera(index: int, backend: str, width: int, height: int) -> cv2.VideoCapture:
    """카메라를 열고 첫 프레임을 얻을 수 있는지 확인한다."""
    for mode_name, mode_id in _backend_modes(backend):
        print(f"[카메라] 장치 {index}, 백엔드 {mode_name} 열기...", flush=True)
        camera = cv2.VideoCapture(index, mode_id)
        if not camera.isOpened():
            camera.release()
            continue
        if width > 0:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = camera.read()
        if ok and frame is not None:
            print(f"[카메라] 연결됨: {frame.shape[1]}x{frame.shape[0]} ({mode_name})")
            return camera
        camera.release()
    raise RuntimeError(
        f"카메라 {index}을 열지 못했습니다. Windows 카메라 앱에서 먼저 동작을 확인하고, "
        "--camera 1 또는 --backend dshow / --backend msmf를 시도하세요."
    )


def _draw_preview(window_frame: np.ndarray, detection: DetectionResult) -> None:
    """실시간 창 오른쪽 위에 '마지막 검출 결과' 미리보기를 표시한다.

    코너를 현재 라이브 영상에 그대로 그리면 프레임 시점이 달라서
    검출 코너가 잘못된 곳에 나타날 수 있다. 그래서 실제 검출한
    프레임을 작은 그림으로 삽입하고, 그 위에 코너를 그린다.
    """
    h, w = window_frame.shape[:2]
    if w < 450 or h < 260:
        return  # 영상이 작으면 정보 글자만 표시한다.
    thumbnail = detection.frame.copy()
    if detection.corners is not None:
        # 패턴 크기는 미리보기에서 직접 받지 않으므로 코너를 작은 점으로 표시.
        for pt in detection.corners.reshape(-1, 2):
            cv2.circle(thumbnail, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 255, 0), -1)
    target_w = min(240, w // 3)
    target_h = max(1, round(target_w * thumbnail.shape[0] / thumbnail.shape[1]))
    max_h = min(h // 3, 180)
    if target_h > max_h:
        target_h = max_h
        target_w = max(1, round(target_h * thumbnail.shape[1] / thumbnail.shape[0]))
    thumb = cv2.resize(thumbnail, (target_w, target_h))
    x, y = w - target_w - 12, 108
    if x < 0 or y + target_h > h:
        return
    window_frame[y:y + target_h, x:x + target_w] = thumb
    cv2.rectangle(window_frame, (x - 1, y - 1), (x + target_w, y + target_h), (255, 255, 255), 1)
    cv2.putText(window_frame, "LAST DETECTION", (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def collect_from_camera(args: argparse.Namespace) -> tuple[list[np.ndarray], tuple[int, int]]:
    """
    웹캠 화면은 최대한 매끄럽게 보여주면서 비동기로 코너를 검출한다.

    SPACE는 '검출에 성공한 프레임'의 코너만 수집하며, 같은 프레임을
    중복 촬영하지 않는다. camera probe 모드는 검출 없이 영상만 표시.
    """
    window = "CVgame - Camera Calibration (Q: quit)"
    # 카메라 검색 전에도 사용자에게 빈 창을 띄워 진행 상황을 보여준다.
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 680)
    splash = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(splash, "Opening camera...", (40, 155), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2)
    cv2.putText(splash, "Check terminal if camera fails", (40, 215),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.imshow(window, splash)
    cv2.waitKey(1)

    camera = None
    detector: Optional[AsyncChessboardDetector] = None
    points: list[np.ndarray] = []
    image_size = None
    save_dir = Path(args.capture_dir) if args.capture_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    try:
        camera = open_camera(args.camera, args.backend, args.width, args.height)
        if not args.probe:
            detector = AsyncChessboardDetector(args.cols, args.rows, args.detect_max_side)
        print("\n[조작] SPACE=성공한 코너 저장 | Q/ESC=종료")
        if args.probe:
            print("[진단 모드] 체커보드 검출 없이 웹캠 영상만 표시합니다.")
        else:
            print(f"[체커보드] 가로 {args.cols+1} x 세로 {args.rows+1}칸 "
                  f"(내부 코너 {args.cols} x {args.rows}개)")
            print("[안내] 오른쪽 작은 화면은 가장 최근에 분석된 프레임입니다.")

        last_submit_time = 0.0
        frame_id = 0
        last_saved_id = -1
        failures = 0
        while args.probe or len(points) < args.captures:
            ok, frame = camera.read()
            if not ok or frame is None:
                failures += 1
                if failures > 20:
                    raise RuntimeError("웹캠 영상 읽기가 계속 실패했습니다. 카메라 연결을 확인하세요.")
                time.sleep(0.03)
                cv2.waitKey(1)
                continue
            failures = 0
            frame_id += 1
            now = time.monotonic()
            h, w = frame.shape[:2]
            if image_size is None:
                image_size = (w, h)
            if (w, h) != image_size:
                raise RuntimeError("촬영 중 카메라 해상도가 변했습니다. 카메라 설정을 고정하세요.")

            # 프레임을 매번 분석하지 않고, 일정 간격으로 최근 영상만 전달한다.
            if detector is not None and now - last_submit_time >= args.detect_interval:
                detector.submit(frame_id, frame, now)
                last_submit_time = now

            latest, busy = detector.latest() if detector is not None else (None, False)
            display = frame.copy()
            if args.probe:
                status = "CAMERA ONLY - no chessboard detection"
                status_color = (0, 255, 0)
            elif latest is None:
                status = "DETECTOR: STARTING / ANALYZING..."
                status_color = (0, 255, 255)
            elif latest.corners is not None:
                status = f"CHESSBOARD: FOUND (frame age {now-latest.captured_at:.1f}s)"
                status_color = (0, 255, 0)
            else:
                status = "CHESSBOARD: NOT FOUND (check pattern / focus)"
                status_color = (0, 0, 255)

            cv2.putText(display, status, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, status_color, 2)
            if not args.probe:
                cv2.putText(display, f"CAPTURES: {len(points)}/{args.captures} | "
                            f"INNER CORNERS: {args.cols}x{args.rows}",
                            (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(display, f"WORKER: {'BUSY' if busy else 'IDLE'}",
                            (12, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 1)
                if latest is not None:
                    _draw_preview(display, latest)
            cv2.putText(display, "SPACE: save   Q / ESC: quit", (12, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2)

            # 가장 중요한 수정: 무거운 코너 검출과 무관하게 매 프레임 화면을 갱신.
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("[안내] 사용자가 종료했습니다.")
                break
            if key == 32 and not args.probe:
                # 검출 코너와 같은 시점의 프레임을 저장하므로 좌표가 섞이지 않는다.
                if latest is None or latest.corners is None:
                    print("[저장 실패] 체커보드를 아직 검출하지 못했습니다.")
                    continue
                age_sec = now - latest.captured_at
                if age_sec > args.max_capture_age:
                    print(f"[저장 실패] 검출한 프레임이 {age_sec:.1f}초 전입니다. "
                          "보드를 정지한 채 다시 검출해 주세요.")
                    continue
                if latest.frame_id == last_saved_id:
                    print("[저장 실패] 이미 저장한 검출 프레임입니다. 다음 분석 결과를 기다리세요.")
                    continue
                points.append(latest.corners.copy())
                last_saved_id = latest.frame_id
                print(f"[촬영 성공] {len(points)}/{args.captures}, "
                      f"검출 후 {age_sec:.1f}초, 해상도 {w}x{h}")
                if save_dir:
                    path = save_dir / f"chessboard_{len(points):03d}.png"
                    if not cv2.imwrite(str(path), latest.frame):
                        print(f"[주의] 사진 저장에 실패했습니다: {path}")
    finally:
        if detector is not None:
            detector.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()

    if image_size is None:
        raise RuntimeError("카메라 영상을 한 장도 읽지 못했습니다.")
    return points, image_size


def command_calibrate(args: argparse.Namespace) -> None:
    """사진 폴더 또는 실시간 웹캠에서 코너를 모으고 JSON으로 저장한다."""
    if args.images:
        root = Path(args.images)
        if not root.is_dir():
            raise FileNotFoundError(f"사진 폴더가 존재하지 않습니다: {root}")
        files = [p for p in sorted(root.iterdir()) if p.suffix.lower() in
                 {".jpg", ".jpeg", ".png", ".bmp"}]
        print(f"[사진 모드] {len(files)}개 파일 검사")
        image_points = []
        image_size = None
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"[실패] 사진을 읽을 수 없습니다: {path.name}")
                continue
            size = (frame.shape[1], frame.shape[0])
            if image_size is None:
                image_size = size
            if size != image_size:
                print(f"[건너뜀] 다른 해상도: {path.name}")
                continue
            corners = detect_chessboard_corners(frame, args.cols, args.rows)
            if corners is None:
                print(f"[미검출] {path.name}")
                continue
            image_points.append(corners)
            print(f"[검출 성공] {len(image_points)}장: {path.name}")
        if image_size is None:
            raise RuntimeError("사진 폴더에서 유효한 이미지를 읽지 못했습니다.")
    else:
        image_points, image_size = collect_from_camera(args)
        if args.probe:
            print("[진단 완료] 체커보드 인식 또는 JSON 저장을 수행하지 않았습니다.")
            return

    result = calibrate_points(image_points, image_size, args.cols, args.rows, args.square_mm)
    save_json(Path(args.output), result)
    print("\n========== 카메라 캘리브레이션 완료 ==========")
    print(f"출력 파일: {Path(args.output).resolve()}")
    print(f"유효 이미지: {result['valid_images']}장")
    print(f"RMS 오차: {result['rms_reprojection_error_px']:.4f} 픽셀")
    print("사용 방법: python main.py → 보정 JSON 불러오기")


@dataclass
class CameraCalibration:
    """main.py에서 사용할 보정값 불러오기/왜곡 보정 클래스 (호환 유지)."""
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray

    @classmethod
    def load(cls, path: str) -> "CameraCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        width, height = data["image_size"]
        return cls(int(width), int(height),
                   np.asarray(data["camera_matrix"], dtype=np.float64),
                   np.asarray(data["dist_coeffs"], dtype=np.float64))

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """호모그래피 계산 전에 렌즈 왜곡 제거. 해상도만 변한 경우 K를 비례 조정."""
        h, w = frame.shape[:2]
        sx, sy = w / self.width, h / self.height
        if not math.isclose(sx, sy, rel_tol=0.01):
            raise ValueError(
                f"보정 영상은 {self.width}x{self.height}인데 현재는 {w}x{h}입니다. "
                "종횡비가 다른 해상도이므로 다시 보정하세요."
            )
        # Cache only the current resolution/intrinsics. Same camera matrix and
        # bilinear remap as undistort, without rebuilding the map every frame.
        key = (w, h, self.width, self.height, self.K.tobytes(), self.dist.tobytes())
        if getattr(self, "_undistort_key", None) != key:
            scaled = self.K.copy()
            scaled[0, 0] *= sx
            scaled[0, 2] *= sx
            scaled[1, 1] *= sy
            scaled[1, 2] *= sy
            maps = cv2.initUndistortRectifyMap(scaled, self.dist, None, scaled,
                                               (w, h), cv2.CV_16SC2)
            self._undistort_maps = maps
            self._undistort_key = key
        return cv2.remap(frame, *self._undistort_maps, interpolation=cv2.INTER_LINEAR)


def main() -> None:
    parser = argparse.ArgumentParser(description="CVgame - 실시간 카메라 캘리브레이션")
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호 (기본 0)")
    parser.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto",
                        help="카메라 연결 방식; Windows에서 dshow/msmf 선택 가능")
    parser.add_argument("--probe", action="store_true",
                        help="체커보드 검출 없이 웹캠 출력만 테스트")
    parser.add_argument("--images", type=str, help="웹캠 대신 체커보드 사진이 담긴 폴더 사용")
    parser.add_argument("--cols", type=int, default=9, help="가로 내부 교차점 수 (기본 9)")
    parser.add_argument("--rows", type=int, default=6, help="세로 내부 교차점 수 (기본 6)")
    parser.add_argument("--captures", type=int, default=18, help="필요한 사진 수 (최소 8)")
    parser.add_argument("--square-mm", type=float, default=25.0,
                        help="사각형 한 변의 길이 (mm, 기본 25)")
    parser.add_argument("--width", type=int, default=0, help="요청할 카메라 가로 해상도")
    parser.add_argument("--height", type=int, default=0, help="요청할 카메라 세로 해상도")
    parser.add_argument("--capture-dir", type=str, help="수집한 원본 사진을 저장할 폴더")
    parser.add_argument("--output", type=str, default="camera_calibration.json",
                        help="보정 JSON 저장 파일")
    parser.add_argument("--detect-interval", type=float, default=0.5,
                        help="검출용 새 프레임을 전달하는 최소 간격(초)")
    parser.add_argument("--detect-max-side", type=int, default=1200,
                        help="검출용 최대 영상 길이(픽셀, 0이면 축소 안 함)")
    parser.add_argument("--max-capture-age", type=float, default=5.0,
                        help="SPACE 촬영에 사용할 검출 프레임의 최대 경과 시간(초)")
    args = parser.parse_args()
    if args.cols < 2 or args.rows < 2:
        parser.error("--cols, --rows는 2 이상이어야 합니다.")
    if args.square_mm <= 0 or args.captures < 8:
        parser.error("--square-mm은 양수, --captures는 8 이상이어야 합니다.")
    if args.detect_interval <= 0 or args.max_capture_age <= 0:
        parser.error("--detect-interval과 --max-capture-age는 0보다 커야 합니다.")
    if args.images and args.probe:
        parser.error("--images와 --probe는 함께 사용할 수 없습니다.")

    try:
        command_calibrate(args)
    except (RuntimeError, OSError, ValueError, cv2.error) as err:
        parser.exit(1, f"[실행 실패] {err}\n")


if __name__ == "__main__":
    main()
