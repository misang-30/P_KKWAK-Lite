#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ArUco 마커 검출 전용 모듈. detect()는 마커 ID -> 4개 꼭짓점을 반환합니다."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import cv2
import numpy as np


class MarkerDetector:
    """한 프레임의 모든 ArUco를 찾아 {마커ID: 4개 코너} 사전으로 반환."""

    def __init__(self, dictionary_name: str):
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("cv2.aruco가 없습니다. opencv-contrib-python을 설치하세요.")
        dictionary_id = getattr(cv2.aruco, dictionary_name, None)
        if dictionary_id is None:
            raise ValueError(f"알 수 없는 ArUco 사전 이름: {dictionary_name}")
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        # OpenCV 4.7 이후 지원하는 새로운 API 우선.
        if hasattr(cv2.aruco, "ArucoDetector"):
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector = cv2.aruco.ArucoDetector(self.dictionary, params)
        else:
            self.detector = None

        self._clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
        self._robot_track=None
        self._ambiguous=set()
        self.tracking_info={}
        self.robot_marker_id=10

    def _detect_gray(self, gray):
        if self.detector is not None:
            corners_list, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners_list, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary)
        self._ambiguous=set()
        if ids is None:
            return {}
        found = {}
        ambiguous = set()
        for corners, marker_id in zip(corners_list, ids.reshape(-1)):
            marker_id = int(marker_id)
            if marker_id in found:
                ambiguous.add(marker_id)
            found[marker_id] = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        self._ambiguous=ambiguous
        return {key: value for key, value in found.items() if key not in ambiguous}

    def detect(self, frame: np.ndarray, required_ids=None) -> dict[int, np.ndarray]:
        start=time.monotonic()
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        found=self._detect_gray(gray); ambiguous=set(self._ambiguous)
        required=set(required_ids or ()); methods={str(i):'raw' for i in found}
        robot=self.robot_marker_id;old=self._robot_track
        if robot in required-found.keys()-ambiguous and old is not None and old[0].shape==gray.shape and start-old[2]<.22:
            points=old[1];center=points.mean(axis=0);radius=max(24.,float(np.ptp(points,axis=0).max())*1.8)
            x0,y0=np.maximum(0,np.floor(center-radius)).astype(int)
            x1,y1=np.minimum([gray.shape[1],gray.shape[0]],np.ceil(center+radius)).astype(int)
            if x1-x0>=16 and y1-y0>=16:
                roi=gray[y0:y1,x0:x1]
                f=self._detect_gray(cv2.resize(roi,None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR));ambiguous.update(self._ambiguous)
                if robot in f and robot not in ambiguous:
                    found[robot]=f[robot]/2+np.array([x0,y0],dtype=np.float32);methods[str(robot)]='roi'
        for mode in ('clahe','sharpen'):
            missing=required-found.keys()-ambiguous
            if not missing or time.monotonic()-start>.035:break
            enhanced=self._clahe.apply(gray) if mode=='clahe' else cv2.addWeighted(gray,1.6,cv2.GaussianBlur(gray,(3,3),0),-.6,0)
            fallback=self._detect_gray(enhanced);ambiguous.update(self._ambiguous)
            for i in missing & fallback.keys() - ambiguous:
                found[i]=fallback[i];methods[str(i)]=mode
        for i in ambiguous:found.pop(i,None);methods.pop(str(i),None)
        # Heuristic confidence for fusion. Never turn optical flow into a decoded marker.
        quality={'raw':.95,'roi':.78,'clahe':.65,'sharpen':.60}.get(methods.get(str(robot)),0.)
        self.tracking_info={'confidence':quality,'measured_ids':sorted(found),'methods':methods,'ambiguous_ids':sorted(ambiguous),'optical_flow':None}
        if robot in found:
            self._robot_track=(gray.copy(),found[robot].copy(),start)
        elif old is not None and robot not in ambiguous and old[0].shape==gray.shape and start-old[2]<=.18:
            # Relative tracking only; no decoded ID, never promote to actual observation.
            try:
                p=old[1].reshape(-1,1,2).astype(np.float32)
                q,ok,_=cv2.calcOpticalFlowPyrLK(old[0],gray,p,None,winSize=(21,21),maxLevel=3)
                if q is not None and ok is not None and np.all(ok):
                    back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,old[0],q,None,winSize=(21,21),maxLevel=3)
                    if back is not None and ok2 is not None and np.all(ok2):
                        err=float(np.max(np.linalg.norm(back-p,axis=2)));a=abs(cv2.contourArea(p));b=abs(cv2.contourArea(q))
                        if err<=1.5 and a>4 and .65<=b/a<=1.5 and cv2.isContourConvex(q) and np.max(np.linalg.norm(q-p,axis=2))<max(12.,np.ptp(p,axis=0).max()*.6):
                            self.tracking_info['optical_flow']={'source':'relative_only_not_decoded','age_s':start-old[2],'corners':q.reshape(4,2).tolist(),'fb_error_px':err}
            except (cv2.error,ValueError):pass
        self.tracking_info['detect_ms']=(time.monotonic()-start)*1000
        return found


def draw_detected_markers(frame: np.ndarray, markers: dict[int, np.ndarray]) -> np.ndarray:
    """영상에 검출 사각형과 ID를 그려서 육안으로 인식 성공 여부를 확인한다."""
    canvas = frame.copy()
    for marker_id, corners in markers.items():
        points = np.rint(corners).astype(np.int32)
        cv2.polylines(canvas, [points], True, (0, 255, 255), 2)
        center = tuple(np.rint(corners.mean(axis=0)).astype(int))
        cv2.putText(canvas, f"ID {marker_id}", center,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(canvas, f"ID {marker_id}", center,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return canvas


def generate_markers(dictionary_name: str, ids: list[int], output_dir: Path,
                     size: int = 240) -> None:
    """인쇄용 마커 PNG 생성. 검은 패턴 바깥에 흰 여백을 둬 검출률을 높인다."""
    detector = MarkerDetector(dictionary_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    max_id = detector.dictionary.bytesList.shape[0]
    for marker_id in ids:
        if not (0 <= marker_id < max_id):
            raise ValueError(f"사전 {dictionary_name}의 ID 범위: 0~{max_id-1}; 입력={marker_id}")
        # OpenCV 버전에 따라 generateImageMarker / drawMarker 중 지원되는 API 이용
        if hasattr(cv2.aruco, "generateImageMarker"):
            img = cv2.aruco.generateImageMarker(detector.dictionary, marker_id, size)
        else:
            img = cv2.aruco.drawMarker(detector.dictionary, marker_id, size)
        padded = cv2.copyMakeBorder(img, 30, 30, 30, 30,
                                    cv2.BORDER_CONSTANT, value=255)
        path = output_dir / f"aruco_{marker_id}.png"
        if not cv2.imwrite(str(path), padded):
            raise OSError(f"이미지 저장에 실패했습니다: {path}")
        print(f"[마커 생성] {path}")
    print("인쇄 시 모든 마커 크기 동일하게, 비율 유지, 흰 여백 포함!")


def main() -> None:
    parser = argparse.ArgumentParser(description="ArUco 검출 독립 실행 및 인쇄용 마커 생성")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="ArUco 이미지 생성")
    gen.add_argument("--ids", nargs="+", type=int, default=[0, 1, 2, 3, 10])
    gen.add_argument("--dictionary", default="DICT_4X4_50")
    gen.add_argument("--size", type=int, default=240)
    gen.add_argument("--output", default="markers")
    det = sub.add_parser("detect", help="영상/카메라에서 마커 검출")
    det.add_argument("--camera", type=int, default=0)
    det.add_argument("--image", help="정지 이미지 경로 (없으면 카메라)")
    det.add_argument("--dictionary", default="DICT_4X4_50")
    det.add_argument("--output", default="output/aruco_detected.png")
    args = parser.parse_args()
    if args.command == "generate":
        generate_markers(args.dictionary, args.ids, Path(args.output), args.size)
        return
    detector = MarkerDetector(args.dictionary)
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(args.image)
        markers = detector.detect(frame)
        print(f"검출된 ID: {sorted(markers)}")
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), draw_detected_markers(frame, markers))
        print(f"저장: {out}")
        return
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)  # DirectShow가 지원되지 않으면 기본 API로 재시도
    if not cap.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. --camera 번호를 바꿔보세요.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            markers = detector.detect(frame)
            display = draw_detected_markers(frame, markers)
            cv2.putText(display, f"IDs: {sorted(markers)}  Q=quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            cv2.imshow("ArUco detect", display)
            if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
