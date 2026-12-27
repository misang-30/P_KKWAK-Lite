"""Run the vision producer without importing Tk or the monitor."""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

from performance import configure_native_environment, configure_opencv
if __name__ == "__main__":
    configure_native_environment()

import cv2
from capture import open_source
from vision import Vision
from vision_core import PROJECT_DIR, save_runtime_json


def publish(folder, state, frame=None):
    save_runtime_json(folder / "state.json", state)
    if frame is not None:
        scale = min(1, 840 / max(frame.shape[:2]))
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError("Could not encode preview")
        # One atomic file keeps the JPEG and the overlaid map on the same frame.
        save_runtime_json(folder / "monitor.json", {
            **state, "jpeg": base64.b64encode(jpg).decode("ascii")})


def main():
    parser = argparse.ArgumentParser(description="KKWAK Vision")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true")
    src.add_argument("--camera", type=int, metavar="INDEX")
    src.add_argument("--video", type=Path)
    parser.add_argument("--config", type=Path)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--calibration", type=Path)
    calibration.add_argument("--raw", action="store_true", help="Disable lens and height calibration")
    parser.add_argument("--map", type=Path, dest="map_path")
    parser.add_argument("--lock-frames", type=int, default=3)
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "output/live")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    if args.demo and (args.map_path or args.calibration):
        parser.error("Demo uses its own board and does not use real camera calibration")
    configure_opencv(cv2)
    source = "demo" if args.demo else "video" if args.video else "camera"
    vision = Vision(args.config, source=source, calibration=args.calibration,
                    map_path=args.map_path, lock_frames=args.lock_frames, raw=args.raw)
    folder = args.out.resolve()
    print(f"Vision [{source}] -> {folder}", flush=True)
    def status(value):
        msg = {"schema": "kkwak-vision-v1", "source": source, "capture_status": value,
               "session": vision.session, "frame_index": vision.frame_index,
               "robot": None, "pose_valid": False, "robot_detected": False,
               "map_valid": False, "map_locked": False}
        for name in ("state.json", "monitor.json"):
            if args.no_preview and name == "monitor.json":
                msg = {**msg, "capture_status": "disabled"}
            save_runtime_json(folder / name, msg)
    status("starting")
    if args.demo:
        frame, state = vision.demo(time.perf_counter)
        publish(folder, state, None if args.no_preview else frame)
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0

    cap = open_source(str(args.video) if args.video else args.camera)
    result = "error"
    try:
        if cap is None:
            raise RuntimeError("입력을 열 수 없습니다. 카메라 번호나 영상 경로를 확인하세요.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        period = 1 / fps if args.video and 0 < fps < 240 else 0
        next_preview = 0
        busy_since = None
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            captured = time.perf_counter()
            if not ok:
                if args.video and vision.frame_index:
                    result = "ended"
                    break
                raise RuntimeError("프레임 수신 실패")
            state = vision.process(frame, captured)
            preview = not args.no_preview and captured >= next_preview
            try:
                publish(folder, state, frame if preview else None)
                busy_since = None
            except PermissionError:
                # Windows readers may briefly hold a file during replacement.
                # Never stamp an old pose with a new acquisition time.
                if busy_since is None:
                    busy_since = captured
                if captured - busy_since > 1.0:
                    raise
            if preview:
                next_preview = captured + 0.1
            if state["geometry_invalid"]:
                raise RuntimeError("보드 또는 카메라가 이동했습니다. 배치를 확인하고 다시 시작하세요.")
            if period:
                time.sleep(max(0, period - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        result = "stopped"
    finally:
        if cap is not None:
            cap.release()
        status(result)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        sys.exit(str(exc))
