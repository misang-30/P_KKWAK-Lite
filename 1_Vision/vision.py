"""Per-frame camera observations. No GUI, planning or motor control."""
from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

import vision_core as core


class Vision:
    def __init__(self, config_path=None, *, source="camera", calibration=None,
                 map_path=None, lock_frames=3, raw=False):
        self.config = core.read_config(str(config_path or core.PROJECT_DIR / "config_5x5.json"))
        self.source = source
        self.calibration = None
        self.map_path = map_path
        if lock_frames < 0:
            raise ValueError("lock_frames must be >= 0")
        self.lock_frames = lock_frames
        if source == "demo" or raw:
            self.config["robot_geometry_correction"] = {"enabled": False}
            self.config["robot_height_correction"] = {"enabled": False}
        else:
            if calibration:
                self.calibration = core.CameraCalibration.load(str(calibration))
            elif self.config.get("auto_load_calibration"):
                path = core.PROJECT_DIR / "Calibration/camera_calibration.json"
                if path.exists():
                    self.calibration = core.CameraCalibration.load(str(path))
            core.load_configured_height_correction(self.config)
        self.session = uuid4().hex
        self.frame_index = 0
        self.map_version = 0
        self.last_time = None
        self.reset()

    def reset(self):
        self.detector = core.MarkerDetector(self.config["aruco_dictionary"])
        self.board = core.BoardTracker(self.config)
        self.reader = core.MapReader(self.config)
        if self.map_path:
            self.reader.load(Path(self.map_path))
        self.shape = None
        self.last_grid = None
        self.stable_count = 0
        self.map_version += 1

    def process(self, frame, capture_s):
        """BGR image + monotonic acquisition time -> detached JSON-compatible dict."""
        if not math.isfinite(capture_s) or (self.last_time is not None and capture_s <= self.last_time):
            raise ValueError("capture_s must increase within a session")
        self.last_time = capture_s
        if self.shape is not None and self.shape != frame.shape:
            self.reset()
        self.shape = frame.shape
        self.frame_index += 1
        robot, _, _ = core.read_one_frame(
            frame, self.detector, self.board, self.reader, self.calibration,
            self.config, render=False)
        geometry_ok = (self.board.status in {"fresh", "manual", "locked", "cached_verified"}
                       and not self.board.cache_invalid)
        grid = [row.copy() for row in self.reader.terrain]
        complete = all(core.UNKNOWN not in row for row in grid)
        if self.last_grid != grid:
            self.map_version += 1
            self.stable_count = 0
            self.last_grid = [row.copy() for row in grid]
        if geometry_ok and complete:
            self.stable_count += 1
            if self.lock_frames and self.stable_count >= self.lock_frames:
                self.reader.locked = True
        else:
            self.stable_count = 0
        if not geometry_ok:
            robot = None
        return {
            "schema": "kkwak-vision-v1", "session": self.session, "source": self.source,
            "frame_index": self.frame_index, "capture_s": float(capture_s),
            "capture_status": "ok", "grid_shape": [self.reader.rows, self.reader.cols],
            "matrix": grid, "map_version": self.map_version,
            "map_locked": self.reader.locked, "map_valid": geometry_ok and complete,
            "homography_status": self.board.status,
            "geometry_invalid": bool(self.board.cache_invalid),
            "robot": robot, "robot_detected": bool(robot and robot.get("detected")),
            "pose_valid": bool(robot and robot.get("detected") and robot.get("inside_board")),
            "camera_calibrated": self.calibration is not None,
        }

    def demo(self, clock):
        """Acquire a clear board first, then add the virtual robot."""
        clear = core.make_demo_image(self.config, False)
        limit = int(self.config.get("homography_bootstrap_frames", 12)) + self.lock_frames + 20
        for _ in range(limit):
            state = self.process(clear, clock())
            if state["map_valid"] and (not self.lock_frames or state["map_locked"]):
                break
        else:
            raise RuntimeError("Synthetic board did not stabilize")
        frame = core.make_demo_image(self.config, True)
        return frame, self.process(frame, clock())
