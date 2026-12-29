import json
import math
import time
from kkwak_comm.core.control_clock import control_now, camera_stamp

import numpy as np

from .camera_packet import cvgame_packet
from kkwak_comm.core.recovery import RecoverableFault, RecoveryBlocked
from .planner import (
    stand_clearance,
    geometry_valid,
    navigation_cell,
    outside,
    edge_cell_safe,
    recovery_pose_gate,
)

from .faults import (
    RedCellGameOver,
    CameraGeometryUnavailable,
    ArmViewRetry,
    CameraBoundaryViolation,
    CameraTrackingGap,
)
from .settings import CAMERA_READ_ATTEMPTS, CAMERA_READ_RETRY_S
from .deadlines import send_deadline


class PoseJumpGuard:
    """Require three consistent, distinct frames for implausible camera jumps."""

    def __init__(self, pitch):
        self.pitch = np.asarray(pitch)
        self.accepted = None
        self.pending = None
        self.count = 0

    @staticmethod
    def angle(a, b):
        return abs((a - b + np.pi) % (2 * np.pi) - np.pi)

    def accept(self, pkt, grid):
        now = np.array([pkt.x_m, pkt.y_m, pkt.yaw_rad])
        stamp = pkt.capture_s
        if self.accepted is None:
            self.accepted = (stamp, now)
            return
        last_stamp, last = self.accepted
        if stamp == last_stamp:
            return
        if stamp < last_stamp:
            raise ValueError("Capture timestamp regressed.")
        if np.linalg.norm((now[:2] - last[:2]) / self.pitch) <= 0.45 and self.angle(
            now[2], last[2]
        ) <= np.deg2rad(60):
            self.accepted = (stamp, now)
            self.pending = None
            self.count = 0
            return
        if self.pending is not None and stamp == self.pending[0]:
            raise CameraTrackingGap(
                "Repeated suspect pose; awaiting distinct frames.", stamp, grid
            )
        if (
            self.pending is not None
            and np.linalg.norm((now[:2] - self.pending[1][:2]) / self.pitch) <= 0.20
            and self.angle(now[2], self.pending[1][2]) <= np.deg2rad(25)
        ):
            self.count += 1
        else:
            self.count = 1
        self.pending = (stamp, now)
        if self.count < 3:
            raise CameraTrackingGap(
                "Pose jump; waiting for three consistent fresh frames.", stamp, grid
            )
        self.accepted = (stamp, now)
        self.pending = None
        self.count = 0


def read_camera_state(path):
    if hasattr(path, "read_record"):
        return path.read_record()
    from .camera_channel import (
        read_text_shared,
        shared_camera_record,
        ordered_camera_record,
    )

    shared = shared_camera_record(path)
    if shared is not None:
        try:
            return ordered_camera_record(path, shared)
        except FileNotFoundError:
            pass
    for attempt in range(CAMERA_READ_ATTEMPTS):
        try:
            contents = read_text_shared(path)
            return ordered_camera_record(path, json.loads(contents))
        except (PermissionError, FileNotFoundError, json.JSONDecodeError):
            if attempt == CAMERA_READ_ATTEMPTS - 1:
                raise
            # CVGame publishes by replacement. Give the filesystem a short retry window.
            time.sleep(CAMERA_READ_RETRY_S)


def get_camera(path, pitch, max_age):
    from .operator_input import checkpoint

    checkpoint()
    record = read_camera_state(path)
    if not isinstance(record, dict) or record.get("schema") != "kkwak-live-camera-v1":
        raise ValueError("Start the timestamped Observer camera.")
    capture = camera_stamp(record, time)
    now = control_now(time)
    if not np.isfinite(capture) or capture > now:
        raise ValueError("Camera capture timestamp is invalid or in the future.")
    if now - capture > max_age:
        raise RecoverableFault("Camera frame is stale.")
    if record.get("capture_status") != "ok":
        raise RecoverableFault("Camera capture is inactive.")
    if not record.get("map_locked"):
        raise ValueError("The camera map is unlocked.")
    if record.get("grid_shape") != [5, 5]:
        raise CameraGeometryUnavailable("Camera board geometry is invalid.")
    grid = np.asarray(record["matrix"])
    if (
        grid.shape != (5, 5)
        or not np.isin(grid, [1, 2, 3, 4]).all()
    ):
        raise ValueError("5×5 맵의 25칸을 모두 인식해야 합니다.")
    goals = int(np.sum(grid == 3))
    if goals != 1:
        raise ValueError(f"초록 목표 {goals}칸 · 로봇을 치우고 맵 초기화 후 목표 1칸으로 다시 읽으세요.")
    geometry = record.get("homography_status")
    if not geometry_valid(record) and geometry != "cached":
        raise CameraGeometryUnavailable("Camera board geometry is invalid.")
    robot = record.get("robot")
    if robot is None or (isinstance(robot, dict) and robot.get("detected") is False):
        raise CameraTrackingGap(
            "ArUco ID 10 was not detected.",
            capture,
            grid,
            record.get("tracking_quality"),
        )
    if not isinstance(robot, dict) or not robot.get("detected"):
        raise ValueError("Invalid robot marker data.")
    if geometry == "cached":
        raise CameraTrackingGap(
            "Camera is using the previous board geometry.", capture, grid
        )
    try:
        packet = cvgame_packet(record, capture, *pitch, allow_edge=True)
        if packet is not None:
            position = (packet.x_m, packet.y_m)
            edge_cell_safe(grid, position, pitch)
            if not robot.get("inside_board") and not outside(position, pitch):
                raise ValueError("Inconsistent board coordinates")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise CameraBoundaryViolation(record) from exc
    if (
        packet is None
        or not np.isfinite([packet.x_m, packet.y_m, packet.yaw_rad]).all()
    ):
        raise ValueError("Invalid robot marker coordinates.")
    # Only the measured centre on the locked board can end a game.
    # Fail before prediction, rearming, or issuing another servo target.
    x, y = float(robot["x_cells"]), float(robot["y_cells"])
    if 0 <= x < 5 and 0 <= y < 5 and grid[int(y), int(x)] == 1:
        raise RedCellGameOver(int(y), int(x))
    return (
        packet,
        grid,
        {
            "capture_s": capture,
            "state": {
                **{
                    k: record[k]
                    for k in (
                        "grid_shape",
                        "map_locked",
                        "homography_status",
                        "capture_status",
                        "robot",
                    )
                },
                "frame_index": record.get("frame_index"),
                "board_cache": record.get("board_cache", {}),
                "collected_blue_cells": record.get("collected_blue_cells", []),
                "tracking_quality": record.get("tracking_quality", {}),
                "producer_timing": record.get("producer_timing", {}),
            },
        },
    )


def cell_at(pose, pitch):
    col = math.floor(pose[0] / pitch[0] + 2.5)
    row = math.floor(2.5 - pose[1] / pitch[1])
    if not (0 <= row < 5 and 0 <= col < 5):
        raise ValueError("Robot outside board.")
    return row, col


def preview_start(args):
    """Read-only placement hint. This snapshot never authorizes movement."""
    pitch = (args.pitch_x, args.pitch_y)
    try:
        packet, grid, _ = get_camera(args.state, pitch, args.max_age)
        xy = np.array([packet.x_m, packet.y_m])
        row, col = edge_cell_safe(grid, xy, pitch)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(
            "Position preview unavailable. Camera will be checked again before motion.",
            exc,
            flush=True,
        )
        return
    center = np.array([col - 2, 2 - row]) * pitch
    print(
        f"Start cell ({row},{col}), center offset {1000 * np.linalg.norm(xy - center):.0f} mm.",
        flush=True,
    )


def verify_arm_view(
    args,
    pitch,
    earliest_capture,
    tracker,
    session_end,
    auto_reference=None,
    *,
    return_deadline=False,
    observation=None,
):
    if session_end is not None and control_now(time) >= session_end:
        raise ValueError("Run time expired while preparing motion.")
    try:
        packet, grid, _ = (
            observation
            if observation is not None
            else get_camera(args.state, pitch, args.max_age)
        )
    except (RecoverableFault, CameraTrackingGap, OSError, json.JSONDecodeError) as exc:
        raise ArmViewRetry(f"Camera interlock during arming: {exc}") from exc
    except (ValueError, TypeError, KeyError) as exc:
        raise RecoveryBlocked(
            f"Invalid camera geometry/pose during arming: {exc}"
        ) from exc
    if not np.array_equal(grid, tracker.grid):
        raise RecoveryBlocked("Locked map changed during arming.")
    if packet.capture_s < earliest_capture:
        raise RecoveryBlocked("Camera frame regressed during arming.")
    position = (packet.x_m, packet.y_m)
    edge_cell_safe(grid, position, pitch)
    if navigation_cell(position, pitch) != tracker.cells[0]:
        raise ArmViewRetry("Robot changed planned start cell during arming; remeasure.")
    if auto_reference is not None:
        raw = np.array([packet.x_m, packet.y_m, packet.yaw_rad])
        if (
            navigation_cell(raw, pitch) != navigation_cell(auto_reference, pitch)
            or np.linalg.norm(raw[:2] - auto_reference[:2]) > 0.035
            or PoseJumpGuard.angle(raw[2], auto_reference[2]) > math.radians(25)
        ):
            raise ArmViewRetry("Pose changed before ARM; acquire new stable reference.")
    return (
        send_deadline(packet.capture_s, session_end, args.max_age)
        if return_deadline
        else True
    )


def verify_stand_window(args, pitch, tracker, session_end, reference, first, pose):
    """After the HTTP checks, require a continuous stable set of fresh measurements."""
    until = min(session_end, control_now(time) + 0.45)
    last = first
    count = 0
    start = None
    while control_now(time) < until:
        try:
            pkt, grid, row = get_camera(args.state, pitch, args.max_age)
        except (
            RecoverableFault,
            CameraTrackingGap,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            raise ArmViewRetry(f"Stand camera unavailable: {exc}") from exc
        except (ValueError, TypeError, KeyError) as exc:
            raise RecoveryBlocked(f"Invalid camera before Stand: {exc}") from exc
        verify_arm_view(
            args,
            pitch,
            last,
            tracker,
            session_end,
            reference,
            observation=(pkt, grid, row),
        )
        if pkt.capture_s < last:
            raise RecoveryBlocked("Camera clock regressed before Stand.")
        if pkt.capture_s == last:
            time.sleep(0.006)
            continue
        xy = np.array([pkt.x_m, pkt.y_m, pkt.yaw_rad])
        clearance = stand_clearance(grid, xy, pitch)
        if clearance < 0.018:
            raise ArmViewRetry(
                f"Stand clearance {clearance * 1000:.1f} mm. Waiting stopped away from board edge."
            )
        if (
            navigation_cell(xy, pitch) != tracker.cells[0]
            or np.linalg.norm(xy[:2] - pose[:2]) > 0.009
            or PoseJumpGuard.angle(xy[2], pose[2]) > math.radians(10)
        ):
            raise ArmViewRetry(
                "Pose drifting before Stand. Waiting for stable measurements."
            )
        if reference is not None and not recovery_pose_gate(xy, reference, pitch):
            raise RecoveryBlocked("Unexpected movement before Stand.")
        if start is None or pkt.capture_s - last > 0.10:
            start = pkt.capture_s
            count = 0
        last = pkt.capture_s
        count += 1
        if count >= 3 and last - start >= 0.08 and control_now(time) - last <= 0.10:
            return True
        time.sleep(0.012)
    raise ArmViewRetry("Stand requires fresh stable marker frames.")
