from kkwak_comm.core.recovery import RecoverableFault


class RedCellGameOver(RuntimeError):
    """Terminal game event. Never enter camera or link recovery."""

    def __init__(self, row, col):
        self.cell = (row, col)
        super().__init__(f"게임 종료 · 빨간 칸 진입 ({row+1}행 {col+1}열)")

class LinkTimingFault(RecoverableFault):
    """Transient ACK or scheduling timeout, not an explicit firmware rejection."""

class WaypointStall(RecoverableFault):
    """Position progress timed out; only bounded stopped replanning is allowed."""

class WaypointTimeout(WaypointStall):
    """A measured waypoint timeout, distinct from a failed policy inference."""

    def __init__(self, target, distance, estimate_distance, stalled, elapsed):
        self.target = target
        self.detail = (f"목표 ({target[0]+1}행 {target[1]+1}열)까지 {distance*100:.1f}cm · "
                       f"{stalled:.1f}초간 진전 없음" if stalled >= 10 else
                       f"목표 ({target[0]+1}행 {target[1]+1}열)까지 {distance*100:.1f}cm · {elapsed:.1f}초 경과")
        super().__init__(f"Waypoint stalled: target={target}, measured_distance={distance:.3f}m, "
                         f"estimate_distance={estimate_distance:.3f}m, no_progress={stalled:.1f}s, elapsed={elapsed:.1f}s.")

class CameraHoldExpired(RecoverableFault):
    """Bounded missing-camera hold elapsed; eligible for camera-only auto-resume."""

class ObserverEstimateUnavailable(RecoverableFault):
    """Fresh measured camera, but observer unavailable; requires manual review."""


class CameraGeometryUnavailable(RecoverableFault):
    """No current geometry: require stopped recovery, never steer on cached data."""


class ArmViewRetry(RecoverableFault):
    """Retry pre-arm observation; after ARM use verified stopped recovery."""


class CameraBoundaryViolation(ValueError):
    def __init__(self, record):
        super().__init__("Robot marker is outside the locked board.")
        self.evidence={k:record.get(k) for k in ("capture_s","homography_status","robot","tracking_quality")}


class CameraTrackingGap(ValueError):
    def __init__(self, message, capture_s, grid, quality=None):
        super().__init__(message)
        self.capture_s = capture_s
        self.grid = grid
        self.quality = quality or {}


