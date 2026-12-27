from kkwak_comm.core.recovery import RecoverableFault
class LinkTimingFault(RecoverableFault):
    """Transient ACK or scheduling timeout, not an explicit firmware rejection."""

class WaypointStall(RecoverableFault):
    """Position progress timed out; only bounded stopped replanning is allowed."""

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


