from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener, ProxyHandler


WALK_COMMANDS = {"forward", "backward", "left", "right"}
CENTERING_STATUSES = {"centering_goal", "centering_blue", "centering_turn"}


class KkwakConnectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class PhysicalDecision:
    command: str
    target_cell: tuple[int, int] | None
    heading_error_degrees: float
    reason: str
    mlp_linear: float
    mlp_angular: float
    speed_scale: float

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["target_cell"] = list(self.target_cell) if self.target_cell else None
        return value


class PhysicalCommandAdapter:
    """Convert an absolute grid waypoint into Kkwak's real four walking gaits.

    The physical robot has no strafe gait.  A left/right grid move is therefore
    executed as an in-place turn followed by forward walking.  Hysteresis keeps
    camera noise from rapidly alternating between turn and forward.
    """

    def __init__(
        self,
        turn_enter_degrees: float = 24.0,
        turn_exit_degrees: float = 10.0,
        turn_reverse_lock_degrees: float = 120.0,
        adaptive_speed: dict[str, Any] | None = None,
        minimum_speed_scale: float = 0.0,
    ):
        if not 0.0 <= turn_exit_degrees < turn_enter_degrees < 180.0:
            raise ValueError("turn thresholds must satisfy 0 <= exit < enter < 180")
        if not turn_enter_degrees < turn_reverse_lock_degrees < 180.0:
            raise ValueError("turn reverse lock must satisfy enter < lock < 180")
        self.turn_enter = float(turn_enter_degrees)
        self.turn_exit = float(turn_exit_degrees)
        self.turn_reverse_lock = float(turn_reverse_lock_degrees)
        self.speed = adaptive_speed or {}
        self.adaptive_speed_enabled = bool(self.speed.get("enabled", True))
        if not 0.0 <= minimum_speed_scale <= 1.0:
            raise ValueError("minimum speed scale must be between 0 and 1")
        self.minimum_speed_scale = minimum_speed_scale

    def _speed_scale(self, result: dict[str, Any], command: str, error: float) -> float:
        # The floor applies only to walking and turning. Stand is decided
        # separately and retains a zero speed scale.
        scale = max(
            self.minimum_speed_scale,
            self._adaptive_speed_scale(result, command, error),
        )
        pose_filter = ((result.get("source") or {}).get("pose_filter") or {})
        if pose_filter.get("prediction_only"):
            # Continue through a brief ArUco occlusion, but do not run at full
            # speed on a predicted pose.  The configured 80% floor means this
            # becomes a deterministic 80% rather than stopping and restarting.
            scale = min(
                scale,
                float(self.speed.get("prediction_only_speed_cap", 0.80)),
            )
            scale = max(self.minimum_speed_scale, scale)
        maps_advice = result.get("maps_p1") or {}
        if maps_advice.get("active") and command == "forward":
            scale = min(scale, float(maps_advice.get("speed_cap", 1.0)))
            scale = max(self.minimum_speed_scale, scale)
        return scale

    def _adaptive_speed_scale(self, result: dict[str, Any], command: str, error: float) -> float:
        if not self.adaptive_speed_enabled:
            return 1.0
        if command in {"left", "right"}:
            a = abs(error)
            scale = 0.70 if a >= 45.0 else 0.45 if a >= 20.0 else 0.20
            if result.get("status") in CENTERING_STATUSES:
                scale = min(scale, float(self.speed.get("near_goal_turn_speed_cap", 0.30)))
            return scale
        if result.get("status") not in CENTERING_STATUSES:
            return 1.0
        source = result.get("source") or {}
        target = ((result.get("behavior") or {}).get("target_cell"))
        xy = source.get("robot_xy_cells")
        if target is None or xy is None:
            return 0.45
        distance = ((target[1] + 0.5 - xy[0]) ** 2 + (target[0] + 0.5 - xy[1]) ** 2) ** 0.5
        if distance > float(self.speed.get("far_distance_cells", 0.50)):
            return float(self.speed.get("far_speed", 1.0))
        if distance > float(self.speed.get("medium_distance_cells", 0.35)):
            return float(self.speed.get("medium_speed", 0.70))
        if distance > float(self.speed.get("near_distance_cells", 0.25)):
            return float(self.speed.get("near_speed", 0.45))
        return float(self.speed.get("creep_speed", 0.20))

    def decide(self, result: dict[str, Any], previous_command: str = "stand") -> PhysicalDecision:
        behavior = result.get("behavior") or {}
        target_value = behavior.get("target_cell")
        target = tuple(target_value) if target_value is not None else None
        error = float(behavior.get("heading_error_degrees") or 0.0)
        linear = float(behavior.get("normalized_linear") or 0.0)
        angular = float(behavior.get("normalized_angular") or 0.0)

        if result.get("status") not in {"tracking", *CENTERING_STATUSES} or target is None:
            return PhysicalDecision("stand", target, error, "goal_or_no_safe_route", linear, angular, 0.0)

        threshold = self.turn_exit if previous_command in {"left", "right"} else self.turn_enter
        if abs(error) > threshold:
            # Directly behind the robot, +180 and -180 are the same bearing.
            # Small camera noise can therefore flip the sign every frame.  Lock
            # the first chosen turn direction until the error leaves this
            # ambiguous rear sector.
            if (
                previous_command in {"left", "right"}
                and abs(error) >= self.turn_reverse_lock
            ):
                return PhysicalDecision(
                    previous_command,
                    target,
                    error,
                    "rear_bearing_turn_direction_lock",
                    linear,
                    angular,
                    self._speed_scale(result, previous_command, error),
                )
            command = "right" if error > 0.0 else "left"
            return PhysicalDecision(command, target, error, "turn_to_waypoint", linear, angular, self._speed_scale(result, command, error))

        # Translation uses Kkwak's original firmware gait.  The policy supplies
        # only the next grid waypoint; this adapter aligns the body first.
        return PhysicalDecision(
            "forward", target, error, "official_gait_forward_after_alignment", linear, angular,
            self._speed_scale(result, "forward", error),
        )


class KkwakControllerClient:
    """Small standard-library client for the official Kkwak controller server."""

    def __init__(
        self,
        controller_url: str = "http://127.0.0.1:8800",
        robot_host: str | None = None,
        timeout_seconds: float = 4.0,
        direct: bool = False,
        expected_id: str | None = None,
    ):
        self.controller_url = controller_url.rstrip("/")
        self.robot_host = robot_host.strip() if robot_host else None
        self.timeout_seconds = float(timeout_seconds)
        self.opener = build_opener(ProxyHandler({}))
        self.direct = direct
        self.expected_id = expected_id

    @property
    def robot_prefix(self) -> str:
        if self.direct:
            return ""
        if self.robot_host:
            host = quote(self.robot_host, safe=".-:")
            return f"/r/{host}"
        return "/robot"

    def _request(
        self,
        path: str,
        *,
        method: str = "GET",
        timeout_seconds: float | None = None,
    ) -> tuple[int, float, dict[str, Any] | str]:
        request = Request(self.controller_url + path, method=method)
        started = time.perf_counter()
        try:
            with self.opener.open(
                request,
                timeout=self.timeout_seconds if timeout_seconds is None else timeout_seconds,
            ) as response:
                raw = response.read().decode("utf-8", "replace")
                code = int(response.status)
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            code = int(exc.code)
        except (URLError, OSError, TimeoutError) as exc:
            raise KkwakConnectionError(f"controller request failed: {path}: {exc}") from exc
        latency = (time.perf_counter() - started) * 1000.0
        try:
            body: dict[str, Any] | str = json.loads(raw)
        except json.JSONDecodeError:
            body = raw
        if not 200 <= code < 300:
            raise KkwakConnectionError(f"controller HTTP {code}: {body}")
        return code, latency, body

    def status(self) -> dict[str, Any]:
        _, latency, body = self._request(f"{self.robot_prefix}/api/status")
        if not isinstance(body, dict):
            raise KkwakConnectionError(f"invalid robot status: {body!r}")
        body = dict(body)
        if self.expected_id is not None and str(body.get("id")) != self.expected_id:
            raise KkwakConnectionError("Unexpected robot ID; do not actuate.")
        body["controller_latency_ms"] = round(latency, 1)
        body["controller_latency"] = f"{latency:.1f}ms"
        body["controller_url"] = self.controller_url
        body["robot_host"] = self.robot_host or "dashboard-selected"
        return body

    def discover(self) -> list[dict[str, Any]]:
        _, _, body = self._request(
            "/api/discover",
            method="POST",
            timeout_seconds=max(self.timeout_seconds, 10.0),
        )
        if not isinstance(body, dict):
            return []
        return list(body.get("robots") or [])

    def set_gait(self, settings: dict[str, int]) -> None:
        query = urlencode({key: int(value) for key, value in settings.items()})
        self._request(f"{self.robot_prefix}/setSettings?{query}")

    def walk(self, command: str, ttl_ms: int, speed_scale: float | None = None) -> None:
        if command not in WALK_COMMANDS:
            raise ValueError(f"not a Kkwak walking command: {command}")
        values = {"go": command, "ttl": int(ttl_ms)}
        if speed_scale is not None:
            values["speed"] = round(max(0.1, min(1.0, speed_scale)) * 100)
        query = urlencode(values)
        self._request(f"{self.robot_prefix}/cmd?{query}")

    def stand(self) -> None:
        self._request(f"{self.robot_prefix}/cmd?pose=stand")

    def dance(self) -> None:
        """Start Kkwak's official firmware dance sequence."""
        self._request(f"{self.robot_prefix}/cmd?pose=dance")

    def emergency_stop(self) -> None:
        self._request(f"{self.robot_prefix}/cmd?stop=1")


def validate_robot_status(status: dict[str, Any], *, require_watchdog: bool = True, require_runtime_speed: bool = False) -> None:
    if not bool(status.get("pcaReady")):
        raise KkwakConnectionError("PCA9685 servo driver is not ready")
    if require_watchdog and "goWatch" not in status:
        raise KkwakConnectionError(
            "firmware has no TTL walking watchdog; install the bundled 2026.11.19.3 firmware"
        )
    if require_runtime_speed and "runtimeSpeedPct" not in status:
        raise KkwakConnectionError(
            "firmware has no runtime adaptive-speed support; install the bundled 2026.11.28.1 firmware"
        )

