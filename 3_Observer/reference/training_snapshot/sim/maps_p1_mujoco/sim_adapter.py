from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SIM_RUNTIME = ROOT / "kkwak-controller" / "sim" / "tools" / "sim_runtime.py"
MODEL_PATH = ROOT / "kkwak-controller" / "sim" / "model" / "kkwak.xml"

_spec = importlib.util.spec_from_file_location("kkwak_official_sim_runtime", SIM_RUNTIME)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load official simulator: {SIM_RUNTIME}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
FirmwareSim = _module.FirmwareSim


ACTIONS = ("stand", "forward", "backward", "left", "right")
ACTION_TO_ID = {name: index for index, name in enumerate(ACTIONS)}
ID_TO_ACTION = dict(enumerate(ACTIONS))
FOOT_NAMES = ("R3", "R4", "L3", "L4")


@dataclass(frozen=True)
class GaitProfile:
    """Persistent gait settings mirrored from the real Kkwak controller.

    ``runtimeSpeedPct`` remains an action input.  These values are the base
    NVS settings that the firmware multiplies by the runtime speed.
    """

    name: str = "real_precision_20261128"
    stride_scale: int = 35
    lift_scale: int = 60
    turn_scale: int = 35
    frame_delay_ms: int = 70
    walk_cycles: int = 30
    motor_current_delay_ms: int = 5

    def firmware_settings(self) -> dict[str, int]:
        return {
            "strideScale": int(self.stride_scale),
            "liftScale": int(self.lift_scale),
            "turnScale": int(self.turn_scale),
            "frameDelay": int(self.frame_delay_ms),
            "walkCycles": int(self.walk_cycles),
            "motorCurrentDelay": int(self.motor_current_delay_ms),
        }


REAL_ROBOT_GAIT = GaitProfile()


def wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def rotate_world_to_body(vector: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = float(vector[0]), float(vector[1])
    return np.asarray([c * x + s * y, -s * x + c * y])


def rotate_body_to_world(vector: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = float(vector[0]), float(vector[1])
    return np.asarray([c * x - s * y, s * x + c * y])


@dataclass(frozen=True)
class TransitionRecord:
    command: str
    speed: float
    duration: float
    before: dict[str, Any]
    after: dict[str, Any]
    body_delta: np.ndarray
    target: np.ndarray
    fallen: bool


class KkwakMujocoAdapter:
    """Thin, measured-state adapter around the official FirmwareSim.

    The adapter never synthesises locomotion. Every transition is produced by
    the firmware-derived 8-servo sequence and MuJoCo contacts.
    """

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        *,
        servo_speed: float = 8.7,
        gait_profile: GaitProfile = REAL_ROBOT_GAIT,
    ):
        self.sim = FirmwareSim(model_path=Path(model_path), servo_speed=float(servo_speed))
        self.gait_profile = gait_profile
        self.sim.settings.update(gait_profile.firmware_settings())
        self._base_force_range = self.sim.m.actuator_forcerange.copy()
        self._last_command = "stand"
        self._last_speed = 1.0
        self._last_duration = 0.0
        self.friction = 0.55
        self.servo_strength = 1.0

    def configure_board(self, grid: np.ndarray) -> None:
        """Colour the physical 14 cm MuJoCo board from a 5x5 map matrix.

        The board geoms are visual-only.  Contacts still occur against the
        original plane, so drawing the map cannot alter locomotion physics.
        """
        grid = np.asarray(grid, dtype=int)
        if grid.shape != (5, 5):
            raise ValueError(f"expected a 5x5 board, got {grid.shape}")
        palette = {
            1: np.asarray([0.94, 0.27, 0.23, 1.0]),
            2: np.asarray([0.94, 0.96, 0.98, 1.0]),
            3: np.asarray([0.10, 0.68, 0.32, 1.0]),
            4: np.asarray([0.16, 0.55, 0.82, 1.0]),
        }
        for row in range(5):
            for col in range(5):
                geom_id = mujoco.mj_name2id(
                    self.sim.m, mujoco.mjtObj.mjOBJ_GEOM, f"board_r{row}_c{col}"
                )
                if geom_id < 0:
                    raise RuntimeError(
                        "MuJoCo model has no physical board tiles; rebuild kkwak.xml"
                    )
                self.sim.m.geom_rgba[geom_id] = palette.get(
                    int(grid[row, col]), np.asarray([0.58, 0.64, 0.72, 1.0])
                )

    @property
    def model(self):
        return self.sim.m

    @property
    def data(self):
        return self.sim.d

    def reset(
        self,
        *,
        x: float = 0.0,
        y: float = 0.0,
        yaw: float = 0.0,
        friction: float = 0.55,
        servo_strength: float = 1.0,
        settle_seconds: float = 1.2,
    ) -> dict[str, Any]:
        self.sim.reset()
        self.friction = float(friction)
        self.servo_strength = float(servo_strength)
        self.sim.set_floor_friction(self.friction)
        self.sim.m.actuator_forcerange[:] = self._base_force_range * self.servo_strength
        # Keep the unused ball outside the 5x5 research board.
        if self.sim.m.nq >= 22:
            self.sim.d.qpos[-7:-4] = (4.0, 4.0, 0.02)
        self.sim.command("stand")
        self.sim.step(float(settle_seconds))
        self.sim.set_root_pose(float(x), float(y), float(yaw))
        self.sim.step(0.03)
        self._last_command = "stand"
        self._last_speed = 1.0
        self._last_duration = 0.0
        return self.observe()

    def set_speed(self, speed: float) -> None:
        speed = float(np.clip(speed, 0.10, 1.0))
        self.sim.settings["runtimeSpeedPct"] = int(round(100.0 * speed))
        self._last_speed = speed

    def execute(
        self,
        command: str,
        *,
        speed: float,
        duration: float,
        callback: Callable[["KkwakMujocoAdapter"], None] | None = None,
        sample_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> TransitionRecord:
        if command not in ACTION_TO_ID:
            raise ValueError(f"unsupported official gait command: {command}")
        duration = float(max(0.02, duration))
        self.set_speed(speed)
        before = self.observe()
        energy0 = before["control_energy"]
        distance0 = before["control_distance"]
        start_position = before["position"].copy()
        start_rpy = before["rpy"].copy()
        max_tilt = before["tilt"]
        slip_samples: list[float] = []
        footprint_min = np.full(2, np.inf, dtype=float)
        footprint_max = np.full(2, -np.inf, dtype=float)

        def update_footprint(snapshot: dict[str, Any]) -> None:
            nonlocal footprint_min, footprint_max
            body_xy = np.asarray(snapshot["position"], dtype=float)[:2]
            body_yaw = float(np.asarray(snapshot["rpy"], dtype=float)[2])
            centers = np.asarray(snapshot["foot_position"], dtype=float)[:, :2]
            half = np.asarray(snapshot["foot_half_extents"], dtype=float)[:, :2]
            body_centers = np.asarray([
                rotate_world_to_body(center - body_xy, body_yaw) for center in centers
            ])
            # A radius around each world AABB is conservative under body-yaw
            # rotation and preserves the complete physical STL footprint.
            radius = np.linalg.norm(half, axis=1)[:, None]
            footprint_min = np.minimum(footprint_min, np.min(body_centers - radius, axis=0))
            footprint_max = np.maximum(footprint_max, np.max(body_centers + radius, axis=0))

        update_footprint(before)
        if command == "stand":
            if self._last_command != "stand":
                self.sim.command("stand")
        elif command != self._last_command:
            self.sim.command(command)
        remaining = duration
        while remaining > 1e-9:
            dt = min(0.02, remaining)
            self.sim.step(dt)
            if callback is not None:
                callback(self)
            snapshot = self.sim.observation()
            if sample_callback is not None:
                sample_callback(snapshot)
            update_footprint(snapshot)
            max_tilt = max(max_tilt, snapshot["tilt"])
            slip_samples.append(float(np.mean(snapshot["foot_slip_speed"])))
            remaining -= dt
        self._last_command = command
        self._last_duration = duration
        after = self.observe()
        world_delta = after["position"][:2] - start_position[:2]
        body_xy = rotate_world_to_body(world_delta, float(start_rpy[2]))
        body_delta = np.asarray([
            body_xy[0],
            body_xy[1],
            after["position"][2] - start_position[2],
            float(wrap_angle(after["rpy"][0] - start_rpy[0])),
            float(wrap_angle(after["rpy"][1] - start_rpy[1])),
            float(wrap_angle(after["rpy"][2] - start_rpy[2])),
        ])
        final_body_velocity = rotate_world_to_body(
            after["linear_velocity"][:2], float(after["rpy"][2])
        )
        target = np.asarray([
            *body_delta,
            final_body_velocity[0],
            final_body_velocity[1],
            after["angular_velocity"][2],
            float(np.mean(slip_samples)) if slip_samples else 0.0,
            max_tilt,
            after["control_energy"] - energy0,
            after["control_distance"] - distance0,
            footprint_min[0], footprint_max[0],
            footprint_min[1], footprint_max[1],
        ])
        return TransitionRecord(
            command=command,
            speed=self._last_speed,
            duration=duration,
            before=before,
            after=after,
            body_delta=body_delta,
            target=target,
            fallen=bool(after["fallen"]),
        )

    def observe(self) -> dict[str, Any]:
        value = self.sim.observation()
        value["command"] = self._last_command
        value["speed"] = float(self._last_speed)
        value["duration"] = float(self._last_duration)
        value["friction"] = float(self.friction)
        value["servo_strength"] = float(self.servo_strength)
        value["gait_profile"] = self.gait_profile.name
        value["gait_settings"] = self.gait_profile.firmware_settings()
        return value

    def render(self, renderer: mujoco.Renderer, camera: mujoco.MjvCamera | None = None) -> np.ndarray:
        renderer.update_scene(self.sim.d, camera=camera)
        return renderer.render().copy()


def observation_frame(observation: dict[str, Any]) -> np.ndarray:
    """Translation-invariant physical frame for temporal encoding."""
    rpy = np.asarray(observation["rpy"], dtype=float)
    yaw = float(rpy[2])
    linear_body = rotate_world_to_body(
        np.asarray(observation["linear_velocity"], dtype=float)[:2], yaw
    )
    angular = np.asarray(observation["angular_velocity"], dtype=float)
    command = np.zeros(len(ACTIONS), dtype=float)
    command[ACTION_TO_ID.get(str(observation.get("command", "stand")), 0)] = 1.0
    return np.concatenate([
        [float(observation["position"][2]) / 0.06],
        np.sin(rpy),
        np.cos(rpy),
        linear_body / 0.30,
        [float(observation["linear_velocity"][2]) / 0.20],
        angular / 8.0,
        np.asarray(observation["joint_position"], dtype=float) / np.pi,
        np.asarray(observation["joint_velocity"], dtype=float) / 12.0,
        np.asarray(observation["foot_contact"], dtype=float),
        np.asarray(observation["foot_slip_speed"], dtype=float) / 0.50,
        command,
        [float(observation.get("speed", 1.0)),
         float(observation.get("duration", 0.0)) / 0.8,
         float(observation.get("friction", 0.55)),
         float(observation.get("servo_strength", 1.0))],
    ]).astype(np.float64)


FRAME_DIM = 46
if len(observation_frame({
    "position": np.zeros(3), "rpy": np.zeros(3),
    "linear_velocity": np.zeros(3), "angular_velocity": np.zeros(3),
    "joint_position": np.zeros(8), "joint_velocity": np.zeros(8),
    "foot_contact": np.zeros(4), "foot_slip_speed": np.zeros(4),
    "command": "stand", "speed": 1.0, "duration": 0.0,
    "friction": 0.55, "servo_strength": 1.0,
})) != FRAME_DIM:
    raise AssertionError("physical observation frame contract changed")


def action_vector(command: str, speed: float, duration: float) -> np.ndarray:
    if command not in ACTION_TO_ID:
        raise ValueError(f"unsupported official gait command: {command}")
    one_hot = np.zeros(len(ACTIONS), dtype=float)
    one_hot[ACTION_TO_ID[command]] = 1.0
    return np.concatenate([one_hot, [float(speed), float(duration)]]).astype(np.float64)

