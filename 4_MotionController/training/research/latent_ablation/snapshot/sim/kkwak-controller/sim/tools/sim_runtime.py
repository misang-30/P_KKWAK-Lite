"""펌웨어와 같은 규칙으로 동작 목록을 실행하는 시뮬레이터 실행기 (파이썬, 검증·튜닝용).

브라우저 시뮬레이터(sim/web/firmware.js)와 같은 규칙:
- 반복 명령(forward/backward/left/right)은 다른 명령이 올 때까지 다시 실행, 나머지 동작은 한 번 후 명령 비움
- setServoAngle: 걷기·회전 중에는 보폭/발 들기/회전 비율 적용(gait-tuning.h), subtrim 없음, 10~170 제한, 그 뒤 모터 간 지연
- pressingCheck: frameDelay 기다림. 명령이 바뀌면 서기(1) 후 중단, 비상정지면 그냥 중단
- stop: 모든 서보 힘 빼기(PWM OFF)
- 서보: 목표각으로 최대 속도(rad/s) 제한해 움직이고, 위치 제어 구동기가 따라감
"""
import json
import math
import pathlib

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
JOINTS = ["R1", "R2", "L1", "L2", "R3", "R4", "L3", "L4"]
LOOP = {"forward", "backward", "left", "right"}
GAIT_NEUTRAL = {"R1": 135, "R2": 45, "L1": 45, "L2": 135, "R3": 170, "R4": 10, "L3": 10, "L4": 170}
FOOT_GEOM_GROUPS = (
    ("foot_R3", "tip_R3"),
    ("foot_R4", "tip_R4"),
    ("foot_L3", "tip_L3"),
    ("foot_L4", "tip_L4"),
)


class FirmwareSim:
    def __init__(self, model_path=ROOT / "model" / "kkwak.xml", servo_speed=8.7):
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        with open(ROOT / "model" / "joints.json", encoding="utf-8") as stream:
            info = json.load(stream)
        self.stand = info["stand"]
        with open(ROOT / "model" / "motions.json", encoding="utf-8") as stream:
            self.motions = json.load(stream)
        self.settings = {"frameDelay": 100, "walkCycles": 10, "motorCurrentDelay": 20,
                         "strideScale": 100, "liftScale": 100, "turnScale": 100,
                         "runtimeSpeedPct": 100}
        self.servo_speed = servo_speed
        self.gain = self.m.actuator_gainprm[:, 0].copy()
        self.bias = self.m.actuator_biasprm[:, 1].copy()
        joint_ids = [self.m.joint(name).id for name in JOINTS]
        self._joint_qpos_ids = self.m.jnt_qposadr[joint_ids].copy()
        self._joint_dof_ids = self.m.jnt_dofadr[joint_ids].copy()
        self._torso_id = self.m.body("torso").id
        self._floor_id = self.m.geom("floor").id
        self._foot_site_ids = [self.m.site("tip_" + name).id for name in JOINTS[4:]]
        self._foot_geom_ids = {
            self.m.geom(name).id: index
            for index, group in enumerate(FOOT_GEOM_GROUPS) for name in group
        }
        self._foot_geom_bounds = self._build_foot_geom_bounds()
        self.reset()

    def _build_foot_geom_bounds(self):
        """Cache local bounds for the real foot meshes and tip spheres.

        MuJoCo exposes geom poses in world coordinates, but not a ready-made
        world AABB.  These local bounds let :meth:`foot_footprints` construct
        a conservative world AABB without transforming thousands of STL
        vertices on every 1 ms physics step.
        """
        bounds = []
        for group in FOOT_GEOM_GROUPS:
            items = []
            for name in group:
                gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)
                if gid < 0:
                    raise RuntimeError(f"missing required foot geom: {name}")
                if self.m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh_id = int(self.m.geom_dataid[gid])
                    start = int(self.m.mesh_vertadr[mesh_id])
                    count = int(self.m.mesh_vertnum[mesh_id])
                    vertices = np.asarray(self.m.mesh_vert[start:start + count], dtype=float)
                    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                elif self.m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
                    radius = float(self.m.geom_size[gid, 0])
                    lo, hi = np.full(3, -radius), np.full(3, radius)
                else:
                    half = np.asarray(self.m.geom_size[gid], dtype=float)
                    lo, hi = -half, half
                items.append((gid, 0.5 * (lo + hi), 0.5 * (hi - lo)))
            bounds.append(tuple(items))
        return tuple(bounds)

    # ------------------------------------------------------------ 상태
    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.target = {ch: self.stand[ch] for ch in JOINTS}   # 논리각
        self.cmd_q = np.array([self._q(ch, self.target[ch]) for ch in JOINTS])
        self.d.ctrl[:] = self.cmd_q
        self.current = ""
        self.stopped = True
        self.limp(True)
        self.gen = None
        self.wait_until = 0.0
        self.face = "rest"
        self.control_energy = 0.0
        self.control_distance = 0.0

    def _q(self, ch, logical):
        return math.radians(min(max(logical, 10), 170) - self.stand[ch])

    def limp(self, on):
        """PWM OFF: 위치 제어 끄기 (관절은 댐핑만 남음)."""
        for i in range(self.m.nu):
            self.m.actuator_gainprm[i, 0] = 0 if on else self.gain[i]
            self.m.actuator_biasprm[i, 1] = 0 if on else self.bias[i]

    # ------------------------------------------------------------ 명령 (대시보드 /cmd 와 같은 뜻)
    def command(self, cmd):
        if cmd == "stop":
            self.current = ""; self.gen = None; self.stopped = True; self.limp(True)
            return
        self.stopped = True          # queueMotion: 진행 중 시퀀스 취소
        self.current = cmd
        self.gen = None

    # ------------------------------------------------------------ 펌웨어 함수들 (제너레이터: 기다릴 ms 를 yield)
    def _set(self, ch, a):
        if self.current in ("forward", "backward", "left", "right"):
            walk = self.current in ("forward", "backward")
            if ch in ("R1", "R2", "L1", "L2"):
                base_pct = self.settings["strideScale"] if walk else self.settings["turnScale"]
                runtime_pct = self.settings["runtimeSpeedPct"]
            else:
                base_pct = self.settings["liftScale"]
                # Firmware gait-tuning.h keeps at least 60% lift at low speed.
                runtime_pct = max(self.settings["runtimeSpeedPct"], 60)
            pct = base_pct * runtime_pct // 100
            if pct < 100:
                a = GAIT_NEUTRAL[ch] + (min(max(a, 10), 170) - GAIT_NEUTRAL[ch]) * pct // 100
        self.target[ch] = a
        yield ("delay", self.settings["motorCurrentDelay"])

    def _stand(self, face):
        for ch, a in (("R1", 135), ("R2", 45), ("L1", 45), ("L2", 135), ("R4", 0), ("R3", 180), ("L3", 0), ("L4", 180)):
            yield from self._set(ch, a)

    def _run(self, ops, cmd):
        for op in ops:
            k = op[0]
            if k == "set":
                yield from self._set(op[1], op[2])
            elif k == "wait":
                yield ("delay", self.settings[op[1]] if isinstance(op[1], str) else op[1])
            elif k == "check":
                ms = self.settings[op[1]] if isinstance(op[1], str) else op[1]
                r = yield ("check", ms, cmd)
                if r == "abort":
                    return "abort"
            elif k == "stand":
                yield from self._stand(op[1])
            elif k == "face":
                self.face = op[1]
            elif k == "loop":
                n = self.settings[op[1]] if isinstance(op[1], str) else op[1]
                for _ in range(int(n)):
                    if (yield from self._run(op[2], cmd)) == "abort":
                        return "abort"
        return "done"

    def _motion(self, cmd):
        r = yield from self._run(self.motions[cmd], cmd)
        if r != "abort" and cmd not in LOOP and self.current == cmd:
            self.current = ""

    # ------------------------------------------------------------ 시간 진행
    def step(self, dt):
        """dt 초 만큼 펌웨어 + 물리 진행."""
        t_end = self.d.time + dt
        while self.d.time < t_end:
            self._firmware_tick()
            # 서보 속도 제한
            want = np.array([self._q(ch, self.target[ch]) for ch in JOINTS])
            maxd = self.servo_speed * self.m.opt.timestep
            self.cmd_q += np.clip(want - self.cmd_q, -maxd, maxd)
            self.d.ctrl[:] = self.cmd_q
            mujoco.mj_step(self.m, self.d)
            # Diagnostic actuator work proxy.  This is not battery energy; it
            # is the integral of |joint torque * joint speed| and commanded
            # actuator travel under the MuJoCo servo model.
            joint_velocity = self.d.qvel[self._joint_dof_ids]
            self.control_energy += float(
                np.sum(np.abs(self.d.actuator_force * joint_velocity))
                * self.m.opt.timestep
            )
            self.control_distance += float(
                np.sum(np.abs(want - self.cmd_q)) * self.m.opt.timestep
            )

    def _firmware_tick(self):
        if self.d.time < self.wait_until:
            # pressingCheck 중 명령 바뀜 감지
            if self._pending and self._pending[0] == "check" and (self.stopped or self.current != self._pending[2]):
                self.wait_until = 0
            else:
                return
        if self.gen is None:
            if self.current and self.stopped is not None:
                self.stopped = False
                self.limp(False)
                self.gen = self._motion(self.current)
                self._pending = None
                self._send = None
            else:
                return
        try:
            send = None
            if self._pending and self._pending[0] == "check":
                if self.stopped:
                    send = "abort"
                elif self.current != self._pending[2]:
                    # 펌웨어: 명령이 바뀌면 서기 후 중단 (새 명령은 그 뒤 시작)
                    for ch, a in (("R1", 135), ("R2", 45), ("L1", 45), ("L2", 135), ("R4", 0), ("R3", 180), ("L3", 0), ("L4", 180)):
                        self.target[ch] = a
                    send = "abort"
            self._pending = self.gen.send(send) if self._send is not None else next(self.gen)
            self._send = True
            self.wait_until = self.d.time + self._pending[1] / 1000.0
        except StopIteration:
            self.gen = None
            self._pending = None
            self._send = None

    # ------------------------------------------------------------ 관찰
    def torso_xy_yaw(self):
        p = self.d.sensor("torso_pos").data
        q = self.d.sensor("torso_quat").data
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return p[0], p[1], yaw

    @staticmethod
    def _quat_to_rpy(q):
        """MuJoCo wxyz quaternion -> intrinsic roll, pitch, yaw."""
        w, x, y, z = [float(v) for v in q]
        sinr = 2.0 * (w * x + y * z)
        cosr = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr, cosr)
        sinp = 2.0 * (w * y - z * x)
        pitch = math.asin(min(1.0, max(-1.0, sinp)))
        yaw = math.atan2(2.0 * (w * z + x * y),
                         1.0 - 2.0 * (y * y + z * z))
        return roll, pitch, yaw

    def set_root_pose(self, x, y, yaw, *, z=None):
        """Move the settled robot without changing its joint configuration."""
        self.d.qpos[0] = float(x)
        self.d.qpos[1] = float(y)
        if z is not None:
            self.d.qpos[2] = float(z)
        half = 0.5 * float(yaw)
        self.d.qpos[3:7] = (math.cos(half), 0.0, 0.0, math.sin(half))
        self.d.qvel[:6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def set_floor_friction(self, sliding, torsional=0.01, rolling=0.001):
        """Set floor/foot contact friction for domain-randomised trials."""
        values = np.asarray([sliding, torsional, rolling], dtype=float)
        for name in ("floor", "tip_R3", "tip_R4", "tip_L3", "tip_L4"):
            gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                self.m.geom_friction[gid] = values

    def _site_linear_velocity(self, sid):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, sid, velocity, 0
        )
        return velocity[3:6]

    def foot_contacts(self):
        """Return flags, slip, and exact floor contact points for each foot."""
        ids = self._foot_geom_ids
        floor = self._floor_id
        flags = np.zeros(4, dtype=float)
        points = [[] for _ in range(4)]
        for i in range(self.d.ncon):
            contact = self.d.contact[i]
            if contact.geom1 == floor and contact.geom2 in ids:
                index = ids[contact.geom2]
                flags[index] = 1.0
                points[index].append(np.asarray(contact.pos, dtype=float).copy())
            elif contact.geom2 == floor and contact.geom1 in ids:
                index = ids[contact.geom1]
                flags[index] = 1.0
                points[index].append(np.asarray(contact.pos, dtype=float).copy())
        slip = np.asarray([
            np.linalg.norm(self._site_linear_velocity(sid)[:2]) if flags[i] else 0.0
            for i, sid in enumerate(self._foot_site_ids)
        ])
        contact_points = tuple(
            np.asarray(value, dtype=float).reshape(-1, 3) if value
            else np.empty((0, 3), dtype=float)
            for value in points
        )
        return flags, slip, contact_points

    def foot_footprints(self):
        """Return world XYZ centres and half extents of all four feet.

        Each result encloses both the printed STL foot and its collision tip.
        The XY projection is therefore suitable for checking whether any
        physical part of a foot reaches a forbidden map cell; using only the
        torso centre would miss precisely that failure mode.
        """
        centres = np.zeros((4, 3), dtype=float)
        half_extents = np.zeros((4, 3), dtype=float)
        for foot_index, items in enumerate(self._foot_geom_bounds):
            world_lo = np.full(3, np.inf)
            world_hi = np.full(3, -np.inf)
            for gid, local_center, local_half in items:
                rotation = np.asarray(self.d.geom_xmat[gid], dtype=float).reshape(3, 3)
                center = np.asarray(self.d.geom_xpos[gid], dtype=float) + rotation @ local_center
                half = np.abs(rotation) @ local_half
                world_lo = np.minimum(world_lo, center - half)
                world_hi = np.maximum(world_hi, center + half)
            centres[foot_index] = 0.5 * (world_lo + world_hi)
            half_extents[foot_index] = 0.5 * (world_hi - world_lo)
        return centres, half_extents

    def observation(self):
        """Physical state used by the MuJoCo MAPS-P1 data adapter."""
        position = self.d.sensor("torso_pos").data.copy()
        quat = self.d.sensor("torso_quat").data.copy()
        roll, pitch, yaw = self._quat_to_rpy(quat)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self._torso_id, velocity, 0
        )
        contacts, slip, contact_points = self.foot_contacts()
        foot_position, foot_half_extents = self.foot_footprints()
        joint_q = self.d.qpos[self._joint_qpos_ids]
        joint_v = self.d.qvel[self._joint_dof_ids]
        angle_limit = math.radians(55)
        tilt_exceeded = max(abs(roll), abs(pitch)) > angle_limit
        fall_reasons = tuple(name for name, triggered in (
            ("low_height", position[2] < 0.018),
            ("roll_limit", tilt_exceeded and abs(roll) > angle_limit),
            ("pitch_limit", tilt_exceeded and abs(pitch) > angle_limit),
        ) if triggered)
        return {
            "time": float(self.d.time),
            "position": position,
            "rpy": np.asarray([roll, pitch, yaw]),
            "linear_velocity": velocity[3:6].copy(),
            "angular_velocity": velocity[:3].copy(),
            "joint_position": joint_q,
            "joint_velocity": joint_v,
            "foot_contact": contacts,
            "foot_slip_speed": slip,
            "foot_contact_points": contact_points,
            "foot_position": foot_position,
            "foot_half_extents": foot_half_extents,
            "tilt": float(math.hypot(roll, pitch)),
            "fallen": bool(fall_reasons),
            "fall_reasons": fall_reasons,
            "control_energy": float(self.control_energy),
            "control_distance": float(self.control_distance),
        }


def trial(cmd, secs=5.0, **settings):
    s = FirmwareSim()
    s.settings.update(settings)
    s.command("stand"); s.step(1.0)
    x0, y0, yaw0 = s.torso_xy_yaw()
    s.command(cmd); s.step(secs)
    x, y, yaw = s.torso_xy_yaw()
    return x - x0, y - y0, math.degrees(yaw - yaw0)


if __name__ == "__main__":
    for cmd in ("forward", "backward", "left", "right"):
        dx, dy, dyaw = trial(cmd)
        print(f"{cmd:9s} 5s: dx={dx * 100:6.1f} cm  dy={dy * 100:6.1f} cm  yaw={dyaw:6.1f}°")
    dx, dy, dyaw = trial("forward", strideScale=50, liftScale=70, frameDelay=60, walkCycles=30, motorCurrentDelay=10)
    print(f"종종걸음 forward 5s: dx={dx * 100:6.1f} cm  dy={dy * 100:6.1f} cm  yaw={dyaw:6.1f}°")
