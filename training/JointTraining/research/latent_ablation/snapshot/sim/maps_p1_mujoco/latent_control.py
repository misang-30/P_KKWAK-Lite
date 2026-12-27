"""Continuous, goal-attended Kkwak policy and independent MuJoCo actuator path."""
from __future__ import annotations

from collections import deque
import math
import os

import mujoco
import numpy as np
import torch
from torch import nn

from .fall_policy import FALL_CONFIRM_STEPS, posture_flags
from .sim_adapter import KkwakMujocoAdapter, rotate_world_to_body

from .hardware_profile import HardwareLink, Command
from mg90s_v6 import H, torque_step, passive_friction
from .realism import Realism, physical_target, pwm_effective_deg
from command_contract import (NEUTRAL, SCALE, normalized, PERIOD_S, PWM_S, SERVO_RATE_DEG_S, DEFAULT_STEP)
from kkwak_core.latent_control import (DT, HISTORY, OBS, TOKENS, TOKEN_DIM, LATENT, SERVO_NAMES, ACTION_SCALE, wrap, scene_tokens, LatentPolicy, load_policy)
assert DT == PERIOD_S


class DirectPlant(KkwakMujocoAdapter):
    """Reuse the verified model and sensors; motion goes directly to ctrl."""

    def __init__(self, *, legacy=None, seed=0, drop_prob=None, step=None, realism=None, motor_model=None):
        super().__init__()
        self.legacy=(os.getenv("KKWAK_SIM_PROFILE","real")=="legacy") if legacy is None else legacy
        self.realism=realism
        self.motor_model=motor_model or os.getenv("KKWAK_MOTOR_MODEL","v6")
        if self.motor_model not in ("v5","v6"): raise ValueError("unknown motor model")
        self.motor_torque=np.zeros(8)
        self.motor_work_j=0.; self.electrical_proxy_j=0.
        self.link=HardwareLink(seed=seed, realism=realism, **({} if drop_prob is None else {"drop_prob":drop_prob}),
                               step=int(os.getenv("KKWAK_STEP_DEG",str(DEFAULT_STEP))) if step is None else step)
        self.link_failed=False
        self.last_command=None
        names = tuple(self.model.actuator(i).name for i in range(self.model.nu))
        if names != SERVO_NAMES:
            raise ValueError(f"unexpected actuator ordering: {names}")
        stand = np.array([self.sim.stand[name] for name in SERVO_NAMES])
        self.q_min = np.deg2rad(10.0 - stand)
        self.q_max = np.deg2rad(170.0 - stand)
        self.neutral = np.deg2rad(np.clip(stand, 10.0, 170.0) - stand)
        if not np.array_equal(np.clip(stand,10,170),NEUTRAL):
            raise ValueError("Simulation stand/order differs from firmware")
        self.stand_deg=stand
        self.previous = np.zeros(8)
        self.sensor_history = deque(maxlen=HISTORY)
        self.last = None
        self._unstable_steps = 0
        self._unstable_s=0.
        self._base_gain=self.model.actuator_gainprm.copy()
        self._base_bias=self.model.actuator_biasprm.copy()
        self._base_mass=self.model.body_mass.copy()
        self._base_inertia=self.model.body_inertia.copy()
        self._base_ipos=self.model.body_ipos.copy()
        self._base_damping=self.model.dof_damping.copy()
        self._robot_bodies=np.flatnonzero(self.model.body_rootid==self.sim._torso_id)
        self._motor_dofs=self.sim._joint_dof_ids
        self._motor_qpos=self.sim._joint_qpos_ids
        self._base_frictionloss=self.model.dof_frictionloss.copy()
        self._motor_bodies=np.array([self.model.jnt_bodyid[self.model.joint(n).id] for n in SERVO_NAMES])

    def reset_direct(self, *, x=0., y=0., yaw=0., friction=.55, strength=1.):
        # Keep the same physical model and a settled initial servo position.
        self.model.actuator_gainprm[:]=self._base_gain
        self.model.actuator_biasprm[:]=self._base_bias
        self.model.actuator_forcerange[:]=self._base_force_range
        self.sim.reset()
        p=None if self.legacy else self.realism
        self.sim.set_floor_friction(friction if p is None else p.friction)
        self.model.body_mass[:]=self._base_mass
        self.model.body_inertia[:]=self._base_inertia
        self.model.body_ipos[:]=self._base_ipos
        self.model.dof_damping[:]=self._base_damping
        self.model.dof_frictionloss[:]=self._base_frictionloss
        self.data.qfrc_applied[:]=0.
        if p is not None:
            self.model.body_mass[self._robot_bodies]*=p.mass_scale
            self.model.body_inertia[self._robot_bodies]*=p.mass_scale
            self.model.body_ipos[self.sim._torso_id]+=p.com_offset_m
            if self.motor_model=="v6":
                self.model.body_mass[self._motor_bodies]*=p.link_mass_factor
                self.model.body_inertia[self._motor_bodies]*=np.asarray(p.link_mass_factor)[:,None]
            self.model.dof_damping[self._motor_dofs]*=p.damping_scale
            mujoco.mj_setConst(self.model,self.data)
        self.sim.m.actuator_forcerange[:] = self._base_force_range * strength * (1 if p is None else np.asarray(p.torque_scale)[:,None])
        self.sim.limp(False)
        self.data.joint("ball").qpos[:3] = (4.0, 4.0, 0.02)
        self.data.ctrl[:] = self.neutral
        self._active_target=self.neutral.copy()
        self._play_target=self.neutral.copy()
        self._pending=[]
        self.elapsed_s=0.
        self._physics_remainder=0.
        mujoco.mj_step(self.model, self.data, nstep=450)
        self.sim.set_root_pose(x, y, yaw)
        mujoco.mj_step(self.model, self.data, nstep=30)
        self.previous.fill(0.)
        self.motor_torque.fill(0.)
        self.motor_work_j=0.; self.electrical_proxy_j=0.
        if p is not None and self.motor_model=="v6":
            # Convert existing affine position actuators to unit-gain torque input.
            # MuJoCo resolves articulated inertia, gravity, contact and reaction forces.
            self.model.actuator_gainprm[:,0]=1.
            self.model.actuator_biasprm[:]=0.
            self.model.actuator_forcerange[:]=np.array([-1.,1.])
            self.data.ctrl[:]=0.
            mujoco.mj_forward(self.model,self.data)
        self.link.reset()
        self.link_failed=False
        self.last_command=None
        self._unstable_steps = 0
        self._unstable_s=0.
        self._observe_direct(count_step=False)
        row = self.sensor_vector()
        self.sensor_history.clear()
        self.sensor_history.extend([row] * HISTORY)

    def _observe_direct(self, *, count_step=True):
        self.last = self.sim.observation()
        roll, pitch = self.last["rpy"][:2]
        up_z = math.cos(roll) * math.cos(pitch)
        feet = np.count_nonzero(self.last["foot_contact"])
        high_tilt, low_support, inverted = posture_flags(self.last["position"][2], up_z, feet)
        unstable = high_tilt or low_support
        if count_step:
            self._unstable_steps = self._unstable_steps + 1 if unstable else 0
            self._unstable_s=self._unstable_s + getattr(self,"last_duration",DT) if unstable else 0.
        confirmed = self._unstable_s >= FALL_CONFIRM_STEPS*DT-1e-9
        reasons = tuple(reason for reason, triggered in (
            ("inverted", inverted),
            ("sustained_tilt", confirmed and high_tilt),
            ("low_without_support", confirmed and low_support),
        ) if triggered)
        self.last.update(fallen=bool(reasons), fall_reasons=reasons,
                         fall_unstable_steps=self._unstable_steps,
                         body_tilt_deg=math.degrees(math.acos(min(1., max(-1., up_z)))))

    def sensor_vector(self):
        value = self.last
        roll, pitch, yaw = value["rpy"]
        vx, vy = rotate_world_to_body(value["linear_velocity"][:2], yaw)
        wx, wy = rotate_world_to_body(value["angular_velocity"][:2], yaw)
        gravity = [math.sin(pitch), -math.sin(roll) * math.cos(pitch),
                   -math.cos(roll) * math.cos(pitch)]
        return np.asarray(np.r_[
            (value["joint_position"] - self.neutral) / ACTION_SCALE,
            value["joint_velocity"] / 10.,
            np.array([vx, vy, value["linear_velocity"][2]]) / [.2, .2, .25],
            np.array([wx, wy, value["angular_velocity"][2]]) / 3.,
            gravity, self.previous, value["foot_contact"], value["position"][2] / .035,
        ], dtype=np.float32)

    def body_pose(self):
        return np.r_[self.last["position"][:2], self.last["rpy"][2]]

    def direct_step(self, action, *, watch_red=None, external_enabled=None, external_duration_s=None):
        if external_enabled is not None and (self.legacy or self.realism is None or self.motor_model!="v6"):
            raise ValueError("External controller requires realistic V6 physics")
        if external_duration_s is not None and (external_enabled is None or not 0.001<=external_duration_s<=DT):
            raise ValueError("External physics duration must be in [1ms, DT]")
        action = np.asarray(action, dtype=float)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("expected eight finite normalized servo targets")
        if self.last["fallen"]:
            raise RuntimeError("trajectory ended after a fall")
        action = np.clip(action, -1., 1.)
        target = np.clip(self.neutral + action * ACTION_SCALE, self.q_min, self.q_max)
        timestep = self.model.opt.timestep
        steps = int(round(DT / timestep))
        red_contact = False
        p=None if self.legacy else self.realism
        duration=DT
        physical=(p is not None and self.motor_model=="v6")
        if self.legacy:
            limit=8.7*timestep
            old_target=target
            apply_tick=0
        else:
            old_target=np.deg2rad(self.link.angles-self.stand_deg)
            if external_enabled is None:
                command=self.link.tick(action)
            else:
                # Controller-in-loop only. UDP emulator is the sole link authority.
                # No second random loss, no synthetic watchdog refresh, no teleport.
                from command_contract import limit_angles
                angles=limit_angles(action,self.link.angles,0)
                if external_enabled:self.link.angles=angles.copy()
                command=Command(angles,self.link.angles.copy(),0.,False,not external_enabled,DT if external_duration_s is None else external_duration_s)
                if external_enabled:self.model.actuator_forcerange[:]=np.array([-1.,1.])

            self.last_command=command
            duration=command.duration
            steps=max(1,int(np.floor((duration+self._physics_remainder)/timestep+1e-9)))
            self._physics_remainder+=duration-steps*timestep
            self.link_failed=command.disabled
            target=np.deg2rad(command.accepted-self.stand_deg)
            apply_tick=int(round(command.apply_at/timestep))
            # Model the servo's finite response separately from host command slew.
            limit=np.deg2rad(SERVO_RATE_DEG_S)*timestep
            if p is not None:
                limit=np.deg2rad(p.speed_deg_s)*timestep
                if not command.lost and not command.disabled:
                    due=self.elapsed_s+command.apply_at
                    self._pending=[item for item in self._pending if item[0]<due]
                    self._pending.append((due,np.deg2rad(pwm_effective_deg(command.accepted)-self.stand_deg)))
                    self._pending.sort(key=lambda item:item[0])
            if command.disabled:
                self.model.actuator_forcerange[:]=0.
                self._pending.clear()
        for tick in range(steps):
            active_target=old_target if tick<apply_tick else target
            if p is not None:
                while self._pending and self._pending[0][0]<=self.elapsed_s+tick*timestep+1e-9:
                    _,self._active_target=self._pending.pop(0)
                self._play_target=physical_target(self._active_target,self._play_target,p.zero_deg,p.backlash_deg,self.q_min,self.q_max)
                active_target=self._play_target
                self.data.xfrc_applied[self.sim._torso_id,:3]=p.cable_force_n
            if physical:
                if self.link_failed:
                    self.motor_torque.fill(0.); self.data.ctrl[:]=0.
                else:
                    q=self.data.qpos[self._motor_qpos]; v=self.data.qvel[self._motor_dofs]
                    self.motor_torque,bus,current=torque_step(q,v,active_target,self.motor_torque,p.voltage,np.asarray(p.motor_speed_factor),np.asarray(p.motor_torque_factor),np.deg2rad(np.asarray(p.motor_deadband_us)/H["pwm_us_per_degree"]),timestep)
                    self.data.ctrl[:]=self.motor_torque
                    self.data.qfrc_applied[self._motor_dofs]=-passive_friction(v)
                    self.motor_work_j+=float(np.sum(np.abs(self.motor_torque*v)))*timestep
                    self.electrical_proxy_j+=float(np.asarray(bus*current).item())*timestep
            else:
                self.data.ctrl[:]+=np.clip(active_target-self.data.ctrl,-limit,limit)
            mujoco.mj_step(self.model,self.data)
            if watch_red is not None and ((tick+1)%10==0 or tick+1==steps):
                contacts=self.sim.foot_contacts()[2]
                red_contact |= any(
                    np.any(np.abs(points[:,None,:2]-watch_red).max(axis=2)<=.07+1e-9)
                    for points in contacts if len(points))
        self.elapsed_s+=duration
        self.last_duration=duration
        self.previous[:]=action if self.legacy else normalized(self.link.angles)
        self._observe_direct()
        self.sensor_history.append(self.sensor_vector())
        return red_contact

