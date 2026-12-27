"""Batched MuJoCo Warp plant for the 24-context, eight-servo route actor."""
import math
import os

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from .latent_control import ACTION_SCALE, DT, HISTORY, OBS, DirectPlant
from command_contract import NEUTRAL, SCALE, DEFAULT_STEP, SERVO_RATE_DEG_S, DROP_PROB, WATCHDOG_S, torch_limit
from .realism import VERSION, empirical_timing
from mg90s_v6 import H, torque_step, passive_friction
from .fall_policy import FALL_CONFIRM_STEPS, posture_flags
from .diverse_layouts import make_bank, pack_bank, audit, MAX_ROUTE, MAX_RED, FAMILIES
from .route_tensor_ops import batched_tokens, board_progress, rotate_xy, wrap
from .path_reward import path_terms


@wp.kernel(enable_backward=False)
def _slew(ctrl: wp.array2d[float], targets: wp.array2d[float], limit: wp.array2d[float]):
    world, joint = wp.tid()
    current = ctrl[world, joint]
    ctrl[world, joint] = current + wp.clamp(targets[world, joint] - current, -limit[world,joint], limit[world,joint])


@wp.kernel(enable_backward=False)
def _measure_feet(
    num_contacts: wp.array[int],
    geom: wp.array[wp.vec2i],
    world_id: wp.array[int],
    position: wp.array[wp.vec3],
    lookup: wp.array[int],
    floor: int,
    red: wp.array2d[wp.vec2],
    red_count: wp.array[int],
    flags: wp.array2d[int],
    touches: wp.array[int],
):
    i = wp.tid()
    if i >= num_contacts[0]:
        return
    ids = geom[i]
    other = int(-1)
    if ids[0] == floor:
        other = ids[1]
    elif ids[1] == floor:
        other = ids[0]
    if other < 0:
        return
    foot = lookup[other]
    if foot < 0:
        return
    world = world_id[i]
    wp.atomic_or(flags, world, foot, 1)
    xy = position[i]
    for tile in range(red_count[world]):
        center = red[world, tile]
        if wp.abs(xy[0] - center[0]) <= 0.07 and wp.abs(xy[1] - center[1]) <= 0.07:
            wp.atomic_or(touches, world, 1)


@wp.kernel(enable_backward=False)
def _record_overflow(overflow: wp.array[int], seen: wp.array[int]):
    i = wp.tid()
    seen[i] = seen[i] | overflow[i]



class WarpRoutes:
    def __init__(self, worlds, device, seed, *, red_penalty=.34, nconmax=48,
                 njmax=192, solver_iterations=8, use_graph=True, map_bank_size=4096, clean_training_link=True, physics_backend="eager"):
        if physics_backend not in ("eager", "fused", "graph"):
            raise ValueError("unknown physics backend")
        self.physics_backend = physics_backend
        self.clean_training_link=clean_training_link
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA PyTorch unavailable. Run 1_SETUP_GPU.bat.")
        self.worlds = worlds
        self.red_penalty = red_penalty
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        wp.init()
        self.wp_device = wp.get_device(device)
        wp.set_device(self.wp_device)
        self.stream = None
        if self.device.type == "cuda":
            self.stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.set_stream(self.stream)

        plant = DirectPlant()
        plant.reset_direct()
        model, data = plant.model, plant.data
        self.mj_model = model
        self.legacy=plant.legacy
        self.motor_v6=not self.legacy and os.getenv("KKWAK_MOTOR_MODEL","v6")=="v6"
        if self.motor_v6:
            model.actuator_gainprm[:,0]=1.
            model.actuator_biasprm[:]=0.
            model.actuator_forcerange[:]=np.array([-1.,1.])
            # Eager Torch+Warp path pending real GPU graph validation.
            use_graph = use_graph and physics_backend == "graph"
        self.command_step=plant.link.step
        self.slew_per_tick=(8.7 if self.legacy else math.radians(SERVO_RATE_DEG_S))*model.opt.timestep
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        model.opt.iterations = solver_iterations
        model.opt.ls_iterations = solver_iterations
        self.model = mjw.put_model(model, batch_sizes={"geom_friction": worlds,
                                                       "actuator_forcerange": worlds})
        # Avoid conditional graph nodes so the captured path has fewer driver requirements.
        self.model.opt.graph_conditional = False
        warnings = mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
        self.capacity_mask = sum(int(item) for item in mjw.OverflowType if not (item & warnings))
        self.model.opt.warn_overflow = self.capacity_mask
        self.data = mjw.make_data(model, nworld=worlds, nconmax=nconmax, njmax=njmax,
                                  nvmax=model.nv)
        self.qpos, self.qvel, self.ctrl, self.sensor, self.cvel, self.xipos, self.com = (
            wp.to_torch(getattr(self.data, name)) for name in
            ("qpos", "qvel", "ctrl", "sensordata", "cvel", "xipos", "subtree_com")
        )
        self.friction = wp.to_torch(self.model.geom_friction)
        self.force = wp.to_torch(self.model.actuator_forcerange)
        self.force_base = self.force[0].clone()
        self.neutral = self.tensor(plant.neutral)
        self.scale = self.tensor(ACTION_SCALE)
        self.lo, self.hi = self.tensor(plant.q_min), self.tensor(plant.q_max)
        self.template_qpos, self.template_qvel = self.tensor(data.qpos), self.tensor(data.qvel)
        self.template_sensor = self.tensor(plant.sensor_vector())
        self.joint_qpos = self.tensor(plant.sim._joint_qpos_ids, torch.long)
        self.joint_qvel = self.tensor(plant.sim._joint_dof_ids, torch.long)
        self.body = plant.sim._torso_id
        self.tree = model.body_rootid[self.body]
        self.floor = model.geom("floor").id
        self.floor_and_tips = [model.geom(name).id for name in
                               ("floor", "tip_R3", "tip_R4", "tip_L3", "tip_L4")]
        self.sensor_pos = int(model.sensor("torso_pos").adr[0])
        self.sensor_quat = int(model.sensor("torso_quat").adr[0])
        lookup = np.full(model.ngeom, -1, dtype=np.int32)
        for geom, index in plant.sim._foot_geom_ids.items():
            lookup[geom] = index
        self.foot_lookup = wp.array(lookup, dtype=int, device=self.wp_device)
        self.flags = wp.zeros((worlds, 4), dtype=int, device=self.wp_device)
        self.touches = wp.zeros(worlds, dtype=int, device=self.wp_device)
        self.seen_overflow = wp.zeros(worlds, dtype=int, device=self.wp_device)
        self.targets = wp.zeros((worlds, 8), dtype=float, device=self.wp_device)
        self.route = torch.zeros((worlds, MAX_ROUTE, 2), device=self.device)
        self.red = torch.zeros((worlds, MAX_RED, 2), device=self.device)
        self.grid = torch.zeros((worlds, 25), dtype=torch.long, device=self.device)
        self.visited = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.family = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.last_family = torch.zeros_like(self.family)
        self.last_early = torch.zeros(worlds, dtype=torch.bool, device=self.device)
        self.last_outside = torch.zeros_like(self.last_early)
        self.length = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.red_count = torch.zeros(worlds, dtype=torch.int32, device=self.device)
        self.warp_red = wp.from_torch(self.red, dtype=wp.vec2)
        self.warp_red_count = wp.from_torch(self.red_count)
        self.warp_targets = wp.to_torch(self.targets)
        self.warp_flags = wp.to_torch(self.flags)
        self.warp_touches = wp.to_torch(self.touches)
        self.overflow = wp.to_torch(self.seen_overflow)
        self.previous = torch.zeros_like(self.ctrl)
        self.motor_torque=torch.zeros_like(self.ctrl)
        self.motor_speed=torch.ones_like(self.ctrl)
        self.motor_strength=torch.ones_like(self.ctrl)
        self.motor_deadband=torch.full_like(self.ctrl,math.radians(1/H["pwm_us_per_degree"]))
        self.bus_voltage=torch.full((worlds,1),5.,device=self.device)
        self.applied_force=wp.to_torch(self.data.qfrc_applied) if self.motor_v6 else None
        self.speed_limit=torch.full_like(self.ctrl,self.slew_per_tick)
        self.warp_speed_limit=wp.from_torch(self.speed_limit)
        self.zero_offset=torch.zeros_like(self.ctrl)
        self.play_width=torch.zeros_like(self.ctrl)
        self.play_target=self.ctrl.clone()
        self.bad_link=torch.zeros(worlds,dtype=torch.bool,device=self.device)
        self.base_drop=torch.full((worlds,),DROP_PROB,device=self.device)
        self.burst_start=torch.full_like(self.base_drop,.01)
        if self.clean_training_link:
            self.base_drop.zero_(); self.burst_start.zero_()
        self.wall_elapsed=torch.zeros_like(self.base_drop)
        self.wall_age=torch.zeros_like(self.base_drop)
        self.neutral_deg=self.tensor(NEUTRAL)
        self.scale_deg=self.tensor(SCALE)
        self.accepted_deg=self.neutral_deg.expand_as(self.ctrl).clone()
        self.link_age=torch.zeros(worlds,device=self.device)
        self.link_failed=torch.zeros(worlds,dtype=torch.bool,device=self.device)
        self.history = torch.zeros((worlds, HISTORY, OBS), device=self.device)
        self.position = torch.zeros((worlds, 2), device=self.device)
        self.yaw = torch.zeros(worlds, device=self.device)
        self.index = torch.ones_like(self.length)
        self.elapsed = torch.zeros_like(self.index)
        self.age = torch.zeros_like(self.index)
        self.unstable_steps = torch.zeros_like(self.index)
        self.unstable_s=torch.zeros_like(self.base_drop)
        timing_path=os.getenv('KKWAK_TIMING_PROFILE')
        timing=empirical_timing(timing_path) if timing_path else None
        self.empirical_period=None if timing is None else self.tensor(timing['period_ms'])
        self.empirical_ack=None if timing is None else self.tensor(timing['ack_ms'])
        self.last_duration=DT
        self.ids = torch.arange(worlds, device=self.device)
        self.all_worlds = torch.ones(worlds, dtype=torch.bool, device=self.device)
        self.one_transition = torch.ones_like(self.ids)
        self.linear_scale = self.tensor([.20, .20, .25])
        self._fill_layout_table(seed, map_bank_size)
        self.layout_order = torch.randperm(
            map_bank_size, device=self.device, generator=self.rng)
        self.next_layout = torch.zeros((), dtype=torch.long, device=self.device)
        self.layout_id = torch.zeros_like(self.ids)
        self.waypoint_transitions = torch.zeros(
            (map_bank_size, MAX_ROUTE), dtype=torch.long, device=self.device)
        self.graph = None
        self._fast_motor = None
        if physics_backend != "eager":
            if not self.motor_v6 or self.device.type != "cuda":
                raise ValueError("fast physics requires CUDA and V6 motor physics")
            if physics_backend == "graph" and not use_graph:
                raise ValueError("graph backend conflicts with --no-graph")
            from .warp_motor_v6_fast import motor_tick, kernel_constants
            self._fast_motor = motor_tick
            self._fast_qi = self.joint_qpos.int()
            self._fast_vi = self.joint_qvel.int()
            self._fast_args = [self.data.qpos, self.data.qvel,
                               wp.from_torch(self._fast_qi), wp.from_torch(self._fast_vi),
                               self.targets, wp.from_torch(self.motor_torque), wp.from_torch(self.bus_voltage),
                               wp.from_torch(self.motor_speed), wp.from_torch(self.motor_strength),
                               wp.from_torch(self.motor_deadband), wp.from_torch(self.link_failed),
                               self.data.ctrl, self.data.qfrc_applied, *kernel_constants(model.opt.timestep)]
        if use_graph and self.stream is not None:
            rng_before_capture = self.rng.get_state()
            self.reset(self.all_worlds)
            print("Compiling kernels and capturing the GPU physics graph...", flush=True)
            self.warp_targets.copy_(self.ctrl)
            self._physics_chunk()
            with wp.ScopedCapture(stream=self.stream) as capture:
                self._physics_chunk()
            self.graph = capture.graph
            self.next_layout.zero_()
            self.rng.set_state(rng_before_capture)
        self.reset(self.all_worlds)
        self.seen_overflow.zero_()

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def _fill_layout_table(self, seed, count):
        layouts = make_bank(count, seed)
        routes, red, sizes, grids, families = pack_bank(layouts)
        self.route_bank = self.tensor(routes)
        self.red_bank = self.tensor(red)
        self.layout_sizes = self.tensor(sizes, torch.long)
        self.grid_bank = self.tensor(grids.reshape(count,25), torch.long)
        self.family_bank = self.tensor(families, torch.long)
        self.layout_audit = audit(layouts)

    def reset(self, mask):
        value = torch.rand((self.worlds, 6), device=self.device, generator=self.rng)
        count = mask.cumsum(0)
        slots = (self.next_layout + count - 1) % self.layout_order.numel()
        ids = self.layout_order[slots]
        self.next_layout.add_(count[-1])
        self.layout_id.copy_(torch.where(mask, ids, self.layout_id))
        qpos = self.template_qpos.expand_as(self.qpos).clone()
        qpos[:, :2] = self.route_bank[ids, 0] + (value[:, :2] - .5) * .040
        direction = self.route_bank[ids, 1] - self.route_bank[ids, 0]
        heading = torch.where(value[:, 2] < .55,
                              torch.atan2(direction[:, 1], direction[:, 0]) + 1.2 * (value[:, 3] - .5),
                              2. * math.pi * (value[:, 3] - .5))
        half = heading * .5
        qpos[:, 3:7] = torch.stack((half.cos(), torch.zeros_like(half),
                                     torch.zeros_like(half), half.sin()), dim=1)
        mjw.reset_data(self.model, self.data, reset=wp.from_torch(mask))
        selected = mask[:, None]
        self.qpos.copy_(torch.where(selected, qpos, self.qpos))
        self.qvel.copy_(torch.where(selected, self.template_qvel, self.qvel))
        self.ctrl.copy_(torch.where(selected, torch.zeros_like(self.ctrl) if self.motor_v6 else self.neutral, self.ctrl))
        self.motor_torque.masked_fill_(selected,0.)
        friction = torch.stack(((.48 + value[:, 4] * .16) if self.legacy else (.30 + value[:, 4] * .55), torch.full_like(half, .01),
                                torch.full_like(half, .001)), dim=1)
        self.friction[:, self.floor_and_tips] = torch.where(
            mask[:, None, None], friction[:, None], self.friction[:, self.floor_and_tips])
        voltage=4.5+value[:,5:6]*1.5
        r=torch.rand((self.worlds,8,4),device=self.device,generator=self.rng)
        torque=(.92+value[:,5,None]*.16).expand_as(self.ctrl) if self.legacy else voltage/5*(.65+.45*r[:,:,0])
        self.force.copy_(torch.where(mask[:,None,None],self.force_base if self.motor_v6 else self.force_base*torque[:,:,None],self.force))
        if self.motor_v6:
            self.bus_voltage.copy_(torch.where(selected,voltage,self.bus_voltage))
            self.motor_speed.copy_(torch.where(selected,.65+.40*r[:,:,0],self.motor_speed))
            self.motor_strength.copy_(torch.where(selected,.65+.40*(.65*r[:,:,0]+.35*r[:,:,1]),self.motor_strength))
            self.motor_deadband.copy_(torch.where(selected,((1+4*r[:,:,2])/H["pwm_us_per_degree"]).deg2rad(),self.motor_deadband))
            self.applied_force.masked_fill_(selected,0.)
        if not self.legacy:
            self.speed_limit.copy_(torch.where(selected,self.slew_per_tick*voltage/5*(.60+.45*r[:,:,1]),self.speed_limit))
            self.zero_offset.copy_(torch.where(selected,((r[:,:,2]-.5)*6).deg2rad(),self.zero_offset))
            self.play_width.copy_(torch.where(selected,r[:,:,3].deg2rad(),self.play_width))
            if not self.clean_training_link:
                self.base_drop.copy_(torch.where(mask,value[:,0]*.03,self.base_drop))
                self.burst_start.copy_(torch.where(mask,value[:,1]*.02,self.burst_start))
        self.play_target.copy_(torch.where(selected,self.neutral,self.play_target))
        self.bad_link.masked_fill_(mask,False)
        self.wall_elapsed.masked_fill_(mask,0.)
        self.wall_age.masked_fill_(mask,0.)
        self.route.copy_(torch.where(mask[:, None, None], self.route_bank[ids], self.route))
        self.red.copy_(torch.where(mask[:, None, None], self.red_bank[ids], self.red))
        self.length.copy_(torch.where(mask, self.layout_sizes[ids, 0], self.length))
        self.red_count.copy_(torch.where(mask, self.layout_sizes[ids, 1].int(), self.red_count))
        self.grid.copy_(torch.where(selected, self.grid_bank[ids], self.grid))
        self.family.copy_(torch.where(mask, self.family_bank[ids], self.family))
        self.visited.masked_fill_(mask, 0)
        self.index.masked_fill_(mask, 1)
        self.age.masked_fill_(mask, 0)
        self.unstable_steps.masked_fill_(mask, 0)
        self.unstable_s.masked_fill_(mask,0.)
        self.elapsed.masked_fill_(mask, 0)
        self.previous.masked_fill_(selected, 0.)
        self.accepted_deg.copy_(torch.where(selected,self.neutral_deg,self.accepted_deg))
        self.link_age.masked_fill_(mask,0.)
        self.link_failed.masked_fill_(mask,False)
        self.position.copy_(torch.where(selected, qpos[:, :2], self.position))
        self.yaw.copy_(torch.where(mask, heading, self.yaw))
        self.history.copy_(torch.where(mask[:, None, None], self.template_sensor, self.history))

    def _physics_chunk(self):
        for _ in range(10):
            if self._fast_motor is not None:
                wp.launch(self._fast_motor, self.worlds, self._fast_args)
            elif self.motor_v6:
                q=self.qpos[:,self.joint_qpos]; v=self.qvel[:,self.joint_qvel]
                torque,_,_=torque_step(q,v,self.warp_targets,self.motor_torque,self.bus_voltage,self.motor_speed,self.motor_strength,self.motor_deadband,self.mj_model.opt.timestep)
                self.motor_torque.copy_(torch.where(self.link_failed[:,None],0.,torque))
                self.ctrl.copy_(self.motor_torque)
                self.applied_force[:,self.joint_qvel]=-passive_friction(v)
            else:
                wp.launch(_slew, (self.worlds, 8), [self.data.ctrl, self.targets, self.warp_speed_limit])
            mjw.step(self.model, self.data)
            wp.launch(_record_overflow, self.worlds, [self.data.overflow, self.seen_overflow])
        contact = self.data.contact
        self.flags.zero_()
        wp.launch(_measure_feet, contact.geom.shape[0],
                  [self.data.nacon, contact.geom, contact.worldid, contact.pos,
                   self.foot_lookup, self.floor, self.warp_red, self.warp_red_count,
                   self.flags, self.touches])

    def inputs(self):
        return self.history, batched_tokens(self.position, self.yaw, self.route, self.length,
                                           self.index, self.red, self.red_count)

    def _observe(self):
        pos = self.sensor[:, self.sensor_pos:self.sensor_pos + 3]
        w, x, y, z = self.sensor[:, self.sensor_quat:self.sensor_quat + 4].unbind(-1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square()))
        pitch = (2 * (w * y - z * x)).clamp(-1., 1.).asin()
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        angular, linear = self.cvel[:, self.body, :3], self.cvel[:, self.body, 3:]
        linear = linear + torch.linalg.cross(angular, self.xipos[:, self.body] - self.com[:, self.tree])
        body_linear = torch.cat((rotate_xy(linear[:, :2], yaw), linear[:, 2:]), dim=1)
        body_angular = torch.cat((rotate_xy(angular[:, :2], yaw), angular[:, 2:]), dim=1)
        gravity = torch.stack((pitch.sin(), -roll.sin() * pitch.cos(),
                               -roll.cos() * pitch.cos()), dim=1)
        observation = torch.cat((
            (self.qpos[:, self.joint_qpos] - self.neutral) / self.scale,
            self.qvel[:, self.joint_qvel] / 10., body_linear / self.linear_scale,
            body_angular / 3., gravity, self.previous, self.warp_flags.float(), pos[:, 2:] / .035,
        ), dim=1)
        tilt = torch.hypot(roll, pitch)
        feet = self.warp_flags.sum(dim=1)
        high_tilt, low_support, inverted = posture_flags(pos[:, 2], -gravity[:, 2], feet)
        unstable = high_tilt | low_support
        self.unstable_steps.copy_(torch.where(unstable, self.unstable_steps + 1, 0))
        self.unstable_s.copy_(torch.where(unstable,self.unstable_s+self.last_duration,0.))
        fallen = inverted | (self.unstable_s >= FALL_CONFIRM_STEPS*DT-1e-7)
        return pos[:, :2], yaw, observation, tilt, fallen

    def step(self, action, *, observed_pose=None, observed_valid=None):
        target_ids = self.layout_id * MAX_ROUTE + self.index
        self.waypoint_transitions.flatten().scatter_add_(0, target_ids, self.one_transition)
        action = action.clamp(-1., 1.)
        change = (action - self.previous).square().mean(dim=1)
        self.touches.zero_()
        # Batch-shared wall-clock jitter (10ms quantized) permits graph reuse.
        # GPU approximates per-world ACK/PWM delay in 10ms chunks; CPU uses 1ms.
        chunks=4
        if self.legacy:
            self.previous.copy_(action)
            self.warp_targets.copy_((self.neutral+action*self.scale).clamp(self.lo,self.hi))
        else:
            target=torch_limit(action,self.accepted_deg,self.neutral_deg,self.scale_deg,self.command_step)
            if self.clean_training_link:
                # Same 40ms control period as CPU. PWM refresh remains physical.
                good=torch.ones(self.worlds,dtype=torch.bool,device=self.device)
                apply_chunk=(torch.rand(self.worlds,device=self.device,generator=self.rng)*2).ceil().long().clamp(max=chunks-1)
                self.bad_link.zero_(); self.link_age.zero_(); self.link_failed.zero_()
                self.accepted_deg.copy_(target)
            else:
                u=float(torch.rand((),device=self.device,generator=self.rng).item())
                chunks=max(4,round(float(np.interp(u,[0,.5,.95,1],[4,4.7,6.2,9.4]))))
                if self.empirical_period is not None:
                    chunks=max(1,round(float(self.empirical_period[min(int(u*len(self.empirical_period)),len(self.empirical_period)-1)].item())/10))
                self.bad_link.copy_(torch.rand(self.worlds,device=self.device,generator=self.rng)<torch.where(self.bad_link,.65,self.burst_start))
                lost=self.bad_link | (torch.rand(self.worlds,device=self.device,generator=self.rng)<self.base_drop)
                u=torch.rand(self.worlds,device=self.device,generator=self.rng)
                delay=torch.where(u<.5,.002+u/.5*.006,torch.where(u<.95,.008+(u-.5)/.45*.008,.016+(u-.95)/.05*.015))
                if self.empirical_ack is not None:
                    delay=self.empirical_ack[(u*len(self.empirical_ack)).long().clamp(max=len(self.empirical_ack)-1)]/2000
                apply_chunk=((delay+torch.rand(self.worlds,device=self.device,generator=self.rng)*.02)/.01).ceil().long().clamp(max=chunks-1)
                self.link_failed.copy_(self.link_failed | (self.link_age+delay>=WATCHDOG_S-1e-7))
                good=~lost & ~self.link_failed
                self.link_age.copy_(torch.where(good,chunks*.01-delay,self.link_age+chunks*.01))
                self.link_failed.copy_(self.link_failed | (self.link_age>=WATCHDOG_S-1e-7))
                self.accepted_deg.copy_(torch.where(good[:,None],target,self.accepted_deg))
            self.previous.copy_((self.accepted_deg-self.neutral_deg)/self.scale_deg)
            self.force.masked_fill_(self.link_failed[:,None,None],0.)
            us=(1500+(self.accepted_deg-90)*(1000/90)+.5).floor()
            ticks=((us*25+61)/122).floor()
            effective=(90+(ticks*122/25-1500)/(1000/90)).clamp(10,170)
            target=(self.neutral+(effective-self.neutral_deg).deg2rad()+self.zero_offset).clamp(self.lo,self.hi)
            new_play=self.play_target.maximum(target-self.play_width).minimum(target+self.play_width).clamp(self.lo,self.hi)
            self.warp_targets.copy_(self.play_target)
        for chunk in range(chunks):
            if not self.legacy:
                self.play_target.copy_(torch.where((good & (chunk>=apply_chunk))[:,None],new_play,self.play_target))
                self.warp_targets.copy_(self.play_target)
            if self.graph is None:
                self._physics_chunk()
            else:
                wp.capture_launch(self.graph,stream=self.stream)
        self.last_duration=chunks*.01
        self.wall_elapsed.add_(chunks*.01)
        self.wall_age.add_(chunks*.01)
        position, yaw, obs, tilt, fallen = self._observe()
        target = self.route[self.ids, self.index]
        origin = self.route[self.ids, self.index - 1]
        dx, dy = ((target - origin) / .14).unbind(-1)
        heading = torch.atan2(dy, dx)
        distance = (position - target).norm(dim=1)
        progress = (self.position - target).norm(dim=1) - distance
        angle = wrap(yaw - heading).abs()
        angular_progress = wrap(self.yaw - heading).abs() - angle
        cross = ((position[:, 1] - origin[:, 1]) * dx - (position[:, 0] - origin[:, 0]) * dy).abs()
        touched = self.warp_touches > 0
        reward = (65. * progress + 1.50 * angular_progress - .020 * angle - .032
                  - .075 * (cross / .07).clamp(max=2.) - .035 * tilt
                  - .035 * change - self.red_penalty * touched)
        path_cfg = getattr(self, 'path_reward_config', None)
        if path_cfg is not None:
            tracking, path_error, path_delta = path_terms(self.position, position, origin, target, path_cfg, self.last_duration)
            reward = (tracking + .65 * angular_progress - .010 * angle - .032 * (self.last_duration/.04)
                      - .035 * tilt - .035 * change - self.red_penalty * touched)
            self.last_path_error = path_error
            self.last_path_delta = path_delta

        self.elapsed.add_(1)
        self.age.add_(1)
        visited, outside, in_red, early, new_blue, all_blue = board_progress(position, self.grid, self.visited)
        self.visited.copy_(visited)
        failed = (fallen | self.link_failed | outside | in_red | early | ~torch.isfinite(reward) | ~torch.isfinite(obs).all(dim=1))
        # Optional camera-only route progress. Truth remains available solely for
        # environment reward, termination and labels; never for policy waypoints.
        if observed_pose is None:
            reached = (distance < .040) & ~failed
        else:
            reached = ((observed_pose[:, :2] - target).norm(dim=1) < .040) & observed_valid & ~failed
        self.index.add_(reached)
        self.age.masked_fill_(reached, 0)
        self.wall_age.masked_fill_(reached,0.)
        waypoint_bonus = 2. * (reached & (distance < .060))
        if path_cfg is not None:
            next_target = self.route[self.ids, (self.index).clamp(max=self.route.shape[1]-1)]
            # index already incremented for reached worlds; only use bonus on reached worlds.
            incoming = target-origin
            outgoing = next_target-target
            turning = ((incoming*outgoing).sum(-1) < .9*incoming.norm(dim=1)*outgoing.norm(dim=1)) | (self.index >= self.length)
            precision = torch.exp(-(distance/path_cfg['corner_scale_m']).square())
            waypoint_bonus = waypoint_bonus * torch.where(turning, precision, torch.ones_like(precision))
        reward = torch.where(failed, -(path_cfg['failure_penalty'] if path_cfg is not None else 3.), reward + waypoint_bonus + 1. * new_blue)
        finished_route = self.index == self.length
        success = finished_route & all_blue & ~failed
        if observed_pose is not None:
            success &= distance < .060
            reward = torch.where(finished_route & ~success, reward - 3., reward)
        reward = torch.where(success, reward + 3., reward)
        done = failed | finished_route | (self.wall_elapsed >= torch.maximum(torch.full_like(self.wall_elapsed,13.2), (self.length-1)*6.)) | (self.wall_age >= 6.)
        if path_cfg is not None:
            reward = torch.where(done & ~success & ~failed, reward-path_cfg['timeout_penalty'], reward)
        self.last_family.copy_(self.family)
        self.last_early.copy_(early)
        self.last_outside.copy_(outside)
        self.history.copy_(torch.cat((self.history[:, 1:], obs[:, None]), dim=1))
        self.position.copy_(position)
        self.yaw.copy_(yaw)
        self.reset(done)
        return reward, done, success, touched

    def exposure_counts(self):
        """Report exposure in this process, indexed by the current bank's seed."""
        layout_transitions = self.waypoint_transitions.sum(dim=1)
        stepped = layout_transitions > 0
        by_family = torch.zeros(len(FAMILIES), dtype=torch.long, device=self.device)
        by_family.scatter_add_(0, self.family_bank, stepped.long())
        used, least, total, targets, planned, *family_used = torch.cat((
            torch.stack((stepped.sum(), layout_transitions.min(), layout_transitions.sum(),
                         (self.waypoint_transitions > 0).sum(),
                         (self.layout_sizes[:, 0] - 1).sum())),
            by_family,
        )).tolist()
        return {
            "stepped": used, "size": self.layout_order.numel(), "minimum_control_steps": least,
            "control_steps": total, "waypoints_targeted": targets, "waypoints_total": planned,
            "stepped_by_family": family_used,
        }

    def capacity_failures(self):
        return int(((self.overflow & self.capacity_mask) != 0).sum().item())
