"""Continue the direct-servo policy on procedurally generated MuJoCo routes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .latent_control import DirectPlant, load_policy, scene_tokens, wrap
from .train_latent_control import refine
from .realism import Realism, CameraStream
from .training_link import training_profile
from .camera_observer import load_observer,ObserverController,PosePacket,camera_scene
from .diverse_layouts import make_bank
from .map_routes import position_cell
from observed_route import waypoint_reached


def tangent_targets(pose, route, index):
    targets = []
    for step in range(index, min(index + 4, len(route))):
        tangent = route[step] - route[step - 1]
        heading = np.arctan2(tangent[1], tangent[0])
        target_heading = pose[2] + np.clip(wrap(heading - pose[2]), -.70, .70)
        targets.append((*route[step], target_heading))
    return targets


def sample_layout(rng):
    directions = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    desired = rng.choice([1, 2, 3], p=[.30, .40, .30])
    points = [(0, 0)]
    for _ in range(desired):
        rng.shuffle(directions)
        candidates = [tuple(points[-1] + direction) for direction in directions]
        points.append(next(point for point in candidates if point not in points))
    red_candidates = sorted({
        tuple(point + direction) for point in points for direction in directions
    } - set(points))
    n_red = rng.integers(1, min(4, len(red_candidates)) + 1) if rng.random() < .72 else 0
    red_tiles = [red_candidates[i] for i in rng.choice(len(red_candidates), n_red, replace=False)]
    return np.array(points) * .14, np.asarray(red_tiles, dtype=float).reshape(-1, 2) * .14


class RouteTrial:
    def __init__(self, seed, observer=None, actor=None, layouts=None):
        self.rng = np.random.default_rng(seed)
        self.seed=seed; self.observer=observer; self.actor=actor; self.layouts=layouts
        self.plant = DirectPlant(seed=seed)
        self.reset()

    def reset(self):
        rng = self.rng
        profile=training_profile(int(rng.integers(2**31)))
        self.plant.realism=profile; self.plant.link.realism=profile
        self.route, self.red = sample_layout(rng)
        self.grid=None; self.visited_blue=set()
        if self.layouts:
            layout=self.layouts[int(rng.integers(len(self.layouts)))]; self.route=layout.route; self.red=layout.red; self.grid=layout.grid
        heading = rng.uniform(-np.pi, np.pi)
        if rng.random() < .55:
            delta = self.route[1] - self.route[0]
            heading = np.arctan2(delta[1], delta[0]) + rng.uniform(-.6, .6)
        x, y = rng.uniform(-.020, .020, size=2)
        x,y=np.asarray(self.route[0])+[x,y]
        self.plant.reset_direct(x=x, y=y, yaw=heading, friction=rng.uniform(.48, .64),
                                strength=rng.uniform(.92, 1.08))
        self.index = 1
        self.steps = 0
        self.steps_from_waypoint = 0
        self.waypoint_started=0.
        self.cached=None; self.cached_time=None; self.camera_ok=True
        if self.observer is not None:
            self.controller=ObserverController(self.observer,self.actor,max_age_s=.18)
            self.stream=CameraStream(profile,int(rng.integers(2**31)))
            # Neutral pre-roll, like pre-arm; retries are bounded and do not use oracle observations.
            for _ in range(12):
                self.inputs()
                if self.camera_ok: break
                self.plant.direct_step(self.plant.previous)
                if self.plant.last['fallen'] or self.plant.link_failed: break

    def inputs(self):
        if self.observer is not None:
            now=self.plant.elapsed_s
            if self.cached_time==now: return self.cached
            p=self.stream.update(now,self.plant.body_pose()); packet=None if p is None else PosePacket(p[0],*p[1])
            est=self.controller.estimate(now,self.plant.previous,packet)
            self.camera_ok=est is not None
            if self.camera_ok:
                self.last_estimate=est[0]; self.last_measured=np.array([packet.x_m,packet.y_m,packet.yaw_rad])
                self.cached=(np.asarray(self.controller.states,dtype=np.float32),camera_scene(est[0],self.route,self.index,self.red))
            else:
                self.cached=(np.zeros((4,38),np.float32),np.zeros((8,8),np.float32));self.cached[1][0,-1]=1.
            self.cached_time=now
            return self.cached
        pose = self.plant.body_pose()
        route = tangent_targets(pose, self.route, self.index)
        return np.array(self.plant.sensor_history), scene_tokens(pose, route, self.red)

    def step(self, action):
        plant = self.plant
        if self.observer is not None and not self.camera_ok: return -3.,True,False
        if plant.last["fallen"] or plant.link_failed: return -3.,True,False
        before = plant.body_pose()
        previous = plant.previous.copy()
        contact = plant.direct_step(action, watch_red=self.red if len(self.red) else None)
        after = plant.body_pose()
        start = self.route[self.index - 1]
        target = self.route[self.index]
        tangent = (target - start) / .14
        heading = np.arctan2(tangent[1], tangent[0])
        distance = np.linalg.norm(after[:2] - target)
        progress = np.linalg.norm(before[:2] - target) - distance
        cross = abs(np.dot(after[:2] - start, [-tangent[1], tangent[0]]))
        prior_angle = abs(wrap(before[2] - heading))
        angle = abs(wrap(after[2] - heading))
        reward = (
            65. * progress + 1.50 * (prior_angle - angle) - .020 * angle - .032
            - .075 * min(cross / .07, 2.) - .035 * plant.last["tilt"]
            - .035 * np.mean((np.clip(action, -1., 1.) - previous)**2) - .34 * contact
        )
        self.steps += 1
        self.steps_from_waypoint += 1
        in_red = (np.abs(self.red - after[:2]).max(axis=1) <= .07).any()
        if self.grid is not None:
            cell=position_cell(after[:2]);
            if cell is None: return -3.,True,False
            if self.grid[cell]==4: self.visited_blue.add(cell)
            if self.grid[cell]==3 and len(self.visited_blue)<np.count_nonzero(self.grid==4): return -3.,True,False
        if plant.last["fallen"] or plant.link_failed or in_red or not np.isfinite(reward):
            return -3., True, False
        cell_target=position_cell(target) if self.grid is not None else None
        advance=(distance<.040) if self.observer is None else waypoint_reached(self.route,self.index,self.last_estimate,self.last_measured,white=cell_target is not None and self.grid[cell_target]==2)
        if advance:
            self.index += 1
            self.steps_from_waypoint = 0
            self.waypoint_started=plant.elapsed_s
            reward += 2.
        reached = self.index == len(self.route)
        timed_out = plant.elapsed_s >= max(13.2,(len(self.route)-1)*6.) or plant.elapsed_s-self.waypoint_started >= 25.
        success=reached and np.linalg.norm(after[:2]-self.route[-1])<.065 and (self.grid is None or len(self.visited_blue)==np.count_nonzero(self.grid==4))
        return float(reward), reached or timed_out, success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ppo-steps", type=int, default=131072)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--seed", type=int, default=821031)
    parser.add_argument("--context-fraction", type=float, default=None, help="preserve checkpoint by default")
    parser.add_argument("--observer",type=Path)
    args = parser.parse_args()
    if args.output.exists(): parser.error("output already exists")
    if args.context_fraction is not None and not 0. < args.context_fraction <= 1.:
        parser.error("--context-fraction must be in (0, 1]")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    model = load_policy(args.resume).train()
    if args.context_fraction is not None: model.context_fraction = args.context_fraction
    anchor = load_policy(args.resume)
    obs=load_observer(args.observer,args.resume) if args.observer else None
    bank=make_bank(512,args.seed)
    trials = [RouteTrial(args.seed + offset,obs,anchor,bank) for offset in range(args.trials)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def save():
        temp = args.output.with_suffix(".tmp")
        torch.save({"schema": "kkwak-latent-24-direct-8-v1", "policy": model.state_dict(),
                    "context_fraction": model.context_fraction}, temp)
        temp.replace(args.output)

    logs = refine(model, trials, args.ppo_steps, generator, snapshot=save, anchor=anchor,
                  learning_rate=.00002, anchor_weight=.90, stable_transfer=True)
    save()
    summary = {"source": str(args.resume), "seed": args.seed, "trials": args.trials,
               "context_fraction": model.context_fraction,
               "ppo": logs, "seconds": time.monotonic() - started}
    args.output.with_suffix(".training.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
