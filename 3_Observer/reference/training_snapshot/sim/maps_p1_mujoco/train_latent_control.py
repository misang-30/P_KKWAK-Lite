"""Optional historical-actor distillation, then on-policy continuous PPO in SIM."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.distributions import Normal

from .latent_control import DirectPlant, DT, LatentPolicy, load_policy, scene_tokens, wrap

OLD_TARGETS = np.array([[.060, 0., 0.], [-.060, 0., 0.], [0., .045, 0.],
                        [0., -.045, 0.], [0., 0., .70], [0., 0., -.70]])
OLD_PHASES = np.array([.92, .92, .76, .76, 1.12, 1.12])
SCALE = np.array([.06, .06, .7])


class Trial:
    def __init__(self, seed, *, contextual=False, red_weight=1.):
        self.rng = np.random.default_rng(seed)
        self.plant = DirectPlant()
        self.contextual = contextual
        self.red_weight = red_weight
        self.reset()

    def reset(self):
        yaw = self.rng.uniform(-np.pi, np.pi)
        direction = self.rng.uniform(-np.pi, np.pi)
        distance = self.rng.uniform(.075, .15)
        wanted_yaw = float(wrap(yaw + self.rng.uniform(-.8, .8)))
        self.goal = (distance * np.cos(direction), distance * np.sin(direction), wanted_yaw)
        self.route = [self.goal]
        self.red = np.empty((0, 2), dtype=float)
        if self.contextual:
            forward = np.array([np.cos(direction), np.sin(direction)])
            side = np.array([-forward[1], forward[0]])
            continuation = np.asarray(self.goal[:2])
            for _ in range(self.rng.integers(0, 4)):
                next_direction = direction + self.rng.uniform(-np.pi / 2, np.pi / 2)
                continuation = continuation + .14 * np.array([np.cos(next_direction),
                                                                np.sin(next_direction)])
                self.route.append((*continuation, wanted_yaw))
            if self.rng.random() < .70:
                self.red = np.array([
                    self.rng.uniform(.0, distance) * forward + side * sign
                    * self.rng.uniform(.125, .20)
                    for sign in self.rng.choice([-1., 1.], size=self.rng.integers(1, 3),
                                                replace=False)
                ])
        self.plant.reset_direct(yaw=yaw, friction=self.rng.uniform(.48, .64),
                                strength=self.rng.uniform(.92, 1.08))
        self.steps = 0
        self.mode = -1
        self.age = 0
        self.last_reset_pose = self.plant.body_pose()

    def inputs(self):
        heading = self.plant.body_pose()
        return np.array(self.plant.sensor_history), scene_tokens(heading, self.route, self.red)

    def teacher_inputs(self):
        sensor, tokens = self.inputs()
        fwd, side, sine, cosine = tokens[0, :4].astype(float)
        direction = np.array([fwd / max(.25, math.hypot(fwd, side)),
                              side / max(.25, math.hypot(fwd, side)),
                              .45 * math.atan2(sine, cosine)])
        scores = (OLD_TARGETS / SCALE) @ direction
        index = int(np.argmax(scores))
        if self.mode >= 0 and scores[self.mode] + .10 >= scores[index]:
            index = self.mode
        if index != self.mode:
            self.mode = index
            self.age = 0
        phase = 2. * np.pi * (self.age * DT / OLD_PHASES[index])
        self.age += 1
        if np.linalg.norm(direction) < .2:
            index = -1
        old = np.r_[np.eye(6)[self.mode], OLD_TARGETS[self.mode] / [.08, .08, 1.],
                    np.sin(phase), np.cos(phase), sensor[-1, :33],
                    self.age * DT / 3., 0.]
        return old.astype(np.float32), index >= 0

    def step(self, action):
        before = self.plant.body_pose()
        previous = self.plant.previous.copy()
        red_contact = self.plant.direct_step(action, watch_red=self.red if len(self.red) else None)
        after = self.plant.body_pose()
        wanted = np.asarray(self.goal)
        initial_distance = np.linalg.norm(before[:2] - wanted[:2])
        distance = np.linalg.norm(after[:2] - wanted[:2])
        angle = abs(wrap(after[2] - wanted[2]))
        rotation_gain = abs(wrap(before[2] - wanted[2])) - angle
        reward = (
            65. * (initial_distance - distance) + .85 * rotation_gain
            - .045 * min(distance / .14, 2.) - .015 * angle
            - .035 * self.plant.last["tilt"] - .035 * np.mean((np.clip(action, -1, 1) - previous)**2)
        )
        fell = self.plant.last["fallen"] or self.plant.link_failed
        if len(self.red):
            body_in_red = (np.abs(self.red - after[:2]).max(axis=1) <= .07).any()
            reward -= self.red_weight * (.24 * red_contact + .8 * body_in_red)
        reached = distance < .025 and angle < .30
        self.steps += 1
        finish = bool(reached or fell or self.steps >= 93
                      or not np.isfinite(self.plant.data.qpos).all())
        if reached:
            reward += 2.
        if fell or not np.isfinite(reward):
            reward = -3.
        return float(reward), finish, bool(reached)


def batch(trials):
    history, tokens = zip(*(trial.inputs() for trial in trials))
    return torch.as_tensor(np.stack(history)), torch.as_tensor(np.stack(tokens))


def warm_start(model, trials, teacher_path, count, epochs, generator):
    if count <= 0:
        return None
    teacher = torch.jit.load(str(teacher_path), map_location="cpu").eval()
    states, scenes, actions = [], [], []
    for _ in range(math.ceil(count / len(trials))):
        history, tokens = batch(trials)
        teacher_obs, enabled = zip(*(trial.teacher_inputs() for trial in trials))
        with torch.inference_mode():
            labels = teacher(torch.from_numpy(np.stack(teacher_obs))).numpy().copy()
        labels[~np.asarray(enabled)] = 0.
        states.append(history)
        scenes.append(tokens)
        actions.append(torch.from_numpy(labels))
        for trial, action in zip(trials, labels):
            _, done, _ = trial.step(action)
            if done:
                trial.reset()
    hs, ts, ys = (torch.cat(rows, dim=0)[:count] for rows in (states, scenes, actions))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for index in range(epochs):
        for ids in torch.randperm(count, generator=generator).split(256):
            predicted, _, encoding = model(hs[ids], ts[ids])
            loss = (predicted - ys[ids]).square().mean()
            loss += .07 * model.reconstruction_loss(hs[ids], *encoding[:2])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (index + 1) % 4 == 0 or index + 1 == epochs:
            print(f"warm_start epoch={index+1}/{epochs} last_batch_loss={loss.item():.5f}", flush=True)
    return count


def refine(model, trials, count, generator, *, snapshot=None, anchor=None,
           learning_rate=.00022, anchor_weight=1.5, stable_transfer=False):
    from .stable_ppo import freeze_representation, transfer_update
    optimizer = torch.optim.AdamW(freeze_representation(model) if stable_transfer else model.parameters(), lr=learning_rate)
    executed = 0
    rounds = []
    while executed < count:
        observations, tokens, actions, likelihoods, values, rewards, done_flags = ([] for _ in range(7))
        completed = succeeded = 0
        for _ in range(64):
            states, scenes = batch(trials)
            with torch.no_grad():
                means, value, _ = model(states, scenes)
                distribution = Normal(means, model.log_std.clamp(-3.5, -.8).exp())
                action = distribution.sample()
                logp = distribution.log_prob(action).sum(-1)
            row_rewards, row_done = [], []
            for trial, servo in zip(trials, action.numpy()):
                reward, done, success = trial.step(servo)
                row_rewards.append(reward)
                row_done.append(done)
                if done:
                    completed += 1
                    succeeded += int(success)
                    trial.reset()
            observations.append(states)
            tokens.append(scenes)
            actions.append(action)
            likelihoods.append(logp)
            values.append(value)
            rewards.append(torch.tensor(row_rewards))
            done_flags.append(torch.tensor(row_done))
        with torch.no_grad():
            _, next_value, _ = model(*batch(trials))
        advantages = torch.zeros_like(torch.stack(values))
        next_advantage = torch.zeros_like(next_value)
        for k in reversed(range(len(values))):
            live = (~done_flags[k]).float()
            residual = rewards[k] + .985 * next_value * live - values[k]
            next_advantage = residual + .985 * .93 * live * next_advantage
            advantages[k] = next_advantage
            next_value = values[k]
        returns = (advantages + torch.stack(values)).reshape(-1)
        advantages = advantages.flatten()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        history, scene, raw, previous_logp = (torch.cat(x) for x in (
            observations, tokens, actions, likelihoods
        ))
        stable_metrics={}
        if stable_transfer:
            loss,kl,clip,accepted,rejected=transfer_update(model,anchor,optimizer,
                (history,scene,raw,previous_logp,advantages,returns),
                epochs=2,minibatch=192,clip=.12,target_kl=.02,
                anchor_weight=anchor_weight,generator=generator)
            stable_metrics=dict(approx_kl=kl,clip_fraction=clip,accepted_ppo_epochs=accepted,
                rejected_ppo_epochs=rejected,learning_rate=optimizer.param_groups[0]["lr"])
        else:
            for _ in range(4):
                for idx in torch.randperm(len(raw), generator=generator).split(192):
                    means, estimate, enc = model(history[idx], scene[idx])
                    dist = Normal(means, model.log_std.clamp(-3.5, -.8).exp())
                    ratio = (dist.log_prob(raw[idx]).sum(-1) - previous_logp[idx]).exp()
                    policy = -torch.minimum(ratio * advantages[idx],
                                            ratio.clamp(.82, 1.18) * advantages[idx]).mean()
                    loss = (policy + .4 * (estimate - returns[idx]).square().mean()
                            - .002 * dist.entropy().mean()
                            + .02 * model.reconstruction_loss(history[idx], *enc[:2]))
                    if anchor is not None:
                        with torch.no_grad():
                            reference = anchor(history[idx], scene[idx])[0]
                        loss = loss + anchor_weight * (means - reference).square().mean()
                    if not torch.isfinite(loss): raise FloatingPointError("Nonfinite PPO loss; retaining last checkpoint")
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), .7,error_if_nonfinite=True)
                    optimizer.step()
        executed += len(raw)
        row = {"steps": executed, "reached": succeeded, "finished": completed,
               "step_reward": float(torch.stack(rewards).mean()), **stable_metrics}
        rounds.append(row)
        if len(rounds) % 5 == 1 or executed >= count:
            print(json.dumps(row), flush=True)
            if snapshot is not None:
                snapshot()
    return rounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--contextual", action="store_true")
    parser.add_argument("--retain-local", action="store_true")
    parser.add_argument("--red-weight", type=float, default=1.)
    parser.add_argument("--warm-samples", type=int, default=0)
    parser.add_argument("--warm-epochs", type=int, default=28)
    parser.add_argument("--ppo-steps", type=int, default=32768)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.warm_samples > 0 and args.teacher is None:
        parser.error("--warm-samples requires the optional old direct-actor checkpoint")
    if args.warm_samples > 0 and args.contextual:
        parser.error("use contextual refinement after the optional warm start")
    if args.retain_local and (not args.resume or not args.contextual):
        parser.error("--retain-local requires --resume and --contextual")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    model = load_policy(args.resume).train() if args.resume else LatentPolicy()
    anchor = load_policy(args.resume) if args.retain_local else None
    trials = [Trial(args.seed + i, contextual=args.contextual, red_weight=args.red_weight)
              for i in range(args.trials)]
    started = time.monotonic()
    samples = warm_start(model, trials, args.teacher, args.warm_samples, args.warm_epochs, generator)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = args.output.with_suffix(".tmp")
        torch.save({"schema": "kkwak-latent-24-direct-8-v1", "policy": model.state_dict(),
                    "context_fraction": model.context_fraction}, temp)
        temp.replace(args.output)

    save()
    for trial in trials:
        trial.reset()
    logs = refine(model, trials, args.ppo_steps, generator, snapshot=save, anchor=anchor)
    save()
    summary = {"seed": args.seed, "resumed_from": str(args.resume) if args.resume else None,
               "contextual": args.contextual, "retain_local": args.retain_local,
               "red_weight": args.red_weight, "warm_samples": samples, "warm_epochs": args.warm_epochs,
               "trials": args.trials, "ppo": logs, "seconds": time.monotonic() - started}
    args.output.with_suffix(".training.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
