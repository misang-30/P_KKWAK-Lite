"""Evaluate goal-attention interventions and held-out PPO map routes in MuJoCo."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from .map_routes import cell_center, load_grid, policy_route, position_cell, red_cell_centers
from .fall_policy import FALL_RULE
from .latent_control import ACTION_SCALE, DirectPlant, DT, LATENT, load_policy, scene_tokens, wrap
from .train_latent_control import Trial
from .train_latent_routes import tangent_targets


def solve(model, history, tokens, mode="attention"):
    with torch.inference_mode():
        h, t = torch.from_numpy(history[None]), torch.from_numpy(tokens[None])
        if mode == "opposite":
            t = t.clone()
            t[:, :4, :3] *= -1.
        ctx, mu, _, _, weights, support = model.encode(h, t)
        if mode == "zero":
            ctx = torch.zeros_like(ctx)
        action = model.decode(h[:, -1], ctx).clamp(-1, 1)[0].numpy()
    return action, ctx[0].numpy(), weights[0].numpy(), float(support.item()), mu[0, -1].numpy()


def local_scenarios(episodes, seed):
    rng = np.random.default_rng(seed)
    for episode in range(episodes):
        initial_yaw = rng.uniform(-np.pi, np.pi)
        relative = rng.uniform(-np.pi, np.pi)
        bearing = initial_yaw + relative
        target = np.r_[.095 * np.array([np.cos(bearing), np.sin(bearing)]),
                       wrap(initial_yaw + rng.uniform(-.55, .55))]
        friction, strength = rng.uniform(.48, .64), rng.uniform(.92, 1.08)
        yield episode, initial_yaw, relative, bearing, target, friction, strength


def local_audit(model, episodes, seed):
    plant = DirectPlant()
    cases = []
    for episode, initial_yaw, relative, bearing, target, friction, strength in local_scenarios(
        episodes, seed
    ):
        for mode in ("attention", "zero", "opposite"):
            plant.reset_direct(yaw=initial_yaw, friction=friction, strength=strength)
            start = plant.body_pose()
            for step in range(93):
                state = plant.body_pose()
                tokens = scene_tokens(state, [target])
                action = solve(model, np.array(plant.sensor_history), tokens, mode)[0]
                plant.direct_step(action)
                state = plant.body_pose()
                distance = np.linalg.norm(state[:2] - target[:2])
                heading_error = abs(wrap(state[2] - target[2]))
                fell = bool(plant.last["fallen"])
                reached = bool(distance < .025 and heading_error < .30 and not fell)
                if reached or fell or plant.link_failed:
                    break
            cases.append({
                "episode": episode, "mode": mode, "reached": reached and not plant.link_failed, "fell": fell, "link_failed": plant.link_failed,
                "goal_relative_deg": float(np.rad2deg(relative)),
                "elapsed": (step + 1) * DT, "distance": float(distance),
                "heading_error_deg": float(np.rad2deg(heading_error)),
                "forward_progress": float((state[:2] - start[:2]) @ np.array([
                    np.cos(bearing), np.sin(bearing),
                ])),
            })
    return cases


def posture_measurements(observation):
    roll, pitch = np.rad2deg(observation["rpy"][:2])
    return {
        "torso_imu_height_mm": float(observation["position"][2] * 1000.),
        "roll_deg": float(roll),
        "pitch_deg": float(pitch),
        "feet_in_contact": int(np.count_nonzero(observation["foot_contact"])),
        "body_tilt_deg": observation["body_tilt_deg"],
        "fall_unstable_steps": observation["fall_unstable_steps"],
        "fall_reasons": list(observation["fall_reasons"]),
    }


def map_rollout(model, name, seed, *, video_path=None, time_limit=65., primary_only=False,
                path_heading=False, frame_sink=None, record_trace=True):
    route = policy_route(name)
    grid = load_grid(name)
    red = np.array(red_cell_centers(grid))
    xy = np.array([cell_center(cell) for cell in route])
    rng = np.random.default_rng(seed)
    friction, strength = rng.uniform(.48, .64), rng.uniform(.92, 1.08)
    yaw = np.pi / 2 + rng.normal(0., np.deg2rad(2.))
    plant = DirectPlant()
    if video_path is not None:
        import imageio.v2 as iio
        plant.configure_board(grid)
        renderer = mujoco.Renderer(plant.model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0., 0., 0.]
        camera.distance = 1.13
        camera.elevation = -72.
        camera.azimuth = 90.
        writer = iio.get_writer(video_path, fps=25, codec="libx264")
    plant.reset_direct(x=xy[0, 0], y=xy[0, 1], yaw=yaw, friction=friction, strength=strength)
    progress = 1
    touched = 0
    blue = set()
    status = "time_limit"
    fall_diagnostics = None
    trace = []
    if frame_sink is not None:
        frame_sink.start(plant, grid, xy)
    try:
        for step in range(round(time_limit / DT)):
            state = plant.body_pose()
            waypoints = (
                tangent_targets(state, xy, progress) if path_heading
                else [(*target, yaw) for target in xy[progress:progress + 4]]
            )
            tokens = scene_tokens(state, waypoints[:1] if primary_only else waypoints,
                                  () if primary_only else red)
            a, context, weights, support, _ = solve(model, np.array(plant.sensor_history), tokens)
            contact = plant.direct_step(a, watch_red=red)
            touched += int(contact)
            state = plant.body_pose()
            cell = position_cell(state[:2])
            if record_trace:
                trace.append({"t": (step+1)*DT, "pose": state.tolist(), "servo": a.tolist(),
                              "context": context.tolist(), "attention": weights.tolist(),
                              "support_recent": support, "red_contact": bool(contact),
                              **posture_measurements(plant.last)})
            if video_path is not None and step % 3 == 0:
                import cv2
                renderer.update_scene(plant.data, camera=camera)
                frame = renderer.render().copy()
                indicator = "RED FOOT CONTACT" if contact else "Direct servos / learned attention"
                cv2.putText(frame, f"{name.upper()}  {step*DT:.2f}s  |  {indicator}",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1,
                            cv2.LINE_AA)
                writer.append_data(frame)
            if plant.link_failed:
                status = "link_watchdog"
            elif plant.last["fallen"]:
                status = "fall"
                fall_diagnostics = posture_measurements(plant.last)
            elif cell is None or grid[cell] == 1:
                status = "out_of_bounds" if cell is None else "red_body"
            else:
                if grid[cell] == 4:
                    blue.add(cell)
                if cell == route[progress] and np.linalg.norm(state[:2] - xy[progress]) < .040:
                    progress += 1
                    if progress == len(route):
                        status = "goal" if len(blue) == np.sum(grid == 4) else "missed_blue"
            last_step = step + 1 == round(time_limit / DT)
            if frame_sink is not None:
                frame_sink.capture(step + 1, state, contact, progress, touched, len(blue),
                                   status if status != "time_limit" or last_step else None)
            if status != "time_limit":
                break
    finally:
        if video_path is not None:
            writer.close()
            renderer.close()
    return {"map": name, "seed": seed, "status": status, "fall_rule": FALL_RULE,
            "primary_only": primary_only,
            "path_heading": path_heading,
            "waypoints": progress-1, "total_waypoints": len(route)-1,
            "blue": len(blue), "total_blue": int(np.sum(grid == 4)),
            "red_contact_steps": touched, "red_contact_ratio": touched / (step + 1),
            "duration": (step + 1) * DT, "fall_diagnostics": fall_diagnostics}, trace


class ShadowDynamics(torch.nn.Module):
    """One-step Gaussian residual on a measured-velocity kinematic prior."""

    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(38 + LATENT + 8, 64), torch.nn.SiLU(),
                                        torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                        torch.nn.Linear(64, 6))

    def forward(self, x, p1):
        nominal = prior(x)
        residual, logvar = self.body(x).chunk(2, dim=-1)
        return nominal + p1 + residual, logvar.clamp(-8., 3.)


def prior(x):
    return x[:, [16, 17, 21]] * x.new_tensor([.2*DT/.01, .2*DT/.01, 3.*DT/.1])


def symbolic_features(x):
    """Body twist and commanded joint displacement in measured physical units."""
    return np.column_stack((
        x[:, [16, 17, 21]].numpy() * [.2, .2, 3.],
        (x[:, -8:] - x[:, :8]).numpy() * ACTION_SCALE,
    ))


def guarded_axis(model, x):
    box = np.all((x >= model.x_min_) & (x <= model.x_max_), axis=1)
    scaled = (x - model.support_center_) / model.support_scale_
    distance = model.support_model_.kneighbors(scaled, n_neighbors=1)[0].ravel()
    supported = box & (distance <= model.support_threshold_)
    output = np.zeros(len(x))
    if supported.any():
        indices = np.flatnonzero(supported)
        values = model.predict(x[indices])
        finite = np.isfinite(values)
        output[indices[finite]] = values[finite]
        supported[indices[~finite]] = False
    return output, supported


def fit_rules(train_x, train_y, val_x, val_y):
    from .p1_original import P1V10MetaExplorer

    rng = np.random.default_rng(6201)
    x, valid_x = symbolic_features(train_x), symbolic_features(val_x)
    residual = (train_y - prior(train_x)).numpy()
    valid_residual = (val_y - prior(val_x)).numpy()
    train_ids = rng.choice(len(x), size=min(len(x), 320), replace=False)
    selected, report = [], []
    for axis in range(3):
        candidate = P1V10MetaExplorer(random_state=6201 + axis, enable_fourier=False,
                                      enable_phase_crossing=False)
        candidate.fit(x[train_ids], residual[train_ids, axis])
        estimate, support = guarded_axis(candidate, valid_x)
        baseline = float(np.mean(np.square(valid_residual[:, axis])))
        mse = float(np.mean(np.square(valid_residual[:, axis] - estimate)))
        accepted = bool(support.mean() >= .3 and np.isfinite(mse) and mse < .97 * baseline)
        selected.append(candidate if accepted else None)
        report.append({"axis": ("dx_body", "dy_body", "dyaw")[axis], "accepted_shadow": accepted,
                       "engine": "P1 V10", "worker": candidate.selected_name_,
                       "validation_coverage": float(support.mean()), "prior_mse": baseline,
                       "guarded_mse": mse, "formula": candidate.formula()[:2400]})
    return selected, report


def apply_rules(models, x):
    features = symbolic_features(x)
    values = np.column_stack([guarded_axis(model, features)[0] if model is not None
                              else np.zeros(len(x)) for model in models])
    return torch.tensor(values, dtype=x.dtype)


def delta(base, future):
    angle = base[2]
    vx, vy = future[:2] - base[:2]
    return np.array([(math.cos(angle)*vx + math.sin(angle)*vy)/.01,
                     (-math.sin(angle)*vx + math.cos(angle)*vy)/.01,
                     wrap(future[2] - angle)/.10], np.float32)


def shadow_audit(model, output, version, with_p1):
    from maps_p1_full.ledger import ExperienceLedger

    x, y = [], []
    split = 0
    for episode in range(28):
        trial = Trial(8000 + episode)
        for _ in range(72):
            history, tokens = trial.inputs()
            a, context, _, _, _ = solve(model, history, tokens)
            before = trial.plant.body_pose()
            x.append(np.r_[history[-1], context, a])
            _, done, _ = trial.step(a)
            y.append(delta(before, trial.plant.body_pose()))
            if done:
                break
        if episode == 21:
            split = len(x)
    all_x, all_y = torch.tensor(np.array(x)), torch.tensor(np.array(y))
    XT, YT = all_x[:split], all_y[:split]
    models, rules = fit_rules(XT, YT, all_x[split:], all_y[split:]) if with_p1 else ([None]*3, [])
    rule_train = apply_rules(models, XT)
    torch.manual_seed(6019)
    ensemble = []
    for _ in range(3):
        estimator = ShadowDynamics()
        optimizer = torch.optim.Adam(estimator.parameters(), lr=.001)
        boot = torch.randint(0, len(XT), (len(XT),))
        for _ in range(18):
            for ids in boot[torch.randperm(len(boot))].split(96):
                center, logvar = estimator(XT[ids], rule_train[ids])
                loss = (.5 * (logvar + (center - YT[ids]).square()*(-logvar).exp())).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        ensemble.append(estimator.eval())
    model_hash = hashlib.sha256()
    model_hash.update(version.encode())
    model_hash.update(json.dumps(rules, sort_keys=True).encode())
    for estimator in ensemble:
        for parameter in estimator.parameters():
            model_hash.update(parameter.detach().numpy().tobytes())
    shadow_version = model_hash.hexdigest()
    ledger = ExperienceLedger(output / "SIM_shadow.sqlite")
    observations, means, intervals, baseline, baseline_p1 = [], [], [], [], []
    for episode in range(8):
        trial = Trial(9000 + episode)
        for step in range(70):
            history, tokens = trial.inputs()
            a, context, _, support, mu = solve(model, history, tokens)
            before = trial.plant.body_pose()
            encoded = torch.tensor(np.r_[history[-1], context, a][None])
            with torch.inference_mode():
                p1 = apply_rules(models, encoded)
                members = [m(encoded, p1) for m in ensemble]
            centers = np.array([u.numpy()[0] for u, _ in members])
            uncertainty_model = centers.var(axis=0)
            uncertainty_observation = np.array([v.exp().numpy()[0] for _, v in members]).mean(axis=0)
            average = centers.mean(axis=0)
            interval = 1.96 * np.sqrt(uncertainty_model + uncertainty_observation)
            key = {"episode": episode, "step": step, "horizon_seconds": DT,
                   "pose": before.tolist(), "mu": mu.tolist(), "servo_targets": a.tolist(),
                   "initial_ctrl_rad": trial.plant.data.ctrl.tolist()}
            pid = ledger.freeze_prediction("SIM", shadow_version, key, {
                "mean": average.tolist(), "aleatoric": uncertainty_observation.tolist(),
                "epistemic": uncertainty_model.tolist(), "support_recent": support,
                "symbolic_residual": p1.numpy()[0].tolist(),
                "units": ["0.01 m", "0.01 m", "0.1 rad"],
            })
            _, done, _ = trial.step(a)
            measured = delta(before, trial.plant.body_pose())
            oid = ledger.append_outcome(pid, {
                "measured": measured.tolist(), "servo_targets": a.tolist(),
                "final_ctrl_rad": trial.plant.data.ctrl.tolist(),
            })
            diff = measured - average
            ledger.verify_once(oid, passed=bool((np.abs(diff) <= interval).all()),
                               error=float(np.linalg.norm(diff)))
            means.append(average)
            observations.append(measured)
            intervals.append(interval)
            base = prior(encoded).numpy()[0]
            baseline.append(base)
            baseline_p1.append(base + p1.numpy()[0])
            if done:
                break
    counts = ledger.counts()
    ledger.db.close()
    target = np.array(observations)
    error = np.abs(target - np.array(means))
    return {"shadow_model_version": shadow_version,
            "train_transitions": len(XT), "validation_transitions": len(all_x) - split,
            "verification": counts, "symbolic_rules": rules,
            "prior_mae_mm_mm_mrad": (np.abs(target - baseline).mean(axis=0) * [10, 10, 100]).tolist(),
            "prior_p1_mae_mm_mm_mrad": (np.abs(target - baseline_p1).mean(axis=0) * [10, 10, 100]).tolist(),
            "ensemble_mae_mm_mm_mrad": (error.mean(axis=0) * [10, 10, 100]).tolist(),
            "nominal_95_coverage": (error <= intervals).mean(axis=0).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--map-seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=28047)
    parser.add_argument("--map-seconds", type=float, default=65.)
    parser.add_argument("--primary-only", action="store_true",
                        help="diagnostic: omit look-ahead and red tokens from policy input")
    parser.add_argument("--path-heading", action="store_true",
                        help="diagnostic: encode a heading derived from the path tangent")
    parser.add_argument("--shadow", action="store_true")
    parser.add_argument("--p1-shadow", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_policy(args.checkpoint)
    version = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    local = local_audit(model, args.episodes, args.seed)
    mapping = []
    for name in ("exam", "expert"):
        for offset in range(args.map_seeds):
            video = args.output / f"{name}_latent.mp4" if args.video and offset == 0 else None
            row, trace = map_rollout(model, name, args.seed + offset, video_path=video,
                                     time_limit=args.map_seconds, primary_only=args.primary_only,
                                     path_heading=args.path_heading)
            mapping.append(row)
            if offset == 0:
                (args.output / f"{name}_trace.json").write_text(json.dumps(trace))
            print(row, flush=True)
    report = {"checkpoint_sha256": version, "local": local, "maps": mapping}
    if args.shadow or args.p1_shadow:
        report["shadow_only"] = shadow_audit(model, args.output, version, args.p1_shadow)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2))
    for mode in ("attention", "zero", "opposite"):
        rows = [r for r in local if r["mode"] == mode]
        print(mode, "success", sum(r["reached"] for r in rows), "/", len(rows),
              "progress_cm", 100 * np.mean([r["forward_progress"] for r in rows]), flush=True)
    if args.shadow or args.p1_shadow:
        print("shadow", {key: value for key, value in report["shadow_only"].items()
                         if key != "symbolic_rules"}, flush=True)


if __name__ == "__main__":
    main()
