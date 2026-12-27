"""Continue the Kkwak continuous-action PPO policy with batched Warp physics."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.distributions import Normal
import warp as wp

from .fall_policy import FALL_RULE
from .stable_ppo import freeze_representation, transfer_update, cached_transfer_update
from .latent_control import LatentPolicy, load_policy
from .warp_latent_routes import WarpRoutes
from .diverse_layouts import FAMILIES
from .step_snapshots import SNAPSHOT_INTERVAL, crossed_milestones, save_step_snapshots
from command_contract import DEFAULT_STEP, PERIOD_S, SERVO_RATE_DEG_S, DROP_PROB

DEFAULT_WEIGHTS = Path("maps_p1_mujoco/results_latent_v2/route_more.pt")


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def actor_payload(model):
    return {"schema": "kkwak-latent-24-direct-8-v1", "context_fraction": model.context_fraction,
            "policy": {key: val.detach().cpu() for key, val in model.state_dict().items()}}


def rollout(model, env, count):
    fields = [[] for _ in range(7)]
    stats = torch.zeros(5, device=env.device)
    family_stats = torch.zeros((2,len(FAMILIES)), device=env.device)
    with torch.no_grad():
        for _ in range(count):
            history, tokens = env.inputs()
            means, value, _ = model(history, tokens)
            dist = Normal(means, model.log_std.clamp(-3.5, -.8).exp(), validate_args=False)
            action = dist.sample()
            old_history = history.clone()
            reward, done, success, touched = env.step(action)
            for rows, value in zip(fields, (old_history, tokens, action, dist.log_prob(action).sum(-1),
                                            value, reward, done)):
                rows.append(value)
            stats.add_(torch.stack((done.sum(), success.sum(), touched.sum(), env.last_early.sum(), env.last_outside.sum())))
            family_stats[0].scatter_add_(0, env.last_family, done.float())
            family_stats[1].scatter_add_(0, env.last_family, success.float())
        _, next_value, _ = model(*env.inputs())
        history, tokens, action, logp, pred, reward, done = map(torch.stack, fields)
        advantage = torch.empty_like(reward)
        tail = torch.zeros_like(next_value)
        for i in range(count - 1, -1, -1):
            mask = (~done[i]).float()
            error = reward[i] + .985 * mask * next_value - pred[i]
            tail = error + .985 * .93 * mask * tail
            advantage[i] = tail
            next_value = pred[i]
        target = (advantage + pred).flatten()
        advantage = (advantage.flatten() - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
    batches = (history.flatten(0, 1), tokens.flatten(0, 1), action.flatten(0, 1),
               logp.flatten(), advantage, target)
    return batches, stats, reward.mean(), family_stats


def optimize(model, anchor, optimizer, batches, args):
    update_fn = transfer_update if args.no_feature_cache else cached_transfer_update
    return update_fn(model,anchor,optimizer,batches,epochs=args.epochs,
                           minibatch=args.minibatch,clip=.12,target_kl=.02,
                           anchor_weight=args.anchor_weight)


def resolve_actor(path):
    if path.is_file():
        return path
    raise FileNotFoundError(f"Initial actor missing: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-actor", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("runs/route_gpu"))
    parser.add_argument("--steps", type=int, default=2_000_000, help="additional transitions per invocation")
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--rollout", type=int, default=64)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=.00002)
    parser.add_argument("--anchor-weight", type=float, default=.90)
    parser.add_argument("--red-penalty", type=float, default=.34)
    parser.add_argument("--seed", type=int, default=821032)
    parser.add_argument("--nconmax", type=int, default=48)
    parser.add_argument("--njmax", type=int, default=192)
    parser.add_argument("--solver-iterations", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--no-step-snapshots", action="store_true", help="Disable milestone archives for disposable benchmarks")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--no-feature-cache", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--physics-backend", choices=["eager", "fused", "graph"], default="eager")
    parser.add_argument("--map-bank-size", type=int, default=4096)
    args = parser.parse_args()
    if min(args.worlds, args.rollout, args.epochs, args.steps, args.minibatch, args.save_every,
           args.nconmax, args.njmax, args.solver_iterations) < 1:
        parser.error("steps, worlds, rollout, minibatch, and capacities must all be positive")
    if args.map_bank_size < 8:
        parser.error("--map-bank-size must be at least 8")
    if args.learning_rate <= 0 or args.red_penalty < 0 or args.anchor_weight < 0:
        parser.error("learning rate must be positive and penalties nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error(f"CUDA unavailable (Torch {torch.__version__}). Run SETUP.bat.")
        properties = torch.cuda.get_device_properties(device)
        print(f"Torch CUDA {torch.version.cuda} | {properties.name} | "
              f"{properties.total_memory / 1024**3:.2f} GiB | compute {properties.major}.{properties.minor}",
              flush=True)
        torch.zeros(1, device=device).add_(1.).item()
        # Capture on a private, non-default stream shared with Warp.
        torch.cuda.set_stream(torch.cuda.Stream(device=device))
    print(f"Warp {wp.__version__} | physics={device} | PPO={device} | {args.worlds} worlds", flush=True)
    initial = resolve_actor(args.initial_actor)
    digest = hashlib.sha256(initial.read_bytes()).hexdigest()
    anchor = load_policy(initial).to(device)
    checkpoint = args.output / "checkpoint.pt"
    profile = dict(version="sim2real-v6-teacher-no-network-v1",network="no_network_v1",optimizer_policy="frozen_encoder_kl_guard_v1",motor=os.getenv("KKWAK_MOTOR_MODEL","v6"),motor_profile_sha256=hashlib.sha256((Path(__file__).resolve().parents[2]/"kkwak_core/mg90s_v6.json").read_bytes()).hexdigest(),mode=os.getenv("KKWAK_SIM_PROFILE","real"),step=int(os.getenv("KKWAK_STEP_DEG",str(DEFAULT_STEP))),period=PERIOD_S,servo_rate=SERVO_RATE_DEG_S,drop=0.0)
    previous = None
    if checkpoint.exists():
        previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if previous.get("hardware_profile") != profile:
            parser.error("Hardware profile differs from saved checkpoint. Use a fresh output directory.")
        if previous["anchor_sha256"] != digest:
            parser.error("initial actor differs from this run. Use the original actor or a new output directory.")
    model = LatentPolicy(context_fraction=anchor.context_fraction)
    model.load_state_dict(anchor.state_dict() if previous is None else previous["actor"]["policy"])
    model.to(device).train()
    optimizer = torch.optim.AdamW(freeze_representation(model), lr=args.learning_rate)
    if previous is not None:
        optimizer.load_state_dict(previous["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = min(group["lr"],args.learning_rate)
    update = 0 if previous is None else previous["update"]
    consumed = 0 if previous is None else previous["transitions"]
    if args.export_only:
        if previous is None: parser.error("--export-only requires checkpoint.pt")
        atomic_save(previous["actor"], args.output / "latest_actor.pt")
        print("Exported existing teacher without further learning", flush=True)
        return
    final_target = consumed + args.steps
    run_seed = args.seed + update
    torch.manual_seed(run_seed)
    env = WarpRoutes(args.worlds, args.device, run_seed, red_penalty=args.red_penalty,
                     nconmax=args.nconmax, njmax=args.njmax, solver_iterations=args.solver_iterations,
                     use_graph=not args.no_graph, map_bank_size=args.map_bank_size,
                     physics_backend=args.physics_backend)
    audit_row = dict(env.layout_audit, seed=run_seed, update=update,
                     sampling="shuffled_cycle")
    (args.output / "map_bank_audit.json").write_text(json.dumps(audit_row, indent=2), encoding="utf-8")
    print("Map bank:", json.dumps(audit_row), flush=True)
    print(f"Feature cache={not args.no_feature_cache} | backend={env.physics_backend}", flush=True)
    print(f"Physics graph={'on' if env.graph is not None else 'off'} | "
          f"{consumed:,} -> {final_target:,} transitions (full worlds per control step)",
          flush=True)

    pending_milestones = ()

    def save():
        actor = actor_payload(model)
        actor["hardware_profile"]=profile
        payload = {"actor": actor, "anchor_sha256": digest, "optimizer": optimizer.state_dict(),
                   "transitions": consumed, "update": update, "hardware_profile":profile}
        # Publish immutable milestones before advancing the rolling checkpoint. If
        # interrupted, the older checkpoint can still cross the same milestone.
        for path in save_step_snapshots(args.output, payload, pending_milestones):
            print(f"Milestone snapshot: {path} (actual {consumed:,} transitions)", flush=True)
        atomic_save(payload, checkpoint)
        atomic_save(actor, args.output / "latest_actor.pt")

    # An existing checkpoint exactly on a threshold is safe to archive; never
    # invent snapshots for thresholds passed before the patch was installed.
    if not args.no_step_snapshots and consumed > 0 and consumed % SNAPSHOT_INTERVAL == 0:
        pending_milestones = (consumed,)
    save()
    pending_milestones = ()
    metrics = args.output / "training.jsonl"
    safe_to_save = True
    try:
        while consumed < final_target:
            safe_to_save = False
            started = time.perf_counter()
            remaining = final_target - consumed
            steps = min(args.rollout, (remaining + args.worlds - 1) // args.worlds)
            batches, stats, reward, family_stats = rollout(model, env, steps)
            overflow = env.capacity_failures()
            rollout_seconds = time.perf_counter() - started
            if overflow:
                raise RuntimeError(f"Contact/solver buffers overflowed in {overflow} world(s). "
                                   "Use fewer worlds or increase --nconmax / --njmax. "
                                   "The previous checkpoint was kept.")
            loss, kl, clip, accepted_epochs, rejected_epochs = optimize(model, anchor, optimizer, batches, args)
            if not torch.isfinite(torch.tensor(loss)):
                raise FloatingPointError("Non-finite PPO loss. The previous checkpoint was kept.")
            ppo_seconds = time.perf_counter() - started - rollout_seconds
            finished, succeeded, touched, early, outside = stats.tolist()
            family_counts = family_stats.cpu().tolist()
            n = steps * args.worlds
            before = consumed
            consumed += n
            pending_milestones = () if args.no_step_snapshots else crossed_milestones(before, consumed)
            update += 1
            row = {"update": update, "transitions": consumed, "reward": reward.item(),
                   "episodes": int(finished), "successes": int(succeeded),
                   "foot_contact_ratio": touched / n, "approx_kl": kl, "clip_fraction": clip,
                   "accepted_ppo_epochs": accepted_epochs, "rejected_ppo_epochs": rejected_epochs,
                   "learning_rate": optimizer.param_groups[0]["lr"], "network_profile":"no_network_v1",
                   "transitions_per_second": n / (time.perf_counter() - started),
                   "worlds": args.worlds, "red_penalty": args.red_penalty,
                   "rollout_seconds": rollout_seconds, "ppo_seconds": ppo_seconds,
                   "feature_cache": not args.no_feature_cache, "physics_backend": env.physics_backend,
                   "rollout_length": args.rollout, "minibatch": args.minibatch,
                   "map_mode": "diverse_5x5_v1", "fall_rule": FALL_RULE,
                   "early_green": int(early), "out_of_bounds": int(outside),
                   "family_episodes": dict(zip(FAMILIES, map(int, family_counts[0]))),
                   "family_successes": dict(zip(FAMILIES, map(int, family_counts[1])))}
            exposure = env.exposure_counts()
            exposure["stepped_by_family"] = dict(zip(FAMILIES, exposure["stepped_by_family"]))
            row["map_coverage"] = dict(exposure, bank_seed=run_seed)
            if device.type == "cuda":
                row["peak_torch_vram_mib"] = torch.cuda.max_memory_reserved(device) // 1024**2
                free, total = torch.cuda.mem_get_info(device)
                row["total_gpu_used_mib"] = (total - free) // 1024**2
                row["total_gpu_mib"] = total // 1024**2
            if env.motor_v6:
                # End-of-update snapshot across parallel worlds, not a temporal mean.
                row["motor_torque_abs_mean_nm"] = env.motor_torque.detach().abs().mean(0).cpu().tolist()
                row["joint_speed_abs_mean_rad_s"] = env.qvel[:, env.joint_qvel].detach().abs().mean(0).cpu().tolist()
            with metrics.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            safe_to_save = True
            if pending_milestones or update % args.save_every == 0 or consumed >= final_target:
                save()
                pending_milestones = ()
    except KeyboardInterrupt:
        if safe_to_save:
            save()
        print("\nInterrupted. Restart to resume from the last complete saved checkpoint.", flush=True)
        raise SystemExit(130)
    print(f"Actor: {args.output / 'latest_actor.pt'}", flush=True)


if __name__ == "__main__":
    main()
