"""Reproducible SIM benchmark and side-by-side videos for the direct-servo policies."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from .evaluate_latent_control import DT, map_rollout, mujoco, posture_measurements, solve
from .fall_policy import FALL_CONFIRM_STEPS, FALL_RULE
from .latent_control import load_policy
from .train_latent_routes import RouteTrial

_ACTOR = None


def init_worker(checkpoint):
    global _ACTOR
    torch.set_num_threads(1)
    _ACTOR = load_policy(checkpoint)


def benchmark_case(job):
    name, seed, seconds = job
    row, _ = map_rollout(_ACTOR, name, seed, time_limit=seconds, path_heading=True,
                         record_trace=False)
    return row


def synthetic_case(seed):
    trial = RouteTrial(seed)
    while True:
        action = solve(_ACTOR, *trial.inputs())[0]
        _, done, success = trial.step(action)
        if done:
            break
    return {"seed": seed, "reached": success, "waypoints": trial.index - 1,
            "total_waypoints": len(trial.route) - 1, "steps": trial.steps}


def benchmark(args):
    jobs = [(name, args.seed + j, args.seconds)
            for name in ("exam", "expert") for j in range(args.count)]
    aux_jobs = range(args.synthetic_seed, args.synthetic_seed + args.count)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.checkpoint,)) as pool:
        synthetic = list(pool.map(synthetic_case, aux_jobs))
        maps = list(pool.map(benchmark_case, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               "mujoco_version": mujoco.__version__, "fall_rule": FALL_RULE, "seconds": args.seconds, "path_heading": True,
               "map_seeds": [args.seed, args.seed + args.count - 1],
               "synthetic": synthetic, "maps": maps}
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("synthetic", sum(row["reached"] for row in synthetic), "/", len(synthetic), flush=True)
    for name in ("exam", "expert"):
        rows = [row for row in maps if row["map"] == name]
        print(name, {key: float(np.mean([row[key] for row in rows]))
                     for key in ("waypoints", "blue", "red_contact_ratio", "duration")},
              {s: sum(row["status"] == s for row in rows) for s in sorted({
                  row["status"] for row in rows
              })}, flush=True)


class MapVideo:
    width = 640
    height = 576
    render_height = 464
    speed = 2
    fps = round(1 / DT)
    palette = {1: (226, 69, 63), 2: (237, 243, 247), 3: (38, 170, 92), 4: (54, 143, 197)}

    def __init__(self, target, title, name, seed):
        import cv2
        import imageio.v2 as imageio
        self.cv = cv2
        self.title = title
        self.name = name.upper()
        self.seed = seed
        self.writer = imageio.get_writer(target, fps=self.fps, codec="libx264", quality=8,
                                         ffmpeg_params=["-threads", "2"])
        self.renderer = None
        self.track = []
        self.terminal = None

    def start(self, plant, grid, planned):
        self.plant, self.grid, self.planned = plant, grid, planned
        self.plant.configure_board(grid)
        self.renderer = mujoco.Renderer(plant.model, height=self.render_height, width=self.width)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (.17, 0., .005)
        self.camera.distance = 1.00
        self.camera.elevation = -80.
        self.camera.azimuth = 90.
        self.capture(0, plant.body_pose(), False, 1, 0, 0, None)

    def label(self, frame, value, at, scale=.57, colour=(242, 245, 250), thickness=1):
        self.cv.putText(frame, value, at, self.cv.FONT_HERSHEY_SIMPLEX,
                        scale, colour, thickness, self.cv.LINE_AA)

    def capture(self, step, pose, contact, index, touched, blue, status):
        self.track.append(self.pixel(pose))
        if step % self.speed and not status:
            return
        cv = self.cv
        self.renderer.update_scene(self.plant.data, camera=self.camera)
        frame = np.full((self.height, self.width, 3), (19, 27, 39), dtype=np.uint8)
        frame[64:64 + self.render_height] = self.renderer.render()
        self.label(frame, f"{self.name}   /   {self.title}", (14, 25), .71, thickness=2)
        self.label(frame, f"Sim {step * DT:05.2f}s   |   Seed {self.seed}   |   2x speed",
                   (14, 48))
        cv.rectangle(frame, (434, 316), (630, 520), (19, 27, 39), -1)
        self.label(frame, "PPO route / actual track", (444, 334), .42)
        for row in range(5):
            for col in range(5):
                x, y = 447 + col * 33, 345 + row * 33
                cv.rectangle(frame, (x, y), (x + 31, y + 31),
                             self.palette.get(self.grid[row, col], (103, 115, 131)), -1)
        route = np.array([self.pixel(point) for point in self.planned], np.int32)
        cv.polylines(frame, [route], False, (39, 58, 83), 2, cv.LINE_AA)
        if len(self.track) > 1:
            cv.polylines(frame, [np.asarray(self.track, np.int32)], False, (255, 193, 12),
                         2, cv.LINE_AA)
        cv.circle(frame, self.track[-1], 4, (15, 23, 35), -1, cv.LINE_AA)
        if index < len(route):
            cv.circle(frame, tuple(route[index]), 5, (15, 23, 35), 2, cv.LINE_AA)
        self.label(frame, f"Waypoints {index - 1}/{len(route)-1}     Blue {blue}/{np.sum(self.grid == 4)}",
                   (14, 549), .53)
        colour = (255, 142, 126) if contact or (status and status != "goal") else (242, 245, 250)
        result = status.replace("_", " ").upper() if status else ("TOUCH" if contact else "TRACKING")
        self.label(frame, f"Red-foot steps {touched}     {result}", (322, 549), .53, colour)
        pose_info = posture_measurements(self.plant.last)
        labels = {"inverted": "INVERTED", "sustained_tilt": "SUSTAINED TILT",
                  "low_without_support": "LOW + <2 FEET"}
        reasons = " / ".join(labels[reason] for reason in pose_info["fall_reasons"])
        diagnostic = (f"IMU {pose_info['torso_imu_height_mm']:.1f} mm"
                      f"   Roll {pose_info['roll_deg']:+.1f}   Pitch {pose_info['pitch_deg']:+.1f}"
                      f"   Tilt {pose_info['body_tilt_deg']:.1f} deg"
                      f"   Feet {pose_info['feet_in_contact']}/4")
        if reasons:
            diagnostic += f"   |   {reasons}"
        elif pose_info["fall_unstable_steps"]:
            diagnostic += f"   |   CHECK {pose_info['fall_unstable_steps']}/{FALL_CONFIRM_STEPS}"
        self.label(frame, diagnostic, (14, 568), .42, colour)
        self.writer.append_data(frame)
        if status:
            self.terminal = frame

    @staticmethod
    def pixel(point):
        return (int(np.clip(529 + point[0] * 33 / .14, 442, 620)),
                int(np.clip(427 - point[1] * 33 / .14, 340, 513)))

    def close(self):
        if self.terminal is not None:
            for _ in range(round(self.fps * 1.3)):
                self.writer.append_data(self.terminal)
        self.writer.close()
        if self.renderer is not None:
            self.renderer.close()


def render(args):
    from imageio_ffmpeg import get_ffmpeg_exe

    torch.set_num_threads(1)
    actors = [load_policy(args.before), load_policy(args.after)]
    args.output.mkdir(parents=True, exist_ok=True)
    titles = ("Before extra training", "After extra training")
    summary = {}
    for name in ("exam", "expert"):
        with tempfile.TemporaryDirectory() as scratch:
            inputs = [Path(scratch) / f"{i}.mp4" for i in range(2)]
            rows = []
            for actor, title, target in zip(actors, titles, inputs):
                renderer = MapVideo(target, title, name, args.seed)
                try:
                    row, trace = map_rollout(actor, name, args.seed, time_limit=args.seconds,
                                             path_heading=True, frame_sink=renderer)
                finally:
                    renderer.close()
                rows.append(row)
                version = "before" if len(rows) == 1 else "after"
                trace_path = args.output / f"{name}_{version}_trace.json"
                trace_path.write_text(json.dumps(trace), encoding="utf-8")
            # Freeze the final measured frame of any run that terminates early.
            padding = [max(r["duration"] for r in rows) - r["duration"] for r in rows]
            filters = ";".join(
                f"[{i}:v]tpad=stop_mode=clone:stop_duration={d/MapVideo.speed + .12:.4f}[v{i}]"
                for i, d in enumerate(padding)
            ) + ";[v0][v1]hstack=shortest=1"
            output = args.output / f"KKWAK_{name.capitalize()}_Extra_Training.mp4"
            subprocess.run(
                [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(inputs[0]), "-i", str(inputs[1]), "-filter_complex_threads", "1",
                 "-filter_complex", filters, "-an", "-c:v", "libx264", "-threads", "2",
                 "-crf", "21", "-preset", "fast", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(output)], check=True,
            )
            summary[name] = rows
            print(name, rows, flush=True)
    (args.output / "video_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("--checkpoint", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--seed", type=int, default=37301)
    bench.add_argument("--synthetic-seed", type=int, default=652913)
    bench.add_argument("--seconds", type=float, default=45.)
    bench.add_argument("--count", type=int, default=30)
    bench.add_argument("--workers", type=int, default=5)
    clip = sub.add_parser("render")
    clip.add_argument("--before", type=Path, required=True)
    clip.add_argument("--after", type=Path, required=True)
    clip.add_argument("--output", type=Path, required=True)
    clip.add_argument("--seed", type=int, default=37301)
    clip.add_argument("--seconds", type=float, default=45.)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < DT:
        parser.error("at least one control interval is required")
    if args.command == "render":
        render(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
