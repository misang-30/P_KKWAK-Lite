"""Offline integration runner. Hardware commands are deliberately disabled."""

import json, math, subprocess, sys, tempfile
from pathlib import Path
from kkwak_paths import ROOT


def invoke(module, *args):
    folder = ROOT / module
    result = subprocess.run(
        [sys.executable, str(folder / "main.py"), *map(str, args)],
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"{module}: {result.stderr or result.stdout}")
    return result.stdout


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def geometry(path, matrix, pitch):
    if len(pitch) != 2 or any(not math.isfinite(p) or p <= 0 for p in pitch):
        raise ValueError("pitch must be positive metres")

    def center(cell):
        r, c = cell
        return [(c - 2) * pitch[0], (2 - r) * pitch[1]]

    points = [center(c) for c in path]
    route = []
    for a, b in zip(points, points[1:]):
        if a != b:
            route.append([*b, math.atan2(b[1] - a[1], b[0] - a[0])])
    red = [
        center((r, c))
        for r, row in enumerate(matrix)
        for c, v in enumerate(row)
        if v == 1
    ]
    return points, route, red


def simulate(map_path, pitch, output):
    """One offline control tick, synthetic camera pose at planned start; no physics."""
    data = read(map_path)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        plan = t / "plan.json"
        obs = t / "obs.json"
        action = t / "action.json"
        invoke("2_PathPlanner", "--map", Path(map_path).resolve(), "--output", plan)
        p = read(plan)
        if not p["safe"] or not p["mission_complete"]:
            raise RuntimeError("Planner did not produce a safe complete mission")
        points, route, red = geometry(p["path"], data["matrix"], pitch)
        if not route:
            raise RuntimeError("No movement required")
        x, y = points[0]
        yaw = math.pi / 2 - data.get("direction", 0) * math.pi / 2
        records = [
            dict(
                now_s=1 + i * 0.04,
                previous_action=[0] * 8,
                packet=dict(capture_s=0.99 + i * 0.04, x_m=x, y_m=y, yaw_rad=yaw),
            )
            for i in range(4)
        ]
        write(t / "records.json", records)
        invoke("3_Observer", "--input", t / "records.json", "--output", obs)
        estimates = read(obs)
        if len(estimates) != 4 or not all(e["valid"] for e in estimates):
            raise RuntimeError("Observer invalid")
        write(
            t / "motion.json",
            dict(
                history=[e["state"] for e in estimates],
                pose=estimates[-1]["pose"],
                route=route,
                red=red,
            ),
        )
        invoke("4_MotionController", "--input", t / "motion.json", "--output", action)
        converted = json.loads(invoke("5_Communication", "--action", action))
        if converted.get("sent") is not False:
            raise RuntimeError("Unexpected transport result")
        report = dict(
            mode="offline_synthetic_single_tick",
            hardware_sent=False,
            pitch_m=pitch,
            plan=p,
            observer=estimates,
            motion=read(action),
            communication=converted,
        )
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        write(output, report)
        return output
