"""Offline motion policy inference. Never sends hardware commands."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kkwak_paths import PAIR
from kkwak_motion.latent_control import (
    load_policy,
    scene_tokens,
    ACTION_SCALE,
    SERVO_NAMES,
)

ROOT = Path(__file__).resolve().parent


def predict(model, history, pose, route, red=()):
    history = np.asarray(history, dtype=np.float32)
    if history.shape != (4, 38) or not np.isfinite(history).all():
        raise ValueError("history must be finite 4x38")
    pose = np.asarray(pose, dtype=float)
    route = np.asarray(route, dtype=float)
    red = np.asarray(red, dtype=float).reshape(-1, 2)
    if (
        pose.shape != (3,)
        or route.ndim != 2
        or route.shape[1] != 3
        or not len(route)
        or not all(np.isfinite(x).all() for x in (pose, route, red))
    ):
        raise ValueError("invalid pose/route/red")
    tokens = scene_tokens(pose, route, red)
    with torch.inference_mode():
        raw, value, _ = model(
            torch.from_numpy(history[None]), torch.from_numpy(tokens[None])
        )
    raw = raw[0].numpy()
    action = np.clip(raw, -1, 1)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite model output")
    return {
        "servo_names": list(SERVO_NAMES),
        "raw_actor": raw.tolist(),
        "normalized_action": action.tolist(),
        "relative_offset_rad": (action * ACTION_SCALE).tolist(),
        "critic_value": float(value[0]),
        "scene_tokens": tokens.tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "tests/sample.json")
    p.add_argument("--output", type=Path, default=ROOT / "output/action.json")
    p.add_argument("--actor", type=Path, default=PAIR / "actor.pt")
    a = p.parse_args()
    if a.actor.resolve() == (PAIR / "actor.pt").resolve():
        expected = json.loads((PAIR / "pair.json").read_text())["actor_sha256"]
        if hashlib.sha256(a.actor.read_bytes()).hexdigest() != expected:
            raise ValueError("actor hash mismatch")
    result = predict(load_policy(a.actor), **json.loads(a.input.read_text()))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print(a.output)


if __name__ == "__main__":
    main()
