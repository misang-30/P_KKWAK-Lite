"""Offline observer demo; no robot commands are sent."""

import argparse, json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kkwak_paths import PAIR
from kkwak_observer.camera_observer import load_observer, Observer, PosePacket

ROOT = Path(__file__).resolve().parent


def run(
    records,
    observer_path=PAIR / "observer.pt",
    actor_path=PAIR / "actor.pt",
    device="cpu",
):
    controller = Observer(load_observer(observer_path, actor_path, device=device))
    for row in records:
        packet = PosePacket(**row["packet"]) if row.get("packet") is not None else None
        result = controller.estimate(row["now_s"], row["previous_action"], packet)
        yield {
            "now_s": row["now_s"],
            "valid": result is not None,
            **(
                {
                    "pose": result[0].tolist(),
                    "state": result[1].tolist(),
                    "age_s": result[2],
                }
                if result is not None
                else {}
            ),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "tests/sample.json")
    p.add_argument("--output", type=Path, default=ROOT / "output/estimate.json")
    p.add_argument("--observer", type=Path, default=PAIR / "observer.pt")
    p.add_argument("--actor", type=Path, default=PAIR / "actor.pt")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    results = list(run(json.loads(a.input.read_text()), a.observer, a.actor, a.device))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(results, indent=2))
    print(
        f"{len(results)} ticks; {sum(r['valid'] for r in results)} valid -> {a.output}"
    )


if __name__ == "__main__":
    main()
