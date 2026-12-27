"""KKWAK Lite launcher. GUI by default, never starts live motion implicitly."""

import argparse
from pathlib import Path
import subprocess
import sys
from kkwak_paths import ROOT, CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--test", "--self-test", action="store_true", help="Synthetic shadow test"
    )
    group.add_argument("--simulate", action="store_true", help="Offline JSON pipeline")
    group.add_argument(
        "--shadow", action="store_true", help="Camera inference without motion"
    )
    group.add_argument("--live", action="store_true", help="Supervised robot session")
    group.add_argument("--check-link", action="store_true", help="Read-only link check")
    args, rest = parser.parse_known_args()
    if args.simulate:
        from runtime.system import simulate

        sim = argparse.ArgumentParser()
        sim.add_argument(
            "--map", type=Path, default=ROOT / "2_PathPlanner/tests/sample_map.json"
        )
        sim.add_argument(
            "--output", type=Path, default=ROOT / "output/runtime_report.json"
        )
        sim.add_argument(
            "--pitch",
            type=float,
            nargs=2,
            default=[CONFIG["pitch_x"], CONFIG["pitch_y"]],
        )
        opts = sim.parse_args(rest)
        print(simulate(opts.map, opts.pitch, opts.output))
        return 0
    if args.test:
        if rest:
            parser.error("Use --test alone")
        from runtime.selftest import run

        run()
        return 0
    if args.shadow or args.live or args.check_link:
        from runtime.drive import main as run
        from runtime.timing import precise_timer

        if args.live or args.check_link:
            rest.append("--live" if args.live else "--check-link")
            if not any(
                x.split("=")[0] in ("--port", "--host", "--gui-link") for x in rest
            ):
                rest.append("--gui-link")
        with precise_timer():
            return run(rest)
    return subprocess.call(
        [sys.executable, str(ROOT / "0_GUI/main.py"), "--observer-export", *rest],
        cwd=ROOT / "0_GUI",
    )


if __name__ == "__main__":
    raise SystemExit(main())
