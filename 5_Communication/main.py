"""KKWAK Lite read-only checks and offline action conversion."""
import argparse
import json
from pathlib import Path
import sys
from contextlib import redirect_stdout
from kkwak_comm import Communication, NEUTRAL, limit_angles

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--action", type=Path)
    choice.add_argument("--mode", choices=["usb", "wifi"], type=lambda s:s.lower().replace("-",""))
    choice.add_argument("--config", type=Path, nargs="?", const=ROOT.parent/"1_Vision/config.json")
    parser.add_argument("--port")
    parser.add_argument("--host")
    parser.add_argument("--robot-id", help="Verify identity and run read-only preflight")
    args = parser.parse_args()
    if args.action:
        data = json.loads(args.action.read_text(encoding="utf-8-sig"))
        if "servo_names" in data and data["servo_names"] != ["R1","R2","L1","L2","R3","R4","L3","L4"]:
            raise ValueError("Unexpected servo order")
        result = dict(target_deg=limit_angles(data["normalized_action"], NEUTRAL, 0).tolist(), sent=False)
    elif args.mode or args.config:
        if args.config and (args.host or args.port):
            parser.error("Use --config alone or --mode with --host/--port")
        session = (Communication.from_config(args.config, robot_id=args.robot_id) if args.config
                   else Communication(args.mode, args.port, args.host, robot_id=args.robot_id))
        with session, redirect_stdout(sys.stderr):
            result = session.verify() if args.robot_id else session.get_status()
    else:
        parser.print_help()
        return
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, ImportError, TypeError) as exc:
        sys.exit(f"Communication error: {exc}")
