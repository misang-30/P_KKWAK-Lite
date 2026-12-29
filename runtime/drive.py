import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from contextlib import contextmanager
from kkwak_comm.core.control_clock import control_now

from kkwak_comm.usb.transport import USB
from kkwak_comm.core.command_contract import (
    DEFAULT_STEP,
    PERIOD_S,
    valid_step,
    step_label,
)
from kkwak_comm.wifi.wifi_key import read_key
from kkwak_comm.wifi.wifi_transport import Wifi, WifiNoResponse, connect
from kkwak_comm.core.recovery import RecoveryBlocked
from kkwak_comm.core.link_preflight import probe_recovery_link
from kkwak_comm.wifi.real_robot import KkwakControllerClient, KkwakConnectionError

from .system import ROOT
from .faults import RedCellGameOver
from kkwak_paths import CONFIG
from .settings import ACTOR, OBSERVER, PLANNER, STATE, PC_REVISION


@contextmanager
def live_lock(path=ROOT / "runtime/.observer_live.lock"):
    """OS releases the exclusive lock even on process exit; never delete the lock file."""
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if __import__("os").name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(
                "Another live Observer is running. Close it before starting a new session."
            ) from exc
        yield


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("--state", type=Path, default=STATE)
    p.add_argument(
        "--buffered-camera",
        action="store_true",
        help="Use background shared-file reader; preserves original timestamps and failures",
    )
    p.add_argument("--actor", type=Path, default=ACTOR)
    p.add_argument("--observer", type=Path, default=OBSERVER)
    p.add_argument("--planner", type=Path, default=PLANNER)
    p.add_argument(
        "--live", action="store_true", help="Explicitly enable motor actuation."
    )
    link = p.add_mutually_exclusive_group()
    link.add_argument(
        "--host", help="Robot IPv4 address on the same local Wi-Fi network."
    )
    link.add_argument("--port", help="USB serial COM port (115200 baud).")
    p.add_argument(
        "--robot-id", default=None, help="Expected HTTP robot ID for automatic Stand."
    )
    p.add_argument(
        "--check-link",
        action="store_true",
        help="Check Wi-Fi or USB link without motor commands.",
    )
    p.add_argument("--log", type=Path)
    p.add_argument("--pitch-x", type=float, default=CONFIG["pitch_x"])
    p.add_argument("--pitch-y", type=float, default=CONFIG["pitch_y"])
    p.add_argument(
        "--seconds",
        type=float,
        help="Live duration in seconds. 0 waits for goal, stop or a control fault.",
    )
    p.add_argument("--period-ms", type=int, choices=(40,), default=int(PERIOD_S * 1000))
    p.add_argument(
        "--step-degrees",
        type=int,
        default=DEFAULT_STEP,
        help="0 = direct targets; positive = optional delta limit.",
    )
    p.add_argument("--max-age", type=float, default=CONFIG["max_age"])
    p.add_argument("--log-scene", action="store_true")
    p.add_argument(
        "--relaxed-turns",
        action="store_true",
        help="Trial: near-centre intermediate white turn gate only.",
    )
    p.add_argument(
        "--raw-camera",
        action="store_true",
        help="Bypass pose filtering for A/B comparison",
    )
    p.add_argument(
        "--auto-recover",
        action="store_true",
        help="Auto reconnect/replan; after a full stop require RESUME approval",
    )
    p.add_argument(
        "--auto-resume-camera",
        action="store_true",
        help="MOVE authorizes bounded camera-only resume after confirmed HALT; other stops require approval",
    )
    p.add_argument(
        "--auto-resume-link",
        action="store_true",
        help="Allow verified transient link and bounded waypoint recovery under MOVE approval",
    )
    p.add_argument("--recovery-timeout", type=float, default=45.0)
    p.add_argument(
        "--max-recoveries",
        type=int,
        default=-1,
        help="Legacy argument. Recovery counts are diagnostic only.",
    )
    p.add_argument(
        "--goal-dance",
        action="store_true",
        help="One official dance after confirmed final goal (Wi-Fi only)",
    )
    p.add_argument(
        "--gui-link", action="store_true", help="Use the link saved by 0_GUI"
    )
    from . import operator_input

    p.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--manual", action="store_true", help="Managed Wi-Fi directional control")
    p.add_argument("--gait-auto", action="store_true", help="Camera-guided Wi-Fi gait control")
    args = p.parse_args(argv)
    if args.gait_auto and (args.manual or not (args.live and args.managed and args.host)
                           or args.auto_recover or args.goal_dance):
        p.error("Gait Auto requires managed Wi-Fi live mode without recovery or dance")
    if args.manual and not (args.live and args.managed and args.host):
        p.error("Manual requires GUI live mode and a Wi-Fi host")
    if args.managed:
        operator_input.listen()
    if args.gui_link:
        if args.port or args.host:
            p.error("Use --gui-link alone or --port/--host")
        from kkwak_comm import Communication

        try:
            link = Communication.from_config(ROOT / "1_Vision/config.json")
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            p.error(str(exc))
        if link.mode == "usb":
            args.port = link.port
        else:
            args.host = link.host
    if args.live and args.check_link:
        p.error("Choose one of --live and --check-link")
    if args.live or (args.port and args.check_link):
        import re

        if not re.fullmatch(r"[0-9a-fA-F]{4}", args.robot_id or ""):
            p.error("Supply --robot-id with the four hexadecimal digits of your robot")
        args.robot_id = args.robot_id.upper()
    if args.live and args.state.resolve() != STATE.resolve():
        p.error("Live mode uses the Lite camera output only")
    if not (args.check_link or args.manual or args.gait_auto):
        import torch
        from .safety import preview_start
        from . import usb_gates
        from .control_loop import drive, load_control_models, try_relocate
        from .model_pair import verify_pair

        if args.actor.parent.resolve() != args.observer.parent.resolve():
            p.error("Actor and Observer must share a verified pair directory")
        pair = verify_pair(args.actor.parent)
        if tuple(x.resolve() for x in (args.actor, args.observer)) != pair:
            p.error("Select the actor.pt and observer.pt listed in pair.json")
    if args.check_link:
        if args.port:
            from kkwak_comm.usb.usb_session import open_usb, preflight, benchmark

            try:
                with open_usb(args.port) as stream:
                    dev = USB(stream)
                    preflight(dev, args.robot_id, require_idle=True)
                    result = benchmark(dev)
                    print(f"USB 점검 성공 · {args.port} · ID {args.robot_id} · "
                          f"{result['received']}/{result['samples']} 응답 · p95 {result['p95_ms']:.1f} ms")
            except (OSError, ValueError, ImportError) as exc:
                if isinstance(exc, OSError) and "write timeout" in str(exc).lower():
                    p.exit(2, f"USB {args.port} 쓰기 시간 초과 · Arduino USB CDC On Boot = Enabled 확인 후 재업로드하세요.\n")
                p.exit(2, f"USB check: {exc}\n")
            return
        if not args.host:
            p.error("--check-link requires --host or --port")
        try:
            with connect(args.host) as connection:
                device = Wifi(connection, read_key())
                if args.robot_id:
                    client = KkwakControllerClient(
                        "http://" + args.host,
                        direct=True,
                        expected_id=args.robot_id.upper(),
                        timeout_seconds=1,
                    )
                    probe_recovery_link(device, client, args.robot_id.upper())
                pca, stand = device.check()
            print(
                f"Wi-Fi ACK OK | PCA ready: {pca} | Stand complete: {stand} | "
                f"INFO checks: {device.info_attempts} | SET retry: {device.supports_set_retry} | mode: {step_label(device.max_step)}"
            )
        except (ValueError, OSError) as exc:
            p.exit(2, f"Wi-Fi check: {exc}\n")
        return
    if (args.auto_resume_camera or args.auto_resume_link) and not args.auto_recover:
        p.error("--auto-resume-camera requires --auto-recover")
    if args.auto_recover and not (args.live and args.host):
        p.error("--auto-recover requires --live --host")
    if not 5 <= args.recovery_timeout <= 120:
        p.error("--recovery-timeout must be 5..120 seconds.")
    if args.live and not (args.host or args.port):
        p.error("--live requires --host or --port")
    if not all(math.isfinite(x) and x > 0 for x in (args.pitch_x, args.pitch_y)):
        p.error("Provide positive measured cell pitches in metres.")
    if not valid_step(args.step_degrees) or not 0.08 <= args.max_age <= 0.24:
        p.error("Invalid motor or camera limits.")
    args.seconds = (
        args.seconds if args.seconds is not None else (12.0 if args.live else 20.0)
    )
    if not (1 <= args.seconds <= 300 or args.live and args.seconds == 0):
        p.error("Specify 1–300 seconds, or 0 for live without a session limit.")
    if args.log is None:
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.log = (
            ROOT / "runtime/logs" / f"{name}_{'live' if args.live else 'shadow'}.jsonl"
        )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    stage = "initializing"

    def startup(name):
        nonlocal stage
        stage = name
        with args.log.with_suffix(".startup.jsonl").open(
            "a", encoding="utf-8"
        ) as trace:
            print(
                json.dumps(
                    dict(
                        stage=name,
                        time=datetime.now().isoformat(),
                        revision=PC_REVISION,
                    )
                ),
                file=trace,
            )

    def approve(prompt):
        startup("awaiting_MOVE")
        if operator_input.prompt(prompt).strip() != "MOVE":
            startup("cancelled")
            print("MOVE not confirmed. No motion requested.", flush=True)
            return False
        startup("MOVE_confirmed")
        return True

    try:
        if not (args.manual or args.gait_auto):
            torch.set_num_threads(1)
        print("PC control revision:", PC_REVISION, flush=True)
        if args.live:
            startup("live_lock")
            with live_lock():
                if args.manual or args.gait_auto:
                    from .manual import run_manual

                    startup("gait_preflight" if args.gait_auto else "manual_preflight")
                    client = KkwakControllerClient(
                        "http://" + args.host, direct=True,
                        expected_id=args.robot_id, timeout_seconds=0.35,
                    )
                    with connect(args.host) as connection:
                        device = Wifi(connection, read_key())
                        _, status = probe_recovery_link(device, client, args.robot_id)
                        if args.gait_auto:
                            from .gait_auto import run_gait
                            run_gait(args, client, status, approve)
                        else:
                            run_manual(client, status, approve)
                    return
                startup("loading_models")
                print("Checking Actor, Observer and planner before MOVE...", flush=True)
                models = load_control_models(args)
                startup("models_ready")
                print(
                    f"Models ready. Motion time limit: {args.seconds:g} seconds."
                    if args.seconds
                    else "Models ready. No session time limit.",
                    flush=True,
                )
                prompt = "Verify clear test area and reachable stop switch. Stand is automatic on Wi-Fi. Type MOVE: "
                if args.host:
                    startup("link_preflight")
                    key = read_key()
                    if os.environ.get("KKWAK_ASYNC_UDP", "1") != "0":
                        from kkwak_comm.wifi.async_wifi import AsyncWifi

                        device = AsyncWifi(connect(args.host), key)
                        print(
                            "UDP transport: async-worker (single in-flight SET, ACK commit)",
                            flush=True,
                        )
                    else:
                        print("UDP transport: synchronous", flush=True)
                        device = Wifi(connect(args.host), key)
                    try:
                        if args.host:
                            preflight_end = (
                                control_now(time) + args.recovery_timeout
                                if args.seconds
                                else math.inf
                            )
                            attempts = 0
                            while True:
                                operator_input.checkpoint()
                                try:
                                    client = KkwakControllerClient(
                                        controller_url="http://" + args.host,
                                        robot_host=args.host,
                                        direct=True,
                                        expected_id=str(args.robot_id),
                                        timeout_seconds=0.65,
                                    )
                                    diag, status = probe_recovery_link(
                                        device, client, args.robot_id, attempts=1
                                    )
                                    break
                                except (WifiNoResponse, KkwakConnectionError) as exc:
                                    if (
                                        isinstance(exc, KkwakConnectionError)
                                        and not str(exc).startswith(
                                            "controller request failed:"
                                        )
                                    ) or control_now(time) >= preflight_end:
                                        raise
                                    attempts += 1
                                    if attempts % 3 == 0:
                                        try_relocate(args, device)
                                    print(
                                        f"Waiting stopped for startup link: {exc}",
                                        flush=True,
                                    )
                                    try:
                                        device.reconnect(args.host)
                                    except OSError:
                                        pass
                                    time.sleep(min(4.0, 0.4 * attempts))
                            print(
                                f"Signed DIAG verified | firmware {status.get('fw')} | boot {diag['bootId']} | PCA {status.get('pcaReady')}",
                                flush=True,
                            )
                            if (
                                status.get("pcaReady") is not True
                                or status.get("observerActive") is not False
                                or status.get("motionRunning") is not False
                                or status.get("currentCommand") != ""
                            ):
                                raise RecoveryBlocked(
                                    "Robot not idle/ready; no motion enabled."
                                )
                        if args.auto_resume_camera or args.auto_resume_link:
                            print(
                                "MOVE also authorizes bounded verified recovery; keep clear and supervise. Ctrl+C or physical stop cancels.",
                                flush=True,
                            )
                        preview_start(args)
                        if approve(prompt):
                            if args.buffered_camera:
                                from .camera_channel import BufferedCamera

                                with BufferedCamera(args.state) as source:
                                    args.state = source
                                    result = drive(args, device, models=models)
                            else:
                                result = drive(args, device, models=models)
                            if result:
                                raise SystemExit(result)
                    finally:
                        device.close()
                else:
                    from kkwak_comm.usb.usb_session import (
                        open_usb,
                        preflight,
                        prepare_stand,
                    )
                    from .camera_channel import BufferedCamera

                    startup("usb_preflight")
                    with open_usb(args.port) as stream:
                        device = USB(stream)
                        print(
                            f"USB serial: {args.port} | 115200 baud | no Wi-Fi fallback",
                            flush=True,
                        )
                        preflight(device, args.robot_id, require_idle=True)
                        preview_start(args)
                        if not approve(
                            "Verify clear test area, cable slack and reachable servo power switch. USB Stand + live motion; resume requires approval. Type MOVE: "
                        ):
                            return
                        preflight(device, args.robot_id, require_idle=True)
                        device.initial_stats = device.stats()
                        # Stand, fresh camera replan, and ARM all use this same open serial port.
                        try:
                            if args.buffered_camera:
                                with BufferedCamera(args.state) as source:
                                    args.state = source
                                    prepare_stand(
                                        args, device, models[2], gates=usb_gates
                                    )
                                    result = drive(args, device, models=models)
                            else:
                                prepare_stand(args, device, models[2], gates=usb_gates)
                                result = drive(args, device, models=models)
                        finally:
                            # Also covers failures before drive() establishes its own finally.
                            try:
                                device.halt()
                            except OSError as exc:
                                print(
                                    f"USB HALT unconfirmed: {exc}. Use physical servo power switch.",
                                    flush=True,
                                )
                        if result:
                            raise SystemExit(result)
        else:
            print("SHADOW mode. No servo commands will be transmitted.", flush=True)
            drive(args)
    except RedCellGameOver as exc:
        print(str(exc), flush=True)
        startup("red_game_over")
    except operator_input.StopRequested:
        print("Stop requested. Session exited.", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        import traceback

        if args.log.is_file():
            stage = "controller"
        print(f"Session ended ({stage}): {exc or type(exc).__name__}", flush=True)
        try:
            failure = args.log.with_suffix(".failure.json")
            failure.write_text(
                json.dumps(
                    {
                        "reason": str(exc),
                        "type": type(exc).__name__,
                        "time": datetime.now().isoformat(),
                        "stage": stage,
                        "traceback": traceback.format_exc(),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print("Failure details:", failure, flush=True)
        except OSError as error:
            print("Cannot write failure details:", error, flush=True)
        raise SystemExit(2) from exc
    finally:
        print(
            "Log:",
            args.log if args.log.is_file() else args.log.with_suffix(".startup.jsonl"),
            flush=True,
        )


if __name__ == "__main__":
    from .timing import precise_timer

    with precise_timer():
        main()
