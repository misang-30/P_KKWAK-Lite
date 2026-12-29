"""Sesame web gait commands with short leases and GUI heartbeats."""
import queue
import time

from . import operator_input

DIRECTIONS = {"Up": "forward", "Down": "backward", "Left": "left", "Right": "right"}
TTL_MS = 350


def validate(status, boot, idle=False):
    if (status.get("bootId") != boot or status.get("pcaReady") is not True
            or status.get("observerActive") is not False or "goWatch" not in status):
        raise RuntimeError("Manual: 로봇 연결, 드라이버 또는 제어 세션을 확인하세요.")
    if idle and (status.get("currentCommand") or status.get("motionRunning")
                 or status["goWatch"]):
        raise RuntimeError("Manual: 로봇이 다른 동작을 실행 중입니다.")


def stop_walk(client, boot):
    try:
        client.emergency_stop()
        status = client.status()
        validate(status, boot)
        if status.get("motionStopped") is not True or status.get("currentCommand") or status["goWatch"]:
            raise RuntimeError("PWM OFF 확인 실패")
    except Exception as exc:
        raise RuntimeError("Manual stop unconfirmed · 서보 전원을 차단하세요.") from exc


def latest_key(line):
    while True:
        try:
            line = operator_input.answers.get_nowait()
        except queue.Empty:
            break
    operator_input.checkpoint()
    kind, key, stamp = line.split()
    if kind != "KEY" or key not in (*DIRECTIONS, "Idle"):
        raise ValueError("Invalid manual input")
    if not 0 <= time.monotonic() - float(stamp) < 0.2:
        raise RuntimeError("Manual: 입력 지연으로 종료")
    return key


def run_manual(client, status, approve):
    boot = status["bootId"]
    validate(status, boot, idle=True)
    if not approve("Manual Wi-Fi directional control. Type MOVE: "):
        return
    validate(client.status(), boot, idle=True)
    operator_input.checkpoint()
    print("MANUAL_READY", flush=True)
    active = None
    renewed = 0.0
    try:
        while True:
            operator_input.checkpoint()
            try:
                line = operator_input.answers.get(timeout=0.5)
            except queue.Empty:
                raise RuntimeError("Manual: GUI 입력 시간 초과") from None
            key = latest_key(line)
            if active and key != active:
                stop_walk(client, boot)
                active = None
                continue
            if key == "Idle" or (active and time.monotonic() - renewed < 0.10):
                continue
            current = client.status()
            validate(current, boot, idle=not active)
            if active and (not current["goWatch"] or current.get("currentCommand") != DIRECTIONS[key]):
                raise RuntimeError("Manual: 이동 명령 만료 또는 외부 정지")
            operator_input.checkpoint()
            if latest_key(line) != key:
                if active:
                    stop_walk(client, boot)
                    active = None
                continue
            active = key
            renewed = time.monotonic()
            client.walk(DIRECTIONS[key], TTL_MS)
    finally:
        if active:
            stop_walk(client, boot)
