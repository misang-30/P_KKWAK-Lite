"""Supervised camera navigation using short, non-renewed Sesame gait commands."""
import json
import math
import time

import numpy as np

from . import operator_input
from .manual import DIRECTIONS, stop_walk, validate
from .planner import PolicyV6, RouteTracker, route_is_safe
from .safety import PoseJumpGuard, cell_at, get_camera


def steering(pose, target):
    dx, dy = target - pose[:2]
    error = math.remainder(math.atan2(dy, dx) - pose[2], math.tau)
    if abs(error) <= math.radians(15):
        return "Up"
    if abs(error) >= math.radians(165):
        return "Down"
    return "Left" if error > 0 else "Right"


def pulse(client, boot, key, inspect, end):
    # Even if the HTTP acknowledgement is lost, never repeat a movement.
    start = time.perf_counter()
    if start + 0.30 >= end:
        raise RuntimeError("방향키 주행 시간 제한")
    operator_input.checkpoint()
    try:
        client.walk(DIRECTIONS[key], 300)
        while time.perf_counter() - start < 0.22:
            operator_input.checkpoint()
            inspect()
            time.sleep(0.02)
    finally:
        stop_walk(client, boot)


def run_gait(args, client, status, approve):
    boot = status["bootId"]
    validate(status, boot, idle=True)
    pitch = (args.pitch_x, args.pitch_y)
    planner = PolicyV6.load(args.planner)
    guard = PoseJumpGuard(pitch)
    locked = None

    def observe():
        packet, grid, row = get_camera(args.state, pitch, args.max_age)
        guard.accept(packet, grid)
        pose = np.array([packet.x_m, packet.y_m, packet.yaw_rad])
        cell = cell_at(pose, pitch)
        if locked is not None and not np.array_equal(locked, grid):
            raise RuntimeError("잠긴 맵이 변경되었습니다.")
        if grid[cell] == 1 or np.max(np.abs(pose[:2] / pitch)) > 2.35:
            raise RuntimeError("장애물 칸 또는 보드 가장자리 접근")
        return packet.capture_s, pose, cell, grid, row["state"]

    _, pose, start, grid, state = observe()
    locked = grid.copy()
    route = RouteTracker(planner, locked, pose, pitch, state.get("collected_blue_cells", []))
    if route.green_align:
        print("이미 목표 칸에 있습니다.", flush=True)
        return
    if not route_is_safe(locked, route.cells, start) or locked[route.cells[-1]] != 3:
        raise RuntimeError("유효한 목표 경로가 없습니다.")
    path = " → ".join(f"({r+1},{c+1})" for r, c in route.cells)
    if not approve(f"방향키 경로 (행,열) {path} | Type MOVE: "):
        return
    end = time.perf_counter() + min(args.seconds or 180, 180)
    radius = min(0.035, 0.25 * min(pitch))
    index = 1
    steps = 0
    with args.log.open("a", encoding="utf8") as log:
        while index < len(route.cells):
            operator_input.checkpoint()
            after = time.perf_counter()
            validate(client.status(), boot, idle=True)
            allowed = route.cells[index-1:index+1]

            def inspect():
                stamp, current, cell, _, _ = observe()
                if cell not in allowed:
                    raise RuntimeError("예정 경로를 벗어났습니다.")
                return stamp, current, cell

            # Do not decide from the pre-approval or pre-stop frame.
            while True:
                operator_input.checkpoint()
                stamp, pose, cell = inspect()
                now = time.perf_counter()
                if now >= end or now - after > 0.6:
                    raise RuntimeError("주행 시간 또는 새 카메라 프레임 대기 시간 초과")
                if stamp > after and now - stamp <= args.max_age:
                    break
                time.sleep(0.01)
            if steps == 0 and cell != allowed[0]:
                raise RuntimeError("출발 위치가 변경되었습니다.")
            target = route.route[index]
            if np.linalg.norm(target - pose[:2]) <= radius:
                index += 1
                steps = 0
                continue
            if steps >= 24:
                raise RuntimeError("다음 칸에 도달하지 못했습니다. 위치와 방향을 확인하세요.")
            key = steering(pose, target)
            r, c = route.cells[index]
            print(f"Auto · 방향키 · 목표 ({r+1},{c+1}) · {DIRECTIONS[key]} · {steps+1}회", flush=True)
            print(json.dumps(dict(capture=stamp, pose=pose.tolist(), target=[int(r), int(c)],
                                  command=DIRECTIONS[key])), file=log, flush=True)
            if time.perf_counter() - stamp > args.max_age:
                raise RuntimeError("이동 전 카메라 프레임 만료")
            pulse(client, boot, key, inspect, end)
            steps += 1
    print("Auto · 방향키 · 목표 도착 및 정지 확인", flush=True)
