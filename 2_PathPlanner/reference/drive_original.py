"""CVGame to frozen Actor with guarded Wi-Fi actuation. Defaults to shadow."""
from kkwak_core.route_monitor import passage, avoid_stalled_step
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from control_clock import control_now, camera_stamp

import numpy as np
import torch

from maps_p1_mujoco.camera_observer import ObserverController, actor_digest, load_observer
from maps_p1_mujoco.latent_control import DT, load_policy
from maps_p1_mujoco.map_routes import PolicyV6, plan_route
from maps_p1_mujoco.replay_camera_observer import cvgame_packet
from led_rl.policy_unlocked import route_is_safe
from .transport import NEUTRAL, USB, USBTimeout, limit_angles, normalized
from command_contract import DEFAULT_STEP, LEGACY_STEP, PERIOD_S, negotiate_step, valid_step, step_label
from .wifi_key import read_key
from .wifi_transport import Wifi, WifiNoResponse, connect
from .recovery import RecoverableFault, RecoveryBlocked, FreshFrames, StandSettle, validate_recovery_status, validate_rearm_reason, collect_blue
from .link_preflight import probe_recovery_link
from .pose_filter import PoseFilter
from .spatial_guard import stand_clearance, limit_lookahead, geometry_valid, navigation_cell, outside, edge_cell_safe, recovery_pose_gate, safe_replan
from maps_p1_mujoco.camera_observer import PosePacket
from integration.real_robot import KkwakControllerClient, KkwakConnectionError
from integration.stand_preparation import request_stand, StandCommandUnconfirmed

ACTOR = Path("models/observer/actor.pt")
OBSERVER = Path("models/observer/base.pt")
PLANNER = Path("models/ppo_policy_v6_universal_unlocked.npz")
STATE = Path("cvgame/output/observer_state.json")
PC_REVISION = "R3.2.8-studio-camera-auto-resume"
CAMERA_READ_ATTEMPTS = 7
CAMERA_READ_RETRY_S = .003
TRACKING_GAP_S = .16
# Firmware watchdog remains 220ms. Leave a margin for the next ACK.
LAST_ACK_HOLD_S = .17
WIFI_CAMERA_STARTUP_S = 60.
WAYPOINT_STALL_S = 10.
WAYPOINT_MAX_S = 25.
WAYPOINT_PROGRESS_M = .008
MIN_SET_BUDGET_S = .025
MIN_INFERENCE_BUDGET_S = .012
MAX_INFERENCE_RESERVE_S = .035
SEND_GUARD_S = .005

def send_deadline(capture, end, max_age):
    return min(capture + max_age, end) - SEND_GUARD_S

def ack_budget(now, last_ack, end):
    return min(last_ack+LAST_ACK_HOLD_S,end)-now-SEND_GUARD_S

def tracking_hold_deadline(now, last_ack, end):
    # A hold is not permission to transmit an old target. Bound it by the
    # original last-command/watchdog margin, not by an already expired frame.
    return min(now+TRACKING_GAP_S,last_ack+LAST_ACK_HOLD_S,end)

def safe_budget(now, capture, ack, end, max_age):
    return min(capture+max_age, ack+LAST_ACK_HOLD_S, end)-now-.005

def can_defer(now, ack, end):
    return min(ack+LAST_ACK_HOLD_S,end)-now > .035



@contextmanager
def live_lock(path=Path(".observer_live.lock")):
    """OS releases the exclusive lock even on process exit; never delete the lock file."""
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0"); handle.flush()
        handle.seek(0)
        try:
            if __import__("os").name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another live Observer is running. Close it before starting a new session.") from exc
        yield



class LinkTimingFault(RecoverableFault):
    """Transient ACK or scheduling timeout, not an explicit firmware rejection."""

class WaypointStall(RecoverableFault):
    """Position progress timed out; only bounded stopped replanning is allowed."""

class StationaryCommands:
    """Detect a frozen policy only with corroborating distinct camera samples."""
    def __init__(self):
        self.start=None

    def check(self, waypoint, stamp, raw, target):
        if self.start is not None and stamp==self.last:
            return
        if (self.start is None or waypoint!=self.waypoint or not 0<stamp-self.last<=.18
                or np.max(np.abs(target-self.target))>1
                or np.linalg.norm(raw[:2]-self.pose[:2])>.003
                or PoseJumpGuard.angle(raw[2],self.pose[2])>math.radians(3)):
            self.waypoint=waypoint
            self.pose=raw.copy()
            self.target=target.copy()
            self.start=stamp
            self.count=0
        self.last=stamp
        self.count+=1
        if self.count>=25 and stamp-self.start>=2.:
            raise WaypointStall(f"Stationary commands at waypoint {waypoint} for {stamp-self.start:.2f}s; stop and verify before replanning.")

class CameraHoldExpired(RecoverableFault):
    """Bounded missing-camera hold elapsed; eligible for camera-only auto-resume."""

class ObserverEstimateUnavailable(RecoverableFault):
    """Fresh measured camera, but observer unavailable; requires manual review."""


class CameraGeometryUnavailable(RecoverableFault):
    """No current geometry: require stopped recovery, never steer on cached data."""


class ArmViewRetry(RecoverableFault):
    """Retry pre-arm observation; after ARM use verified stopped recovery."""


class CameraBoundaryViolation(ValueError):
    def __init__(self, record):
        super().__init__("Robot marker is outside the locked board.")
        self.evidence={k:record.get(k) for k in ("capture_s","homography_status","robot","tracking_quality")}


class CameraTrackingGap(ValueError):
    def __init__(self, message, capture_s, grid, quality=None):
        super().__init__(message)
        self.capture_s = capture_s
        self.grid = grid
        self.quality = quality or {}


class PoseJumpGuard:
    """Require three consistent, distinct frames for implausible camera jumps."""
    def __init__(self,pitch):
        self.pitch=np.asarray(pitch); self.accepted=None; self.pending=None; self.count=0
    @staticmethod
    def angle(a,b):
        return abs((a-b+np.pi)%(2*np.pi)-np.pi)
    def accept(self,pkt,grid):
        now=np.array([pkt.x_m,pkt.y_m,pkt.yaw_rad]);stamp=pkt.capture_s
        if self.accepted is None:
            self.accepted=(stamp,now);return
        last_stamp,last=self.accepted
        if stamp==last_stamp:return
        if stamp<last_stamp:raise ValueError("Capture timestamp regressed.")
        if np.linalg.norm((now[:2]-last[:2])/self.pitch)<=.45 and self.angle(now[2],last[2])<=np.deg2rad(60):
            self.accepted=(stamp,now);self.pending=None;self.count=0;return
        if self.pending is not None and stamp==self.pending[0]:
            raise CameraTrackingGap("Repeated suspect pose; awaiting distinct frames.",stamp,grid)
        if self.pending is not None and np.linalg.norm((now[:2]-self.pending[1][:2])/self.pitch)<=.20 and self.angle(now[2],self.pending[1][2])<=np.deg2rad(25):
            self.count+=1
        else:self.count=1
        self.pending=(stamp,now)
        if self.count<3:raise CameraTrackingGap("Pose jump; waiting for three consistent fresh frames.",stamp,grid)
        self.accepted=(stamp,now);self.pending=None;self.count=0


def read_camera_state(path):
    if hasattr(path, "read_record"):
        return path.read_record()
    from .camera_channel import read_text_shared, shared_camera_record, ordered_camera_record
    shared=shared_camera_record(path)
    if shared is not None:
        try:return ordered_camera_record(path,shared)
        except FileNotFoundError:pass
    for attempt in range(CAMERA_READ_ATTEMPTS):
        try:
            contents = read_text_shared(path)
            return ordered_camera_record(path,json.loads(contents))
        except (PermissionError, FileNotFoundError, json.JSONDecodeError):
            if attempt == CAMERA_READ_ATTEMPTS-1:
                raise
            # CVGame publishes by replacement. Give the filesystem a short retry window.
            time.sleep(CAMERA_READ_RETRY_S)


def get_camera(path, pitch, max_age):
    record = read_camera_state(path)
    if not isinstance(record, dict) or record.get("schema") != "kkwak-live-camera-v1":
        raise ValueError("Start the timestamped Observer camera.")
    capture = camera_stamp(record,time)
    now = control_now(time)
    if not np.isfinite(capture) or capture>now:
        raise ValueError("Camera capture timestamp is invalid or in the future.")
    if now-capture>max_age:
        raise RecoverableFault("Camera frame is stale.")
    if record.get("capture_status") != "ok":
        raise RecoverableFault("Camera capture is inactive.")
    if not record.get("map_locked"):
        raise ValueError("The camera map is unlocked.")
    if record.get("grid_shape") != [5,5]:
        raise CameraGeometryUnavailable("Camera board geometry is invalid.")
    grid = np.asarray(record["matrix"])
    if grid.shape != (5,5) or not np.isin(grid, [1,2,3,4]).all() or np.sum(grid==3) != 1:
        raise ValueError("Map needs 25 recognized cells and one green cell.")
    geometry = record.get("homography_status")
    if not geometry_valid(record) and geometry != "cached":
        raise CameraGeometryUnavailable("Camera board geometry is invalid.")
    robot = record.get("robot")
    if robot is None or (isinstance(robot, dict) and robot.get("detected") is False):
        raise CameraTrackingGap("ArUco ID 10 was not detected.",capture,grid,record.get("tracking_quality"))
    if not isinstance(robot,dict) or not robot.get("detected"):
        raise ValueError("Invalid robot marker data.")
    if geometry == "cached":
        raise CameraTrackingGap("Camera is using the previous board geometry.",capture,grid)
    try:
        packet = cvgame_packet(record, capture, *pitch, allow_edge=True)
        if packet is not None:
            position=(packet.x_m,packet.y_m)
            edge_cell_safe(grid,position,pitch)
            if not robot.get('inside_board') and not outside(position,pitch):
                raise ValueError('Inconsistent board coordinates')
    except (ValueError,TypeError,KeyError,OverflowError) as exc:
        raise CameraBoundaryViolation(record) from exc
    if packet is None or not np.isfinite([packet.x_m,packet.y_m,packet.yaw_rad]).all():
        raise ValueError("Invalid robot marker coordinates.")
    return packet, grid, {"capture_s": capture, "state": {
        **{k: record[k] for k in ("grid_shape","map_locked","homography_status","capture_status","robot")},
        "frame_index":record.get("frame_index"),"board_cache":record.get("board_cache",{}),"collected_blue_cells":record.get("collected_blue_cells",[]),"tracking_quality":record.get("tracking_quality",{}),"producer_timing":record.get("producer_timing",{})}}


def cell_at(pose, pitch):
    col = math.floor(pose[0]/pitch[0]+2.5)
    row = math.floor(2.5-pose[1]/pitch[1])
    if not (0 <= row < 5 and 0 <= col < 5):
        raise ValueError("Robot outside board.")
    return row, col


def preview_start(args):
    """Read-only placement hint. This snapshot never authorizes movement."""
    pitch=(args.pitch_x,args.pitch_y)
    try:
        packet,grid,_=get_camera(args.state,pitch,args.max_age)
        xy=np.array([packet.x_m,packet.y_m])
        row,col=edge_cell_safe(grid,xy,pitch)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print("Position preview unavailable. Camera will be checked again before motion.",exc,flush=True)
        return
    center=np.array([col-2,2-row])*pitch
    print(f"Start cell ({row},{col}), center offset {1000*np.linalg.norm(xy-center):.0f} mm.",flush=True)


def verify_arm_view(args, pitch, earliest_capture, tracker, session_end, auto_reference=None, *, return_deadline=False, observation=None):
    if session_end is not None and control_now(time) >= session_end:
        raise ValueError("Run time expired while preparing motion.")
    try:
        packet, grid, _ = observation if observation is not None else get_camera(args.state, pitch, args.max_age)
    except (RecoverableFault,CameraTrackingGap,OSError,json.JSONDecodeError) as exc:
        raise ArmViewRetry(f"Camera interlock during arming: {exc}") from exc
    except (ValueError,TypeError,KeyError) as exc:
        raise RecoveryBlocked(f"Invalid camera geometry/pose during arming: {exc}") from exc
    if not np.array_equal(grid,tracker.grid):
        raise RecoveryBlocked("Locked map changed during arming.")
    if packet.capture_s<earliest_capture:
        raise RecoveryBlocked("Camera frame regressed during arming.")
    position=(packet.x_m,packet.y_m)
    edge_cell_safe(grid,position,pitch)
    if navigation_cell(position,pitch)!=tracker.cells[0]:
        raise ArmViewRetry("Robot changed planned start cell during arming; remeasure.")
    if auto_reference is not None:
        raw=np.array([packet.x_m,packet.y_m,packet.yaw_rad])
        if navigation_cell(raw,pitch)!=navigation_cell(auto_reference,pitch) or np.linalg.norm(raw[:2]-auto_reference[:2])>.035 or PoseJumpGuard.angle(raw[2],auto_reference[2])>math.radians(25):
            raise ArmViewRetry("Pose changed before ARM; acquire new stable reference.")
    return send_deadline(packet.capture_s,session_end,args.max_age) if return_deadline else True


def verify_stand_window(args,pitch,tracker,session_end,reference,first,pose):
    """After the HTTP checks, require a continuous stable set of fresh measurements."""
    until=min(session_end,control_now(time)+.45)
    last=first
    count=0
    start=None
    while control_now(time)<until:
        try:
            pkt,grid,row=get_camera(args.state,pitch,args.max_age)
        except (RecoverableFault,CameraTrackingGap,OSError,json.JSONDecodeError) as exc:
            raise ArmViewRetry(f"Stand camera unavailable: {exc}") from exc
        except (ValueError,TypeError,KeyError) as exc:
            raise RecoveryBlocked(f"Invalid camera before Stand: {exc}") from exc
        verify_arm_view(args,pitch,last,tracker,session_end,reference,observation=(pkt,grid,row))
        if pkt.capture_s<last:raise RecoveryBlocked("Camera clock regressed before Stand.")
        if pkt.capture_s==last:
            time.sleep(.006)
            continue
        xy=np.array([pkt.x_m,pkt.y_m,pkt.yaw_rad])
        clearance=stand_clearance(grid,xy,pitch)
        if clearance<.018:
            raise ArmViewRetry(f"Stand clearance {clearance*1000:.1f} mm. Waiting stopped away from board edge.")
        if navigation_cell(xy,pitch)!=tracker.cells[0] or np.linalg.norm(xy[:2]-pose[:2])>.009 or PoseJumpGuard.angle(xy[2],pose[2])>math.radians(10):
            raise ArmViewRetry("Pose drifting before Stand. Waiting for stable measurements.")
        if reference is not None and not recovery_pose_gate(xy,reference,pitch):
            raise RecoveryBlocked("Unexpected movement before Stand.")
        if start is None or pkt.capture_s-last>.10:
            start=pkt.capture_s
            count=0
        last=pkt.capture_s
        count+=1
        if count>=3 and last-start>=.08 and control_now(time)-last<=.10:
            return True
        time.sleep(.012)
    raise ArmViewRetry("Stand requires fresh stable marker frames.")


def verified_blue_cells(grid, cells):
    """Count only distinct blue coordinates on this locked board."""
    if not isinstance(cells, (list, tuple, set)):
        return set()
    return {tuple(c) for c in cells if isinstance(c, (list, tuple)) and len(c)==2
            and all(type(x) is int and 0<=x<5 for x in c) and grid[tuple(c)]==4}


class RouteTracker:
    def __init__(self, planner, grid, pose, pitch, collected=(), failed_step=None):
        start = edge_cell_safe(grid,pose,pitch)
        heading = round((np.pi/2-pose[2])/(np.pi/2)) % 4
        plan_grid=grid.copy()
        # A measured start may already be red. Allow planning from that cell;
        # keep the real map and red geometry unchanged for the learned Actor.
        if plan_grid[start]==1:
            plan_grid[start]=2
        for cell in verified_blue_cells(grid, collected):
            plan_grid[cell]=2
        plan = plan_route(planner, plan_grid, start, direction=heading, max_steps=40, deterministic=True)
        path=[tuple(x) for x in plan.path]
        remaining={tuple(x) for x in np.argwhere(plan_grid==4)}
        self.fallback_plan=not (plan.success and route_is_safe(plan_grid,path,start)
                                and plan_grid[path[-1]]==3)
        if self.fallback_plan:path=safe_replan(plan_grid,start)
        alternative=avoid_stalled_step(plan_grid,path,failed_step,pose[2])
        self.detour=alternative!=path and route_is_safe(plan_grid,alternative,start)
        if self.detour:path=alternative
        self.early_goal = bool(plan_grid[path[-1]]==3 and not remaining.issubset(path))
        self.grid, self.pitch, self.cells = grid.copy(), pitch, path
        self.route = self.centers(self.cells)
        self.red = self.centers(np.argwhere(grid==1))
        self.edge_return = outside(pose,pitch)
        self.stationary=StationaryCommands()
        if self.edge_return:
            self.cells.insert(0,start)
            self.route = np.vstack((np.asarray(pose)[:2],self.route))
        self.green_align=len(self.route)==1 and grid[start]==3
        if self.green_align:
            # Preserve the true approach tangent for the Actor. A one-cell
            # replan still needs a valid previous point and a centre target.
            self.cells=[start,start]
            self.route=np.vstack((pose[:2],self.route))
        self.index = 1
        self.last_progress = None
        self.waypoint_started = None
        self.best_distance = float("inf")
        self.warned = False

    def centers(self, cells):
        arr = np.asarray(cells).reshape(-1,2)
        return np.column_stack(((arr[:,1]-2)*self.pitch[0], (2-arr[:,0])*self.pitch[1]))

    def color_center_required(self, index=None):
        """A planned change of cell color, not an off-route color interlock."""
        i = self.index if index is None else index
        return (0 < i < len(self.cells) and
                self.grid[self.cells[i-1]] != self.grid[self.cells[i]])

    def corner_center_required(self, index=None):
        """Require a centre visit at a planned 90-degree path corner.

        Use planned cell-to-cell vectors, not measured yaw or the synthetic
        edge-return approach. A repeated cell, straight line or U-turn is
        not a right-angle corner.
        """
        i = self.index if index is None else index
        if not 0 < i < len(self.cells)-1:
            return False
        a, b, c = self.cells[i-1:i+2]
        # Convert to physical vectors so rectangular cell pitch is respected.
        incoming = ((b[1]-a[1])*self.pitch[0], (a[0]-b[0])*self.pitch[1])
        outgoing = ((c[1]-b[1])*self.pitch[0], (b[0]-c[0])*self.pitch[1])
        norm = math.hypot(*incoming)*math.hypot(*outgoing)
        if norm <= 1e-12:
            return False
        dot = incoming[0]*outgoing[0]+incoming[1]*outgoing[1]
        return abs(dot/norm) <= 1e-9

    def center_required(self, index=None):
        return self.color_center_required(index) or self.corner_center_required(index)

    def actor_route(self):
        """Do not expose lookahead targets beyond the next required centre."""
        for i in range(self.index, min(len(self.route), self.index + 4)):
            if self.center_required(i):
                return self.route[:i+1]
        return self.route

    def advance(self, estimate, measured, grid, now, *, monitor=True, relaxed_turn=False):
        if not np.array_equal(grid, self.grid):
            raise ValueError("Locked map changed during this session.")
        for pos in (estimate, measured):
            edge_cell_safe(grid,pos,self.pitch)
        if self.index == len(self.route):
            return False
        target = self.route[self.index]
        distance = float(np.linalg.norm(measured[:2]-target))
        estimate_distance = float(np.linalg.norm(estimate[:2]-target))
        # Reuse the final-goal centre tolerance for color transitions and
        # right-angle corners; ordinary straight waypoints still pass through.
        center_required = getattr(self,"edge_return",False) or self.center_required()
        reached = (distance<.035 and estimate_distance<.065) if center_required else passage(self.route,self.index,estimate,measured,self.pitch,())
        if not outside(measured,self.pitch) and not outside(estimate,self.pitch) and reached:
            self.index += 1
            self.edge_return=False
            self.last_progress = self.waypoint_started = None
            self.best_distance = float("inf")
            self.warned = False
            return self.index < len(self.route)
        if not monitor:
            return True  # Shadow and pre-arm do not expect physical movement.
        if self.waypoint_started is None:
            self.waypoint_started = self.last_progress = now
        if distance <= self.best_distance-WAYPOINT_PROGRESS_M:
            self.best_distance = distance
            self.last_progress = now
            self.warned = False
        stalled = now-self.last_progress
        if stalled >= 6. and not self.warned:
            print(f"Waypoint {self.cells[self.index]}: no measured progress for {stalled:.1f}s; distance={distance:.3f}m",flush=True)
            self.warned = True
        if stalled >= WAYPOINT_STALL_S or now-self.waypoint_started >= WAYPOINT_MAX_S:
            raise WaypointStall(f"Waypoint stalled: target={self.cells[self.index]}, measured_distance={distance:.3f}m, estimate_distance={estimate_distance:.3f}m, no_progress={stalled:.1f}s. Check traction, pose and cell pitch.")
        return True


def try_relocate(args, device, boot=None):
    """Only while disarmed. Verify ID and signed DIAG before persisting a new peer."""
    if args.host in ("127.0.0.1", "localhost"):
        return False
    import socket
    from firmware_service import load_link, save_link
    from .wifi_key import local_ip
    candidates = [load_link()["host"],"192.168.4.1"]
    try:
        candidates.extend(addr[4][0] for addr in socket.getaddrinfo(
            f"sesame-{args.robot_id}.local",80,socket.AF_INET,socket.SOCK_STREAM))
    except OSError:
        pass
    for host in dict.fromkeys(candidates):
        if host==args.host:
            continue
        try:
            host=local_ip(host)
            client=KkwakControllerClient(controller_url="http://"+host,robot_host=host,
                        direct=True,expected_id=str(args.robot_id),timeout_seconds=.65)
            with connect(host) as sock:
                diag,status=probe_recovery_link(Wifi(sock,device.key),client,args.robot_id,attempts=1)
            if str(status.get("id","")).upper()!=str(args.robot_id).upper():
                continue
            if boot is not None and diag["bootId"]!=boot:
                continue
            if status.get("observerActive") is not False or status.get("motionRunning") is not False:
                continue
            device.reconnect(host)
            args.host=host
            save_link(host,args.robot_id)
            print("Verified robot IP:",host,flush=True)
            return True
        except (OSError,ValueError,KkwakConnectionError):
            continue
    return False


def load_control_models(args):
    observer = load_observer(args.observer, args.actor)
    actor = load_policy(args.actor)
    print(f"Actor {args.actor.parent.name} | steps={getattr(actor,'steps','legacy')} | SHA256={actor_digest(args.actor)} | Observer={actor_digest(args.observer)}",flush=True)
    planner = PolicyV6.load(args.planner)
    return observer, actor, planner


def drive(args, device=None, *, models=None):
    observer, actor, planner = models if models is not None else load_control_models(args)
    control = ObserverController(observer, actor, max_age_s=args.max_age)
    previous = NEUTRAL.copy()
    active_step = negotiate_step(args.step_degrees, LEGACY_STEP) if device else args.step_degrees
    pitch = (args.pitch_x, args.pitch_y)
    jump_guard=PoseJumpGuard(pitch)
    seen_capture = last_log_capture = None
    fresh = 0
    wifi_direct = isinstance(device, Wifi)
    usb_direct = isinstance(device, USB)
    started = control_now(time)
    motion_budget = args.seconds or math.inf
    command_period = getattr(args, "period_ms", 40) / 1000
    session_end = started+(WIFI_CAMERA_STARTUP_S if wifi_direct and args.seconds else motion_budget)
    deadline = started
    tracker = None
    armed = False
    startup_camera_error = None
    marker_gap_deadline = missing_since_capture = None
    last_ack = None
    next_link_check = started
    last_wait_message = None
    stand_requested = False
    initial_status = None
    goal_confirmed = False
    recovery_count = 0
    recovery_capture = None
    auto_recover = bool(wifi_direct and getattr(args,"auto_recover",False))
    baseline = None
    locked_grid = None
    collected = set()
    recoveries = 0
    resuming = False
    session_had_arm = False
    rearm_authorized = False
    stand_in_flight = False
    stand_settle = None
    stand_refreshed = False
    stand_completed = False
    remaining_motion = None
    shadow_gap = False
    shadow_last_cell = None
    shadow_ticks = 0
    last_estimate_tick = None
    pose_filter=PoseFilter()
    last_measured=None
    gap_started=None
    gap_total=0.
    gap_events=0
    live_ticks=0
    auto_resumes=0
    manual_recovery=False
    auto_reference=None
    wall_end=started+WIFI_CAMERA_STARTUP_S+motion_budget+min(180.,getattr(args,"recovery_timeout",45.)*4)
    regular_due=None
    last_tick_perf=None
    # perf_counter only for local cadence/telemetry, never for cross-process camera timestamps.
    precise_clock=getattr(time,"perf_counter",time.monotonic)
    failed_step=None
    last_stall_cell=None
    inference_reserve=MIN_INFERENCE_BUDGET_S

    def hold_on_disconnect():
        return device is not None and not wifi_direct and not usb_direct

    def set_ack_budget(now):
        if hold_on_disconnect():
            return min(.115, session_end-now-SEND_GUARD_S)
        return ack_budget(now,last_ack,session_end)

    def defer_tick(record, reason, pkt, *, reserve):
        nonlocal deadline, regular_due
        t=control_now(time)
        if not ((auto_recover or usb_direct) and armed and last_ack is not None and
                (hold_on_disconnect() or can_defer(t,last_ack,session_end))):
            return False
        record({"kind":"deadline_defer","control_s":t,"reason":reason,"capture_s":pkt.capture_s,
                "camera_age_s":t-pkt.capture_s,"ack_age_s":t-last_ack,"reserve_s":reserve})
        # No SET or timestamp refresh. Wait for another valid measurement.
        regular_due=None
        deadline=min(t+.004,session_end) if hold_on_disconnect() else min(t+.004,last_ack+LAST_ACK_HOLD_S-.020,session_end)
        return True
    same_stall_count=0
    def http_client():
        return KkwakControllerClient(controller_url="http://"+args.host,robot_host=args.host,
                    direct=True,expected_id=str(args.robot_id),timeout_seconds=.65)

    def recover_session(reason, record):
        nonlocal baseline, recoveries, previous, control, jump_guard, seen_capture, fresh, tracker
        nonlocal manual_recovery, failed_step
        nonlocal armed, last_ack, marker_gap_deadline, missing_since_capture, recovery_count, recovery_capture, pose_filter, last_measured, auto_resumes, auto_reference
        nonlocal stand_requested, next_link_check, deadline, session_end, resuming, remaining_motion, stand_in_flight, rearm_authorized, last_stall_cell, same_stall_count, stand_settle, stand_refreshed, stand_completed
        if not auto_recover or baseline is None or locked_grid is None:
            raise RecoveryBlocked(f"Missing verified session or map: {reason}")
        recoveries+=1
        record(dict(kind="state",state="FAULT_DETECTED",reason=str(reason),control_s=control_now(time)))
        record(dict(kind="state",state="SAFE_HOLD",control_s=control_now(time)))
        rearm_authorized=False
        auto_reference=None
        now=control_now(time)
        remaining_motion=(motion_budget if not session_had_arm else max(0.,session_end-now)) if not resuming else remaining_motion
        if remaining_motion is None or remaining_motion<=0:
            raise RecoveryBlocked("Motion time budget exhausted.")
        record({"kind":"recovery_begin","control_s":now,"reason":str(reason),"attempt":recoveries})
        print(f"RECOVERY {recoveries}: {reason}. No new motor targets until verified.",flush=True)
        confirmed=False
        pause_capable=(initial_status or {}).get("observerHoldMs")==1000 and (initial_status or {}).get("fw") in ("2026.12.11.1", "2026.12.12.2")
        transient=(isinstance(reason,(CameraHoldExpired,CameraGeometryUnavailable,ArmViewRetry,LinkTimingFault))
                   or (isinstance(reason,WifiNoResponse) and any(x in str(reason) for x in ("on SET","on ARM","safe SET time"))))
        try:
            if pause_capable and transient:
                try:
                    confirmed=device.pause_recovery() is not None
                    record({"kind":"recovery_pause_result","control_s":control_now(time),"confirmed":confirmed,"attempt":recoveries})
                except WifiNoResponse as exc:
                    # The watchdog may already have revoked the token. Do not
                    # send new targets or renew a hold; require the signed DIAG below.
                    record({"kind":"recovery_pause_unconfirmed","reason":str(exc),"control_s":control_now(time)})
                except OSError:
                    confirmed=device.halt() is not None
            else:
                confirmed=device.halt() is not None
            record({"kind":"halt_result","control_s":control_now(time),"confirmed":confirmed,"attempt":recoveries})
        except OSError as exc:
            record({"kind":"halt_unconfirmed","reason":str(exc),"control_s":control_now(time)})
        armed=False
        if not hold_on_disconnect():
            time.sleep(.24)  # allow legacy watchdog to expire before diagnosis
        # A PAUSE reply can be lost even though the old token was stopped.
        # Retain that UDP socket/token until positive stop proof exists.
        # Only after the firmware hold window expires, attempt a bounded old-token
        # HALT if needed. Never rearm based on an unconfirmed HTTP status alone.
        old_stop_deadline=now+1.25
        end=wall_end
        probe_delay=.25
        probe_failures=0
        record(dict(kind="state",state="LINK_RECOVERY",control_s=control_now(time)))
        after=control_now(time); frames=FreshFrames(after); guard=PoseJumpGuard(pitch)
        next_probe=0.; verified=False; last_message=None
        stable_pose=None; stable_since=None
        camera_fault=bool(getattr(args,"auto_resume_camera",False) and isinstance(reason,(CameraHoldExpired,CameraGeometryUnavailable,ArmViewRetry)))
        camera_auto=camera_fault and confirmed
        link_auto=bool(getattr(args,"auto_resume_link",False) and (isinstance(reason,LinkTimingFault) or (isinstance(reason,WifiNoResponse) and any(x in str(reason) for x in ("on SET","on ARM","safe SET time")))))
        stall_auto=bool(getattr(args,"auto_resume_link",False) and isinstance(reason,(WaypointStall,ObserverEstimateUnavailable)))
        failed_step=None
        if isinstance(reason,WaypointStall) and tracker is not None and tracker.index<len(tracker.cells):
            failed_step=tracker.cells[tracker.index]
            record(dict(kind="stalled_action",step=list(failed_step),previous_deg=previous.tolist(),reason=str(reason)))
        if stall_auto and last_measured is not None:
            stall_cell=navigation_cell(last_measured,pitch)
            same_stall_count=same_stall_count+1 if stall_cell==last_stall_cell else 1
            last_stall_cell=stall_cell
            if same_stall_count>2:
                record(dict(kind="repeated_stall",count=same_stall_count,cell=list(stall_cell),
                            previous_deg=previous.tolist(),pose=last_measured.tolist()))
                stall_auto=False  # require an explicit restart after repeated failure
        auto_candidate=(camera_auto or link_auto or stall_auto) and last_measured is not None
        while control_now(time)<end:
            t=control_now(time)
            if not verified and t>=next_probe:
                try:
                    if not confirmed and t>=old_stop_deadline and device.arm_attempt:
                        try:
                            confirmed=device.confirm_recovery_stop() is not None
                            record({"kind":"old_token_stop_confirmation","control_s":control_now(time),"confirmed":confirmed})
                        except OSError as exc:
                            record({"kind":"old_token_stop_unconfirmed","control_s":control_now(time),"reason":str(exc)})
                    # Do not lose the original challenge/peer port before proving
                    # the stop. A DIAG never changes the session identity. If that
                    # socket is broken, a fresh read-only probe can prove watchdog.
                    try:
                        diag,status=probe_recovery_link(device,http_client(),args.robot_id,attempts=1)
                    except WifiNoResponse:
                        probe=Wifi(connect(args.host),device.key)
                        try:diag,status=probe_recovery_link(probe,http_client(),args.robot_id,attempts=1)
                        finally:probe.close()
                    proof=validate_recovery_status(baseline,status,diag,confirmed)
                    record({"kind":"recovery_probe","control_s":control_now(time),"verified":proof,"reason":status.get("observerLastHalt"),"holding":status.get("observerHolding"),"halt_ack":confirmed,"watchdog":diag.get("observerWatchdogTrips")})
                    if proof:
                        camera_auto=camera_fault and (confirmed or diag["observerWatchdogTrips"]>baseline.get("observerWatchdogTrips",diag["observerWatchdogTrips"]))
                        auto_candidate=(camera_auto or link_auto or stall_auto) and last_measured is not None
                        device.reconnect(args.host)
                        baseline=diag;verified=True
                        record(dict(kind="state",state="CAMERA_RECOVERY",control_s=control_now(time)))
                        frames=FreshFrames(control_now(time));guard=PoseJumpGuard(pitch)
                        record({"kind":"recovery_link_verified","control_s":control_now(time),"bootId":diag['bootId'],"halt_ack":confirmed})
                except RecoveryBlocked:
                    raise
                except (OSError,KkwakConnectionError) as exc:
                    if "Unexpected robot ID" in str(exc): raise RecoveryBlocked(str(exc)) from exc
                    record({"kind":"recovery_probe_error","control_s":control_now(time),"reason":str(exc)})
                    probe_failures+=1
                    if probe_failures%3==0 and try_relocate(args,device,baseline["bootId"]):
                        record(dict(kind="ip_changed",control_s=control_now(time),host=args.host))
                    if str(exc)!=last_message: print("Waiting for link:",exc,flush=True);last_message=str(exc)
                next_probe=control_now(time)+probe_delay
                probe_delay=min(4.,probe_delay*1.6)
            if verified:
                try:
                    pkt,grid,_=get_camera(args.state,pitch,args.max_age)
                    if not np.array_equal(grid,locked_grid): raise RecoveryBlocked("Locked map changed; operator review required.")
                    raw=np.array([pkt.x_m,pkt.y_m,pkt.yaw_rad]);cell=edge_cell_safe(grid,raw,pitch)
                    guard.accept(pkt,grid)
                    if stable_pose is None or np.linalg.norm(raw[:2]-stable_pose[:2])>.012 or guard.angle(raw[2],stable_pose[2])>math.radians(12):
                        stable_pose=raw.copy(); stable_since=pkt.capture_s; frames.reset()
                    if pkt.capture_s>frames.after and frames.accept(pkt.capture_s):
                        # Preserve only blue cells verified before interruption, not unobserved motion.
                        if not rearm_authorized:
                            near=recovery_pose_gate(raw,last_measured,pitch)
                            auto_ok=auto_candidate and near
                            stable_for=float(pkt.capture_s-stable_since)
                            record({"kind":"recovery_decision","control_s":control_now(time),"attempt":recoveries,
                                    "candidate":bool(auto_candidate),"pose_gate":bool(near),"stable_s":stable_for,
                                    "current_pose":raw.tolist(),"previous_pose":None if last_measured is None else last_measured.tolist(),
                                    "cell":list(cell),"halt_ack":confirmed,"auto_ok":bool(auto_ok)})
                            if stable_for<.20:
                                time.sleep(.03); continue
                            manual_recovery=not auto_ok
                            if auto_ok:
                                auto_reference=raw.copy()
                                category="camera" if camera_auto else "link" if link_auto else "waypoint"
                                print(f"AUTO RESUME: verified {category} stop, same boot, stable measured pose.",flush=True)
                                record({"kind":"auto_resume_authorized","control_s":control_now(time),"attempt":recoveries,"category":category,"halt_ack":confirmed})
                            else:
                                print("Recovery verified; motors are stopped. Check the robot and test area.",flush=True)
                                if input("Type RESUME to allow motion again (anything else cancels): ").strip()!="RESUME":
                                    record({"kind":"recovery_approval_denied","control_s":control_now(time),"reason":"manual approval required","candidate":bool(auto_candidate),"pose_gate":bool(near)})
                                    raise RecoveryBlocked("Operator canceled recovery.")
                            if control_now(time)>=end:
                                raise RecoveryBlocked("Recovery approval expired; remains stopped.")
                            rearm_authorized=True
                            frames=FreshFrames(control_now(time));guard=PoseJumpGuard(pitch)
                            continue
                        if auto_reference is not None:
                            if not recovery_pose_gate(raw,auto_reference,pitch):
                                raise RecoveryBlocked("Unexpected large movement while stopped; inspect robot.")
                            if pkt.capture_s-stable_since<.20:
                                time.sleep(.03); continue
                            auto_reference=raw.copy()
                        record(dict(kind="state",state="SAFETY_VERIFICATION",control_s=control_now(time)))
                        # Recheck status immediately before returning to pre-arm.
                        try:
                            diag,status=probe_recovery_link(device,http_client(),args.robot_id,attempts=1)
                        except (WifiNoResponse,KkwakConnectionError) as exc:
                            if "Unexpected robot ID" in str(exc): raise RecoveryBlocked(str(exc)) from exc
                            print("Waiting stopped for read-only recheck:",exc,flush=True)
                            frames.reset();time.sleep(.10);continue
                        if not validate_recovery_status(baseline,status,diag,True):
                            raise RecoveryBlocked("Robot no longer confirmed stopped.")
                        baseline=diag;tracker=None;previous=NEUTRAL.copy()
                        control=ObserverController(observer,actor,max_age_s=args.max_age)
                        jump_guard=PoseJumpGuard(pitch);pose_filter=PoseFilter();seen_capture=None;fresh=0
                        last_ack=None;marker_gap_deadline=missing_since_capture=None
                        recovery_count=0;recovery_capture=None;stand_requested=False;stand_in_flight=False;stand_settle=None;stand_refreshed=False;stand_completed=False
                        next_link_check=deadline=control_now(time);session_end=end;resuming=True
                        record(dict(kind="state",state="STAND_RESET",control_s=deadline))
                        record({"kind":"recovery_ready","control_s":deadline,"attempt":recoveries,"collected":[list(x) for x in sorted(collected)]})
                        print("Link and camera verified. Replanning from measured position.",flush=True)
                        return
                except RecoveryBlocked:
                    raise
                except (RecoverableFault,CameraTrackingGap,OSError,KeyError,TypeError,json.JSONDecodeError):
                    frames.reset();stable_pose=None;stable_since=None
                except ValueError as exc:
                    # Unlocked/invalid board is not permission to keep moving. Wait stopped.
                    if "outside" in str(exc) or "regressed" in str(exc): raise RecoveryBlocked(str(exc)) from exc
                    frames.reset();stable_pose=None;stable_since=None
            time.sleep(.03)
        if verified:
            raise RecoveryBlocked("Recovery timeout; robot stopped. Inspect robot before new MOVE.")
        raise RecoveryBlocked("Recovery timeout; stop unconfirmed. Use the physical servo power switch.")
    # Dedicated workers share no queue of future commands. A stage may only
    # consume its predecessor's completed result for the current observation.
    obs_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="kkwak-observer")
    act_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="kkwak-actor")
    def infer_pose(*values):
        return obs_worker.submit(control.estimate,*values).result()
    def act(*values):
        return act_worker.submit(control.policy,*values).result()
    try:
        with args.log.open("x", encoding="utf-8", buffering=1) as log:
            def record(row):
                print(json.dumps(row, allow_nan=False), file=log)
            record({"kind":"session","schema":"kkwak-observer-session-v1",
                    "mode":"live" if device else "shadow","pc_revision":PC_REVISION,"udp_io":"async-worker" if getattr(device,"async_io",False) is True else "legacy","control_clock":"perf_counter","pitch_x_m":pitch[0],"pitch_y_m":pitch[1],
                    "actor_sha256":actor_digest(args.actor), "observer_sha256":actor_digest(args.observer),"auto_resume_camera":getattr(args,"auto_resume_camera",False),"duration_s":args.seconds,"period_ms":command_period*1000,"step_degrees":args.step_degrees,"relaxed_turns":getattr(args,"relaxed_turns",False)})
            while control_now(time)<min(session_end,wall_end):
                try:
                    if regular_due is None:
                        time.sleep(max(0.,deadline-control_now(time)))
                    else:
                        time.sleep(max(0.,regular_due-precise_clock()))
                    scheduled=regular_due
                    regular_due=None
                    cycle_perf=precise_clock()
                    # Read a consistent camera snapshot before timestamping its consumption.
                    camera_read_started=precise_clock()
                    try:
                        pkt, grid, row_camera = get_camera(args.state,pitch,args.max_age)
                        jump_guard.accept(pkt,grid)
                        # A frame can expire between reading JSON and accepting its pose.
                        # Route the race through the same no-SET camera hold path.
                        if control_now(time)-pkt.capture_s > args.max_age:
                            raise CameraHoldExpired("Camera interlock: frame expired while validating pose.")
                    except (OSError, KeyError, TypeError, ValueError) as exc:
                        now=control_now(time)
                        if isinstance(exc,CameraBoundaryViolation):
                            record({"kind":"safety_interlock","control_s":now,"reason":str(exc),"evidence":exc.evidence})
                        if gap_started is None:
                            gap_started=now;gap_events+=1
                        # Keep real measurement age and the trained observer's fresh=0 input.
                        # Predicted values never authorize SET, waypoint/blue/goal or ARM.
                        coast=pose_filter.coast(now) if isinstance(exc,(CameraTrackingGap,RecoverableFault,PermissionError,FileNotFoundError,json.JSONDecodeError)) and not isinstance(exc,CameraGeometryUnavailable) else None
                        if coast is not None and coast['age_s']<=args.max_age and (last_estimate_tick is None or now-last_estimate_tick>=DT-.002):
                            last_estimate_tick=now
                            estimate=infer_pose(now,normalized(previous),None)
                            if estimate is not None:coast['observer_pose']=estimate[0].tolist()
                            # Optical flow can supplement the *predicted* estimate if recent,
                            # consistent with the bounded model. It is never a decoded pose.
                            flow=getattr(exc,"quality",{}).get("optical_flow")
                            if isinstance(flow,dict) and isinstance(flow.get("relative_board_pose"),dict):
                                v=flow["relative_board_pose"]
                                try:
                                    relative=np.array([(float(v['x_cells'])-2.5)*pitch[0],(2.5-float(v['y_cells']))*pitch[1],math.radians(90-float(v['heading_deg_clockwise_from_up']))])
                                    pred=np.asarray(coast['predicted_pose']);delta=relative-pred;delta[2]=(delta[2]+np.pi)%(2*np.pi)-np.pi
                                    if np.isfinite(relative).all() and 0<=float(flow['age_s'])<=.18 and np.linalg.norm(delta[:2])<.035 and abs(delta[2])<math.radians(25):
                                        fused=pred+.35*delta;fused[2]=(fused[2]+np.pi)%(2*np.pi)-np.pi
                                        coast['flow_fused_prediction']=fused.tolist()
                                except (KeyError,TypeError,ValueError):pass
                            record(dict(kind='camera_coast',control_s=now,reason=str(exc),tracking_quality=getattr(exc,"quality",{}),**coast))
                        if armed:
                            now = control_now(time)
                            if isinstance(exc, CameraGeometryUnavailable):
                                raise exc  # Stop before attempting full recovery.
                            recoverable = (isinstance(exc, CameraTrackingGap) and np.array_equal(exc.grid,tracker.grid)) or isinstance(exc,(RecoverableFault,PermissionError,FileNotFoundError,json.JSONDecodeError))
                            if not recoverable:
                                raise ValueError(f"Camera interlock: {exc}") from exc
                            if marker_gap_deadline is None:
                                marker_gap_deadline = min(now+TRACKING_GAP_S,session_end) if hold_on_disconnect() else tracking_hold_deadline(now,last_ack,session_end)
                                missing_since_capture = seen_capture
                                print(f"Camera: {exc} Holding last acknowledged target; no new SET.",flush=True)
                                record({"kind":"tracking_gap","control_s":now,"capture_s":seen_capture,"reason":str(exc)})
                            if isinstance(exc,CameraTrackingGap):
                                if exc.capture_s < missing_since_capture:
                                    raise ValueError("Camera interlock: capture timestamp regressed.") from exc
                                missing_since_capture = exc.capture_s
                            recovery_count = 0
                            recovery_capture = None
                            if now < marker_gap_deadline:
                                deadline = min(now+.012,marker_gap_deadline)
                                continue
                            raise CameraHoldExpired("Camera interlock: tracking did not recover within the safe hold window.") from exc
                        if auto_recover and stand_in_flight and stand_completed and not isinstance(exc,(CameraTrackingGap,RecoverableFault,PermissionError,FileNotFoundError,json.JSONDecodeError)):
                            raise RecoveryBlocked(f"Unsafe camera geometry after Stand: {exc}") from exc
                        if auto_recover and stand_in_flight and not stand_completed:
                            # Bounded wait for the already issued finite Stand; never repeat it blindly.
                            # A lost camera cannot authorize any new motion. Emergency stop on
                            # unknown firmware readiness or a prolonged active Stand blackout.
                            try:
                                stand_pca,stand_done=device.check(attempts=1,timeout=.05)
                            except OSError:
                                stand_pca=stand_done=False
                            transient=isinstance(exc,(CameraTrackingGap,RecoverableFault,PermissionError,FileNotFoundError,json.JSONDecodeError)) and not isinstance(exc,CameraGeometryUnavailable)
                            if not transient or not stand_pca or (not stand_done and now-gap_started>.18) or now-gap_started>getattr(args,'recovery_timeout',45.):
                                record({"kind":"stand_camera_stop","control_s":now,"reason":str(exc),"pca":stand_pca,"stand_done":stand_done})
                                raise RecoveryBlocked(f"Camera lost during unsafe/unconfirmed Stand: {exc}; stop and new MOVE required.") from exc
                            record({"kind":"stand_camera_wait","control_s":now,"stand_done":stand_done,"reason":str(exc)})
                            stand_settle=None;stand_refreshed=False
                        if startup_camera_error != str(exc):
                            print(f"Waiting for camera: {exc}",flush=True)
                        startup_camera_error = str(exc)
                        if device is None:
                            if not shadow_gap:
                                record({"kind":"shadow_camera_gap","control_s":control_now(time),"reason":str(exc)})
                                shadow_gap=True
                                control=ObserverController(observer,actor,max_age_s=args.max_age)
                                previous=NEUTRAL.copy()
                            fresh=0  # Preserve route and last capture, require new frames.
                        else:
                            fresh=0
                            seen_capture=None
                            tracker=None
                            control=ObserverController(observer,actor,max_age_s=args.max_age)
                        deadline=control_now(time)+DT
                        continue
                    startup_camera_error = None
                    now = control_now(time)
                    camera_read_ms=(precise_clock()-camera_read_started)*1000
                    if gap_started is not None:
                        elapsed=now-gap_started;gap_total+=elapsed
                        record({"kind":"camera_gap_end","control_s":now,"duration_s":elapsed});gap_started=None
                    if armed and now-pkt.capture_s > args.max_age:
                        raise CameraHoldExpired("Camera interlock: frame expired before inference.")
                    if armed and last_ack is not None and not hold_on_disconnect() and now-last_ack >= LAST_ACK_HOLD_S:
                        if marker_gap_deadline is not None:
                            raise CameraHoldExpired("Camera interlock: tracking gap exhausted ACK margin.")
                        raise LinkTimingFault("Control loop scheduling/ACK gap exceeded safe limit.")
                    if marker_gap_deadline is not None:
                        if not np.array_equal(grid,tracker.grid) or pkt.capture_s < missing_since_capture:
                            raise ValueError("Camera interlock: map or capture changed during recovery.")

                        if now >= marker_gap_deadline:
                            raise CameraHoldExpired("Camera interlock: tracking did not recover within the safe hold window.")
                        if pkt.capture_s > missing_since_capture and (recovery_capture is None or pkt.capture_s > recovery_capture):
                            recovery_count += 1
                            recovery_capture = pkt.capture_s
                        if recovery_count < 2:
                            deadline=min(now+.012,marker_gap_deadline)
                            continue
                        print("Camera tracking recovered (2 distinct fresh frames).",flush=True)
                        record({"kind":"tracking_recovered","control_s":now,"capture_s":pkt.capture_s})
                        marker_gap_deadline = missing_since_capture = None
                        recovery_count = 0
                        recovery_capture = None
                        control=ObserverController(observer,actor,max_age_s=args.max_age)
                    raw = np.array([pkt.x_m,pkt.y_m,pkt.yaw_rad])
                    if auto_reference is not None and not armed and not stand_in_flight:
                        if not recovery_pose_gate(raw,auto_reference,pitch):
                            record(dict(kind="stand_pose_disagreement",raw_pose=raw.tolist(),
                                        reference=auto_reference.tolist(),control_s=now))
                            raise RecoveryBlocked("Unexpected large movement before Stand; inspect robot.")
                    if (auto_recover or usb_direct) and locked_grid is not None:
                        if not np.array_equal(grid,locked_grid): raise RecoveryBlocked("Locked map changed; no automatic rearm.")
                    if (auto_recover or usb_direct) and armed:
                        t=control_now(time)
                        if session_end-t<MIN_SET_BUDGET_S+SEND_GUARD_S: break
                        # Reserve time only for inference before the fresh SET.
                        # ACK receipt may finish later, within the unchanged link budget.
                        if send_deadline(pkt.capture_s,session_end,args.max_age)-t<inference_reserve or set_ack_budget(t)<inference_reserve+MIN_SET_BUDGET_S:
                            if defer_tick(record,"insufficient_pre_inference_budget",pkt,reserve=inference_reserve):
                                continue
                    # Avoid unnecessary inference between Stand readiness polls.
                    if auto_recover and stand_in_flight and not armed and now<next_link_check:
                        deadline=now+min(DT,.02)
                        continue
                    # Do not fabricate time or append a zero-duration history row.
                    if last_estimate_tick is not None and now <= last_estimate_tick:
                        if now < last_estimate_tick:
                            raise ValueError("Control clock regressed; restart the session safely.")
                        deadline=now+DT
                        continue
                    new_capture = seen_capture is None or pkt.capture_s > seen_capture
                    if new_capture:
                        fresh += 1
                        seen_capture = pkt.capture_s
                    elif pkt.capture_s < seen_capture:
                        raise ValueError("Camera capture time regressed.")
                    last_estimate_tick=now
                    last_measured=raw.copy()
                    filtered=pose_filter.update(pkt.capture_s,raw)
                    # Raw position still drives all safety checks; filter only the Observer input.
                    fpkt=pkt if getattr(args,"raw_camera",False) else PosePacket(pkt.capture_s,*map(float,filtered))
                    inference_started=precise_clock()
                    try:
                        estimation=infer_pose(now,normalized(previous),fpkt)
                    except (FloatingPointError, RuntimeError) as exc:
                        raise ObserverEstimateUnavailable(f"Observer inference failed: {exc}") from exc
                    observer_ms=(precise_clock()-inference_started)*1000
                    if estimation is None:
                        if device is None:
                            if not shadow_gap:
                                record({"kind":"shadow_camera_gap","control_s":now,"reason":"Observer has no fresh estimate."})
                            shadow_gap=True;fresh=0;previous=NEUTRAL.copy()
                            control=ObserverController(observer,actor,max_age_s=args.max_age)
                            deadline=now+DT
                            continue
                        if control_now(time)-pkt.capture_s > args.max_age:
                            if not armed:
                                fresh=0; seen_capture=None
                                control=ObserverController(observer,actor,max_age_s=args.max_age)
                                deadline=control_now(time)+DT
                                continue
                            raise CameraHoldExpired("Camera interlock: frame expired before Observer estimate.")
                        raise ObserverEstimateUnavailable("Observer has no fresh estimate despite a fresh camera frame; inspect model/state.")
                    pose, sensor, age = estimation
                    uncorrected = pose.copy()
                    pose, residual_m, pose_std = pose_filter.fuse(
                        pose,age,row_camera["state"].get("tracking_quality"), initial=fresh==1)
                    if armed and residual_m > .09:
                        raise ObserverEstimateUnavailable(f"Observer residual {residual_m:.3f} m")
                    if fresh < 4:
                        deadline=now+DT
                        continue
                    if device is None:
                        current_cell=navigation_cell(raw,pitch)
                        if shadow_gap:
                            if tracker is not None and (not np.array_equal(grid,tracker.grid) or current_cell!=shadow_last_cell):
                                tracker=None
                            record({"kind":"shadow_camera_recovered","control_s":now,"capture_s":pkt.capture_s,"replan":tracker is None})
                            print("Shadow camera recovered (4 distinct fresh frames).",flush=True)
                            shadow_gap=False
                        shadow_last_cell=current_cell
                    if tracker is None or (not armed and device and (not np.array_equal(grid,tracker.grid) or navigation_cell(raw,pitch)!=tracker.cells[0])):
                        if (auto_recover or usb_direct) and locked_grid is None:
                            locked_grid=grid.copy()
                            collected.update(verified_blue_cells(grid,row_camera["state"].get("collected_blue_cells",[])))
                        try:
                            tracker=RouteTracker(planner,grid,raw,pitch,list(collected) if (auto_recover or usb_direct) else row_camera["state"].get("collected_blue_cells",[]))
                        except ValueError as exc:
                            record({"kind":"route_invalid","control_s":now,"reason":str(exc),"cell":list(navigation_cell(raw,pitch)),"raw_pose":raw.tolist(),"grid":grid.tolist(),"camera":row_camera})
                            raise
                        record({"kind":"route_plan","control_s":now,"cells":[list(x) for x in tracker.cells],"fallback":tracker.fallback_plan,"edge_return":tracker.edge_return,
                                "grid":grid.tolist(),"collected":sorted(collected)})
                        print(f"Route: {tracker.cells}",flush=True)
                        if tracker.green_align or tracker.index >= len(tracker.route):
                            # A stopped replan can start in green; do not count success solely
                            # from a cell index. Require fresh measured/estimated centre.
                            if (not outside(raw,pitch) and np.linalg.norm(raw[:2]-tracker.route[-1])<.035
                                    and np.linalg.norm(pose[:2]-tracker.route[-1])<.065):
                                record({"kind":"goal","control_s":now,"confirmed_live":bool(device and session_had_arm),"ticks":live_ticks if device else shadow_ticks})
                                return 0
                            if not tracker.green_align:
                                raise RecoveryBlocked("No verified route to green.")
                            record(dict(kind="green_alignment",control_s=now,raw_pose=raw.tolist(),
                                        distance_m=float(np.linalg.norm(raw[:2]-tracker.route[-1]))))
                        if tracker.index < len(tracker.route):
                            # Let PyTorch initialise its first forward pass with no output enabled.
                            try:
                                act(pose,tracker.actor_route(),tracker.index,tracker.red)
                            except (RuntimeError,FloatingPointError) as exc:
                                raise ObserverEstimateUnavailable(f"Policy warmup failed: {exc}") from exc
                        deadline=max(now+DT,control_now(time))
                        continue
                    if armed:
                        try:
                            measured_cell=edge_cell_safe(grid,raw,pitch);estimated_cell=edge_cell_safe(grid,pose,pitch)
                        except ValueError:
                            record({"kind":"safety_interlock","control_s":now,"reason":"raw_or_estimate_outside_board","raw_pose":raw.tolist(),"estimate_pose":pose.tolist(),"camera":row_camera})
                            raise
                    if (armed or device is None) and outside(raw,pitch) and not tracker.edge_return:
                        try:
                            tracker=RouteTracker(planner,grid,raw,pitch,list(collected) if (auto_recover or usb_direct) else row_camera["state"].get("collected_blue_cells",[]))
                        except ValueError as exc:
                            record({"kind":"route_invalid","control_s":now,"reason":str(exc),"cell":list(navigation_cell(raw,pitch)),"raw_pose":raw.tolist(),"grid":grid.tolist(),"camera":row_camera})
                            raise
                        record({"kind":"edge_return_begin","control_s":now,"raw_pose":raw.tolist(),"target":tracker.route[1].tolist()})
                    if (auto_recover or usb_direct) and armed:
                        if new_capture and measured_cell==estimated_cell and not outside(raw,pitch) and not outside(pose,pitch):
                            collect_blue(grid,measured_cell,collected)
                    returning=tracker.edge_return
                    route_continues=(tracker.advance(pose,raw,grid,now,monitor=armed,relaxed_turn=getattr(args,"relaxed_turns",False)) if (armed or not device) else True)
                    if returning and not tracker.edge_return:
                        record({"kind":"edge_return_completed","control_s":now,"raw_pose":raw.tolist()})
                    if not route_continues:
                        print("Goal waypoint reached.",flush=True)
                        goal_confirmed = bool(armed and wifi_direct and not getattr(tracker,"early_goal",False))
                        record({"kind":"goal","control_s":now,"confirmed_live":bool(armed),"early_green_planned":getattr(tracker,"early_goal",False),"ticks":live_ticks if device else shadow_ticks})
                        return 0
                    if device and not armed:
                        if control_now(time)-pkt.capture_s > args.max_age:
                            deadline=control_now(time)+DT
                            continue
                        if wifi_direct:
                            if now < next_link_check:
                                deadline=now+DT
                                continue
                            try:
                                pca, stand = device.check(attempts=1,timeout=.25) if auto_recover else device.check()
                            except WifiNoResponse as exc:
                                if auto_recover and not stand_in_flight and not device.arm_attempt:
                                    try_relocate(args, device, baseline["bootId"] if baseline else None)
                                pca=stand=False
                                message=str(exc)
                            else:
                                message = ("PCA not ready; check servo power/driver." if not pca else
                                           "Waiting for automatic Stand completion." if not stand else None)
                                if pca and not stand and not stand_requested and getattr(args, "host", None):
                                    # Signed INFO has confirmed the driver is ready. Validate HTTP target
                                    # and the current camera again before moving to Stand.
                                    client = KkwakControllerClient(
                                        controller_url="http://"+args.host, robot_host=args.host,
                                        direct=True, expected_id=str(getattr(args,"robot_id","2788")),
                                        timeout_seconds=.65)
                                    try:
                                        if auto_recover:
                                            try:
                                                diag,status=probe_recovery_link(device,client,args.robot_id)
                                            except WifiNoResponse as exc:
                                                # Only a read-only DIAG failed. Do not send Stand or
                                                # extend the original pre-arm/recovery deadline.
                                                now=control_now(time)
                                                record({"kind":"prestand_wait","control_s":now,"reason":str(exc)})
                                                fresh=0
                                                control=ObserverController(observer,actor,max_age_s=args.max_age)
                                                next_link_check=now+.8
                                                deadline=now+DT
                                                continue
                                            if diag['bootId']!=status.get('bootId') or (baseline is not None and diag['bootId']!=baseline['bootId']):
                                                raise RecoveryBlocked("Robot reboot or identity mismatch before Stand.")
                                            if status.get('observerActive') is not False or status.get('motionRunning') is not False or status.get('currentCommand') != '':
                                                raise RecoveryBlocked("Robot is busy before Stand.")
                                            if resuming and not validate_recovery_status(baseline,status,diag,True):
                                                raise RecoveryBlocked("Stopped state changed before Stand.")
                                            baseline=diag
                                            stand_in_flight=True
                                        stand_status = request_stand(client, lambda: verify_stand_window(
                                            args,pitch,tracker,session_end,auto_reference,pkt.capture_s,raw))
                                        if initial_status is None: initial_status=stand_status
                                    except RecoveryBlocked:
                                        raise
                                    except (ValueError,PermissionError,FileNotFoundError) as exc:
                                        if auto_recover: stand_in_flight=False
                                        record(dict(kind="stand_pose_wait",control_s=control_now(time),reason=str(exc),
                                                    raw_pose=raw.tolist(),clearance_mm=1000*stand_clearance(grid,raw,pitch)))
                                        print(f"Waiting safely before Stand: {exc}",flush=True)
                                        fresh=0;seen_capture=None
                                        deadline=control_now(time)+.25
                                        continue
                                    except StandCommandUnconfirmed as exc:
                                        # The command may already have been accepted. Only poll signed INFO.
                                        print(f"{exc}; checking firmware readiness without resending.",flush=True)
                                    except KkwakConnectionError as exc:
                                        if auto_recover: stand_in_flight=False
                                        if "Unexpected robot ID" in str(exc):
                                            raise
                                        print(f"Waiting for HTTP preflight: {exc}",flush=True)
                                        next_link_check=control_now(time)+.8
                                        deadline=control_now(time)+DT
                                        continue
                                    stand_requested=True;stand_refreshed=False;stand_completed=False
                                    print("Automatic Stand attempted; waiting for signed firmware readiness.",flush=True)
                                    record({"kind":"auto_stand","control_s":control_now(time)})
                            if message:
                                stand_settle=None
                                if message != last_wait_message:
                                    print(f"Waiting safely before ARM: {message}",flush=True)
                                    record({"kind":"prearm_wait","reason":message,"control_s":control_now(time)})
                                last_wait_message=message
                                next_link_check=control_now(time)+(.10 if stand_in_flight else .8)
                                fresh=0
                                seen_capture=None
                                control=ObserverController(observer,actor,max_age_s=args.max_age)
                                deadline=control_now(time)+DT
                                continue
                            if auto_recover and stand_requested:
                                stand_completed=True
                                if stand_settle is None:
                                    stand_settle=StandSettle(control_now(time))
                                    record({"kind":"stand_completion_verified","control_s":stand_settle.after})
                                if not stand_settle.accept(pkt.capture_s,raw):
                                    next_link_check=control_now(time);deadline=control_now(time)+.012
                                    continue
                                record({"kind":"stand_pose_stable","control_s":control_now(time),"capture_s":pkt.capture_s,"frames":stand_settle.count})
                                if resuming and auto_reference is None:
                                    auto_reference=raw.copy()
                                if auto_reference is not None:
                                    if not recovery_pose_gate(raw,auto_reference,pitch):
                                        raise RecoveryBlocked("Unexpected large movement during Stand; inspect robot.")
                                    changed=(navigation_cell(raw,pitch)!=navigation_cell(auto_reference,pitch)
                                             or np.linalg.norm(raw[:2]-auto_reference[:2])>.015
                                             or jump_guard.angle(raw[2],auto_reference[2])>math.radians(10))
                                    if not stand_refreshed or changed:
                                        record({"kind":"stand_reference_refresh","control_s":control_now(time),"old_pose":auto_reference.tolist(),"new_pose":raw.tolist()})
                                        auto_reference=raw.copy();stand_refreshed=True
                                        record(dict(kind="state",state="OBSERVER_RESET",control_s=now))
                                        previous=NEUTRAL.copy()
                                        last_estimate_tick=None
                                        record(dict(kind="state",state="REPLAN",control_s=now))
                                        tracker=RouteTracker(planner,grid,raw,pitch,list(collected),failed_step)
                                        record(dict(kind="stand_replan",detour=tracker.detour,cells=[list(x) for x in tracker.cells]))
                                        control=ObserverController(observer,actor,max_age_s=args.max_age)
                                        pose_filter=PoseFilter();seen_capture=None;fresh=0
                                        deadline=control_now(time)+DT;next_link_check=control_now(time)
                                        continue
                            if not stand_requested and getattr(args, "host", None):
                                client = KkwakControllerClient(
                                    controller_url="http://"+args.host, robot_host=args.host,
                                    direct=True, expected_id=str(getattr(args,"robot_id","2788")),
                                    timeout_seconds=.65)
                                try:
                                    current_status = client.status()
                                    if initial_status is None: initial_status=current_status
                                    ready = current_status.get("pcaReady") is True
                                except KkwakConnectionError as exc:
                                    if "Unexpected robot ID" in str(exc):
                                        raise
                                    print(f"Waiting for HTTP preflight: {exc}",flush=True)
                                    ready = False
                                if not ready:
                                    next_link_check=control_now(time)+.8
                                    deadline=control_now(time)+DT
                                    continue
                            if auto_recover:
                                try:
                                    diag,status=probe_recovery_link(device,http_client(),args.robot_id)
                                except (WifiNoResponse,KkwakConnectionError) as exc:
                                    print("Waiting safely before ARM for read-only link:",exc,flush=True)
                                    next_link_check=control_now(time)+.5;deadline=control_now(time)+DT;continue
                                if diag['bootId']!=status.get('bootId') or (baseline is not None and diag['bootId']!=baseline['bootId']):
                                    raise RecoveryBlocked("Robot reboot or identity mismatch before ARM.")
                                if status.get('pcaReady') is not True or status.get('observerActive') is not False or status.get('motionRunning') is not False or status.get('currentCommand') != '':
                                    raise RecoveryBlocked("Robot not ready for ARM.")
                                if resuming:
                                    # A verified R2.8 PAUSE survives Stand in observerLastHalt.
                                    # Keep exactly the same reason gate as stopped recovery.
                                    try:
                                        reason=validate_rearm_reason(status)
                                        if status.get('observerHolding') is True:
                                            raise RecoveryBlocked('Recovery hold still active before ARM.')
                                    except RecoveryBlocked:
                                        record({'kind':'prearm_recovery_block','control_s':control_now(time),'reason':status.get('observerLastHalt'),'holding':status.get('observerHolding')})
                                        raise
                                    record({'kind':'prearm_recovery_verified','control_s':control_now(time),'reason':reason,'bootId':diag['bootId']})
                                if baseline is not None and diag['i2cBatchFaults']!=baseline['i2cBatchFaults']:
                                    raise RecoveryBlocked("New servo bus fault before ARM.")
                                baseline=diag
                                if initial_status is None: initial_status=dict(status)
                            try:
                                verify_arm_view(args,pitch,pkt.capture_s,tracker,session_end,auto_reference)
                            except RecoveryBlocked:
                                raise
                            except ValueError as exc:
                                print(f"Waiting safely before ARM: {exc}",flush=True)
                                deadline=control_now(time)+DT
                                continue
                            try:
                                device.arm(lambda: verify_arm_view(args,pitch,pkt.capture_s,tracker,session_end,auto_reference,return_deadline=True),checked=True)
                            except ArmViewRetry:
                                if device.arm_attempt:raise
                                stand_settle=None;tracker=None;fresh=0
                                deadline=control_now(time)+DT
                                continue
                        else:
                            device.arm(lambda: verify_arm_view(args,pitch,pkt.capture_s,tracker,session_end,auto_reference,return_deadline=wifi_direct or usb_direct))
                        active_step = negotiate_step(args.step_degrees, getattr(device,"max_step",LEGACY_STEP))
                        print(f"Negotiated command mode: {step_label(active_step)}; period {command_period*1000:.0f} ms.",flush=True)
                        armed=True
                        if resuming:
                            auto_resumes+=int(not manual_recovery)
                            record(dict(kind="state",state="RESUME",control_s=control_now(time)))
                            record({"kind":"manual_resume" if manual_recovery else "auto_resume","control_s":control_now(time),"attempt":recoveries})
                        auto_reference=None
                        stand_in_flight=False;stand_completed=False
                        session_had_arm=True
                        record(dict(kind="state",state="NORMAL_RUNNING",control_s=control_now(time)))
                        deadline=control_now(time)
                        last_ack=getattr(device,"last_set_started",deadline) if wifi_direct or usb_direct else deadline
                        if deadline-now > args.max_age:
                            control=ObserverController(observer,actor,max_age_s=args.max_age)
                        if wifi_direct:
                            session_end = min(wall_end,deadline+(remaining_motion if resuming else motion_budget))
                            resuming=False
                            remaining_motion=None
                            print(f"Wi-Fi armed (INFO checks: {device.info_attempts}).",flush=True)
                            record({"kind":"link","info_checks":device.info_attempts,"armed_s":deadline,
                                    "set_retry_supported":device.supports_set_retry,"step_deg":active_step})
                        continue
                    policy_started=precise_clock()
                    try:
                        # Retain the existing outer-board handling only. Red cells
                        # are inputs to the learned Actor, not a runtime override.
                        policy_route=tracker.actor_route()
                        edge_preview=limit_lookahead(raw,pose_filter.velocity,pitch,tracker.route[tracker.index])
                        if tracker.edge_return or edge_preview:
                            policy_route=policy_route[:tracker.index+1]
                        output=act(pose,policy_route,tracker.index,tracker.red)
                        if np.shape(output)!=(8,) or not np.isfinite(output).all():
                            raise FloatingPointError("Invalid joint target")
                    except (RuntimeError,FloatingPointError) as exc:
                        raise WaypointStall(f"Actor inference failed: {exc}") from exc
                    policy_ms=(precise_clock()-policy_started)*1000
                    # Adapt only the scheduling reservation, never a safety deadline.
                    measured_inference=(observer_ms+policy_ms)/1000.+.003
                    inference_reserve=min(MAX_INFERENCE_RESERVE_S,max(MIN_INFERENCE_BUDGET_S,.8*inference_reserve+.2*measured_inference))
                    unbounded=limit_angles(output,previous,0)
                    candidate=limit_angles(output,previous,active_step)
                    if auto_recover and armed and new_capture:
                        tracker.stationary.check(tracker.index,pkt.capture_s,raw,candidate)
                    delta_deg=int(np.max(np.abs(candidate-previous)))
                    raw_delta_deg=int(np.max(np.abs(unbounded-previous)))
                    applied=normalized(previous).tolist() if armed else None
                    ack_time = None
                    ack_perf = None
                    command_started=None
                    command_perf=None
                    scene = None
                    joint_std = None
                    telemetry_ready = False
                    def prepare_telemetry():
                        scene_value = None
                        if args.log_scene:
                            from maps_p1_mujoco.camera_observer import camera_scene
                            scene_value = camera_scene(pose,policy_route,tracker.index,tracker.red).tolist()
                        std_value = torch.exp(.5*observer.last_logvar).detach().cpu().numpy()[0].tolist() if getattr(observer,"last_logvar",None) is not None else None
                        return scene_value,std_value
                    if device:
                        command_started=control_now(time)
                        command_perf=precise_clock()
                        if control_now(time) >= session_end:
                            break
                        if not armed or (not hold_on_disconnect() and control_now(time)-last_ack >= LAST_ACK_HOLD_S):
                            raise LinkTimingFault("Motion gate or ACK age check failed.")
                        if control_now(time)-pkt.capture_s > args.max_age:
                            if defer_tick(record,"frame_expired_after_inference",pkt,reserve=MIN_SET_BUDGET_S):
                                continue
                            raise CameraHoldExpired("Camera interlock: age expired before next command.")
                        try:
                            if wifi_direct:
                                if session_end-control_now(time)<MIN_SET_BUDGET_S+.005: break
                                t=control_now(time)
                                cutoff=send_deadline(pkt.capture_s,session_end,args.max_age)
                                budget=set_ack_budget(t)
                                if cutoff<=t or budget<MIN_SET_BUDGET_S:
                                    if defer_tick(record,"insufficient_set_budget",pkt,reserve=MIN_SET_BUDGET_S): continue
                                    if cutoff<=t: raise CameraHoldExpired("Camera interlock: no remaining safe camera command time")
                                    raise LinkTimingFault("Motion gate or ACK age check failed: no remaining safe command time")
                                if getattr(device,"async_io",False) is True:
                                    pending=device.submit_set(candidate,timeout=budget,send_before=cutoff)
                                    try:
                                        # Read-only telemetry can overlap with UDP I/O.
                                        # Never advance Observer/Actor or route before matching ACK.
                                        scene,joint_std=prepare_telemetry()
                                        telemetry_ready=True
                                        ack_perf=device.finish(pending)
                                    except BaseException:
                                        device.cancel_pending()
                                        raise
                                else:
                                    device.set(candidate,timeout=budget,send_before=cutoff)
                            elif usb_direct:
                                cutoff=send_deadline(pkt.capture_s,session_end,args.max_age)
                                budget=min(device.timeout,ack_budget(control_now(time),last_ack,session_end))
                                if control_now(time)>=cutoff:
                                    if defer_tick(record,"usb_frame_expired",pkt,reserve=MIN_SET_BUDGET_S): continue
                                    raise CameraHoldExpired("Camera interlock: no remaining safe USB command time.")
                                if budget<MIN_SET_BUDGET_S:
                                    if defer_tick(record,"usb_insufficient_budget",pkt,reserve=MIN_SET_BUDGET_S): continue
                                    raise LinkTimingFault("Motion gate or ACK age check failed: no remaining safe USB command time.")
                                device.set(candidate,timeout=budget,send_before=cutoff)
                            else:
                                device.set(candidate)
                        except USBTimeout as exc:
                            record({"kind":"usb_set_timeout","control_s":control_now(time),"sequence":device.sequence+1,"elapsed_ms":(control_now(time)-command_started)*1000,"ack_age_s":control_now(time)-last_ack,"late_ack_count":device.rx_late,"usb_io":device.timing(),"delivery":"unknown_without_ack","reason":str(exc)})
                            raise
                        except WifiNoResponse as exc:
                            record({"kind":"set_ack_timeout","control_s":control_now(time),"sequence":device.sequence+1,"elapsed_ms":(control_now(time)-command_started)*1000,"camera_age_s":control_now(time)-pkt.capture_s,"ack_age_s":control_now(time)-last_ack,"retries":device.set_retries,"delivery":"unknown_without_ack","reason":str(exc)})
                            if not wifi_direct or not device.supports_set_retry:
                                raise
                            # The original inference frame owns this command forever.
                            # A newer camera frame cannot extend its transmission deadline.
                            # The transport already exhausted its bounded same-sequence retries.
                            raise
                        ack_time=control_now(time)
                        if ack_perf is None:
                            ack_perf=precise_clock()
                        # Watchdog refresh occurs at firmware acceptance, not ACK receipt.
                        # Conservatively use the earliest transmission time of this sequence.
                        last_ack=command_started if wifi_direct or usb_direct else ack_time
                        previous=candidate
                    else:
                        previous=candidate
                    if not telemetry_ready:
                        scene,joint_std=prepare_telemetry()
                    elapsed_ms=(precise_clock()-cycle_perf)*1000
                    period_ms=None if last_tick_perf is None else (cycle_perf-last_tick_perf)*1000
                    last_tick_perf=cycle_perf
                    record({"kind":"tick","control_s":now,"period_ms":period_ms,"target_delta_deg":delta_deg,"raw_target_delta_deg":raw_delta_deg,"target_clipped":bool(delta_deg!=raw_delta_deg or np.any(unbounded!=candidate)),
                            "camera":row_camera if last_log_capture != pkt.capture_s else None,
                            "previous_servo":applied,"requested_deg":candidate.tolist(),
                            "ack_s":ack_time,"command_started_s":command_started,
                            "ack_sequence":device.sequence if wifi_direct or usb_direct else None,
                            "usb_io":device.timing() if usb_direct else None,
                            "estimated_foot_contacts":sensor[33:37].tolist(),
                            "edge_preview_limited":edge_preview,
                            "color_center_required":bool(tracker.color_center_required()),
                            "corner_center_required":bool(tracker.corner_center_required()),
                            "observer_raw_pose":uncorrected.tolist(),"observer_residual_m":residual_m,
                            "measured_red":bool(not outside(raw,pitch) and grid[navigation_cell(raw,pitch)]==1),
                            "observer_red":bool(not outside(uncorrected,pitch) and grid[navigation_cell(uncorrected,pitch)]==1),
                            "camera_frame":row_camera["state"].get("frame_index"),
                            "camera_std":pose_std, "capture_s":pkt.capture_s, "foot_contact_source":"observer_estimate",
                            "estimate_pose":pose.tolist(),"estimated_state_38":sensor.tolist(),
                            "joint_std_normalized":joint_std,
                            "wifi_set_retries":device.set_retries if wifi_direct else None,
                            "wifi_io":{n:getattr(device,n,0) for n in ("rx_late","rx_bad_auth","rx_unmatched","tx_datagrams","async_submissions","async_cancelled")} if wifi_direct else None,
                            "camera_age_s":age,"send_deadline_s":send_deadline(pkt.capture_s,session_end,args.max_age),"inference_reserve_s":inference_reserve,"filtered_pose":filtered.tolist(),"raw_pose":raw.tolist(),
                            "capture_age_at_send_s":None if command_started is None else command_started-pkt.capture_s,"camera_read_ms":camera_read_ms,"observer_ms":observer_ms,"policy_ms":policy_ms,
                            "command_ms":(ack_perf-command_perf)*1000 if ack_perf is not None else None, "cycle_elapsed_ms":elapsed_ms,"waypoint":list(tracker.cells[tracker.index]),"scene":scene})
                    last_log_capture=pkt.capture_s
                    if device is None: shadow_ticks+=1
                    else: live_ticks+=1
                    if ack_time and command_started is not None and ack_time-command_started > .13:
                        raise LinkTimingFault("Actuation command response too slow.")
                    deadline=now+command_period
                    # No accumulated phase debt or catch-up bursts after a slow command.
                    # Rebase on the actual start of this tick.
                    # Maintain phase under ordinary scheduler jitter. Never send
                    # a burst after a missed slot or reuse an expired capture.
                    # Align the next slot to the original cadence for small
                    # overruns. Never send a burst to make up missed periods.
                    regular_due=max(cycle_perf-.002, scheduled or cycle_perf)+command_period
                    if precise_clock()>regular_due:
                        regular_due=precise_clock()
                except (RecoverableFault,WifiNoResponse,USBTimeout,CameraTrackingGap,PermissionError,FileNotFoundError,json.JSONDecodeError) as exc:
                    if usb_direct and locked_grid is not None and isinstance(exc,(CameraHoldExpired,CameraGeometryUnavailable,ArmViewRetry,LinkTimingFault,USBTimeout,CameraTrackingGap,PermissionError,FileNotFoundError,json.JSONDecodeError)):
                        from .usb_recovery import resume_stopped_usb
                        armed=False
                        recoveries+=1
                        if not resume_stopped_usb(args,device,planner,locked_grid,min(session_end,wall_end),exc,record,get_camera,lambda:control_now(time),
                                                  auto_resume=isinstance(exc,(CameraHoldExpired,CameraTrackingGap,CameraGeometryUnavailable))):
                            record(dict(kind="usb_recovery_cancelled",control_s=control_now(time)))
                            return 0
                        # Replan from a new measured pose, retaining verified blue cells.
                        # Do not reuse old commands, filter history, or waypoint timestamps.
                        tracker=None; previous=NEUTRAL.copy()
                        control=ObserverController(observer,actor,max_age_s=args.max_age)
                        pose_filter=PoseFilter(); jump_guard=PoseJumpGuard(pitch)
                        last_measured=None; seen_capture=None; fresh=0; last_estimate_tick=None
                        marker_gap_deadline=missing_since_capture=recovery_capture=None
                        recovery_count=0; last_ack=None; regular_due=None; last_tick_perf=None
                        last_log_capture=None; inference_reserve=MIN_INFERENCE_BUDGET_S
                        deadline=control_now(time)
                        record(dict(kind="usb_recovery_replan",control_s=deadline,collected=sorted(collected)))
                        continue
                    if auto_recover and not armed and not device.arm_attempt and isinstance(exc,ObserverEstimateUnavailable):
                        record(dict(kind="prearm_model_wait",control_s=control_now(time),reason=str(exc)))
                        tracker=None
                        control=ObserverController(observer,actor,max_age_s=args.max_age)
                        pose_filter=PoseFilter();seen_capture=None;fresh=0;last_estimate_tick=None
                        deadline=control_now(time)+.25
                        continue
                    if not auto_recover or not (armed or device.arm_attempt): raise
                    recover_session(exc,record)
                    session_had_arm=True
                    continue
            if tracker is None or (wifi_direct and not armed):
                msg = "No fresh locked camera stream within the requested duration."
                if wifi_direct:
                    msg = "No fresh locked camera stream within the 60-second pre-arm window (camera, PCA, Stand, Wi-Fi)."
                if startup_camera_error:
                    msg = f"{msg} Last camera check: {startup_camera_error}"
                raise ValueError(msg)
            if device is None:
                record({"kind":"shadow_summary","control_s":control_now(time),"ticks":shadow_ticks,"camera_pending":shadow_gap,"camera_gaps":gap_events,"camera_gap_s":gap_total})
                if shadow_ticks==0 or shadow_gap:
                    raise ValueError("Shadow incomplete: no valid inference ticks or camera still recovering; inspect log.")
                print(f"Shadow observation complete ({shadow_ticks} inference ticks; no motion commands sent).",flush=True)
            else:
                record({"kind":"live_summary","control_s":control_now(time),"result":"duration_expired","ticks":live_ticks,"auto_resumes":auto_resumes,"camera_gaps":gap_events,"camera_gap_s":gap_total})
                print("Requested session duration reached; goal not confirmed.",flush=True)
                return 3
    finally:
        obs_worker.shutdown(wait=False,cancel_futures=True)
        act_worker.shutdown(wait=False,cancel_futures=True)
        if device:
            if auto_recover and stand_in_flight and not armed:
                try: device.estop(args.robot_id)
                except OSError as exc: print(f"Stand stop unconfirmed: {exc}. Use physical servo power switch.",flush=True)
            # Called even if ARM succeeded but its ACK or the first frame was lost.
            try:
                stopped=device.halt()
                halt_ack=isinstance(stopped,str) and stopped.startswith("HALTED ")
                if stopped is None and wifi_direct and (initial_status or {}).get("observerHoldMs")==1000:
                    stopped=device.estop(args.robot_id)
                if stopped is not None:
                    print("Motor outputs disabled.",flush=True)
                    if goal_confirmed and halt_ack and getattr(args,"goal_dance",False) and baseline:
                        celebrate_goal(args,pitch,tracker.grid,baseline,device)
            except OSError as exc:
                print(f"HALT unconfirmed: {exc}. Use the servo power switch.",flush=True)
                if wifi_direct and (initial_status or {}).get("observerHoldMs")==1000:
                    try: device.estop(args.robot_id)
                    except OSError as stop_exc: print(f"ESTOP unconfirmed: {stop_exc}. Use physical servo power switch.",flush=True)
            finally:
                if usb_direct and device.halt_confirmed:
                    try:
                        after=device.stats()
                        summary={"transport":device.timing(),"before":device.initial_stats,"firmware_stats":after}
                        if device.initial_stats and after:
                            summary["reboot_detected"]=device.initial_stats["boot_id"]!=after["boot_id"]
                            if not summary["reboot_detected"]:
                                summary["delta"]={k:after[k]-device.initial_stats[k] for k in ("batch_count","batch_faults","ack_queries","ack_misses","ack_short_writes","watchdog_trips")}
                        args.log.with_suffix(".usb_link.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
                        print("USB link stats:",summary,flush=True)
                    except (OSError,ValueError) as exc: print("USB diagnostics unavailable:",exc,flush=True)
                if wifi_direct and getattr(args,"host",None):
                    try:
                        from .wifi_update import status
                        after=status(args.host)
                        fields=("id","fw","bootId","uptimeMs","resetReason","resetCode","wifiDisconnects","wifiLastReason","observerWatchdogMs","observerWatchdogTrips","observerHaltCount","observerLastHalt","observerHolding","observerHoldMs","observerHoldCount","observerHoldTimeouts","udpDuplicateRetries","udpBadAuth","wifiRssi","i2cBatchFaults","i2cMaxUs","motionStopped","pcaReady")
                        summary={"before":{k:(initial_status or {}).get(k) for k in fields},"after":{k:after.get(k) for k in fields}}
                        summary["reboot_detected"]=(summary["before"]["bootId"]!=summary["after"]["bootId"]) if summary["before"]["bootId"] is not None and summary["after"]["bootId"] is not None else None
                        args.log.with_suffix(".link.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
                    except (OSError,ValueError): pass


def celebrate_goal(args,pitch,grid,baseline,device):
    """One finite firmware dance after normal goal HALT only. Never retry a pose."""
    cli=KkwakControllerClient(controller_url="http://"+args.host,robot_host=args.host,direct=True,
                              expected_id=args.robot_id,timeout_seconds=.3)
    def event(kind,reason=""):
        print(kind,reason,flush=True)
        try:
            with args.log.open("a",encoding="utf8") as f:
                print(json.dumps(dict(kind=kind,reason=reason,control_s=control_now(time))),file=f)
        except OSError:pass
    def check_green():
        pkt,g,_=get_camera(args.state,pitch,args.max_age)
        if not np.array_equal(g,grid) or g[cell_at((pkt.x_m,pkt.y_m),pitch)]!=3:
            raise ValueError("Goal cell or board changed")
        return pkt.capture_s
    started=False
    errors=(OSError,ValueError,KeyError,TypeError,KkwakConnectionError)
    try:
        first=check_green()
        diag,status=probe_recovery_link(device,cli,args.robot_id,attempts=1)
        if (status.get("observerLastHalt")!="WIFI_HALT" or status.get("observerHolding")
                or not validate_recovery_status(baseline,status,diag,True)):
            raise ValueError("Normal stopped state not verified")
        if check_green()<=first:
            time.sleep(.045)
            if check_green()<=first:raise ValueError("Waiting for a new goal frame timed out")
        started=True
        cli.dance()
        event("goal_dance_requested")
        end=control_now(time)+6.
        while control_now(time)<end:
            check_green()
            time.sleep(.04)
    except errors as exc:
        event("goal_dance_cancelled",str(exc))
    finally:
        if started:
            try:
                cli.emergency_stop()
                event("goal_dance_stop_ack")
            except errors as exc:
                try:
                    device.estop(args.robot_id)
                    event("goal_dance_udp_stop_ack")
                except errors:
                    event("goal_dance_stop_unconfirmed","Use physical power switch. "+str(exc))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=STATE)
    p.add_argument("--buffered-camera",action="store_true",help="Use background shared-file reader; preserves original timestamps and failures")
    p.add_argument("--actor", type=Path, default=ACTOR)
    p.add_argument("--observer", type=Path, default=OBSERVER)
    p.add_argument("--planner", type=Path, default=PLANNER)
    p.add_argument("--live", action="store_true", help="Explicitly enable motor actuation.")
    link = p.add_mutually_exclusive_group()
    link.add_argument("--host", help="Robot IPv4 address on the same local Wi-Fi network.")
    link.add_argument("--port", help="USB serial COM port (115200 baud).")
    p.add_argument("--robot-id", default="2788", help="Expected HTTP robot ID for automatic Stand.")
    p.add_argument("--check-link", action="store_true", help="Check Wi-Fi or USB link without motor commands.")
    p.add_argument("--log", type=Path)
    p.add_argument("--pitch-x", type=float, default=.14)
    p.add_argument("--pitch-y", type=float, default=.14)
    p.add_argument("--seconds", type=float, help="Live duration in seconds. 0 waits for goal, stop or a control fault.")
    p.add_argument("--period-ms", type=int, choices=(40,), default=int(PERIOD_S*1000))
    p.add_argument("--step-degrees", type=int, default=DEFAULT_STEP, help="0 = direct targets; positive = optional delta limit.")
    p.add_argument("--max-age",type=float,default=.18)
    p.add_argument("--log-scene",action="store_true")
    p.add_argument("--relaxed-turns",action="store_true",help="Trial: near-centre intermediate white turn gate only.")
    p.add_argument("--raw-camera",action="store_true",help="Bypass pose filtering for A/B comparison")
    p.add_argument("--auto-recover",action="store_true",help="Auto reconnect/replan; after a full stop require RESUME approval")
    p.add_argument("--auto-resume-camera",action="store_true",help="MOVE authorizes bounded camera-only resume after confirmed HALT; other stops require approval")
    p.add_argument("--auto-resume-link",action="store_true",help="Allow verified transient link and bounded waypoint recovery under MOVE approval")
    p.add_argument("--recovery-timeout",type=float,default=45.)
    p.add_argument("--max-recoveries",type=int,default=-1,help="Legacy argument. Recovery counts are diagnostic only.")
    p.add_argument("--goal-dance",action="store_true",help="One official dance after confirmed final goal (Wi-Fi only)")
    args=p.parse_args()
    if not args.check_link and args.actor==ACTOR and args.observer==OBSERVER:
        root=Path(__file__).resolve().parents[2]
        runtime=root/"config/runtime.json"
        if runtime.exists():
            from .model_pair import verify_pair
            args.actor,args.observer=verify_pair(root/json.loads(runtime.read_text(encoding="utf8"))["joint_pair"])
    if args.check_link:
        if args.port:
            from .usb_session import open_usb, preflight, benchmark
            try:
                with open_usb(args.port) as stream:
                    dev=USB(stream)
                    preflight(dev, args.robot_id, require_idle=True)
                    benchmark(dev)
            except (OSError, ValueError, ImportError) as exc:
                p.exit(2, f"USB check: {exc}\n")
            return
        if not args.host:
            p.error("--check-link requires --host or --port")
        try:
            with connect(args.host) as connection:
                device = Wifi(connection, read_key())
                pca, stand = device.check()
            print(f"Wi-Fi ACK OK | PCA ready: {pca} | Stand complete: {stand} | "
                  f"INFO checks: {device.info_attempts} | SET retry: {device.supports_set_retry} | mode: {step_label(device.max_step)}")
        except (ValueError, OSError) as exc:
            p.exit(2, f"Wi-Fi check: {exc}\n")
        return
    if (args.auto_resume_camera or args.auto_resume_link) and not args.auto_recover: p.error("--auto-resume-camera requires --auto-recover")
    if args.auto_recover and not (args.live and args.host): p.error("--auto-recover requires --live --host")
    if not 5<=args.recovery_timeout<=120: p.error("--recovery-timeout must be 5..120 seconds.")
    if args.live and not (args.host or args.port):
        p.error("--live requires --host or --port")
    if not all(math.isfinite(x) and x > 0 for x in (args.pitch_x,args.pitch_y)):
        p.error("Provide positive measured cell pitches in metres.")
    if not valid_step(args.step_degrees) or not .08 <= args.max_age <= .24:
        p.error("Invalid motor or camera limits.")
    args.seconds= args.seconds if args.seconds is not None else (12. if args.live else 20.)
    if not (1 <= args.seconds <= 300 or args.live and args.seconds==0):
        p.error("Specify 1–300 seconds, or 0 for live without a session limit.")
    if args.log is None:
        name=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.log=Path("logs")/f"{name}_{'live' if args.live else 'shadow'}.jsonl"
    args.log.parent.mkdir(parents=True,exist_ok=True)
    stage="initializing"
    def startup(name):
        nonlocal stage
        stage=name
        with args.log.with_suffix(".startup.jsonl").open("a",encoding="utf-8") as trace:
            print(json.dumps(dict(stage=name,time=datetime.now().isoformat(),revision=PC_REVISION)),file=trace)
    def approve(prompt):
        startup("awaiting_MOVE")
        if input(prompt).strip()!="MOVE":
            startup("cancelled")
            print("MOVE not confirmed. No motion requested.",flush=True)
            return False
        startup("MOVE_confirmed")
        return True
    try:
        torch.set_num_threads(1)
        print("PC control revision:",PC_REVISION,flush=True)
        if args.live:
            startup("live_lock")
            with live_lock():
                startup("loading_models")
                print("Checking Actor, Observer and planner before MOVE...",flush=True)
                models=load_control_models(args)
                startup("models_ready")
                print(f"Models ready. Motion time limit: {args.seconds:g} seconds." if args.seconds
                      else "Models ready. No session time limit.",flush=True)
                prompt="Verify clear test area and reachable stop switch. Stand is automatic on Wi-Fi. Type MOVE: "
                if args.host:
                    startup("link_preflight")
                    key = read_key()
                    if os.environ.get("KKWAK_ASYNC_UDP","1") != "0":
                        from .async_wifi import AsyncWifi
                        device=AsyncWifi(connect(args.host),key)
                        print("UDP transport: async-worker (single in-flight SET, ACK commit)",flush=True)
                    else:
                        print("UDP transport: synchronous",flush=True)
                        device=Wifi(connect(args.host),key)
                    try:
                        if args.host:
                            preflight_end=control_now(time)+args.recovery_timeout if args.seconds else math.inf
                            attempts=0
                            while True:
                                try:
                                    client=KkwakControllerClient(controller_url="http://"+args.host,robot_host=args.host,direct=True,expected_id=str(args.robot_id),timeout_seconds=.65)
                                    diag,status=probe_recovery_link(device,client,args.robot_id,attempts=1)
                                    break
                                except (WifiNoResponse,KkwakConnectionError) as exc:
                                    if (isinstance(exc,KkwakConnectionError) and not str(exc).startswith("controller request failed:")) or control_now(time)>=preflight_end: raise
                                    attempts+=1
                                    if attempts%3==0:
                                        try_relocate(args,device)
                                    print(f"Waiting stopped for startup link: {exc}",flush=True)
                                    try: device.reconnect(args.host)
                                    except OSError: pass
                                    time.sleep(min(4., .4*attempts))
                            print(f"Signed DIAG verified | firmware {status.get('fw')} | boot {diag['bootId']} | PCA {status.get('pcaReady')}",flush=True)
                            if status.get('pcaReady') is not True or status.get('observerActive') is not False or status.get('motionRunning') is not False or status.get('currentCommand') != '':
                                raise RecoveryBlocked('Robot not idle/ready; no motion enabled.')
                        if args.auto_resume_camera or args.auto_resume_link: print("MOVE also authorizes bounded verified recovery; keep clear and supervise. Ctrl+C or physical stop cancels.",flush=True)
                        preview_start(args)
                        if approve(prompt):
                            if args.buffered_camera:
                                from .camera_channel import BufferedCamera
                                with BufferedCamera(args.state) as source:
                                    args.state=source
                                    result=drive(args,device,models=models)
                            else:result=drive(args,device,models=models)
                            if result: raise SystemExit(result)
                    finally: device.close()
                else:
                    from .usb_session import open_usb, preflight, prepare_stand
                    from .camera_channel import BufferedCamera
                    startup("usb_preflight")
                    with open_usb(args.port) as stream:
                        device=USB(stream)
                        print(f"USB serial: {args.port} | 115200 baud | no Wi-Fi fallback",flush=True)
                        preflight(device,args.robot_id,require_idle=True)
                        preview_start(args)
                        if not approve("Verify clear test area, cable slack and reachable servo power switch. USB Stand + live motion; camera reacquisition resumes automatically. Type MOVE: "): return
                        preflight(device,args.robot_id,require_idle=True)
                        device.initial_stats=device.stats()
                        # Stand, fresh camera replan, and ARM all use this same open serial port.
                        try:
                            if args.buffered_camera:
                                with BufferedCamera(args.state) as source:
                                    args.state=source
                                    prepare_stand(args,device,models[2])
                                    result=drive(args,device,models=models)
                            else:
                                prepare_stand(args,device,models[2])
                                result=drive(args,device,models=models)
                        finally:
                            # Also covers failures before drive() establishes its own finally.
                            try: device.halt()
                            except OSError as exc: print(f"USB HALT unconfirmed: {exc}. Use physical servo power switch.",flush=True)
                        if result: raise SystemExit(result)
        else:
            print("SHADOW mode. No servo commands will be transmitted.",flush=True)
            drive(args)
    except (Exception,KeyboardInterrupt) as exc:
        import traceback
        if args.log.is_file():stage="controller"
        print(f"Session ended ({stage}): {exc or type(exc).__name__}",flush=True)
        try:
            failure=args.log.with_suffix(".failure.json")
            failure.write_text(json.dumps({"reason":str(exc),"type":type(exc).__name__,"time":datetime.now().isoformat(),
                "stage":stage,"traceback":traceback.format_exc()},ensure_ascii=False),encoding="utf-8")
            print("Failure details:",failure,flush=True)
        except OSError as error:
            print("Cannot write failure details:",error,flush=True)
        raise SystemExit(2) from exc
    finally:
        print("Log:",args.log if args.log.is_file() else args.log.with_suffix(".startup.jsonl"),flush=True)


if __name__=="__main__":
    from .timing import precise_timer
    with precise_timer():
        main()
