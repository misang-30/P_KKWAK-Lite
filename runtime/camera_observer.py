"""Causal camera/command observer for the frozen 38-state Kkwak actor."""
from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .latent_control import DT, HISTORY, OBS, scene_tokens, wrap

WINDOW = 12
INPUT_SIZE = 15
POSE_SCALE = np.array([.10, .10, 1.], dtype=np.float32)
SCHEMA = "kkwak-camera-pose-observer-v1"
HYBRID_SCHEMA = "kkwak-camera-physics-residual-v6"
ACTION_SLICE = slice(25, 33)
CONTACT_SLICE = slice(33, 37)


@dataclass(frozen=True)
class PosePacket:
    capture_s: float
    x_m: float
    y_m: float
    yaw_rad: float


@dataclass(frozen=True)
class ObserverInput:
    sequence: np.ndarray
    anchor: np.ndarray
    extrapolation: np.ndarray
    age_s: float


class CameraHistory:
    """Accept latest *delivered* detections, with a common monotonic time base."""

    def __init__(self):
        self.packets = deque(maxlen=4)
        self.rows = deque(maxlen=WINDOW)
        self.last_tick = None

    def update(self, now_s, previous_action, packet=None):
        previous = np.asarray(previous_action, dtype=np.float32)
        if (not np.isfinite(now_s) or previous.shape != (8,)
                or not np.isfinite(previous).all() or np.max(np.abs(previous)) > 1.00001):
            raise ValueError("Expected a finite timestamp and 8 applied commands in [-1,1].")
        if self.last_tick is not None and now_s <= self.last_tick:
            raise ValueError("Control timestamps must increase.")
        fresh = False
        if packet is not None:
            pose = np.array([packet.x_m, packet.y_m, packet.yaw_rad], dtype=np.float32)
            if not np.isfinite(pose).all() or not np.isfinite(packet.capture_s) or packet.capture_s > now_s + 1e-7:
                raise ValueError("Pose timestamps must be finite and no later than delivery.")
            if not self.packets or packet.capture_s > self.packets[-1][0]:
                self.packets.append((packet.capture_s, pose))
                fresh = True
        self.last_tick = now_s
        if not self.packets:
            return None
        capture_s, anchor = self.packets[-1]
        age = max(now_s - capture_s, 0.)
        spacing = DT if not self.rows else now_s - self.rows[-1][0]
        self.rows.append((now_s, anchor, age, fresh, spacing, previous.copy()))
        sequence = np.zeros((WINDOW, INPUT_SIZE), dtype=np.float32)
        for slot, (_, pose, old_age, new_pose, elapsed, action) in enumerate(
                self.rows, start=WINDOW - len(self.rows)):
            relative = relative_pose(pose, anchor)
            sequence[slot, :7] = (*relative[:2], np.sin(relative[2]), np.cos(relative[2]),
                                   min(old_age / .20, 3.), float(new_pose), min(elapsed / DT, 4.))
            sequence[slot, 7:] = action
        extrapolation = np.zeros(3, dtype=np.float32)
        if len(self.packets) > 1:
            t = np.asarray([p[0] - capture_s for p in self.packets])
            positions = np.stack([relative_pose(p[1], anchor) for p in self.packets])
            centered = t - t.mean()
            velocity = centered @ positions / (centered @ centered + 1e-9)
            limits = np.array([4.5, 4.5, 7.])
            extrapolation[:] = np.clip(velocity, -limits, limits) * min(age, .24)
        return ObserverInput(sequence, anchor.copy(), extrapolation, age)


def relative_pose(pose, anchor):
    """World XY/yaw to relative coordinates of the last delivered observation."""
    cosine, sine = np.cos(anchor[2]), np.sin(anchor[2])
    dx, dy = pose[:2] - anchor[:2]
    return np.asarray([cosine * dx + sine * dy, -sine * dx + cosine * dy,
                       wrap(pose[2] - anchor[2])], dtype=np.float32) / POSE_SCALE


def world_pose(offset, anchor):
    cosine, sine = np.cos(anchor[2]), np.sin(anchor[2])
    dx, dy, delta = offset * POSE_SCALE
    return np.asarray([anchor[0] + cosine * dx - sine * dy,
                       anchor[1] + sine * dx + cosine * dy,
                       wrap(anchor[2] + delta)])


def camera_scene(pose, route, index, red):
    targets = route[index:index + 4]
    tangents = targets - route[index-1:index-1+len(targets)]
    heading = np.arctan2(tangents[:, 1], tangents[:, 0])
    heading = pose[2] + np.clip(wrap(heading - pose[2]), -.70, .70)
    return scene_tokens(pose, np.column_stack((targets, heading)), red)


class CameraObserver(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.width = width
        self.input_layer = nn.Sequential(nn.Linear(INPUT_SIZE, 64), nn.SiLU())
        self.gru = nn.GRU(64, width, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(width+3, 96), nn.SiLU())
        self.state_head = nn.Linear(96, 30)
        self.pose_head = nn.Linear(96, 3)

    def forward(self, sequence, extrapolation):
        encoded, _ = self.gru(self.input_layer(sequence))
        features = self.trunk(torch.cat((encoded[:, -1], extrapolation), dim=-1))
        pred = self.state_head(features)
        action = sequence[:, -1, 7:]
        # Copy the known previous command. The estimated angles are a separate channel.
        state = torch.cat((pred[:, :8] + action, pred[:, 8:22],
                           pred[:, 22:25] + action.new_tensor([0., 0., -1.]),
                           action, pred[:, 25:29].sigmoid(), pred[:, 29:] + 1.), dim=-1)
        offset = extrapolation + self.pose_head(features)
        return state, offset, pred[:, 25:29]


class HybridCameraObserver(CameraObserver):
    def __init__(self,width=96,mode="hybrid"):
        super().__init__(width)
        from .hybrid_observer import PhysicsResidual
        self.residual=PhysicsResidual()
        self.mode=mode
        self.last_logvar=None

    def forward(self,sequence,extrapolation):
        from .hybrid_observer import joint_prior
        state,offset,contact=super().forward(sequence,extrapolation)
        with torch.no_grad(): prior=joint_prior(sequence)
        joints,logvar=self.residual(prior,state,extrapolation)
        self.last_logvar=logvar
        if self.mode=="physics": joints=prior
        return torch.cat((joints,state[:,16:]),-1),offset,contact


def actor_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_observer(path, actor_path, *, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") not in (SCHEMA,HYBRID_SCHEMA):
        raise ValueError("Unsupported observer schema.")
    if checkpoint.get("actor_sha256") != actor_digest(actor_path):
        raise ValueError("Observer was trained for a different Actor checkpoint.")
    model = (HybridCameraObserver if checkpoint["schema"]==HYBRID_SCHEMA else CameraObserver)(checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


class ObserverController:
    """Camera packet to simulated policy action. This class does no hardware I/O."""

    def __init__(self, observer, actor, max_age_s=.24):
        self.observer, self.actor = observer, actor
        self.max_age_s = max_age_s
        self.history = CameraHistory()
        self.states = deque(maxlen=HISTORY)
        self.device = next(observer.parameters()).device

    @torch.inference_mode()
    def estimate(self, now_s, prev_action, packet=None):
        sample = self.history.update(now_s, prev_action, packet)
        if sample is None or sample.age_s > self.max_age_s + 1e-7:
            self.states.clear()
            return None
        states, offsets, _ = self.observer(
            torch.as_tensor(sample.sequence[None], device=self.device),
            torch.as_tensor(sample.extrapolation[None], device=self.device),
        )
        state = states[0].cpu().numpy()
        pose = world_pose(offsets[0].cpu().numpy(), sample.anchor)
        if state.shape != (OBS,) or not np.isfinite(state).all() or not np.isfinite(pose).all():
            self.states.clear()
            return None
        if not self.states:
            self.states.extend([state] * HISTORY)
        else:
            self.states.append(state)
        return pose, state, sample.age_s

    @torch.inference_mode()
    def policy(self, pose, route, index, red):
        scene = camera_scene(pose, route, index, red)
        history = torch.as_tensor(np.asarray(self.states)[None], device=self.device)
        tokens = torch.as_tensor(scene[None], device=self.device)
        output = self.actor(history, tokens)[0][0]
        if output.shape != (8,) or not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite or malformed Actor output")
        return output.clamp(-1., 1.).cpu().numpy()
