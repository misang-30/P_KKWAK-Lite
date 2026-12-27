"""Shared command contract; physical speed is an engineering hypothesis, not a measurement."""
import numpy as np
NEUTRAL=np.array([135,45,45,135,170,10,10,170],dtype=np.int64)
SCALE=np.array([50]*4+[48]*4,dtype=np.int64)
PERIOD_S=.04
PWM_S=.020
WATCHDOG_S=.220
LEGACY_STEP=3
DEFAULT_STEP=0 # direct target; zero means no per-command delta clipping
V2_STEP=8
FIRMWARE_MAX_STEP=12
SERVO_RATE_DEG_S=float(np.rad2deg(8.7)) # original simulator internal response; not measured hardware speed
DROP_PROB=.01 # hypothetical post-retry dropout
CAPABILITY="DUP1DIRECT"
V2_CAPABILITY="DUP1S12"

def negotiate_step(requested, supported):
    """0 denotes direct mode; positive values are optional legacy/diagnostic limits."""
    if requested == 0: return supported
    if supported == 0: return requested
    return min(requested,supported)

def valid_step(step):
    return isinstance(step,(int,np.integer)) and 0<=step<=FIRMWARE_MAX_STEP

def step_label(step):
    return "direct (no delta cap)" if step==0 else f"{step} deg/command"

def limit_angles(action, previous, step=DEFAULT_STEP):
    action=np.asarray(action,dtype=float)
    previous=np.asarray(previous)
    if action.shape!=(8,) or previous.shape!=(8,) or not np.isfinite(action).all() or not np.isfinite(previous).all():
        raise ValueError("Expected 8 finite targets and previous commands")
    if not valid_step(step):
        raise ValueError("Invalid step limit")
    if np.any(previous<10) or np.any(previous>170) or np.any(previous!=np.rint(previous)):
        raise ValueError("Invalid previous command")
    target=np.clip(np.rint(NEUTRAL+SCALE*np.clip(action,-1,1)),10,170)
    return (target if step==0 else np.clip(target,previous-step,previous+step)).astype(np.int64)

def normalized(angles):
    return (np.asarray(angles)-NEUTRAL)/SCALE

def torch_limit(action,previous,neutral,scale,step=DEFAULT_STEP):
    target=(neutral+scale*action.clamp(-1,1)).round().clamp(10,170)
    if not valid_step(step): raise ValueError("Invalid step limit")
    return target if step==0 else target.maximum(previous-step).minimum(previous+step)
