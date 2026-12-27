"""V4 experiment profile. Bounds are hypotheses unless explicitly labelled log-derived.
No artificial per-command angle cap: physical response is a separate plant model.
"""
from dataclasses import dataclass, asdict
import numpy as np
import os,json
from functools import lru_cache
from pathlib import Path

VERSION = 'v6-mg90s-physics-1'
from mg90s_v6 import H, PROFILE
# Quantile interpolation, not raw observations or fitted distribution.
CONTROL_QUANTILES_MS = (40,47,62,94)
ACK_QUANTILES_MS = (4,16,32,62)
QUANTILES = (0,.5,.95,1.)

@lru_cache(maxsize=8)
def empirical_timing(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    result={}
    for key in ('period_ms','ack_ms'):
        values=np.asarray(data[key],dtype=float)
        if values.ndim!=1 or len(values)<20 or not np.isfinite(values).all() or np.any(values<=0) or np.any(values>=220):
            raise ValueError(f'Invalid empirical timing: {key}')
        result[key]=values
    return result

def timing_sample(rng,key):
    path=os.getenv('KKWAK_TIMING_PROFILE')
    return None if not path else float(rng.choice(empirical_timing(path)[key]))

@dataclass(frozen=True)
class Realism:
    friction: float = .55
    mass_scale: float = 1.
    com_offset_m: tuple = (0.,0.,0.)
    voltage: float = 5.
    speed_deg_s: tuple = (498.5,)*8
    torque_scale: tuple = (1.,)*8
    zero_deg: tuple = (0.,)*8
    backlash_deg: tuple = (0.,)*8
    damping_scale: float = 1.
    cable_force_n: tuple = (0.,0.,0.)
    dropout: float = .01
    burst_start: float = .01
    burst_continue: float = .65
    camera_dropout: float = .02
    camera_burst_start: float = .015
    camera_burst_continue: float = .70
    camera_latency_s: float = .05
    camera_xy_noise_m: float = .002
    camera_yaw_noise_deg: float = 1.
    camera_bias_m: tuple = (0.,0.)
    camera_yaw_bias_deg: float = 0.
    jitter: bool = True
    motor_speed_factor: tuple = (1.,)*8
    motor_torque_factor: tuple = (1.,)*8
    motor_deadband_us: tuple = (1.,)*8
    link_mass_factor: tuple = (1.,)*8
    # Explicit no-network training override; None preserves all historical stress profiles.
    command_delay_s: float | None = None

    def __post_init__(self):
        if self.command_delay_s is not None and (not np.isfinite(self.command_delay_s) or not 0<=self.command_delay_s<.22):
            raise ValueError("command_delay_s")
        for n in ('friction','mass_scale','voltage','damping_scale','dropout','burst_start','burst_continue','camera_dropout','camera_burst_start','camera_burst_continue','camera_latency_s','camera_xy_noise_m','camera_yaw_noise_deg','camera_yaw_bias_deg'):
            if not np.isfinite(getattr(self,n)): raise ValueError(n)
        for n,k in [('speed_deg_s',8),('torque_scale',8),('zero_deg',8),('backlash_deg',8),('com_offset_m',3),('cable_force_n',3),('camera_bias_m',2),('motor_speed_factor',8),('motor_torque_factor',8),('motor_deadband_us',8),('link_mass_factor',8)]:
            a=np.asarray(getattr(self,n),dtype=float)
            if a.shape!=(k,) or not np.isfinite(a).all(): raise ValueError(n)
        if min(*self.motor_speed_factor,*self.motor_torque_factor,*self.link_mass_factor)<=0 or min(self.motor_deadband_us)<0: raise ValueError('v6 motor profile')
        if min(self.speed_deg_s)<=0 or min(self.torque_scale)<=0 or min(self.backlash_deg)<0: raise ValueError('servo profile')
        if self.mass_scale<=0 or self.damping_scale<=0 or self.friction<=0 or self.voltage<=0: raise ValueError('physical profile')
        for n in ('dropout','burst_start','burst_continue','camera_dropout','camera_burst_start','camera_burst_continue'):
            if not 0<=getattr(self,n)<=1: raise ValueError(n)
        if min(self.camera_latency_s,self.camera_xy_noise_m,self.camera_yaw_noise_deg)<0: raise ValueError('camera profile')
    def period(self,rng):
        if not self.jitter: return .04
        value=timing_sample(rng,'period_ms')
        return float(np.interp(rng.random(),QUANTILES,CONTROL_QUANTILES_MS)/1000) if value is None else value/1000
    def arrival(self,rng):
        # Half RTT is only a proxy; ACK includes I2C and processing.
        if self.command_delay_s is not None: return float(self.command_delay_s)
        if not self.jitter: return .012
        value=timing_sample(rng,'ack_ms')
        return float(np.interp(rng.random(),QUANTILES,ACK_QUANTILES_MS)/2000) if value is None else value/2000
    def sample(cls, seed):
        r=np.random.default_rng(seed)
        v=r.uniform(4.5,6.) # supply droop hypothesis, never a real voltage instruction
        speed=498.5*(v/5.)*r.uniform(.60,1.05,8)
        torque=(v/5.)*r.uniform(.65,1.10,8)
        sampled=cls(friction=r.uniform(.30,.85),mass_scale=r.uniform(.85,1.25),
          com_offset_m=tuple(r.uniform(-.006,.006,3)),voltage=v,speed_deg_s=tuple(speed),
          torque_scale=tuple(torque),zero_deg=tuple(r.uniform(-3,3,8)),backlash_deg=tuple(r.uniform(0,2,8)),
          damping_scale=r.uniform(.7,1.5),cable_force_n=tuple([*r.uniform(-.06,.06,2),0.]),
          dropout=r.uniform(0,.03),burst_start=r.uniform(0,.02),
          camera_dropout=r.uniform(0,.05),camera_burst_start=r.uniform(0,.025),
          camera_latency_s=r.uniform(.025,.09),camera_xy_noise_m=r.uniform(.001,.005),
          camera_yaw_noise_deg=r.uniform(.5,3.),camera_bias_m=tuple(r.uniform(-.004,.004,2)),
          camera_yaw_bias_deg=r.uniform(-2,2))
        # Separate RNG avoids changing V5 paired sampling sequence.
        m=np.random.default_rng(seed+92113); r=m.uniform(0.,1.,(8,4)); common=r[:,0]
        lo,hi=H['motor_speed_factor']; speed_factor=lo+(hi-lo)*common
        lo,hi=H['motor_torque_factor']; torque_factor=lo+(hi-lo)*(.65*common+.35*r[:,1])
        sampled=cls(**(sampled.metadata()|dict(motor_speed_factor=tuple(speed_factor),motor_torque_factor=tuple(torque_factor),motor_deadband_us=tuple(1+4*r[:,2]),link_mass_factor=tuple(.9+.2*r[:,3]))))
        path=os.getenv('KKWAK_REALISM_PROFILE')
        if path:
            overrides=json.loads(Path(path).read_text(encoding='utf-8'))
            if not isinstance(overrides,dict): raise ValueError('profile override must be a JSON object')
            sampled=cls(**(sampled.metadata()|overrides))
        return sampled
    sample=classmethod(sample)
    def metadata(self):
        data=asdict(self)
        if self.command_delay_s is None: data.pop("command_delay_s")
        return data

class BurstLoss:
    def __init__(self,rng,base,start,continuation):
        self.rng=rng; self.base=base; self.start=start; self.continuation=continuation; self.bad=False
    def tick(self):
        self.bad=bool(self.rng.random() < (self.continuation if self.bad else self.start))
        return self.bad or bool(self.rng.random()<self.base)

class CameraStream:
    """Causal delivery of sampled XY/yaw, including burst losses and out-of-order delay."""
    def __init__(self,profile,seed):
        self.profile=profile; self.rng=np.random.default_rng(seed); self.pending=[]; self.latest=None; self.next_capture=0.
        self.loss=BurstLoss(self.rng,profile.camera_dropout,profile.camera_burst_start,profile.camera_burst_continue)
        self.captured=0; self.dropped=0
    def update(self,now,pose,*,pose_stamp=None):
        # Sample only when the simulated state is actually available; no future pose leakage.
        p=self.profile
        if now+1e-9>=self.next_capture:
            self.next_capture=now+1/30
            if self.loss.tick(): self.dropped+=1
            else:
                noisy=np.asarray(pose)+self.rng.normal(0,[p.camera_xy_noise_m]*2+[np.deg2rad(p.camera_yaw_noise_deg)])
                noisy+=np.array([*p.camera_bias_m,np.deg2rad(p.camera_yaw_bias_deg)])
                delay=max(.005,p.camera_latency_s+self.rng.normal(0,.012))
                self.pending.append((now+delay,now if pose_stamp is None else min(now,pose_stamp),noisy)); self.captured+=1
        remaining=[]
        for deliver,capture,pose in self.pending:
            if deliver<=now+1e-9:
                if self.latest is None or capture>self.latest[0]: self.latest=(capture,pose)
            else: remaining.append((deliver,capture,pose))
        self.pending=remaining
        return self.latest

def physical_target(target,previous,zero_deg,backlash_deg,lo,hi):
    # Backlash/play is a stateful dead-zone, NOT a command delta cap.
    target=np.clip(np.asarray(target)+np.deg2rad(zero_deg),lo,hi)
    half=np.deg2rad(backlash_deg)/2
    return np.clip(np.clip(previous,target-half,target+half),lo,hi)

def pwm_effective_deg(angle):
    """180-degree default servo profile + PCA9685 register quantization.
    This is a pulse-equivalent angle, not measured shaft angle.
    """
    a=np.clip(np.asarray(angle,dtype=float),10,170)
    us=np.floor(1500+(a-90)*(1000/90)+.5)
    ticks=np.floor((us*25+61)/122)
    return np.clip(90+(ticks*122/25-1500)/(1000/90),10,170)
