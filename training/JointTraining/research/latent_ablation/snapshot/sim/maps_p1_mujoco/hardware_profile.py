"""Nominal PWM and command-link model, shared with batched training."""
from dataclasses import dataclass
import numpy as np
from command_contract import *
from .realism import BurstLoss

@dataclass
class Command:
    requested: np.ndarray
    accepted: np.ndarray
    apply_at: float
    lost: bool
    disabled: bool
    duration: float = PERIOD_S

class HardwareLink:
    def __init__(self, seed=0, drop_prob=DROP_PROB, step=DEFAULT_STEP, realism=None):
        if not 0<=drop_prob<=1 or not valid_step(step):
            raise ValueError("Invalid link profile")
        self.rng=np.random.default_rng(seed)
        self.drop_prob=drop_prob
        self.step=step
        self.realism=realism
        self.reset()
    def reset(self):
        # Represents successful ARM and neutral ACK, prior to simulation start.
        self.angles=NEUTRAL.copy()
        self.last_accept=0.
        self.disabled=False
        self.time=0.
        p=self.realism
        self.loss=None if p is None else BurstLoss(self.rng,p.dropout,p.burst_start,p.burst_continue)
    def tick(self,action,*,drop=None):
        now=self.time
        target=limit_angles(action,self.angles,self.step)
        p=self.realism
        duration=PERIOD_S if p is None else p.period(self.rng)
        lost=bool((self.rng.random()<self.drop_prob if self.loss is None else self.loss.tick()) if drop is None else drop)
        delay=.012 if p is None else p.arrival(self.rng)
        arrival=now+delay
        apply=PWM_S if p is None else delay+self.rng.uniform(0,PWM_S)
        if arrival-self.last_accept>=WATCHDOG_S-1e-9: self.disabled=True
        if not lost and not self.disabled:
            self.angles=target
            self.last_accept=arrival
        if now+duration-self.last_accept>=WATCHDOG_S-1e-9: self.disabled=True
        self.time=now+duration
        return Command(target,self.angles.copy(),apply,lost,self.disabled,duration)
