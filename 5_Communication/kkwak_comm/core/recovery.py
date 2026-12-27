"""Bounded recovery rules. No motor command is issued by this module."""
import time
import numpy as np

class RecoverableFault(ValueError):
    """A transient runtime fault; recovery must still pass all motion gates."""

class RecoveryBlocked(ValueError):
    """An unsafe or ambiguous condition requires a new operator decision."""

class FreshFrames:
    def __init__(self, after, count=4):
        self.after=after; self.required=count; self.last=after; self.count=0
    def reset(self):
        self.count=0
    def accept(self, stamp):
        if stamp < self.last:
            raise RecoveryBlocked('Camera timestamp regressed during recovery.')
        if stamp > self.last:
            self.last=stamp; self.count+=1
        return self.count>=self.required


RECOVERABLE_STOP_REASONS = frozenset(('WIFI_HALT','WATCHDOG','WIFI_PAUSE'))

def validate_rearm_reason(status):
    """Shared reason gate, also used after verified Stand (not motionStopped)."""
    reason = status.get('observerLastHalt')
    if reason not in RECOVERABLE_STOP_REASONS:
        raise RecoveryBlocked(f'Unexpected stop reason {reason!r}; no automatic rearm.')
    return reason

def validate_recovery_status(baseline, status, diag, halt_confirmed):
    """Require authenticated boot identity and a positively verified stopped robot.
    A missing HALT ACK may only be replaced by a new watchdog trip on the same boot.
    A manual ESTOP, driver fault, reboot, or ambiguous status never permits rearm.
    """
    if baseline.get('bootId') is None or diag['bootId'] != baseline['bootId'] or status.get('bootId') != baseline['bootId']:
        raise RecoveryBlocked('Robot reboot/identity change; inspect robot and explicitly start a new session.')
    if status.get('pcaReady') is not True:
        raise RecoveryBlocked('PCA driver not ready; inspect servo power and hardware.')
    if status.get('observerActive') is not False or status.get('motionRunning') is not False or status.get('currentCommand') != '':
        return False
    if status.get('motionStopped') is not True:
        return False
    reason=validate_rearm_reason(status)
    if diag['i2cBatchFaults'] != baseline.get('i2cBatchFaults'):
        raise RecoveryBlocked('New servo bus fault; no automatic rearm.')
    if halt_confirmed:
        return True
    return reason=='WATCHDOG' and diag['observerWatchdogTrips']>baseline.get('observerWatchdogTrips',diag['observerWatchdogTrips'])


def collect_blue(grid, cell, collected):
    if grid[cell]==4:
        collected.add(tuple(cell))
    return collected


class StandSettle:
    """Measured stable posture AFTER signed Stand completion; no inferred pose."""
    def __init__(self,after):
        self.after=after;self.last=after;self.anchor=None;self.first=None;self.count=0
    def accept(self,stamp,pose):
        pose=np.asarray(pose,dtype=float)
        if stamp<=self.last:return False
        self.last=stamp
        if self.anchor is None or np.linalg.norm(pose[:2]-self.anchor[:2])>.012 or abs((pose[2]-self.anchor[2]+np.pi)%(2*np.pi)-np.pi)>np.deg2rad(12):
            self.anchor=pose.copy();self.first=stamp;self.count=1
        else:self.count+=1
        return self.count>=3 and stamp-self.first>=.080
