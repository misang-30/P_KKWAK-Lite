"""Only a persistent, measured game-cell entry is a map violation."""
import math
import numpy as np


class RedMonitor:
    def __init__(self):
        self.start = self.last = None
        self.transient = self.violations = 0
        self.confirmed = False
        self.duration = 0.

    def update(self, stamp, inside):
        if not math.isfinite(stamp) or self.last is not None and stamp < self.last:
            raise ValueError("Capture clock regressed")
        if stamp == self.last:
            return None
        event = None
        if self.last is not None and stamp - self.last > .18:
            if self.start is not None:
                event = "red_observation_gap"
            self.start = None
        self.last = stamp
        if not inside:
            if self.start is not None:
                event = "red_exit" if self.confirmed else "red_transient"
                self.transient += int(not self.confirmed)
            self.start = None
            self.duration = 0.
            self.confirmed = False
            return event
        if self.start is None:
            self.start = stamp
            self.confirmed = False
            self.duration = 0.
            return "red_entry"
        self.duration = stamp - self.start
        if not self.confirmed and self.duration >= 1.:
            self.confirmed = True
            self.violations += 1
            return "red_violation"
        return None


def passage(route, index, estimate, measured, pitch, red):
    """A measured/estimated visit and clear next segment. Goal uses the precision gate."""
    target = np.asarray(route[index])
    points = np.asarray([measured[:2], estimate[:2]])
    if index == len(route)-1:
        d, e = np.linalg.norm(points-target,axis=1)
        return d < .035 and e < .065
    half = np.asarray(pitch)*.5
    if np.any(np.abs(points-target) >= half - .009):
        return False
    if len(red):
        # Segment vs expanded red boxes, both positions must have a clear exit.
        direction = np.asarray(route[index+1])-points
        offset = np.asarray(red)[None,:,:]-points[:,None,:]
        delta = direction[:,None,:]
        parallel = np.abs(delta)<1e-10
        extent = half+.008
        safe_delta = np.where(parallel,1.,delta)
        a,b = (offset-extent)/safe_delta,(offset+extent)/safe_delta
        near = np.where(parallel,-np.inf,np.minimum(a,b)).max(axis=2)
        far = np.where(parallel,np.inf,np.maximum(a,b)).min(axis=2)
        outside = (parallel & (np.abs(offset)>extent)).any(axis=2)
        if np.any(~outside & (np.maximum(0,near)<=np.minimum(1,far))):
            return False
    return True


def avoid_stalled_step(grid, path, failed, yaw):
    """Try a white-cell detour to the same target, preserving bonus order."""
    if len(path)<2 or path[1]!=failed:
        return path
    from collections import deque
    start,target=path[:2]
    # Search only local alternatives, in order of alignment to measured heading.
    directions=[(-1,0),(0,1),(1,0),(0,-1)]
    directions.sort(key=lambda d:d[0]*math.sin(yaw)-d[1]*math.cos(yaw))
    queue=deque([[start]]); seen={start}
    while queue:
        trail=queue.popleft()
        if len(trail)>5:continue
        r,c=trail[-1]
        for dr,dc in directions:
            q=(r+dr,c+dc)
            if len(trail)==1 and q==failed:continue
            if q==target:return trail+path[1:]
            if q in seen or not (0<=q[0]<5 and 0<=q[1]<5) or grid[q]!=2:continue
            seen.add(q)
            queue.append(trail+[q])
    return path
