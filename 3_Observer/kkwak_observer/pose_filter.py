"""Causal adaptive low-pass / diagonal Kalman pose filter. No synthetic capture timestamps."""
from collections import deque
import math
import numpy as np

def wrap(a):
    return (a+math.pi)%(2*math.pi)-math.pi

class PoseFilter:
    def __init__(self):
        self.history=deque(maxlen=5); self.stamp=None; self.pose=None; self.var=None; self.velocity=np.zeros(3)
        self.base=np.array([.004**2,.004**2,.035**2])
    def update(self, stamp, pose):
        pose=np.asarray(pose,dtype=float)
        if not np.isfinite(pose).all() or not math.isfinite(stamp): raise ValueError('Nonfinite pose')
        if self.stamp is not None and stamp<self.stamp: raise ValueError('Pose filter time regressed')
        if stamp==self.stamp:return self.pose.copy()
        if self.stamp is None or stamp-self.stamp>.25:
            self.history.clear();self.pose=pose.copy();self.var=self.base.copy();self.velocity[:]=0
        else:
            dt=stamp-self.stamp
            last=self.history[-1][1];delta=pose-last;delta[2]=wrap(delta[2]);self.velocity=.5*self.velocity+.5*np.clip(delta/dt,[-.5,-.5,-5],[.5,.5,5])
            pred=self.pose+self.velocity*dt;pred[2]=wrap(pred[2]);innovation=pose-pred;innovation[2]=wrap(innovation[2])
            # Large innovation increases process uncertainty rather than hiding motion.
            q=self.base*(1+min(4.,dt/.04))+ .25*innovation**2
            prior=self.var+q;gain=np.clip(prior/(prior+self.base),.65,.95)
            self.pose=pred+gain*innovation;self.pose[2]=wrap(self.pose[2]);self.var=(1-gain)**2*prior+gain**2*self.base
        self.stamp=stamp;self.history.append((stamp,pose.copy()));return self.pose.copy()
    def fuse(self, estimate, age, quality, initial=False):
        # The marker is measured at capture time. Project it to the inference time.
        age = max(0.,min(.18, float(age)))
        anchor = self.pose + self.velocity * age
        residual = estimate - anchor
        residual[2] = wrap(residual[2])
        confidence = quality.get("confidence", .8) if isinstance(quality, dict) else .8
        if not isinstance(confidence, (float, int)) or not math.isfinite(confidence):
            confidence = .5
        noise = self.var/max(.1, min(1.,confidence)) + (age*np.array([.10,.10,.8]))**2
        prior = np.array([.010,.010,.085])**2
        gain = np.ones(3) if initial else np.clip(prior/(prior+noise),.12,.85)
        fused = estimate - gain*residual
        fused[2] = wrap(fused[2])
        return fused, float(np.linalg.norm(residual[:2])), np.sqrt(noise).tolist()

    def coast(self, now):
        if self.stamp is None:return None
        age=max(0.,now-self.stamp);a=np.stack([p for _,p in self.history]);mean=a.mean(axis=0);mean[2]=math.atan2(np.sin(a[:,2]).mean(),np.cos(a[:,2]).mean())
        # Average is retained for telemetry; bounded velocity extrapolation is separate.
        pred=self.pose+self.velocity*min(age,.18);pred[2]=wrap(pred[2]);std=np.sqrt(self.var+np.array([.18,.18,1.5])**2*age**2)
        return dict(source='predicted_not_measured',last_measured_s=self.stamp,age_s=age,mean_pose=mean.tolist(),predicted_pose=pred.tolist(),std=std.tolist())
