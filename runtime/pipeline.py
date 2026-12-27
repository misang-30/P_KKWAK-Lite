"""Bind an observer history to an independently loaded motion policy."""

from kkwak_observer.camera_observer import Observer
from kkwak_motion.controller import MotionController


class ObserverController:
    def __init__(self, observer, actor, max_age_s=0.24):
        self.observer = Observer(observer, max_age_s=max_age_s)
        self.motion = MotionController(actor)

    def estimate(self, now_s, previous, packet=None):
        return self.observer.estimate(now_s, previous, packet)

    def policy(self, pose, route, index, red):
        return self.motion.predict(self.observer.states, pose, route, index, red)
