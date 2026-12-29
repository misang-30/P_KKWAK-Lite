import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from runtime import gait_auto as gait
from runtime.settings import PLANNER


class GaitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.args = SimpleNamespace(planner=PLANNER, state=None, pitch_x=.14, pitch_y=.14,
                                    max_age=.18, seconds=180, log=Path(folder.name)/"steps")
        self.status = dict(bootId=1, pcaReady=True, observerActive=False, goWatch=False,
                           motionStopped=True, motionRunning=False, currentCommand="")
        self.client = Mock()
        self.client.status.return_value = self.status
        self.grid = np.ones((5, 5), dtype=int)
        self.grid[2, 2:5] = [2, 4, 3]
        self.x = 0.
        self.clock = 0.

    def frame(self, *_):
        self.clock += .01
        packet = SimpleNamespace(x_m=self.x, y_m=0., yaw_rad=0., capture_s=self.clock)
        return packet, self.grid, {"state": {}}

    def session(self, approve=True):
        with patch.object(gait, "get_camera", self.frame), patch.object(gait, "time") as clock:
            clock.perf_counter.side_effect = lambda: self.clock
            gait.run_gait(self.args, self.client, self.status, lambda _: approve)

    def test_route_and_stop(self):
        def move(direction, ttl):
            self.assertEqual((direction, ttl), ("forward", 300))
            self.x += .04
        self.client.walk.side_effect = move
        self.session()
        self.assertAlmostEqual(self.x, .28)
        self.assertEqual(self.client.emergency_stop.call_count, 7)

    def test_map_change_during_motion(self):
        self.client.walk.side_effect = lambda *_: self.grid.fill(1)
        with self.assertRaisesRegex(RuntimeError, "맵"):
            self.session()
        self.client.emergency_stop.assert_called_once()

    def test_no_replay(self):
        self.client.walk.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.session()
        self.client.walk.assert_called_once()
        self.client.emergency_stop.assert_called_once()

    def test_cancel(self):
        self.session(False)
        self.client.walk.assert_not_called()

    def test_heading(self):
        for yaw, expected in [(0, "Up"), (math.pi, "Down"), (math.pi/2, "Right"), (-math.pi/2, "Left")]:
            self.assertEqual(gait.steering(np.array([0, 0, yaw]), np.array([1, 0])), expected)
