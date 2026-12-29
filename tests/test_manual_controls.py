import queue
import time
import unittest
from unittest.mock import Mock, patch

from runtime import manual


class ManualTests(unittest.TestCase):
    def setUp(self):
        self.inputs = queue.Queue()
        patcher = patch.object(manual.operator_input, "answers", self.inputs)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.status = dict(bootId=1, pcaReady=True, observerActive=False,
                           goWatch=False, motionStopped=True, currentCommand="")
        self.client = Mock()
        self.client.status.return_value = self.status

    def send(self, key):
        self.inputs.put(f"KEY {key} {time.monotonic()}")

    def run_session(self):
        manual.run_manual(self.client, self.status, lambda _: True)

    def test_release(self):
        for key, direction in manual.DIRECTIONS.items():
            self.send(key)
            self.client.walk.side_effect = lambda *_: self.send("Idle")
            self.client.emergency_stop.side_effect = lambda: self.inputs.put("end")
            with self.assertRaises(ValueError):
                self.run_session()
            self.client.walk.assert_called_once_with(direction, manual.TTL_MS)
            self.client.emergency_stop.assert_called_once()
            self.client.reset_mock()

    def test_cancel(self):
        manual.run_manual(self.client, self.status, lambda _: False)
        self.client.walk.assert_not_called()

    def test_stale_input(self):
        self.inputs.put("KEY Up 0")
        with self.assertRaises(RuntimeError):
            self.run_session()
        self.client.walk.assert_not_called()

    def test_failed_request_stops(self):
        self.send("Left")
        self.client.walk.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.run_session()
        self.client.emergency_stop.assert_called_once()

    def test_missing_watchdog(self):
        del self.status["goWatch"]
        with self.assertRaises(RuntimeError):
            self.run_session()
        self.client.walk.assert_not_called()
