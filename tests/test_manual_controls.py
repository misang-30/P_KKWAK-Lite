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

    def test_latest_input_survives_status_check(self):
        self.inputs.put("KEY Left 0")
        self.send("Up")
        self.client.walk.side_effect = ValueError()
        with self.assertRaises(ValueError):
            self.run_session()
        self.client.walk.assert_called_once_with("forward", manual.TTL_MS)

    def test_status_timeout_requires_release_after_confirmed_stop(self):
        self.client.status.side_effect = [self.status, self.status, TimeoutError(),
                                          self.status, self.status, self.status]
        self.client.walk.side_effect = lambda *_: None
        keys = iter(["Up", "Up", "Up", "Idle", "Left", "Idle", "invalid"])
        def receive(timeout):
            clock.return_value += 0.16
            return f"KEY {next(keys)} {clock.return_value}"
        with patch.object(self.inputs, "get", receive), patch.object(self.inputs, "get_nowait", side_effect=queue.Empty), \
                patch.object(manual.time, "monotonic", return_value=0.0) as clock, self.assertRaises(ValueError):
            self.run_session()
        self.assertEqual([c.args[0] for c in self.client.walk.call_args_list], ["forward", "left"])
        self.assertEqual(self.client.emergency_stop.call_count, 2)

    def test_stale_input(self):
        self.inputs.put("KEY Up 0")
        with self.assertRaises(RuntimeError):
            self.run_session()
        self.client.walk.assert_not_called()

    def test_failed_request_stops(self):
        self.send("Left")
        self.client.walk.side_effect = TimeoutError()
        self.client.emergency_stop.side_effect = lambda: self.inputs.put("end")
        with self.assertRaises(ValueError):
            self.run_session()
        self.client.emergency_stop.assert_called_once()
        self.client.walk.assert_called_once()

    def test_wrapped_timeout_then_stop_confirmed(self):
        from urllib.error import URLError
        error = RuntimeError("controller request failed")
        error.__cause__ = URLError(TimeoutError())
        self.client.emergency_stop.side_effect = [error, None]
        self.client.status.side_effect = [error, error, self.status]
        with patch.object(manual.time, "sleep"):
            manual.stop_walk(self.client, 1)
        self.assertEqual(self.client.status.call_count, 3)

    def test_stop_timeout_is_bounded(self):
        self.client.status.side_effect = TimeoutError()
        with patch.object(manual.time, "sleep"), self.assertRaisesRegex(RuntimeError, "unconfirmed"):
            manual.stop_walk(self.client, 1)
        self.assertEqual(self.client.status.call_count, 3)

    def test_held_key_for_one_minute(self):
        moving = dict(self.status, goWatch=True, currentCommand="forward", motionStopped=False)
        self.client.status.side_effect = lambda: moving if self.client.walk.called and not self.client.emergency_stop.called else self.status
        keys = iter(["Up"] * 1000 + ["Idle", "invalid"])
        def receive(timeout):
            clock.return_value += 0.06
            return f"KEY {next(keys)} {clock.return_value}"
        with patch.object(self.inputs, "get", receive), patch.object(self.inputs, "get_nowait", side_effect=queue.Empty), \
                patch.object(manual.time, "monotonic", return_value=0.0) as clock, self.assertRaises(ValueError):
            self.run_session()
        self.assertEqual(self.client.walk.call_count, 334)
        self.client.emergency_stop.assert_called_once()

    def test_missing_watchdog(self):
        del self.status["goWatch"]
        with self.assertRaises(RuntimeError):
            self.run_session()
        self.client.walk.assert_not_called()
