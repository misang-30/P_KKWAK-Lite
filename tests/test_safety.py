import unittest
from unittest.mock import patch
from runtime.selftest import Fixture
from runtime.safety import get_camera
from runtime.operator_input import cancelled, StopRequested
from runtime.model_pair import verify_pair
from kkwak_paths import PAIR
from kkwak_comm.core.recovery import RecoverableFault


class Guards(unittest.TestCase):
    def test_first_red_frame_ends_game_without_recovery(self):
        from runtime.faults import RedCellGameOver
        f = Fixture()
        f.grid[4][2] = 2
        get_camera(f, (.14, .14), .18)
        f.grid[4][2] = 1
        with self.assertRaises(RedCellGameOver) as event:
            get_camera(f, (.14, .14), .18)
        self.assertEqual(event.exception.cell, (4, 2))
        self.assertNotIsInstance(event.exception, RecoverableFault)

    def test_stalled_usb_requires_halt_and_approval(self):
        import numpy as np
        from unittest.mock import Mock
        from runtime.faults import WaypointTimeout
        from runtime.planner import RouteTracker, PolicyV6
        from runtime.settings import PLANNER
        from kkwak_comm.usb import usb_recovery
        grid = np.full((5,5), 2)
        grid[2,3] = 3
        pose = np.zeros(3)
        tracker = RouteTracker(PolicyV6.load(PLANNER), grid, pose, (.14,.14))
        tracker.advance(pose, pose, grid, 0.)
        with self.assertRaises(WaypointTimeout) as fault:
            tracker.advance(pose, pose, grid, 10.)
        dev = Mock(halt_confirmed=True)
        dev.halt.return_value = 'OBS1 HALTED 1'
        approve = Mock(return_value='STOP')
        with patch.object(usb_recovery, 'wait_for_camera', return_value=True):
            self.assertFalse(usb_recovery.resume_stopped_usb(
                Mock(), dev, None, grid, 20., fault.exception, Mock(), Mock(),
                lambda: 11., gates=None, approve=approve))
        dev.halt.assert_called_once()
        self.assertIn(fault.exception.detail, approve.call_args.args[0])
        dev.arm.assert_not_called()

    def test_camera(self):
        f = Fixture()
        for changes in [
            dict(map_locked=False),
            dict(capture_status="stopped"),
            dict(homography_status="missing"),
            dict(capture_s=0, capture_qpc_s=0),
        ]:
            with patch.object(
                f, "read_record", return_value={**f.read_record(), **changes}
            ):
                with self.assertRaises((ValueError, RecoverableFault)):
                    get_camera(f, (0.14, 0.14), 0.18)

    def test_stop(self):
        cancelled.set()
        self.addCleanup(cancelled.clear)
        with self.assertRaises(StopRequested):
            get_camera(Fixture(), (0.14, 0.14), 0.18)

    def test_pair(self):
        with patch("runtime.model_pair.digest", return_value="incorrect"):
            with self.assertRaises(ValueError):
                verify_pair(PAIR)
