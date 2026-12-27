import unittest
from unittest.mock import patch
from runtime.selftest import Fixture
from runtime.safety import get_camera
from runtime.operator_input import cancelled, StopRequested
from runtime.model_pair import verify_pair
from kkwak_paths import PAIR
from kkwak_comm.core.recovery import RecoverableFault


class Guards(unittest.TestCase):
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
