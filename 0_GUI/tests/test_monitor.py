import base64
import importlib.util
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

spec = importlib.util.spec_from_file_location("monitor", Path(__file__).resolve().parents[1] / "monitor.py")
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class MonitorTests(unittest.TestCase):
    def test_expired_or_future_frame_is_not_live(self):
        data = dict(source="camera", capture_status="ok", capture_s=12)
        self.assertEqual(monitor.status(data, 12.1), "CAMERA")
        self.assertEqual(monitor.status(data, 14), "수신 지연")
        self.assertEqual(monitor.status(data, 10), "수신 지연")

    def test_demo_and_stop(self):
        data = dict(source="demo", capture_status="ok")
        self.assertIn("DEMO", monitor.status(data, 999))
        data["capture_status"] = "stopped"
        self.assertEqual(monitor.status(data, 999), "입력 중지")

    def test_read_only_snapshot(self):
        with TemporaryDirectory() as folder:
            buf = io.BytesIO()
            Image.new("RGB", (40,30)).save(buf, format="JPEG")
            msg = dict(schema="kkwak-vision-v1", capture_status="ok", grid_shape=[1,1],
                       matrix=[[1]], jpeg=base64.b64encode(buf.getvalue()).decode())
            path = Path(folder) / "monitor.json"
            path.write_text(json.dumps(msg), encoding="utf8")
            data, frame = monitor.read_snapshot(path.parent)
            self.assertEqual(frame.size, (40,30))
            self.assertNotIn("jpeg", data)
            self.assertEqual(json.loads(path.read_text(encoding="utf8")), msg)
