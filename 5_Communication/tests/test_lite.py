import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from kkwak_comm import Communication
from kkwak_comm.wifi.async_wifi import AsyncWifi
from test_observer_wifi import Robot, KEY
from test_usb_session import FakeSerial


class LiteTests(unittest.TestCase):
    def test_gui(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"config.json"
            for mode, expected in [("USB", "usb"), ("Wi-Fi", "wifi")]:
                path.write_text(json.dumps({"communication":dict(mode=mode,port="COM7",
                                    baud=115200,host="192.168.4.1",udp=42120)}))
                self.assertEqual(Communication.from_config(path).mode, expected)

    def test_reject_incompatible_config(self):
        with self.assertRaises(ValueError):
            Communication("USB",port="COM5",baud=9600)
        with self.assertRaises(ValueError):
            Communication("Wi-Fi",udp=8000)

    def test_no_implicit_motion(self):
        stream = FakeSerial()
        stream.close = lambda: None
        with patch("kkwak_comm.session.open_usb", return_value=stream):
            with Communication("usb",port="COM7") as session:
                self.assertTrue(session.get_status()["pcaReady"])
                with self.assertRaises(RuntimeError):
                    session.arm(confirm=True)
                with self.assertRaises(RuntimeError):
                    session.send_action([0]*8,send_before=0)
        self.assertEqual(stream.writes, [b"OBS1 INFO\n"])

    def test_async(self):
        robot = Robot()
        self.addCleanup(robot.close)
        device = AsyncWifi(robot.client,KEY)
        self.addCleanup(device.close)
        self.assertEqual(device.check(), (True,True))
        self.assertEqual(len(robot.commands),1)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"action.json"
            path.write_text(json.dumps({"normalized_action":[0]*8}))
            data = subprocess.check_output([sys.executable,str(Path(__file__).resolve().parents[1]/"main.py"),
                                            "--action",str(path)], cwd=folder)
            self.assertEqual(json.loads(data),dict(sent=False,target_deg=[135,45,45,135,170,10,10,170]))
