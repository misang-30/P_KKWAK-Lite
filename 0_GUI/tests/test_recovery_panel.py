"""Exercise the GUI/runtime pipe without opening a device."""
import queue
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_panel


class RecoveryPanelTests(unittest.TestCase):
    def setUp(self):
        panel = self.panel = runtime_panel.RuntimePanel.__new__(runtime_panel.RuntimePanel)
        panel.app = Mock(_capture_source=0, config={}, link={
            "mode": "Wi-Fi", "host": "192.168.4.1", "udp": 42120,
            "port": "COM7", "baud": 115200,
        })
        panel.app.reader.locked = True
        panel.mode = "auto"
        panel.child = None
        panel.buttons = []
        panel.model = Mock()
        panel.model.get.return_value = next(iter(runtime_panel.MODEL_PAIRS))
        panel.ident = Mock()
        panel.ident.get.return_value = "2788"
        panel.info = Mock()
        panel.events = queue.Queue()
        panel.manual_ready = panel.stopping = False

    def launch(self, mode):
        with patch.object(runtime_panel.subprocess, "Popen") as popen, patch.object(
            runtime_panel.threading, "Thread"
        ):
            self.panel.start(mode)
            self.panel.child = None
            return popen.call_args.args[0]

    def test_wifi_auto_only(self):
        cmd = self.launch("auto")
        self.assertIn("--auto-recover", cmd)
        self.assertNotIn("--auto-resume-link", cmd)
        self.assertNotIn("--auto-resume-camera", cmd)
        self.assertEqual(cmd[cmd.index("--seconds")+1], "0")
        for mode in ("--check-link", "--shadow", "--live", "manual"):
            self.assertNotIn("--auto-recover", self.launch(mode))

    def test_selected_pair(self):
        for label, folder in runtime_panel.MODEL_PAIRS.items():
            self.panel.model.get.return_value = label
            for mode in ("auto", "--live", "--shadow"):
                cmd = self.launch(mode)
                for name in ("actor", "observer"):
                    self.assertEqual(Path(cmd[cmd.index("--"+name)+1]), folder / (name+".pt"))
        for mode in ("gait", "manual", "--check-link"):
            cmd = self.launch(mode)
            self.assertNotIn("--actor", cmd)
            self.assertNotIn("--observer", cmd)

    def test_usb(self):
        self.panel.app.link["mode"] = "USB"
        for mode in ("auto", "--live", "--check-link"):
            cmd = self.launch(mode)
            self.assertNotIn("--auto-recover", cmd)
            self.assertNotIn("--host", cmd)
            self.assertEqual(cmd[cmd.index("--port")+1], "COM7")

    def test_gait_button(self):
        cmd = self.launch("gait")
        for flag in ("--live", "--managed", "--gait-auto", "--host"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--auto-recover", cmd)
        self.panel.app.link["mode"] = "USB"
        self.panel.start("gait")
        self.assertIsNone(self.panel.child)

    def answer(self, prompt, reply):
        self.panel.child = Mock()
        self.panel.events.put("APPROVAL " + prompt)
        with patch.object(runtime_panel.simpledialog, "askstring", return_value=reply):
            self.panel.poll()
        return self.panel.child.stdin.write.call_args.args[0].strip()

    def test_resume(self):
        self.assertEqual(self.answer("Type RESUME to allow motion again", "RESUME"), "RESUME")

    def test_initial_and_usb_approval(self):
        self.assertEqual(self.answer("Stand is automatic. Type MOVE:", "MOVE"), "MOVE")
        self.assertEqual(self.answer("Type MOVE to resume or STOP to end:", "MOVE"), "MOVE")

    def test_wrong_approval(self):
        self.assertEqual(self.answer("Type RESUME to allow motion again", "MOVE"), "STOP")

    def test_cancel(self):
        self.assertEqual(self.answer("Type RESUME to allow motion again", None), "STOP")
