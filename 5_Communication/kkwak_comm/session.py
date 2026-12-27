"""One synchronous OBS1 session. The runtime owns camera freshness and pacing."""
import json
import math
import re
import time
from pathlib import Path

from .core.command_contract import NEUTRAL, limit_angles, negotiate_step, valid_step
from .core.link_preflight import probe_recovery_link
from .usb.transport import USB
from .usb.usb_session import choose_port, open_usb, preflight
from .wifi.real_robot import KkwakControllerClient
from .wifi.wifi_key import local_ip, read_key
from .wifi.wifi_transport import Wifi, connect as open_udp


class Communication:
    def __init__(self, mode, port=None, host=None, key=None, timeout=.06, *,
                 baud=115200, udp=42120, robot_id=None):
        self.mode = str(mode).lower().replace("-", "")
        if self.mode not in ("usb", "wifi"):
            raise ValueError("Choose USB or Wi-Fi")
        if not 0 < timeout <= .08:
            raise ValueError("Expected timeout in (0, .08] seconds")
        if self.mode == "usb":
            if baud != 115200 or not port:
                raise ValueError("USB requires a port such as COM3 and 115200 baud")
            self.port = choose_port(port)
        else:
            if udp != 42120:
                raise ValueError("Studio firmware uses UDP 42120")
            self.host = local_ip(host or "192.168.4.1")
        if robot_id is not None and not re.fullmatch("[0-9a-fA-F]{4}", robot_id):
            raise ValueError("Expected a four-digit hexadecimal robot ID")
        self.robot_id = robot_id.upper() if robot_id else None
        self.key, self.timeout = key, timeout
        self.device = None
        self.armed = self._pending = self._ended = False
        self.previous = NEUTRAL.copy()

    @classmethod
    def from_config(cls, path, **options):
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        link = cfg.get("communication", cfg)
        if not isinstance(link, dict) or "mode" not in link:
            raise ValueError("Save communication settings in 0_GUI or supply --mode")
        fields = {k: link[k] for k in ("mode","port","host","baud","udp") if k in link}
        return cls(**{**fields, **options})

    def connect(self):
        if self.device is not None or self._ended:
            raise RuntimeError("Use a new Communication instance for a new session")
        if self.mode == "usb":
            self.device = USB(open_usb(self.port), timeout=self.timeout)
        else:
            key = read_key() if self.key is None else self.key
            if not isinstance(key, bytes) or len(key) != 32:
                raise ValueError("Expected a 32-byte Wi-Fi key")
            self.device = Wifi(open_udp(self.host), key, timeout=self.timeout)
        return self

    def get_status(self):
        if self.device is None or self._pending or self._ended:
            raise RuntimeError("Status requires a connected, idle session")
        dev = self.device
        if self.mode == "usb":
            pca, stand, active = dev.check()
            return dict(pcaReady=pca, standReady=stand, observerActive=active,
                        supportsAckQuery=dev.supports_ack_query, maxStep=dev.max_step)
        return KkwakControllerClient("http://"+self.host, direct=True,
                                     expected_id=self.robot_id, timeout_seconds=1).status()

    def verify(self):
        if not self.robot_id or not self.device or self._pending or self._ended:
            raise RuntimeError("Verification requires an idle link and robot_id")
        if self.mode == "usb":
            pca, stand, active = preflight(self.device, self.robot_id, require_idle=True)
            self.device.initial_stats = self.device.stats()
            return dict(pcaReady=pca, standReady=stand, observerActive=active)
        client = KkwakControllerClient("http://"+self.host, direct=True,
                                       expected_id=self.robot_id, timeout_seconds=1)
        diag, status = probe_recovery_link(self.device, client, self.robot_id)
        return {**status, "signedDiag": diag}

    def arm(self, *, confirm=False, camera_valid=None):
        """camera_valid returns an absolute perf_counter deadline on each call."""
        if confirm is not True or not callable(camera_valid):
            raise RuntimeError("Explicit confirmation and a live camera gate required")
        def gate():
            deadline = camera_valid()
            if type(deadline) is not float or not math.isfinite(deadline) or deadline <= time.perf_counter():
                raise RuntimeError("Missing or expired camera deadline")
            return deadline
        status = self.verify()
        if (status.get("pcaReady") is not True or status.get("observerActive") is not False
                or status.get("motionRunning", False) is not False or status.get("observerHolding", False)):
            raise RuntimeError("Robot not idle or PCA unavailable")
        gate()
        self._pending = True
        try:
            self.device.arm(gate)
            self.armed = True
        except BaseException:
            self.stop()
            raise

    def send_action(self, action, *, send_before, step=3):
        if not self.armed:
            raise RuntimeError("Session is not armed")
        try:
            if not valid_step(step) or isinstance(step, bool):
                raise ValueError("Expected integer step 0..12")
            if not math.isfinite(send_before) or send_before <= time.perf_counter():
                raise TimeoutError("Camera deadline expired")
            angles = limit_angles(action, self.previous, negotiate_step(step,self.device.max_step))
            self.device.set(angles, send_before=send_before)
            self.previous = angles.copy()
            return angles.tolist()
        except BaseException:
            self.stop()
            raise

    def stop(self):
        self.armed = False
        if self._pending:
            self._ended = True
            self.device.halt()
            self._pending = False

    def disconnect(self):
        dev = self.device
        if dev is not None:
            try:
                self.stop()
            finally:
                self.device = None
                self._ended = True
                (dev.stream if self.mode == "usb" else dev).close()

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.disconnect()
