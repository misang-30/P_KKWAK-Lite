"""USB CDC transport: one outstanding motion command, matched ACKs, fail closed."""
import secrets
import time

import numpy as np

from ..core.command_contract import NEUTRAL, SCALE, limit_angles, normalized, CAPABILITY, LEGACY_STEP, DEFAULT_STEP


class USBTimeout(OSError):
    pass


class USB:
    def __init__(self, stream, timeout=.125):
        self.stream = stream
        self.timeout = timeout
        self.partial = b""
        self.token = secrets.randbelow(2**31-1)+1
        self.sequence = 0
        self.max_step = LEGACY_STEP
        self.last_set_started = None
        self.last_reply_ms = None
        self.rx_late = 0
        self.motion_failed = False
        self.halt_confirmed = False
        self.supports_ack_query = False
        self.ack_queries = 0
        self.last_set_write_ms = None
        self.last_set_elapsed_ms = None
        self.last_set_rx_bytes = 0
        self.last_set_query = False
        self.initial_stats = None

    def request(self, command, expected, *, timeout=None, send_before=None, prefix=False):
        op = command.split()[0]
        packet = (f"OBS1 {command}\n").encode("ascii")
        start = time.perf_counter()
        if send_before is not None and start >= send_before:
            raise USBTimeout(f"USB safe send deadline expired on {op}.")
        budget = self.timeout if timeout is None else timeout
        if budget <= 0:
            raise USBTimeout(f"USB no remaining reply budget on {op}.")
        deadline = start + budget  # Includes write time; high-resolution Windows QPC.
        is_set = op == "SET"
        if is_set:
            self.last_set_write_ms = None
            self.last_set_elapsed_ms = None
            self.last_set_rx_bytes = 0
            self.last_set_query = False
        if self.stream.write(packet) != len(packet):
            raise OSError("Incomplete USB write.")
        if is_set: self.last_set_write_ms = (time.perf_counter()-start)*1000
        while time.perf_counter() < deadline:
            # Parse already buffered lines first. A reply can span reads.
            while b"\n" in self.partial:
                line, self.partial = self.partial.split(b"\n", 1)
                answer = line.rstrip(b"\r").decode("ascii", errors="replace")
                if answer == expected or ((prefix or expected == "OBS1 READY ") and answer.startswith(expected)):
                    self.last_reply_ms = (time.perf_counter()-start)*1000
                    if is_set: self.last_set_elapsed_ms = self.last_reply_ms
                    if time.perf_counter() > deadline:
                        raise USBTimeout(f"USB late reply on {op} ({self.last_reply_ms:.1f} ms).")
                    return answer
                parts = answer.split()
                if len(parts) == 4 and parts[:2] == ["OBS1", "ACK"] and parts[2].isdigit() and parts[3].isdigit():
                    # During HALT a delayed SET ACK is not a HALT reply. Never
                    # advance the motion sequence using it. During motion only
                    # a known older ACK from this session may be ignored.
                    if op == "HALT" or (int(parts[2]) == self.token and int(parts[3]) <= self.sequence + int(op == "USBSTAT" and self.halt_confirmed)):
                        self.rx_late += 1
                        continue
                if answer.startswith("OBS1 "):
                    # A watchdog/reject notice can precede the explicit HALT ACK.
                    # HALTED 0 is a driver failure, not proof of power-off.
                    if op == "HALT" and parts[1:2] in (["WATCHDOG"], ["REJECTED"], ["DRIVER_FAULT"], ["MANUAL_STOP"]):
                        continue
                    raise OSError(f"Firmware: {answer}")
            if len(self.partial) > 512:
                raise OSError("Unexpected USB traffic.")
            now = time.perf_counter()
            # One read-only confirmation query. Do not replay SET, renew TTL,
            # extend the deadline, or send after a known camera cutoff.
            if (is_set and self.supports_ack_query and not self.last_set_query
                    and now-start >= .035 and deadline-now >= .045
                    and (send_before is None or now < send_before)):
                token, seq = command.split()[1:3]
                query = f"OBS1 ACKQ {token} {seq}\n".encode("ascii")
                self.last_set_query = True
                self.ack_queries += 1
                if self.stream.write(query) != len(query):
                    raise OSError("Incomplete USB ACK query.")
            chunk = self.stream.read(max(1, min(256, self.stream.in_waiting)))
            if is_set: self.last_set_rx_bytes += len(chunk)
            self.partial += chunk
        if is_set: self.last_set_elapsed_ms = (time.perf_counter()-start)*1000
        raise USBTimeout(f"USB reply timed out on {op} (budget {budget*1000:.0f} ms; confirmed seq {self.sequence}).")

    def check(self):
        response = self.request("INFO", "OBS1 READY ").split()
        if len(response) not in (5,6) or any(value not in ("0","1") for value in response[2:5]):
            raise OSError("Unexpected firmware status.")
        self.supports_ack_query = response[5:] == ["DUP1DIRECTUSB"]
        self.max_step = DEFAULT_STEP if self.supports_ack_query or response[5:] == [CAPABILITY] else LEGACY_STEP
        return tuple(value == "1" for value in response[2:5])

    def stats(self):
        if not self.supports_ack_query: return None
        fields = ("boot_id", "i2c_hz", "batch_count", "batch_faults", "batch_last_us", "batch_max_us",
                  "ack_queries", "ack_misses", "ack_short_writes", "ack_last_us", "ack_max_us", "watchdog_trips")
        parts = self.request("USBSTAT", "OBS1 USBSTAT ", prefix=True, timeout=.25).split()[2:]
        if len(parts) != len(fields) or any(not x.isdigit() for x in parts):
            raise OSError("Malformed USB diagnostic response.")
        return dict(zip(fields, map(int, parts)))

    def timing(self):
        return dict(late_ack_count=self.rx_late, reply_ms=self.last_set_elapsed_ms,
                    write_ms=self.last_set_write_ms, rx_bytes=self.last_set_rx_bytes,
                    query_sent=self.last_set_query, query_count=self.ack_queries)

    def arm(self, camera_valid=None):
        if self.motion_failed or self.halt_confirmed:
            raise OSError("USB session ended; new MOVE required.")
        if self.check() != (True, True, False):
            raise OSError("Firmware needs PCA ready and a completed stand pose.")
        try:
            arm_started = time.perf_counter()
            self.request(f"ARM {self.token}",f"OBS1 ARMED {self.token}")
            cutoff = None
            if camera_valid is not None:
                valid = camera_valid()
                if not valid:
                    raise OSError("Camera became stale during USB arming.")
                if not isinstance(valid, bool):
                    cutoff = float(valid)
            self.set(NEUTRAL, timeout=min(self.timeout, arm_started+.165-time.perf_counter()), send_before=cutoff)
        except BaseException:
            self.motion_failed = True
            raise

    def set(self, angles, *, timeout=None, send_before=None):
        if self.motion_failed or self.halt_confirmed:
            raise OSError("USB motion session ended; new MOVE required.")
        new_seq = self.sequence+1
        values = " ".join(str(int(angle)) for angle in angles)
        self.last_set_started = time.perf_counter()
        try:
            self.request(f"SET {self.token} {new_seq} {values}",f"OBS1 ACK {self.token} {new_seq}",timeout=timeout,send_before=send_before)
        except BaseException:
            # Firmware requires the next sequence, not a replay. Delivery is
            # uncertain; never resend SET or advance sequence after failure.
            self.motion_failed = True
            raise
        self.sequence = new_seq

    def halt(self):
        self.motion_failed = True
        if self.halt_confirmed:
            return "OBS1 HALTED 1"
        # HALT is idempotent and never enables motion; bounded retry only on timeout.
        for attempt in range(2):
            try:
                reply = self.request("HALT", "OBS1 HALTED 1", timeout=.20)
                self.halt_confirmed = True
                return reply
            except USBTimeout:
                if attempt: raise
