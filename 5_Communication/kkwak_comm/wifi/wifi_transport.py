"""Signed single-datagram control on a local Wi-Fi network."""
import hashlib
import hmac
import secrets
import socket
import time
from ..core.control_clock import control_now

from ..usb.transport import NEUTRAL
from ..core.command_contract import CAPABILITY, LEGACY_STEP, DEFAULT_STEP, V2_CAPABILITY, V2_STEP
from .wifi_key import local_ip

PORT = 42120
MAX_PACKET = 176
INFO_ATTEMPTS = 10
INFO_TIMEOUT = 1.0
HALT_ATTEMPTS = 3


class WifiNoResponse(TimeoutError):
    """No matching authenticated response arrived within the allotted time."""


def signed(key, direction, payload):
    body = payload.encode("ascii")
    tag = hmac.new(key, b"OBS1WIFI_V1/"+direction+b"/"+body, hashlib.sha256).hexdigest()
    return tag.encode("ascii")+b" "+body


class Wifi:
    def __init__(self, connection, key, timeout=.080):
        self.socket = connection
        self.key = key
        self.timeout = timeout
        self.sequence = 0
        self.challenge = None
        self.arm_attempt = False
        self.info_attempts = 0
        self.supports_set_retry = False
        self.max_step = LEGACY_STEP
        self.set_retries = 0
        self.ack_jitter_s = .006
        self.set_rtt_s = .028  # conservative first ACK window; not a deadline extension
        self.token = secrets.randbelow(2**31-1)+1
        self.rx_late = self.rx_bad_auth = self.rx_unmatched = self.tx_datagrams = 0

    def request(self, command, expected, prefix=False, timeout=None, *, send_before=None, receive_only=False, hard_deadline=None):
        wait = self.timeout if timeout is None else timeout
        deadline = time.perf_counter()+wait
        hard_deadline = deadline if hard_deadline is None else hard_deadline
        deadline = min(deadline, hard_deadline)
        error = f"Wi-Fi no response on {command.split()[0]} (UDP {PORT})."
        if wait <= 0: raise WifiNoResponse(error)
        self.socket.settimeout(wait)
        if not receive_only:
            payload = signed(self.key, b"req", command)
            # Capture age limits each transmission, not passive receipt of an ACK.
            if send_before is not None and control_now() >= send_before:
                raise WifiNoResponse("No remaining safe SET time")
            try:
                self.socket.send(payload)
                self.tx_datagrams += 1
            except OSError as exc:
                raise WifiNoResponse(error) from exc
        while time.perf_counter()<deadline:
            self.socket.settimeout(max(.0001, deadline-time.perf_counter()))
            try:
                data = self.socket.recv(MAX_PACKET+1)
            except OSError as exc:
                raise WifiNoResponse(error) from exc
            # The retry slice is only a retransmission timer, not the
            # absolute ACK deadline. A valid response may win a scheduling race.
            if time.perf_counter() >= hard_deadline:
                self.rx_late += 1
                raise WifiNoResponse(error)
            if len(data)>MAX_PACKET:
                continue
            try:
                _, payload = data.split(b" ", 1)
                payload = payload.decode("ascii")
            except (ValueError, UnicodeError):
                continue
            if not hmac.compare_digest(data, signed(self.key, b"resp", payload)):
                self.rx_bad_auth += 1
                continue
            if payload=="ERR RADIO_BUSY" and command.startswith("INFO "):
                raise WifiNoResponse("Robot is changing Wi-Fi connection; waiting safely.")
            if payload.startswith("ERR "):
                raise OSError(f"Robot Wi-Fi: {payload}")
            if payload==expected or (prefix and payload.startswith(expected+" ")):
                return payload
            self.rx_unmatched += 1
        raise WifiNoResponse(error)

    def diagnostic(self, robot_id):
        """Authenticated, non-actuating boot/watchdog evidence (firmware service .4)."""
        ident=str(robot_id)
        if len(ident)!=4 or not ident.isascii() or any(c not in "0123456789abcdefABCDEF" for c in ident):
            raise ValueError("Expected four-digit robot ID")
        cookie=secrets.token_hex(8)
        fields=self.request(f"DIAG {ident} {cookie}",f"DIAG {cookie}",prefix=True,timeout=.25).split()
        if len(fields)!=10:
            raise OSError("Invalid authenticated DIAG")
        names=("bootId","uptimeMs","resetCode","wifiDisconnects","wifiLastReason","observerWatchdogTrips","i2cBatchCount","i2cBatchFaults")
        try:
            return dict(zip(names,(int(x,16) for x in fields[2:])))
        except ValueError as exc:
            raise OSError("Invalid authenticated DIAG fields") from exc

    def reconnect(self, host):
        """Discard old socket, challenge, sequence and token. Never re-send old targets."""
        new=connect(host)
        self.socket.close()
        retries,rtt,jitter=self.set_retries,self.set_rtt_s,self.ack_jitter_s
        totals={n:getattr(self,n) for n in ("rx_late","rx_bad_auth","rx_unmatched","tx_datagrams")}
        self.__init__(new,self.key,self.timeout)
        self.set_retries,self.set_rtt_s,self.ack_jitter_s=retries,rtt,jitter
        for name,value in totals.items():setattr(self,name,value)

    def estop(self, robot_id):
        cookie=secrets.token_hex(16)
        return self.request(f"ESTOP {robot_id} {cookie}",f"ESTOPPED {cookie} 1",timeout=.25)

    def close(self):
        self.socket.close()

    def check(self, *, attempts=INFO_ATTEMPTS, timeout=INFO_TIMEOUT):
        self.challenge = None
        for attempt in range(1, attempts+1):
            self.info_attempts = attempt
            cookie = secrets.token_hex(16)
            try:
                response = self.request(f"INFO {cookie}", f"READY {cookie}", prefix=True,
                                        timeout=timeout)
                break
            except WifiNoResponse as exc:
                if attempt == attempts:
                    raise WifiNoResponse(f"Wi-Fi no response on INFO after {attempt} checks (UDP {PORT}).") from exc
                # Let Windows settle if a disconnected peer reported an immediate UDP error.
                time.sleep(.03)
        fields = response.split()
        if len(fields) not in (5, 6):
            raise OSError("Unexpected Wi-Fi observer response.")
        _, _, challenge, pca, stand = fields[:5]
        if len(challenge)!=32 or any(x not in "0123456789abcdef" for x in challenge) or not {pca,stand}<={"0","1"}:
            raise OSError("Unexpected Wi-Fi observer response.")
        self.challenge = challenge
        self.supports_set_retry = fields[5:] in (["DUP1"], [V2_CAPABILITY], [CAPABILITY])
        self.max_step = DEFAULT_STEP if fields[5:] == [CAPABILITY] else (V2_STEP if fields[5:] == [V2_CAPABILITY] else LEGACY_STEP)
        return pca=="1", stand=="1"

    def arm(self, camera_valid=None, *, checked=False):
        if not checked and self.check() != (True, True):
            raise OSError("Firmware needs PCA ready and a completed stand pose.")
        view = camera_valid() if camera_valid is not None else True
        if not view:
            raise OSError("Camera became stale before Wi-Fi arming.")
        cutoff = view if isinstance(view,float) else None
        self.arm_attempt = True
        self.request(f"ARM {self.challenge} {self.token}", f"ARMED {self.challenge} {self.token}", **({"send_before":cutoff} if cutoff is not None else {}))
        view = camera_valid() if camera_valid is not None else True
        if not view:
            raise OSError("Camera became stale during Wi-Fi arming.")
        cutoff = view if isinstance(view,float) else None
        self.set(NEUTRAL,**({"send_before":cutoff} if cutoff is not None else {}))

    def set(self, angles, timeout=None, *, send_before=None):
        seq = self.sequence+1
        header = f"{self.challenge} {self.token} {seq}"
        values = " ".join(str(int(angle)) for angle in angles)
        command = f"SET {header} {values}"
        expected = f"ACK {header}"
        wait = self.timeout if timeout is None else min(.115 if self.supports_set_retry else self.timeout, float(timeout))
        if wait <= 0: raise WifiNoResponse("No remaining safe SET time")
        if send_before is not None and control_now() >= send_before:
            raise WifiNoResponse("No remaining safe SET time")
        self.last_set_started = control_now()
        if self.supports_set_retry:
            deadline = time.perf_counter()+wait
            # The exact same sequence and angles are idempotent on DUP1 firmware.
            # Adaptive ACK waiting limits needless DUP traffic. Keep at least
            # three opportunities with sufficient original-frame budget; no stale sends.
            tries=3 if send_before is not None or wait>=.095 else 2
            if send_before is not None and send_before-control_now()<.025:
                tries=1  # one fresh send, then listen; no premature duplication
            # Allow one late duplicate only on a long, fresh DUP1 window.
            # Do not shorten the first ACK window or move either deadline.
            tail_retry=tries==3 and wait>=.108 and send_before is not None and send_before-control_now()>=.110
            for attempt in range(tries+int(tail_retry)):
                remaining=deadline-time.perf_counter()
                if remaining<=0: raise WifiNoResponse("No remaining safe SET time")
                # DUP1 is idempotent. Spend the early part of a fresh-frame
                # window on loss recovery, leaving the remaining budget for ACK.
                # Reserve two retry opportunities, allowing a longer first
                # round on jittery links. Short frames keep the original split.
                target=max(.026,min(.054,self.set_rtt_s+4*self.ack_jitter_s))
                # The optional tail attempt has attempt == tries. Only split
                # the budget while regular retry slots remain. The final regular
                # or tail attempt uses the remaining original deadline budget.
                if attempt < tries-1:
                    share=remaining/(tries-attempt)
                    if attempt==0 and tries==3 and remaining>=.100:
                        share=remaining-.056
                    allot=min(target,share)
                else:
                    allot=remaining
                if attempt==tries-1 and tail_retry:
                    if remaining>=.032 and send_before-control_now()>=.025:
                        allot=remaining-.014
                    else:tail_retry=False
                if send_before is not None and attempt<tries-1:
                    # Leave a share of the fresh window for the last send too.
                    # Dividing only by the number of retries left allowed two
                    # Windows wake-up delays to consume the entire window.
                    fresh_left=send_before-control_now()
                    if fresh_left>0:
                        fresh_share=(fresh_left-.006)/(tries-attempt)
                        if attempt==0 and tries==3 and fresh_left>=.100:
                            fresh_share=fresh_left-.048
                        allot=min(allot,max(.004,fresh_share))
                # If the observation has expired, listen for the already-sent
                # authenticated ACK, but never issue a stale SET/retry.
                if send_before is not None and control_now() >= send_before:
                    if attempt == 0:
                        raise WifiNoResponse("No remaining safe SET time")
                    self.request(command,expected,timeout=remaining,receive_only=True,hard_deadline=deadline)
                    break
                try:
                    sent_at=time.perf_counter()
                    self.request(command,expected,timeout=allot,hard_deadline=deadline,**({"send_before":send_before} if send_before is not None else {}))
                    if attempt==0:
                        sample=time.perf_counter()-sent_at
                        self.ack_jitter_s=.8*self.ack_jitter_s+.2*min(.040,abs(sample-self.set_rtt_s))
                        self.set_rtt_s=.85*self.set_rtt_s+.15*max(.005,min(.080,sample))
                    break
                except WifiNoResponse:
                    if attempt==0:
                        # Ambiguous ACK after a retry cannot be an RTT sample.
                        self.ack_jitter_s=min(.025,self.ack_jitter_s+.008)
                    if attempt>=tries-1+int(tail_retry): raise
                    if send_before is None or control_now()<send_before:
                        self.set_retries+=1
        else:
            self.request(command,expected,timeout=wait,**({"send_before":send_before} if send_before is not None else {}))
        self.sequence = seq

    def pause_recovery(self):
        """Signed non-renewable recovery hold; not a safety-stop replacement."""
        if not self.arm_attempt or self.challenge is None:
            return None
        return self.request(f"PAUSE {self.challenge} {self.token}", f"PAUSED {self.challenge} {self.token}")

    def confirm_recovery_stop(self):
        """One authenticated HALT using the original session identity. No new SET.

        Firmware permits a duplicate HALT for an already stopped old token.
        Do not call after reconnect/INFO has replaced that identity.
        The caller must still check stop reason, boot, PCA and pose.
        """
        if not self.arm_attempt or self.challenge is None:
            return None
        return self.request(f"HALT {self.challenge} {self.token}",
                            f"HALTED {self.challenge} {self.token}",timeout=.10)

    def halt(self):
        if not self.arm_attempt:
            return None
        for attempt in range(HALT_ATTEMPTS):
            try:
                return self.request(f"HALT {self.challenge} {self.token}",
                                    f"HALTED {self.challenge} {self.token}")
            except WifiNoResponse:
                if attempt == HALT_ATTEMPTS-1:
                    raise


def connect(host):
    connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        connection.connect((local_ip(host), PORT))
        return connection
    except (OSError, ValueError):
        connection.close()
        raise
