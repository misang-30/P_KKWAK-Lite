"""Read-only compatibility gate for authenticated recovery. Never relax safety on legacy firmware."""
import re
import time
from ..wifi.wifi_transport import WifiNoResponse
from ..core.recovery import RecoveryBlocked
from ..wifi.real_robot import KkwakConnectionError

MIN_RECOVERY_FW = (2026,12,9,4)
TARGET_FW = '2026.12.12.2'

def check_recovery_firmware(status):
    fw=status.get('fw')
    if status.get('observerWatchdogMs') == 0 or fw == '2026.12.12.1':
        raise RecoveryBlocked('Direct-control watchdog disabled; install verified 2026.12.12.2 firmware before Actor motion. No motion enabled.')
    if fw is not None:
        match=re.fullmatch(r'(\d+)\.(\d+)\.(\d+)\.(\d+)',str(fw))
        if not match or tuple(map(int,match.groups())) < MIN_RECOVERY_FW:
            raise RecoveryBlocked(f'Firmware {fw} lacks required recovery DIAG support. Build menu 6 and update to {TARGET_FW} (USB service 12/2 recommended), then run menu 3. No motion enabled.')
    if type(status.get('bootId')) is not int or status['bootId'] < 0:
        raise RecoveryBlocked(f'Firmware {fw or "unknown"} lacks boot identity; update to {TARGET_FW}. No motion enabled.')
    if status.get('observerWifi') is False:
        raise RecoveryBlocked('Signed Observer Wi-Fi unavailable. Check matching pairing key and firmware; no motion enabled.')


def probe_recovery_link(device, client, robot_id, attempts=3):
    """Check HTTP identity before DIAG; retry only read-only requests, never motion."""
    last=None
    for i in range(attempts):
        try:
            status=client.status()
        except KkwakConnectionError as exc:
            if "Unexpected robot ID" in str(exc): raise RecoveryBlocked(str(exc)) from exc
            if not str(exc).startswith("controller request failed:"): raise
            last=exc
            if i+1<attempts:
                time.sleep(.08); continue
            raise
        check_recovery_firmware(status)
        try:
            diag=device.diagnostic(robot_id)
        except WifiNoResponse as exc:
            last=exc
            if i+1<attempts:
                time.sleep(.08)
                continue
            raise WifiNoResponse(f'Recovery DIAG not responding after {attempts} read-only checks. Check firmware version, pairing key and UDP 42120; no new motion authorized.') from exc
        if diag.get('bootId') != status['bootId']:
            raise RecoveryBlocked('Authenticated DIAG and HTTP boot identity disagree. No motion enabled.')
        return diag,status
    raise last
