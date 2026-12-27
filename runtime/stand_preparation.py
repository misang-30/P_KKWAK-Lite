"""Automatic stand preparation after the operator has approved motion."""
import time
from kkwak_comm.wifi.real_robot import KkwakConnectionError

class StandCommandUnconfirmed(KkwakConnectionError):
    """Stand may have been queued; never blindly repeat it."""

def request_stand(client, camera_valid=None):
    """Verify target and PCA before sending the existing stand pose once."""
    status = client.status()  # client validates expected robot ID
    if status.get("pcaReady") is not True:
        raise KkwakConnectionError("PCA not ready; check servo power and driver.")
    if camera_valid is not None and not camera_valid():
        raise ValueError("Camera not valid for Stand.")
    try:
        client.stand()
    except KkwakConnectionError as exc:
        raise StandCommandUnconfirmed(f"Stand acknowledgement unconfirmed: {exc}") from exc
    return status

def prepare_official_stand(client, *, timeout=20., poll=.2, camera_valid=None):
    """Wait for official pose queue to finish, not merely the HTTP ACK.
    Actual servo position is not measured by this firmware.
    """
    end = time.monotonic() + timeout
    while True:
        try:
            request_stand(client, camera_valid)
            break
        except StandCommandUnconfirmed:
            # Delivery unknown: do not send Stand again or assume completion.
            raise
        except KkwakConnectionError as exc:
            if not str(exc).startswith("controller request failed:") or time.monotonic() >= end:
                raise
            time.sleep(min(poll, max(0.,end-time.monotonic())))
    last = "stand queued"
    while time.monotonic() < end:
        try:
            status = client.status()
        except KkwakConnectionError as exc:
            if "Unexpected robot ID" in str(exc):
                raise
            last = str(exc)
        else:
            if status.get("pcaReady") is not True:
                raise KkwakConnectionError("PCA fault while preparing Stand.")
            command = status.get("currentCommand")
            if command not in ("", "stand"):
                raise KkwakConnectionError("Unexpected motion during Stand preparation; check robot.")
            if command == "" and status.get("motionStopped") is False:
                return status
            last = f"currentCommand={command!r}, motionStopped={status.get('motionStopped')!r}"
        time.sleep(poll)
    raise KkwakConnectionError(f"Stand completion not confirmed: {last}. No walking command sent; check robot.")
