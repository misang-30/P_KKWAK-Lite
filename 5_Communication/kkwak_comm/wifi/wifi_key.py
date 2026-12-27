"""Keep the PC and firmware paired with a key generated on the user's own PC."""
import hashlib
from ipaddress import IPv4Address
from pathlib import Path
import re
import os

KEY = Path(__file__).resolve().parents[2] / ".observer_secrets/wifi_key.hex"
def local_ip(value):
    ip = IPv4Address(value)
    if not ip.is_private or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        raise ValueError("Use the robot's local IPv4 address.")
    return str(ip)


def read_key(path=KEY):
    value = os.environ.get("KKWAK_WIFI_KEY") if path == KEY else None
    if value is None:
        value = path.read_text(encoding="ascii")
    value = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Invalid Observer Wi-Fi key: {path}")
    return bytes.fromhex(value)


def fingerprint(key):
    return hashlib.sha256(key).hexdigest()[:16]


