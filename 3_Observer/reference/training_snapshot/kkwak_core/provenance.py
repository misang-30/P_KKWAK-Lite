"""Stable legacy profile keys, canonical source fingerprints."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]
CANONICAL={"mg90s_v6.json":"mg90s_v6.json","mg90s_v6.py":"mg90s_v6.py","maps_p1_mujoco/hybrid_observer.py":"hybrid_observer.py","maps_p1_mujoco/camera_observer.py":"camera_observer.py"}
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def source_digest(sim_root, name):
    if name in CANONICAL: return digest(ROOT/'kkwak_core'/CANONICAL[name])
    if name=='maps_p1_mujoco/latent_control.py':
        # New sampling must fingerprint the complete actor and plant, not just the compatibility file.
        return hashlib.sha256((digest(sim_root/name)+digest(ROOT/'kkwak_core/latent_control.py')).encode('ascii')).hexdigest()
    return digest(sim_root/name)
