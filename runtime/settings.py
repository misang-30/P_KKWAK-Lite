from kkwak_paths import ROOT, PAIR

ACTOR = PAIR / "actor.pt"
OBSERVER = PAIR / "observer.pt"
PLANNER = ROOT / "2_PathPlanner/models/ppo_policy_v6_universal_unlocked.npz"
STATE = ROOT / "1_Vision/output/observer_state.json"
PC_REVISION = "Lite-modular-255M"
CAMERA_READ_ATTEMPTS = 7
CAMERA_READ_RETRY_S = 0.003
TRACKING_GAP_S = 0.16
# Firmware watchdog remains 220ms. Leave a margin for the next ACK.
LAST_ACK_HOLD_S = 0.17
WIFI_CAMERA_STARTUP_S = 60.0
MIN_SET_BUDGET_S = 0.025
MIN_INFERENCE_BUDGET_S = 0.012
MAX_INFERENCE_RESERVE_S = 0.035
SEND_GUARD_S = 0.005
