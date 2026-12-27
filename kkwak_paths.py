"""Project paths shared by standalone demos and the control process."""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config/runtime.json").read_text(encoding="utf8"))
PAIR = ROOT / CONFIG["model_pair"]
for folder in ("3_Observer", "4_MotionController", "5_Communication"):
    path = str(ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)
