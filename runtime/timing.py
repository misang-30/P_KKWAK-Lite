"""Request 1ms Windows process timer precision; release on exit."""
from contextlib import contextmanager
import os
@contextmanager
def precise_timer():
    winmm = None
    active = False
    if os.name == "nt":
        try:
            import ctypes
            winmm = ctypes.WinDLL("winmm")
            active = winmm.timeBeginPeriod(1) == 0
        except (OSError, AttributeError):
            pass
    try:
        yield
    finally:
        if active:
            winmm.timeEndPeriod(1)
