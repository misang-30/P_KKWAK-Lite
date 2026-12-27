"""Common high-resolution control clock (Windows QPC), legacy JSON compatibility.

Camera producers retain capture_s for older applications and add capture_qpc_s.
Both timestamps represent the same actual delivered frame; never refresh either.
"""
import math
import os
import time

# On Python 3.11 Windows monotonic may use a coarse GetTickCount64 clock.
# Fixed, conservative conversion for untagged old producers (no invented freshness).
_LEGACY_OFFSET = (time.perf_counter()-time.monotonic()-max(.001,time.get_clock_info('monotonic').resolution)) if os.name=='nt' else 0.

def control_now(clock=time):
    return getattr(clock,'perf_counter',clock.monotonic)()

def camera_stamp(record, clock=time):
    old=float(record['capture_s']); mono=clock.monotonic(); now=control_now(clock)
    if not math.isfinite(old):
        raise ValueError('Camera capture timestamp is nonfinite.')
    if old>mono:
        # Tagged producers use a paired timestamp; tiny offset/quantization may
        # appear in simulator legacy metadata, but never accept a future QPC stamp.
        if 'capture_qpc_s' not in record or old>mono+.025:
            raise ValueError('Camera capture timestamp is invalid or in the future.')
    if 'capture_qpc_s' in record:
        stamp=float(record['capture_qpc_s'])
        if not math.isfinite(stamp) or stamp>now or abs((mono-old)-(now-stamp))>.040:
            raise ValueError('Camera capture clocks disagree or timestamp is in the future.')
        return stamp
    return old+(_LEGACY_OFFSET if clock is time else 0.)
