"""CVgame-only resource budget; never modifies the motion safety contract."""
import math
import os
import time
from collections import deque


def env_int(name, default, low, high):
    try:
        return max(low, min(high, int(os.environ.get(name, default))))
    except (ValueError, TypeError):
        return default


def configure_native_environment():
    # This process only. Do this before importing numpy / OpenCV.
    n = env_int("KKWAK_CV_BLAS_THREADS", 1, 1, 4)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = str(n)


def configure_opencv(cv):
    count = os.cpu_count() or 2
    n = env_int("KKWAK_CV_THREADS", 2 if count >= 6 else 1, 1, min(8, count))
    cv.setNumThreads(n)
    return cv.getNumThreads()


def frame_delay_ms(start, now, fps=30, minimum_ms=4):
    # Start-to-start budget, with an explicit scheduler yield even after overruns.
    return max(minimum_ms, int(math.ceil(1000.0 / fps - max(0., now-start)*1000.)))


class FrameProfile:
    def __init__(self):
        self.last = time.perf_counter()
        self.cpu = time.process_time()
        self.samples = deque(maxlen=300)
        self.count = 0

    def add(self, frame_ms, processing_ms):
        self.samples.append((frame_ms, processing_ms))
        self.count += 1
        now = time.perf_counter()
        elapsed = now-self.last
        if elapsed < 5.0:
            return None
        cpu = time.process_time()
        ordered = sorted(v[1] for v in self.samples)
        p95 = ordered[max(0, math.ceil(.95*len(ordered))-1)]
        message = (f"CVgame profile: {self.count/elapsed:.1f} FPS | "
                   f"process CPU {(cpu-self.cpu)/elapsed*100:.1f}% of one logical core | "
                   f"processing P95 {p95:.1f} ms")
        self.last, self.cpu, self.count = now, cpu, 0
        self.samples.clear()
        return message
