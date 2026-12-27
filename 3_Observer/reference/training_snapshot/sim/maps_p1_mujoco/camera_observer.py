"""Compatibility import; shared implementation is kkwak_core.camera_observer."""
import sys
from kkwak_core import camera_observer as _implementation
from kkwak_core.camera_observer import *
sys.modules[__name__] = _implementation
