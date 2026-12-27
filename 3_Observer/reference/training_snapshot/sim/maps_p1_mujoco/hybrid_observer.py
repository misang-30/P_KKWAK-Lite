"""Compatibility import; shared implementation is kkwak_core.hybrid_observer."""
import sys
from kkwak_core import hybrid_observer as _implementation
from kkwak_core.hybrid_observer import *
sys.modules[__name__] = _implementation
