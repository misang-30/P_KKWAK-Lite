"""Compatibility import; implementation lives in kkwak_core.mg90s_v6."""
import sys
from kkwak_core import mg90s_v6 as _implementation
from kkwak_core.mg90s_v6 import *
sys.modules[__name__] = _implementation
