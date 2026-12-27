"""Compatibility import; implementation lives in kkwak_core.observed_route."""
import sys
from kkwak_core import observed_route as _implementation
from kkwak_core.observed_route import *
sys.modules[__name__] = _implementation
