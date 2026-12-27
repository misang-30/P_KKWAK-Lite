"""Compatibility import; implementation lives in kkwak_core.command_contract."""
import sys
from kkwak_core import command_contract as _implementation
from kkwak_core.command_contract import *
sys.modules[__name__] = _implementation
