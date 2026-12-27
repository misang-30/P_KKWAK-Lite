"""Windows Python/venv에서 Tcl/Tk 경로를 현재 프로세스에만 설정한다."""
import os
import sys
from pathlib import Path


def configure_tk_paths(base_prefix=None, platform=None, environ=None):
    env = os.environ if environ is None else environ
    if (sys.platform if platform is None else platform) != 'win32':
        return {}
    base = Path(sys.base_prefix if base_prefix is None else base_prefix)
    result = {}
    for name, pattern, required in [('TCL_LIBRARY', 'tcl*', 'init.tcl'),
                                     ('TK_LIBRARY', 'tk*', 'tk.tcl')]:
        candidates = sorted((base/'tcl').glob(pattern))
        try:
            import _tkinter
            version = _tkinter.TCL_VERSION if name == 'TCL_LIBRARY' else _tkinter.TK_VERSION
            preferred = base/'tcl'/('tcl' + version if name == 'TCL_LIBRARY' else 'tk' + version)
            candidates = [preferred] + [p for p in candidates if p != preferred]
        except ImportError:
            pass
        for folder in candidates:
            if (folder/required).is_file():
                env[name] = str(folder)
                result[name] = str(folder)
                break
    return result
