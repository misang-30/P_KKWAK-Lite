"""실행 진입점. --demo를 붙이면 카메라 없이 데모를 실행한다."""
from pathlib import Path
import runpy
import socket
import sys
from performance import configure_native_environment
from runtime_support import configure_tk_paths

configure_tk_paths()


def acquire_single_instance(port: int = 47824):
    """Use a localhost listener as a cross-platform single-instance lock."""
    guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        guard.bind(("127.0.0.1", int(port)))
        guard.listen(1)
        return guard
    except OSError:
        guard.close()
        return None


if __name__ == '__main__':
    configure_native_environment()
    instance_guard = acquire_single_instance()
    if instance_guard is None:
        print(
            "CVgame is already running. Reuse the existing window; "
            "two instances cannot share one camera/state.json.",
            file=sys.stderr,
        )
        raise SystemExit(3)
    target = Path(__file__).resolve().parent/'Dashboard'/'main.py'
    sys.argv[0] = str(target)
    try:
        sys.path.insert(0,str(target.parents[2]))
        from real_observer.timing import precise_timer
        with precise_timer():
            runpy.run_path(str(target), run_name='__main__')
    except Exception as exc:
        if 'init.tcl' in str(exc) or 'tk.tcl' in str(exc):
            print('\nTcl/Tk files are missing. Modify/Repair Python and enable Tcl/Tk and IDLE.', file=sys.stderr)
        raise
