"""Run from the KKWAK_Lite root with python -m runtime."""
import sys
from .system import ROOT

sys.path.insert(0, str(ROOT / "5_Communication"))
from .timing import precise_timer

def main():
    if sys.argv[1:] == ["--self-test"]:
        from .selftest import run
        run()
    else:
        from .drive import main as drive_main
        drive_main()

if __name__ == "__main__":
    with precise_timer():
        main()
