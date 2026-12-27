"""CLI forwarding for the existing V6 simulator evaluator."""
import sys
from .evaluate_v6 import main
if __name__ == '__main__':
    if len(sys.argv)<2 or sys.argv[1]!='evaluate':
        raise SystemExit('expected evaluate command')
    del sys.argv[1]
    main()
