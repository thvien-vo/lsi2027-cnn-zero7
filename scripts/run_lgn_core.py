"""L02 four-block CLGN regression; --quick limits to four fixtures.

Uses the independent stage/count/label, stall/reset and mutation harness;
the old three-block cocotb test is retained in Git history.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from clgn.regression import main
if __name__=='__main__':
    if '--quick' in sys.argv:
        sys.argv.remove('--quick');sys.argv.extend(['--limit','4'])
    main()
