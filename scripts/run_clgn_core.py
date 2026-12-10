"""Simulate the four-block CLGN, including stage/count/label and stall/reset checks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from clgn.regression import main
if __name__ == '__main__': main()
