"""M04.1: cocotb test of rtl/maxpool2x2.v for pool1, pool2 and pool3 against tb/vectors.

Usage: python scripts/run_maxpool.py [--quick]      (--quick: 4 vectors instead of 50)
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
nvec = 4 if "--quick" in sys.argv else 50
total_fail = 0
for layer, hw, c in [("pool1", 30, 16), ("pool2", 13, 32), ("pool3", 4, 64)]:
    build = root / "reports" / f"sim_maxpool_{layer}"
    os.environ.update(LAYER=layer, NVEC=str(nvec))
    runner = get_runner("icarus")
    runner.build(sources=[root / "rtl" / "maxpool2x2.v"], hdl_toplevel="maxpool2x2", build_dir=build,
                 always=True, parameters={"W": hw, "H": hw, "C": c}, timescale=("1ns", "1ps"))
    res = runner.test(hdl_toplevel="maxpool2x2", test_module="test_maxpool",
                      test_dir=str(root / "tb"), build_dir=build)
    r = ET.parse(res).getroot()
    fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
    n = len(r.findall(".//testcase"))
    print(f"RESULT {layer} vectors={nvec}: TESTS={n} PASS={n - fails} FAIL={fails}")
    total_fail += fails
sys.exit(1 if total_fail else 0)
