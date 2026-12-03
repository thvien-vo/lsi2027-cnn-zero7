"""M04.2 - cocotb test of rtl/fc_argmax.v (pool3 -> logits, label) against tb/vectors.
Usage: python scripts/run_fc_argmax.py"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
mem = root / "rtl" / "mem"
build = root / "reports" / "sim_fc_argmax"
os.environ.update(NVEC="50")
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / "fc_argmax.v"], hdl_toplevel="fc_argmax", build_dir=build, always=True,
             parameters={"WFILE": f'"{(mem / "fc_w.mem").as_posix()}"', "BFILE": f'"{(mem / "fc_b.mem").as_posix()}"'},
             timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="fc_argmax", test_module="test_fc_argmax", test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
print(f"RESULT fc_argmax vectors=50: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
