"""L02 - cocotb test of rtl/l02/top_logic_l02.v: images through SPI with the logic gate network core.

Usage: python scripts/run_top_l02.py [--quick]        (--quick: 2 images instead of 10)
Regenerate rtl/l02/lgn_core.v (python/l02_gen_rtl.py) after every new export first.
clk_rst.v / top_zero7_l02.v (MMCME2_BASE) are not simulated; they are checked with Vivado
(scripts/synth_l02_top.tcl).
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
rtl = root / "rtl"
SRC = [rtl / "l02" / "top_logic_l02.v", rtl / "img_buffer.v", rtl / "spi_frame.v", rtl / "spi_slave.v",
       rtl / "sync2ff.v", rtl / "l02" / "lgn_core.v", rtl / "l02" / "orpool2.v", rtl / "l02" / "pad1.v", rtl / "window3x3.v",
       rtl / "line_buffer.v"]

os.environ.update(NIMG="2" if "--quick" in sys.argv else "10")
build = root / "reports" / "sim_top_l02"
runner = get_runner("icarus")
runner.build(sources=SRC, hdl_toplevel="top_logic_l02", build_dir=build, always=True, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="top_logic_l02", test_module="test_top_l02", test_dir=str(root / "tb"),
                  build_dir=build)
r = ET.parse(res).getroot()
n = len(r.findall(".//testcase"))
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
print(f"RESULT top_logic_l02 images={os.environ['NIMG']}: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
