"""M04.3: cocotb test of rtl/spi_frame.v (spi_slave, sync2ff) against spec section 6 (v5).

Usage: python scripts/run_spi.py [--rtl-dir DIR] [--build NAME]
  --rtl-dir: folder with spi_frame.v, spi_slave.v, sync2ff.v (default rtl/; used for mutants)
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--rtl-dir", default=str(root / "rtl"))
ap.add_argument("--build", default="sim_spi")
args = ap.parse_args()
rtl = Path(args.rtl_dir)
build = root / "reports" / args.build

runner = get_runner("icarus")
runner.build(sources=[rtl / "sync2ff.v", rtl / "spi_slave.v", rtl / "spi_frame.v"], hdl_toplevel="spi_frame",
             build_dir=build, always=True, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="spi_frame", test_module="test_spi", test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
n = len(r.findall(".//testcase"))
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
print(f"RESULT spi_frame ({rtl.name}): TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
