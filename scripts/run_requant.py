import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
build = root / "reports" / "sim_requant"
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / "requant.v"], hdl_toplevel="requant",
             build_dir=build, always=True, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="requant", test_module="test_requant",
                  test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
print(f"RESULT: TESTS={n} PASS={n-fails} FAIL={fails}")
sys.exit(1 if fails else 0)
