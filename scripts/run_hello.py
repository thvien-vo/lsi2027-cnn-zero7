import sys
from pathlib import Path
from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
build = root / "reports" / "sim_hello"
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / "hello_counter.v"], hdl_toplevel="hello_counter",
             build_dir=build, always=True, waves=True, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="hello_counter", test_module="test_hello",
                  test_dir=str(root / "tb"), build_dir=build, waves=True)
import xml.etree.ElementTree as ET
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
print(f"RESULT: TESTS={n} PASS={n-fails} FAIL={fails}")
sys.exit(1 if fails else 0)
