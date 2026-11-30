import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
configs = [(5, 5, 8), (7, 6, 24), (15, 15, 128)]
total_fail = 0
for w, h, dw in configs:
    build = root / "reports" / f"sim_window3x3_{w}x{h}_{dw}"
    os.environ.update(W=str(w), H=str(h), DW=str(dw))
    runner = get_runner("icarus")
    runner.build(sources=[root / "rtl" / "line_buffer.v", root / "rtl" / "window3x3.v"],
                 hdl_toplevel="window3x3", build_dir=build, always=True,
                 parameters={"W": w, "H": h, "DW": dw}, timescale=("1ns", "1ps"))
    res = runner.test(hdl_toplevel="window3x3", test_module="test_window3x3",
                      test_dir=str(root / "tb"), build_dir=build)
    r = ET.parse(res).getroot()
    fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
    n = len(r.findall(".//testcase"))
    print(f"RESULT W={w} H={h} DW={dw}: TESTS={n} PASS={n-fails} FAIL={fails}")
    total_fail += fails
sys.exit(1 if total_fail else 0)
