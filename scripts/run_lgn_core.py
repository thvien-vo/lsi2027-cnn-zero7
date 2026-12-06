"""L02 - cocotb test of rtl/l02/lgn_core.v (generated) against python/l02_golden.py.
Usage: python scripts/run_lgn_core.py [--quick] [--mutate B:K:I]
  --quick : 4 images instead of 50
  --mutate: build a copy of the core with one gate changed; the test must FAIL (mutation check)
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
nvec = 4 if "--quick" in sys.argv else 50
mut = sys.argv[sys.argv.index("--mutate") + 1] if "--mutate" in sys.argv else None
build = root / "reports" / ("sim_lgn_core_mut" if mut else "sim_lgn_core")
build.mkdir(parents=True, exist_ok=True)
core = root / "rtl" / "l02" / "lgn_core.v"
if mut:
    core = build / "lgn_core_mut.v"
    subprocess.run([sys.executable, str(root / "python" / "l02_gen_rtl.py"), "--out", str(core),
                    "--mutate", mut], check=True)
os.environ.update(NVEC=str(nvec))
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / "line_buffer.v", root / "rtl" / "window3x3.v",
                      root / "rtl" / "l02" / "orpool2.v", core],
             hdl_toplevel="lgn_core", build_dir=build, always=True, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="lgn_core", test_module="test_lgn_core", test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
print(f"RESULT lgn_core images={nvec}{' MUTATED ' + mut if mut else ''}: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
