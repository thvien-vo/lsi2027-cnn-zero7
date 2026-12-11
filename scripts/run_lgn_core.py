"""L02 - cocotb test of rtl/l02/lgn_core.v (generated) against python/l02_golden.py.
Usage: python scripts/run_lgn_core.py [--quick] [--mutate B:K:I] [--json NET.json] [--tm S]
  --quick : 4 images instead of 50
  --mutate: build a copy of the core with one gate changed; the test must FAIL (mutation check)
  --json  : test the core generated from another exported network (default rtl/mem/l02/lgn.json
            with rtl/l02/lgn_core.v)
  --tm    : time-multiplexing factor for the generated core (default: the network's share)
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
nvec = 4 if "--quick" in sys.argv else 50
def opt(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


mut, js, tm = opt("--mutate"), opt("--json"), opt("--tm")
build = root / "reports" / ("sim_lgn_core_mut" if mut else "sim_lgn_core")
build.mkdir(parents=True, exist_ok=True)
core = root / "rtl" / "l02" / "lgn_core.v"
if mut or js or tm:
    core = build / ("lgn_core_mut.v" if mut else "lgn_core_gen.v")
    cmd = [sys.executable, str(root / "python" / "l02_gen_rtl.py"), "--out", str(core)]
    cmd += ["--mutate", mut] if mut else []
    cmd += ["--json", js] if js else []
    cmd += ["--tm", tm] if tm else []
    subprocess.run(cmd, check=True)
if js:
    os.environ["L02_JSON"] = str(Path(js).resolve())
os.environ.update(NVEC=str(nvec))
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / "line_buffer.v", root / "rtl" / "window3x3.v",
                      root / "rtl" / "l02" / "orpool2.v", root / "rtl" / "l02" / "pad1.v", core],
             hdl_toplevel="lgn_core", build_dir=build, always=True, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="lgn_core", test_module="test_lgn_core", test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
tag = (" MUTATED " + mut if mut else "") + (" json=" + js if js else "") + (" tm=" + tm if tm else "")
print(f"RESULT lgn_core images={nvec}{tag}: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
