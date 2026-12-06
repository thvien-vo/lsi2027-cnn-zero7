"""M03.3 - cocotb test of rtl/conv_layer.v against the golden layer outputs in tb/vectors.

Usage: python scripts/run_conv_layer.py [--quick]
  default : deployed CP of each layer on all 50 vectors, plus other CP values on 4 vectors
  --quick : deployed CP of each layer on 4 vectors only
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
mem = root / "rtl" / "mem"
quick = "--quick" in sys.argv
SHAPE = {"conv1": (32, 3, 16), "conv2": (15, 16, 32), "conv3": (6, 32, 64)}
# (layer, CP, number of vectors); the first three are the deployed configuration
configs = [("conv1", 1, 50), ("conv2", 2, 50), ("conv3", 1, 50),
           ("conv1", 3, 4), ("conv2", 16, 4), ("conv3", 2, 4), ("conv3", 32, 4)]
if quick:
    configs = [(l, cp, 4) for l, cp, _ in configs[:3]]

total_fail = 0
for layer, cp, nvec in configs:
    hw, c_in, c_out = SHAPE[layer]
    build = root / "reports" / f"sim_conv_layer_{layer}_cp{cp}"
    build.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(root / "python" / "pack_weights.py"), f"{layer}:{cp}",
                    "--out", str(build)], check=True, stdout=subprocess.DEVNULL)
    params = {"W": hw, "H": hw, "C_IN": c_in, "C_OUT": c_out, "CP": cp,
              "WFILE": f'"{(build / f"{layer}_wp{cp}.mem").as_posix()}"',
              "BFILE": f'"{(mem / f"{layer}_b.mem").as_posix()}"',
              "MFILE": f'"{(mem / f"{layer}_m.mem").as_posix()}"',
              "NFILE": f'"{(mem / f"{layer}_n.mem").as_posix()}"'}
    os.environ.update(LAYER=layer, NVEC=str(nvec))
    runner = get_runner("icarus")
    runner.build(sources=[root / "rtl" / f for f in ("line_buffer.v", "window3x3.v", "requant.v", "conv_layer.v")],
                 hdl_toplevel="conv_layer", build_dir=build, always=True,
                 parameters=params, timescale=("1ns", "1ps"))
    res = runner.test(hdl_toplevel="conv_layer", test_module="test_conv_layer",
                      test_dir=str(root / "tb"), build_dir=build)
    r = ET.parse(res).getroot()
    fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
    n = len(r.findall(".//testcase"))
    print(f"RESULT {layer} CP={cp} vectors={nvec}: TESTS={n} PASS={n - fails} FAIL={fails}")
    total_fail += fails
sys.exit(1 if total_fail else 0)
