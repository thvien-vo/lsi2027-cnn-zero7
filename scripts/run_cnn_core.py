"""M04.3 - cocotb test of rtl/cnn_core.v: image in, label and logits out, against golden.
Needs the packed conv weights (python python/pack_weights.py).
Usage: python scripts/run_cnn_core.py [--quick]   (--quick: 4 images, otherwise 50)"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
mem = root / "rtl" / "mem"
nvec = 4 if "--quick" in sys.argv else 50
files = {"C1_W": "conv1_wp1.mem", "C1_B": "conv1_b.mem", "C1_M": "conv1_m.mem", "C1_N": "conv1_n.mem",
         "C2_W": "conv2_wp2.mem", "C2_B": "conv2_b.mem", "C2_M": "conv2_m.mem", "C2_N": "conv2_n.mem",
         "C3_W": "conv3_wp1.mem", "C3_B": "conv3_b.mem", "C3_M": "conv3_m.mem", "C3_N": "conv3_n.mem",
         "FC_W": "fc_w.mem", "FC_B": "fc_b.mem"}
for f in files.values():
    assert (mem / f).exists(), f"missing rtl/mem/{f}: run python python/pack_weights.py"
params = {k: f'"{(mem / f).as_posix()}"' for k, f in files.items()}
build = root / "reports" / "sim_cnn_core"
os.environ.update(NVEC=str(nvec))
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / f for f in ("line_buffer.v", "window3x3.v", "requant.v", "conv_layer.v",
                                                 "maxpool2.v", "fc_argmax.v", "cnn_core.v")],
             hdl_toplevel="cnn_core", build_dir=build, always=True, parameters=params, timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="cnn_core", test_module="test_cnn_core", test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
print(f"RESULT cnn_core images={nvec}: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
