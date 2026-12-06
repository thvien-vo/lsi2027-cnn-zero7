"""Run the cocotb test of rtl/conv3x3.v for one layer and one P.

Usage: python scripts/run_conv3x3.py [--layer conv1] [--p 8] [--nvec 50]
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

LAYERS = {"conv1": (32, 32, 3, 16), "conv2": (15, 15, 16, 32), "conv3": (6, 6, 32, 64)}

ap = argparse.ArgumentParser()
ap.add_argument("--layer", default="conv1", choices=sorted(LAYERS))
ap.add_argument("--p", type=int, default=8)
ap.add_argument("--nvec", type=int, default=50)
args = ap.parse_args()

root = Path(__file__).resolve().parent.parent
mem = (root / "rtl" / "mem").as_posix()
h, w, c_in, c_out = LAYERS[args.layer]
build = root / "reports" / f"sim_conv3x3_{args.layer}_p{args.p}"
os.environ.update(LAYER=args.layer, P=str(args.p), N_VEC=str(args.nvec))
params = {"W": w, "H": h, "C_IN": c_in, "C_OUT": c_out, "P": args.p,
          "W_FILE": f'"{mem}/{args.layer}_w_p{args.p}.mem"', "B_FILE": f'"{mem}/{args.layer}_b.mem"',
          "M_FILE": f'"{mem}/{args.layer}_m.mem"', "N_FILE": f'"{mem}/{args.layer}_n.mem"'}
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / f for f in ("line_buffer.v", "window3x3.v", "mac_array.v",
                                                  "requant.v", "conv3x3.v")],
             hdl_toplevel="conv3x3", build_dir=build, always=True, parameters=params,
             timescale=("1ns", "1ps"))
res = runner.test(hdl_toplevel="conv3x3", test_module="test_conv3x3",
                  test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
print(f"RESULT {args.layer} P={args.p} NVEC={args.nvec}: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
