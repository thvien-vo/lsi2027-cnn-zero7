"""M04.4: cocotb tests of rtl/chan_gather.v and rtl/cnn_core.v.

Usage: python scripts/run_cnn_core.py [--quick] [--only gather|nostall|stall]
  full : chan_gather C=16/32/64; cnn_core STALL_TEST=0, 50 images (compute cycles vs the
         prediction in reports/M04_pipe_prediction.log); cnn_core STALL_TEST=1, 10 images back
         to back with random stalls at every junction + watchdog test
  quick: 5 images without stalls, 3 with stalls
The prediction must exist before the run: python scripts/pipe_model.py --log reports/M04_pipe_prediction.log
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
rtl = root / "rtl"
mem = (rtl / "mem").as_posix() + "/"
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--only", choices=["gather", "nostall", "stall"])
args = ap.parse_args()
CORE = ["cnn_core.v", "stream_stall.v", "chan_gather.v", "maxpool2x2.v", "fc_argmax.v", "conv3x3.v",
        "window3x3.v", "line_buffer.v", "mac_array.v", "requant.v"]


def run(tag, top, sources, params, module, env):
    os.environ.update(env)
    build = root / "reports" / f"sim_{tag}"
    runner = get_runner("icarus")
    runner.build(sources=[rtl / f for f in sources], hdl_toplevel=top, build_dir=build, always=True,
                 parameters=params, timescale=("1ns", "1ps"))
    res = runner.test(hdl_toplevel=top, test_module=module, test_dir=str(root / "tb"), build_dir=build)
    r = ET.parse(res).getroot()
    cases = r.findall(".//testcase")
    n = sum(1 for t in cases if t.find("skipped") is None)
    fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
    print(f"RESULT {tag}: TESTS={n} PASS={n - fails} FAIL={fails}")
    return fails


fails = 0
if args.only in (None, "gather"):
    for c in (16, 32, 64):
        fails += run(f"chan_gather_c{c}", "chan_gather", ["chan_gather.v"], {"C": c}, "test_chan_gather",
                     {"GC": str(c)})
if args.only in (None, "nostall"):
    fails += run("cnn_core_nostall", "cnn_core", CORE, {"MEM_DIR": f'"{mem}"', "STALL_TEST": 0},
                 "test_cnn_core", {"MODE": "nostall", "NA": "5" if args.quick else "50"})
if args.only in (None, "stall"):
    fails += run("cnn_core_stall", "cnn_core", CORE, {"MEM_DIR": f'"{mem}"', "STALL_TEST": 1},
                 "test_cnn_core", {"MODE": "stall", "NB": "3" if args.quick else "10"})
sys.exit(1 if fails else 0)
