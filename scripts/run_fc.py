"""M04.2: cocotb test of rtl/fc_argmax.v.

Run 1 (MODE=vectors): network weights rtl/mem/fc_w.mem, fc_b.mem; pool3 of the 50 vectors ->
  logits and label against the golden files, plus a run with input gaps and output stalls.
Run 2 (MODE=ties): tie-test weights written here to reports/sim_fc_ties/ so that
  logit[o] = x[o] - x[4] (weight +1 at [o][o], -1 at [o][4], 0 elsewhere, bias 0);
  tb/test_fc.py then drives inputs that make 2, 3 or 4 logits equal (positive, zero, negative).
Usage: python scripts/run_fc.py
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
mem = root / "rtl" / "mem"
NO, NI = 4, 256


def write_tie_mems(folder):
    folder.mkdir(parents=True, exist_ok=True)
    w = [[0] * NI for _ in range(NO)]
    for o in range(NO):
        w[o][o] = 1
        w[o][4] = -1
    wf, bf = folder / "fc_w_ties.mem", folder / "fc_b_ties.mem"
    wf.write_text("".join(f"{v & 0xFF:02x}\n" for row in w for v in row))   # [o][i], int8
    bf.write_text("".join(f"{0:08x}\n" for _ in range(NO)))                # int32
    return wf, bf


total_fail = 0
runs = [("vectors", mem / "fc_w.mem", mem / "fc_b.mem")]
tie_w, tie_b = write_tie_mems(root / "reports" / "sim_fc_ties")
runs.append(("ties", tie_w, tie_b))
for mode, wfile, bfile in runs:
    build = root / "reports" / f"sim_fc_{mode}"
    os.environ.update(MODE=mode, NVEC="50", FC_W=str(wfile), FC_B=str(bfile))
    runner = get_runner("icarus")
    runner.build(sources=[root / "rtl" / "fc_argmax.v"], hdl_toplevel="fc_argmax", build_dir=build,
                 always=True, timescale=("1ns", "1ps"),
                 parameters={"WFILE": f'"{wfile.as_posix()}"', "BFILE": f'"{bfile.as_posix()}"'})
    res = runner.test(hdl_toplevel="fc_argmax", test_module="test_fc", test_dir=str(root / "tb"),
                      build_dir=build)
    r = ET.parse(res).getroot()
    cases = r.findall(".//testcase")
    skipped = sum(1 for t in cases if t.find("skipped") is not None)
    fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
    n = len(cases) - skipped
    print(f"RESULT fc_argmax {mode}: TESTS={n} PASS={n - fails} FAIL={fails}")
    total_fail += fails
sys.exit(1 if total_fail else 0)
