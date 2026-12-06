"""M03 step 6: run scripts/synth_ooc.tcl for every conv3x3 configuration (3 layers x P sweep).
The three P = 8 configurations run first, then the other P values. After each configuration one
line is appended to reports/M03_ooc_summary.csv: layer, P, LUT, FF, BRAM36, DSP, WNS, latch.
BRAM36 is the Block RAM Tile count of the routed design (one RAMB18 counts 0.5).

Usage (from the repository root):
  python scripts/sweep_conv_ooc.py                    # all 17 configurations, one after another
  python scripts/sweep_conv_ooc.py --only conv1:8     # selected configurations (layer:P, repeatable)
  python scripts/sweep_conv_ooc.py --parse-only       # only rebuild the summary from existing reports
One Vivado log per configuration: reports/M03_ooc_<layer>_p<P>.log.
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
SWEEP = {"conv1": (1, 2, 4, 8, 16), "conv2": (1, 2, 4, 8, 16, 32), "conv3": (1, 2, 4, 8, 16, 32)}
VIVADO_DEFAULT = r"C:\Xilinx\Vivado\2022.2\bin\vivado.bat"


def find_vivado():
    v = shutil.which("vivado") or shutil.which("vivado.bat")
    if v:
        return v
    if os.path.exists(VIVADO_DEFAULT):
        return VIVADO_DEFAULT
    sys.exit("N/A: missing vivado (not on PATH and not at " + VIVADO_DEFAULT + ")")


def util_value(text, name):
    """Value in the 'Used' column of the first table row whose first cell is `name`."""
    m = re.search(r"^\|\s*" + re.escape(name) + r"\s*\|\s*([0-9.]+)\s*\|", text, re.M)
    return m.group(1) if m else ""


def wns_value(text):
    """WNS from the Design Timing Summary table of report_timing_summary."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "WNS(ns)" in line and "TNS(ns)" in line:
            for row in lines[i + 1:i + 4]:
                tok = row.split()
                if tok and re.match(r"^-?[0-9.]+$", tok[0]):
                    return tok[0]
    return ""


COLS = ["layer", "P", "LUT", "FF", "BRAM36", "DSP", "WNS_ns", "latch"]


def parse(layer, p):
    """Summary row of one configuration from its routed reports (empty values if missing)."""
    tag = f"{layer}_p{p}"
    util = REP / f"M03_ooc_{tag}_route_util.rpt"
    timing = REP / f"M03_ooc_{tag}_route_timing.rpt"
    synth = REP / f"M03_ooc_{tag}_synth_util.rpt"
    row = {"layer": layer, "P": p, "LUT": "", "FF": "", "BRAM36": "", "DSP": "",
           "WNS_ns": "FAILED", "latch": "N/A"}
    if util.exists() and timing.exists() and synth.exists():
        u = util.read_text(errors="replace")
        latches = [util_value(x, "Register as Latch") for x in (synth.read_text(errors="replace"), u)]
        row.update({
            "LUT": util_value(u, "Slice LUTs"),
            "FF": util_value(u, "Slice Registers"),
            "BRAM36": util_value(u, "Block RAM Tile"),
            "DSP": util_value(u, "DSPs"),
            "WNS_ns": wns_value(timing.read_text(errors="replace")) or "FAILED",
            "latch": "N/A" if "" in latches else ("yes" if any(float(v) > 0 for v in latches) else "no"),
        })
    return row


def append_summary(row):
    out = REP / "M03_ooc_summary.csv"
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", default=[], help="layer:P, e.g. conv2:8")
    ap.add_argument("--parse-only", action="store_true")
    args = ap.parse_args()

    all_configs = [(l, p) for l, ps in SWEEP.items() for p in ps]
    # the deployed P = 8 configurations first, then the rest of the sweep
    configs = [c for c in all_configs if c[1] == 8] + [c for c in all_configs if c[1] != 8]
    if args.only:
        want = {(s.split(":")[0], int(s.split(":")[1])) for s in args.only}
        configs = [c for c in configs if c in want]
        if not configs:
            sys.exit("no configuration selected")

    REP.mkdir(exist_ok=True)
    summary = REP / "M03_ooc_summary.csv"
    if summary.exists():
        summary.unlink()                      # a new run starts a new summary
    if args.parse_only:
        for layer, p in configs:
            append_summary(parse(layer, p))
        print(summary.read_text(encoding="utf-8"), end="")
        return

    vivado = find_vivado()
    for layer, p in configs:
        if not (ROOT / "rtl" / "mem" / f"{layer}_w_p{p}.mem").exists():
            print(f"SKIP {layer} P={p}: rtl/mem/{layer}_w_p{p}.mem missing")
            continue
        tag = f"{layer}_p{p}"
        for old in REP.glob(f"M03_ooc_{tag}_*.rpt"):
            old.unlink()                      # no stale report can be mistaken for this run
        log = REP / f"M03_ooc_{tag}.log"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run([vivado, "-mode", "batch", "-nojournal", "-nolog", "-source",
                                "scripts/synth_ooc.tcl", "-tclargs", layer, str(p)],
                               cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        row = parse(layer, p)
        append_summary(row)
        done = [l for l in log.read_text(errors="replace").splitlines() if "M03_OOC_DONE" in l]
        print(f"{layer} P={p}: exit={r.returncode} {done[-1] if done else 'NOT DONE'} "
              f"({time.time() - t0:.0f} s) -> " + ",".join(str(row[c]) for c in COLS), flush=True)
    print(f"written {summary.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
