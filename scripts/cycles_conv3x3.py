"""M03 step 7: compare the measured conv3x3 cycle counts (CYCLES lines of
reports/sim_conv3x3_<layer>_p<P>.log, test_cycles: vector 000, no idle input, out_ready = 1)
with the cycle formula derived from the RTL, and write reports/M03_cycles.csv.

Formula (counted like the testbench, first accepted pixel to last output transfer, inclusive):
  cycles = MAC/P + H*W + (H-2)*(W-2) + P + 8
  - MAC/P = Nw * G * K: G = C_OUT/P groups of K = 9*C_IN issue cycles per window, Nw = (H-2)*(W-2)
  - H*W: every input pixel takes one accept cycle
  - (H-2)*(W-2): each window pixel adds 1 cycle (win_valid) + 1 cycle (run_q) before issuing
  - P + 8: tail after the last issue: operand register, M register, accumulator (mac_last),
    P drain cycles, 4 requant cycles, output FIFO, minus the overlap with the last issue cycle
Usage: python scripts/cycles_conv3x3.py
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
LAYERS = {"conv1": (32, 32, 3, 16), "conv2": (15, 15, 16, 32), "conv3": (6, 6, 32, 64)}
SWEEP = {"conv1": (1, 2, 4, 8, 16), "conv2": (1, 2, 4, 8, 16, 32), "conv3": (1, 2, 4, 8, 16, 32)}
SPI_CYCLES = 3072 * 8 * 4          # image transfer at SCLK = clk_sys / 4 (spec section 6)
TARGET_P8 = 200_000
MAX_DEV_PCT = 2.0


def predicted(layer, p):
    h, w, c_in, c_out = LAYERS[layer]
    nw = (h - 2) * (w - 2)
    mac = nw * c_out * 9 * c_in
    return mac // p, mac // p + h * w + nw + p + 8


def measured(layer, p):
    log = REP / f"sim_conv3x3_{layer}_p{p}.log"
    if not log.exists():
        return None
    m = re.search(r"CYCLES " + layer + r" P=" + str(p) + r": measured ([0-9,]+)",
                  log.read_text(errors="replace"))
    return int(m.group(1).replace(",", "")) if m else None


def main():
    rows, ok = [], True
    for layer, ps in SWEEP.items():
        for p in ps:
            ideal, pred = predicted(layer, p)
            meas = measured(layer, p)
            row = {"layer": layer, "P": p, "ideal_mac_cycles": ideal, "predicted": pred,
                   "measured": "" if meas is None else meas, "diff": "", "dev_pct": ""}
            if meas is None:
                ok = False
            else:
                row["diff"] = meas - pred
                row["dev_pct"] = f"{100.0 * (meas - pred) / pred:.4f}"
                ok = ok and abs(meas - pred) / pred * 100.0 <= MAX_DEV_PCT
            rows.append(row)

    out = REP / "M03_cycles.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(",".join(str(v) for v in r.values()))

    p8 = [r for r in rows if r["P"] == 8]
    total = sum(r["measured"] for r in p8) if all(r["measured"] != "" for r in p8) else None
    print(f"written {out.relative_to(ROOT)}")
    print(f"P=8 compute cycles conv1+conv2+conv3 (measured): "
          f"{'missing' if total is None else f'{total:,}'} (target <= {TARGET_P8:,})")
    print(f"SPI image transfer cycles (3072*8*4, not included above): {SPI_CYCLES:,}")
    good = ok and total is not None and total <= TARGET_P8
    print(f"RESULT cycles: {'all deviations <= 2% and P=8 total <= 200,000' if good else 'CHECK FAILED'}")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
