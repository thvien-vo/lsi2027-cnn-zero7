"""L02 - Quick resource estimate of a generated lgn_core with Yosys (synth_xilinx, xc7).

Generates rtl/l02/lgn_core.v from a network JSON into a temporary directory and runs
yowasp-yosys. With --random K1 K2 K3 H1 H2..., a random network of that size is used
instead (every gate random: worst case, a trained network has many pass-through gates
that synthesis removes). This is an estimate; Vivado (scripts/lgn_core_ooc.tcl) gives the
real numbers. Yosys overestimated the M03 conv layers by about 1.4x.

Usage:
  python scripts/l02_yosys_est.py --json rtl/mem/l02/lgn.json
  python scripts/l02_yosys_est.py --random 128 256 512 --head 4096 2048 --t 7
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from l02_gen_rtl import gen  # noqa: E402


def random_net(t, ks, head, seed=0, frac_pass=0.0, pad=False):
    rng = np.random.default_rng(seed)
    thr = [int(round(256 * i / (t + 1))) for i in range(1, t + 1)]
    net = {"cfg": {"t": t}, "thr": thr, "convs": [], "head": [], "pad": pad}
    c = 3 * t

    def ops(shape):
        o = rng.integers(0, 16, shape)
        o[rng.random(shape) < frac_pass] = 3
        return o.tolist()
    for k in ks:
        ch = np.zeros((k, 8), int)
        for i in range(k):
            two = rng.choice(c, 2, replace=False)
            ch[i] = two[rng.integers(0, 2, 8)]
        net["convs"].append({"c_in": c, "k": k, "ch": ch.tolist(), "pos": rng.integers(0, 9, (k, 8)).tolist(),
                             "op": ops((k, 7))})
        c = k
    n = 4 * ks[-1]
    for m in head:
        net["head"].append({"a": rng.integers(0, n, m).tolist(), "b": rng.integers(0, n, m).tolist(),
                            "op": ops(m)})
        n = m
    net["g"] = n // 4
    return net


def estimate(net, keep=None):
    d = tempfile.mkdtemp()
    text, _ = gen(net, None)
    with open(os.path.join(d, "lgn_core.v"), "w") as f:
        f.write(text)
    shutil.copy(os.path.join(ROOT, "rtl", "window3x3.v"), d)
    shutil.copy(os.path.join(ROOT, "rtl", "l02", "orpool2.v"), d)
    shutil.copy(os.path.join(ROOT, "rtl", "l02", "pad1.v"), d)
    shutil.copy(os.path.join(ROOT, "rtl", "line_buffer.v"), d)
    ys = ("read_verilog line_buffer.v window3x3.v orpool2.v pad1.v lgn_core.v; "
          "synth_xilinx -family xc7 -top lgn_core -flatten; stat")
    r = subprocess.run(["yowasp-yosys", "-q", "-p", ys + "; tee -o stat.txt stat"], cwd=d,
                       capture_output=True, text=True)
    out = open(os.path.join(d, "stat.txt")).read() if os.path.exists(os.path.join(d, "stat.txt")) else r.stdout + r.stderr
    cells = {}
    for name, cnt in re.findall(r"^\s+(\d+)\s+.*?\b(LUT\d|FD\w+|RAM\w+|SRL\w+|DSP48E1|RAMB\w+|MUXF\d|CARRY4)\b", out, re.M):
        pass
    for m in re.finditer(r"^\s*(\S+)\s+(\d+)\s*$|^\s*(\d+)\s+(\S+)\s*$", out, re.M):
        if m.group(1):
            cells[m.group(1)] = int(m.group(2))
        else:
            cells[m.group(4)] = int(m.group(3))
    if keep:
        shutil.copytree(d, keep, dirs_exist_ok=True)
    shutil.rmtree(d)
    lut = sum(v for k, v in cells.items() if re.fullmatch(r"LUT\d", k))
    lut_per_ram = {"RAM32M": 4, "RAM64M": 4, "RAM32X1D": 2, "RAM64X1D": 2, "RAM128X1D": 4,
                   "RAM32X1S": 1, "RAM64X1S": 1, "RAM128X1S": 2, "RAM256X1S": 4}
    lutram = sum(v * lut_per_ram.get(k, 1) for k, v in cells.items() if k.startswith("RAM") and not k.startswith("RAMB"))
    ff = sum(v for k, v in cells.items() if k.startswith("FD"))
    srl = sum(v for k, v in cells.items() if k.startswith("SRL"))
    dsp = cells.get("DSP48E1", 0)
    bram = sum(v for k, v in cells.items() if k.startswith("RAMB"))
    return {"lut_logic": lut, "lutram": lutram, "srl": srl, "lut_total": lut + lutram + srl,
            "ff": ff, "dsp": dsp, "bram": bram, "raw": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--random", type=int, nargs="+", help="trees per block (3 blocks, 4 with --pad)")
    ap.add_argument("--pad", action="store_true", help="random nets: zero-padded blocks")
    ap.add_argument("--head", type=int, nargs="+", default=[2048, 1024])
    ap.add_argument("--t", type=int, default=7)
    ap.add_argument("--pass-frac", type=float, default=0.0, help="random nets: fraction of pass-through gates")
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()
    if args.json:
        net = json.load(open(args.json))
        tag = args.json
    else:
        net = random_net(args.t, args.random, args.head, frac_pass=args.pass_frac, pad=args.pad)
        tag = f"random t={args.t} k={args.random} head={args.head} pass={args.pass_frac}"
    e = estimate(net)
    if args.raw:
        print(e["raw"])
    print(f"YOSYS_EST {tag}: LUT logic {e['lut_logic']}, LUTRAM {e['lutram']}, SRL {e['srl']}, "
          f"LUT total {e['lut_total']} ({e['lut_total'] / 14600 * 100:.1f}% of 14,600), FF {e['ff']}, "
          f"DSP {e['dsp']}, RAMB {e['bram']}")


if __name__ == "__main__":
    main()
