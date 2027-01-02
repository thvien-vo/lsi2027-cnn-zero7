#!/usr/bin/env python3
"""Run the 200 images of tb/r4/set200.csv through the RTL and compare every value with the golden model.

  python scripts/r4/run_set.py --cifar DIR [--design r4|r3] [--mode 3|1|4] [--clk-mhz 150] [--sclk-mhz 33.333]

The images are written to a temporary folder from the CIFAR-10 test batch, they are not in Git. Compared
for every image: the four summed scores and the margin after every view, the number of views, the label of
the core, the label in the SPI result frame and the LEDs. Mode 1 uses at most two views. Mode 4 sums four views of every image and gives
the largest sums. Prints the cycle counts and ends with SET_PASS or SET_FAIL.
Needs Verilator 5, GNU Make, a C++ compiler and NumPy. Log: reports/r4/logs/.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import export_pi_testset as f0  # noqa: E402

M1, M2 = 5000, 10000
LED = {0: 4, 1: 2, 2: 1, 3: 7}                 # {red, green, blue}
SOURCES = {"r4": ["rtl/r4/*.v", "rtl/r4/*.vh", "rtl/r3/img_ram_r3.v", "rtl/r3/spi_frame_r3.v", "rtl/mem/r4/*.mem",
                  "rtl/mem/r3/w*.mem", "rtl/mem/r3/stem_t.mem", "rtl/mem/r3/head_b.mem", "tb/r4/sim_lut6_2.v"],
           "r3": ["rtl/r3/*.v", "rtl/r3/*.vh", "rtl/mem/r3/*.mem"]}


def expected(row, mode):
    """Golden values of one image: sums and margin after every view, label, number of views."""
    views, total = [], [0] * 4
    for v in range(4):
        total = [total[c] + int(row[f"v{v}c{c}"]) for c in range(4)]
        top = sorted(total)
        margin = top[3] - top[2]
        views.append((total, margin))
        if (mode in (1, 3) and v == 0 and margin >= M1) or (v == 1 and (mode == 1 or (mode == 3 and margin >= M2))):
            break
    return views, total.index(max(total)), len(views)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cifar", type=Path, default=f0.BATCH.parent, help="folder cifar-10-batches-py")
    ap.add_argument("--design", choices=("r4", "r3"), default="r4")
    ap.add_argument("--mode", type=int, choices=(1, 3, 4), default=3)
    ap.add_argument("--clk-mhz", type=float, default=150.0)
    ap.add_argument("--sclk-mhz", type=float, default=100 / 3)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2), help="simulations at the same time")
    args = ap.parse_args()

    rows = list(csv.DictReader((ROOT / "tb/r4/set200.csv").open()))
    f0.BATCH = args.cifar.expanduser() / "test_batch"
    images, true = f0.load_test_set()
    tag = f"{args.design}_mode{args.mode}_clk{args.clk_mhz:g}_sclk{args.sclk_mhz:.3g}"
    log = ROOT / "reports/r4/logs"
    log.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for pattern in SOURCES[args.design] + ["rtl/spi_slave.v", "rtl/sync2ff.v", "tb/r3/sim_carry4.v", "tb/r4/tb_set.sv"]:
            files = [f for f in ROOT.glob(pattern) if not f.name.startswith(("top_zero7", "clk_rst"))]
            if not files:
                sys.exit(f"no file matches {pattern}")
            for f in files:
                shutil.copy(f, tmp)
        for row in rows:
            if int(true[int(row["test_index"])]) != int(row["class"]):
                sys.exit("the class of image %s differs, wrong test batch?" % row["test_index"])
        data = b"".join(images[int(r["test_index"])].tobytes() for r in rows)
        (tmp / "img.mem").write_text("\n".join(data[i:i + 96].hex(" ") for i in range(0, len(data), 96)) + "\n")
        build = ("verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_set -GMODE=%d %s *.v tb_set.sv"
                 " && make -j 8 -C obj_dir -f Vtb_set.mk OPT_FAST=-O2 OPT_SLOW=-O0"
                 % (args.mode, "-DDUT_R3" if args.design == "r3" else ""))
        with (log / f"build_set_{tag}.log").open("w") as f:
            if subprocess.run(build, shell=True, cwd=tmp, stdout=f, stderr=subprocess.STDOUT).returncode:
                sys.exit(f"build failed, see {f.name}")

        def simulate(part):
            first, n = part
            run = subprocess.run([str(tmp / "obj_dir/Vtb_set"), f"+FIRST={first}", f"+N={n}",
                                  f"+CLKPS={round(1e6 / args.clk_mhz)}", f"+HALFPS={round(5e5 / args.sclk_mhz)}"],
                                 cwd=tmp, capture_output=True, text=True)
            return run.returncode, run.stdout + run.stderr

        start, step = time.time(), 2
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(simulate, [(i, min(step, len(rows) - i)) for i in range(0, len(rows), step)]))
        seconds = time.time() - start

    text = "".join(out for _, out in results)
    (log / f"set_{tag}.log").write_text(text)
    fail = sum(code != 0 or "SET_DONE" not in out for code, out in results)
    if fail:
        print(f"{fail} simulations did not finish")
    view_lines, result_lines = {}, {}
    for line in text.splitlines():
        part = line.split()
        if part and part[0] == "V":
            view_lines.setdefault(int(part[1]), []).append([int(v) for v in part[2:]])
        elif part and part[0] == "R":
            result_lines[int(part[1])] = [int(v) for v in part[2:]]
    after, total = {}, {}
    compared = largest = 0
    for i, row in enumerate(rows):
        views, label, count = expected(row, args.mode)
        if args.mode == 3 and [label, count, views[-1][1]] != [int(row[k]) for k in ("label", "views", "margin")]:
            sys.exit(f"set200.csv is inconsistent at image {row['test_index']}")
        want_v = [[v, *sums, margin] for v, (sums, margin) in enumerate(views)]
        got = result_lines.get(i, [None] * 6)
        if view_lines.get(i) != want_v or got[:4] != [label, count, LED[label], label]:
            fail += 1
            print(f"FAIL image {row['test_index']}: got {view_lines.get(i)} {got}, want {want_v} label {label} views {count}")
            continue
        compared += sum(len(v) - 1 for v in want_v)
        largest = max(largest, max(abs(s) for v in want_v for s in v[1:5]))
        after.setdefault(count, []).append(got[5])
        total.setdefault(count, []).append(got[4])
    print(f"{tag}: {len(result_lines)} images, {compared} scores and margins compared, largest |sum| {largest}, FAIL={fail}")
    for n in sorted(after):
        a, t = after[n], total[n]
        print(f"views {n}: {len(a)} images, last byte to label {min(a)}..{max(a)} cycles = {max(a) / args.clk_mhz / 1e3:.4f} ms, "
              f"byte 0 to label {min(t)}..{max(t)} cycles = {max(t) / args.clk_mhz / 1e3:.4f} ms")
    print(f"simulation {seconds:.0f} s with {args.jobs} jobs, {seconds / len(rows):.2f} s per image")
    print("SET_PASS" if not fail and len(result_lines) == len(rows) else "SET_FAIL")
    sys.exit(bool(fail) or len(result_lines) != len(rows))


if __name__ == "__main__":
    main()
