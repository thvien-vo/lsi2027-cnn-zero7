#!/usr/bin/env python3
"""Test the image CRC of the debug build (rtl/r4_variants) in RTL simulation over the SPI pins.

  python scripts/r4/run_crc.py --cifar DIR [--count 24] [--clk-mhz 150]

Takes images at equal distances from tb/r4/set200.csv, so that all stop branches occur, and runs them at
SCLK 25 and 33.3 MHz. Compared: the label with the golden model, the LEDs, and the CRC in the result frame
with zlib.crc32 of the image. Then one bit of some images is flipped on the way to the FPGA: the CRC must
be that of the changed image and differ from that of the original. tb/r4/tb_crc.sv also checks that short
image frames, short reads and the normal result frame of six bytes still work. Ends with CRC_PASS or CRC_FAIL.
Needs Verilator 5, GNU Make, a C++ compiler and NumPy. Log: reports/r4/logs/.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import export_pi_testset as f0  # noqa: E402

LED = {0: 4, 1: 2, 2: 1, 3: 7}                 # {red, green, blue}
FLIPS = [(0, 7), (0, 0), (1535, 3), (1536, 4), (3071, 7), (3071, 0)]       # (byte, bit)
SOURCES = ["rtl/r4/*.v", "rtl/r4/*.vh", "rtl/r4_variants/*.v", "rtl/r3/img_ram_r3.v", "rtl/r3/spi_frame_r3.v",
           "rtl/mem/r4/*.mem", "rtl/mem/r3/w*.mem", "rtl/mem/r3/stem_t.mem", "rtl/mem/r3/head_b.mem",
           "rtl/spi_slave.v", "rtl/sync2ff.v", "tb/r3/sim_carry4.v", "tb/r4/sim_lut6_2.v", "tb/r4/tb_crc.sv"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cifar", type=Path, default=f0.BATCH.parent, help="folder cifar-10-batches-py")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--clk-mhz", type=float, default=150.0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2), help="simulations at the same time")
    args = ap.parse_args()

    rows = list(csv.DictReader((ROOT / "tb/r4/set200.csv").open()))
    if not len(FLIPS) <= args.count <= len(rows):
        sys.exit(f"--count must be in {len(FLIPS)}..{len(rows)}")
    rows = [rows[i * len(rows) // args.count] for i in range(args.count)]
    f0.BATCH = args.cifar.expanduser() / "test_batch"
    images, _ = f0.load_test_set()
    original = [images[int(r["test_index"])].tobytes() for r in rows]
    sent = list(original)
    for i, (byte, bit) in enumerate(FLIPS):                # the changed images follow the original ones
        data = bytearray(original[i])
        data[byte] ^= 1 << bit
        sent.append(bytes(data))

    log = ROOT / "reports/r4/logs"
    log.mkdir(parents=True, exist_ok=True)
    fail = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for pattern in SOURCES:
            files = [f for f in ROOT.glob(pattern) if not f.name.startswith(("top_zero7", "clk_rst"))]
            if not files:
                sys.exit(f"no file matches {pattern}")
            for f in files:
                shutil.copy(f, tmp)
        data = b"".join(sent)
        (tmp / "img.mem").write_text("\n".join(data[i:i + 96].hex(" ") for i in range(0, len(data), 96)) + "\n")
        build = ("verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_crc *.v tb_crc.sv"
                 " && make -j 8 -C obj_dir -f Vtb_crc.mk OPT_FAST=-O2 OPT_SLOW=-O0")
        with (log / "build_crc.log").open("w") as f:
            if subprocess.run(build, shell=True, cwd=tmp, stdout=f, stderr=subprocess.STDOUT).returncode:
                sys.exit(f"build failed, see {f.name}")

        for sclk in (25.0, 100 / 3):
            def simulate(i, half=round(5e5 / sclk)):
                run = subprocess.run([str(tmp / "obj_dir/Vtb_crc"), f"+FIRST={i}", "+N=1",
                                      f"+CLKPS={round(1e6 / args.clk_mhz)}", f"+HALFPS={half}"],
                                     cwd=tmp, capture_output=True, text=True)
                return run.returncode, run.stdout + run.stderr

            with ThreadPoolExecutor(args.jobs) as pool:
                results = list(pool.map(simulate, range(len(sent))))
            tag = f"crc_clk{args.clk_mhz:g}_sclk{sclk:.3g}"
            (log / f"{tag}.log").write_text("".join(out for _, out in results))
            good = flips = 0
            for i, (code, out) in enumerate(results):
                line = next((s.split() for s in out.splitlines() if s.startswith("C ")), None)
                if code or line is None or "CRC_DONE" not in out:
                    fail += 1
                    print(f"FAIL {tag} image {i}: {out.strip()[-200:]}")
                    continue
                label, led, crc = int(line[2]), int(line[3]), int(line[5], 16)
                if i < len(rows):
                    want = int(rows[i]["label"])
                    ok = (label, led, crc) == (want, LED[want], zlib.crc32(original[i]))
                    good += ok
                else:
                    ok = crc == zlib.crc32(sent[i]) and crc != zlib.crc32(original[i - len(rows)])
                    flips += ok
                if not ok:
                    fail += 1
                    print(f"FAIL {tag} image {i}: label {label} leds {led} crc {crc:08x}")
            print(f"{tag}: {good}/{len(rows)} images with the golden label and the CRC of zlib, "
                  f"{flips}/{len(FLIPS)} flipped bits detected")
    print("CRC_PASS" if not fail else "CRC_FAIL")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main()
