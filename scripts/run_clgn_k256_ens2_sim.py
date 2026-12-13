"""Compile and run Icarus Verilog simulations for clgn-k256-ens2 from the repository root.

Runs:
  1. Core testbench (tb/clgn_k256_ens2/tb_ens2_core.sv): 8 validation images bit-exact 4x13-bit
     summed GroupSum counts, labels, input bubbles, output backpressure, and mid-frame reset.
  2. Full-system SPI testbench (tb/clgn_k256_ens2/tb_ens2_top_spi.sv): top_logic_l02 + spi_frame +
     img_buffer + lgnp_core on 2 validation images over SPI Mode 0.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def find_tool(env_key: str, exe_name: str) -> str:
    val = os.environ.get(env_key)
    if val:
        return val
    found = shutil.which(exe_name)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {exe_name} on PATH (or set {env_key})")


def run_cmd(cmd, cwd: Path, log: Path, marker=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    # A zero simulator exit code alone does not prove test completion.
    chunks = []
    with log.open("w", encoding="utf8") as sink:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        for line in proc.stdout:
            chunks.append(line)
            sink.write(line)
            sink.flush()
            print(line, end="", flush=True)
        status = proc.wait()
    output = "".join(chunks)
    failed = any(word in output.upper() for word in ("ERROR:", "FATAL:", "TIMEOUT", "SIM_FAIL"))
    if status != 0 or failed or (marker and marker not in output):
        raise SystemExit(f"Simulation/build failed, exit={status}, log={log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "core", "spi"], default="all")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports/CLGN_K256_ENS2/sim")
    ap.add_argument("--simulator", choices=["icarus", "verilator"], default="icarus")
    ap.add_argument("--negative-tests", action="store_true", help="Require missing/corrupt expected data to fail")
    args = ap.parse_args()
    if args.negative_tests and os.name == "posix":
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    if args.simulator == "icarus":
        iverilog = find_tool("IVERILOG", "iverilog")
        vvp = find_tool("VVP", "vvp")
    else:
        verilator = find_tool("VERILATOR", "verilator")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = args.out_dir.resolve()

    mem_defs = [
        '-DENS2_TREE_B0="rtl/mem/l02p_ens2/tree_b0.mem"',
        '-DENS2_TREE_B1="rtl/mem/l02p_ens2/tree_b1.mem"',
        '-DENS2_TREE_B2="rtl/mem/l02p_ens2/tree_b2.mem"',
        '-DENS2_TREE_B3="rtl/mem/l02p_ens2/tree_b3.mem"',
        '-DENS2_HEAD_B0="rtl/mem/l02p_ens2/head_b0.mem"',
        '-DENS2_HEAD_B1="rtl/mem/l02p_ens2/head_b1.mem"',
        '-DENS2_HEAD_B2="rtl/mem/l02p_ens2/head_b2.mem"',
        '-DL02P',
    ]
    core_srcs = [
        "rtl/l02p_ens2/lgnp_wire_gen.v",
        "rtl/l02p_ens2/lgnp_ens2_mem.v",
        "rtl/mem/l02p_ens2/lgnp_enc.v",
        "rtl/l02p_ens2/lgnp_core.v",
    ]
    spi_srcs = [
        "rtl/sync2ff.v",
        "rtl/spi_slave.v",
        "rtl/spi_frame.v",
        "rtl/img_buffer.v",
        "rtl/l02/top_logic_l02.v",
    ]

    for mode, top, sources, marker in [
        ("core", "tb_ens2_core", core_srcs, "ENS2_CORE_SIM_PASS (8/8 bit-exact)"),
        ("spi", "tb_ens2_top_spi", core_srcs + spi_srcs, "ENS2_TOP_SPI_SIM_PASS (2/2 exact)"),
    ]:
        if args.mode not in ("all", mode):
            continue
        with tempfile.TemporaryDirectory(prefix="ens2_build_") as tmp:
            if args.simulator == "icarus":
                binary = args.out_dir / (top + ".vvp")
                cmd = [iverilog, "-g2012", "-I", "rtl/mem/l02p_ens2", *mem_defs,
                       "-s", top, "-o", str(binary), *sources, f"tb/clgn_k256_ens2/{top}.sv"]
                invoke = [vvp, str(binary)]
            else:
                binary = Path(tmp) / ("V" + top)
                cmd = [verilator, "--binary", "--timing", "-Wno-fatal", "-j", "3",
                       "--Mdir", tmp, "--top-module", top, "-Irtl/mem/l02p_ens2",
                       *mem_defs, *[str(REPO_ROOT / s) for s in sources],
                       str(REPO_ROOT / f"tb/clgn_k256_ens2/{top}.sv")]
                invoke = [str(binary)]
            run_cmd(cmd, REPO_ROOT, args.out_dir / (mode + "_build.log"))
            run_cmd(invoke, REPO_ROOT, args.out_dir / (mode + ".log"), marker)
            if args.negative_tests:
                bad = Path(tmp) / "corrupt.hex"
                lines = (REPO_ROOT / "tb/fixtures/clgn_k256_ens2/expected.hex").read_text().splitlines()
                fields = lines[0].split()
                # Core checks the count. SPI checks the serialized class.
                index = 1 if mode == "core" else 0
                fields[index] = f"{int(fields[index],16)^1:x}"
                lines[0] = " ".join(fields)
                bad.write_text("\n".join(lines) + "\n")
                for case, path, reason in [
                    ("missing", Path(tmp) / "absent.hex", "Missing"),
                    ("corrupt", bad, "Count/label mismatch" if mode == "core" else "LED mismatch"),
                ]:
                    res = subprocess.run([*invoke, "+expected=" + str(path)], cwd=REPO_ROOT,
                                         capture_output=True, text=True, timeout=180)
                    text = res.stdout + res.stderr
                    (args.out_dir / (mode + "_" + case + ".log")).write_text(text, encoding="utf8")
                    if res.returncode == 0 or reason not in text or marker in text:
                        raise SystemExit(f"Negative test failed to reject {case}, exit={res.returncode}")
                    print(f"NEGATIVE_PASS {mode} {case} exit={res.returncode}", flush=True)


if __name__ == "__main__":
    main()
