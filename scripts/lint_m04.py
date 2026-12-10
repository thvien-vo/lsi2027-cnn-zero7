"""Lint the M04 RTL blocks: verible-verilog-lint on every file and verilator --lint-only -Wall
for each configuration used in the network. Writes reports/lint_m04.log.

Usage: python scripts/lint_m04.py
Both tools must be on PATH (OSS CAD Suite for verilator, Verible for verible-verilog-lint).
Exit code 0 only if every run reports no warning and no error.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEM = (ROOT / "rtl" / "mem").as_posix()

STUBS = "scripts/lint_stubs/unisim_stubs.v"
TOP_SUB = ["rtl/rst_sync.v", "rtl/img_buffer.v", "rtl/spi_frame.v", "rtl/spi_slave.v", "rtl/sync2ff.v",
           "rtl/cnn_core.v", "rtl/stream_stall.v", "rtl/chan_gather.v", "rtl/maxpool2x2.v", "rtl/fc_argmax.v",
           "rtl/conv3x3.v", "rtl/window3x3.v", "rtl/line_buffer.v", "rtl/mac_array.v", "rtl/requant.v"]

# block -> (files, top module, list of parameter sets used in the network)
BLOCKS = {
    "maxpool2x2": (["rtl/maxpool2x2.v"], "maxpool2x2",
                   [{"W": 30, "H": 30, "C": 16}, {"W": 13, "H": 13, "C": 32}, {"W": 4, "H": 4, "C": 64}]),
    "fc_argmax": (["rtl/fc_argmax.v"], "fc_argmax",
                  [{"NPIX": 4, "C": 64, "NO": 4, "WFILE": f'"{MEM}/fc_w.mem"', "BFILE": f'"{MEM}/fc_b.mem"'}]),
    "sync2ff": (["rtl/sync2ff.v"], "sync2ff", [{"W": 3, "RST_VAL": "3'b100"}]),
    "spi_slave": (["rtl/spi_slave.v", "rtl/sync2ff.v"], "spi_slave", [{}]),
    "spi_frame": (["rtl/spi_frame.v", "rtl/spi_slave.v", "rtl/sync2ff.v"], "spi_frame", [{"NBYTES": 3072}]),
    "chan_gather": (["rtl/chan_gather.v"], "chan_gather", [{"C": 16}, {"C": 32}, {"C": 64}]),
    "stream_stall": (["rtl/stream_stall.v"], "stream_stall", [{}]),
    "cnn_core": (["rtl/cnn_core.v", "rtl/stream_stall.v", "rtl/chan_gather.v", "rtl/maxpool2x2.v",
                  "rtl/fc_argmax.v", "rtl/conv3x3.v", "rtl/window3x3.v", "rtl/line_buffer.v", "rtl/mac_array.v",
                  "rtl/requant.v"],
                 "cnn_core", [{"MEM_DIR": f'"{MEM}/"', "STALL_TEST": 0}, {"MEM_DIR": f'"{MEM}/"', "STALL_TEST": 1}]),
    "rst_sync": (["rtl/rst_sync.v"], "rst_sync", [{}]),
    "img_buffer": (["rtl/img_buffer.v"], "img_buffer", [{}]),
    "top_logic": (["rtl/top_logic.v"] + TOP_SUB, "top_logic", [{"MEM_DIR": f'"{MEM}/"'}]),
    # MMCME2_BASE and BUFG: port-only stubs, for verilator only (not passed to verible)
    "top_zero7": (["rtl/top_zero7.v", "rtl/clk_rst.v", "rtl/top_logic.v"] + TOP_SUB + [STUBS],
                  "top_zero7", [{"MEM_DIR": f'"{MEM}/"'}]),
}

# On Windows the OSS CAD Suite "verilator" is a wrapper script; the binary is verilator_bin.exe
# (it also sets VERILATOR_ROOT, which the binary needs to find its include files).
VERILATOR = shutil.which("verilator") or shutil.which("verilator_bin") or "verilator"
if Path(VERILATOR).stem == "verilator_bin" and "VERILATOR_ROOT" not in os.environ:
    os.environ["VERILATOR_ROOT"] = str(Path(VERILATOR).resolve().parent.parent / "share" / "verilator")

log_lines = []


def run(name, cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    # verible prints only findings; verilator also prints a "Verilation Report" summary
    issues = [l for l in out.splitlines()
              if l.startswith(("%Warning", "%Error")) or (cmd[0] == "verible-verilog-lint" and l)]
    ok = r.returncode == 0 and not issues
    log_lines.append(f"### {name}: exit={r.returncode} warnings/errors={len(issues)} "
                     f"{'CLEAN' if ok else 'ISSUES'}")
    if out:
        log_lines.append(out)
    return ok


results = []
all_files = sorted({f for files, _, _ in BLOCKS.values() for f in files if f != STUBS})
results.append(run("verible-verilog-lint", ["verible-verilog-lint", "--rules_config",
                                            ".rules.verible_lint", *all_files]))
for block, (files, top, configs) in BLOCKS.items():
    for params in configs:
        tag = " ".join(f"{k}={v}" for k, v in params.items()) or "default"
        cmd = [VERILATOR, "--lint-only", "-Wall", "--top-module", top,
               *[f"-G{k}={v}" for k, v in params.items()], *files]
        results.append(run(f"verilator {block} {tag}", cmd))

n_bad = results.count(False)
summary = f"RESULT lint m04: RUNS={len(results)} CLEAN={len(results) - n_bad} ISSUES={n_bad}"
log_lines.append(summary)
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "lint_m04.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
sys.exit(1 if n_bad else 0)
