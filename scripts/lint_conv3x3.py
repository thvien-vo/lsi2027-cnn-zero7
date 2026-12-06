"""Lint the conv3x3 RTL: verible-verilog-lint on every file, verilator --lint-only -Wall
for each layer and each P of the M03 sweep. Writes reports/lint_conv3x3.log.

Usage: python scripts/lint_conv3x3.py
Both tools must be on PATH (OSS CAD Suite for verilator, Verible for verible-verilog-lint).
Exit code 0 only if every run reports no warning and no error.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [f"rtl/{f}" for f in ("line_buffer.v", "window3x3.v", "mac_array.v", "requant.v", "conv3x3.v")]
LAYERS = {"conv1": (32, 32, 3, 16), "conv2": (15, 15, 16, 32), "conv3": (6, 6, 32, 64)}
P_SWEEP = {"conv1": (1, 2, 4, 8, 16), "conv2": (1, 2, 4, 8, 16, 32), "conv3": (1, 2, 4, 8, 16, 32)}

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
results.append(("verible", run("verible-verilog-lint", ["verible-verilog-lint", "--rules_config",
                                                         ".rules.verible_lint", *FILES])))
mem = (ROOT / "rtl" / "mem").as_posix()
for layer, (h, w, c_in, c_out) in LAYERS.items():
    for p in P_SWEEP[layer]:
        cmd = [VERILATOR, "--lint-only", "-Wall", "--top-module", "conv3x3",
               f"-GW={w}", f"-GH={h}", f"-GC_IN={c_in}", f"-GC_OUT={c_out}", f"-GP={p}",
               f'-GW_FILE="{mem}/{layer}_w_p{p}.mem"', f'-GB_FILE="{mem}/{layer}_b.mem"',
               f'-GM_FILE="{mem}/{layer}_m.mem"', f'-GN_FILE="{mem}/{layer}_n.mem"', *FILES]
        results.append((f"verilator {layer} P={p}", run(f"verilator {layer} P={p}", cmd)))

n_bad = sum(1 for _, ok in results if not ok)
summary = f"RESULT lint conv3x3: RUNS={len(results)} CLEAN={len(results) - n_bad} ISSUES={n_bad}"
log_lines.append(summary)
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "lint_conv3x3.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
sys.exit(1 if n_bad else 0)
