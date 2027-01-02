#!/bin/bash
# Linux: bash scripts/r3/run_vivado.sh [100|120]     results in reports/r3/vivado_<MHz>/
# VIVADO=/path/to/vivado if it is not on the PATH.
set -euo pipefail
cd "$(dirname "$0")/../.."; mhz=${1:-100}; d="$PWD/reports/r3/vivado_$mhz"
case $mhz in 100) def= ;; 120) def=W1A2_CLK120 ;; *) echo "100 or 120"; exit 1 ;; esac
v=${VIVADO:-$(command -v vivado || ls -d /opt/Xilinx/Vivado/*/bin/vivado /tools/Xilinx/Vivado/*/bin/vivado "$HOME"/*/Vivado/*/bin/vivado 2>/dev/null | tail -1)}
[ -x "$v" ] || { echo "vivado not found, set VIVADO=/path/to/bin/vivado"; exit 1; }
rm -rf "$d"; mkdir -p "$d"
cp rtl/r3/*.v rtl/r3/*.vh rtl/{spi_slave,sync2ff,rst_sync}.v rtl/mem/r3/*.mem \
   constraints/project.xdc scripts/r3/run.tcl "$d"
cd "$d"; "$v" -mode batch -source run.tcl -nojournal -log vivado.log ${def:+-tclargs $def} > /dev/null || { grep -m10 ERROR vivado.log; exit 1; }
cat summary.txt
