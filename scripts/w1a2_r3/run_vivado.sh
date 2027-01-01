#!/bin/bash
# Linux: bash scripts/w1a2_r3/run_vivado.sh [100|120]     results in reports/W1A2_R3/vivado_<MHz>/
# VIVADO=/path/to/vivado if it is not on the PATH.
set -euo pipefail
cd "$(dirname "$0")/../.."; mhz=${1:-100}; d="$PWD/reports/W1A2_R3/vivado_$mhz"
case $mhz in 100) def= ;; 120) def=W1A2_CLK120 ;; *) echo "100 or 120"; exit 1 ;; esac
v=${VIVADO:-$(command -v vivado || ls -d /opt/Xilinx/Vivado/*/bin/vivado /tools/Xilinx/Vivado/*/bin/vivado "$HOME"/*/Vivado/*/bin/vivado 2>/dev/null | tail -1)}
[ -x "$v" ] || { echo "vivado not found, set VIVADO=/path/to/bin/vivado"; exit 1; }
rm -rf "$d"; mkdir -p "$d"
cp rtl/w1a2_r3/*.v rtl/w1a2_r3/*.vh rtl/w1a2_r2/{rom_bank,feat_ram,spi_slave,sync2ff,rst_sync,clk_rst}.v rtl/mem/w1a2_r3/*.mem \
   scripts/w1a2_r2/zero7_w1a2.xdc scripts/w1a2_r3/run.tcl "$d"
cd "$d"; "$v" -mode batch -source run.tcl -nojournal -log vivado.log ${def:+-tclargs $def} > /dev/null || { grep -m10 ERROR vivado.log; exit 1; }
cat summary.txt
