#!/bin/bash
# Linux: bash scripts/r4/run_vivado.sh [120|140|150|160]     results in reports/r4/vivado_<MHz>/
# VIVADO=/path/to/vivado if it is not on the PATH.
set -euo pipefail
cd "$(dirname "$0")/../.."; mhz=${1:-150}; d="$PWD/reports/r4/vivado_$mhz"
case $mhz in 120|140|150|160) ;; *) echo "120, 140, 150 or 160"; exit 1 ;; esac
v=${VIVADO:-$(command -v vivado || ls -d /opt/Xilinx/Vivado/*/bin/vivado /tools/Xilinx/Vivado/*/bin/vivado "$HOME"/*/Vivado/*/bin/vivado 2>/dev/null | tail -1)}
[ -x "$v" ] || { echo "vivado not found, set VIVADO=/path/to/bin/vivado"; exit 1; }
rm -rf "$d"; mkdir -p "$d"
cp rtl/r4/*.v rtl/r4/*.vh rtl/r3/{img_ram_r3,spi_frame_r3}.v rtl/{spi_slave,sync2ff,rst_sync}.v \
   rtl/mem/r3/{w*,stem_t,head_b}.mem rtl/mem/r4/*.mem constraints/project.xdc scripts/r4/run.tcl "$d"
cd "$d"
"$v" -mode batch -source run.tcl -nojournal -log vivado.log -tclargs R4_CLK$mhz > /dev/null || {
  echo "clk_sys $mhz MHz"; [ -f summary.txt ] && cat summary.txt; grep -m10 '^ERROR' vivado.log; exit 1; }
echo "clk_sys $mhz MHz"; cat summary.txt
