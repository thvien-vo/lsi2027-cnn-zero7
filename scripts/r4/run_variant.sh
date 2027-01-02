#!/bin/bash
# Build another version of W1A2-R4 with the flow of run.tcl and constraints/project.xdc:
#   bash scripts/r4/run_variant.sh m3_150mhz_crc   MODE 3, 150 MHz, CRC-32 of the image in the result frame
#   bash scripts/r4/run_variant.sh m1_150mhz       MODE 1 (one or two views), 150 MHz
#   bash scripts/r4/run_variant.sh m1_160mhz       MODE 1, 160 MHz
# Results in reports/r4/<name>/, bitstream top_zero7_w1a2r4_<name>.bit, written only if the timing is met.
# VIVADO=/path/to/vivado if it is not on the PATH.
set -euo pipefail
cd "$(dirname "$0")/../.."; name=${1:-}; d="$PWD/reports/r4/$name"
case $name in
  m3_150mhz_crc) top=top_zero7_w1a2r4_crc; clk=R4_CLK150 ;;
  m1_150mhz)     top=top_zero7_w1a2r4_m1;  clk=R4_CLK150 ;;
  m1_160mhz)     top=top_zero7_w1a2r4_m1;  clk=R4_CLK160 ;;
  *) echo "m3_150mhz_crc, m1_150mhz or m1_160mhz"; exit 1 ;;
esac
v=${VIVADO:-$(command -v vivado || ls -d /opt/Xilinx/Vivado/*/bin/vivado /tools/Xilinx/Vivado/*/bin/vivado "$HOME"/*/Vivado/*/bin/vivado 2>/dev/null | tail -1)}
[ -x "$v" ] || { echo "vivado not found, set VIVADO=/path/to/bin/vivado"; exit 1; }
rm -rf "$d"; mkdir -p "$d"
cp rtl/r4/*.v rtl/r4/*.vh rtl/r4_variants/*.v rtl/r3/{img_ram_r3,spi_frame_r3}.v rtl/{spi_slave,sync2ff,rst_sync}.v \
   rtl/mem/r3/{w*,stem_t,head_b}.mem rtl/mem/r4/*.mem constraints/project.xdc "$d"
sed -e "s/synth_design -top top_zero7_w1a2r4 /synth_design -top $top /" \
    -e "s/top_zero7_w1a2r4\.bit/top_zero7_w1a2r4_$name.bit/" scripts/r4/run.tcl > "$d/run.tcl"
grep -q -- "-top $top " "$d/run.tcl" && grep -q "top_zero7_w1a2r4_$name.bit" "$d/run.tcl" || { echo "run.tcl has changed"; exit 1; }
cd "$d"
"$v" -mode batch -source run.tcl -nojournal -log vivado.log -tclargs $clk > /dev/null || {
  echo "$name"; [ -f summary.txt ] && cat summary.txt; grep -m10 '^ERROR' vivado.log; exit 1; }
echo "$name"; cat summary.txt; sha256sum "top_zero7_w1a2r4_$name.bit"
