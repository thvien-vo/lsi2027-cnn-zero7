#!/bin/bash
# W1A2-R3 SPI top regression with Verilator: 12 images, clk_sys 100 and 120 MHz.
set -uo pipefail
cd "$(dirname "$0")/../.."; here="$PWD"; log="$here/reports/W1A2_R3/logs"; mkdir -p "$log"; tmp=$(mktemp -d)
cp rtl/w1a2_r3/{w1a2r3_core,w1a2r3_pe,img_ram_r3,spi_frame_r3,top_logic_w1a2r3}.v rtl/w1a2_r3/*.vh rtl/w1a2_r2/{rom_bank,feat_ram,spi_slave,sync2ff}.v \
   rtl/mem/w1a2_r3/*.mem tb/w1a2_r3/vec/*.mem tb/w1a2_r2/sim_carry4.v tb/w1a2_r3/tb_spi_r3.sv "$tmp"; cd "$tmp"
one() {
  n=$1_$2
  { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_spi_r3 -GCLKPS=$1 -GFIRST=$2 --Mdir o$n *.v tb_spi_r3.sv &&
    make -j 2 -C o$n -f Vtb_spi_r3.mk OPT_FAST=-O2 OPT_SLOW=-O0; } > b$n.log 2>&1 || { grep -m5 -i error b$n.log; return 1; }
  ./o$n/Vtb_spi_r3 > "$log/spi_$n.log" 2>&1; r=$?; cat "$log/spi_$n.log"; return $r
}
p=(); for c in 10000 8333; do for f in 0 6; do one $c $f & p+=($!); [ ${#p[@]} -ge ${JOBS:-2} ] && { wait ${p[0]} || e=1; p=("${p[@]:1}"); }; done; done
for x in ${p[@]}; do wait $x || e=1; done; rm -rf "$tmp"; exit ${e:-0}
