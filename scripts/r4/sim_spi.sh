#!/bin/bash
# W1A2-R4 SPI top regression with Verilator: 12 images at 120 MHz / SCLK 25 MHz and 150 MHz / SCLK 33.3 MHz.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
here="$PWD"; log="$here/reports/r4/logs"; mkdir -p "$log" || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
cp rtl/r4/{w1a2r4_core,w1a2r4_pe,add3_r4,rom_bank_r4,feat_ram_r4,top_logic_w1a2r4}.v rtl/r3/{img_ram_r3,spi_frame_r3}.v \
   rtl/{spi_slave,sync2ff}.v rtl/r4/*.vh rtl/mem/r3/{w*,stem_t,head_b}.mem rtl/mem/r4/*.mem tb/r3/vec/*.mem \
   tb/r3/sim_carry4.v tb/r4/sim_lut6_2.v tb/r4/tb_spi_r4.sv "$tmp" || exit 1
cd "$tmp" || exit 1
one() {   # clk_sys period in ps, half SCLK period in ns, first image
  n=$1_$3
  { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_spi_r4 -GCLKPS=$1 -GHALF=$2 -GFIRST=$3 --Mdir o$n *.v tb_spi_r4.sv &&
    make -j 2 -C o$n -f Vtb_spi_r4.mk OPT_FAST=-O2 OPT_SLOW=-O0; } > "$log/build_spi_$n.log" 2>&1 || { grep -m5 -i error "$log/build_spi_$n.log"; return 1; }
  ./o$n/Vtb_spi_r4 > "$log/spi_$n.log" 2>&1; r=$?; cat "$log/spi_$n.log"
  [ "$r" = 0 ] && grep -Fxq "SPI_PASS images $3..$(($3 + 5)) clk_sys period $1 ps" "$log/spi_$n.log"
}
p=(); for c in "8333 20" "6667 15"; do for f in 0 6; do one $c $f & p+=($!); [ ${#p[@]} -ge ${JOBS:-2} ] && { wait ${p[0]} || e=1; p=("${p[@]:1}"); }; done; done
for x in ${p[@]}; do wait $x || e=1; done; exit ${e:-0}
